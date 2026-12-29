"""
Remaining-flight-time prediction: physics, pure ML, and a hybrid.

At a snapshot time t in a flight, each predictor answers "how many seconds
until the pack hits cutoff if the mission continues like this?"

- physics: replay the identified circuit on the logged current to estimate
  the internal state, then simulate forward at the flight's average power.
- ml:      gradient boosting on logged features only.
- hybrid:  gradient boosting that learns the *error* of the physics prediction.
"""
from __future__ import annotations

import math

import numpy as np

from uav_battery.battery import PackParams, V_CUTOFF, ocv_pack
from uav_battery.identify import replay

FEATURES = [
    "v", "i", "p_mean", "p_60", "p_300", "soc_est", "elapsed_s",
    "temp_c", "r_apparent", "v_resid_60", "ah_used", "cycles",
]
MIN_FLIGHT_S = 150          # shorter logs are skipped for snapshots
MIN_HISTORY_S = 60          # flight data needed before the first prediction
HORIZON_S = 3600


def physics_remaining_time(pack: PackParams, temp_c, cycles, soc, v1, v2, power_w, dt=1.0,
                           horizon_s=HORIZON_S):
    """
    Vectorized closed-loop forward simulation at constant power; seconds to cutoff.
    `temp_c` and `cycles` are one value for every row, or one per row.
    """
    if np.ndim(temp_c):
        q, r0, r1, _, r2, _ = np.array([pack.effective(t, n) for t, n in zip(temp_c, cycles)]).T
        tau1, tau2 = pack.tau1, pack.tau2
    else:
        q, r0, r1, tau1, r2, tau2 = pack.effective(temp_c, cycles)
    soc = np.array(soc, dtype=float)
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    p = np.array(power_w, dtype=float)
    a1 = math.exp(-dt / tau1)
    b1 = r1 * (1.0 - a1)
    a2 = math.exp(-dt / tau2) if pack.r2 > 0 else 0.0
    b2 = r2 * (1.0 - a2)

    t_cut = np.full(soc.shape, float(horizon_s))
    alive = np.ones(soc.shape, dtype=bool)
    for k in range(int(horizon_s / dt)):
        e = ocv_pack(soc) - v1 - v2
        disc = e * e - 4.0 * r0 * p
        ok = disc > 0
        i = np.where(ok, (e - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * r0), 0.0)
        dead = alive & (~ok | (e - i * r0 < V_CUTOFF))
        t_cut[dead] = k * dt
        alive &= ~dead
        if not alive.any():
            break
        soc = soc - i * dt / (3600.0 * q)
        v1 = a1 * v1 + b1 * i
        v2 = a2 * v2 + b2 * i
    return t_cut


def _trailing_mean(x, idx, window):
    c = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.maximum(idx - window, 0)
    return (c[idx] - c[lo]) / np.maximum(idx - lo, 1)


def flight_features(pack: PackParams, v, i, temp_c, cycles, idx):
    """
    Model inputs at samples `idx` of one flight, using only data up to each sample.
    Returns X and the state the physics forecast starts from: (soc, v1, v2, mean power).
    Training and serving both go through here, so they can't drift apart.
    """
    v, i, idx = np.asarray(v, dtype=float), np.asarray(i, dtype=float), np.asarray(idx)
    v_hat, soc, v1, v2 = replay(pack, i, temp_c, cycles)
    p = v * i
    p_mean = _trailing_mean(p, idx, 10**9)
    soc_i = soc[idx]
    X = np.column_stack([
        v[idx],
        i[idx],
        p_mean,
        _trailing_mean(p, idx, 60),
        _trailing_mean(p, idx, 300),
        soc_i,
        idx.astype(float),
        np.full(len(idx), temp_c),
        (ocv_pack(soc_i) - v[idx]) / np.maximum(i[idx], 1.0),
        _trailing_mean(v - v_hat, idx, 60),
        np.cumsum(i)[idx] / 3600.0,
        np.full(len(idx), cycles),
    ]).astype(np.float32)
    return X, (soc_i, v1[idx], v2[idx], p_mean)


def snapshots(pack: PackParams, log, n=16, rng=None, idx=None):
    """
    Feature rows at snapshot times in one flight.
    Returns X (n, len(FEATURES)), y (true seconds to cutoff), physics prediction, snapshot indices.
    """
    n_samples = len(log["v"])
    if idx is None:
        if n_samples < MIN_FLIGHT_S:
            return None
        rng = rng if rng is not None else np.random.default_rng(log["seed"])
        idx = np.sort(rng.integers(MIN_HISTORY_S, n_samples - 10, size=n))
    idx = np.asarray(idx)
    X, state = flight_features(pack, log["v"], log["i"], log["temp_c"], log["cycles"], idx)
    y = log["cutoff_s"] - idx.astype(float)
    return X, y, physics_remaining_time(pack, log["temp_c"], log["cycles"], *state), idx


def build_dataset(pack: PackParams, logs, n=16, seed=0):
    """Stack snapshots from many flights. `groups` keeps a flight's rows together in CV."""
    rng = np.random.default_rng(seed)
    parts = [(snapshots(pack, log, n, rng), log["seed"]) for log in logs]
    parts = [(s, g) for s, g in parts if s is not None]
    if not parts:
        empty = np.empty(0)
        return np.empty((0, len(FEATURES)), dtype=np.float32), empty, empty, empty
    X = np.concatenate([s[0] for s, _ in parts])
    y = np.concatenate([s[1] for s, _ in parts])
    phys = np.concatenate([s[2] for s, _ in parts])
    groups = np.concatenate([np.full(len(s[1]), g) for s, g in parts])
    return X, y, phys, groups


def search_space(trial):
    """Optuna define-by-run space for the gradient-boosting models (used by Ray Tune)."""
    trial.suggest_float("learning_rate", 0.02, 0.3, log=True)
    trial.suggest_int("max_leaf_nodes", 15, 63)
    trial.suggest_int("min_samples_leaf", 10, 80)
    trial.suggest_float("l2_regularization", 1e-4, 1.0, log=True)


def model_data(kind, X, y, phys):
    """Inputs and target per model: the hybrid learns the physics model's error."""
    return (X, y) if kind == "ml" else (np.column_stack([X, phys]), y - phys)


def fit_gbm(config, kind, X, y, phys, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor

    Xk, target = model_data(kind, X, y, phys)
    return HistGradientBoostingRegressor(max_iter=300, random_state=seed, **config).fit(Xk, target)


def fold_errors(config, X, y, phys, train, test, seed=0):
    """Validation MAE of both models on one cross-validation fold."""
    out = {}
    for kind in ("ml", "hybrid"):
        model = fit_gbm(config, kind, X[train], y[train], phys[train], seed)
        Xk, target = model_data(kind, X[test], y[test], phys[test])
        out[kind] = float(np.mean(np.abs(model.predict(Xk) - target)))
    return out


def fit_models(X, y, phys, groups, n_iter=20, cv=5, n_jobs=None, seed=0):
    """
    Serial version of the model search, used by check_core.py: sklearn's RandomizedSearchCV.
    GroupKFold keeps every snapshot of a flight in the same fold (no leakage).
    """
    from scipy.stats import loguniform, randint
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, RandomizedSearchCV

    space = {
        "learning_rate": loguniform(0.02, 0.3),
        "max_leaf_nodes": randint(15, 63),
        "min_samples_leaf": randint(10, 80),
        "l2_regularization": loguniform(1e-4, 1.0),
    }

    def search():
        return RandomizedSearchCV(
            HistGradientBoostingRegressor(max_iter=300, random_state=seed),
            space, n_iter=n_iter, cv=GroupKFold(n_splits=cv),
            scoring="neg_mean_absolute_error", n_jobs=n_jobs, random_state=seed,
        )

    ml = search().fit(X, y, groups=groups)
    hybrid = search().fit(np.column_stack([X, phys]), y - phys, groups=groups)
    return {"ml": ml.best_estimator_, "hybrid": hybrid.best_estimator_,
            "cv_mae": {"ml": -ml.best_score_, "hybrid": -hybrid.best_score_}}


def predict_all(models, X, phys):
    return {
        "physics": phys,
        "ml": np.maximum(models["ml"].predict(X), 0.0),
        "hybrid": np.maximum(phys + models["hybrid"].predict(np.column_stack([X, phys])), 0.0),
    }


def evaluate_logs(pack: PackParams, models, logs, n=16, seed=0):
    """Per-snapshot absolute errors (seconds) for each predictor."""
    X, y, phys, _ = build_dataset(pack, logs, n, seed)
    if len(y) == 0:
        return {}, y
    preds = predict_all(models, X, phys)
    return {name: np.abs(p - y) for name, p in preds.items()}, y
