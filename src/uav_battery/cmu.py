"""
The Carnegie Mellon eVTOL battery dataset (Bills et al., Scientific Data, 2023).

22 Sony-Murata VTC6 18650 cells (3.0 Ah) cycled through an eVTOL mission:
takeoff at 54 W for 75 s, cruise at 16 W for 800 s, landing at 54 W for 105 s,
then rest and a CC-CV recharge, with reference performance tests every 50 cycles.
Nineteen cells change one factor at a time: cruise length, discharge power,
charge current, end-of-charge voltage, or thermal chamber temperature.
About 21,000 cycles in total. CC-BY-4.0, https://doi.org/10.1184/R1/14226830

The prediction task here mirrors the synthetic demo's question in the form an
eVTOL team would ask it: **at the end of cruise, how low will the voltage sag
during landing?** Landing draws high power from a depleted cell, and it has to
finish above the cutoff.

For each mission cycle:
  1. fit an equivalent-circuit model to the takeoff and cruise data only,
  2. physics: simulate the landing at the planned power with that model,
  3. ml / hybrid: gradient boosting on pre-landing features (hybrid learns the
     physics model's error), as in the synthetic demo.
"""
from __future__ import annotations

import math
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.signal import lfilter

# Column names as published in the dataset descriptor.
COLUMNS = {
    "time_s": "t", "Ecell_V": "v", "I_mA": "i_ma",
    "EnergyCharge_W_h": "e_chg", "QCharge_mA_h": "q_chg",
    "EnergyDischarge_W_h": "e_dis", "QDischarge_mA_h": "q_dis",
    "Temperature__C": "temp", "cycleNumber": "cycle", "Ns": "ns",
}

BASELINE_MISSION = [("takeoff", 54.0, 75), ("cruise", 16.0, 800), ("landing", 54.0, 105)]
CELL_CAPACITY_AH = 3.0
V_MIN = 2.5

# Test matrix (Table 2 of the paper): which factor each cell changes.
CELL_GROUP = {
    "VAH01": "baseline", "VAH17": "baseline", "VAH27": "baseline",
    "VAH02": "cruise 1000 s", "VAH15": "cruise 1000 s", "VAH22": "cruise 1000 s",
    "VAH13": "cruise 600 s", "VAH26": "cruise 600 s",
    "VAH05": "power -10%", "VAH28": "power -10%",
    "VAH11": "power -20%", "VAH12": "power -20%",
    "VAH06": "charge C/2", "VAH24": "charge C/2",
    "VAH16": "charge 1.5C", "VAH20": "charge 1.5C",
    "VAH07": "charge to 4.0 V", "VAH23": "charge to 4.1 V",
    "VAH09": "chamber 20 C", "VAH25": "chamber 20 C",
    "VAH10": "chamber 30 C", "VAH30": "chamber 35 C",
}

FEATURES = [
    "v_end_cruise", "i_end_cruise", "ah_before_landing", "wh_before_landing",
    "temp_end_cruise", "temp_max", "landing_power_w", "landing_s", "r0", "r_slow",
    "ocv_slope", "fit_rmse", "cycle",
]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def cell_id(path: str) -> str:
    m = re.search(r"VAH\d+", os.path.basename(path))
    return m.group(0) if m else os.path.splitext(os.path.basename(path))[0]


def find_cells(data_dir: str):
    files = sorted(f for f in os.listdir(data_dir)
                   if f.lower().endswith(".csv") and "impedance" not in f.lower())
    return [os.path.join(data_dir, f) for f in files]


def load_missions(path: str, min_current_a=2.0, min_duration_s=400, every=1):
    """
    Read one cell's CSV and return its mission discharges, resampled to 1 Hz.

    The discharge sign is inferred from the discharge-energy counter, and
    missions are the long runs above `min_current_a`, which excludes charging,
    rests and the low-rate reference tests.
    """
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in COLUMNS.items() if k in df.columns})
    missing = {"t", "v", "i_ma", "cycle"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    i_raw = df["i_ma"].to_numpy(float) / 1000.0
    if "e_dis" in df.columns:
        rising = np.diff(df["e_dis"].to_numpy(float), prepend=np.nan) > 0
        sign = np.sign(np.median(i_raw[rising])) if rising.any() else -1.0
    else:
        sign = -1.0
    df["i"] = sign * i_raw                           # positive = discharge
    if "temp" not in df.columns:
        df["temp"] = np.nan

    cid = cell_id(path)
    out = []
    cycles = sorted(df["cycle"].unique())[::every]
    for cyc, g in df[df["cycle"].isin(cycles)].groupby("cycle", sort=True):
        mission = _mission_from_cycle(g, min_current_a, min_duration_s)
        if mission is not None:
            mission.update(cell=cid, cycle=int(cyc), group=CELL_GROUP.get(cid, "unknown"))
            out.append(mission)
    return out


def _mission_from_cycle(g, min_current_a, min_duration_s):
    t = g["t"].to_numpy(float)
    on = g["i"].to_numpy(float) > min_current_a
    if on.sum() < 10:
        return None
    # Longest contiguous run of mission-level current.
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(int), [0]))))
    starts, ends = edges[::2], edges[1::2]
    k = np.argmax(t[ends - 1] - t[starts])
    a, b = starts[k], ends[k]
    if t[b - 1] - t[a] < min_duration_s:
        return None

    tt = t[a:b] - t[a]
    grid = np.arange(0.0, tt[-1], 1.0)
    v = np.interp(grid, tt, g["v"].to_numpy(float)[a:b])
    i = np.interp(grid, tt, g["i"].to_numpy(float)[a:b])
    temp = np.interp(grid, tt, g["temp"].to_numpy(float)[a:b])

    # Landing = the final high-power run.
    p = v * i
    high = p > 0.6 * np.percentile(p, 99)
    last_low = np.flatnonzero(~high)
    if len(last_low) == 0:
        return None
    land = last_low[-1] + 1
    if len(p) - land < 20 or land < 300:
        return None
    return {"v": v, "i": i, "temp": temp, "landing_start": int(land)}


# ----------------------------------------------------------------------------
# Per-cycle circuit fit (variable projection)
# ----------------------------------------------------------------------------

def _hat_basis(q, knots):
    """Piecewise-linear 'hat' basis on knots, with linear extrapolation at both ends."""
    q = np.asarray(q, dtype=float)
    k = len(knots)
    B = np.zeros((len(q), k))
    j = np.clip(np.searchsorted(knots, q, side="right") - 1, 0, k - 2)
    w = (q - knots[j]) / (knots[j + 1] - knots[j])
    rows = np.arange(len(q))
    B[rows, j] = 1.0 - w
    B[rows, j + 1] = w
    return B


def _rc_state(i, tau, dt=1.0):
    """Filtered current for an RC pair: V_rc = R * state (state before each sample)."""
    a = math.exp(-dt / tau)
    return lfilter([0.0, 1.0 - a], [1.0, -a], i)


def fit_cycle(m, cfg):
    """
    Fit OCV(Ah discharged) plus R0 and one or two RC pairs to the pre-landing data.

    The time constants come from `cfg` (Optuna searches them). With those fixed,
    voltage is *linear* in the OCV knot values and the resistances, so each fit
    is one bounded least-squares solve.
    """
    L = m["landing_start"]
    v, i = m["v"][:L], m["i"][:L]
    q = np.concatenate(([0.0], np.cumsum(i)[:-1])) / 3600.0      # Ah before each sample
    taus = [cfg["tau1"]] + ([cfg["tau2"]] if cfg.get("structure") == "2rc" else [])

    knots = np.linspace(0.0, max(q[-1], 1e-3), int(cfg["n_knots"]))
    B = _hat_basis(q, knots)
    rc = [_rc_state(i, tau) for tau in taus]
    A = np.column_stack([B, -i] + [-s for s in rc])
    n_k = len(knots)

    lam = cfg["smooth"]                                   # penalize OCV curvature
    D = np.zeros((n_k - 2, A.shape[1]))
    for r in range(n_k - 2):
        D[r, r:r + 3] = [1.0, -2.0, 1.0]
    A_aug = np.vstack([A, math.sqrt(lam * len(v)) * D])
    b_aug = np.concatenate([v, np.zeros(n_k - 2)])

    lo = np.r_[np.full(n_k, 2.0), np.zeros(1 + len(taus))]
    hi = np.r_[np.full(n_k, 4.5), np.full(1 + len(taus), 0.5)]
    sol = lsq_linear(A_aug, b_aug, bounds=(lo, hi), method="bvls")
    x = sol.x
    resid = A @ x - v
    return {
        "knots": knots, "ocv": x[:n_k], "r0": x[n_k], "r_rc": x[n_k + 1:], "taus": taus,
        "q_end": q[-1] + i[-1] / 3600.0,
        "rc_end": [float(s[-1] * math.exp(-1.0 / tau) + (1 - math.exp(-1.0 / tau)) * i[-1])
                   for s, tau in zip(rc, taus)],
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
    }


def _ocv_at(fit, q):
    return float((_hat_basis(np.atleast_1d(q), fit["knots"]) @ fit["ocv"])[0])


def physics_landing_vmin(fit, power_w, duration_s, dt=1.0):
    """Simulate the landing at constant power from the end-of-cruise state."""
    q = fit["q_end"]
    states = list(fit["rc_end"])
    alphas = [math.exp(-dt / tau) for tau in fit["taus"]]
    r0 = max(fit["r0"], 1e-4)
    v_min = np.inf
    for _ in range(int(duration_s)):
        e = _ocv_at(fit, q) - sum(r * s for r, s in zip(fit["r_rc"], states))
        disc = e * e - 4.0 * r0 * power_w
        if disc <= 0:
            return min(v_min, e / 2.0)          # cell cannot deliver the power
        i = (e - math.sqrt(disc)) / (2.0 * r0)
        v_min = min(v_min, e - i * r0)
        if v_min < V_MIN:
            break
        q += i * dt / 3600.0
        states = [a * s + (1 - a) * i for a, s in zip(alphas, states)]
    return v_min


def cycle_row(m, cfg):
    """Everything known before landing, plus the physics prediction and the truth."""
    if not (np.isfinite(m["v"]).all() and np.isfinite(m["i"]).all()):
        raise ValueError("voltage or current has missing samples")
    fit = fit_cycle(m, cfg)
    L = m["landing_start"]
    v, i, temp = m["v"], m["i"], m["temp"]
    p_land = float(np.median(v[L:] * i[L:]))
    land_s = len(v) - L
    tail = slice(max(0, L - 10), L)
    dq = 0.02
    slope = (_ocv_at(fit, fit["q_end"]) - _ocv_at(fit, max(fit["q_end"] - dq, 0.0))) / dq
    return {
        "cell": m["cell"], "group": m["group"], "cycle": m["cycle"],
        "v_end_cruise": float(v[tail].mean()), "i_end_cruise": float(i[tail].mean()),
        "ah_before_landing": float(i[:L].sum() / 3600.0),
        "wh_before_landing": float((v[:L] * i[:L]).sum() / 3600.0),
        "temp_end_cruise": float(np.nanmean(temp[tail])) if np.isfinite(temp[tail]).any() else np.nan,
        "temp_max": float(np.nanmax(temp[:L])) if np.isfinite(temp[:L]).any() else np.nan,
        "landing_power_w": p_land, "landing_s": float(land_s),
        "r0": float(fit["r0"]), "r_slow": float(np.sum(fit["r_rc"])),
        "ocv_slope": float(slope), "fit_rmse": fit["rmse"],
        "physics": float(physics_landing_vmin(fit, p_land, land_s)),
        "v_min_landing": float(v[L:].min()),
    }


def rows_for(missions, cfg):
    """
    One row per cycle. A cycle whose fit fails is reported, not silently dropped:
    returns (rows, skipped), with skipped as (cell, cycle, reason) tuples.
    """
    rows, skipped = [], []
    for m in missions:
        try:
            rows.append(cycle_row(m, cfg))
        except (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as err:
            skipped.append((m.get("cell"), m.get("cycle"), f"{type(err).__name__}: {err}"))
    return rows, skipped


# ----------------------------------------------------------------------------
# Search space (Optuna define-by-run) and models
# ----------------------------------------------------------------------------

def search_space(trial):
    structure = trial.suggest_categorical("structure", ["1rc", "2rc"])
    trial.suggest_float("tau1", 2.0, 60.0, log=True)
    if structure == "2rc":
        trial.suggest_float("tau2", 60.0, 1200.0, log=True)
    trial.suggest_int("n_knots", 4, 16)
    trial.suggest_float("smooth", 1e-5, 1e-1, log=True)


DEFAULT_CFG = {"structure": "2rc", "tau1": 15.0, "tau2": 250.0, "n_knots": 8, "smooth": 1e-3}


def leave_cells_out_predictions(df, n_iter=10, n_jobs=None, seed=0):
    """
    Out-of-fold predictions with GroupKFold over *cells*, so every prediction
    comes from a model that never saw that cell. Hyperparameters are tuned
    inside each training split.
    """
    from scipy.stats import loguniform, randint
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, RandomizedSearchCV

    X = df[FEATURES].to_numpy(float)
    y = df["v_min_landing"].to_numpy(float)
    phys = df["physics"].to_numpy(float)
    groups = df["cell"].to_numpy()
    n_cells = len(np.unique(groups))
    outer = GroupKFold(n_splits=min(5, n_cells))
    inner_splits = max(2, min(4, n_cells - 1))
    space = {
        "learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(15, 63),
        "min_samples_leaf": randint(10, 80), "l2_regularization": loguniform(1e-4, 1.0),
    }

    pred = {"physics": phys.copy(), "ml": np.full(len(y), np.nan), "hybrid": np.full(len(y), np.nan)}
    for train, test in outer.split(X, y, groups):
        n_train_cells = len(np.unique(groups[train]))
        inner = GroupKFold(n_splits=min(inner_splits, n_train_cells))
        for name, Xs, target, base in [("ml", X, y, 0.0),
                                       ("hybrid", np.column_stack([X, phys]), y - phys, phys)]:
            search = RandomizedSearchCV(
                HistGradientBoostingRegressor(max_iter=300, random_state=seed), space,
                n_iter=n_iter, cv=inner, scoring="neg_mean_absolute_error",
                n_jobs=n_jobs, random_state=seed,
            ).fit(Xs[train], target[train], groups=groups[train])
            base_test = base[test] if isinstance(base, np.ndarray) else 0.0
            pred[name][test] = base_test + search.predict(Xs[test])
    return pred
