"""
Identify circuit parameters from flight logs.

The standard approach: drive the candidate model with the *measured* current
and compare its predicted terminal voltage with the measured voltage. With
the current known, the RC states are linear filters of it, so one replay is
a few vectorized scipy calls.

The fit has two steps. Optuna searches globally: the model structure (one or two RC
pairs) is itself a choice, so the parameter set is conditional, which is awkward for
grid search and natural for Optuna. Then `normal_equations` and `gauss_newton_step`
refine the winner by least squares and show how well the data pins down each value.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from uav_battery.battery import PackParams, ocv_pack


def replay(pack: PackParams, current, temp_c: float, cycles: float = 0.0, dt: float = 1.0,
           ocv=None, soc0: float = 1.0):
    """
    Run the model open-loop on measured current (a simple state observer).
    Returns predicted voltage, SOC, V1 and V2, each as the state *at* sample k.
    `ocv` is a vectorized function of SOC (default: the synthetic 6S pack curve).
    """
    q, r0, r1, tau1, r2, tau2 = pack.effective(temp_c, cycles)
    i = np.asarray(current, dtype=float)
    amp_hours = np.concatenate(([0.0], np.cumsum(i)[:-1])) * dt / 3600.0
    soc = soc0 - amp_hours / q

    a1 = math.exp(-dt / tau1)
    v1 = lfilter([0.0, r1 * (1.0 - a1)], [1.0, -a1], i)
    if r2 > 0:
        a2 = math.exp(-dt / tau2)
        v2 = lfilter([0.0, r2 * (1.0 - a2)], [1.0, -a2], i)
    else:
        v2 = np.zeros_like(i)

    v = (ocv or ocv_pack)(soc) - v1 - v2 - r0 * i
    return v, soc, v1, v2


def voltage_rmse(pack: PackParams, log) -> float:
    v_hat = replay(pack, log["i"], log["temp_c"], log["cycles"])[0]
    return float(np.sqrt(np.mean((v_hat - log["v"]) ** 2)))


def normal_equations(params: dict, logs, step=1e-4):
    """
    This chunk's share of a least-squares problem: J'J, J'r and the squared error. Shares
    from different chunks simply add up, so only a small matrix leaves each worker.
    Derivatives are with respect to log(parameter), and every flight counts equally, however
    long it was.
    """
    names = list(params)
    base = config_to_pack(params)
    nudged = [config_to_pack({**params, n: params[n] * math.exp(step)}) for n in names]
    JTJ, JTr, sse = np.zeros((len(names), len(names))), np.zeros(len(names)), 0.0
    for log in logs:
        args = log["i"], log["temp_c"], log["cycles"]
        v0 = replay(base, *args)[0]
        weight = 1.0 / math.sqrt(len(v0))
        r = (v0 - log["v"]) * weight
        J = np.column_stack([(replay(p, *args)[0] - v0) / step for p in nudged]) * weight
        JTJ += J.T @ J
        JTr += J.T @ r
        sse += float(r @ r)
    return JTJ, JTr, sse


def play(params: dict, JTJ, sse, worse=0.01):
    """
    How loosely the data holds each parameter: the factor it can move by, up or down, before
    the RMS voltage error gets `worse` (1%), with all the others re-fitted to compensate.
    1.02 means pinned to 2%. A large factor means other parameters can stand in for it.
    """
    allowed = ((1 + worse) ** 2 - 1) * sse
    return dict(zip(params, np.exp(np.sqrt(allowed * np.diag(np.linalg.inv(JTJ)))).tolist()))


def gauss_newton_step(params: dict, JTJ, JTr, damping):
    """Next parameters from the summed normal equations (Levenberg-Marquardt damping)."""
    delta = np.linalg.solve(JTJ + damping * np.diag(np.diag(JTJ)), -JTr)
    return {n: float(v * math.exp(np.clip(d, -1.0, 1.0)))
            for (n, v), d in zip(params.items(), delta)}


def refine(params: dict, evaluate, max_steps=25, tolerance=1e-4):
    """
    Levenberg-Marquardt from a starting point. `evaluate(params)` returns the summed normal
    equations, however they were computed. Returns (params, play, steps tried).
    """
    params = {k: v for k, v in params.items() if k != "structure"}
    JTJ, JTr, sse = evaluate(params)
    damping, step = 1e-2, 0
    for step in range(1, max_steps + 1):
        candidate = gauss_newton_step(params, JTJ, JTr, damping)
        trial = evaluate(candidate)
        if trial[2] >= sse:
            damping *= 5
            continue
        converged = (sse - trial[2]) / sse < tolerance
        params, (JTJ, JTr, sse) = candidate, trial
        damping = max(damping / 5, 1e-9)
        if converged:
            break
    return params, play(params, JTJ, sse), step


PACK_RANGES = dict(capacity_ah=(8.0, 12.0), r0=(0.005, 0.06), r1=(0.001, 0.04),
                   tau1=(3.0, 60.0), r2=(0.001, 0.04), tau2=(60.0, 1000.0),
                   temp_coeff=(0.001, 0.05), cold_capacity_loss=(0.0005, 0.015),
                   resistance_growth=(0.0001, 0.002), capacity_fade=(0.00005, 0.001))


def search_space(trial, ranges=PACK_RANGES):
    """
    Optuna define-by-run space for the synthetic 6S pack, for OptunaSearch(space=...).

    This has to stay a module-level function: Ray Tune pickles the searcher when it
    checkpoints an experiment, and a closure can't be pickled. For other ranges, use
    functools.partial(search_space, ranges=...).
    """
    structure = trial.suggest_categorical("structure", ["1rc", "2rc"])
    trial.suggest_float("capacity_ah", *ranges["capacity_ah"])
    trial.suggest_float("r0", *ranges["r0"], log=True)
    trial.suggest_float("r1", *ranges["r1"], log=True)
    trial.suggest_float("tau1", *ranges["tau1"], log=True)
    if structure == "2rc":
        trial.suggest_float("r2", *ranges["r2"], log=True)
        trial.suggest_float("tau2", *ranges["tau2"], log=True)
    trial.suggest_float("temp_coeff", *ranges["temp_coeff"])
    trial.suggest_float("cold_capacity_loss", *ranges["cold_capacity_loss"])
    trial.suggest_float("resistance_growth", *ranges["resistance_growth"])
    trial.suggest_float("capacity_fade", *ranges["capacity_fade"])


def config_to_pack(cfg: dict) -> PackParams:
    """Circuit parameters by name. Without r2 and tau2, this is a one-RC model."""
    params = {k: v for k, v in cfg.items() if k != "structure"}
    if "r2" not in params:
        params.update(r2=0.0, tau2=1.0)
    return PackParams(**params)


class RandomTrial:
    """Tiny stand-in for an Optuna trial, so the core can be checked without Optuna."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.params = {}

    def suggest_categorical(self, name, choices):
        self.params[name] = choices[self.rng.integers(len(choices))]
        return self.params[name]

    def suggest_int(self, name, low, high):
        self.params[name] = int(self.rng.integers(low, high + 1))
        return self.params[name]

    def suggest_float(self, name, low, high, log=False):
        if log:
            val = float(math.exp(self.rng.uniform(math.log(low), math.log(high))))
        else:
            val = float(self.rng.uniform(low, high))
        self.params[name] = val
        return val
