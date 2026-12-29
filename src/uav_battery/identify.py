"""
Identify circuit parameters from flight logs.

The standard approach: drive the candidate model with the *measured* current
and compare its predicted terminal voltage with the measured voltage. With
the current known, the RC states are linear filters of it, so one replay is
a few vectorized scipy calls.

`search_space` is an Optuna define-by-run function. The model structure
(one or two RC pairs) is itself a choice, so the parameter set is conditional,
which is awkward for grid search and natural for Optuna.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from uav_battery.battery import PackParams, ocv_pack


def replay(pack: PackParams, current, temp_c: float, dt: float = 1.0, ocv=None,
           soc0: float = 1.0):
    """
    Run the model open-loop on measured current (a simple state observer).
    Returns predicted voltage, SOC, V1 and V2, each as the state *at* sample k.
    `ocv` is a vectorized function of SOC (default: the synthetic 6S pack curve).
    """
    q, r0, r1, tau1, r2, tau2 = pack.effective(temp_c)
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
    v_hat = replay(pack, log["i"], log["temp_c"])[0]
    return float(np.sqrt(np.mean((v_hat - log["v"]) ** 2)))


PACK_RANGES = dict(capacity_ah=(8.0, 12.0), r0=(0.005, 0.06), r1=(0.001, 0.04),
                   tau1=(3.0, 60.0), r2=(0.001, 0.04), tau2=(60.0, 1000.0),
                   temp_coeff=(0.0, 0.05), cold_capacity_loss=(0.0, 0.015))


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


def config_to_pack(cfg: dict) -> PackParams:
    two_rc = cfg.get("structure", "2rc") == "2rc"
    return PackParams(
        capacity_ah=cfg["capacity_ah"],
        r0=cfg["r0"],
        r1=cfg["r1"],
        tau1=cfg["tau1"],
        r2=cfg["r2"] if two_rc else 0.0,
        tau2=cfg["tau2"] if two_rc else 1.0,
        temp_coeff=cfg["temp_coeff"],
        cold_capacity_loss=cfg["cold_capacity_loss"],
    )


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
