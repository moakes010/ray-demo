"""
Pack-level equivalent-circuit battery model and closed-loop discharge simulation.

States: state of charge (SOC) and one or two RC-pair polarization voltages.

    dSOC/dt = -I / (3600 Q)                     Q in amp-hours
    dVk/dt  = -Vk / tau_k + I / C_k             tau_k = R_k C_k
    V       = OCV(SOC) - I R0 - V1 - V2         terminal voltage

The motors demand *power*, not current, so at every step the current solves

    R0 I^2 - E I + P = 0,    E = OCV(SOC) - V1 - V2

which makes the discharge mildly nonlinear: as voltage sags, current rises.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

N_CELLS = 6                      # 6S lithium-ion pack
V_CUTOFF = 3.10 * N_CELLS        # loaded-voltage cutoff (the "land now" line)


def ocv_pack(soc, n_cells: int = N_CELLS):
    """Open-circuit voltage of the pack vs SOC (vectorized). Knee below ~10%."""
    s = np.clip(soc, 0.0, 1.0)
    return n_cells * (3.36 + 0.78 * s - 0.25 * s**2 + 0.30 * s**3 + 0.06 * np.log(s + 0.01))


def _ocv_pack_scalar(s: float, n_cells: int = N_CELLS) -> float:
    s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
    return n_cells * (3.36 + 0.78 * s - 0.25 * s * s + 0.30 * s * s * s + 0.06 * math.log(s + 0.01))


@dataclass(frozen=True)
class PackParams:
    """Circuit parameters at 25 C for a new pack. r2 = 0 gives a one-RC model."""

    capacity_ah: float = 10.0
    r0: float = 0.018
    r1: float = 0.008
    tau1: float = 15.0
    r2: float = 0.006
    tau2: float = 250.0
    temp_coeff: float = 0.020          # resistance grows ~exp(k * (25 - T))
    cold_capacity_loss: float = 0.006  # fractional capacity lost per degC below 25 C
    resistance_growth: float = 0.0008  # fractional resistance gained per charge cycle
    capacity_fade: float = 0.0004      # fractional capacity lost per charge cycle

    def effective(self, temp_c: float, cycles: float = 0.0):
        """(Q_ah, r0, r1, tau1, r2, tau2) at a given temperature and cycle age."""
        r_scale = math.exp(self.temp_coeff * (25.0 - temp_c)) * (1.0 + self.resistance_growth * cycles)
        q_scale = (1.0 - self.cold_capacity_loss * max(0.0, 25.0 - temp_c)) * (1.0 - self.capacity_fade * cycles)
        return (self.capacity_ah * q_scale, self.r0 * r_scale, self.r1 * r_scale,
                self.tau1, self.r2 * r_scale, self.tau2)


# Nominal fleet pack. Individual packs vary around this (see missions.py).
TRUE_PACK = PackParams()


def simulate_power(pack: PackParams, power_w, temp_c: float, cycles: float = 0.0,
                   substeps: int = 5, dt: float = 1.0, ocv=None, v_cutoff: float = V_CUTOFF,
                   soc0: float = 1.0):
    """
    Discharge a full pack under a power demand sampled every `dt` seconds,
    integrating at dt / substeps. Stops at the voltage cutoff.

    Returns 1/dt-rate arrays (interval-averaged, like a flight logger) of
    terminal voltage, current and true SOC, plus `cutoff_s` (None if the
    power profile ended before the pack hit cutoff).

    `ocv` is a scalar function of SOC (default: the 6S pack curve); `v_cutoff`
    and `soc0` let the same simulator run single cells and partial charges.
    """
    q, r0, r1, tau1, r2, tau2 = pack.effective(temp_c, cycles)
    h = dt / substeps
    a1 = math.exp(-h / tau1)
    b1 = r1 * (1.0 - a1)
    a2 = math.exp(-h / tau2) if r2 > 0 else 0.0
    b2 = r2 * (1.0 - a2)
    dsoc = h / (3600.0 * q)
    vcut = v_cutoff
    ocv = ocv or _ocv_pack_scalar
    sqrt = math.sqrt

    n = len(power_w)
    v_log = np.empty(n)
    i_log = np.empty(n)
    soc_log = np.empty(n)

    soc, v1, v2 = soc0, 0.0, 0.0
    cutoff_s = None
    k = 0
    for k in range(n):
        p = float(power_w[k])
        v_acc = i_acc = 0.0
        for j in range(substeps):
            e = ocv(soc) - v1 - v2
            disc = e * e - 4.0 * r0 * p
            if disc <= 0.0:
                cutoff_s = (k * substeps + j) * h
                break
            i = (e - sqrt(disc)) / (2.0 * r0)
            v = e - i * r0
            if v < vcut:
                cutoff_s = (k * substeps + j) * h
                break
            soc -= i * dsoc
            v1 = a1 * v1 + b1 * i
            v2 = a2 * v2 + b2 * i
            v_acc += v
            i_acc += i
        if cutoff_s is not None:
            break
        v_log[k] = v_acc / substeps
        i_log[k] = i_acc / substeps
        soc_log[k] = soc
    else:
        k = n

    return {"v": v_log[:k], "i": i_log[:k], "soc": soc_log[:k], "cutoff_s": cutoff_s}
