"""
Write synthetic cells in the CMU eVTOL dataset's CSV schema.

Lets you dry-run demo_cmu.py before downloading the real data. Each cell follows
its row of the paper's test matrix (cruise length, power, charge rate and
voltage, chamber temperature), with resistance growth and capacity fade that
depend on those conditions. The physics is illustrative, not fit to the paper.

    python -m uav_battery.cmu_synthetic --out synthetic_cmu --cycles 150
"""
from __future__ import annotations

import argparse
import os
from functools import partial

import numpy as np
import pandas as pd

from uav_battery.battery import PackParams, _ocv_pack_scalar, simulate_power
from uav_battery.cmu import BASELINE_MISSION, CELL_CAPACITY_AH, CELL_GROUP, V_MIN


CELL_OCV = partial(_ocv_pack_scalar, n_cells=1)        # single-cell open-circuit voltage


def conditions(group):
    """(cruise_s, power_scale, chamber_c, charge_c_rate, soc0, aging_scale) per test group."""
    c = dict(cruise_s=800, power=1.0, chamber=25.0, c_rate=1.0, soc0=1.0, aging=1.0)
    if group == "cruise 1000 s":
        c.update(cruise_s=1000, aging=1.1)
    elif group == "cruise 400 s":
        c.update(cruise_s=400, aging=0.8)
    elif group == "cruise 600 s":
        c.update(cruise_s=600, aging=0.9)
    elif group == "power -10%":
        c.update(power=0.9, aging=0.9)
    elif group == "power -20%":
        c.update(power=0.8, aging=0.8)
    elif group == "charge C/2":
        c.update(c_rate=0.5, aging=0.8)
    elif group == "charge 1.5C":
        c.update(c_rate=1.5, aging=1.5)
    elif group == "charge to 4.0 V":
        c.update(soc0=0.85, aging=0.6)
    elif group == "charge to 4.1 V":
        c.update(soc0=0.93, aging=0.8)
    elif group.startswith("chamber"):
        temp = float(group.split()[1])
        c.update(chamber=temp, aging=1.0 + 0.03 * (temp - 25.0))
    return c


def mission_power(cond):
    (_, p_to, t_to), (_, p_cr, _), (_, p_ld, t_ld) = BASELINE_MISSION
    s = cond["power"]
    return np.concatenate([np.full(t_to, p_to * s), np.full(cond["cruise_s"], p_cr * s),
                           np.full(t_ld, p_ld * s)])


def thermal(i, r_total, t_amb, dt=1.0, heat_capacity=45.0, tau=400.0):
    temp = np.empty(len(i))
    T = t_amb
    for k, ik in enumerate(i):
        T += dt * (ik * ik * r_total / heat_capacity - (T - t_amb) / tau)
        temp[k] = T
    return temp


def write_cell(cell, out_dir, n_cycles, seed):
    rng = np.random.default_rng(seed)
    cond = conditions(CELL_GROUP[cell])
    spread = rng.normal(1.0, 0.05)
    power = mission_power(cond)
    edges_s = np.cumsum([BASELINE_MISSION[0][2], cond["cruise_s"]])
    rows, t0 = [], 0.0

    def emit(t, v, i_a, e_dis, q_dis, e_chg, q_chg, temp, cyc, ns):
        # Two quirks of the real files: discharge counters run negative, and cycleNumber
        # restarts partway through, so one number covers several flights.
        rows.append((t, v, i_a * 1000.0, e_chg, q_chg, -e_dis, -q_dis, temp, cyc % 50, ns))

    for n in range(1, n_cycles + 1):
        age = cond["aging"] * spread * n
        pack = PackParams(capacity_ah=CELL_CAPACITY_AH * (1 - 2.5e-4 * age - 4e-7 * age * age),
                          r0=0.018 * (1 + 8e-4 * age), r1=0.012 * (1 + 8e-4 * age), tau1=20.0,
                          r2=0.010 * (1 + 1.2e-3 * age), tau2=300.0)
        sim = simulate_power(pack, power, cond["chamber"], substeps=5, soc0=cond["soc0"],
                             ocv=CELL_OCV, v_cutoff=V_MIN)
        v, i = sim["v"], sim["i"]
        if len(v) < edges_s[1] + 20:
            break                                              # end of life
        temp = thermal(i, pack.r0 + pack.r1 + pack.r2, cond["chamber"])
        e_cum = np.cumsum(v * i) / 3600.0
        q_cum = np.cumsum(i) / 3.6                             # mAh
        for k in range(0, len(v), 2):                          # logged every 2 s
            ns = 4 + int(k >= edges_s[0]) + int(k >= edges_s[1])
            emit(t0 + k, v[k] + rng.normal(0, 0.002), -i[k], e_cum[k], q_cum[k], 0.0, 0.0,
                 temp[k] + rng.normal(0, 0.1), n, ns)
        t0 += len(v)
        e_d, q_d = e_cum[-1], q_cum[-1]

        for k in range(0, 900, 60):                            # rest
            emit(t0 + k, v[-1] + 0.25, 0.0, e_d, q_d, 0.0, 0.0, cond["chamber"], n, 7)
        t0 += 900
        i_chg = cond["c_rate"] * CELL_CAPACITY_AH              # CC charge, coarsely logged
        chg_s = int(3600 * q_d / 1000.0 / i_chg) + 600
        for k in range(0, chg_s, 60):
            q_c = min(i_chg * k / 3.6, q_d)
            emit(t0 + k, 3.9 + 0.25 * k / chg_s, -(-i_chg), e_d, q_d, q_c * 3.8 / 1000.0, q_c,
                 cond["chamber"] + 2.0, n, 0)
        t0 += chg_s

        if n % 50 == 0:                                        # C/5 reference test (truncated)
            for k in range(0, 3600, 60):
                emit(t0 + k, 4.1 - 0.4 * k / 3600, -0.6, e_d + 0.6 * 3.9 * k / 3.6e6 * 1000,
                     q_d + 0.6 * k / 3.6, 0.0, 0.0, cond["chamber"], n, 3)
            t0 += 3600

    cols = ["time_s", "Ecell_V", "I_mA", "EnergyCharge_W_h", "QCharge_mA_h",
            "EnergyDischarge_W_h", "QDischarge_mA_h", "Temperature__C", "cycleNumber", "Ns"]
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(out_dir, f"{cell}.csv"), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="synthetic_cmu")
    p.add_argument("--cycles", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for k, cell in enumerate(sorted(CELL_GROUP)):
        write_cell(cell, args.out, args.cycles, args.seed * 100 + k)
        print(f"wrote {cell} ({CELL_GROUP[cell]})")


if __name__ == "__main__":
    main()
