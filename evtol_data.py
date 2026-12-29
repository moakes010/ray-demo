"""
Loader for the CMU eVTOL battery dataset.

    Bills, Sripad, Fredericks, Guttenberg, Charles, Frank, Viswanathan,
    "A battery dataset for electric vertical takeoff and landing aircraft,"
    Scientific Data 10, 344 (2023). https://doi.org/10.1038/s41597-023-02180-5
    Data: https://doi.org/10.1184/R1/14226830 (CMU KiltHub, CC-BY-4.0)

22 Sony-Murata VTC6 18650 cells (3.0 Ah) cycled on an eVTOL mission:
takeoff 54 W for 75 s, cruise 16 W for 800 s, landing 54 W for 105 s, then
rest, CC-CV charge, rest; a C/5 reference test every 50 cycles. Cells vary
one factor at a time (cruise length, power, charge rate, charge voltage,
chamber temperature).

Per-cell CSVs have columns time_s, Ecell_V, I_mA (positive = charge),
EnergyCharge_W_h, QCharge_mA_h, EnergyDischarge_W_h, QDischarge_mA_h,
Temperature__C, cycleNumber, Ns (cycle segment).

This loader does not rely on the Ns codes or on a fixed sampling rate: it
finds missions and reference tests from the current and power traces.
"""
from __future__ import annotations

import glob
import json
import os
import urllib.request

import numpy as np
import pandas as pd

FIGSHARE_ARTICLE = 14226830
COLUMNS = ["time_s", "Ecell_V", "I_mA", "Temperature__C", "cycleNumber"]

CELL_CAPACITY_AH = 3.0
V_MIN = 2.5                    # discharge cutoff used in the experiments
LANDING_PLAN_S = 105.0         # landing duration in the published mission profile


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------

def download(dest="evtol_data", cells=None):
    """
    Download the dataset from figshare (about 1.6 GB for all cells).
    `cells` limits it to some cells, e.g. ["VAH01", "VAH11"].
    """
    os.makedirs(dest, exist_ok=True)
    url = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}/files?page_size=100"
    with urllib.request.urlopen(url) as r:
        files = json.load(r)
    for f in files:
        name = f["name"]
        if cells and not any(name.startswith(c) for c in cells) and name != "README.txt":
            continue
        path = os.path.join(dest, name)
        if os.path.exists(path) and os.path.getsize(path) == f["size"]:
            continue
        print(f"downloading {name} ({f['size'] / 1e6:.0f} MB)")
        urllib.request.urlretrieve(f["download_url"], path)
    return dest


def cell_files(data_dir):
    """Map cell id -> (raw csv, impedance csv or None)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        base = os.path.basename(path)[:-4]
        if base.endswith("_impedance"):
            continue
        imp = os.path.join(data_dir, f"{base}_impedance.csv")
        out[base] = (path, imp if os.path.exists(imp) else None)
    return out


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------

def read_cell(path):
    df = pd.read_csv(path, usecols=lambda c: c in COLUMNS)
    df = df.dropna(subset=["time_s", "Ecell_V", "I_mA"]).sort_values("time_s", kind="stable")
    return df.reset_index(drop=True)


def _runs(mask):
    """Start/end (exclusive) indices of contiguous True runs."""
    m = np.concatenate(([False], mask, [False]))
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _resample_1hz(t, *series):
    tt = np.arange(t[0], t[-1] + 1e-9, 1.0)
    return (tt, *[np.interp(tt, t, s) for s in series])


def ocv_table(df, r_guess=0.02, n_grid=101):
    """
    Pseudo-OCV curve from the first C/5 reference discharge: a long, low-current
    discharge (0.3-1.0 A) starting from full charge. Voltage is corrected by
    I * r_guess. Returns (soc_grid, ocv) with ocv increasing in SOC.
    """
    t = df["time_s"].to_numpy()
    v = df["Ecell_V"].to_numpy()
    i_dis = -df["I_mA"].to_numpy() / 1000.0            # discharge positive
    slow = (i_dis > 0.3) & (i_dis < 1.0)

    for a, b in _runs(slow):
        if t[b - 1] - t[a] < 1800:                     # need a sustained slow discharge
            continue
        # Integrate from the start of this test to the 2.5 V floor or the next charge.
        start = a
        end = start
        while end < len(t) and i_dis[end] > -0.05 and v[end] > V_MIN + 0.05:
            end += 1
        seg = slice(start, end)
        dt = np.diff(t[seg], prepend=t[start])
        ah = np.cumsum(np.clip(i_dis[seg], 0, None) * dt) / 3600.0
        if ah[-1] < 0.5 * CELL_CAPACITY_AH:
            continue
        keep = slow[seg]
        soc = 1.0 - ah[keep] / ah[-1]
        ocv = v[seg][keep] + i_dis[seg][keep] * r_guess
        grid = np.linspace(0.0, 1.0, n_grid)
        order = np.argsort(soc)
        table = np.interp(grid, soc[order], ocv[order])
        return grid, np.maximum.accumulate(table), float(ah[-1])
    raise ValueError("no C/5 reference discharge found for the OCV curve")


def _phases(p, t):
    """Split a mission discharge into takeoff / cruise / landing by power level."""
    hi, lo = np.percentile(p, 95), np.percentile(p, 20)
    if hi < 1.8 * lo:
        return None
    high = p > 0.5 * (hi + lo)
    runs = _runs(high)
    if len(runs) < 2:
        return None
    (a0, b0), (a1, b1) = runs[0], runs[-1]
    if a0 > 5:                                          # mission must start with takeoff
        return None
    takeoff, cruise, landing = (a0, b0), (b0, a1), (a1, b1)
    dur = lambda s: t[s[1] - 1] - t[s[0]] if s[1] > s[0] else 0.0
    if not (30 <= dur(takeoff) <= 200 and 100 <= dur(cruise) <= 2500 and dur(landing) >= 5):
        return None
    return takeoff, cruise, landing


def extract_missions(df, ocv, cell):
    """
    All mission discharges in one cell's record, resampled to 1 Hz.
    Each mission carries the resting voltage before it, for its starting SOC.
    """
    soc_grid, ocv_vals = ocv[0], ocv[1]
    t = df["time_s"].to_numpy()
    v = df["Ecell_V"].to_numpy()
    i_dis = -df["I_mA"].to_numpy() / 1000.0
    temp = df["Temperature__C"].to_numpy() if "Temperature__C" in df else np.full(len(t), np.nan)
    cyc = df["cycleNumber"].to_numpy() if "cycleNumber" in df else np.zeros(len(t))

    missions, skipped = [], 0
    for a, b in _runs(i_dis > 0.5):                     # mission currents are several amps
        dur = t[b - 1] - t[a]
        if dur < 150 or dur > 3000:
            continue
        tt, vv, ii, TT = _resample_1hz(t[a:b], v[a:b], i_dis[a:b], temp[a:b])
        ph = _phases(vv * ii, tt)
        if ph is None:
            skipped += 1
            continue
        rest = slice(max(a - 200, 0), a)
        resting = np.abs(i_dis[rest]) < 0.05
        if resting.sum() < 3:
            skipped += 1
            continue
        v_rest = float(np.median(v[rest][resting][-10:]))
        soc0 = float(np.interp(v_rest, ocv_vals, soc_grid))
        missions.append({
            "cell": cell, "cycle": int(np.median(cyc[a:b])), "t0": float(t[a]),
            "v": vv.astype(np.float32), "i": ii.astype(np.float32), "temp": TT.astype(np.float32),
            "takeoff": ph[0], "cruise": ph[1], "landing": ph[2],
            "v_rest": v_rest, "soc0": soc0,
            "ended_at_cutoff": bool(vv[-1] <= V_MIN + 0.03),
        })
    return missions, skipped


def read_impedance(path):
    """Measured DC resistance vs cycle, as provided in the dataset's impedance files."""
    if path is None:
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_cell(cell, raw_path, imp_path=None):
    """Everything the pipeline needs from one cell. One Ray task per cell."""
    df = read_cell(raw_path)
    soc_grid, ocv_vals, q_rpt = ocv_table(df)
    missions, skipped = extract_missions(df, (soc_grid, ocv_vals), cell)
    temps = np.concatenate([m["temp"][:30] for m in missions]) if missions else np.array([np.nan])
    return {
        "cell": cell,
        "ocv": (soc_grid, ocv_vals),
        "capacity_rpt_ah": q_rpt,
        "missions": missions,
        "skipped": skipped,
        "impedance": read_impedance(imp_path),
        # Inferred operating conditions (the loader does not hardcode the condition table).
        "cruise_s": float(np.median([m["cruise"][1] - m["cruise"][0] for m in missions])) if missions else np.nan,
        "takeoff_w": float(np.median([np.median((m["v"] * m["i"])[slice(*m["takeoff"])]) for m in missions])) if missions else np.nan,
        "start_temp_c": float(np.nanmedian(temps)),
        "cycles": int(max(m["cycle"] for m in missions)) if missions else 0,
    }
