"""
Ray demo on the real Carnegie Mellon eVTOL battery dataset (Bills et al., 2023).

Question: at the end of cruise, how low will the cell voltage sag during landing?

  1. Load cells            one Ray task per cell CSV; missions stay in the object store
  2. Tune the circuit fit  Optuna chooses the circuit structure, time constants and OCV
                           resolution by how well the *physics* predicts landing voltage;
                           candidate batches are sent to the cells
  3. Fit every cycle       ~21,000 per-cycle circuit fits as Ray tasks
  4. Leave-cells-out ML    sklearn on Ray's joblib backend; every prediction comes from
                           a model that never saw that cell
  5. Report                error by test condition, degradation curves, timing

    python -m uav_battery.demo_cmu --data path/to/eVTOL_dataset    # the real CSVs (VAH01.csv ...)
    python -m uav_battery.cmu_synthetic --out synthetic_cmu        # or dry-run on synthetic cells
    python -m uav_battery.demo_cmu --data synthetic_cmu --smoke

Dataset: https://doi.org/10.1184/R1/14226830 (CC-BY-4.0)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import ray

from uav_battery import cmu
from uav_battery.plots import plot_cmu
from uav_battery.raytools import banner, connect, search_in_place, wait_all

SKIP_PENALTY_V = 1.0      # a config that cannot fit a cycle is charged this error for it


# ----------------------------------------------------------------------------
# Task bodies (plain functions; Ray-wrapped below)
# ----------------------------------------------------------------------------

def _load(path, every):
    return cmu.load_missions(path, every=every)


def _score(configs, step, *cells):
    """Physics landing-voltage error of each config on every `step`-th cycle of these cells."""
    out = np.zeros((len(configs), 2))
    for missions in cells:
        subset = missions[::step]
        for j, cfg in enumerate(configs):
            rows, skipped = cmu.rows_for(subset, cfg)
            errors = sum(abs(r["physics"] - r["v_min_landing"]) for r in rows)
            out[j] += (errors + SKIP_PENALTY_V * len(skipped), len(subset))
    return out


def _rows(missions, start, stop, cfg):
    return cmu.rows_for(missions[start:stop], cfg)


def _count(missions):
    return len(missions)


_task = ray.remote(num_cpus=1, max_retries=3)
load_cell = _task(_load)
count = _task(_count)
score_cells = _task(_score)
fit_rows = _task(_rows)


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------

def stage_load(paths, args, timing):
    banner(f"1. Load {len(paths)} cells")
    t0 = time.perf_counter()
    first = _load(paths[0], args.every)
    serial = (time.perf_counter() - t0) * len(paths)
    refs = [load_cell.remote(p, args.every) for p in paths]
    t_ray = wait_all(refs, "cells")
    counts = ray.get([count.remote(r) for r in refs])
    timing["1. load"] = (serial, t_ray)
    print(f"   {sum(counts)} mission cycles (first cell: {len(first)}); "
          f"serial estimate {serial:.1f} s  ->  Ray {t_ray:.1f} s ({serial / t_ray:.1f}x)")
    return refs, counts


def stage_tune(cell_refs, args, timing):
    banner(f"2. Tune the circuit fit: {args.trials} candidates, every {args.tune_every}th cycle")
    t0 = time.perf_counter()
    _score([cmu.DEFAULT_CFG], args.tune_every, ray.get(cell_refs[0]))
    serial = (time.perf_counter() - t0) * len(cell_refs) * args.trials

    t0 = time.perf_counter()
    study = search_in_place(
        cmu.search_space,
        lambda configs, refs: score_cells.remote(configs, args.tune_every, *refs),
        cell_refs, args.trials, batch=args.batch, seed=args.seed)
    t_ray = time.perf_counter() - t0
    timing["2. circuit tuning"] = (serial, t_ray)
    print(f"   best physics landing-voltage MAE {study.best_value * 1000:.0f} mV with {study.best_params}")
    print(f"   serial estimate {serial:.1f} s  ->  Ray {t_ray:.1f} s ({serial / t_ray:.1f}x)")
    return dict(study.best_params), [t.value for t in study.trials], study.best_value


def stage_fit_all(cell_refs, counts, cfg, args, timing):
    total = sum(counts)
    banner(f"3. Fit all {total} cycles with the tuned config")
    t0 = time.perf_counter()
    _rows(ray.get(cell_refs[0]), 0, args.chunk, cfg)
    serial = (time.perf_counter() - t0) / min(args.chunk, counts[0]) * total

    cfg_ref = ray.put(cfg)
    refs = [fit_rows.remote(ref, s, s + args.chunk, cfg_ref)
            for ref, n in zip(cell_refs, counts) for s in range(0, n, args.chunk)]
    t_ray = wait_all(refs, "fit chunks")
    parts = ray.get(refs)
    df = pd.DataFrame([row for rows, _ in parts for row in rows])
    skipped = [s for _, sk in parts for s in sk]
    timing["3. per-cycle fits"] = (serial, t_ray)
    print(f"   {len(df)} rows; serial estimate {serial:.0f} s  ->  Ray {t_ray:.1f} s "
          f"({serial / t_ray:.1f}x)")
    if skipped:
        print(f"   WARNING: {len(skipped)} of {total} cycles could not be fitted, for example:")
        for cell, cycle, reason in skipped[:5]:
            print(f"     {cell} cycle {cycle}: {reason}")
        if len(skipped) > args.max_skipped * total:
            raise SystemExit(f"more than {args.max_skipped:.0%} of cycles were skipped; stopping")
    return df, skipped


def stage_models(df, args, timing):
    banner("4. Leave-cells-out models on Ray's joblib backend")
    import joblib
    from ray.util.joblib import register_ray

    register_ray()
    t0 = time.perf_counter()
    with joblib.parallel_backend("ray"):
        pred = cmu.leave_cells_out_predictions(df, n_iter=args.search_iter, n_jobs=-1,
                                               seed=args.seed)
    t_ray = time.perf_counter() - t0
    timing["4. sklearn"] = (None, t_ray)
    for name, p in pred.items():
        df[f"pred_{name}"] = p
    y = df["v_min_landing"].to_numpy()
    print(f"   {t_ray:.0f} s. Landing minimum-voltage MAE over all held-out cells:")
    for name, p in pred.items():
        print(f"     {name:8s} {np.mean(np.abs(p - y)) * 1000:6.1f} mV")
    return df


def report(df):
    banner("5. Error by test condition (held-out cells, mV)")
    rows = {}
    for group, g in df.groupby("group"):
        y = g["v_min_landing"].to_numpy()
        rows[group] = {m: float(np.mean(np.abs(g[f"pred_{m}"] - y)) * 1000)
                       for m in ["physics", "ml", "hybrid"]}
        rows[group]["cells"] = int(g["cell"].nunique())
    print(f"   {'condition':17s}{'cells':>6s}{'physics':>9s}{'ml':>8s}{'hybrid':>8s}")
    for group, r in rows.items():
        print(f"   {group:17s}{r['cells']:6d}{r['physics']:9.1f}{r['ml']:8.1f}{r['hybrid']:8.1f}")
    return rows


# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with the cell CSVs (VAH01.csv, ...)")
    p.add_argument("--address", default=None, help="Ray cluster address (default: local)")
    p.add_argument("--every", type=int, default=1, help="use every k-th cycle (1 = all)")
    p.add_argument("--tune-every", type=int, default=10, help="cycle stride for tuning trials")
    p.add_argument("--trials", type=int, default=120, help="candidate circuit fits to score")
    p.add_argument("--batch", type=int, default=12, help="candidates per round of the search")
    p.add_argument("--max-skipped", type=float, default=0.02,
                   help="stop if more than this fraction of cycles cannot be fitted")
    p.add_argument("--chunk", type=int, default=100, help="cycles per fitting task")
    p.add_argument("--search-iter", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.every, args.tune_every = 5, 4
        args.trials, args.chunk, args.search_iter = 36, 25, 3
    return args


def main():
    args = parse_args()
    data_dir = os.path.abspath(args.data)
    paths = cmu.find_cells(data_dir)
    if not paths:
        raise SystemExit(f"no cell CSVs found in {data_dir}")

    # The data folder is read by path, so on a multi-node cluster it must be on shared storage.
    cluster = connect(args.address)

    timing = {}
    t_start = time.perf_counter()
    cell_refs, counts = stage_load(paths, args, timing)
    cfg, trial_mae, best_mae = stage_tune(cell_refs, args, timing)
    df, skipped = stage_fit_all(cell_refs, counts, cfg, args, timing)
    df = stage_models(df, args, timing)
    table = report(df)

    plot_cmu("cmu_results.png", df, trial_mae, timing, table)
    df.to_csv("cmu_cycle_table.csv", index=False)
    with open("cmu_results.json", "w") as f:
        json.dump({"cluster": cluster, "cycles": len(df), "cycles_skipped": len(skipped),
                   "best_config": cfg, "physics_tune_mae_v": best_mae, "mae_mv_by_condition": table,
                   "timing_s": {k: {"serial_estimate": s, "ray": r} for k, (s, r) in timing.items()},
                   "total_s": time.perf_counter() - t_start}, f, indent=2)
    print(f"\nDone in {time.perf_counter() - t_start:.0f} s. "
          "Wrote cmu_results.png, cmu_results.json, cmu_cycle_table.csv")


if __name__ == "__main__":
    main()
