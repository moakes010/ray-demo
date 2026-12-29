"""
Ray demo on the real Carnegie Mellon eVTOL battery dataset (Bills et al., 2023).

Question: at the end of cruise, how low will the cell voltage sag during landing?

  1. Load cells            one Ray task per cell CSV; missions stay in the object store
  2. Tune the circuit fit  Ray Tune + Optuna choose the circuit structure, time constants
                           and OCV resolution by how well the *physics* predicts landing
                           voltage; ASHA stops weak configs after a few cells
  3. Fit every cycle       ~21,000 per-cycle circuit fits as Ray tasks
  4. Leave-cells-out ML    sklearn on Ray's joblib backend; every prediction comes from
                           a model that never saw that cell
  5. Report                error by test condition, degradation curves, timing

    python demo_cmu.py --data path/to/eVTOL_dataset      # the real CSVs (VAH01.csv ...)
    python cmu_synthetic.py --out synthetic_cmu          # or dry-run on synthetic cells
    python demo_cmu.py --data synthetic_cmu --smoke

Dataset: https://doi.org/10.1184/R1/14226830 (CC-BY-4.0)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import optuna
import pandas as pd
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

import cmu_evtol as cmu
from raytools import RunConfig, banner, chunked, wait_all

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


# ----------------------------------------------------------------------------
# Task bodies (plain functions; Ray-wrapped below)
# ----------------------------------------------------------------------------

def _load(path, every):
    return cmu.load_missions(path, every=every)


def _subsample(missions, step):
    return missions[::step]


def _rows(missions, start, stop, cfg):
    return cmu.rows_for(missions[start:stop], cfg)


def _count(missions):
    return len(missions)


load_cell = ray.remote(_load)
count = ray.remote(_count)
subsample = ray.remote(_subsample)
fit_rows = ray.remote(_rows)


def tune_trial(config, blocks):
    """Score a circuit-fit config by the physics model's landing-voltage error,
    one block of cells at a time, so ASHA can stop weak configs early."""
    errors = []
    for block in blocks:
        for r in cmu.rows_for(block, config):
            errors.append(abs(r["physics"] - r["v_min_landing"]))
        tune.report({"mae_v": float(np.mean(errors)) if errors else 1.0,
                     "cycles_seen": len(errors)})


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
    banner(f"2. Tune the circuit fit: Ray Tune + Optuna, {args.trials} trials")
    # Every k-th cycle of every cell, pulled to the driver (small), grouped into blocks of cells.
    per_cell = ray.get([subsample.remote(r, args.tune_every) for r in cell_refs])
    order = np.random.default_rng(args.seed).permutation(len(per_cell))
    blocks = [sum((per_cell[j] for j in order[k::args.rungs]), []) for k in range(args.rungs)]
    n_cycles = sum(len(b) for b in blocks)

    t0 = time.perf_counter()
    cmu.rows_for(blocks[0], cmu.DEFAULT_CFG)
    serial = (time.perf_counter() - t0) * args.rungs * args.trials

    searcher = OptunaSearch(space=cmu.search_space, metric="mae_v", mode="min",
                            sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True,
                                                               group=True, n_startup_trials=15))
    scheduler = ASHAScheduler(metric="mae_v", mode="min", time_attr="training_iteration",
                              max_t=args.rungs, grace_period=1, reduction_factor=3)
    tuner = tune.Tuner(
        tune.with_resources(tune.with_parameters(tune_trial, blocks=blocks), {"cpu": 1}),
        tune_config=tune.TuneConfig(search_alg=searcher, scheduler=scheduler,
                                    num_samples=args.trials,
                                    max_concurrent_trials=args.concurrency),
        run_config=RunConfig(name="cmu_circuit_fit", storage_path=args.storage),
    )
    t0 = time.perf_counter()
    results = tuner.fit()
    t_ray = time.perf_counter() - t0

    full, curves = [], []
    for r in results:
        df = r.metrics_dataframe
        if r.error or df is None or df.empty:
            continue
        curves.append((df["cycles_seen"].to_numpy(), df["mae_v"].to_numpy()))
        if df["training_iteration"].max() >= args.rungs:
            full.append(r)
    best = min(full, key=lambda r: r.metrics["mae_v"])
    cfg = {k: best.config[k] for k in ["structure", "tau1", "tau2", "n_knots", "smooth"]
           if k in best.config}
    timing["2. circuit tuning"] = (serial, t_ray)
    print(f"   {len(curves)} trials on {n_cycles} cycles, {len(curves) - len(full)} stopped early")
    print(f"   best physics landing-voltage MAE {best.metrics['mae_v'] * 1000:.0f} mV with {cfg}")
    print(f"   serial estimate (no pruning) {serial:.0f} s  ->  Ray Tune {t_ray:.0f} s")
    return cfg, curves, best.metrics["mae_v"]


def stage_fit_all(cell_refs, counts, cfg, args, timing):
    total = sum(counts)
    banner(f"3. Fit all {total} cycles with the tuned config")
    t0 = time.perf_counter()
    _rows(ray.get(cell_refs[0]), 0, args.chunk, cfg)
    serial = (time.perf_counter() - t0) / args.chunk * total

    cfg_ref = ray.put(cfg)
    refs = [fit_rows.remote(ref, s, s + args.chunk, cfg_ref)
            for ref, n in zip(cell_refs, counts) for s in range(0, n, args.chunk)]
    t_ray = wait_all(refs, "fit chunks")
    df = pd.DataFrame([row for part in ray.get(refs) for row in part])
    timing["3. per-cycle fits"] = (serial, t_ray)
    print(f"   {len(df)} rows; serial estimate {serial:.0f} s  ->  Ray {t_ray:.1f} s "
          f"({serial / t_ray:.1f}x)")
    return df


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
# Plot
# ----------------------------------------------------------------------------

FAMILY = {"baseline": "baseline", "cruise": "cruise length", "power": "discharge power",
          "charge": "charging", "chamber": "temperature"}


def family(group):
    return next((v for k, v in FAMILY.items() if group.startswith(k)), "other")


def plot(path, df, curves, best_mae, timing, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#1a1a19", "#6b6a64", "#e4e3dc"
    blue, orange, aqua, yellow, magenta, gray = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                 "#e87ba4", "#b9b8b0")
    fam_color = {"baseline": ink, "cruise length": blue, "discharge power": orange,
                 "charging": aqua, "temperature": yellow, "other": magenta}
    model_color = {"physics": aqua, "ml": blue, "hybrid": orange}
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted, "xtick.color": muted,
        "ytick.color": muted, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": ink, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6,
    })
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle("CMU eVTOL battery dataset on Ray: predicting landing voltage",
                 fontsize=13, fontweight="bold", color=ink, x=0.01, ha="left")

    for a, col, label, title in [
        (ax[0, 0], "v_min_landing", "minimum landing voltage (V)", "Landing margin shrinks with age"),
        (ax[0, 1], "r0", "fitted R0 (ohm)", "Fitted ohmic resistance per cycle"),
    ]:
        seen = set()
        for cell, g in df.sort_values("cycle").groupby("cell"):
            fam = family(g["group"].iloc[0])
            y = g[col].rolling(9, center=True, min_periods=1).median()
            a.plot(g["cycle"], y, color=fam_color[fam], lw=1.2, alpha=0.85,
                   label=None if fam in seen else fam)
            seen.add(fam)
        a.set_xlabel("cycle")
        a.set_ylabel(label)
        a.set_title(title)
    ax[0, 0].legend(frameon=False, title="cell varies", fontsize=8, title_fontsize=8, loc="lower left")

    a = ax[0, 2]
    max_len = max(len(c[0]) for c in curves)
    for x, y in curves:
        done = len(x) == max_len
        a.plot(x, np.array(y) * 1000, color=blue if done else gray, lw=1.0 if done else 0.7,
               alpha=0.8 if done else 0.5)
    a.axhline(best_mae * 1000, color=orange, lw=1.5, ls="--")
    a.text(0.98, best_mae * 1000, f" best {best_mae * 1000:.0f} mV", color=ink, ha="right",
           va="bottom", transform=a.get_yaxis_transform())
    a.set_yscale("log")
    a.set_xlabel("cycles scored so far")
    a.set_ylabel("physics landing-voltage MAE (mV)")
    a.set_title("Ray Tune + Optuna: ASHA stops weak fits (gray)")

    a = ax[1, 0]
    groups = list(table)
    ypos = np.arange(len(groups))
    for j, m in enumerate(["physics", "ml", "hybrid"]):
        a.barh(ypos + (j - 1) * 0.27, [table[g][m] for g in groups], height=0.25,
               color=model_color[m], label=m)
    a.set_yticks(ypos, groups)
    a.invert_yaxis()
    a.set_xlabel("MAE on held-out cells (mV)")
    a.set_title("Error by test condition")
    a.legend(frameon=False, loc="lower right")
    a.grid(axis="y", visible=False)

    a = ax[1, 1]
    y = df["v_min_landing"]
    lo, hi = y.min() - 0.05, y.max() + 0.05
    a.plot([lo, hi], [lo, hi], color=muted, lw=1, ls=":")
    a.scatter(y, df["pred_physics"], s=6, color=aqua, alpha=0.35, label="physics", linewidths=0)
    a.scatter(y, df["pred_hybrid"], s=6, color=orange, alpha=0.35, label="hybrid", linewidths=0)
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel("actual minimum landing voltage (V)")
    a.set_ylabel("predicted (V)")
    a.set_title("Held-out cells: predicted vs actual")
    a.legend(frameon=False, markerscale=3)

    a = ax[1, 2]
    stages = [s for s, (serial, _) in timing.items() if serial is not None]
    ypos = np.arange(len(stages))
    serial_t = [timing[s][0] for s in stages]
    ray_t = [timing[s][1] for s in stages]
    a.barh(ypos + 0.2, serial_t, height=0.38, color=gray, label="serial (estimated)")
    a.barh(ypos - 0.2, ray_t, height=0.38, color=blue, label="Ray")
    for y0, s, r in zip(ypos, serial_t, ray_t):
        a.text(max(s, r), y0, f"  {s / r:.1f}x", va="center", color=ink)
    a.set_yticks(ypos, stages)
    a.invert_yaxis()
    a.set_xlim(0, max(serial_t + ray_t) * 1.25)
    a.set_xlabel("wall-clock seconds")
    a.set_title("Serial vs Ray, per stage")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    a.grid(axis="y", visible=False)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with the cell CSVs (VAH01.csv, ...)")
    p.add_argument("--address", default=None, help="Ray cluster address (default: local)")
    p.add_argument("--storage", default=None, help="Ray Tune storage path (shared on multi-node)")
    p.add_argument("--every", type=int, default=1, help="use every k-th cycle (1 = all)")
    p.add_argument("--tune-every", type=int, default=10, help="cycle stride for tuning trials")
    p.add_argument("--rungs", type=int, default=4, help="blocks of cells per trial (ASHA rungs)")
    p.add_argument("--trials", type=int, default=120)
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--chunk", type=int, default=100, help="cycles per fitting task")
    p.add_argument("--search-iter", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.every, args.tune_every, args.rungs = 5, 4, 3
        args.trials, args.chunk, args.search_iter = 20, 25, 3
    return args


def main():
    args = parse_args()
    data_dir = os.path.abspath(args.data)
    paths = cmu.find_cells(data_dir)
    if not paths:
        raise SystemExit(f"no cell CSVs found in {data_dir}")

    # The data folder is read by path, so on a multi-node cluster it must be on shared storage.
    ctx = ray.init(address=args.address,
                   runtime_env={"working_dir": HERE,
                                "excludes": ["*.png", "*.json", "__pycache__", "*.csv"]})
    dashboard = getattr(ctx, "dashboard_url", None)
    print(f"Ray: {int(ray.cluster_resources().get('CPU', 0))} CPUs"
          + (f", dashboard http://{dashboard}" if dashboard else ""))

    timing = {}
    t_start = time.perf_counter()
    cell_refs, counts = stage_load(paths, args, timing)
    cfg, curves, best_mae = stage_tune(cell_refs, args, timing)
    df = stage_fit_all(cell_refs, counts, cfg, args, timing)
    df = stage_models(df, args, timing)
    table = report(df)

    plot(os.path.join(os.getcwd(), "cmu_results.png"), df, curves, best_mae, timing, table)
    df.to_csv(os.path.join(os.getcwd(), "cmu_cycle_table.csv"), index=False)
    with open(os.path.join(os.getcwd(), "cmu_results.json"), "w") as f:
        json.dump({"best_config": cfg, "physics_tune_mae_v": best_mae, "mae_mv_by_condition": table,
                   "timing_s": {k: {"serial_estimate": s, "ray": r} for k, (s, r) in timing.items()},
                   "total_s": time.perf_counter() - t_start}, f, indent=2)
    print(f"\nDone in {time.perf_counter() - t_start:.0f} s. "
          "Wrote cmu_results.png, cmu_results.json, cmu_cycle_table.csv")


if __name__ == "__main__":
    main()
