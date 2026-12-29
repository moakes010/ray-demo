"""
UAV battery endurance, distributed with Ray.

Every stage of the pipeline is a different Ray pattern:

  1. Fleet simulation      Ray tasks; results stay in the object store
  2. Model identification  Ray Tune + OptunaSearch (define-by-run) + ASHA early stopping
  3. Feature extraction    Ray tasks that take object refs directly (no driver round trip)
  4. Remaining-time models sklearn RandomizedSearchCV on Ray's joblib backend
  5. Monte Carlo stress    Ray tasks flying fresh missions per scenario

    python demo.py                   # local Ray, all cores
    python demo.py --smoke           # small, fast run to check the setup
    python demo.py --address auto    # attach to a running cluster (e.g., KubeRay)

Outputs: demo_results.png and demo_results.json in the current directory.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import optuna
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

import identify
import missions
import predict
from battery import TRUE_PACK
from raytools import RunConfig, banner, chunked, wait_all

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


# ----------------------------------------------------------------------------
# Ray tasks
# ----------------------------------------------------------------------------

def _simulate(plan, substeps):
    """Fly a batch of missions. Batching keeps per-task overhead small."""
    return missions.run_mission_batch(plan, substeps)


def _featurize(pack, logs, n_snap, seed):
    """When called as a task with an ObjectRef, Ray resolves `logs` on the worker."""
    X, y, phys, groups = predict.build_dataset(pack, logs, n_snap, seed)
    scenario_of = {log["seed"]: log["scenario"] for log in logs}
    scenarios = np.array([scenario_of[g] for g in groups], dtype=object)
    return X, y, phys, groups, scenarios


def _evaluate(pack, model_sets, plan, n_snap, seed, substeps):
    """Fly fresh missions and score every predictor on them."""
    logs = missions.run_mission_batch(plan, substeps)
    X, y, phys, _ = predict.build_dataset(pack, logs, n_snap, seed)
    out = {"y": y}
    if len(y):
        out["physics"] = np.abs(phys - y)
        for tag, models in model_sets.items():
            preds = predict.predict_all(models, X, phys)
            out[f"{tag}/ml"] = np.abs(preds["ml"] - y)
            out[f"{tag}/hybrid"] = np.abs(preds["hybrid"] - y)
    return plan[0][1], out


def _endurance(logs):
    return [(log["scenario"], log["cutoff_s"] / 60.0) for log in logs]


# Same functions, as Ray tasks. The plain versions give the serial baselines.
simulate_chunk = ray.remote(_simulate)
featurize_chunk = ray.remote(_featurize)
evaluate_chunk = ray.remote(_evaluate)
endurance_chunk = ray.remote(_endurance)


def fit_trial(config, blocks):
    """Ray Tune trainable: score one candidate circuit on blocks of flights,
    reporting after each block so ASHA can stop weak candidates early."""
    pack = identify.config_to_pack(config)
    errors = []
    for block in blocks:
        errors.extend(identify.voltage_rmse(pack, log) for log in block)
        tune.report({"rmse": float(np.mean(errors)), "flights_seen": len(errors)})


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------

def stage_fleet(args, timing):
    banner(f"1. Simulate {args.flights} flights across the fleet envelope")
    plan = missions.fleet_plan(args.flights, args.seed)
    chunks = chunked(plan, args.chunk)

    t0 = time.perf_counter()                     # serial baseline: one chunk, extrapolated
    _simulate(chunks[0], args.substeps)
    serial = (time.perf_counter() - t0) * len(chunks)

    refs = [simulate_chunk.remote(c, args.substeps) for c in chunks]
    t_ray = wait_all(refs, "flights")
    timing["1. fleet sim"] = (serial, t_ray)
    print(f"   serial estimate {serial:.1f} s  ->  Ray {t_ray:.1f} s  ({serial / t_ray:.1f}x)")
    print("   flight logs are still in the object store; nothing came back to the driver")
    return refs


def stage_fit(fleet_refs, args, timing):
    banner(f"2. Identify the circuit: Ray Tune + Optuna, {args.trials} trials")
    logs = []
    for ref in fleet_refs:                       # pull only the subset the fit needs
        logs.extend(ray.get(ref))
        if len(logs) >= args.fit_flights:
            break
    logs = logs[:args.fit_flights]
    blocks = [logs[k::args.rungs] for k in range(args.rungs)]   # each block mixes scenarios

    t0 = time.perf_counter()
    for log in logs:                             # cost of one full trial, run serially
        identify.voltage_rmse(TRUE_PACK, log)
    serial = (time.perf_counter() - t0) * args.trials

    # With a define-by-run space, metric/mode go on the searcher, not on TuneConfig
    # (per the OptunaSearch docs). ASHA gets its own copy.
    searcher = OptunaSearch(
        space=identify.search_space,
        metric="rmse",
        mode="min",
        sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True,
                                           n_startup_trials=20),
    )
    scheduler = ASHAScheduler(metric="rmse", mode="min", time_attr="training_iteration",
                              max_t=args.rungs, grace_period=2, reduction_factor=3)
    trainable = tune.with_resources(tune.with_parameters(fit_trial, blocks=blocks), {"cpu": 1})
    tuner = tune.Tuner(
        trainable,
        tune_config=tune.TuneConfig(
            search_alg=searcher, scheduler=scheduler,
            num_samples=args.trials, max_concurrent_trials=args.concurrency,
        ),
        run_config=RunConfig(name="battery_ecm_fit", storage_path=args.storage),
    )
    t0 = time.perf_counter()
    results = tuner.fit()
    t_ray = time.perf_counter() - t0

    full, curves = [], []
    for r in results:
        if r.error or r.metrics_dataframe is None or r.metrics_dataframe.empty:
            continue
        df = r.metrics_dataframe
        curves.append((df["flights_seen"].to_numpy(), df["rmse"].to_numpy()))
        if df["training_iteration"].max() >= args.rungs:
            full.append(r)
    best = min(full, key=lambda r: r.metrics["rmse"])
    pack = identify.config_to_pack(best.config)

    pruned = len(curves) - len(full)
    timing["2. model fit"] = (serial, t_ray)
    print(f"   {len(curves)} trials, {pruned} stopped early by ASHA; best rmse {best.metrics['rmse']:.3f} V")
    print(f"   serial estimate (no pruning) {serial:.1f} s  ->  Ray Tune {t_ray:.1f} s")
    print("   best config vs fleet nominal:")
    for key in ["structure", "capacity_ah", "r0", "r1", "tau1", "r2", "tau2", "temp_coeff",
                "cold_capacity_loss"]:
        got = best.config.get(key, "-")
        true = "2rc" if key == "structure" else getattr(TRUE_PACK, key)
        fmt = (lambda x: f"{x:.4g}" if isinstance(x, float) else str(x))
        print(f"     {key:19s} {fmt(got):>9s}   (true {fmt(true)})")
    return pack, best.config, curves, best.metrics["rmse"]


def stage_features(pack, fleet_refs, args, timing):
    banner("3. Build remaining-time snapshots from every flight")
    t0 = time.perf_counter()
    _featurize(pack, ray.get(fleet_refs[0]), args.snapshots, args.seed)
    serial = (time.perf_counter() - t0) * len(fleet_refs)

    pack_ref = ray.put(pack)                     # one copy in the object store, shared by all tasks
    refs = [featurize_chunk.remote(pack_ref, ref, args.snapshots, args.seed + k)
            for k, ref in enumerate(fleet_refs)]
    t_ray = wait_all(refs, "feature chunks")
    parts = ray.get(refs)
    X, y, phys, groups, scenarios = (np.concatenate([p[j] for p in parts]) for j in range(5))
    timing["3. features"] = (serial, t_ray)
    print(f"   {len(y)} snapshots; serial estimate {serial:.1f} s  ->  Ray {t_ray:.1f} s "
          f"({serial / t_ray:.1f}x)")
    return X, y, phys, groups, scenarios


def stage_models(X, y, phys, groups, scenarios, args, timing):
    banner("4. Tune sklearn models on Ray's joblib backend")
    import joblib
    from ray.util.joblib import register_ray

    register_ray()
    n_fits = 2 * args.search_iter * 5
    t0 = time.perf_counter()
    with joblib.parallel_backend("ray"):
        fleet = predict.fit_models(X, y, phys, groups, n_iter=args.search_iter, n_jobs=-1,
                                   seed=args.seed)
        nominal = scenarios == "nominal"
        nominal_only = predict.fit_models(X[nominal], y[nominal], phys[nominal], groups[nominal],
                                          n_iter=args.search_iter, n_jobs=-1, seed=args.seed)
    t_ray = time.perf_counter() - t0
    timing["4. sklearn search"] = (None, t_ray)
    print(f"   2 x {n_fits} cross-validation fits in {t_ray:.1f} s")
    print(f"   fleet-trained CV MAE: ml {fleet['cv_mae']['ml']:.0f} s, "
          f"hybrid {fleet['cv_mae']['hybrid']:.0f} s")
    return {"fleet": fleet, "nominal-only": nominal_only}


def stage_stress(pack, model_sets, args, timing):
    n_total = args.eval_flights * len(missions.SCENARIOS)
    banner(f"5. Monte Carlo stress test: {n_total} fresh flights")
    pack_ref, models_ref = ray.put(pack), ray.put(model_sets)

    t0 = time.perf_counter()
    probe_plan = missions.scenario_plan("nominal", args.chunk, 99_999)
    _evaluate(pack, model_sets, probe_plan, args.snapshots, 0, args.substeps)
    serial = (time.perf_counter() - t0) * (n_total / args.chunk)

    refs = []
    for k, scenario in enumerate(missions.SCENARIOS):
        plan = missions.scenario_plan(scenario, args.eval_flights, 50_000 + k)
        refs += [evaluate_chunk.remote(pack_ref, models_ref, c, args.snapshots, args.seed + j,
                                       args.substeps)
                 for j, c in enumerate(chunked(plan, args.chunk))]
    t_ray = wait_all(refs, "evaluation chunks")
    timing["5. stress test"] = (serial, t_ray)

    table = {}
    for scenario, out in ray.get(refs):
        agg = table.setdefault(scenario, {})
        for key, errs in out.items():
            agg.setdefault(key, []).append(errs)
    table = {s: {k: float(np.mean(np.concatenate(v))) if k != "y" else
                 float(np.median(np.concatenate(v))) for k, v in agg.items()}
             for s, agg in table.items()}

    cols = ["physics", "fleet/ml", "fleet/hybrid", "nominal-only/ml", "nominal-only/hybrid"]
    print(f"   serial estimate {serial:.1f} s  ->  Ray {t_ray:.1f} s ({serial / t_ray:.1f}x)")
    print("   mean absolute error, seconds (median true remaining time in brackets)")
    print("   " + f"{'scenario':9s}" + "".join(f"{c:>21s}" for c in cols))
    for scenario, row in table.items():
        print("   " + f"{scenario:9s}" + "".join(f"{row[c]:21.0f}" for c in cols)
              + f"   [{row['y']:.0f}]")
    return table


def example_trace(pack, models, seed=77_777):
    """Predictions every 15 s through one worst-case flight, for the plot."""
    log = missions.run_mission(seed, "worst")
    idx = np.arange(60, len(log["v"]) - 5, 15)
    X, y, phys, _ = predict.snapshots(pack, log, idx=idx)
    preds = predict.predict_all(models, X, phys)
    return {"t_min": idx / 60.0, "true": y / 60.0, **{k: v / 60.0 for k, v in preds.items()}}


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

def plot(path, curves, fit_rmse, timing, endurance, table, trace):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#1a1a19", "#6b6a64", "#e4e3dc"
    blue, orange, aqua, gray = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b0"
    colors = {"physics": aqua, "ml": blue, "hybrid": orange}
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted,
        "xtick.color": muted, "ytick.color": muted, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": ink, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6,
    })
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle("UAV battery endurance on Ray", fontsize=13, fontweight="bold", color=ink,
                 x=0.01, ha="left")

    # A: fleet envelope
    a = ax[0, 0]
    names = list(endurance)
    a.boxplot([endurance[n] for n in names], widths=0.5,
              patch_artist=True, boxprops=dict(facecolor="#cde2fb", edgecolor=blue),
              medianprops=dict(color=blue, linewidth=2), whiskerprops=dict(color=blue),
              capprops=dict(color=blue), flierprops=dict(markeredgecolor=gray, markersize=3))
    a.set_xticks(np.arange(1, len(names) + 1), names)
    a.set_ylabel("flight time to cutoff (min)")
    a.set_title("1. Simulated fleet: endurance by condition")

    # B: Tune curves
    a = ax[0, 1]
    max_len = max(len(c[0]) for c in curves)
    for flights, rmse in curves:
        done = len(flights) == max_len
        a.plot(flights, rmse, color=blue if done else gray, lw=1.0 if done else 0.7,
               alpha=0.8 if done else 0.5)
    a.axhline(fit_rmse, color=orange, lw=1.5, ls="--")
    a.text(0.98, fit_rmse, f" best {fit_rmse:.3f} V", color=ink, ha="right", va="bottom",
           transform=a.get_yaxis_transform())
    a.set_yscale("log")
    a.set_xlabel("flights scored so far")
    a.set_ylabel("voltage RMSE (V)")
    a.set_title("2. Ray Tune + Optuna: ASHA stops weak trials (gray)")

    # C: speedups
    a = ax[0, 2]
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

    # D and E: error by scenario
    scen = list(table)
    x = np.arange(len(scen))
    for a, tag, title in [(ax[1, 0], "fleet", "5. Error, trained on the whole fleet"),
                          (ax[1, 1], "nominal-only", "5. Error, trained on nominal flights only")]:
        keys = [("physics", "physics"), (f"{tag}/ml", "ml"), (f"{tag}/hybrid", "hybrid")]
        for j, (key, name) in enumerate(keys):
            a.bar(x + (j - 1) * 0.27, [table[s][key] for s in scen], width=0.25,
                  color=colors[name], label=name)
        a.set_xticks(x, scen)
        a.set_ylabel("mean abs error (s)")
        a.set_title(title)
        a.legend(frameon=False)
        a.grid(axis="x", visible=False)
    top = max(ax[1, 0].get_ylim()[1], ax[1, 1].get_ylim()[1])
    ax[1, 0].set_ylim(0, top)
    ax[1, 1].set_ylim(0, top)

    # F: one flight
    a = ax[1, 2]
    a.plot(trace["t_min"], trace["true"], color=ink, lw=2, label="true")
    for name in ["physics", "ml", "hybrid"]:
        a.plot(trace["t_min"], trace[name], color=colors[name], lw=2, label=name)
    a.set_xlabel("elapsed flight time (min)")
    a.set_ylabel("predicted time remaining (min)")
    a.set_title("One worst-case flight, fleet-trained models")
    a.legend(frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", default=None, help="Ray cluster address (default: start local Ray)")
    p.add_argument("--storage", default=None, help="Ray Tune storage path (shared path on multi-node clusters)")
    p.add_argument("--flights", type=int, default=4000, help="fleet flights to simulate")
    p.add_argument("--chunk", type=int, default=25, help="flights per Ray task")
    p.add_argument("--substeps", type=int, default=10, help="integration substeps per second")
    p.add_argument("--fit-flights", type=int, default=300, help="flights used for circuit identification")
    p.add_argument("--rungs", type=int, default=6, help="blocks of flights per trial (ASHA rungs)")
    p.add_argument("--trials", type=int, default=300, help="Ray Tune trials")
    p.add_argument("--concurrency", type=int, default=None, help="max concurrent trials (default: all CPUs)")
    p.add_argument("--snapshots", type=int, default=16, help="snapshots per flight")
    p.add_argument("--search-iter", type=int, default=20, help="RandomizedSearchCV candidates per model")
    p.add_argument("--eval-flights", type=int, default=200, help="fresh flights per stress scenario")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="tiny run to check the setup")
    args = p.parse_args()
    if args.smoke:
        args.flights, args.chunk, args.fit_flights, args.rungs = 200, 10, 60, 3
        args.trials, args.snapshots, args.search_iter, args.eval_flights = 30, 8, 3, 20
    return args


def main():
    args = parse_args()
    ctx = ray.init(address=args.address,
                   runtime_env={"working_dir": HERE, "excludes": ["*.png", "*.json", "*.csv", "__pycache__"]})
    dashboard = getattr(ctx, "dashboard_url", None)
    print(f"Ray: {int(ray.cluster_resources().get('CPU', 0))} CPUs"
          + (f", dashboard http://{dashboard}" if dashboard else ""))

    timing = {}
    t_start = time.perf_counter()
    fleet_refs = stage_fleet(args, timing)
    pack, best_cfg, curves, fit_rmse = stage_fit(fleet_refs, args, timing)
    X, y, phys, groups, scenarios = stage_features(pack, fleet_refs, args, timing)
    model_sets = stage_models(X, y, phys, groups, scenarios, args, timing)
    table = stage_stress(pack, model_sets, args, timing)

    # Endurance by scenario for the fleet plot: computed where the logs live.
    endurance = ray.get([endurance_chunk.remote(r) for r in fleet_refs])
    by_scenario = {s: [] for s in missions.SCENARIOS}
    for chunk in endurance:
        for s, minutes in chunk:
            by_scenario[s].append(minutes)

    trace = example_trace(pack, model_sets["fleet"])
    png = os.path.join(os.getcwd(), "demo_results.png")
    plot(png, curves, fit_rmse, timing, by_scenario, table, trace)

    summary = {
        "best_config": best_cfg, "fit_rmse_v": fit_rmse,
        "timing_s": {k: {"serial_estimate": s, "ray": r} for k, (s, r) in timing.items()},
        "stress_mae_s": table, "total_s": time.perf_counter() - t_start,
    }
    with open(os.path.join(os.getcwd(), "demo_results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDone in {summary['total_s']:.0f} s. Wrote demo_results.png and demo_results.json")


if __name__ == "__main__":
    main()
