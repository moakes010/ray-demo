"""
UAV battery endurance, distributed with Ray.

Each stage uses the Ray pattern that fits its cost:

  1. Fleet simulation      tasks; results stay in the object store
  2. Model identification  Optuna search, then least squares; both are sent to the data
  3. Feature extraction    tasks that take object refs directly (no driver round trip)
  4. Remaining-time models Ray Tune + OptunaSearch + ASHA, one worker process per trial
  5. Monte Carlo stress    tasks flying fresh missions per scenario

    python -m uav_battery.demo                   # local Ray, all cores
    python -m uav_battery.demo --smoke           # small, fast run to check the setup
    python -m uav_battery.demo --address auto    # attach to a running cluster (e.g., KubeRay)

Writes demo_results.png, demo_results.json and model.joblib (for uav_battery.serve) to the
current directory.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import optuna
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from uav_battery import identify, missions, predict, tasks
from uav_battery.battery import TRUE_PACK
from uav_battery.model import EnduranceModel
from uav_battery.plots import plot_fleet
from uav_battery.raytools import (banner, chunked, connect, search_in_place, sum_in_place,
                                  wait_all)


def one_core_seconds(fn, *args):
    """Time a serial baseline on one core, so it compares fairly with one-CPU Ray tasks."""
    with threadpool_limits(1):
        t0 = time.perf_counter()
        fn(*args)
        return time.perf_counter() - t0


def report(timing, stage, serial, t_ray):
    timing[stage] = (serial, t_ray)
    print(f"   serial estimate {serial:.1f} s  ->  Ray {t_ray:.1f} s  ({serial / t_ray:.1f}x)")


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------

def stage_fleet(args, timing):
    banner(f"1. Simulate {args.flights} flights across the fleet envelope")
    plan = missions.fleet_plan(args.flights, args.seed)
    chunks = chunked(plan, args.chunk)
    serial = one_core_seconds(tasks.simulate, chunks[0], args.substeps) * len(chunks)

    refs = [tasks.simulate_task.remote(c, args.substeps) for c in chunks]
    report(timing, "1. fleet sim", serial, wait_all(refs, "chunks"))
    print("   flight logs are still in the object store; nothing came back to the driver")
    return refs


def stage_fit(fleet_refs, args, timing):
    banner(f"2. Identify the circuit: {args.fit_trials} candidates on all {args.flights} flights")
    probe = [dict(dataclasses.asdict(TRUE_PACK), structure="2rc")] * 5
    serial = (one_core_seconds(tasks.score_circuits, probe, ray.get(fleet_refs[0]))
              / len(probe) * args.fit_trials * len(fleet_refs))

    t0 = time.perf_counter()
    study = search_in_place(
        identify.search_space,
        lambda configs, refs: tasks.score_circuits_task.remote(configs, *refs),
        fleet_refs, args.fit_trials, batch=args.fit_batch, seed=args.seed)
    t_search = time.perf_counter() - t0
    fitted, play, steps = identify.refine(study.best_params, lambda params: sum_in_place(
        lambda refs: tasks.normal_equations_task.remote(params, *refs), fleet_refs))
    t_ray = time.perf_counter() - t0

    # A refinement step replays every flight once per parameter, plus once for the base point.
    serial += serial / args.fit_trials * (steps + 1) * (len(fitted) + 1)
    report(timing, "2. circuit fit", serial, t_ray)
    pack = identify.config_to_pack(fitted)
    error, count = sum_in_place(
        lambda refs: tasks.score_circuits_task.remote([fitted], *refs), fleet_refs)[0]
    print(f"   search {t_search:.1f} s: rmse {study.best_value:.3f} V; "
          f"{steps} refinement steps {t_ray - t_search:.1f} s: rmse {error / count:.3f} V")
    print("   fitted value, the factor it could change by with a 1% worse fit, and the true value:")
    for name, value in fitted.items():
        print(f"     {name:19s} {value:9.4g}   x{play[name]:.2f}   (true {getattr(TRUE_PACK, name):.4g})")
    return pack, {"search_rmse_v": study.best_value, "rmse_v": error / count, "refine_steps": steps,
                  "fitted": fitted, "play": play,
                  "true": {name: getattr(TRUE_PACK, name) for name in fitted}}


def stage_features(pack, fleet_refs, args, timing):
    banner("3. Build remaining-time snapshots from every flight")
    serial = one_core_seconds(tasks.featurize, pack, ray.get(fleet_refs[0]), args.snapshots,
                              args.seed) * len(fleet_refs)

    pack_ref = ray.put(pack)                     # one copy in the object store, shared by all tasks
    refs = [tasks.featurize_task.remote(pack_ref, ref, args.snapshots, args.seed + k)
            for k, ref in enumerate(fleet_refs)]
    report(timing, "3. features", serial, wait_all(refs, "chunks"))
    parts = ray.get(refs)
    X, y, phys, groups, scenarios = (np.concatenate([p[j] for p in parts]) for j in range(5))
    print(f"   {len(y)} snapshots")
    return X, y, phys, groups, scenarios


def tune_gbm(config, data, folds, seed):
    """Ray Tune trainable: cross-validate one configuration, reporting after every fold so
    ASHA can stop weak ones. Each fold fits two models and takes seconds, so the cost of
    giving a trial its own worker process is small by comparison."""
    X, y, phys = data
    mae = {"ml": [], "hybrid": []}
    for train, test in folds:
        for kind, err in predict.fold_errors(config, X, y, phys, train, test, seed).items():
            mae[kind].append(err)
        means = {kind: float(np.mean(v)) for kind, v in mae.items()}
        tune.report({"mae": (means["ml"] + means["hybrid"]) / 2,
                     "ml_mae": means["ml"], "hybrid_mae": means["hybrid"]})


def stage_models(X, y, phys, groups, scenarios, args, timing):
    banner(f"4. Tune the gradient-boosting models: Ray Tune + Optuna, {args.tune_trials} trials")
    folds = list(GroupKFold(n_splits=args.folds).split(X, y, groups))   # a flight stays in one fold
    default = {"learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20,
               "l2_regularization": 0.01}
    fold_s = one_core_seconds(predict.fold_errors, default, X, y, phys, *folds[0], args.seed)

    t0 = time.perf_counter()
    # With a define-by-run space, metric/mode go on the searcher, not on TuneConfig.
    searcher = OptunaSearch(space=predict.search_space, metric="mae", mode="min",
                            sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=8))
    scheduler = ASHAScheduler(metric="mae", mode="min", time_attr="training_iteration",
                              max_t=args.folds, grace_period=1, reduction_factor=3)
    results = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(tune_gbm, data=(X, y, phys), folds=folds, seed=args.seed), {"cpu": 1}),
        tune_config=tune.TuneConfig(search_alg=searcher, scheduler=scheduler,
                                    num_samples=args.tune_trials),
        run_config=tune.RunConfig(name="gbm_search", storage_path=args.storage, verbose=1),
    ).fit()

    curves, full = [], []
    for r in results:
        if r.error or r.metrics_dataframe is None or r.metrics_dataframe.empty:
            continue
        curves.append(r.metrics_dataframe["mae"].tolist())
        if len(curves[-1]) >= args.folds:
            full.append(r)
    if not full:
        raise RuntimeError("no Tune trial finished all folds; see the trial errors above")
    best = {kind: min(full, key=lambda r: r.metrics[f"{kind}_mae"]) for kind in ("ml", "hybrid")}

    # Refit on everything, and on nominal flights only. Both use the same hyperparameters, so
    # the comparison isolates what the training data covers.
    nominal = scenarios == "nominal"
    sets = {"fleet": [ray.put(a) for a in (X, y, phys)],
            "nominal-only": [ray.put(a[nominal]) for a in (X, y, phys)]}
    refs = {(tag, kind): tasks.fit_gbm_task.remote(best[kind].config, kind, *data, args.seed)
            for tag, data in sets.items() for kind in best}
    model_sets = {tag: {kind: ray.get(refs[tag, kind]) for kind in best} for tag in sets}
    t_ray = time.perf_counter() - t0

    folds_run = sum(len(c) for c in curves)
    refit_s = fold_s * args.folds / (args.folds - 1) * (1 + nominal.mean())
    print(f"   {len(curves)} trials, {len(curves) - len(full)} stopped early by ASHA: "
          f"{folds_run} of {len(curves) * args.folds} folds run")
    report(timing, "4. model tuning", fold_s * folds_run + refit_s, t_ray)
    cv = {kind: best[kind].metrics[f"{kind}_mae"] for kind in best}
    print(f"   cross-validated MAE: ml {cv['ml']:.0f} s, hybrid {cv['hybrid']:.0f} s")
    return model_sets, curves, {"trials": len(curves), "stopped_early": len(curves) - len(full),
                                "folds_run": folds_run, "cv_mae_s": cv}


def stage_stress(pack, model_sets, args, timing):
    n_total = args.eval_flights * len(missions.SCENARIOS)
    banner(f"5. Monte Carlo stress test: {n_total} fresh flights")
    pack_ref, models_ref = ray.put(pack), ray.put(model_sets)
    probe_plan = missions.scenario_plan("nominal", args.chunk, 99_999)
    serial = one_core_seconds(tasks.evaluate, pack, model_sets, probe_plan, args.snapshots, 0,
                              args.substeps) * (n_total / args.chunk)

    refs = []
    for k, scenario in enumerate(missions.SCENARIOS):
        plan = missions.scenario_plan(scenario, args.eval_flights, 50_000 + k)
        refs += [tasks.evaluate_task.remote(pack_ref, models_ref, c, args.snapshots, args.seed + j,
                                            args.substeps)
                 for j, c in enumerate(chunked(plan, args.chunk))]
    report(timing, "5. stress test", serial, wait_all(refs, "chunks"))

    table = {}
    for scenario, out in ray.get(refs):
        agg = table.setdefault(scenario, {})
        for key, errs in out.items():
            agg.setdefault(key, []).append(errs)
    table = {s: {k: float(np.mean(np.concatenate(v))) if k != "y" else
                 float(np.median(np.concatenate(v))) for k, v in agg.items()}
             for s, agg in table.items()}

    cols = ["physics", "fleet/ml", "fleet/hybrid", "nominal-only/ml", "nominal-only/hybrid"]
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

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", default=None, help="Ray cluster address (default: start local Ray)")
    p.add_argument("--storage", default=None, help="Ray Tune storage path (shared path on multi-node clusters)")
    p.add_argument("--flights", type=int, default=4000, help="fleet flights to simulate")
    p.add_argument("--chunk", type=int, default=25, help="flights per Ray task")
    p.add_argument("--substeps", type=int, default=10, help="integration substeps per second")
    p.add_argument("--fit-trials", type=int, default=300, help="candidate circuits to score")
    p.add_argument("--fit-batch", type=int, default=20, help="candidates per round of the circuit search")
    p.add_argument("--snapshots", type=int, default=16, help="snapshots per flight")
    p.add_argument("--tune-trials", type=int, default=30, help="Ray Tune trials for the ML models")
    p.add_argument("--folds", type=int, default=5, help="cross-validation folds (ASHA rungs)")
    p.add_argument("--eval-flights", type=int, default=200, help="fresh flights per stress scenario")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="tiny run to check the setup")
    args = p.parse_args()
    if args.smoke:
        args.flights, args.chunk, args.fit_trials, args.fit_batch = 200, 10, 60, 20
        args.snapshots, args.tune_trials, args.folds, args.eval_flights = 8, 6, 3, 20
    return args


def main():
    args = parse_args()
    cluster = connect(args.address)

    timing = {}
    t_start = time.perf_counter()
    fleet_refs = stage_fleet(args, timing)
    pack, circuit = stage_fit(fleet_refs, args, timing)
    X, y, phys, groups, scenarios = stage_features(pack, fleet_refs, args, timing)
    model_sets, curves, tuning = stage_models(X, y, phys, groups, scenarios, args, timing)
    table = stage_stress(pack, model_sets, args, timing)
    total_s = time.perf_counter() - t_start

    # Endurance by scenario for the fleet plot: computed where the logs live.
    by_scenario = {s: [] for s in missions.SCENARIOS}
    for chunk in ray.get([tasks.endurance_task.remote(r) for r in fleet_refs]):
        for s, minutes in chunk:
            by_scenario[s].append(minutes)

    EnduranceModel.from_training(pack, model_sets["fleet"], X).save("model.joblib")
    plot_fleet("demo_results.png", curves, timing, by_scenario, table,
               example_trace(pack, model_sets["fleet"]))

    summary = {
        "cluster": cluster, "flights": args.flights,
        "circuit": circuit, "tuning": tuning,
        "timing_s": {k: {"serial_estimate": s, "ray": r} for k, (s, r) in timing.items()},
        "stress_mae_s": table, "total_s": total_s,
    }
    with open("demo_results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDone in {total_s:.0f} s. Wrote demo_results.png, demo_results.json and model.joblib")


if __name__ == "__main__":
    main()
