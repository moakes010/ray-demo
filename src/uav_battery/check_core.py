"""
Serial end-to-end check of the core pipeline: no Ray, no Optuna.

Uses plain random search in place of Optuna and n_jobs=1 for sklearn.
Useful as a quick sanity test and as the "before Ray" baseline.

    python -m uav_battery.check_core    # about 30 seconds on a laptop
"""
import time

import numpy as np

from uav_battery import identify, missions, predict
from uav_battery.battery import TRUE_PACK


def main(n_fleet=200, n_fit=40, n_trials=200, n_eval=20, seed=0):
    t0 = time.perf_counter()
    fleet = missions.run_mission_batch(missions.fleet_plan(n_fleet, seed), substeps=10)
    print(f"[1] simulated {n_fleet} flights           {time.perf_counter() - t0:6.1f} s")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    fit_logs = fleet[:n_fit]
    best = (np.inf, None)
    for _ in range(n_trials):
        trial = identify.RandomTrial(rng)
        identify.search_space(trial)
        pack = identify.config_to_pack(trial.params)
        rmse = np.mean([identify.voltage_rmse(pack, log) for log in fit_logs])
        if rmse < best[0]:
            best = (rmse, trial.params)
    fitted, _, steps = identify.refine(
        best[1], lambda params: identify.normal_equations(params, fit_logs))
    pack = identify.config_to_pack(fitted)
    refined_rmse = np.mean([identify.voltage_rmse(pack, log) for log in fit_logs])
    true_rmse = np.mean([identify.voltage_rmse(TRUE_PACK, log) for log in fit_logs])
    print(f"[2] random-search fit, {n_trials} trials      {time.perf_counter() - t0:6.1f} s   "
          f"rmse {best[0]:.3f} V, {refined_rmse:.3f} V after {steps} refinement steps "
          f"(true pack: {true_rmse:.3f} V)")
    print("    fitted:", {k: float(f"{v:.3g}") for k, v in fitted.items()})

    t0 = time.perf_counter()
    X, y, phys, groups = predict.build_dataset(pack, fleet, n=16, seed=seed)
    print(f"[3] built {len(y)} snapshots               {time.perf_counter() - t0:6.1f} s")

    t0 = time.perf_counter()
    models = predict.fit_models(X, y, phys, groups, n_iter=5, n_jobs=1, seed=seed)
    print(f"[4] fit ML + hybrid                    {time.perf_counter() - t0:6.1f} s   "
          f"CV MAE ml {models['cv_mae']['ml']:.0f} s, hybrid {models['cv_mae']['hybrid']:.0f} s")

    t0 = time.perf_counter()
    print("[5] held-out MAE in seconds (median true remaining time in brackets)")
    print(f"    {'scenario':9s} {'physics':>8s} {'ml':>8s} {'hybrid':>8s}")
    for k, scenario in enumerate(missions.SCENARIOS):
        logs = missions.run_mission_batch(missions.scenario_plan(scenario, n_eval, 10_000 + k), substeps=10)
        errs, y_eval = predict.evaluate_logs(pack, models, logs, seed=seed + k)
        row = "  ".join(f"{np.mean(errs[m]):7.0f}" for m in ("physics", "ml", "hybrid"))
        print(f"    {scenario:9s} {row}   [{np.median(y_eval):.0f}]")
    print(f"    evaluation                          {time.perf_counter() - t0:6.1f} s")


if __name__ == "__main__":
    main()
