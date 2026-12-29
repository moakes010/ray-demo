"""
The work each Ray task does, as plain functions with thin Ray wrappers.

The serial baselines call the plain versions, so serial and distributed runs share one
code path. Flight simulation is seeded per flight, so a retried task returns exactly the
same data. That is what makes the default retry-on-failure behaviour safe here.
"""
from __future__ import annotations

import numpy as np
import ray

from uav_battery import identify, missions, predict


def simulate(plan, substeps):
    """Fly a batch of missions. Batching keeps per-task overhead small."""
    return missions.run_mission_batch(plan, substeps)


def score_circuits(configs, *log_chunks):
    """
    Score a batch of candidate circuits on the flight logs this task was sent to.
    Returns one (sum of voltage RMSE, flights scored) row per candidate.
    """
    packs = [identify.config_to_pack(c) for c in configs]
    out = np.zeros((len(packs), 2))
    for logs in log_chunks:
        for log in logs:
            for j, pack in enumerate(packs):
                out[j] += (identify.voltage_rmse(pack, log), 1)
    return out


def normal_equations(params, *log_chunks):
    """One refinement step's sums over the flight logs this task was sent to."""
    return identify.normal_equations(params, [log for logs in log_chunks for log in logs])


def featurize(pack, logs, n_snap, seed):
    X, y, phys, groups = predict.build_dataset(pack, logs, n_snap, seed)
    scenario_of = {log["seed"]: log["scenario"] for log in logs}
    scenarios = np.array([scenario_of[g] for g in groups], dtype=object)
    return X, y, phys, groups, scenarios


def evaluate(pack, model_sets, plan, n_snap, seed, substeps):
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


def endurance(logs):
    return [(log["scenario"], log["cutoff_s"] / 60.0) for log in logs]


# One CPU each. If a worker dies, Ray reruns its unfinished tasks and rebuilds any lost
# results by rerunning the tasks that made them (see tests/test_fault_tolerance.py).
_task = ray.remote(num_cpus=1, max_retries=3)

simulate_task = _task(simulate)
score_circuits_task = _task(score_circuits)
normal_equations_task = _task(normal_equations)
featurize_task = _task(featurize)
evaluate_task = _task(evaluate)
endurance_task = _task(endurance)
fit_gbm_task = _task(predict.fit_gbm)
