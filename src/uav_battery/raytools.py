"""Small Ray helpers shared by the demos."""
from __future__ import annotations

import time
import warnings

import optuna
import ray

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


def wait_all(refs, label):
    """Wait for tasks without pulling their results to the driver; print progress."""
    pending, n, done, mark = list(refs), len(refs), 0, 0.25
    t0 = time.perf_counter()
    while pending:
        ready, pending = ray.wait(pending, num_returns=min(len(pending), max(1, n // 20)),
                                  fetch_local=False)
        done += len(ready)
        if done / n >= mark or not pending:
            print(f"      {label}: {done}/{n} tasks done  ({time.perf_counter() - t0:.1f} s)")
            mark += 0.25
    return time.perf_counter() - t0


def split(data_refs):
    """Deal the chunks out into two groups per CPU, one task each."""
    n = min(len(data_refs), 2 * int(ray.cluster_resources().get("CPU", 1)))
    return [data_refs[k::n] for k in range(n)]


def sum_in_place(submit, data_refs):
    """Run `submit(refs)` on every group of chunks and add up the results, part by part."""
    parts = ray.get([submit(group) for group in split(data_refs)])
    return [sum(part) for part in zip(*parts)]


def search_in_place(space, submit, data_refs, n_trials, batch=20, seed=0):
    """
    Optuna search for objectives that are cheap per trial but spread over a lot of data.

    Ray Tune gives every trial its own worker process, which costs seconds. When a trial
    takes milliseconds, that dominates. Here the driver asks Optuna for a batch of
    candidates and sends the batch to the data: each task scores all of them on the
    chunks it was given, and the driver adds up the partial scores.

    `submit(configs, refs)` starts one task and returns its ObjectRef. The task returns an
    array of (sum of errors, count) rows, one per config.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(
        seed=seed, multivariate=True, group=True, constant_liar=True,
        n_startup_trials=min(2 * batch, max(1, n_trials // 3))))

    groups = split(data_refs)
    done = 0
    while done < n_trials:
        trials = [study.ask() for _ in range(min(batch, n_trials - done))]
        for trial in trials:
            space(trial)
        configs = [dict(trial.params) for trial in trials]
        totals = sum(ray.get([submit(configs, group) for group in groups]))
        for trial, (error, count) in zip(trials, totals):
            study.tell(trial, error / count if count else float("inf"))
        done += len(trials)
    return study


def connect(address=None):
    """Start a local Ray, or join a cluster whose nodes have this package installed."""
    ctx = ray.init(address=address)
    cluster = cluster_summary()
    dashboard = getattr(ctx, "dashboard_url", None)
    print(f"Ray {cluster['ray']}: {cluster['nodes']} node(s), {cluster['cpus']} CPUs"
          + (f", dashboard http://{dashboard}" if dashboard else ""))
    return cluster


def cluster_summary():
    nodes = [n for n in ray.nodes() if n["Alive"]]
    return {"ray": ray.__version__, "nodes": len(nodes),
            "cpus": int(ray.cluster_resources().get("CPU", 0))}


def chunked(seq, size):
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def banner(text):
    print(f"\n=== {text} " + "=" * max(0, 66 - len(text)))
