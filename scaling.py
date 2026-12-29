"""
Fixed-size workload for measuring scaling and testing recovery on a Ray cluster.

Simulates a set of flights and builds features from them, the same tasks demo.py uses.
Every run with the same --flights must print the same checksum, however many nodes it
used and whether or not any of them died on the way.

    python scaling.py --flights 1500                               # local Ray
    python scaling.py --address auto --workers 4 --flights 1500    # on a cluster
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import ray

import missions
import tasks
from battery import TRUE_PACK
from raytools import chunked, cluster_summary, wait_all

HERE = os.path.dirname(os.path.abspath(__file__))


def run_workload(flights, chunk=25, snapshots=16, simulate=tasks.simulate_task, interfere=None):
    """
    Simulate, then featurize where the logs are. Returns (snapshots, checksum).
    `interfere(logs)` lets a test break something once the simulations are in flight.
    """
    pack = ray.put(TRUE_PACK)
    logs = [simulate.remote(plan, 10) for plan in chunked(missions.fleet_plan(flights), chunk)]
    if interfere:
        interfere(logs)
    features = [tasks.featurize_task.remote(pack, ref, snapshots, k) for k, ref in enumerate(logs)]
    wait_all(features, "chunks")

    digest, rows = hashlib.sha256(), 0
    for ref in features:                         # submission order, so the checksum is stable
        X, y, phys, _, _ = ray.get(ref)
        rows += len(y)
        for array in (X, y, phys):
            digest.update(array.tobytes())
    return rows, digest.hexdigest()[:16]


def alive_nodes():
    return {n["NodeID"] for n in ray.nodes() if n["Alive"]}


def wait_for_workers(n, timeout_s=600):
    deadline = time.time() + timeout_s
    while True:
        workers = [x for x in ray.nodes() if x["Alive"] and x["Resources"].get("CPU", 0) > 0]
        if len(workers) >= n:
            return
        if time.time() > deadline:
            raise TimeoutError(f"only {len(workers)} of {n} workers joined in {timeout_s} s")
        time.sleep(1)


def warm_up():
    """Start a worker process on every CPU first, so the timing excludes Python imports."""
    n = 4 * int(ray.cluster_resources().get("CPU", 1))
    plans = [[(k, "nominal")] * 4 for k in range(n)]
    spread = tasks.simulate_task.options(scheduling_strategy="SPREAD")
    pack = ray.put(TRUE_PACK)
    ray.get([tasks.featurize_task.remote(pack, spread.remote(p, 10), 4, 0) for p in plans])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", default=None)
    p.add_argument("--workers", type=int, default=1, help="wait for this many worker nodes")
    p.add_argument("--flights", type=int, default=1500)
    p.add_argument("--chunk", type=int, default=25)
    args = p.parse_args()

    ray.init(address=args.address, runtime_env={
        "working_dir": HERE, "excludes": ["*.png", "*.json", "*.csv", "__pycache__"]})
    wait_for_workers(args.workers)
    warm_up()
    cluster, nodes_at_start = cluster_summary(), alive_nodes()
    print(f"STARTED {json.dumps(cluster)}", flush=True)

    t0 = time.perf_counter()
    rows, checksum = run_workload(args.flights, args.chunk)
    seconds = time.perf_counter() - t0
    print("RESULT " + json.dumps({
        "workers": args.workers, "worker_cpus": cluster["cpus"], "flights": args.flights,
        "seconds": round(seconds, 2), "snapshots": rows, "checksum": checksum,
        "nodes_lost": len(nodes_at_start - alive_nodes())}), flush=True)


if __name__ == "__main__":
    main()
