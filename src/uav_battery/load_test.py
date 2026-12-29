"""
Measure the Ray Serve endpoint on this machine.

    python -m uav_battery.load_test --model model.joblib

Sends requests from many clients at once, each waiting for its answer before sending the next.
Runs three cases: no batching, batching, and batching with one replica killed halfway through.
The clients share the machine with the service, so read the numbers as a comparison between
cases, not as the most the service can do.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import ray
import requests
from ray import serve
from ray.util.state import list_actors

from uav_battery import missions
from uav_battery.model import EnduranceModel
from uav_battery.serve import build

URL = "http://127.0.0.1:8000/predict"


def sample_requests(n, seed=500_000):
    """Flights cut off at a random point, spread across every condition."""
    rng = np.random.default_rng(seed)
    out = []
    for k, scenario in zip(range(n), list(missions.SCENARIOS) * n):
        log = missions.run_mission(seed + k, scenario)
        t = int(rng.integers(61, len(log["v"])))
        out.append({"temp_c": log["temp_c"], "cycles": log["cycles"], "voltage": log["v"][:t].tolist(),
                    "current": log["i"][:t].tolist()})
    return out


def replica_pids():
    return [a.pid for a in list_actors(filters=[("state", "=", "ALIVE")], limit=1000)
            if "EnduranceService" in a.class_name and a.pid]


def kill_one_replica():
    """SIGKILL: no warning and no chance to finish its requests."""
    os.kill(replica_pids()[0], signal.SIGKILL)


def drive(bodies, clients, seconds, at_half=None):
    """Closed-loop load. A failed request is retried once, as a real client would."""
    stop = time.perf_counter() + seconds
    lock, latencies, failed_once, failed_twice, last_error = threading.Lock(), [], 0, 0, None

    def client(k):
        nonlocal failed_once, failed_twice, last_error
        session, n = requests.Session(), k
        session.headers["content-type"] = "application/json"
        while time.perf_counter() < stop:
            body, ok, t0 = bodies[n % len(bodies)], False, time.perf_counter()
            for attempt in range(2):
                try:
                    reply = session.post(URL, data=body, timeout=30)
                    ok, error = reply.status_code == 200, f"{reply.status_code}: {reply.text[:200]}"
                except requests.RequestException as err:
                    ok, error = False, repr(err)
                if ok:
                    break
                with lock:
                    last_error = error
                    failed_once += attempt == 0
                    failed_twice += attempt == 1
            with lock:
                if ok:
                    latencies.append(time.perf_counter() - t0)
            n += clients

    if at_half:
        threading.Timer(seconds / 2, at_half).start()
    with ThreadPoolExecutor(clients) as pool:
        list(pool.map(client, range(clients)))
    if not latencies:
        raise RuntimeError(f"every request failed; the last error was {last_error}")
    ms = np.percentile(latencies, [50, 95, 99]) * 1000
    return {"requests": len(latencies), "per_second": round(len(latencies) / seconds, 1),
            "p50_ms": round(ms[0], 1), "p95_ms": round(ms[1], 1), "p99_ms": round(ms[2], 1),
            "failed_first_try": failed_once, "failed_after_retry": failed_twice,
            "last_error": last_error}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--replicas", type=int, default=2)
    p.add_argument("--clients", type=int, default=32)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--out", default="serve_results.json")
    args = p.parse_args()

    model = EnduranceModel.load(args.model)
    bodies = [json.dumps(r).encode() for r in sample_requests(200)]
    ray.init()
    results = {"ray": ray.__version__, "cpus": os.cpu_count(), "replicas": args.replicas,
               "clients": args.clients, "seconds": args.seconds, "cases": {}}
    cases = [("one at a time", 1, None), ("batched", 32, None),
             ("batched, replica killed", 32, kill_one_replica)]
    for name, batch, at_half in cases:
        serve.run(build(model, args.replicas, batch))
        drive(bodies, args.clients, 3)                      # warm up
        r = results["cases"][name] = drive(bodies, args.clients, args.seconds, at_half)
        print(f"{name:24s} {r['per_second']:7.1f}/s   p50 {r['p50_ms']:6.1f} ms   p95 {r['p95_ms']:6.1f} ms"
              f"   p99 {r['p99_ms']:6.1f} ms   failed {r['failed_first_try']}, "
              f"after one retry {r['failed_after_retry']}", flush=True)
    results["replicas_at_end"] = len(replica_pids())
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    serve.shutdown()


if __name__ == "__main__":
    main()
