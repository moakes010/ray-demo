"""Small Ray helpers shared by demo.py and demo_cmu.py."""
from __future__ import annotations

import time

import ray

try:
    from ray.tune import RunConfig     # current Ray
except ImportError:
    from ray.train import RunConfig    # older Ray 2.x

__all__ = ["RunConfig", "wait_all", "chunked", "banner"]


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


def chunked(seq, size):
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def banner(text):
    print(f"\n=== {text} " + "=" * max(0, 66 - len(text)))
