"""
Synthetic multirotor missions: power profiles, fleet conditions, and flight logs.

Each mission flies a random sequence of climb / cruise / loiter / maneuver
segments until the pack hits its voltage cutoff, so every log comes with a
ground-truth "time to cutoff" label.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from uav_battery.battery import PackParams, TRUE_PACK, simulate_power

# Operating conditions per scenario: (low, high) uniform ranges.
SCENARIOS = {
    "nominal": dict(temp=(15.0, 30.0), payload=(0.0, 1.5), cycles=(0, 150)),
    "cold":    dict(temp=(-10.0, 5.0), payload=(0.0, 1.5), cycles=(0, 150)),
    "heavy":   dict(temp=(15.0, 30.0), payload=(2.0, 3.5), cycles=(0, 150)),
    "aged":    dict(temp=(15.0, 30.0), payload=(0.0, 1.5), cycles=(300, 500)),
    "worst":   dict(temp=(-5.0, 5.0), payload=(1.5, 3.0), cycles=(250, 400)),
}

# How often each scenario shows up in the fleet's flight history.
FLEET_MIX = {"nominal": 0.50, "cold": 0.15, "heavy": 0.15, "aged": 0.15, "worst": 0.05}

BASE_MASS_KG = 6.0
BASE_HOVER_W = 450.0
PROFILE_S = 5400                 # longer than any full discharge


def power_profile(rng: np.random.Generator, payload_kg: float, duration_s: int = PROFILE_S):
    """1 Hz power demand in watts. Hover power scales with mass^1.5."""
    hover = BASE_HOVER_W * ((BASE_MASS_KG + payload_kg) / BASE_MASS_KG) ** 1.5
    climb = int(rng.uniform(45, 90))
    segments = [np.full(climb, 1.6)]
    total = climb
    while total < duration_s:
        u = rng.random()
        if u < 0.45:     # cruise, with a random headwind per leg
            d, level = rng.integers(60, 300), rng.uniform(1.05, 1.25)
        elif u < 0.80:   # loiter / hover
            d, level = rng.integers(60, 240), rng.uniform(0.95, 1.05)
        else:            # aggressive maneuver
            d, level = rng.integers(10, 40), rng.uniform(1.5, 1.9)
        segments.append(np.full(int(d), level))
        total += int(d)
    base = np.concatenate(segments)[:duration_s]
    gust = lfilter([1.0], [1.0, -0.97], rng.normal(0.0, 0.01, duration_s))  # AR(1), ~4% std
    return hover * base * (1.0 + gust)


def fleet_plan(n: int, seed: int = 0, mix: dict | None = None):
    """List of (seed, scenario) pairs drawn from the fleet mix."""
    mix = mix or FLEET_MIX
    rng = np.random.default_rng(seed)
    names = list(mix)
    probs = np.array([mix[k] for k in names], dtype=float)
    picks = rng.choice(len(names), size=n, p=probs / probs.sum())
    return [(int(seed * 1_000_003 + k), names[p]) for k, p in enumerate(picks)]


def scenario_plan(scenario: str, n: int, seed: int):
    return [(int(seed * 1_000_003 + k), scenario) for k in range(n)]


def run_mission(seed: int, scenario: str = "nominal", substeps: int = 5):
    """Fly one mission to cutoff and return a noisy 1 Hz flight log."""
    rng = np.random.default_rng(seed)
    sc = SCENARIOS[scenario]
    temp_c = float(rng.uniform(*sc["temp"]))
    payload = float(rng.uniform(*sc["payload"]))
    cycles = float(rng.uniform(*sc["cycles"]))

    # This vehicle's pack: manufacturing spread around the fleet nominal.
    pack = PackParams(
        capacity_ah=TRUE_PACK.capacity_ah * rng.normal(1.0, 0.03),
        r0=TRUE_PACK.r0 * rng.normal(1.0, 0.08),
        r1=TRUE_PACK.r1 * rng.normal(1.0, 0.08),
        tau1=TRUE_PACK.tau1,
        r2=TRUE_PACK.r2 * rng.normal(1.0, 0.08),
        tau2=TRUE_PACK.tau2,
        temp_coeff=TRUE_PACK.temp_coeff,
        cold_capacity_loss=TRUE_PACK.cold_capacity_loss,
        resistance_growth=TRUE_PACK.resistance_growth,
        capacity_fade=TRUE_PACK.capacity_fade,
    )

    power = power_profile(rng, payload)
    sim = simulate_power(pack, power, temp_c, cycles, substeps=substeps)
    if sim["cutoff_s"] is None:
        raise RuntimeError(f"mission {seed} never reached cutoff; lengthen PROFILE_S")

    n = len(sim["v"])
    return {
        "seed": seed,
        "scenario": scenario,
        "temp_c": temp_c,
        "payload_kg": payload,
        "cycles": cycles,
        "cutoff_s": float(sim["cutoff_s"]),
        "v": (sim["v"] + rng.normal(0.0, 0.02, n)).astype(np.float32),   # voltage sensor noise
        "i": (sim["i"] + rng.normal(0.0, 0.10, n)).astype(np.float32),   # current sensor noise
        "soc_true": sim["soc"].astype(np.float32),
    }


def run_mission_batch(plan, substeps: int = 5):
    """Fly a list of (seed, scenario) missions. One Ray task runs one batch."""
    return [run_mission(seed, scenario, substeps) for seed, scenario in plan]
