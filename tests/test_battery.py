import numpy as np
import pytest

from uav_battery.battery import N_CELLS, TRUE_PACK, V_CUTOFF, PackParams, ocv_pack, simulate_power


def constant(power_w, seconds=7200):
    return np.full(seconds, float(power_w))


def test_open_circuit_voltage_rises_with_charge():
    v = ocv_pack(np.linspace(0, 1, 200))
    assert np.all(np.diff(v) > 0)
    assert 4.0 < v[-1] / N_CELLS < 4.3


def test_delivered_power_matches_demand():
    sim = simulate_power(TRUE_PACK, constant(500), 25.0, substeps=1)
    np.testing.assert_allclose(sim["v"] * sim["i"], 500.0, rtol=1e-9)


def test_charge_is_conserved():
    sim = simulate_power(TRUE_PACK, constant(500), 25.0)
    used_ah = sim["i"].sum() / 3600
    assert 1 - sim["soc"][-1] == pytest.approx(used_ah / TRUE_PACK.capacity_ah, rel=1e-9)


def test_current_rises_as_voltage_sags():
    sim = simulate_power(TRUE_PACK, constant(500), 25.0)
    assert sim["i"][-1] > sim["i"][60]
    assert sim["v"][-1] < sim["v"][60]
    assert sim["v"].min() >= V_CUTOFF


@pytest.mark.parametrize("worse", [dict(temp_c=-5.0), dict(temp_c=25.0, cycles=400)])
def test_cold_and_aged_packs_fly_shorter(worse):
    fresh = simulate_power(TRUE_PACK, constant(500), 25.0)["cutoff_s"]
    assert simulate_power(TRUE_PACK, constant(500), **worse)["cutoff_s"] < fresh


def test_short_flight_never_hits_cutoff():
    sim = simulate_power(TRUE_PACK, constant(300, seconds=60), 25.0)
    assert sim["cutoff_s"] is None and len(sim["v"]) == 60


def test_impossible_power_demand_stops_at_once():
    assert simulate_power(TRUE_PACK, constant(1e6), 25.0)["cutoff_s"] == 0.0


def test_one_rc_model_runs():
    sim = simulate_power(PackParams(r2=0.0, tau2=1.0), constant(500), 25.0)
    assert sim["cutoff_s"] > 0 and np.isfinite(sim["v"]).all()
