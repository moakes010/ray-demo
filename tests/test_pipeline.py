import dataclasses
import pickle

import numpy as np
import pytest

from uav_battery import identify, missions, predict
from uav_battery.battery import TRUE_PACK, simulate_power


@pytest.fixture(scope="module")
def logs():
    return missions.run_mission_batch(missions.fleet_plan(60), substeps=5)


def test_missions_are_reproducible():
    a, b = missions.run_mission(7, "cold"), missions.run_mission(7, "cold")
    np.testing.assert_array_equal(a["v"], b["v"])
    assert a["cutoff_s"] == b["cutoff_s"]
    assert missions.run_mission(8, "cold")["cutoff_s"] != a["cutoff_s"]


def test_fleet_mix_is_respected():
    names = [s for _, s in missions.fleet_plan(5000)]
    for scenario, share in missions.FLEET_MIX.items():
        assert names.count(scenario) / len(names) == pytest.approx(share, abs=0.03)


def test_replay_reproduces_the_simulated_voltage():
    power = missions.power_profile(np.random.default_rng(0), payload_kg=1.0)
    sim = simulate_power(TRUE_PACK, power, 25.0, substeps=10)
    v_hat = identify.replay(TRUE_PACK, sim["i"], 25.0)[0]
    assert np.sqrt(np.mean((v_hat - sim["v"]) ** 2)) < 0.05


def test_true_pack_scores_better_than_a_wrong_one(logs):
    wrong = identify.PackParams(capacity_ah=8.0, r0=0.05)
    score = lambda pack: np.mean([identify.voltage_rmse(pack, log) for log in logs])
    assert score(TRUE_PACK) < score(wrong)


def test_battery_age_explains_most_of_the_voltage_error(logs):
    # The first version ignored recorded age, which biased every fitted value.
    ignoring_age = [dict(log, cycles=0.0) for log in logs]
    score = lambda logs: np.mean([identify.voltage_rmse(TRUE_PACK, log) for log in logs])
    assert score(logs) < 0.5 * score(ignoring_age)


def test_refinement_finds_the_same_answer_from_different_starts(logs):
    true = dataclasses.asdict(TRUE_PACK)
    results = []
    for scale in (0.8, 1.25):
        start = {k: v * scale for k, v in true.items()}
        fitted, play, _ = identify.refine(start, lambda p: identify.normal_equations(p, logs))
        results.append(fitted)
        assert np.mean([identify.voltage_rmse(identify.config_to_pack(fitted), log)
                        for log in logs]) < 0.12
        # The data pins resistance down far better than the slow voltage lag.
        assert play["r0"] < 1.2 < play["tau2"]
    for name in ("capacity_ah", "r0", "resistance_growth", "capacity_fade"):
        assert results[0][name] == pytest.approx(results[1][name], rel=0.03)
        assert results[0][name] == pytest.approx(true[name], rel=0.25)


def test_normal_equations_add_up_across_chunks(logs):
    params = dataclasses.asdict(TRUE_PACK)
    whole = identify.normal_equations(params, logs)
    parts = zip(identify.normal_equations(params, logs[:20]), identify.normal_equations(params, logs[20:]))
    for a, (b, c) in zip(whole, parts):
        np.testing.assert_allclose(a, b + c, rtol=1e-9)


@pytest.mark.parametrize("space", [identify.search_space, predict.search_space])
def test_search_spaces_can_be_pickled(space):
    # Ray Tune pickles the searcher when it checkpoints. A closure here broke the first real run.
    assert pickle.loads(pickle.dumps(space)) is space


def test_physics_forecast_matches_the_simulator():
    truth = simulate_power(TRUE_PACK, np.full(5400, 550.0), 25.0, substeps=10)["cutoff_s"]
    forecast = predict.physics_remaining_time(TRUE_PACK, 25.0, 0, [1.0], [0.0], [0.0], [550.0])[0]
    assert forecast == pytest.approx(truth, abs=5)


def test_snapshots_have_positive_time_left_and_finite_features(logs):
    X, y, phys, groups = predict.build_dataset(TRUE_PACK, logs, n=8)
    assert len(X) == len(y) == len(phys) == len(groups)
    assert (y > 0).all() and np.isfinite(X).all()


def test_ml_beats_physics_on_unseen_flights(logs):
    X, y, phys, groups = predict.build_dataset(TRUE_PACK, logs, n=8)
    test = np.isin(groups, np.unique(groups)[::4])
    config = dict(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.01)
    errors = predict.fold_errors(config, X, y, phys, ~test, test)
    assert errors["ml"] < np.mean(np.abs(phys[test] - y[test]))
