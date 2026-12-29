import dataclasses
import pickle

import pytest

from uav_battery import missions, predict
from uav_battery.model import EnduranceModel


def flight_so_far(log, seconds):
    return {"temp_c": log["temp_c"], "cycles": log["cycles"], "voltage": log["v"][:seconds].tolist(),
            "current": log["i"][:seconds].tolist()}


def test_batch_matches_one_at_a_time(small_model):
    logs = [missions.run_mission(9000 + k, s) for k, s in enumerate(missions.SCENARIOS)]
    flights = [flight_so_far(log, 100 + 40 * k) for k, log in enumerate(logs)]
    batch = small_model.predict(flights)
    for flight, together in zip(flights, batch):
        assert small_model.predict([flight])[0] == together


def test_serving_uses_the_same_features_as_training(small_model):
    log = missions.run_mission(9100, "nominal")
    t = 300
    X, y, phys, _ = predict.snapshots(small_model.pack, log, idx=[t])
    expected = predict.predict_all(small_model.models, X, phys)
    got = small_model.predict([flight_so_far(log, t + 1)])[0]["seconds_left"]
    # Logs are float32 and JSON carries doubles, so allow rounding.
    for name in expected:
        assert got[name] == pytest.approx(expected[name][0], abs=1.0)


def test_flags_conditions_it_was_not_trained_on(small_model):
    log = missions.run_mission(9200, "nominal")
    flight = flight_so_far(log, 200)
    assert small_model.predict([flight])[0]["outside_training_range"] == []
    frozen = dict(flight, temp_c=-35.0)
    assert "temp_c" in small_model.predict([frozen])[0]["outside_training_range"]


def test_save_and_load_round_trip(small_model, tmp_path):
    path = tmp_path / "model.joblib"
    small_model.save(path)
    flight = flight_so_far(missions.run_mission(9300, "cold"), 200)
    assert EnduranceModel.load(path).predict([flight]) == small_model.predict([flight])


def test_refuses_a_model_from_another_sklearn(small_model, tmp_path):
    path = tmp_path / "old.joblib"
    dataclasses.replace(small_model, sklearn_version="0.1").save(path)
    with pytest.raises(RuntimeError, match="saved with scikit-learn 0.1"):
        EnduranceModel.load(path)


def test_refuses_other_files(tmp_path):
    path = tmp_path / "other.joblib"
    path.write_bytes(pickle.dumps({"not": "a model"}))
    with pytest.raises(TypeError):
        EnduranceModel.load(path)
