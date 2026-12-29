import pytest

from uav_battery import missions, predict
from uav_battery.battery import TRUE_PACK
from uav_battery.model import EnduranceModel


@pytest.fixture(scope="session")
def small_model():
    """A quickly trained model covering every flight condition."""
    logs = missions.run_mission_batch(missions.fleet_plan(120), substeps=5)
    X, y, phys, _ = predict.build_dataset(TRUE_PACK, logs, n=8)
    config = dict(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.01)
    models = {kind: predict.fit_gbm(config, kind, X, y, phys) for kind in ("ml", "hybrid")}
    return EnduranceModel.from_training(TRUE_PACK, models, X)
