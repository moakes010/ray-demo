"""Tests that need a real Ray cluster. ray.cluster_utils runs several Ray nodes on one machine."""
import os
import uuid

import numpy as np
import pytest

ray = pytest.importorskip("ray")
from ray.cluster_utils import Cluster  # noqa: E402

import identify  # noqa: E402
import missions  # noqa: E402
import scaling  # noqa: E402
import tasks  # noqa: E402
from raytools import chunked, search_in_place  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.ray


@pytest.fixture
def cluster():
    """A head node that runs no tasks, plus two 2-CPU workers."""
    c = Cluster(initialize_head=True, head_node_args={"num_cpus": 0})
    c.workers = [c.add_node(num_cpus=2) for _ in range(2)]
    c.wait_for_nodes()
    ray.init(address=c.address, runtime_env={"working_dir": ROOT, "excludes": ["*.csv", "*.png"]})
    yield c
    ray.shutdown()
    c.shutdown()


@pytest.mark.parametrize("finished_first", [
    pytest.param(8, id="while-tasks-are-running"),
    pytest.param(40, id="after-results-are-stored"),
])
def test_results_survive_losing_a_worker(cluster, tmp_path, finished_first):
    """
    Kill a worker without warning. Ray must rerun the tasks that died with it, rebuild the
    results it was storing, and give exactly the same answer.
    """
    flights, chunk = 1000, 25                   # 40 simulation tasks
    expected = scaling.run_workload(flights, chunk)

    @ray.remote(num_cpus=1, max_retries=3)
    def counted_simulate(plan, substeps, folder=str(tmp_path)):
        open(os.path.join(folder, uuid.uuid4().hex), "w").close()     # one file per execution
        return tasks.simulate(plan, substeps)

    def kill_a_worker(logs):
        ray.wait(logs, num_returns=finished_first, fetch_local=False)
        cluster.remove_node(cluster.workers[1], allow_graceful=False)

    nodes = scaling.alive_nodes()
    result = scaling.run_workload(flights, chunk, simulate=counted_simulate, interfere=kill_a_worker)
    assert result == expected
    assert len(nodes - scaling.alive_nodes()) == 1
    assert len(os.listdir(tmp_path)) > flights // chunk, "nothing was rerun, so nothing was tested"


def test_in_place_search_scores_every_flight_once(cluster):
    plans = chunked(missions.fleet_plan(60), 5)
    refs = [tasks.simulate_task.remote(p, 5) for p in plans]
    study = search_in_place(identify.search_space,
                            lambda configs, group: tasks.score_circuits_task.remote(configs, *group),
                            refs, n_trials=30, batch=10)
    assert len(study.trials) == 30
    logs = [log for chunk in ray.get(refs) for log in chunk]
    pack = identify.config_to_pack(study.best_params)
    direct = np.mean([identify.voltage_rmse(pack, log) for log in logs])
    assert study.best_value == pytest.approx(direct)
