"""The HTTP endpoint, on a real local Ray Serve."""
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

ray = pytest.importorskip("ray")
from ray import serve  # noqa: E402

from uav_battery import load_test  # noqa: E402
from uav_battery.serve import build  # noqa: E402

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module")
def service(small_model):
    ray.init(num_cpus=4)
    serve.run(build(small_model, replicas=2))
    yield small_model
    serve.shutdown()
    ray.shutdown()


@pytest.fixture(scope="module")
def flights():
    return load_test.sample_requests(20)


def post(flight):
    return requests.post(load_test.URL, json=flight, timeout=30)


def test_concurrent_answers_match_the_model(service, flights):
    with ThreadPoolExecutor(20) as pool:
        replies = list(pool.map(post, flights))
    assert [r.status_code for r in replies] == [200] * len(flights)
    for flight, reply in zip(flights, replies):
        direct = service.predict([flight])[0]
        assert reply.json()["seconds_left"] == pytest.approx(direct["seconds_left"])
        assert reply.json()["outside_training_range"] == direct["outside_training_range"]


@pytest.mark.parametrize("change, complaint", [
    (dict(voltage=[24.0] * 10, current=[20.0] * 10), "at least 61"),
    (dict(current=[20.0] * 61), "same number of samples"),
    (dict(temp_c=900), "less than or equal to 60"),
    (dict(cycles=None), "valid number"),
    (dict(voltage=[-1.0] * 100, current=[20.0] * 100), "greater than 0"),
])
def test_bad_requests_get_a_clear_error(service, change, complaint):
    good = {"temp_c": 20.0, "cycles": 100, "voltage": [24.0] * 100, "current": [20.0] * 100}
    reply = post({**good, **change})
    assert reply.status_code == 422
    assert complaint in reply.text


def test_a_killed_replica_is_replaced(service, flights):
    before = set(load_test.replica_pids())
    assert len(before) == 2
    load_test.kill_one_replica()
    deadline = time.time() + 60
    while len(alive := set(load_test.replica_pids())) < 2 or alive == before:
        assert time.time() < deadline, "the replica was not replaced"
        time.sleep(0.5)
    assert len(alive & before) == 1
    assert post(flights[0]).status_code == 200
