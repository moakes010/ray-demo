# Serving the model

`demo.py` saves the trained models as `model.joblib`. `serve.py` puts them behind an HTTP endpoint
with [Ray Serve](https://docs.ray.io/en/latest/serve/index.html).

```bash
python -m uav_battery.demo --smoke        # writes model.joblib
python -m uav_battery.serve               # http://127.0.0.1:8000, API docs at /docs
```

Send the battery's age and the flight so far, one sample per second (at least 61 samples):

```python
import requests
from uav_battery import missions

log = missions.run_mission(seed=1, scenario="cold")
reply = requests.post("http://127.0.0.1:8000/predict", json={
    "temp_c": log["temp_c"],
    "cycles": log["cycles"],                   # how many times the battery has been charged
    "voltage": log["v"][:300].tolist(),
    "current": log["i"][:300].tolist(),
})
print(reply.json())    # {"seconds_left": {"physics": ..., "ml": ..., "hybrid": ...}, "outside_training_range": []}
```

## Choices

- **Requests are answered in batches.** The physics forecast steps every flight forward together, so
  32 flights cost far less than 32 separate calls. Serve collects requests for up to 5 ms and answers
  them in one go.
- **Training and serving share the feature code.** Both call `predict.flight_features`, and a test
  checks that they agree.
- **It says when not to trust it.** ML trained on too few conditions does worse than plain physics
  (see [design](design.md#prediction-error)). `outside_training_range` lists any input beyond what the
  models saw in training.
- **Bad input is refused with a reason.** Short, mismatched, missing or impossible readings get a 422
  response.
- **The saved model is tied to its scikit-learn version.** Loading it under another version stops with
  a clear message, because predictions could change silently.

## Load test

`python -m uav_battery.load_test` runs 32 clients against two replicas for 20 seconds per case. Each
client waits for its answer before sending the next request. Results from one 4-CPU GitHub machine:

| Case | Requests per second | Median | 95th percentile | Failed first try | Failed after one retry |
|---|---|---|---|---|---|
| One at a time | 123 | 264 ms | 298 ms | 0 | 0 |
| Batched | 302 | 107 ms | 133 ms | 0 | 0 |
| Batched, replica killed | 291 | 109 ms | 146 ms | 11 | 0 |

Killing a replica with no warning cost 11 requests out of about 5,800, no more than one replica
holds at a time with 32 clients. Every one succeeded on a single retry, and Serve started a replacement. **Clients should retry**, which is safe because a prediction changes nothing.

The clients run on the same 4 CPUs as the service, and 32 of them are always waiting, so most of
the response time is queueing. Use these numbers to compare the cases, not as a capacity limit.

## Before using this for real

There is no login, so the server only listens on the local machine by default. It hasn't been run on
Kubernetes or across machines, and it doesn't scale up or down with traffic.
