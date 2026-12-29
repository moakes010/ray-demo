# UAV battery endurance on Ray

[![CI](https://github.com/moakes010/ray-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/moakes010/ray-demo/actions/workflows/ci.yml)
[![Kubernetes](https://github.com/moakes010/ray-demo/actions/workflows/kubernetes.yml/badge.svg)](https://github.com/moakes010/ray-demo/actions/workflows/kubernetes.yml)

**How much flight time does this drone have left?** This project answers that with a battery
physics model and machine learning, and uses it as a realistic workload for distributed
computing: Ray for training, Ray Serve for predictions, KubeRay to run on Kubernetes, and Kueue to
queue the jobs.

![Runtime on 1, 2 and 4 Kubernetes workers, seconds per stage on one core and on Ray, and prediction error by flight condition](docs/results.png)

## What it demonstrates

- **Job queueing on Kubernetes.** Three Ray jobs are submitted at once, and Kueue admits each one
  only when its whole cluster fits the CPU budget. [How it works](docs/kubernetes.md)
- **Scaling.** The same job runs about 3x faster on four workers than on one.
- **Recovery.** A worker is killed mid-run. The job still finishes with an identical checksum, 11 s
  later than an undisturbed run in one test and 24 s later in another. CI repeats this on every
  code change.
- **Serving.** The trained model runs behind an HTTP endpoint. Answering requests in batches handles
  2.6x as many per second. When a replica is killed under load, a few requests fail and all of them
  succeed on one retry. [How it works](docs/serving.md)
- **Matching the tool to the cost of the work.** The first version gave every trial of the battery
  fit its own Ray Tune worker and took 607 s. Sending batches of candidates to the data takes
  33 s and scores 13 times as many flights. [Why](docs/design.md#two-kinds-of-search)
- **Testing models on conditions they haven't seen.** An ML model trained only on normal flights
  does worse than plain physics when the payload is heavy. Simulating the whole range fixes that.

## Results

Full demo: 4,000 simulated flights, 219 s in total on one 4-CPU GitHub machine with Ray 2.61.

| Stage | Ray pattern | One core (estimated) | Ray | Speedup |
|---|---|---|---|---|
| Simulate flights | Tasks; results stay in the object store | 35 s | 11 s | 3.3x |
| Fit the battery model | Optuna, with candidates sent to the data | 78 s | 33 s | 2.4x |
| Build features | Tasks that read stage 1 results in place | 68 s | 32 s | 2.2x |
| Tune the ML models | Ray Tune, Optuna and ASHA early stopping | 185 s | 131 s | 1.4x |
| Stress test | Monte Carlo tasks | 27 s | 9 s | 3.0x |

Kubernetes: 2,400 flights, with each worker capped at half a CPU.

| Run | Time | Speedup | Repeat time | Repeat speedup |
|---|---|---|---|---|
| 1 worker | 142 s | 1.0x | 101 s | 1.0x |
| 2 workers | 79 s | 1.8x | 54 s | 1.9x |
| 4 workers | 46 s | 3.1x | 35 s | 2.9x |
| 2 workers, one killed | 90 s | 1.6x | 78 s | 1.3x |

All eight runs gave the same checksum, `2eaf1b0a816ed68a`. Times differ between the two sets because
GitHub assigns a different machine each time. The chart shows the first set.

Serving: 32 clients against two replicas on one 4-CPU machine.

| Case | Requests per second | Median response |
|---|---|---|
| One at a time | 70 | 466 ms |
| Batched | 179 | 180 ms |
| Batched, one replica killed | 164 | 192 ms |

The raw numbers are in [`results/`](results).

## Run it

```bash
pip install -e ".[dev]"
python -m uav_battery.demo --smoke    # quick check, under a minute on 4 CPUs
python -m uav_battery.demo            # full run, about 4 minutes on 4 CPUs
python -m uav_battery.serve           # serve the model that run trained
python -m uav_battery.load_test       # measure the endpoint
pytest
./k8s/run_kind.sh                     # Kubernetes runs; needs docker, kind, kubectl and helm
```

## Limits

- **One physical machine so far.** The Kubernetes workers are separate pods and Ray nodes, but they
  share one 4-CPU host. Real network costs and larger clusters are untested. Serving has only run
  outside Kubernetes.
- **CPU only.** Nothing here uses a GPU.
- **No real battery data in these results.** `demo_cmu.py` applies the same method to
  Carnegie Mellon's eVTOL battery dataset, but it has only been run on generated cells in that
  format. [Details](docs/design.md#carnegie-mellon-battery-data)
- **The simulated battery is illustrative.** Its parameters are plausible for a 6 kg multirotor, not
  fitted to a real pack.

## Where things are

| Path | Contents |
|---|---|
| `src/uav_battery/demo.py`, `demo_cmu.py` | The two training pipelines |
| `src/uav_battery/serve.py`, `load_test.py`, `model.py` | The HTTP endpoint, its load test, and the saved model |
| `src/uav_battery/tasks.py`, `raytools.py`, `scaling.py` | Ray tasks, the search that sends candidates to the data, and the scaling and recovery workload |
| `src/uav_battery/battery.py`, `missions.py`, `identify.py`, `predict.py` | Physics, simulated flights, model fitting, predictors |
| `src/uav_battery/cmu.py`, `cmu_synthetic.py` | Carnegie Mellon data: loading and fitting, and generated cells |
| `k8s/`, `Dockerfile` | Queue, job template and test script for Kubernetes |
| `tests/` | Unit tests, plus killed workers and replicas on real Ray |
| [`docs/design.md`](docs/design.md) | The model, the Ray design choices, and full error tables |
| [`docs/serving.md`](docs/serving.md) | The endpoint, batching, and load-test results |
| [`docs/kubernetes.md`](docs/kubernetes.md) | Queue, authentication, sizing, and moving to a real cluster |
