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
- **Recovery.** A worker is killed mid-run. The job still finishes with an identical checksum, about
  10 s late. CI repeats this on every code change.
- **Serving.** The trained model runs behind an HTTP endpoint. Answering requests in batches handles
  2.5x as many per second. When a replica is killed under load, a few requests fail and all of them
  succeed on one retry. [How it works](docs/serving.md)
- **Matching the tool to the cost of the work.** The first version gave every trial of the battery
  fit its own Ray Tune worker and took 607 s. Sending batches of candidates to the data takes
  24 s and scores 13 times as many flights. [Why](docs/design.md#two-kinds-of-search)
- **Checking models honestly.** They are tested on real batteries they never saw, against simple
  baselines, and on flight conditions missing from their training data.

## Results

**Real batteries.** Carnegie Mellon's eVTOL dataset: 20,924 flights on 22 cells. The task is to
predict, before landing, how low the voltage will drop during it.

| Prediction for a cell it has never seen | Average error |
|---|---|
| Average of the other cells | 150 mV |
| Physics | 48 mV |
| ML | 38 mV |
| **Hybrid** | **24 mV** |
| *For comparison: the same cell's previous flight* | *5 mV* |

The hybrid halves the physics model's error on a new cell. But a battery's own last flight is a far
better guide than any of these models, so they are only worth using when there is no history.
[Details](docs/design.md#real-batteries)

**Simulated drones.** 4,000 flights, 200 s in total on one 4-CPU GitHub machine with Ray 2.61.

| Stage | Ray pattern | One core (estimated) | Ray | Speedup |
|---|---|---|---|---|
| Simulate flights | Tasks; results stay in the object store | 18 s | 7 s | 2.6x |
| Fit the battery model | Optuna search and least squares, sent to the data | 80 s | 32 s | 2.5x |
| Build features | Tasks that read stage 1 results in place | 47 s | 20 s | 2.3x |
| Tune the ML models | Ray Tune, Optuna and ASHA early stopping | 185 s | 132 s | 1.4x |
| Stress test | Monte Carlo tasks | 19 s | 6 s | 3.4x |

**Kubernetes.** 2,400 flights, with each worker capped at half a CPU, run twice.

| Run | Time | Speedup | Repeat time | Repeat speedup |
|---|---|---|---|---|
| 1 worker | 97 s | 1.0x | 78 s | 1.0x |
| 2 workers | 53 s | 1.8x | 41 s | 1.9x |
| 4 workers | 31 s | 3.2x | 23 s | 3.4x |
| 2 workers, one killed | 63 s | 1.5x | 52 s | 1.5x |

All eight runs gave the same checksum, `3cd600b2b00c987a`. Times differ between the two sets because
GitHub assigns a different machine each time. The chart shows the first set.

**Serving.** 32 clients against two replicas on one 4-CPU machine.

| Case | Requests per second | Median response |
|---|---|---|
| One at a time | 123 | 264 ms |
| Batched | 302 | 107 ms |
| Batched, one replica killed | 291 | 109 ms |

The raw numbers are in [`results/`](results).

## Run it

```bash
pip install -e ".[dev]"
python -m uav_battery.demo --smoke    # quick check, under a minute on 4 CPUs
python -m uav_battery.demo            # full run, about 4 minutes on 4 CPUs
python -m uav_battery.serve           # serve the model that run trained
python -m uav_battery.load_test       # measure the endpoint

# The real battery data: a 1.5 GB download, then about 13 minutes on 4 CPUs
python -c "from uav_battery import cmu; cmu.download('evtol_data')"
python -m uav_battery.demo_cmu --data evtol_data

pytest
./k8s/run_kind.sh                     # Kubernetes runs; needs docker, kind, kubectl and helm
./k8s/run_gke.sh                      # the same runs on separate Google Cloud VMs; prints the steps
```

## Limits

- **One physical machine so far.** The Kubernetes workers are separate pods and Ray nodes, but they
  share one 4-CPU host. Real network costs and larger clusters are untested. `k8s/run_gke.sh` is
  there to test separate VMs, but has no results yet. Serving has only run outside Kubernetes.
- **CPU only.** Nothing here uses a GPU.
- **The real data covers single cells in a lab,** not whole packs in a flying aircraft.
- **The simulated battery is illustrative.** Its parameters are plausible for a 6 kg multirotor, not
  fitted to a real pack.

## Where things are

| Path | Contents |
|---|---|
| `src/uav_battery/demo.py`, `demo_cmu.py` | The two training pipelines |
| `src/uav_battery/serve.py`, `load_test.py`, `model.py` | The HTTP endpoint, its load test, and the saved model |
| `src/uav_battery/tasks.py`, `raytools.py`, `scaling.py` | Ray tasks, the search that sends candidates to the data, and the scaling and recovery workload |
| `src/uav_battery/battery.py`, `missions.py`, `identify.py`, `predict.py` | Physics, simulated flights, model fitting, predictors |
| `src/uav_battery/cmu.py`, `cmu_synthetic.py` | Carnegie Mellon data: download, loading and fitting, and generated cells for tests |
| `k8s/`, `Dockerfile` | Queue, job templates and test scripts for Kubernetes, on kind and GKE |
| `tests/` | Unit tests, plus killed workers and replicas on real Ray |
| [`docs/design.md`](docs/design.md) | The model, the Ray design choices, and full error tables |
| [`docs/serving.md`](docs/serving.md) | The endpoint, batching, and load-test results |
| [`docs/kubernetes.md`](docs/kubernetes.md) | Queue, authentication, sizing, and moving to a real cluster |
