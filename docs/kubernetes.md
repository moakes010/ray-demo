# Running on Kubernetes

`k8s/run_kind.sh` builds the image, starts a local [kind](https://kind.sigs.k8s.io/) cluster, installs
KubeRay 1.7.0 and Kueue 0.19.0, and runs four jobs. CI runs the same script on every code change.

## What the script checks

1. **Queueing.** It submits jobs with 4, 2 and 1 workers together. The budget in `k8s/queue.yaml` is
   2.3 CPUs. The largest job asks for 2.2 (head and four workers), and no two of these jobs fit
   together, so Kueue admits one and holds the others until its quota is released.
2. **Scaling.** Each job runs the same 2,400 flights, and the timing starts after every worker has
   warmed up.
3. **Recovery.** A fourth job starts with two workers, and one worker pod is force-deleted five seconds
   into the work. Ray reruns the lost tasks, KubeRay replaces the pod, and the job finishes.
4. **Correctness.** All four runs must print the same checksum, and the fourth must report a lost node.

## Choices worth knowing about

- **Whole jobs are admitted, not pods.** Kueue counts the head and workers together. Without that, two
  half-started clusters can each hold CPUs the other needs.
- **Clusters are temporary.** Kueue needs `shutdownAfterJobFinishes: true`. Each job gets its own Ray
  cluster, and its quota is freed when the job ends.
- **Token authentication is on.** Ray 2.61 requires it by default. With KubeRay 1.7, the RayJob must
  set `authOptions.mode: token`, or the head pod won't start.
- **The head runs no tasks.** `num-cpus: "0"` keeps work on the workers, so heavy tasks can't starve
  the head. The head is still a single point of failure: if it dies, the job fails.
- **Equal workers.** Each worker is capped at half a CPU, so four of them leave the test machine some
  headroom. That makes the runs slower but the comparison fairer.

## Moving to a real cluster

1. Push the image to a registry and change `image` in `k8s/rayjob.yaml`.
2. Raise the worker CPU and memory, and set the worker `num-cpus` to match.
3. Set the quotas in `k8s/queue.yaml` to your real budget.
4. To run `demo.py` instead of `scaling.py`, pass `--address auto --storage <shared path>`. Ray Tune
   needs storage that every node can reach. This combination hasn't been tested here.

Not covered: autoscaling, GPU workers, metrics and dashboards, and recovery from losing the head.
