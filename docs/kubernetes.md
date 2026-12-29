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

## Running on separate machines (GKE)

`k8s/run_gke.sh` runs the same four jobs on Google Kubernetes Engine, with one VM per worker. **It has
no results yet:** the job template has been checked against the KubeRay 1.7.0 schema and the script
dry-run with stand-in tools, but neither has run on a real GKE cluster.

```bash
export PROJECT=your-project-id
./k8s/run_gke.sh check    # tools and quota
./k8s/run_gke.sh up       # cluster, operators and image
./k8s/run_gke.sh run      # the four jobs; writes gke_results.jsonl
./k8s/run_gke.sh down     # delete the cluster and the images
```

[Cloud Shell](https://shell.cloud.google.com) should have the tools it needs. The VMs cost about $0.40
an hour with four workers up, so finish with `down`.

What differs from kind:

- **One worker per VM.** Each worker asks for a full CPU on a 2-CPU VM, so two can't share one. The
  script records how many VMs each job used and fails if any workers shared.
- **Worker VMs come and go.** The worker pool starts at zero. GKE adds VMs when Kueue admits a job, so
  the first job waits for them. The timing still starts only after every worker has warmed up.
- **A bigger budget.** The quota is 5.6 CPUs. That fits the 4-worker job (5.55 with its head and
  submitter) but not the 2 and 1-worker jobs together (6.1), so jobs still run one at a time.
- **Smaller accounts still work.** Four workers need 12 CPUs of quota. With at least 8, the script
  uses two workers and skips the 4-worker job.
- **KubeRay comes from Helm, not GKE's Ray Operator add-on.** The add-on installs an older KubeRay
  than the 1.7 this repo uses for token authentication.

To run `demo.py` instead of `scaling.py`, pass `--address auto --storage <shared path>`. Ray Tune needs
storage that every node can reach. This combination hasn't been tested here.

Not covered: Ray's own autoscaler, GPU workers, metrics and dashboards, and recovery from losing the head.
