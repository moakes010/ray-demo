#!/usr/bin/env bash
# Run the workload on separate machines: GKE, with the same KubeRay and Kueue as run_kind.sh.
#
#   export PROJECT=your-project-id
#   ./k8s/run_gke.sh check    # tools and quota; costs nothing
#   ./k8s/run_gke.sh up       # cluster, operators and image
#   ./k8s/run_gke.sh run      # queueing, scaling and recovery, one VM per worker
#   ./k8s/run_gke.sh down     # delete the cluster and the images. Do this when you finish.
#
# The cluster is one e2-standard-4 for the head and the operators, plus a pool of e2-standard-2
# workers that grows from zero when Kueue admits a job and shrinks again when idle.
#
# GKE's own Ray Operator add-on is left off: it installs an older KubeRay than this repo needs
# for token authentication, and two operators would fight over the same jobs.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in check|up|run|down) ;; *) sed -n '2,8p' k8s/run_gke.sh; exit 2 ;; esac
: "${PROJECT:?set PROJECT to your Google Cloud project ID}"
export CLOUDSDK_CORE_PROJECT=$PROJECT                      # every gcloud call uses this project
export KUBECONFIG=${GKE_KUBECONFIG:-$HOME/.kube/ray-demo-gke}   # leaves your other clusters alone

KUBERAY_VERSION=1.7.0                                      # keep in step with run_kind.sh
KUEUE_VERSION=0.19.0
CLUSTER=ray-demo
ZONE=${ZONE:-us-central1-a}
REGION=${ZONE%-*}
FLIGHTS=${FLIGHTS:-2400}
OUT=${OUT:-gke_results.jsonl}
DISK_GB=40
REGISTRY=$REGION-docker.pkg.dev
# Tag the image by its contents, so changed code always gets a new image.
TAG=$(find Dockerfile pyproject.toml README.md src -type f -not -path '*egg-info*' -not -name '*.pyc' \
      | LC_ALL=C sort | git hash-object --stdin-paths | git hash-object --stdin | cut -c1-12)
IMAGE=$REGISTRY/$PROJECT/$CLUSTER/uav-battery:$TAG

say() { echo; echo "== $*"; }
cluster_exists() { gcloud container clusters describe "$CLUSTER" --zone "$ZONE" >/dev/null 2>&1; }
pool_exists() { gcloud container node-pools describe workers --cluster "$CLUSTER" --zone "$ZONE" >/dev/null 2>&1; }

check_tools() {
  local missing=0
  for tool in gcloud kubectl helm python3 git gke-gcloud-auth-plugin; do
    command -v "$tool" >/dev/null || { echo "missing: $tool"; missing=1; }
  done
  [ "$missing" = 0 ] || { echo "Cloud Shell (https://shell.cloud.google.com) has all of these."; return 1; }
}

# Print how many worker VMs the unused quota allows: 4, 2 or 0. Details go to stderr.
workers_allowed() {
  local project region
  project=$(gcloud compute project-info describe --format=json)
  region=$(gcloud compute regions describe "$REGION" --format=json)
  python3 - "$DISK_GB" "$project" "$region" <<'PY'
import json, sys
disk = int(sys.argv[1])
project, region = ({q["metric"]: q["limit"] - q["usage"] for q in json.loads(s)["quotas"]} for s in sys.argv[2:])
free = {"CPUs, all regions": project.get("CPUS_ALL_REGIONS"), "CPUs, this region": region.get("CPUS"),
        "SSD GB, this region": region.get("SSD_TOTAL_GB"), "external IPs, this region": region.get("IN_USE_ADDRESSES")}
def fits(n):
    need = {"CPUs, all regions": 4 + 2 * n, "CPUs, this region": 4 + 2 * n,
            "SSD GB, this region": disk * (1 + n), "external IPs, this region": 1 + n}
    return all(free[k] is None or free[k] >= need[k] for k in need)
for name, value in free.items():
    print(f"  unused quota: {name}: {'no limit listed' if value is None else int(value)}", file=sys.stderr)
print(next((n for n in (4, 2) if fits(n)), 0))
PY
}

quota_short() {
  echo "Not enough unused quota: two workers need 8 CPUs, $((3 * DISK_GB)) GB of SSD and 3 external IPs."
  echo "If a regional limit is the short one, try another region, e.g. ZONE=us-east1-b."
}

build_image() {
  if gcloud artifacts docker images describe "$IMAGE" >/dev/null 2>&1; then
    echo "already built: $IMAGE"
  elif [ "${BUILD:-cloud}" = local ]; then                 # GKE nodes here are x86, Apple laptops aren't
    gcloud auth configure-docker "$REGISTRY" --quiet
    docker build --platform linux/amd64 -t "$IMAGE" .
    docker push "$IMAGE"
  else
    gcloud builds submit --region "$REGION" --timeout 30m --tag "$IMAGE" .
  fi
}

check() {
  check_tools
  gcloud services enable compute.googleapis.com
  if cluster_exists; then echo "cluster $CLUSTER is already up"; return; fi
  local n; n=$(workers_allowed)
  [ "$n" -gt 0 ] || { quota_short; return 1; }
  echo "Ready: room for $n worker VMs in $REGION."
}

up() {
  check_tools
  say "enabling APIs in $PROJECT"
  gcloud services enable compute.googleapis.com container.googleapis.com \
    artifactregistry.googleapis.com cloudbuild.googleapis.com

  if ! cluster_exists; then
    local n; n=$(workers_allowed)
    [ "$n" -gt 0 ] || { quota_short; return 1; }
    say "creating the cluster in $ZONE, with up to $n worker VMs"
    gcloud container clusters create "$CLUSTER" --zone "$ZONE" --release-channel regular \
      --machine-type e2-standard-4 --num-nodes 1 --disk-type pd-balanced --disk-size "$DISK_GB" \
      --no-enable-managed-prometheus --labels "workers=$n"
  fi
  if ! pool_exists; then
    local max; max=$(gcloud container clusters describe "$CLUSTER" --zone "$ZONE" \
      --format='value(resourceLabels.workers)')
    gcloud container node-pools create workers --cluster "$CLUSTER" --zone "$ZONE" \
      --machine-type e2-standard-2 --disk-type pd-balanced --disk-size "$DISK_GB" \
      --num-nodes 0 --enable-autoscaling --min-nodes 0 --max-nodes "$max" \
      --node-taints ray-demo/worker=true:NoSchedule
  fi
  mkdir -p "$(dirname "$KUBECONFIG")"
  gcloud container clusters get-credentials "$CLUSTER" --zone "$ZONE"

  say "KubeRay $KUBERAY_VERSION, Kueue $KUEUE_VERSION"
  helm upgrade --install kuberay-operator kuberay-operator --version "$KUBERAY_VERSION" \
    --repo https://ray-project.github.io/kuberay-helm/ --wait --timeout 5m >/dev/null
  helm upgrade --install kueue oci://registry.k8s.io/kueue/charts/kueue --version "$KUEUE_VERSION" \
    --namespace kueue-system --create-namespace --wait --timeout 5m >/dev/null

  # 5.6 CPUs fits the 4-worker job (1.5 head + 4 workers + 0.05 submitter) but not the 2 and
  # 1-worker jobs together (6.1), so jobs still run one at a time.
  local ok=0
  for _ in $(seq 1 12); do                                 # webhook warm-up
    if kubectl apply -f k8s/queue.yaml && kubectl patch clusterqueue battery --type json -p '[
        {"op": "test", "path": "/spec/resourceGroups/0/coveredResources", "value": ["cpu", "memory"]},
        {"op": "replace", "path": "/spec/resourceGroups/0/flavors/0/resources/0/nominalQuota", "value": "5600m"},
        {"op": "replace", "path": "/spec/resourceGroups/0/flavors/0/resources/1/nominalQuota", "value": "16Gi"}]'
    then ok=1; break; fi
    sleep 5
  done
  [ "$ok" = 1 ] || { echo "Kueue never accepted the queue"; return 1; }

  say "image $IMAGE"
  gcloud artifacts repositories describe "$CLUSTER" --location "$REGION" >/dev/null 2>&1 ||
    gcloud artifacts repositories create "$CLUSTER" --location "$REGION" --repository-format docker
  build_image

  say "ready. To use kubectl yourself: export KUBECONFIG=$KUBECONFIG"
}

submit() {
  sed -e "s|\${NAME}|$1|g" -e "s|\${WORKERS}|$2|g" -e "s|\${FLIGHTS}|$FLIGHTS|g" -e "s|\${IMAGE}|$IMAGE|g" \
    k8s/rayjob-gke.yaml | kubectl create -f -
}
state() { kubectl get rayjob "$1" -o jsonpath='{.status.jobDeploymentStatus}/{.status.jobStatus}' 2>/dev/null || true; }
logs()  { kubectl logs "job/$1" --tail=-1 2>/dev/null || true; }
workers_of() {                                             # "pod VM" for each scheduled worker of a job
  local cluster; cluster=$(kubectl get rayjob "$1" -o jsonpath='{.status.rayClusterName}' 2>/dev/null || true)
  [ -z "$cluster" ] || kubectl get pods -l "ray.io/cluster=$cluster,ray.io/node-type=worker" \
    -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.spec.nodeName}{"\n"}{end}' 2>/dev/null | awk 'NF == 2' || true
}
explain() { kubectl get pods -o wide; kubectl get events --sort-by=.lastTimestamp | tail -15; logs "$1" | tail -40; }

wait_done() {
  local vms=0 now
  for _ in $(seq 1 240); do
    now=$(workers_of "$1" | awk '{print $2}' | sort -u | wc -l | tr -d ' ')
    [ "$now" -le "$vms" ] || vms=$now
    case "$(state "$1")" in
      Complete/SUCCEEDED)
        logs "$1" | grep '^RESULT' | sed "s/^RESULT {/{\"run\": \"$1\", \"vms\": $vms, /" | tee -a "$OUT"; return 0 ;;
      Failed/*|*/FAILED) echo "$1 failed"; explain "$1"; return 1 ;;
    esac
    sleep 5
  done
  echo "$1 timed out in state $(state "$1")"; explain "$1"; return 1
}

run() {
  check_tools
  gcloud container clusters get-credentials "$CLUSTER" --zone "$ZONE"
  build_image
  local max sizes n
  max=$(gcloud container node-pools describe workers --cluster "$CLUSTER" --zone "$ZONE" \
    --format='value(autoscaling.maxNodeCount)')
  if [ "$max" -ge 4 ]; then sizes="4 2 1"; else sizes="2 1"; fi
  : > "$OUT"
  for n in $sizes; do kubectl delete rayjob "workers-$n" --ignore-not-found; done
  kubectl delete rayjob recovery --ignore-not-found

  say "jobs with $sizes workers at once; Kueue should run them one at a time"
  for n in $sizes; do submit "workers-$n" "$n"; sleep 2; done
  sleep 15
  kubectl get workloads.kueue.x-k8s.io
  echo "The first job waits a few minutes while GKE adds worker VMs."
  for n in $sizes; do wait_done "workers-$n"; done
  kubectl get nodes -L cloud.google.com/gke-nodepool,node.kubernetes.io/instance-type

  say "one more job; delete a worker pod while it is working"
  submit recovery 2
  local started=0 pod
  for _ in $(seq 1 900); do
    if logs recovery | grep -q '^STARTED'; then started=1; break; fi
    case "$(state recovery)" in Failed/*|*/FAILED) break ;; esac
    sleep 1
  done
  [ "$started" = 1 ] || { echo "recovery never started"; explain recovery; return 1; }
  sleep 5
  workers_of recovery
  pod=$(workers_of recovery | awk 'NR == 1 {print $1}')
  kubectl delete pod "$pod" --grace-period=0 --force
  wait_done recovery

  say "results, also in $OUT"
  python3 - "$OUT" $sizes <<'PY'
import json, sys
runs = {r["run"]: r for r in map(json.loads, open(sys.argv[1]))}
expected = {f"workers-{n}" for n in sys.argv[2:]} | {"recovery"}
assert set(runs) == expected, f"expected {sorted(expected)}, got {sorted(runs)}"
base = runs["workers-1"]["seconds"]
for name, r in runs.items():
    print(f"{name:10s} {r['vms']} VMs {r['seconds']:7.1f} s  {base / r['seconds']:.2f}x  "
          f"checksum {r['checksum']}  nodes lost {r['nodes_lost']}")
assert len({r["checksum"] for r in runs.values()}) == 1, "runs disagree"
assert all(r["vms"] >= r["workers"] for r in runs.values()), "workers shared a VM"
assert runs["recovery"]["nodes_lost"] >= 1, "no node was lost, so recovery wasn't tested"
PY
  echo; echo "Finished? Run: ./k8s/run_gke.sh down"
}

down() {
  say "deleting the cluster and images from $PROJECT; gcloud asks before each"
  if cluster_exists; then gcloud container clusters delete "$CLUSTER" --zone "$ZONE"; else echo "no cluster"; fi
  if gcloud artifacts repositories describe "$CLUSTER" --location "$REGION" >/dev/null 2>&1; then
    gcloud artifacts repositories delete "$CLUSTER" --location "$REGION"; else echo "no images"; fi
  rm -f "$KUBECONFIG"
}

"$1"
