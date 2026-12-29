#!/usr/bin/env bash
# Run the workload on a local Kubernetes cluster (kind) with KubeRay and Kueue:
#   1. queue three RayJobs at once with 4, 2 and 1 workers, and measure each
#   2. run one more and delete a worker pod while it is working
# Every run must give the same checksum. Needs docker, kind, kubectl, helm and envsubst.
set -euo pipefail
cd "$(dirname "$0")/.."

KUBERAY_VERSION=1.7.0
KUEUE_VERSION=0.19.0
export FLIGHTS=${FLIGHTS:-2400}
OUT=${OUT:-k8s_results.jsonl}
: > "$OUT"

submit() { NAME=$1 WORKERS=$2 envsubst < k8s/rayjob.yaml | kubectl create -f -; }
state()  { kubectl get rayjob "$1" -o jsonpath='{.status.jobDeploymentStatus}/{.status.jobStatus}' 2>/dev/null || true; }
logs()   { kubectl logs "job/$1" --tail=-1 2>/dev/null || true; }

wait_done() {
  for _ in $(seq 1 180); do
    case "$(state "$1")" in
      Complete/SUCCEEDED) logs "$1" | grep '^RESULT' | sed "s/^RESULT {/{\"run\": \"$1\", /" | tee -a "$OUT"; return 0 ;;
      Failed/*|*/FAILED) echo "$1 failed"; logs "$1" | tail -40; return 1 ;;
    esac
    sleep 5
  done
  echo "$1 timed out in state $(state "$1")"; return 1
}

echo "== cluster, KubeRay $KUBERAY_VERSION, Kueue $KUEUE_VERSION"
kind get clusters 2>/dev/null | grep -qx ray-demo || kind create cluster --name ray-demo --wait 120s
helm repo add kuberay https://ray-project.github.io/kuberay-helm/ >/dev/null
helm upgrade --install kuberay-operator kuberay/kuberay-operator --version "$KUBERAY_VERSION" --wait --timeout 5m >/dev/null
helm upgrade --install kueue oci://registry.k8s.io/kueue/charts/kueue --version "$KUEUE_VERSION" \
  --namespace kueue-system --create-namespace --wait --timeout 5m >/dev/null
docker build -q -t ray-demo:ci .
kind load docker-image ray-demo:ci --name ray-demo
for _ in $(seq 1 12); do kubectl apply -f k8s/queue.yaml && break || sleep 5; done   # webhook warm-up

echo "== three jobs at once; Kueue should run them one at a time"
submit workers-4 4; sleep 2; submit workers-2 2; sleep 2; submit workers-1 1
sleep 15
kubectl get workloads.kueue.x-k8s.io
for job in workers-4 workers-2 workers-1; do wait_done "$job"; done

echo "== one more job; delete a worker pod while it is working"
submit recovery 2
until logs recovery | grep -q '^STARTED'; do
  case "$(state recovery)" in Failed/*|*/FAILED) logs recovery; exit 1 ;; esac
  sleep 1
done
sleep 5
kubectl get pods -l ray.io/node-type=worker
pod=$(kubectl get pods -l ray.io/node-type=worker --field-selector=status.phase=Running -o name | head -1)
kubectl delete "$pod" --grace-period=0 --force
wait_done recovery

python3 - "$OUT" <<'PY'
import json, sys
runs = {r["run"]: r for r in map(json.loads, open(sys.argv[1]))}
assert len(runs) == 4, f"expected 4 results, got {sorted(runs)}"
assert len({r["checksum"] for r in runs.values()}) == 1, "runs disagree"
assert runs["recovery"]["nodes_lost"] >= 1, "no node was lost, so recovery wasn't tested"
base = runs["workers-1"]["seconds"]
for name, r in runs.items():
    print(f"{name:10s} {r['seconds']:7.1f} s  {base / r['seconds']:.2f}x  checksum {r['checksum']}  nodes lost {r['nodes_lost']}")
PY
