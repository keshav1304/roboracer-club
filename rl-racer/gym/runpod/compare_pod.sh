#!/usr/bin/env bash
# train_v2/compare.sh on a RunPod CPU pod with 32 vCPU (cpu5c), all 15 runs side by side. From rl-racer/gym on a pod with
# Ubuntu 24.04 and Python 3.12:
#
#   bash runpod/compare_pod.sh
#
# One core per run, because passing messages between a run's simulator processes is slow on these machines: 10 of them
# made 3,900 steps/s together, where one alone makes 1,750. Check the pod's speed first, as hosts are shared: one we
# got ran 40 times slower than the next.
#
# Copy train_v2/runs/ back before deleting the pod. On the machine you copy it to, compare.sh skips finished runs.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-/opt/rl}
if [ ! -f "$VENV/ready" ]; then
  (apt-get update && apt-get install -y python3-venv git build-essential) >/dev/null
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
  "$VENV/bin/pip" install -q -r runpod/requirements-v2.txt
  [ -d /opt/f1tenth_gym ] || git clone -q -b dev-humble https://github.com/f1tenth/f1tenth_gym /opt/f1tenth_gym
  (cd /opt/f1tenth_gym && git checkout -q bdaec14 && "$VENV/bin/pip" install -q --no-deps -e .)
  touch "$VENV/ready"
fi
export PY=$VENV/bin/python ALL_AT_ONCE=1
exec bash train_v2/compare.sh
