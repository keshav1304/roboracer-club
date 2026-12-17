#!/usr/bin/env bash
# Train the current recipe on a RunPod CPU pod. Run from the repo root, or let the Dockerfile run it.
#
#   SEEDS="0 1 2" bash rl-racer/gym/runpod/train_runpod.sh
#   TAG=memory MEMORY="5, 10, 20, 40" bash rl-racer/gym/runpod/train_runpod.sh
#
# Without Docker (a plain RunPod "Ubuntu + Python" CPU pod):
#   git clone https://github.com/keshav1304/roboracer-club && cd roboracer-club
#   SETUP=1 bash rl-racer/gym/runpod/train_runpod.sh
#
# Each seed needs 12 cores. With enough of them all seeds run at once. Every setting of train_v2/train_bank.sh works.
# Writes to /workspace (RunPod's persistent volume): track_cache/ and runs/ (checkpoints, logs/TAG/ with the scores).
# TensorBoard:  tensorboard --logdir /workspace/runs/tb --bind_all
set -euo pipefail
export SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-/workspace}
export PY=${PY:-python}
export ENV_V2_TRACK_CACHE=${ENV_V2_TRACK_CACHE:-$OUT/track_cache/smooth}
export CONCAVE_TRACK_CACHE=$OUT/track_cache/concave HAIRPIN_TRACK_CACHE=$OUT/track_cache/hairpin
export STYLED_TRACK_CACHE=$OUT/track_cache/styled HARD_TRACK_CACHE=$OUT/track_cache/hard

if [ "${SETUP:-0}" = "1" ]; then
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r rl-racer/gym/runpod/requirements-v2.txt
  [ -d /opt/f1tenth_gym ] || git clone -b dev-humble https://github.com/f1tenth/f1tenth_gym /opt/f1tenth_gym
  (cd /opt/f1tenth_gym && git checkout bdaec14 && pip install --no-deps -e .)
fi

NSEED=$(echo $SEEDS | wc -w)
if [ -z "${PARALLEL:-}" ] && [ "$(nproc)" -ge $(( 12 * NSEED )) ]; then PARALLEL=1; fi
export PARALLEL=${PARALLEL:-0}
[ "$PARALLEL" = 1 ] && export OMP_NUM_THREADS=$(( $(nproc) / NSEED ))

cd rl-racer/gym
mkdir -p "$OUT/runs"
ln -sfn "$OUT/runs" train_v2/runs
echo "== $(nproc) cores, seeds [$SEEDS], all at once: $PARALLEL"
echo "== checking the physics against AutoDRIVE first"
(cd env_v2 && $PY test_v2.py)
bash train_v2/train_bank.sh
