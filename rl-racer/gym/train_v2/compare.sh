#!/usr/bin/env bash
# Compare five versions of the recipe with short runs, one change at a time, 3 seeds each. From rl-racer/gym:
#
#   START=18:00 bash train_v2/compare.sh               # waits until 18:00 today, then about 12.5 h on an M3 Pro
#   SMOKE=1 bash train_v2/compare.sh                   # rehearsal of every step with tiny numbers
#
#   base       run11's recipe
#   memory     + a short memory (../env_v2/README.md)
#   dead       + dead ends on 40 % of the layouts (../track_bank/README.md)
#   practice   + half the episodes on the tracks it crashes on most
#   fast       time costs 1.0 a step (run10's value) instead of 0.3
#
# One seed of every version before the next seed, and each round is scored when it ends, so a stopped night still
# leaves whole rounds to compare. PARALLEL=1 trains a round's versions all at once, for a machine with 32 or more vCPU
# (runpod/compare_pod.sh). Finished runs are skipped when it is started again. Results: comparison.md in LOGS.
set -uo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python3} WORKERS=${WORKERS:-10} STEPS=${STEPS:-10000000}
SET=${SET:-compare}; SEEDS_ALL=${SEEDS:-"0 1 2"}; VERSIONS=${VERSIONS:-"base memory dead practice fast"}; JIT=3; LIMIT=""
if [ "${SMOKE:-0}" = 1 ]; then SET=smoke_$SET; WORKERS=4; STEPS=120000; SEEDS_ALL=0; JIT=1; LIMIT="--limit 4"; fi
RUNS=train_v2/runs; LOGS=$RUNS/logs/$SET
mkdir -p "$LOGS"
rm -f "$LOGS/finished"
command -v caffeinate >/dev/null && caffeinate -ims -w $$ &
log() { echo "[$(date '+%d %b %H:%M:%S')] $*" | tee -a "$LOGS/progress.log"; }

if [ -n "${START:-}" ]; then
  log "waiting until $START"
  while [ "$(date +%H%M)" -lt "${START/:/}" ]; do sleep 20; done
fi
log "start: versions $VERSIONS, seeds $SEEDS_ALL, $STEPS steps each"
OMP_NUM_THREADS=1 $PY -u track_bank/precompute.py --dead-ends 0.4 $LIMIT > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed, see $LOGS/precompute.log"; exit 1; }

train() {                                                                # version, seed
  local MEM="" DEAD=0 PRACTICE=0 TIMEP=0.3
  case $1 in
    base) ;;
    memory) MEM="5, 10, 20, 40" ;;
    dead) DEAD=0.4 ;;
    practice) PRACTICE=0.5 ;;
    fast) TIMEP=1.0 ;;
    *) log "unknown version $1"; return ;;
  esac
  [ -f "$RUNS/${SET}_$1_s$2/final.zip" ] && return
  log "train $1, seed $2"
  TAG=${SET}_$1 SEEDS=$2 MEMORY=$MEM DEAD=$DEAD PRACTICE=$PRACTICE TIME_PENALTY=$TIMEP EVAL=0 PRE=0 PARALLEL=0 \
    bash train_v2/train_bank.sh >/dev/null 2>&1
}

for s in $SEEDS_ALL; do
  fin=""; pids=""
  for v in $VERSIONS; do
    if [ "${PARALLEL:-0}" = 1 ]; then train "$v" "$s" & pids="$pids $!"; else train "$v" "$s"; fi
  done
  # shellcheck disable=SC2086
  [ -n "$pids" ] && wait $pids
  for v in $VERSIONS; do
    n=$RUNS/${SET}_${v}_s$s
    if [ -f "$n/final.zip" ]; then log "$v, seed $s trained"; fin="$fin $n/final.zip $n/ema_final.zip"
    else log "$v, seed $s FAILED, see $RUNS/logs/${SET}_$v"; fi
  done
  [ -n "$fin" ] || continue
  log "score seed $s"
  # shellcheck disable=SC2086
  OMP_NUM_THREADS=1 $PY -u train_v2/evaluate_bank.py $fin --groups val,val_concave_dead,val_hairpin_dead,hard,real \
    --jitter $JIT --out "$LOGS/scores_s$s.json" $LIMIT > "$LOGS/scores_s$s.log" 2>&1 || log "scoring seed $s FAILED"
  $PY train_v2/compare_versions.py "$LOGS"/scores_s*.json > "$LOGS/comparison.md" 2>> "$LOGS/progress.log" \
    && log "results so far in $LOGS/comparison.md"
done
log "done"
touch "$LOGS/finished"
