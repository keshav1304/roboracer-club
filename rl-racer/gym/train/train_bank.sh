#!/usr/bin/env bash
# Train on the generated track bank with run11's recipe (notes/run11.md), then score every seed. From rl-racer/gym:
#
#   bash train/train_bank.sh                        # 3 seeds, 50M steps each
#   SMOKE=1 bash train/train_bank.sh                # rehearsal with tiny numbers, a few minutes
#   TAG=memory MEMORY="5, 10, 20, 40" bash train/train_bank.sh     # with a short memory, see ../env/README.md
#   TAG=dead DEAD=0.4 bash train/train_bank.sh      # dead ends on 40 % of the layouts, see ../track_bank/README.md
#   TAG=practice PRACTICE=0.5 bash train/train_bank.sh              # half the episodes on the tracks it crashes on
#   TAG=fast TIME_PENALTY=1.0 bash train/train_bank.sh              # time costs 1.0 a step instead of 0.3
#   TAG=fastsafe TIME_PENALTY=1.0 CRASH_PENALTY=300 bash train/train_bank.sh   # the same, with crashes costing 300
#                                                      # instead of 100, so a crash costs as much as before relative to the
#                                                      # time it saves (a crash also ends the time penalties)
#   TAG=run14 DEAD=0.4 BAYS=0.25 SWITCHBACKS=60 TEACHER_CAP=0.75 ...   # bays, switchbacks, capped teacher turns
#                                                      # (../track_bank/README.md, ../env/teacher.py)
#   EVAL=0 ... or PRE=0 ...                            # without the scoring, or without building and checking tracks
#   TAG=mine SEEDS="0 1" WORKERS=8 bash train/train_bank.sh
#   PARALLEL=1 ...                                     # all seeds at once, for a machine with 36 or more cores
#
# The recipe: 7.5 s episodes, 30 % of them starting 2-3 s before a hard corner, mean and min LiDAR bins, 1.2M steps
# of behaviour cloning, reward normalization, learning rate held for 20 % then cosine down to 2 %, weight averaging.
# A seed whose final.zip exists is skipped, so a stopped script can be started again.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export TEACHER_TURN_CAP=${TEACHER_CAP:-0}                            # read by env/teacher.py in every process
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=${TAG:-smoke}; W=${WORKERS:-4}; STEPS=${STEPS:-120000}; BC=8000; SHUNTIL=90000; CK=30000
  EXTRA="--eval-every 100000"; LIMIT="--limit 4"; SEEDS=${SEEDS:-0}; JIT=2
else
  TAG=${TAG:-bank}; W=${WORKERS:-12}; STEPS=${STEPS:-50000000}; BC=1200000; SHUNTIL=$((STEPS * 3 / 5)); CK=10000000
  EXTRA=""; LIMIT=""; SEEDS=${SEEDS:-"0 1 2"}; JIT=3
fi
CFG=${CFG:-'{"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3, "max_steps": 150, "scan_pool": "meanmin", "reward_weights": {"time": '"${TIME_PENALTY:-0.3}"', "crash": '"${CRASH_PENALTY:-100}"'}, "memory": ['"${MEMORY:-}"']}'}
RUNS=train/runs
LOGS=$RUNS/logs/$TAG
mkdir -p "$LOGS"
command -v caffeinate >/dev/null && caffeinate -ims -w $$ &          # keep a Mac awake while this runs
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/summary.log"; }

[ "${PRE:-1}" = 0 ] || log "tracks and teacher lines"
[ "${PRE:-1}" = 0 ] || OMP_NUM_THREADS=1 "$PY" -u track_bank/precompute.py $LIMIT --dead-ends "${DEAD:-0}" \
  --bays "${BAYS:-0}" --switchbacks "${SWITCHBACKS:-0}" > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed, see $LOGS/precompute.log"; exit 1; }

train() {
  n=${TAG}_s$1
  [ -f "$RUNS/$n/final.zip" ] && { log "$n already done, skipping"; return; }
  set -- --name "$n" --seed "$1" --steps "$STEPS" --workers "$W" --bc-steps $BC --bc-speed 0.85 \
    --shaping 2.0 --shaping-until $SHUNTIL --n-steps 2048 --ckpt $CK --cfg "$CFG" --n-epochs 10 \
    --norm-reward --ema 0.995 --lr-hold 0.2 --lr-end 0.02 --dead-ends "${DEAD:-0}" --bays "${BAYS:-0}" --switchbacks "${SWITCHBACKS:-0}" --practice "${PRACTICE:-0}" $EXTRA
  if [ -n "${COMMANDS:-}" ]; then                                       # for train_many.py: write it down, run it later
    printf '%s\0' "$LOGS/$n.log" "$@" >> "$COMMANDS"; printf '\0' >> "$COMMANDS"; return
  fi
  log "train: $n, $W workers, $STEPS steps"
  if "$PY" -u train/train.py "$@" > "$LOGS/$n.log" 2>&1
  then log "$n $(tail -1 "$LOGS/$n.log")"; else log "$n FAILED, see $LOGS/$n.log"; fi
}
pids=""
for s in $SEEDS; do
  if [ "${PARALLEL:-0}" = 1 ]; then train "$s" & pids="$pids $!"; else train "$s"; fi
done
[ -n "$pids" ] && wait $pids

[ "${EVAL:-1}" = 0 ] && exit 0
fin=$(ls $RUNS/${TAG}_s*/final.zip $RUNS/${TAG}_s*/ema_final.zip 2>/dev/null)
[ -n "$fin" ] || { log "no finished runs, stopping"; exit 1; }
VAL=val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard
DEADVAL=val_concave_dead,val_hairpin_dead
NEWVAL=val_switchback_styled,val_concave_bay,val_hairpin_bay,val_switchback_bay
OMP_NUM_THREADS=1 "$PY" -u train/evaluate_bank.py $fin --groups $VAL,$DEADVAL,$NEWVAL,icra,iros_2026 --out "$LOGS/eval.json" $LIMIT > "$LOGS/eval.log" 2>&1 \
  || log "evaluation FAILED"
OMP_NUM_THREADS=1 "$PY" -u train/evaluate_bank.py $fin --groups $VAL,$DEADVAL,$NEWVAL,real --jitter $JIT --out "$LOGS/eval_jitter.json" $LIMIT \
  > "$LOGS/eval_jitter.log" 2>&1 || log "jittered evaluation FAILED"
log "done; results in $LOGS/eval.log and $LOGS/eval_jitter.log"
