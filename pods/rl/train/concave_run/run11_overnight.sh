#!/bin/bash
# Run11: run10's best setup (7.5 s episodes, 10 epochs, new braking) with these changes bundled (logs/run11/decisions.md):
#   1. LiDAR: 108 min-pooled bins next to the 108 mean bins (obs v3, 222 numbers; cfg scan_pool "meanmin")
#   2. reward normalization (VecNormalize, rewards only)           --norm-reward
#   3. learning rate 3e-4 held for 20 %, cosine down to 2 % by 50M  --lr-hold 0.2 --lr-end 0.02
#   4. weight averages saved next to every checkpoint (ema_*.zip)   --ema 0.995
#   5. time penalty 1.0 -> 0.3 per step                             cfg reward_weights {"time": 0.3}
# Then: evaluation of every checkpoint (raw and averaged) with run10 ep7 s0/s1 and run7 as baselines, and a jittered
# evaluation (3 repeats with small start offsets and LiDAR noise) of all finals, to see how much of a score is luck.
# No extension: the learning rate is near 0 at the end by design. Battery guard as in run9.
#   bash run11_overnight.sh            # the real run (3 seeds)
#   SMOKE=1 bash run11_overnight.sh    # rehearsal with tiny numbers
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=${TAG:-smoke11}; W=${WORKERS:-4}; PLAN=120000; BC=8000; SHUNTIL=90000; CK=30000
  EXTRA="--eval-every 100000"; LIMIT="--limit 4"; SEEDS=${SEEDS:-0}; JIT=2
else
  TAG=${TAG:-run11}; W=${WORKERS:-12}; PLAN=50000000; BC=1200000; SHUNTIL=30000000; CK=10000000
  EXTRA=""; LIMIT=""; SEEDS=${SEEDS:-"0 1 2"}; JIT=3
fi
RUNS=train_v2/runs
LOGS=logs/$TAG
STOP=$LOGS/STOP
mkdir -p "$LOGS"
rm -f "$STOP"
caffeinate -ims -w $$ &
$PY -u battery_guard.py "$LOGS" "$STOP" --eco ${ECO:-30} --full ${FULL:-50} --stop ${STOPPCT:-12} --duty ${DUTY:-0.45} &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }
batt() { python3 battery_guard.py --status | python3 -c "import ast,sys; print(ast.literal_eval(sys.stdin.read())['pct'])"; }
stopped() { [ -f "$STOP" ] && { log "battery stop: $(cat "$STOP")"; return 0; }; return 1; }
CFG='{"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3, "max_steps": 150, "scan_pool": "meanmin", "reward_weights": {"time": 0.3}}'

log "start: tag $TAG, $W workers, $PLAN steps per run, seeds $SEEDS, battery $(batt)%"
log "precompute"
$PY -u precompute.py $LIMIT > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed, see $LOGS/precompute.log"; exit 1; }
log "$(grep -E '^(train|val):' "$LOGS/precompute.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"

for s in $SEEDS; do
  n=${TAG}_s$s
  if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"; continue; fi
  stopped && break
  log "train: $n, battery $(batt)%"
  $PY -u train_v2/train.py --name "$n" --seed $s --steps $PLAN --workers $W --bc-steps $BC --bc-speed 0.85 \
    --shaping 2.0 --shaping-until $SHUNTIL --n-steps 2048 --ckpt $CK --cfg "$CFG" --n-epochs 10 \
    --norm-reward --ema 0.995 --lr-hold 0.2 --lr-end 0.02 --stop-file "$STOP" $EXTRA > "$LOGS/$n.log" 2>&1
  rc=$?
  [ $rc = 3 ] && { log "$(tail -1 "$LOGS/$n.log")"; break; }
  [ $rc != 0 ] && log "$n FAILED, see $LOGS/$n.log"
  log "$(tail -1 "$LOGS/$n.log"), battery $(batt)%"
done

GROUPS_ALL=val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra
cks=$(ls $RUNS/${TAG}_s*/ckpt_*_steps.zip $RUNS/${TAG}_s*/ema_*.zip $RUNS/${TAG}_s*/final.zip $RUNS/${TAG}_s*/interrupted.zip 2>/dev/null)
[ -n "$cks" ] || { log "no checkpoints, stopping"; exit 1; }
base="$RUNS/run10_ep7_e10_s0/final.zip $RUNS/run10_ep7_e10_s1/final.zip $RUNS/run7_L/final.zip"
log "evaluating $(echo $cks | wc -w | tr -d ' ') checkpoints + 3 baselines -> $LOGS/final_eval.log, battery $(batt)%"
$PY -u evaluate_concave.py $cks $base --groups $GROUPS_ALL --out "$LOGS/final_eval.json" $LIMIT \
  > "$LOGS/final_eval.log" 2>&1 || log "evaluation FAILED"
fin=$(ls $RUNS/${TAG}_s*/final.zip $RUNS/${TAG}_s*/ema_final.zip 2>/dev/null)
log "jittered evaluation ($JIT repeats) of $(echo $fin | wc -w | tr -d ' ') finals + run10 ep7 s0/s1, battery $(batt)%"
$PY -u evaluate_concave.py $fin $RUNS/run10_ep7_e10_s0/final.zip $RUNS/run10_ep7_e10_s1/final.zip \
  --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard --jitter $JIT \
  --out "$LOGS/jitter_eval.json" $LIMIT > "$LOGS/jitter_eval.log" 2>&1 || log "jittered evaluation FAILED"
log "all done; results in $LOGS/final_eval.log and $LOGS/jitter_eval.log, battery $(batt)%"
