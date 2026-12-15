#!/bin/bash
# Run9: more tracks per update. Everything as run8 base (run7's 25/25/50 mix, cloning 1.2M teacher steps at 85 %,
# pull 2.0 fading to 0 at 30M, 2048 steps per worker per update, 30 % targeted starts, 4.5 cm guardrail, learning rate
# 3e-4 fading to 30 %), except the episode length and the passes per update:
#   ep15_e10: episodes cut at 15 s (300 steps), 10 epochs  -> about 2x the tracks per update
#   ep7_e10:  episodes cut at 7.5 s (150 steps), 10 epochs -> about 3.7x
#   ep15_e5:  episodes cut at 15 s, 5 epochs (half as many passes over each update)
# A cut is a time limit, not a crash: Stable Baselines bootstraps the critic's estimate there. The baseline is run8 base
# (same setup with 3-lap episodes, 2 seeds), already evaluated.
#
# Battery (30 W charger): battery_guard.py logs power to logs/run9/power.log every minute. At 30 % it switches to eco
# mode: training is paused for part of every 20 s, starting at 45 % running time and adjusted from the battery trend.
# Back to full speed at 50 %. At 12 % it creates logs/run9/STOP, which saves the current run as interrupted.zip and
# starts nothing else. Seeds: 1 per arm by default (SEEDS="0 1" for two).
# Extension: after evaluation, runs whose 50M score beats their 30M and 40M checkpoints by 5+ get 10M more steps at the
# final learning rate (9e-5), if the battery allows. Then those are evaluated too.
#   bash run9_overnight.sh              # the real run
#   SMOKE=1 bash run9_overnight.sh      # rehearsal with tiny numbers
# Re-running skips any run that already has a final.zip.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=${TAG:-smoke9}; W=${WORKERS:-4}; PLAN=120000; BC=8000; SHUNTIL=90000; CK=30000; EXT=40000
  EXTRA="--eval-every 100000"; LIMIT="--limit 8"; SEEDS=${SEEDS:-0}; MARGIN=-1000
else
  TAG=${TAG:-run9}; W=${WORKERS:-12}; PLAN=50000000; BC=1200000; SHUNTIL=30000000; CK=10000000; EXT=10000000
  EXTRA=""; LIMIT=""; SEEDS=${SEEDS:-0}; MARGIN=5
fi
ARMS=${ARMS:-"ep15_e10 ep7_e10 ep15_e5"}
RUNS=train_v2/runs
LOGS=logs/$TAG
STOP=$LOGS/STOP
mkdir -p "$LOGS"
rm -f "$STOP"
caffeinate -ims -w $$ &                   # no -d: the screen may turn off (saves power), the Mac stays awake
$PY -u battery_guard.py "$LOGS" "$STOP" --eco ${ECO:-30} --full ${FULL:-50} --stop ${STOPPCT:-12} --duty ${DUTY:-0.45} &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }
batt() { python3 battery_guard.py --status | python3 -c "import ast,sys; print(ast.literal_eval(sys.stdin.read())['pct'])"; }
stopped() { [ -f "$STOP" ] && { log "battery stop: $(cat "$STOP")"; return 0; }; return 1; }
cfg() { echo "{\"power_lat\": 8.0, \"wall_margin\": 0.045, \"max_laps\": 3, \"tip_share\": 0.3, \"max_steps\": $1}"; }

log "start: tag $TAG, $W workers, $PLAN steps per run, arms $ARMS, seeds $SEEDS, battery $(batt)%"
log "precompute"
$PY -u precompute.py $LIMIT > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed, see $LOGS/precompute.log"; exit 1; }
log "$(grep -E '^(train|val):' "$LOGS/precompute.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"

ms() { case $1 in ep15_*) echo 300;; ep7_*) echo 150;; esac; }     # episode cap in steps (20 per second)
ep() { case $1 in *_e5) echo 5;; *_e10) echo 10;; esac; }           # epochs per update
for s in $SEEDS; do
  for arm in $ARMS; do
    n=${TAG}_${arm}_s$s
    if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"; continue; fi
    stopped && break 2
    log "train: $n (max_steps $(ms $arm), $(ep $arm) epochs), battery $(batt)%"
    $PY -u train_v2/train.py --name "$n" --seed $s --steps $PLAN --workers $W --bc-steps $BC --bc-speed 0.85 \
      --shaping 2.0 --shaping-until $SHUNTIL --n-steps 2048 --ckpt $CK --cfg "$(cfg $(ms $arm))" \
      --n-epochs $(ep $arm) --stop-file "$STOP" $EXTRA > "$LOGS/$n.log" 2>&1
    rc=$?
    [ $rc = 3 ] && { log "$(tail -1 "$LOGS/$n.log")"; break 2; }
    [ $rc != 0 ] && log "$n FAILED, see $LOGS/$n.log"
    log "$(tail -1 "$LOGS/$n.log"), battery $(batt)%"
  done
done

evaluate() {   # $1 = output name, rest = checkpoints
  local out=$1; shift
  log "evaluating $# checkpoints -> $LOGS/$out.log, battery $(batt)%"
  $PY -u evaluate_concave.py "$@" --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra \
    --out "$LOGS/$out.json" $LIMIT > "$LOGS/$out.log" 2>&1 || log "evaluation FAILED"
}
# every run's checkpoints (about every 10M) and finals, plus the baselines: run8 base (both seeds) and run7 at 50M
cks=$(ls $RUNS/${TAG}_*_s*/ckpt_*_steps.zip $RUNS/${TAG}_*_s*/final.zip $RUNS/${TAG}_*_s*/interrupted.zip 2>/dev/null)
[ -n "$cks" ] || { log "no checkpoints, stopping"; exit 1; }
evaluate final_eval $cks $RUNS/run8_base_s0/final.zip $RUNS/run8_base_s1/final.zip $RUNS/run7_L/final.zip $( [ "$TAG" != run9 ] && ls $RUNS/run9_*_s0/final.zip $RUNS/run9_ep7_e10_s0/ckpt_39999984_steps.zip $RUNS/run9_ep7_e10_s0/ckpt_49999980_steps.zip 2>/dev/null)

# extension: runs still climbing at 50M get $EXT more steps at the final learning rate, battery permitting
for n in $($PY run9_pick_extend.py "$LOGS/final_eval.json" "${TAG}_" --margin $MARGIN); do
  stopped && break
  b=$(batt)
  [ "$b" -lt 25 ] && { log "skip extending $n: battery $b%"; continue; }
  arm=${n#${TAG}_}; arm=${arm%_s*}; s=${n##*_s}
  log "extend: $n by $EXT steps (still climbing at the end), battery $b%"
  $PY -u train_v2/train.py --name "${n}_ext" --seed $s --steps $EXT --workers $W --resume "$RUNS/$n/final.zip" \
    --shaping 2.0 --shaping-until $SHUNTIL --lr 9e-5 --lr-hold 1.0 --ckpt $((EXT / 2)) --cfg "$(cfg $(ms $arm))" \
    --n-epochs $(ep $arm) --stop-file "$STOP" $EXTRA > "$LOGS/${n}_ext.log" 2>&1
  log "$(tail -1 "$LOGS/${n}_ext.log"), battery $(batt)%"
done
ext=$(ls $RUNS/${TAG}_*_ext/ckpt_*_steps.zip $RUNS/${TAG}_*_ext/final.zip $RUNS/${TAG}_*_ext/interrupted.zip 2>/dev/null)
[ -n "$ext" ] && evaluate ext_eval $ext
log "all done; results in $LOGS/final_eval.log$( [ -n "$ext" ] && echo " and $LOGS/ext_eval.log"), battery $(batt)%"
