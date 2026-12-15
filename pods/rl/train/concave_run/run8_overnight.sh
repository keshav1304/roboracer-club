#!/bin/bash
# Run8: three training regimes x 2 seeds, each straight to 50M steps (no seed picking), everything else as run7
# (cloning 1.2M teacher steps at 85 %, pull 2.0 fading to 0 at 30M, 2048 steps per worker per update, 3-lap episodes,
# 30 % targeted starts), except the guardrail wall margin: 0.045 m (run4-7: 0.08 m). 0.045 m is the largest margin at
# which the teacher at 72 % still drives all 1,200 training and 520 validation entries for 3 laps (0.05 m: 114 fail).
#   base: run7's mix (each worker uniform over its slice of the bank: 25 % concave, 25 % concave styled, 50 % hairpin styled)
#   e2h:  easy to hard: normal tracks (concave + concave styled, half each) 75 % -> 0 %, hairpin styled 25 % -> 100 %
#   h2e:  hard to easy: normal 25 % -> 100 %, hairpin styled 75 % -> 0 %
# The curriculum mix moves in a straight line over 0-50M steps, updated every rollout (about 25k steps), see
# train.py MixSchedule and race_env_v2.py set_family_weights.
#   bash run8_overnight.sh               # the real run, about 9 hours with 12 workers
#   SMOKE=1 bash run8_overnight.sh       # rehearsal with tiny numbers
# Re-running skips any run that already has a final.zip.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=${TAG:-smoke8}; W=${WORKERS:-4}; PLAN=150000; BC=8000; SHUNTIL=90000; CK=30000
  EXTRA="--eval-every 100000 --ckpt $CK"; LIMIT="--limit 8"; SEEDS="0"
else
  TAG=${TAG:-run8}; W=${WORKERS:-12}; PLAN=50000000; BC=1200000; SHUNTIL=30000000; CK=10000000
  EXTRA=""; LIMIT=""; SEEDS="0 1"
fi
RUNS=train_v2/runs
CFG='{"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3}'
E2H_START='{"concave": 0.375, "concave_styled": 0.375, "hairpin_styled": 0.25}'
E2H_END='{"concave": 0.0, "concave_styled": 0.0, "hairpin_styled": 1.0}'
H2E_START='{"concave": 0.125, "concave_styled": 0.125, "hairpin_styled": 0.75}'
H2E_END='{"concave": 0.5, "concave_styled": 0.5, "hairpin_styled": 0.0}'
LOGS=logs/$TAG
mkdir -p "$LOGS"
caffeinate -dimsu -w $$ &
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }

log "start: tag $TAG, $W workers, $PLAN steps per run, seeds $SEEDS, cfg $CFG"
log "precompute"
$PY -u precompute.py $LIMIT > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed, see $LOGS/precompute.log"; exit 1; }
log "$(grep -E '^(train|val):' "$LOGS/precompute.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"

for s in $SEEDS; do
  for arm in base e2h h2e; do
    n=${TAG}_${arm}_s$s
    if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"; continue; fi
    case $arm in
      base) MIX=();;
      e2h)  MIX=(--mix-start "$E2H_START" --mix-end "$E2H_END");;
      h2e)  MIX=(--mix-start "$H2E_START" --mix-end "$H2E_END");;
    esac
    log "train: $n"
    $PY -u train_v2/train.py --name "$n" --seed $s --steps $PLAN --workers $W --bc-steps $BC --bc-speed 0.85 \
      --shaping 2.0 --shaping-until $SHUNTIL --n-steps 2048 --ckpt $CK --cfg "$CFG" "${MIX[@]}" $EXTRA \
      > "$LOGS/$n.log" 2>&1 || log "$n FAILED, see $LOGS/$n.log"
    log "$(tail -1 "$LOGS/$n.log")"
  done
done

# every run's checkpoints (about every 10M) and finals, plus run7 at 50M
cks=$(ls $RUNS/${TAG}_*_s*/ckpt_*_steps.zip $RUNS/${TAG}_*_s*/final.zip $RUNS/run7_L/final.zip 2>/dev/null)
[ -n "$cks" ] || { log "no checkpoints, stopping"; exit 1; }
log "evaluating $(echo $cks | wc -w | tr -d ' ') checkpoints"
$PY -u evaluate_concave.py $cks --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra \
  --out "$LOGS/final_eval.json" $LIMIT > "$LOGS/final_eval.log" 2>&1 || log "evaluation FAILED"
log "all done; results in $LOGS/final_eval.log"
