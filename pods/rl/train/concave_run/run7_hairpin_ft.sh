#!/bin/bash
# Fine-tune run7's final policy (50M) on styled hairpins only, STEPS more steps, run7's settings otherwise
# (guardrails 8 cm + power rule, 3-lap episodes, 30 % targeted starts; the teacher pull already faded out at 30M).
# Then evaluate every checkpoint and run7 on the 4 validation families, hard tracks and ICRA.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
TAG=${TAG:-run7ft}; STEPS=${STEPS:-10000000}; CK=${CK:-2000000}; W=${WORKERS:-12}
CFG='{"power_lat": 8.0, "wall_margin": 0.08, "max_laps": 3, "tip_share": 0.3}'
MIX='{"concave": 0.0, "concave_styled": 0.0, "hairpin_styled": 1.0}'
RUNS=train_v2/runs; LOGS=logs/$TAG; mkdir -p "$LOGS"
caffeinate -dimsu -w $$ &
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }
log "fine-tune run7_L/final.zip on hairpin_styled only, $STEPS steps, cfg $CFG"
$PY -u train_v2/train.py --name ${TAG}_hp --seed 1 --resume $RUNS/run7_L/final.zip --steps $STEPS --workers $W \
  --shaping 2.0 --shaping-until 30000000 --ckpt $CK --cfg "$CFG" --mix-start "$MIX" > "$LOGS/${TAG}_hp.log" 2>&1 \
  || { log "training FAILED, see $LOGS/${TAG}_hp.log"; exit 1; }
log "$(tail -1 "$LOGS/${TAG}_hp.log")"
cks="$RUNS/run7_L/final.zip $(ls $RUNS/${TAG}_hp/ckpt_*_steps.zip $RUNS/${TAG}_hp/final.zip)"
$PY -u evaluate_concave.py $cks --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra \
  --out "$LOGS/final_eval.json" > "$LOGS/final_eval.log" 2>&1 || log "evaluation FAILED"
log "all done; results in $LOGS/final_eval.log"
