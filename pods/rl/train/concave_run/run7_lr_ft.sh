#!/bin/bash
# Fine-tune run7's final policy (50M) with a hold-then-drop learning rate: the full rate (3e-4, about 3x where run7
# ended) for the first 70 % of STEPS, then a cosine drop to 5 % of it by the end. Run7's track mix (25/25/50) and
# settings otherwise (8 cm guardrail + power rule, 3-lap episodes, 30 % targeted starts, teacher pull already 0).
# A checkpoint every 1M steps; then all are evaluated with run7 on validation, hard tracks and ICRA.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
TAG=${TAG:-run7lr}; STEPS=${STEPS:-10000000}; CK=${CK:-1000000}; W=${WORKERS:-12}
CFG='{"power_lat": 8.0, "wall_margin": 0.08, "max_laps": 3, "tip_share": 0.3}'
RUNS=train_v2/runs; LOGS=logs/$TAG; mkdir -p "$LOGS"
caffeinate -dimsu -w $$ &
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }
log "fine-tune run7_L/final.zip, run7 mix, $STEPS steps, lr 3e-4 held 70 % then cosine to 5 %, cfg $CFG"
$PY -u train_v2/train.py --name ${TAG}_ft --seed 1 --resume $RUNS/run7_L/final.zip --steps $STEPS --workers $W \
  --shaping 2.0 --shaping-until 30000000 --ckpt $CK --cfg "$CFG" --lr 3e-4 --lr-hold 0.7 --lr-end 0.05 \
  > "$LOGS/${TAG}_ft.log" 2>&1 || { log "training FAILED, see $LOGS/${TAG}_ft.log"; exit 1; }
log "$(tail -1 "$LOGS/${TAG}_ft.log")"
[ "${SKIP_EVAL:-0}" = 1 ] && exit 0
cks="$RUNS/run7_L/final.zip $(ls $RUNS/${TAG}_ft/ckpt_*_steps.zip $RUNS/${TAG}_ft/final.zip)"
$PY -u evaluate_concave.py $cks --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra \
  --out "$LOGS/final_eval.json" > "$LOGS/final_eval.log" 2>&1 || log "evaluation FAILED"
log "all done; results in $LOGS/final_eval.log"
