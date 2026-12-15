#!/bin/bash
# Run6, start to finish, unattended. As run5_overnight.sh, with: the track mix of bank.py SHARES 25/25/0/50 (no plain
# hairpins in training, half styled hairpins), the teacher pull starting at SHAPING = 4.0 (run5 2.0) and cloning on
# 3M teacher steps (run5 1.2M). Run5 was, vs run4: the pull fading over 30M steps (--shaping-until) and mix 25/25/20/30.
# Run4 was, vs run3:
#   - the pointed corners in the styled walls (wall_styles.py) and the teacher's shorter lookahead before tight
#     bends (teacher.py LOOK_RADIUS)
#   - Rubi's safeguards (power_lat 8.0, wall_margin 0.08) on every run, start to end
#   - 2048 steps per worker per update (run3 1024) and episodes ending after 3 laps (run3 10), so each update
#     sees many more different tracks
# Steps:
#   1. precompute: teacher lines, the 72 % teacher must drive every training entry, report the 85 % teacher
#   2. phase 1: seeds 0, 1, 2 from scratch, one after another, each stopped at 20M of a 50M plan, each starting with
#      behaviour cloning on BC teacher steps and a pull toward the teacher's line that fades to 0 by 30M (SHUNTIL)
#   3. pick: the best of the three on all validation entries
#   4. phase 2: the winner, REST more steps (80M in all), a checkpoint every 2M
#   5. compare the phase 2 checkpoint nearest 50M, the final one, run5 at 50M and 80M and run4 L on validation (each family), our hard
#      tracks and ICRA
#
#   bash run6_overnight.sh               # the real run, about 3.5 hours with 12 workers
#   SMOKE=1 bash run6_overnight.sh       # rehearsal with tiny numbers to check every step runs
#
# Logs and results go to logs/<tag>/ (overnight.log is the summary), runs to train_v2/runs/<tag>_*.
# Re-running skips any run that already has a final.zip, so it can be restarted after a crash.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=${TAG:-smoke6}; W=${WORKERS:-4}; PLAN=600000; SPLIT=240000; REST=360000; BC=20000; MID=480000; SHUNTIL=360000
  EXTRA="--eval-every 200000 --ckpt 120000"; LIMIT="--limit 8"
else
  TAG=${TAG:-run6}; W=${WORKERS:-12}; PLAN=50000000; SPLIT=20000000; REST=60000000; BC=${BC:-3000000}; MID=50000000; SHUNTIL=${SHUNTIL:-30000000}
  EXTRA=""; LIMIT=""
fi
RUNS=train_v2/runs
BCSPEED=${BCSPEED:-0.85}
SHAPING=${SHAPING:-4.0}                   # starting weight of the pull toward the teacher line (run5 2.0)
# the teacher pull fades to 0 at SHUNTIL total steps (run4: 20M), through phase 1 and into phase 2
NSTEPS=${NSTEPS:-2048}                    # steps each worker drives per update (phase 2 keeps its checkpoint's)
CFG='{"power_lat": 8.0, "wall_margin": 0.08, "max_laps": 3}'
LOGS=logs/$TAG
mkdir -p "$LOGS"
caffeinate -dimsu -w $$ &               # -s and -u too: -i alone let the Mac sleep in the run6 rehearsal
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }

log "start: tag $TAG, $W workers, phase 1 to $SPLIT of a $PLAN plan, phase 2 $REST more, cloning $BC steps at $BCSPEED, pull starts at $SHAPING and fades to 0 at $SHUNTIL steps, $NSTEPS steps per worker per update, cfg $CFG"
log "precompute"
$PY -u precompute.py $LIMIT > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed (or the teacher crashed on a training entry), see $LOGS/precompute.log"; exit 1; }
log "$(grep -E '^(train|val):' "$LOGS/precompute.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"
$PY -u precompute.py --speed $BCSPEED $LIMIT > "$LOGS/precompute_bc.log" 2>&1
log "cloning speed: $(grep -E '^(train|val):' "$LOGS/precompute_bc.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"

for s in 0 1 2; do
  n=${TAG}_s$s
  if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"; continue; fi
  log "phase 1: $n"
  $PY -u train_v2/train.py --name "$n" --seed $s --steps $PLAN --stop-at $SPLIT --workers $W --bc-steps $BC --bc-speed $BCSPEED \
    --shaping $SHAPING --shaping-until $SHUNTIL --n-steps $NSTEPS --cfg "$CFG" $EXTRA > "$LOGS/$n.log" 2>&1 || log "$n FAILED, see $LOGS/$n.log"
  log "$(tail -1 "$LOGS/$n.log")"
done

finals=$(ls $RUNS/${TAG}_s0/final.zip $RUNS/${TAG}_s1/final.zip $RUNS/${TAG}_s2/final.zip 2>/dev/null)
[ -n "$finals" ] || { log "no phase 1 checkpoints, stopping"; exit 1; }
log "pick: evaluating $(echo $finals | wc -w | tr -d ' ') phase 1 checkpoints on validation"
$PY -u evaluate_concave.py $finals --pick "$LOGS/pick.txt" --out "$LOGS/pick_eval.json" $LIMIT \
  > "$LOGS/pick.log" 2>&1 || { log "pick evaluation FAILED, see $LOGS/pick.log"; exit 1; }
read -r BEST SEED < "$LOGS/pick.txt"
log "picked $BEST (seed $SEED)"

n=${TAG}_L
if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"
else
  log "phase 2: $n from $BEST, $REST more steps"
  $PY -u train_v2/train.py --name "$n" --seed "$SEED" --resume "$BEST" --shaping $SHAPING --shaping-until $SHUNTIL --steps $REST --workers $W --cfg "$CFG" $EXTRA \
    > "$LOGS/$n.log" 2>&1 || log "$n FAILED, see $LOGS/$n.log"
  log "$(tail -1 "$LOGS/$n.log")"
fi

# the phase 2 checkpoint nearest MID steps (checkpoints are ckpt_<steps>_steps.zip)
mid=$(ls $RUNS/$n/ckpt_*_steps.zip 2>/dev/null | awk -F'ckpt_|_steps' -v m=$MID \
  '{d = $2 - m; if (d < 0) d = -d; if (best == "" || d < bd) {best = $0; bd = d}} END {print best}')
finals="$mid $(ls $RUNS/$n/final.zip $RUNS/run5_L/ckpt_49999884_steps.zip $RUNS/run5_L/final.zip $RUNS/run4_L/final.zip 2>/dev/null)"
log "final comparison: $finals"
$PY -u evaluate_concave.py $finals --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra \
  --out "$LOGS/final_eval.json" $LIMIT > "$LOGS/final_eval.log" 2>&1 || log "final evaluation FAILED"
log "all done; results in $LOGS/pick.log and $LOGS/final_eval.log"
