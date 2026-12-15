#!/bin/bash
# The whole concave run, start to finish, unattended:
#   1. precompute: teacher lines for every entry (bank.py: concave and hairpin, plain and styled walls), check the 72 % teacher drives
#      every training entry, and report how many the 85 % teacher (the cloning speed) drives
#   2. phase 1: three seeds from scratch, one after another, each stopped at 20M of a 50M plan, each starting with
#      behaviour cloning on BC teacher steps, a pull toward the teacher's line that fades to 0 by 20M (SHFRAC), and
#      NSTEPS steps per worker per update (1024: about 24 tracks in each update's data):
#        s0, s1  default
#        s2      with Rubi's safeguards (power_lat 8.0, wall_margin 0.08) from the start
#   3. pick: the better of s0 and s1 on all validation entries
#   4. phase 2: 30M more steps each:
#        A  the winner, as is
#        B  the winner, with Rubi's safeguards added
#        G  s2, keeping its safeguards
#   5. compare A, B and G on validation (each family separately), our hard tracks and ICRA
#
#   bash run_overnight.sh                # the real run, about 5.5 hours with 12 workers
#   SMOKE=1 bash run_overnight.sh        # rehearsal with tiny numbers (about 8 minutes) to check every step runs
#
# Logs and results go to logs/<tag>/ (overnight.log is the summary), runs to train_v2/runs/<tag>_*.
# Re-running skips any run that already has a final.zip, so it can be restarted after a crash.
# The Mac stays awake while this script runs (caffeinate); keep the lid open and the charger in.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/RoboRacers/f1tenth_gym/.venv/bin/python3}
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=${TAG:-smoke}; W=${WORKERS:-4}; PLAN=600000; SPLIT=240000; REST=360000; BC=20000
  EXTRA="--eval-every 200000 --ckpt 120000"; LIMIT="--limit 8"
else
  TAG=${TAG:-run3}; W=${WORKERS:-12}; PLAN=50000000; SPLIT=20000000; REST=30000000; BC=${BC:-1200000}
  EXTRA=""; LIMIT=""
fi
RUNS=train_v2/runs
BCSPEED=${BCSPEED:-0.85}
SHFRAC=${SHFRAC:-0.4}                     # the teacher pull fades to 0 at SHFRAC x PLAN (0.4 x 50M = the 20M split)
NSTEPS=${NSTEPS:-1024}                    # steps each worker drives per update (phase 2 keeps its checkpoint's)
GUARD='{"power_lat": 8.0, "wall_margin": 0.08}'
LOGS=logs/$TAG
mkdir -p "$LOGS"
caffeinate -i -w $$ &
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }

log "start: tag $TAG, $W workers, phase 1 to $SPLIT of a $PLAN plan, phase 2 $REST more, cloning $BC steps at $BCSPEED, pull fades by $SHFRAC of the plan, $NSTEPS steps per worker per update"
log "precompute"
$PY -u precompute.py $LIMIT > "$LOGS/precompute.log" 2>&1 \
  || { log "precompute failed (or the teacher crashed on a training entry), see $LOGS/precompute.log"; exit 1; }
log "$(grep -E '^(train|val):' "$LOGS/precompute.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"
$PY -u precompute.py --speed $BCSPEED $LIMIT > "$LOGS/precompute_bc.log" 2>&1
log "cloning speed: $(grep -E '^(train|val):' "$LOGS/precompute_bc.log" | sed -E 's/; failed.*//' | tr '\n' ' ')"

for s in 0 1 2; do
  n=${TAG}_s$s
  if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"; continue; fi
  cfg='{}'
  [ $s = 2 ] && cfg=$GUARD
  log "phase 1: $n, cfg $cfg"
  $PY -u train_v2/train.py --name "$n" --seed $s --steps $PLAN --stop-at $SPLIT --workers $W --bc-steps $BC --bc-speed $BCSPEED \
    --shaping-frac $SHFRAC --n-steps $NSTEPS --cfg "$cfg" $EXTRA > "$LOGS/$n.log" 2>&1 || log "$n FAILED, see $LOGS/$n.log"
  log "$(tail -1 "$LOGS/$n.log")"
done

finals=$(ls $RUNS/${TAG}_s0/final.zip $RUNS/${TAG}_s1/final.zip 2>/dev/null)
[ -n "$finals" ] || { log "no default phase 1 checkpoints, stopping"; exit 1; }
log "pick: evaluating $(echo $finals | wc -w | tr -d ' ') default checkpoints on validation"
$PY -u evaluate_concave.py $finals --pick "$LOGS/pick.txt" --out "$LOGS/pick_eval.json" $LIMIT \
  > "$LOGS/pick.log" 2>&1 || { log "pick evaluation FAILED, see $LOGS/pick.log"; exit 1; }
read -r BEST SEED < "$LOGS/pick.txt"
log "picked $BEST (seed $SEED)"

for br in A B G; do
  n=${TAG}_$br
  if [ -f "$RUNS/$n/final.zip" ]; then log "$n already done, skipping"; continue; fi
  from=$BEST; seed=$SEED; cfg='{}'
  [ $br = B ] && cfg=$GUARD
  [ $br = G ] && { from=$RUNS/${TAG}_s2/final.zip; seed=2; cfg=$GUARD; }
  [ -f "$from" ] || { log "$n: no $from, skipping"; continue; }
  log "phase 2: $n from $from, cfg $cfg"
  $PY -u train_v2/train.py --name "$n" --seed "$seed" --resume "$from" --steps $REST --workers $W --cfg "$cfg" $EXTRA \
    > "$LOGS/$n.log" 2>&1 || log "$n FAILED, see $LOGS/$n.log"
  log "$(tail -1 "$LOGS/$n.log")"
done

finals=$(ls $RUNS/${TAG}_A/final.zip $RUNS/${TAG}_B/final.zip $RUNS/${TAG}_G/final.zip 2>/dev/null)
log "final comparison: A, B and G on validation (each family), hard tracks, ICRA"
$PY -u evaluate_concave.py $finals --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard,icra \
  --out "$LOGS/final_eval.json" $LIMIT > "$LOGS/final_eval.log" 2>&1 || log "final evaluation FAILED"
log "all done; results in $LOGS/pick.log and $LOGS/final_eval.log"
