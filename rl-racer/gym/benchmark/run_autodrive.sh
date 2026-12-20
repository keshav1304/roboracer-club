#!/bin/bash
# One test run in headless AutoDRIVE: the driver's server first, then the simulator, closed after.
#
#   bash run_autodrive.sh rl ../policies/rl_policy_run13_s1_ema.npz icra_2025 3 10   # a gym policy
#   bash run_autodrive.sh pp 1.0 icra_2025 3 10                                     # pure pursuit, x1.0 speed
#
# Args: DRIVER (rl|pp), MODEL or SCALE, TRACK (tracks_info.py), EPISODES, LAPS.
# Env: PY  the Python with the AutoDRIVE bridge (python-socketio 4.2, see ../../autodrive/README.md);
#      PORT (4567); OUT (results/); AUTODRIVE_BUILDS (../../../../autodrive-builds); TAG (driver_track).
# Laps come from the simulator's lap counter (--track none), so every lap time is a flying lap.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DRIVER=$1; ARG=$2; TRACK=$3; EP=${4:-3}; LAPS=${5:-10}
PY=${PY:-python3}; PORT=${PORT:-4567}; OUT=${OUT:-$HERE/results}; mkdir -p "$OUT"
BUILD=$(cd "$HERE" && "$PY" -c "from tracks_info import TRACKS, BUILDS; import os; print(os.path.join(BUILDS, TRACKS['$TRACK'][0]))")
SIM="$BUILD/autodrive_simulator/AutoDRIVE Simulator.app/Contents/MacOS/AutoDRIVE Simulator"
[ -x "$SIM" ] || { echo "no simulator at $SIM (chmod +x it after unzipping)"; exit 1; }
if [ "$DRIVER" = rl ]; then
  ARG="$(cd "$(dirname "$ARG")" && pwd)/$(basename "$ARG")"                 # the runner changes folder
  TAG=${TAG:-rl_$(basename "$ARG" .npz)_$TRACK}
  (cd "$HERE/../../autodrive" && PYTHONPATH=rl "$PY" -u rl/eval_ppo.py --model "$ARG" --device cpu --port $PORT \
     --track none --episodes $EP --laps $LAPS --log "$OUT/$TAG.npz") > "$OUT/$TAG.log" 2>&1 &
else
  TAG=${TAG:-pp_${TRACK}_x$ARG}
  "$PY" -u "$HERE/pp_autodrive.py" --line "$HERE/lines/$TRACK.npz" --port $PORT --scale $ARG --episodes $EP \
     --laps $LAPS --log "$OUT/$TAG.npz" > "$OUT/$TAG.log" 2>&1 &
fi
E=$!
sleep 3
"$SIM" -batchmode -ip 127.0.0.1 -port $PORT -logFile "$OUT/sim_$TAG.log" > /dev/null 2>&1 &
P=$!
wait $E || true
kill $P 2>/dev/null; sleep 3; kill -9 $P 2>/dev/null || true
grep -E "^episode|^best" "$OUT/$TAG.log"
