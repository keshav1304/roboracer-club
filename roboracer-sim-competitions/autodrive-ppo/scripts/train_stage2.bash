#!/usr/bin/env bash
# Stage 2: continue a model ($1, default the committed models/ppo_20261215_183014/final.zip) with
# the regular lap_time reward and NO centre line
# (track none on every simulator: progress is forward distance, laps counted at the spawn).
# 6 headless simulators, one per track, ports in order:
#   CDC-TF 2025, Bridge (IROS 2026), ICRA 2026, ICRA 2025, Practice 2026, CDC 2024 (new).
# Exploration bonus 0.1, entropy 0.005 falling to 0 over 10M steps, crashes do not end the episode,
# stall 10 s / 1 m, throttle kept at stage 1's 0.03..0.10 (about 0.75-2.5 m/s) so the learned
# action-to-speed mapping still holds; raise it later.
# Needs SIM_EXES_NONE with all six builds in launch.local.bash, in the order of
# launch.local.example.bash (BUILD_MIX picks builds by position in that list).
cd "$(dirname "$0")/.." || exit 1     # the project folder, wherever it is
mkdir -p logs
export WATCH_WINDOW= BUILD_MIX="3 0 1 2 5 4" BUILD= TRACK=none RACE_LINE= \
    EXTRA_TRAIN_ARGS="--reward lap_time --set-weight explore=0.1 --throttle-range 0.03 0.10 --throttle-ramp-steps 0 --stall-s 10 --stall-m 1 --crash-continues --ent-coef 0.005 --ent-decay-steps 10000000"
model="${1:-models/ppo_20261215_183014/final.zip}"
if [ ! -f "$model" ]; then
    echo "Model not found: $model. Pass the final.zip to continue from, e.g. models/<run>/final.zip." >&2
    exit 1
fi
printf '3\n%s\nheadless\n6\n100000000\ncuda\nq\n' "$model" \
    | bash launch.bash 2>&1 | tee -i -a logs/training_console.log
