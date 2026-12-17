#!/usr/bin/env bash
# Stage 1 of a fresh model: follow the centre line strictly, on 5 tracks with 6 headless simulators.
# Ports in order: CDC-TF 2025, Bridge (IROS 2026), ICRA 2026, ICRA 2025, Practice 2026, CDC-TF 2025.
# Reward preset 'centerline' (progress 1/m, -2*ey^2 and -0.5*(1-cos heading error) per step, crash or
# more than 0.4 m off the line: -10 and the episode ends), throttle 0.03..0.10 (about 0.75-2.5 m/s),
# every episode starts at the spawn (random starts cost 20-40 s of scripted driving each, which cut
# training to 18 steps/s while episodes were 2 s long; turn them back on later), stall 10 s / 1 m,
# wrong way 2 m, action noise 0.5, entropy bonus 0.001 falling to 0 over 5M steps.
# Arg: a model to continue from (optional; empty starts a fresh one).
# Needs SIM_EXES_NONE with all six builds in launch.local.bash, in the order of
# launch.local.example.bash (BUILD_MIX picks builds by position in that list).
cd "$(dirname "$0")/.." || exit 1     # the project folder, wherever it is
mkdir -p logs
export WATCH_WINDOW= BUILD_MIX="3 0 1 2 5 3" BUILD= TRACK=none RACE_LINE= \
    EXTRA_TRAIN_ARGS="--track cdc_tf_2025,bridge_2026,icra,icra_2025,practice,cdc_tf_2025 --reward centerline --max-ey 0.4 --throttle-range 0.03 0.10 --throttle-ramp-steps 0 --stall-s 10 --stall-m 1 --wrong-way-m 2 --random-start 0 --init-std 0.5 --ent-coef 0.001 --ent-decay-steps 5000000"
if [ -n "${1:-}" ]; then
    printf '3\n%s\nheadless\n6\n100000000\ncuda\nq\n' "$1" | bash launch.bash 2>&1 | tee -i -a logs/training_console.log
else
    printf '2\n6\n100000000\ncuda\nq\n' | bash launch.bash 2>&1 | tee -i -a logs/training_console.log
fi
