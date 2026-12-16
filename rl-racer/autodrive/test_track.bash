#!/usr/bin/env bash
# Tests a model on one track, through launch.bash.
#
#   bash test_track.bash TRACK [gui|headless] [EPISODES] [MODEL]
#
# TRACK is a number from SIM_EXES_NONE in launch.local.bash (run with no arguments for the list).
# MODEL defaults to the newest final.zip in models/. From PowerShell, use test_track.cmd instead.
cd "$(dirname "$0")" || exit 1
[ -f launch.local.bash ] && . ./launch.local.bash

if [ $# -lt 1 ]; then
    echo "Usage: test_track TRACK [gui|headless] [EPISODES] [MODEL]"
    echo "Tracks:"
    for i in "${!SIM_EXES_NONE[@]}"; do echo "  $i) ${SIM_BUILD_NAMES[$i]:-${SIM_EXES_NONE[$i]}}"; done
    exit 1
fi

track=$1
mode=${2:-gui}
episodes=${3:-3}
model=${4:-$(find models -name final.zip -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2-)}
case "$mode" in gui) option=4 ;; headless) option=5 ;; *) echo "Mode must be gui or headless."; exit 1 ;; esac
if [ -z "${SIM_EXES_NONE[$track]:-}" ]; then echo "No track $track. Run with no arguments for the list."; exit 1; fi

# Check before answering the menu: if the test can't start, the answers would be read as menu options.
if ! docker info >/dev/null 2>&1; then echo "Docker is not running. Start Docker Desktop, wait for it, and try again."; exit 1; fi
if [ ! -f "$model" ]; then echo "Model not found: $model"; exit 1; fi

echo "Track $track:${SIM_BUILD_NAMES[$track]:-${SIM_EXES_NONE[$track]}}"
echo "Model: $model    Episodes: $episodes    Mode: $mode"
# Menu answers: test option, model, episodes, then quit when the test ends.
printf '%s\n%s\n%s\nq\n' "$option" "$model" "$episodes" | TRACK=none RACE_LINE= BUILD=$track bash launch.bash
