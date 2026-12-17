# Your own settings for launch.bash. Copy this file to launch.local.bash and edit it.
# launch.local.bash is ignored by git, so each person keeps their own paths.
# Use Git Bash paths: C:\Users\you\... becomes /c/Users/you/...
# The builds are the Windows simulator zips from the AutoDRIVE-RoboRacer-Sim-Racing releases on GitHub.

D=/c/Users/YOU/Downloads      # where you unzipped the builds

# The ICRA 2026 compete build of the AutoDRIVE Simulator (tracks icra and practice).
SIM_EXE="$D/autodrive_simulator_compete_windows/autodrive_simulator/AutoDRIVE Simulator.exe"

# Optional: a second build whose track has no centre line in tracks/ (track "none"),
# such as the Oct 24 compete build. Leave it out to use SIM_EXE for every track.
# SIM_EXE_NONE="$D/autodrive_oct24/autodrive_simulator/AutoDRIVE Simulator.exe"

# Multi-track training (track none, and the scripts in scripts/): simulator i runs
# SIM_EXES_NONE[i % count], or the build BUILD_MIX picks for it (below).
# Keep these six in this order: scripts/train_stage1_centerline.bash and scripts/train_stage2.bash
# pick builds by position (0 = Bridge ... 5 = Practice 2026). Only the paths should change.
# The folder names are examples: use whatever you unzipped each build to.
# Builds must support reset, so the IROS 2024 build is left out (its reset does nothing).
SIM_BUILD_NAMES=("Bridge (IROS 2026)" "ICRA 2026" "ICRA 2025" "CDC-TF 2025" "CDC 2024" "Practice 2026")
SIM_EXES_NONE=(
    "$D/bridge_iros_2026/autodrive_simulator/AutoDRIVE Simulator.exe"     # 0 Bridge (IROS 2026)
    "$D/compete_2026_icra/autodrive_simulator/AutoDRIVE Simulator.exe"    # 1 ICRA 2026
    "$D/compete_2025_icra/autodrive_simulator/AutoDRIVE Simulator.exe"    # 2 ICRA 2025
    "$D/compete_2025_cdc_tf/autodrive_simulator/AutoDRIVE Simulator.exe"  # 3 CDC-TF 2025
    "$D/compete_2024_cdc/autodrive_simulator/AutoDRIVE Simulator.exe"     # 4 CDC 2024
    "$D/practice_2026/autodrive_simulator/AutoDRIVE Simulator.exe"        # 5 Practice 2026
)

# Optional defaults, also changeable from the menu (options t and r).
# TRACK=icra
# RACE_LINE=tracks/icra/track3_minimum_curvature_world.csv

# BUILD_MIX (set in the environment, e.g. by the scripts in scripts/, not here): the build for each
# simulator, in port order, as positions in SIM_EXES_NONE. Example: BUILD_MIX="3 3 3 3 0 0" gives
# 4 simulators on CDC-TF 2025 and 2 on Bridge. Leave BUILD empty with it.
if [ -n "${BUILD_MIX:-}" ]; then
    _exes=() _names=()
    for _i in $BUILD_MIX; do _exes+=("${SIM_EXES_NONE[$_i]}"); _names+=("${SIM_BUILD_NAMES[$_i]}"); done
    SIM_EXES_NONE=("${_exes[@]}") SIM_BUILD_NAMES=("${_names[@]}")
    unset _exes _names _i
fi
