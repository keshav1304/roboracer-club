# Your own settings for launch.bash. Copy this file to launch.local.bash and edit it.
# launch.local.bash is ignored by git, so each person keeps their own paths.
# Use Git Bash paths: C:\Users\you\... becomes /c/Users/you/...

# The ICRA 2026 compete build of the AutoDRIVE Simulator (tracks icra and practice).
SIM_EXE="/c/Users/YOU/Downloads/autodrive_simulator_compete_windows/autodrive_simulator/AutoDRIVE Simulator.exe"

# Optional: a second build whose track has no centre line in tracks/ (track "none"),
# such as the Oct 24 compete build. Leave it out to use SIM_EXE for every track.
# SIM_EXE_NONE="/c/Users/YOU/Downloads/autodrive_oct24/autodrive_simulator/AutoDRIVE Simulator.exe"

# Optional, track none only: several builds, one per simulator in turn (multi-track training).
# Simulator i runs SIM_EXES_NONE[i % count]. Builds must support reset (not the IROS 2024 build).
# SIM_EXES_NONE=(
#     "/c/Users/YOU/Downloads/autodrive_simulator_compete_windows/autodrive_simulator/AutoDRIVE Simulator.exe"
#     "/c/Users/YOU/Downloads/autodrive_tracks/compete_2025_icra/autodrive_simulator/AutoDRIVE Simulator.exe"
# )
# SIM_BUILD_NAMES=("IROS 2026" "ICRA 2025")    # optional names for menu option k, same order

# Optional defaults, also changeable from the menu (options t and r).
# TRACK=icra
# RACE_LINE=tracks/icra/track3_minimum_curvature_world.csv

# BUILD_MIX (set in the environment, not here): the build for each simulator, in port order, as
# indices into SIM_EXES_NONE. Copy the block below into launch.local.bash after SIM_EXES_NONE to use it.
# Example: BUILD_MIX="3 3 3 3 0 0" gives 4 simulators on build 3 and 2 on build 0. Leave BUILD empty.
# if [ -n "${BUILD_MIX:-}" ]; then
#     _exes=() _names=()
#     for _i in $BUILD_MIX; do _exes+=("${SIM_EXES_NONE[$_i]}"); _names+=("${SIM_BUILD_NAMES[$_i]}"); done
#     SIM_EXES_NONE=("${_exes[@]}") SIM_BUILD_NAMES=("${_names[@]}")
#     unset _exes _names _i
# fi
