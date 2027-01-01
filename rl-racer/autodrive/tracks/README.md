# Tracks

Coordinates are in the simulator's world frame, in metres. `s = 0` is near the spawn at (0.8, 3.16).

| File | Used by | Contents |
| --- | --- | --- |
| `icra/icra_centerline.csv` | Training (track `icra`) | Centre line with track widths: `x_m, y_m, w_tr_right_m, w_tr_left_m`. 58 m long |
| `icra/track3_minimum_curvature_world.csv` | Training with `--race-line` | Minimum-curvature race line: `x_m, y_m`. Points every 0.1 m, 65.4 m, closed loop, same direction as the track |
| `icra/icra_line.csv` | Not used | Older line from the club's gym, in a different frame |
| `icra/icra_map.png`, `icra/icra_map.yaml` | Reference | Occupancy map (0.05 m per pixel) and its origin |
| `icra/icra_view.png` | Reference | Picture of the track |
| `cdc_tf_2025/cdc_tf_2025_centerline.csv` | Track `cdc_tf_2025` (the `2025-cdc-tf` build) | Centre line recorded 2026-12-10 with `rl/record_centerline.py`: `x_m, y_m, w_tr_right_m, w_tr_left_m`. 50.3 m. The widths are rough (nearest wall from the LIDAR) |
| `iros_2026/…` | Track `iros_2026` (the `2026-iros` build) | Centre line recorded 2026-12-14 with a `--route` (the gap driver crashed at the four V corners), 45.3 m. Same set of files as CDC-TF below |
| `icra_2025/…` | Track `icra_2025` (the `2025-icra` build) | Centre line recorded 2026-12-14 by the gap driver (5 crashes, cut out) and centred on the LIDAR wall map, 58.3 m. Not the same track as `icra`, though the same length |
| `cdc_2024/…` | Nothing yet | A failed attempt: the gap driver got stuck in a wedge in the unexplored south-west part, and this build's LIDAR smears the walls. Only the map and drive log |
| `centerlines_overview.png` | Reference | The five centre lines side by side |
| `cdc_tf_2025/cdc_tf_2025_route.csv` | Recording | Hand-placed waypoints the recorder followed (see below) |
| `cdc_tf_2025/cdc_tf_2025_map.png`, `…_centerline.png`, `…_driven.csv`, `…_scans.npy` | Reference | LIDAR map, the centre line plot, the raw drive log and the LIDAR hits in world coordinates |
| `practice/…` | Track `practice` | The same set for the club's practice track (30.7 m). Neither compete build contains it |

## Recording a centre line for a build that has none

`rl/record_centerline.py` drives one slow lap (about 1 m/s) with a LIDAR "follow the gap" driver and
turns the path into a centre line: each logged position is moved sideways to the middle between the
nearest walls on the left and right, then smoothed and resampled every 0.1 m. It starts at the spawn
and runs in the driving direction. Start one simulator of the build on port 4567, then:

    python rl/record_centerline.py --port 4567 --name cdc_tf_2025

It writes `tracks/<name>/<name>_centerline.csv`, the raw `<name>_driven.csv`, a plot
`<name>_centerline.png` and a LIDAR map `<name>_map.png` (written even when the lap fails).

By default (`--centre map`) the line is centred on a map of the walls: the stretches driven twice
after a crash are cut out, a distance-to-the-nearest-wall grid is built from all the LIDAR hits, and the
path slides sideways to the middle of the track, with smoothing. `--from-log` rebuilds the line from the
saved drive log and hits without driving again. A lap counts only back within 1 m of the spawn and
facing within about 45 degrees of the start heading.

Where the gap driver picks the wrong way, give it waypoints read off the map: `--route <csv>` follows
them by pure pursuit at 0.8 m/s, then the gap driver finishes the lap. With a route that already runs
down the middle, `--max-offset 0` uses the driven path as it is (the sideways shift to the middle is
unreliable in hairpins, where the nearest wall is a barrier tip).

Check the plot before training on it. After that, `--track <name>` works. For a build mix, `--track`
takes a comma list in port order, e.g.
`--track cdc_tf_2025,cdc_tf_2025,cdc_tf_2025,cdc_tf_2025,none,none` for `BUILD_MIX="3 3 3 3 0 0"`.
Simulators with a centre line can use `--random-start` and `--wrong-way-m`; those with `none` ignore both.

**CDC-TF 2025.** The gap driver alone fails: after the bottom U, the left corridor runs on into a
dead-end bay, and the track turns hard right round the barrier tip at (-2.75, -4.5) into a pocket,
U-turns at the pocket's sloping floor, then runs north up the long channel and round the arch at the
top back to the spawn. This is where PPO models got stuck (about 26 m from the spawn). The centre
line was recorded with

    python rl/record_centerline.py --port 4567 --name cdc_tf_2025 --max-offset 0 --route tracks/cdc_tf_2025/cdc_tf_2025_route.csv

with no crashes, and checked in the environment: two laps by pure pursuit at 1 m/s along it with no
crashes, laps counted at the line, and random starts working (hairpins at s = 19.6, 24.8, 28.5, 47).

## Adding a race line

The format is a CSV with a `# x_m,y_m` header line, in world coordinates. The points should run in
the driving direction and form a closed loop. Spacing of about 0.1 m works well.

The ICRA 2026 race line comes within 0.12 m of the wall on the far-left straight, and 41 of its points
are closer than 0.25 m.

## Simulator builds (multi-track training)

Each AutoDRIVE build contains one track. These come from the official releases of
[AutoDRIVE-RoboRacer-Sim-Racing](https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing/releases)
and [AutoDRIVE-F1TENTH-Sim-Racing](https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-F1TENTH-Sim-Racing/releases)
(`autodrive_simulator_compete_windows.zip` unless noted). `2026-iros` (`iros_2026`), `2026-icra` (`icra`), `2025-icra`
(`icra_2025`), `2025-cdc-tf` (`cdc_tf_2025`) and the practice build (`practice`) have centre lines here,
all checked by driving two laps along them with no crashes; `2024-cdc` trains with track `none`, where
progress is the forward distance. (The old training launcher, removed 2026-12-31, took them from `SIM_EXES_NONE` in
`launch.local.bash`.) Testing now goes through `../../gym/benchmark/run_autodrive.sh`.

| Release | Spawn (x, y) | Reset | Notes |
| --- | --- | --- | --- |
| `2026-iros` | (0.80, 3.16) | yes | The Oct 24 build. Model `ppo_20261107_182816` was trained here |
| `2026-icra` | (0.80, 3.16) | yes | Track `icra` |
| `2026-icra` practice | (0.80, 3.16) | yes | `autodrive_simulator_practice_windows.zip`; the same file as the `2026-iros` practice build |
| `2025-icra` | (0.74, 3.16) | yes | |
| `2025-cdc-tf` | (0.75, 7.66) | yes | Similar to the IROS 2026 track near the spawn. Model 182816 got stuck at 28.7 m here without a collision being counted |
| `2024-cdc` | (0.74, 2.84) | yes | Sends LIDAR as plain text |
| `2024-iros` | (0.74, 3.16) | **no** | Its reset does nothing, so it can't be used for training |

The 2024 and 2025 builds send `V1 Speed` instead of `V1 Linear Velocity`, and the 2025 builds read
`Reset` instead of `V1 Reset`. [rl/sim_bridge.py](../rl/sim_bridge.py) handles both.

**Testing on one track:** `SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}' bash ../../gym/benchmark/run_autodrive.sh rl ../policies/rl_policy_run21b_ema.npz TRACK 3 10` (the current policy with its speed rule)
from `gym/benchmark/` (see its README).
