# Benchmark: every AutoDRIVE competition track, RL against pure pursuit

The test set is every competition track with a macOS AutoDRIVE build. None of them is used in training. Results:
[../train/notes/run13.md](../train/notes/run13.md#test-on-every-autodrive-competition-track-against-pure-pursuit-2026-12-20).

| Track | Build (`autodrive-builds/`) | Release | Gym folder |
|---|---|---|---|
| `icra_2026` | `2026-icra` | AutoDRIVE-RoboRacer-Sim-Racing | `../env/tracks/icra` |
| `iros_2026` | `2026-iros` | AutoDRIVE-RoboRacer-Sim-Racing | `../env/tracks/iros_2026` |
| `practice` | `2026-icra-practice` | AutoDRIVE-RoboRacer-Sim-Racing | `tracks/practice` |
| `icra_2025` | `2025-icra` | AutoDRIVE-RoboRacer-Sim-Racing | `tracks/icra_2025` |
| `cdc_tf_2025` | `2025-cdc-tf` | AutoDRIVE-RoboRacer-Sim-Racing | `tracks/cdc_tf_2025` |
| `iros_2024` | `2024-iros` | AutoDRIVE-F1TENTH-Sim-Racing | `tracks/iros_2024` |
| `cdc_2024` | `2024-cdc` | AutoDRIVE-F1TENTH-Sim-Racing | `tracks/cdc_2024` |

The practice builds of 2024, 2025 and 2026 are the same track; only the 2026 one is used. The builds live outside the
repo (macOS `compete` and `practice` zips from each release's assets, unzipped, then
`chmod +x ".../AutoDRIVE Simulator.app/Contents/MacOS/AutoDRIVE Simulator"`). `tracks_info.py` holds this table.

Every gym folder here is in AutoDRIVE's world frame (spawn at about (0.8, 3.16)), so the same map serves pure
pursuit in AutoDRIVE and training or testing in the gym.

## Running the test

```bash
PY=<python with the AutoDRIVE bridge> bash run_autodrive.sh rl ../policies/rl_policy_run13_s1_ema.npz icra_2025 3 10
PY=<python with the AutoDRIVE bridge> bash sweep_pp.sh icra_2026 iros_2026 practice icra_2025 cdc_tf_2025 iros_2024 cdc_2024
```

`run_autodrive.sh` starts the driver's server, then the simulator headless (`-batchmode`) on `PORT` (4567), and
closes it after. Results go to `results/` (not in git). Laps come from the simulator's own lap counter, so every
lap time listed is a flying lap. The bridge needs python-socketio 4.2.0 and python-engineio 3.13.0
([../../autodrive/README.md](../../autodrive/README.md)).

To watch a run, start the server alone (`pp_autodrive.py ... --port 4567`, or `../../autodrive/rl/eval_ppo.py`)
and connect an AutoDRIVE window to 127.0.0.1:4567. Only one simulator may point at the port.

## Pure pursuit

`pp_autodrive.py` drives the gym teacher ([../env/teacher.py](../env/teacher.py): minimum-curvature line 0.35 m from
the walls, grip-limited speed plan, pure pursuit) in AutoDRIVE through the same control path as a gym policy. It
uses the simulator's true pose, which the policy does not get. `sweep_pp.sh` finds its fastest clean speed per track
(x1.0, x1.1, x1.2 of the plan, then x0.9 and x0.8) and runs the full test there. If the 10-lap test crashes, rerun
the next slower setting (IROS 2026 crashed at x1.1 within 10 laps and was scored at x1.0).

`lines/<track>.npz` are the race lines it drives (`race_lines.py` rebuilds them from the gym folders).

## Where the walls come from

Pure pursuit needs the walls in AutoDRIVE's coordinates. The gym's own copies of the practice track were about
0.45 m off and too wide, so the walls come from AutoDRIVE or from the tracks' 3D models:

1. `bash fetch_models.sh`: the 3D track models from
   [AutoDRIVE-RoboRacer-Racetracks](https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Racetracks)
   (BSD 2-Clause, Copyright (c) 2025, AutoDRIVE), converted to OBJ with assimp, into `models/` (not in git).
2. `python model_walls.py SRL_2024_IROS_Track ...` (needs trimesh): the duct walls cut at mid height.
3. `python place_model.py <track> --lidar | --scan-log | --paths ...`: rotation and translation into AutoDRIVE's
   world frame, saved as `tracks/<track>/placement.npz`. The model walls land within 5-9 cm (median) of AutoDRIVE's
   LiDAR where a full LiDAR recording exists. How each was placed:
   - `icra_2025`: `--paths` from run13's 3 x 10 laps (within 0.1 m of the `--lidar` fit).
   - `cdc_tf_2025`: `--lidar ../../autodrive/tracks/cdc_tf_2025/cdc_tf_2025_scans.npy`.
   - `cdc_2024`: `--paths` from run13's laps (that build's LiDAR smears the walls).
   - `iros_2024`: `--scan-log` from a slow pure pursuit drive with `--scans` (only about 12 m before the crash).
4. `python build_tracks.py <track> ...`: map and centre line with the gym's `build_from_map`, guided by a driven lap
   (`--guide-log`), a recorded centre line (`--guide-csv`) or, for IROS 2024, waypoints along its route.
   `practice` comes from a `record_centerline.py` recording instead (`--recording tracks/practice/recording`).
5. `python race_lines.py`: the race lines.

Steps 3 and 4 need scipy and the gym's packages (`../env`); every folder in `tracks/` rebuilds byte for byte.

These maps are also the gym copies for training or testing on a single test track.

## Known problems

- **IROS 2024 and CDC-TF 2025:** neither the policy nor pure pursuit finishes a lap. Both have a dead-end-like
  section (IROS 2024's round section with two hairpins around wall tips, CDC-TF 2025's pocket behind a barrier tip).
- **The 2024 builds do not always put the car back at the spawn** between attempts. Run each attempt in its own
  session when that happens (IROS 2024).
- `iros_2024`'s placement rests on 12 m of LiDAR; check it again if pure pursuit there ever gets further.
