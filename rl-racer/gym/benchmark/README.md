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

`lines/<track>.npz` are the race lines it drives (`race_lines.py` rebuilds them from the gym folders). On CDC-TF
2025 and IROS 2024 the minimum-curvature line had turns tighter than the car can make at all (radius 0.06 to 0.4 m;
the car's tightest is 0.57 m at full lock), so for the tracks in `tracks_info.TURN_CAP` `race_lines.py` reweights
the line until no turn is tighter than that share of full lock: 0.9 on CDC-TF 2025, 0.75 on IROS 2024 (at 0.9 pure
pursuit ran wide in the bottom U-turn at x1.0; it needs steering left over to correct with). The other five lines
are unchanged.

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
   - `iros_2024`: by `build_tracks.py --scan-logs` (step 4), refit to all the LiDAR of three pure pursuit drives.
4. `python build_tracks.py <track> ...`: map and centre line with the gym's `build_from_map`, guided by a driven lap
   (`--guide-log`) or a recorded centre line (`--guide-csv`).
   `practice` comes from a `record_centerline.py` recording instead (`--recording tracks/practice/recording`):
     the walls are the cells its LiDAR hit at least twice, sealed, and the centre line is the recorder's. Its hits
     were projected from the rear axle, not from the LiDAR 0.268 m ahead of it, which smeared the walls by up to
     0.27 m in the turns. The recorder now projects from the LiDAR. The saved hits were re-projected from their
     own poses, each scan matched to its pose by its bearings falling on the 1.5 degree beam grid. Replaying the
     recorder's side distances in the gym, the walls are now 2-3 cm (median) closer than AutoDRIVE's, against
     11-23 cm before. run13, clean in AutoDRIVE, crashed 8.4 m into the old copy and laps the new one cleanly.
   - `cdc_tf_2025`: `--guide-csv ../../autodrive/tracks/cdc_tf_2025/cdc_tf_2025_centerline.csv --centre-from-guide`.
     `build_from_map`'s centre line folded back on itself in the pocket behind the barrier tip (a 0.06 m turn); the
     recorded centre line is the lap the recorder drove, so it is the centre line itself.
   - `iros_2024`: `--scan-logs` with three `pp_autodrive.py --scans` drives (an earlier slow one that crashed about 12 m in,
     and two at x0.4 on the maps they built: 15.5 m, then 2 clean laps). The model does not match this build: the
     inner wall of the round section runs about 1 m further down than in the model, and the model's route went
     through it. The map is the LiDAR hits seen twice plus the model walls the LiDAR never saw through; the centre
     line is the cheapest path through `WAYPOINTS` on a cost that rises near the walls (scikit-image). After the
     refit, 82 % of the model walls are within 0.15 m of a LiDAR hit (median 1.4 cm). The scan logs (about 6 MB)
     are not in git.
5. `python race_lines.py`: the race lines.

Steps 3 and 4 need scipy and the gym's packages (`../env`); every folder in `tracks/` rebuilds byte for byte
(`iros_2024` from its scan logs).

These maps are also the gym copies for training or testing on a single test track.

## Known problems

- **IROS 2024 and CDC-TF 2025:** pure pursuit laps both since the fixes above (2026-12-21). run13 still does not,
  in AutoDRIVE or in the gym copies: on CDC-TF 2025 it turns down into the pocket behind the barrier tip and cannot
  U-turn at its floor; on IROS 2024 it circles in the round section (AutoDRIVE) or crashes in the S at its exit (gym).
  Capping its speed at 1.5 to 3.5 m/s does not help.
- **The 2024 builds do not always put the car back at the spawn** between attempts. Run each attempt in its own
  session when that happens (IROS 2024).
