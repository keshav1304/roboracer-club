# Benchmark: every AutoDRIVE competition track, RL against pure pursuit

The test set is every competition track with a macOS AutoDRIVE build. None of them is used in training. Results:
[../train/notes/run18.md](../train/notes/run18.md#test-on-every-autodrive-competition-track-2026-12-28) (run18, the
policy to use),
[../train/notes/run17.md](../train/notes/run17.md#test-on-every-autodrive-competition-track-2026-12-25) and
[../train/notes/run13.md](../train/notes/run13.md#test-on-every-autodrive-competition-track-against-pure-pursuit-2026-12-20).

| Track | Build (`autodrive-builds/`) | Release |
|---|---|---|
| `icra_2026` | `2026-icra` | AutoDRIVE-RoboRacer-Sim-Racing |
| `iros_2026` | `2026-iros` | AutoDRIVE-RoboRacer-Sim-Racing |
| `practice` | `2026-icra-practice` | AutoDRIVE-RoboRacer-Sim-Racing |
| `icra_2025` | `2025-icra` | AutoDRIVE-RoboRacer-Sim-Racing |
| `cdc_tf_2025` | `2025-cdc-tf` | AutoDRIVE-RoboRacer-Sim-Racing |
| `iros_2024` | `2024-iros` | AutoDRIVE-F1TENTH-Sim-Racing |
| `cdc_2024` | `2024-cdc` | AutoDRIVE-F1TENTH-Sim-Racing |

The practice builds of 2024, 2025 and 2026 are the same track; only the 2026 one is used. The builds live outside the
repo (macOS `compete` and `practice` zips from each release's assets, unzipped, then
`chmod +x ".../AutoDRIVE Simulator.app/Contents/MacOS/AutoDRIVE Simulator"`). `tracks_info.py` holds this table.

Policies are tested in AutoDRIVE only. The gym copies of these tracks were removed on 2026-12-22, with the tools that
built them from the tracks' 3D models and from AutoDRIVE LiDAR (`build_tracks.py`, `place_model.py`,
`model_walls.py`, `race_lines.py`; in git history before that date).

## Running the test

```bash
PY=<python with the AutoDRIVE bridge> SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}' bash run_autodrive.sh rl ../policies/rl_policy_run21b_ema.npz icra_2025 3 10   # the current policy with its speed rule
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

`lines/<track>.npz` are the race lines it drives, in AutoDRIVE's world frame. They were built on the gym copies,
now removed, so they are fixed data. On CDC-TF 2025 and IROS 2024 the minimum-curvature line had turns tighter than
the car can make at all (radius 0.06 to 0.4 m; the car's tightest is 0.57 m at full lock), so those two lines were
reweighted until no turn was tighter than a share of full lock: 0.9 on CDC-TF 2025, 0.75 on IROS 2024 (at 0.9 pure
pursuit ran wide in the bottom U-turn at x1.0; it needs steering left over to correct with).

## Known problems

- **IROS 2024 and CDC-TF 2025:** pure pursuit laps both since their race lines were capped (2026-12-21). run13 does not:
  on CDC-TF 2025 it turns down into the pocket behind the barrier tip and cannot
  U-turn at its floor; on IROS 2024 it circles in the round section.
  Capping its speed at 1.5 to 3.5 m/s does not help. run17 laps both cleanly (2026-12-25); run18 laps IROS 2024 cleanly and CDC-TF 2025 in 2 of 3 attempts (2026-12-28).
- **The 2024 builds do not always put the car back at the spawn** between attempts. Run each attempt in its own
  session when that happens (IROS 2024).
