# RoboRacer RL Gym

End-to-end driving policy (LiDAR → steering + speed) trained with PPO in
[f1tenth_gym](https://github.com/f1tenth/f1tenth_gym), a headless Python
simulator. There's no Unity simulator and no ROS, so training runs hundreds of
times faster than the AutoDRIVE-based `roboracer-sim-competitions/rl-test`.

Single car, time-trial only. Porting the policy to AutoDRIVE is a later step
(see [Moving to AutoDRIVE later](#moving-to-autodrive-later)).

Everything runs in Docker, because f1tenth_gym has known library issues on Windows.

## Quick start

```bash
cd roboracer-rl-gym
docker compose build                                    # ~3 min first time
docker compose run --rm rl python -m f110_rl.smoke_test  # sanity check, ~30 s
docker compose run --rm rl python -m f110_rl.train --run-name ppo_spielberg --timesteps 2000000
docker compose run --rm rl python -m f110_rl.eval runs/ppo_spielberg/final_model.zip --plot runs/ppo_spielberg/eval.png
```

Watch training live with TensorBoard, then open http://localhost:6006:

```bash
docker compose up tensorboard
```

The `race/*` charts are the ones to watch: `best_lap_s`, `laps`, `crashed` and `progress_m`.

Training saves to `runs/<run-name>/`, which is on your host because the folder is mounted.
Press Ctrl+C to stop early; the model is saved on exit. To continue a run, use
`--resume runs/<name>/final_model.zip`.

## The environment (`f110_rl/env.py`)

| | |
|---|---|
| **Observation** (183 values, all in [-1, 1]) | 180 LiDAR bins (min range per bin, ÷ 10 m) · speed ÷ `v_max` · previous steering · previous speed command |
| **Action** (2 values in [-1, 1]) | steering → ±0.419 rad · speed → `v_min`…`v_max` m/s (default 1–8) |
| **Control rate** | 10 Hz (each action is held for 10 × 0.01 s physics steps) |
| **Reward** | + meters of progress along the centerline, − 0.05 × steering change, − 20 on crash |
| **Episode end** | crash (terminated), or 2 laps / 3000 steps (truncated) |
| **Starts** | random spot on the track each episode, so the policy sees every corner |

The LiDAR has 1080 beams over 270°, the same as the AutoDRIVE RoboRacer.

### Tracks

`Spielberg`, `Monza`, `Silverstone` and `Austin` are baked into the image. To train on several tracks
for better generalization, pass them all; environments are assigned to tracks round-robin:

```bash
docker compose run --rm rl python -m f110_rl.train --run-name ppo_multi --maps Spielberg Monza Silverstone Austin
```

Any other track from the [F1TENTH racetracks](https://github.com/f1tenth/f1tenth_racetracks) list
downloads automatically on first use. To make it permanent, add it to the `TRACKS` build arg in the
`Dockerfile`. `f110_rl/tracks.py` works around a naming mismatch between the track server and
f1tenth_gym v1.0.0.

**Your own track** (for example a SLAM map from the playground) needs a folder in
`/opt/f1tenth_gym/maps/<name>/` containing `<name>_map.yaml`, the image it references, and
`<name>_centerline.csv` (`x_m, y_m, w_tr_right_m, w_tr_left_m`). The centerline is required for
the progress reward and for random starts.

## Files

```
f110_rl/
  env.py         F110RaceEnv: observation/action/reward wrapper around f1tenth_gym
  train.py       PPO training (stable-baselines3), checkpoints + TensorBoard
  eval.py        lap times + speed-colored driven-line PNG
  smoke_test.py  API check, throughput, tiny PPO run
  tracks.py      track download + filename fix
Dockerfile       python 3.10, f1tenth_gym pinned to v1.0.0 branch commit, CPU torch
```

## Moving to AutoDRIVE later

The main differences to bridge:

- **Actions:** this policy outputs a *target speed* (m/s) and a steering *angle*. AutoDRIVE takes
  normalized throttle and steering. You'll need a throttle→speed mapping or a small speed
  controller, plus a check of the steering limits.
- **Physics:** tire, mass and latency differ. Expect to fine-tune in AutoDRIVE (the `rl-test`
  setup) starting from these weights.
- **LiDAR:** same beam count and field of view, but compare noise and max range.
