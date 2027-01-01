# AutoDRIVE RoboRacer

**What this folder is for now:** the bridge that runs a gym policy in the AutoDRIVE simulator for testing. `rl/gym_policy.py`, `rl/autodrive_env.py`, `rl/sim_bridge.py`, `rl/track.py` and `rl/eval_ppo.py`, driven by `../gym/benchmark/run_autodrive.sh` (see [../gym/benchmark/README.md](../gym/benchmark/README.md)); `tracks/` has the AutoDRIVE track data.

**The approach below, training PPO directly inside AutoDRIVE (2026-11 to 2026-12-16), was replaced by training in the gym (`../gym/`).** Its code (`launch.bash`, `scripts/`, `docker/`, `rl/train_ppo.py` and its vector env, the stage 2 model) was removed on 2026-12-31 and is on `main` up to commit 4329338. This page and `docs/` describe it.

---

# The old approach: PPO in AutoDRIVE

Trains a PPO driving policy in the real **AutoDRIVE Simulator** (RoboRacer, ICRA 2026 compete build).
The simulators run on Windows. The trainer runs in a Docker container that uses the GPU. Each
simulator connects to its own port on the container.


## Two-stage training (current)

Both scripts run `launch.bash` with 6 headless simulators and append to `logs/training_console.log`.
They need all six simulator builds listed in `launch.local.bash`, in the order given in
`launch.local.example.bash` (the scripts pick builds by position in that list).
Run them from PowerShell with Git Bash:

| Script | What it does |
| --- | --- |
| `scripts/train_stage1_centerline.bash` | Stage 1: a fresh model (or the model given as argument) follows the centre line strictly on 5 tracks (`--reward centerline --max-ey 0.4`). Result: `ppo_20261215_030127` |
| `scripts/train_stage2.bash [model.zip]` | Stage 2: continues a model with the `lap_time` reward and no centre line (track none) on 6 tracks, including CDC 2024. Defaults to `models/ppo_20261215_183014/final.zip`, the latest stage 2 model (the only one committed) |

Pass the model to continue from, e.g. `& 'C:\Program Files\Git\bin\bash.exe' scripts/train_stage2.bash models/ppo_20261215_183014/final.zip`.
Stop with `docker stop -t 60 autodrive-ppo-job` (saves `final.zip`), then close the simulators.


## Newest model

`ppo_20261215_183014`, from stage 2. Tested on 2026-12-16 on the IROS 2026 track, one of the tracks in its
training script, with an attempt ending at a crash or after 10 laps:

| Attempt | Clean laps | Average flying lap | Ended by |
| --- | --- | --- | --- |
| 1 | 1 | not timed | Crash |
| 2 | 4 | 20.1 s | Crash |
| 3 | 0 | none | Crash |
| 4 | 10 | 20.1 s | Lap limit |
| 5 | 10 | 20.1 s | Lap limit |

It is slow because training capped the throttle at 0.10, about 2.5 m/s. The other tracks have not been tested.

This test ran on a Mac without Docker or a GPU, with the simulator started by hand:

```bash
PYTHONPATH=rl python rl/eval_ppo.py --model models/ppo_20261215_183014/final.zip \
    --device cpu --track none --throttle-range 0.03 0.10 --episodes 5 --laps 10
```

Keep `--throttle-range 0.03 0.10`. Without it the throttle is scaled wrongly for this model. The Python packages were
in `docker/Dockerfile` (removed; on `main` up to 4329338).


## Three Models

These are earlier models and are not in this folder. Models 2 and 3 are on the `rl-pod-env` branch, in
`pods/rl/autodrive/models/`.

### 1. Original model
**Model:** `ppo_20261105_135745`
**Trained on:** ICRA 2026 track, 1,798,841 steps
**Tested on:** its training track, and one it never saw (IROS 2026)

**Result:** 0 laps on its training track, with crashes at the 33 m and 39 m hairpins. On the unseen track it completes smooth laps at a fast pace.

**Reward**:
| Term | Value |
| --- | --- |
| Progress | `+10 × metres along the centre line` |
| Lap | `+50` per lap |
| Collision | `-10`, and the episode ends |
| Centre line | Penalty for distance from the centre line, weight `0.05` |
| Steer rate | `-0.1 × change in steering` |
| Speed | weight `0` |

---

### 2. Fine-tuned original model
**Model:** `ppo_20261107_182816` continued from model 1 and fine-tuned on the IROS 2026 track
**Steps:** 2,335,417 in total, about 537k of them fine-tuning

**Result:** 7–8 laps per episode on the track it was fine-tuned on, best lap 10.8 s, average lap 11.3 s.

**Reward**:
| Term | Value |
| --- | --- |
| Progress | `+20 × metres driven forward` |
| Lap | `+50` per lap, from the simulator's lap counter |
| Collision | `-30`, and the episode ends |
| Speed | `+0.5 × forward speed (m/s)` |

---

### 3. Race-line model
**Model:** `ppo_20261108_054349`
**Trained on:** ICRA 2026 track, from scratch, following the minimum-curvature race line (`track3_minimum_curvature_world.csv`)
**Steps:** 1,039,495

**Result:** 0 laps. The car crashes at the same 33m hairpins like model 1. 

**Reward**:
| Term | Value |
| --- | --- |
| Progress | `+20 × metres along the race line` |
| Lap | `+100` per lap |
| Collision | `-30`, and the episode ends |
| Race line | `-2 × distance from the race line (m)`, capped at `-2` |
| Steer rate | `-0.1 × change in steering` |
| Hard deceleration | `-0.05 × (deceleration − 7 m/s²)` above 7 m/s² |
