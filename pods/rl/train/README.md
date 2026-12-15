# RL pod: training status (2026-12-15)

End-to-end PPO driving policy: LiDAR in, steering + throttle out. Trained in our own gym, deployed in
the AutoDRIVE simulator through a ROS 2 node. Everything here lives in `pods/rl/train/`, and nothing outside
this folder was changed.

## What we changed

Built on the club's `env_v2` / `train_v2` (copied into `concave_run/`; originals untouched).

- **Tracks:**
  - A concave-hull track generator, which gives tight bends and notches.
  - Hairpin tracks: a long straight into a 180° turn.
  - Wall styles copied from real maps: pointed dead ends, bulges and thin single-line walls.
  - Every layout in 4 versions: as is, mirrored, reversed, both.
- **Track mix:** 1,200 training entries, 25% concave, 25% concave styled and 50% hairpin styled. Each worker gets
  a fixed slice of 100 and picks one at random per episode.
- **Evaluation:** 520 held-out validation entries pick the checkpoint, plus a 40-track hard set. ICRA is never
  trained on.
- **Episodes:** 7.5 s and 3 laps (was 150 s and 10 laps), so each update sees more tracks. 30% of episodes start
  just before a hard corner.
- **Crash rules in training:** a 4.5 cm guardrail around the car, and high sideways acceleration while on the
  throttle.
- **Physics:** braking refit to 111 AutoDRIVE tests (full brake 4.1 → 5.37 m/s²).
- **PPO:**
  - 12 workers × 2048 steps per update (was 512), 50M steps.
  - Behavior cloning on 1.2M teacher steps (was 400k).
  - Learning rate held, then cosine down to 2%.
  - Reward normalization, weight averaging (EMA), time penalty 0.3 (was 1.0).
- **LiDAR input:** min-pooled bins added next to the mean-pooled ones (222 numbers, was 114).
- **Tried and dropped:**
  - Curriculum.
  - 3M cloning steps.
  - A stronger pull toward the teacher.
  - An 8 cm guardrail.
  - Training to 80M.
  - The hairpin-only and learning-rate fine-tunes.

  See each run's `logs/run*/decisions.md`.

## Where we are

- **Best policy: run11 seed 0, averaged weights** (`concave_run/deploy/rl_policy_run11_s0_ema.npz`).
  - It finishes **508 of 520** validation drives cleanly (97.7%) and 38 of 40 hard-set drives.
  - With randomized starts and LiDAR noise it averages about 502.
  - Its laps are about 6% slower than the scripted teacher.
- **Run11 vs run10:** all three run11 seeds score 500-502 under jitter, against 488 and 495 for run10. So the
  run11 changes made training much more consistent across seeds.
- **Still unsolved: the ICRA 2026 track.** Every policy from run7 to run11 hits the wall in the hairpin pocket
  about 9 s (about 40 m) into the lap. It brakes hard but turns too late. Our gym copy of the track
  reproduces the crash, so it can be debugged without AutoDRIVE. The one validation layout that fails in all
  four versions (`hairpin_styled_0123`, a narrow hairpin tip) looks like the same problem.

### Validation by track family (run11 s0 EMA, clean drives)

| Family | Clean |
|---|---|
| Hairpin | 100 / 100 |
| Concave, restyled walls | 158 / 160 |
| Concave | 194 / 200 |
| Hairpin, restyled walls | 56 / 60 |
| Hard set (held out) | 38 / 40 |

The figures are in `concave_run/docs/figures/`:
- `val_overview_run11.png`: every validation layout with the drive.
- `val_crashes_run11.png`: the 12 crashes.
- `icra26_pocket_vs_training.png`: the ICRA pocket compared with training shapes.

## What run11 changed (all bundled, not yet tested one at a time)

1. **Observation v3 (222 numbers):** 108 mean-pooled LiDAR bins, then 108 min-pooled bins, then 6 car-state
   numbers. The old v2 had 114 numbers, with mean bins only.
2. **Reward normalization:** rewards only, through SB3 `VecNormalize`. Observations aren't normalized, so
   deployment needs nothing extra.
3. **Learning rate:** 3e-4 for the first 20%, then a cosine down to 6e-6.
4. **Weight averaging (EMA, decay 0.995):** saved as `ema_*.zip` next to each checkpoint.
5. **Time penalty:** 1.0 down to 0.3 per step.
6. **Jittered evaluation** (`evaluate_concave.py --jitter N`): shows how much of a score is luck. The answer is
   about ±4 out of 520.

**Next step:** leave-one-out ablations of 1-5, then go after the pocket/hairpin-tip crash.

## Layout

| Path | What it is |
|---|---|
| `concave_tracks.py`, `hairpin_tracks.py`, `hard_tracks.py`, `wall_styles.py` | Track generators. Caches are built on first run and aren't committed. |
| `train.py`, `eval.py` | The first scaffold trainer and evaluator (superseded by `concave_run/`) |
| `concave_run/env_v2/` | Gym: vehicle model with refit braking, domain randomization, observation contract (`contract.py`) |
| `concave_run/env/` | Copy of the original `race_env`, kept for reference |
| `concave_run/train_v2/` | `train.py` (PPO + behavior-cloning warm-up, EMA, reward normalization), `export_policy.py` (checkpoint to `.npz`) |
| `concave_run/evaluate_concave.py` | Validation / hard-set / ICRA evaluation, with optional jitter |
| `concave_run/run*_overnight.sh` | The exact command each run used |
| `concave_run/logs/run*/decisions.md` | Per-run write-up: what changed, why, and results. **Start here.** |
| `concave_run/logs/run*/*.log` | Summary logs (final eval, jitter eval, overnight summary) |
| `concave_run/deploy/rl_deploy_node_v2.py` | ROS 2 deploy node. Runs v2 and v3 policies, using numpy only. |
| `concave_run/deploy/rl_policy_*.npz` | Exported policies: run11 (all 6), run10 best, run7_L |
| `concave_run/deploy/rl_run_run11_*.npz` | Recorded AutoDRIVE ICRA 2026 drives for run11 |
| `concave_run/RL_STATUS_FOR_ADVICE.txt` | Longer write-up of the problem and setup (from 2026-12-05) |

**Not committed (too big, or rebuilt automatically):**
- Training checkpoints (`train_v2/runs/`, about 1.8 GB).
- Track caches and per-seed training logs.
- Full per-drive eval JSONs.
- `curriculum/`, a side experiment.

Ask Nathaniel if you need any of these.

## Running it

We used Python 3.9 with `f1tenth_gym`, `stable-baselines3` and `torch`.

```bash
cd pods/rl/train/concave_run
# evaluate a checkpoint on validation + hard set
python evaluate_concave.py train_v2/runs/run11_s0/ema_final.zip \
  --groups val_concave,val_concave_styled,val_hairpin,val_hairpin_styled,hard --jitter 3
# export a checkpoint for the deploy node
python train_v2/export_policy.py train_v2/runs/run11_s0/ema_final.zip deploy/rl_policy_mine.npz
# reproduce run11 (3 seeds, about 5 h on a laptop)
bash run11_overnight.sh
```

In AutoDRIVE, mount `concave_run/deploy` into the API container as `/rl`, then run:

```bash
python3 rl_deploy_node_v2.py rl_policy_run11_s0_ema.npz --laps 3
```
