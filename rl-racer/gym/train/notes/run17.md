# Run17: traps the LiDAR can see, a convolutional encoder, memory, 30M steps (2026-12-25)

run13 failed CDC-TF 2025 and IROS 2024. On both it took a gap that leads into a dead end. In the gym it failed most
dead-end and divider tracks the same way. Run17 tries to teach it which gap to take, with five changes to run13:

1. **Only traps it can see.** A trap is a pocket at least 1.6 m deep, at least 1 m long, and longer than its mouth
   is wide. Some traps never show as closed (90 % of the pocket and of its far end in LiDAR view) from the teacher's
   line before their mouth. Those are filled with wall, in either driving direction
   ([../track_bank/visible_pockets.py](../track_bank/visible_pockets.py); bank families `*_deadv`, `*_divv`;
   `--visible-only`). Dead ends were 18-20 % hidden and divider ends 13 %.
2. **The teacher slows at forks.** It caps its speed so that it has 0.6 s, at least 1.5 m/s, from where it first sees
   each trap closed to its mouth (`--teacher-fork-slow 0.6`).
3. **A convolutional LiDAR encoder with a trap head** ([scan_net.py](../scan_net.py), `--scan-conv large`). Four 1D
   convolutions (32, 64, 64, 64 channels, kernel 5, strides 1, 2, 2, 2) over the mean and closest scan bins. Their
   output joins the full observation in front of the usual two layers of 256. A linear head on the convolutions
   predicts which of the 108 directions lead into a trap. A weighted cross-entropy step trains it at every rollout
   (`--trap-aux 1.0`, labels from `race_env_v2.trap_directions`).
4. **Memory** of the closest walls 0.25, 0.5, 1 and 2 s back, with how far the car has moved and turned since
   (observation 450 numbers).
5. **Imitation near trap mouths.** Steering and throttle are pulled towards the teacher's from 4 m before a trap mouth
   to 2 m past it (`--imitate-dead 1.0 --imitate-throttle`). Dead-end starts are on 15 % of those tracks' episodes;
   run16 used 50 %, and two of its seeds learned to stop.

## Choosing the encoder

Before training, each encoder was trained to predict the trap directions from one step's observation. The data was
the teacher, slowing at forks, on every `*_deadv`/`*_divv` entry with steering noise: 75k training steps and 22k
validation steps on other layouts, 2 seeds each. Average precision on validation:

| Encoder | Without memory | With memory |
|---|---|---|
| Fully connected (as run13) | 0.828 | 0.822 |
| Small conv (16, 32, 32) | 0.842 | 0.844 |
| **Large conv (32, 64, 64, 64)** | 0.847 | **0.852** |
| Conv over all 1081 beams | 0.832 | 0.836 |

The seed spread is about 0.005, so the convolutions help and the size matters less. The large conv with memory was
picked.

## Training

```bash
CFG='{"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3, "max_steps": 150, "scan_pool": "meanmin", "reward_weights": {"time": 1.0, "crash": 300}, "dead_share": 0.15, "dead_seconds": [2.0, 4.0], "memory": [5, 10, 20, 40]}'
TEACHER_TURN_CAP=0 OMP_NUM_THREADS=2 python -u train/train.py --name run17_s0 --seed 0 --steps 30000000 --workers 12 \
  --n-steps 2048 --lr 3e-4 --lr-hold 0.2 --lr-end 0.02 --bc-steps 1200000 --bc-speed 0.85 --shaping 2.0 \
  --shaping-until 18000000 --cfg "$CFG" --n-epochs 10 --norm-reward --ema 0.995 --dead-ends 0.4 --dividers 0.25 \
  --visible-only --teacher-fork-slow 0.6 --scan-conv large --trap-aux 1.0 --imitate 0 --imitate-dead 1.0 \
  --imitate-throttle --ckpt 5000000 --device mps
```

One seed, on the Mac (M3 Pro) with the networks on its GPU (`--device mps`; updates 3.5 to 5 times faster than on the
CPU). 30M steps took 238 min, at about 2,000 steps/s. Two seeds at once ran at only about 1,000 steps/s each.
Results: `runs/logs/run17/` (`eval.log`, `eval_jitter.log`; not in git).

## Gym results

Jittered evaluation, 3 repeats, mean of clean finishes. run17 final weights (the averaged weights are slightly
behind), against run13 s1 averaged weights:

| | Validation (of 520) | Hard (of 40) | Dead ends (of 160) | Dead ends, seeable (of 160) | Divider ends (of 100) | Divider ends, seeable (of 100) |
|---|---|---|---|---|---|---|
| **run17 s0** | 466.3 | 22.3 | **113.3** | **120.7** | **83.0** | **86.7** |
| run13 s1 | **504.0** | **38.3** | 88.3 | 107.3 | 41.7 | 49.3 |

On entries both finished, run17's laps are 14 to 20 % slower than run13's in every group, the plain tracks included,
so slowing at forks does not explain all of it. Most of its extra crashes are slides (val_hairpin: 29 against 1).
No stalls anywhere.

## Test on every AutoDRIVE competition track (2026-12-25)

`policies/rl_policy_run17_s0.npz`, headless, 3 attempts of 10 laps per track
([../benchmark/README.md](../benchmark/README.md)). Best lap / mean lap:

| Track | run17 | run13 | Pure pursuit (best) |
|---|---|---|---|
| ICRA 2026 | 30 of 30, 12.61 / 12.79 s | 30 of 30, 11.58 s | 10.67 s |
| IROS 2026 | 30 of 30, 10.80 / 10.89 s | 30 of 30, 9.60 s | 9.36 s |
| Practice | 30 of 30, 7.45 / 7.51 s | 30 of 30, 6.70 s | 6.09 s |
| ICRA 2025 | 30 of 30, 13.95 / 14.06 s | 30 of 30, 11.42 s | 12.22 s |
| CDC-TF 2025 | **30 of 30**, 10.45 / 10.58 s | 0 of 30 | 8.80 s |
| IROS 2024 | **30 of 30**, 10.95 / 11.19 s | 0 of 30 | 10.58 s |
| CDC 2024 | **30 of 30**, 11.35 / 11.53 s | 21 of 30, 11.35 s | 9.45 s |

No crash in any of the 21 attempts. Then one attempt per fresh session on the 2024 builds: IROS 2024 3 of 3 full
runs, CDC 2024 2 of 3 (the third crashed after 3 laps).

**Pick (2026-12-25; replaced by run18 on 2026-12-28, [run18.md](run18.md)):** run17 is the policy to use. It is the first policy clean on all seven test tracks, none of them seen in
training. It is 9 to 22 % slower than run13 where run13 finishes, and slower than pure pursuit everywhere. Its
step is about 2 ms in numpy (run13: 0.02 ms), well inside the 50 ms control step.
