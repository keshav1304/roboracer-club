# Run18: run17 with a floor on the exploration std, 30M steps (2026-12-28)

run17 learned the forks but lost reliability on ordinary tight roads: 22 of 40 hard tracks against run13's 38. Its
hard-track score was flat from 10M to 30M, so more steps would not fix it. Run18 is run17's command, same seed, plus one
flag: `--std-floor 0.11`, which keeps the policy's exploration std at or above 0.11 (`StdFloor` in
[../train.py](../train.py)). The exported policy drives the mean action, so the floor changes only training.

## Why the floor

run17's exploration std fell steadily: 0.24 at 1M, 0.095 at 10M, 0.029 at 30M. run13's stayed near 0.105. With that
little noise the policy stops trying other actions. It also stops learning: PPO's KL limit counts a small change of
the mean as a large step when the std is tiny. Resuming run17 for a test, one update stopped after 9 of its steps.

## Ruling out the other causes

Five 10M trials from scratch, each run17's recipe on its 30M schedule, scored against run17 and run13 at 10M
(`runs/logs/run18/`, not in git). Clean finishes:

| Trial | Hard (of 40) | Hairpin (of 100) | Divider ends, seeable (of 100) | Dead ends, seeable (of 160) |
|---|---|---|---|---|
| A: trap tracks 40 % instead of 65 % | 7 | 25 | 35 | 39 |
| B: std floor 0.11 | 21 | 84 | 82 | 119 |
| C: A and B | 14 | 65 | 51 | 53 |
| D: run13's fully connected encoder | 16 | 78 | 49 | 62 |
| E: no slowing at forks, imitation on steering only | 0 | 0 | 19 | 13 |
| run17 at 10M | 22 | 76 | 82 | 121 |
| run13 at 10M | 36 | 93 | 48 | 101 |

Fewer trap tracks made every group worse, ordinary roads included. The convolutional encoder carries the trap skill.
E collapsed in training. B matched run17 at 10M because run17's std (0.095) was still just under the floor there; the
floor acts only once run17's std collapses, so B was trained to the full 30M.

## Training

```bash
CFG='{"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3, "max_steps": 150, "scan_pool": "meanmin", "reward_weights": {"time": 1.0, "crash": 300}, "dead_share": 0.15, "dead_seconds": [2.0, 4.0], "memory": [5, 10, 20, 40]}'
TEACHER_TURN_CAP=0 OMP_NUM_THREADS=2 python -u train/train.py --name run18_s0 --seed 0 --steps 30000000 --workers 12 \
  --n-steps 2048 --lr 3e-4 --lr-hold 0.2 --lr-end 0.02 --bc-steps 1200000 --bc-speed 0.85 --shaping 2.0 \
  --shaping-until 18000000 --cfg "$CFG" --n-epochs 10 --norm-reward --ema 0.995 --dead-ends 0.4 --dividers 0.25 \
  --visible-only --teacher-fork-slow 0.6 --scan-conv large --trap-aux 1.0 --imitate 0 --imitate-dead 1.0 \
  --imitate-throttle --ckpt 5000000 --device mps --std-floor 0.11
```

One seed on the Mac (M3 Pro), networks on its GPU: 273 min. The std stayed at 0.11 to 0.114 throughout.

## Gym results

Jittered evaluation, 3 repeats, mean of clean finishes. run18 final weights (the averaged weights are behind, 957):

| | Validation (of 520) | Hard (of 40) | Dead ends (of 160) | Dead ends, seeable (of 160) | Divider ends (of 100) | Divider ends, seeable (of 100) |
|---|---|---|---|---|---|---|
| **run18 s0** | **507.7** | 32.0 | **126.0** | **134.0** | **91.7** | **94.0** |
| run17 s0 | 466.3 | 22.3 | 113.3 | 120.7 | 83.0 | 86.7 |
| run13 s1 | 504.0 | **38.3** | 88.3 | 107.3 | 41.7 | 49.3 |

On entries both finished, run18's laps are 0.984 of run17's and 1.154 of run13's.

## Test on every AutoDRIVE competition track (2026-12-28)

`policies/rl_policy_run18_s0.npz`, headless, 3 attempts of 10 laps per track. Best lap / mean lap:

| Track | run18 | run17 | Pure pursuit (best) |
|---|---|---|---|
| ICRA 2026 | 30 of 30, 12.70 / 12.90 s | 30 of 30, 12.61 s | 10.67 s |
| IROS 2026 | 30 of 30, **10.70** / 10.83 s | 30 of 30, 10.80 s | 9.36 s |
| Practice | 30 of 30, 7.50 / 7.59 s | 30 of 30, 7.45 s | 6.09 s |
| ICRA 2025 | 30 of 30, **13.00** / 13.14 s | 30 of 30, 13.95 s | 12.22 s |
| CDC-TF 2025 | 2 of 3 attempts, **10.30** / 10.48 s | 30 of 30, 10.45 s | 8.80 s |
| IROS 2024 | 30 of 30, **10.80** / 10.91 s | 30 of 30, 10.95 s | 10.58 s |
| CDC 2024 | 30 of 30, 11.90 / 12.07 s | 30 of 30, 11.35 s | 9.45 s |

The first CDC-TF 2025 attempt hit the wall 59 m in, in lap 1. The other two ran 10 laps each through the same corner at
the same speed. Then one attempt per fresh session on the 2024 builds: 6 of 6 full runs (run17 5 of 6). So each policy
crashed once in 27 attempts. Mean best lap 10.99 s against run17's 11.08 s.

**Pick:** run18 is the policy to use. It is better than run17 on every gym group, as reliable in AutoDRIVE and
slightly faster there. It is still about 15 % slower than run13 where both finish, and slower than pure pursuit
everywhere: in AutoDRIVE on the practice track its median speed is 3.6 m/s against pure pursuit's 4.4.
