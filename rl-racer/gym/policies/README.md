# Policies

End to end policies trained in the gym (LiDAR in, steering and throttle out), as numpy files that `../deploy/rl_deploy_node_v2.py` runs and `../train/evaluate_bank.py` scores. Each section says how the policy was trained and how it did. Comparisons with P5, the residual policy we removed on 2026-12-18, are kept as they were measured.

**Only `rl_policy_run25_gpu.npz` (the one to use), `rl_policy_run21b_ema.npz` (the one before) and `rl_policy_run18_s0.npz` (run21b's starting point, and the recipe run25_gpu retrains) are kept here** (2027-01-02). The other policy files below were removed; each section keeps how it was trained, and `train/notes/` has every run's settings, so any of them can be retrained. To get a file back:

```bash
git show 4329338:rl-racer/gym/policies/rl_policy_run13_s1_ema.npz > rl_policy_run13_s1_ema.npz   # run7, run11, run13, v2_*
git show 3771b9b:rl-racer/gym/policies/rl_policy_run17_s0.npz > rl_policy_run17_s0.npz        # run17
```

## rl_policy_run25_gpu.npz

The policy to use (2027-01-02), **driven with the straight-line speed rule**
(`SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}'`, the same rule as run21b). It is run18's recipe
trained from scratch on the Mac's GPU with `../train/train_gpu.py` (30M steps, seed 0), raw final weights. Command,
results and what the other seeds showed: [../train/notes/run25_gpu.md](../train/notes/run25_gpu.md).

| | |
|---|---|
| Observation and network | as run18 |
| AutoDRIVE, every competition track, 3 runs of 10 laps each, plus 6 fresh sessions (two full tests) | **0 of 54 failed**; test 1 best laps ICRA 2026 12.25 s, IROS 2026 10.70 s, practice 7.25 s, ICRA 2025 13.20 s, CDC-TF 2025 9.65 s, IROS 2024 10.45 s, CDC 2024 10.85 s; mean best 10.62 s and 10.61 s (run21b 10.66 s, run18 10.99 s) |
| Gym, jittered, 3 repeats (with the rule) | total 1007.3 (run18 985.3, run21b + rule 982.0): validation 509.7, hard 34.7, dead ends 140.3, divider ends 96.7; laps 0.975 x run18 |
| Without the rule | gym total 1011.3, laps 1.009 |

The deploy node (`../deploy/rl_deploy_node_v2.py`) runs the policy but does not apply the rule yet.
`../../autodrive/rl/gym_policy.py` and `../train/policy.py` apply the rule when `SPEED_RULE` is set.

## rl_policy_run21b_ema.npz

The policy before run25_gpu (2026-12-31 to 2027-01-02), **driven with the straight-line speed rule**
(`SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}'`). It is run18 fine-tuned 6M more steps at a
low fixed learning rate (3e-5, seed 3), weight average at the end. The fine-tune gives the reliability: it drives the
CDC-TF 2025 divider tip clean, where run18 crashes about 1 in 4. The rule gives the speed: it adds throttle on clear
straights only. Method, command, rule and why the fine-tune helped: [../train/notes/run21b.md](../train/notes/run21b.md).

| | |
|---|---|
| Observation and network | as run18 |
| AutoDRIVE, every competition track, 3 runs of 10 laps each, plus 6 fresh sessions | **0 of 27 failed**; best laps ICRA 2026 12.40 s, IROS 2026 10.50 s, practice 7.20 s, ICRA 2025 12.75 s, CDC-TF 2025 10.05 s, IROS 2024 10.45 s, CDC 2024 11.30 s; mean best 10.66 s (run18 10.99 s, 2.9 % faster) |
| Practice, 5 runs of 10 laps | 5 of 5 clean, mean lap 7.34 s |
| Gym, jittered, 3 repeats (with the rule) | total 982.0 (run18 985.3): validation 508.0, hard 34.0, dead ends 136.7, divider ends 93.0; laps 0.977 x run18 |
| Without the rule | AutoDRIVE about 1 % slower than run18, still clean (run21d, the same kind of fine-tune: 0 of 27, mean best 11.08 s); gym total 992.3, laps 1.015 |

The deploy node (`../deploy/rl_deploy_node_v2.py`) runs the policy but does not apply the rule yet, so there it drives
at run21b's own pace. `../../autodrive/rl/gym_policy.py` and `../train/policy.py` apply the rule when `SPEED_RULE`
is set.

## rl_policy_run18_s0.npz

The policy before run21b, and the starting point of its fine-tune. run17's recipe, same seed, with the exploration std kept at or above 0.11 during training
(`--std-floor 0.11`): run17's had collapsed to 0.029, which cost it reliability on ordinary tight roads. 30M steps,
final weights. No real track in training ([../train/notes/run18.md](../train/notes/run18.md)).

| | |
|---|---|
| Observation and network | as run17: 450 numbers, 4 convolutions then 2 layers of 256; 463k weights, about 2 ms a step in numpy |
| Unseen generated tracks (520, jittered, 3 repeats) | 508 clean (run17 466, run13 504) |
| Hard tracks (40) / dead ends (160) / divider ends (100) | 32 / 126 / 92 clean (run17 22 / 113 / 83, run13 38 / 88 / 42) |
| AutoDRIVE, every competition track, 3 runs of 10 laps each | clean on 6 of 7, CDC-TF 2025 2 of 3 (first attempt crashed in lap 1); fresh sessions 6 of 6; best laps ICRA 2026 12.70 s, IROS 2026 10.70 s, practice 7.50 s, ICRA 2025 13.00 s, CDC-TF 2025 10.30 s, IROS 2024 10.80 s, CDC 2024 11.90 s |

One crash in 27 AutoDRIVE attempts, as run17. Faster than run17 on 4 of 7 tracks (mean best lap 10.99 s against
11.08 s), still about 15 % slower than run13 where both finish. The deploy node and
`../../autodrive/rl/gym_policy.py` run it.

## rl_policy_run17_s0.npz (file removed 2026-12-31)

The policy before run18. Trained from scratch for 30M steps on the [track bank](../track_bank/README.md): run13's recipe
plus dead-end and divider tracks with the traps no LiDAR shows in time filled, a teacher that slows at forks, a 1D
convolutional LiDAR encoder with a trap head, memory of the last 2 s and imitation near trap mouths. Seed 0, final
weights. No real track in training ([../train/notes/run17.md](../train/notes/run17.md)).

| | |
|---|---|
| Observation | 450 numbers: mean and closest LiDAR, plus the closest walls 0.25, 0.5, 1 and 2 s back |
| Network | 4 convolutions over the scan (32, 64, 64, 64 channels), then 2 layers of 256; 463k weights, about 2 ms a step in numpy |
| Unseen generated tracks (520, jittered, 3 repeats) | 466 clean (run13 504) |
| Hard tracks (40) / dead ends (160) / divider ends (100) | 22 / 113 / 83 clean (run13 38 / 88 / 42) |
| AutoDRIVE, every competition track, 3 runs of 10 laps each | 30 of 30 clean on all 7; best laps ICRA 2026 12.61 s, IROS 2026 10.80 s, practice 7.45 s, ICRA 2025 13.95 s, CDC-TF 2025 10.45 s, IROS 2024 10.95 s, CDC 2024 11.35 s |

Clean on the two tracks run13 fails (CDC-TF 2025, IROS 2024), but 9 to 22 % slower than run13 where both finish.
The deploy node and `../../autodrive/rl/gym_policy.py` run it.

## rl_policy_run13_s1_ema.npz (file removed 2026-12-31)

The policy before run17. Trained for 50M steps on the [track bank](../track_bank/README.md) with dead ends on 120 of the 300
layouts, time penalty 1.0 and crash penalty 300, seed 1, averaged weights. No real track in training
([../train/notes/run13.md](../train/notes/run13.md)).

| | |
|---|---|
| Observation | 222 numbers, mean and closest LiDAR |
| Unseen generated tracks (520, jittered, 3 repeats) | 501 to 504 clean |
| Hard tracks (40) / dead ends (160) | 38 / 89 to 92 clean |
| ICRA 2026 in AutoDRIVE, 3 runs of 10 laps | 30 of 30 clean, 11.54 to 11.61 s a lap, best 11.35 s |
| IROS 2026 in AutoDRIVE, 3 runs of 10 laps | 30 of 30 clean, 9.59 to 9.60 s a lap, best 9.45 s |
| Practice track in AutoDRIVE, 3 runs of 10 laps | 30 of 30 clean, 6.68 to 6.72 s a lap, best 6.60 s |

About 4 % slower than `rl_policy_run11_s0_ema` where both finish; run11 hits the wall on ICRA 2026. ICRA 2025 and
CDC-TF 2025 are held out for the final test and have not been run.

## rl_policy_v2_s0_8M.npz (file removed 2026-12-31)

End to end PPO in the gym ([../env/README.md](../env/README.md)). LiDAR, speed and the last action go in, steering and throttle come out. There is no pure pursuit underneath and no race line in the input. It is the first end to end policy that has finished clean laps in AutoDRIVE.

| | |
|---|---|
| Training | `train/train.py --preset e2e_v2 --seed 0 --gen 200 --holdout none --cfg '{"focus_track": "icra", "focus_share": 0.5}'`, 15 workers on a RunPod CPU pod, checkpoint at 8M steps |
| ICRA 2026 in training | half of all episodes run on ICRA 2026 as raced, the other half on 200 generated tracks plus practice, mirrored and reversed |
| Gates (`train/evaluate.py`) | ICRA 2026 clean on both models, 11.11 s twin and 11.23 s empirical. Randomised physics 6/20 crashed with timing off and 4/20 with timing on (P5 6/20 and 13/20). Delay tolerance 70 ms. Unseen tracks 9/10 clean |
| In AutoDRIVE (Rubi's Mac) | 19 laps tried in seven runs, 11 clean, one full clean 3 lap run, fastest 10.797 s (P5 best 11.455). Most failures were spins in the corner before the start straight. After one spin it drove the track backwards for two laps (it only sees LiDAR and trained on reversed tracks too). The cause is in [../env/README.md](../env/README.md#refit-2026-11-01) |

The Mac was heavily loaded during the first runs (load average 130 to 218, 11 to 13 control steps per run more than 100 ms late), but the spins also happened at low load. Use `rl_policy_v2_refit_s0_12M.npz` below instead.

Checkpoints next to this one were much worse (6M crashed on ICRA 2026, 10M and later failed the randomised gates). Training longer made it faster on ICRA 2026 and less robust, which is why 8M was picked.

To run it in AutoDRIVE, copy it into `../deploy/` and use the v2 node, with AutoDRIVE in the background. Grip shield is off by default because the policy was trained without it.

```bash
python3 tools/reset.py
python3 rl_deploy_node_v2.py rl_policy_v2_s0_8M.npz --laps 3 --tag v2_s0_8M
python3 rl_deploy_node_v2.py rl_policy_v2_s0_8M.npz --laps 10 --tag v2_s0_8M_10
```

The node prints late steps at the end. If there are more than a handful, the result says more about the machine than the policy. To watch a policy in the gym first, use `track_bank/view_tracks.py` (the old `train/view_icra.py` was removed 2026-12-31).

## rl_policy_run11_s0_ema.npz and rl_policy_run7_L_50M.npz (file removed 2026-12-31)

The end to end policies before run13. Both trained for 50M steps on the [track bank](../track_bank/README.md), with no real track in training.

| | `rl_policy_run11_s0_ema` | `rl_policy_run7_L_50M` |
|---|---|---|
| Observation | 222 numbers, mean and closest LiDAR | 114 numbers |
| Unseen generated tracks (520) | 508 clean | 497 clean |
| IROS 2026 in the gym, 40 runs of 10 laps | 39 finished, 9.4 to 9.6 s a lap | 40 finished, 9.6 to 9.8 s a lap |
| ICRA 2026 in AutoDRIVE | crashes in the bottom left hairpin, 9 s in | the same, 0 of 3 |
| ICRA 2025 in AutoDRIVE | not run | 3 of 3 clean, 11.6 to 11.8 s a lap |
| CDC 2024 in AutoDRIVE | not run | 0 of 3 |

What each run changed is in [../train/notes/](../train/notes/). run11 drove 30 of 30 clean laps on IROS 2026 (9.19 to 9.23 s) and the practice track (6.50 to 6.54 s) in AutoDRIVE on 2026-12-18 ([../train/notes/run11.md](../train/notes/run11.md)).

## rl_policy_v2_margin_s1_27M.npz (file removed 2026-12-31)

The fastest policy on ICRA 2026, but it trained on that track. It continues `rl_policy_v2_refit_s0_12M` with two extra crash rules in training, no full throttle while turning hard and a 0.08 m wall margin around the car (see [../env/README.md](../env/README.md#power-rule-and-wall-margin-2026-11-02)).

| | |
|---|---|
| Training | refit 12M, then `--cfg '{"focus_track": "icra", "focus_share": 0.5, "power_lat": 8.0}'` to 19M (seed 1), then `--cfg '{"focus_track": "icra", "focus_share": 0.5, "power_lat": 8.0, "wall_margin": 0.08}'` to 27M (seed 1). Each stage 8M steps on a Mac (`--device mps`, 8 workers), about 1 h for two seeds |
| Gates | ICRA 2026 clean on both models, 11.19 s. Randomised physics 4/20 crashed with timing off and 1/20 with timing on. Delay tolerance 90 ms (one run per delay; rerun 2026-12-16 with 10 seeds each: 10/10 clean up to 80 ms, 7/10 at 90 ms). Unseen tracks 10/10. `margin_gate.py` 0/2 nominal, 1/10 randomised. With the corrected braking (2026-12-17): still clean on both models, randomised 6/20 and 9/20 crashed, `margin_gate.py` 2/10 randomised |
| In AutoDRIVE (Rubi's Mac, 2026-11-02) | 31 of 31 laps clean in six runs, 0 wall contacts, 0 to 3 late steps per run. Closest the car's outline came to a wall 0.07 m, 99 % of the time more than 0.14 m (P5 and pure pursuit 0.15 m) |

The 10-lap test ran all three drivers in the same session without screen recording.

| AutoDRIVE, ICRA 2026, 10 laps | Clean | Flying laps | Mean | Best |
|---|---|---|---|---|
| pure pursuit x1.15 | 10 / 10 | 12.64 to 12.70 s | 12.66 s | 12.64 s |
| P5 | 10 / 10 | 11.45 to 11.58 s | 11.50 s | 11.45 s |
| **this policy** | **10 / 10** | **11.20 to 11.28 s** | **11.24 s** | **11.20 s** |

Lap times are from the logged positions on the simulator clock (laps 2 to 9; the node's own times for laps 2 to 10 were 11.18 to 11.35 s). That is 0.26 s a lap (2.3 %) faster than P5 and 1.42 s (11.2 %) faster than pure pursuit. It takes a shorter line inside both long corners and slows more in the hairpins (down to 1 to 2 m/s) than P5, which follows the club line.

```bash
python3 tools/reset.py
python3 rl_deploy_node_v2.py rl_policy_v2_margin_s1_27M.npz --laps 10 --tag margin_10   # file: see the top of this page
```

Keep AutoDRIVE in the background while it drives (another app in front) and check that the ICRA 2026 build is the one open; the practice build spawns in the same place but is a different track.

## rl_policy_v2_refit_s0_12M.npz (file removed 2026-12-31)

The same end to end setup, continued from `rl_policy_v2_s0_8M` on the refit gym (envelope 0.82 instead of 0.95, twin refit to AutoDRIVE replays, see [../env/README.md](../env/README.md#refit-2026-11-01)). Replaced by `rl_policy_v2_margin_s1_27M`.

| | |
|---|---|
| Training | `train/train.py --resume <the 8M checkpoint> --device mps --seed 0 --workers 8 --steps 12000000 --preset e2e_v2 --gen 200 --holdout none --cfg '{"focus_track": "icra", "focus_share": 0.5}'` on a Mac (networks on the GPU), checkpoint at 12M steps (4M after the resume), two seeds in 77 minutes |
| Gates | ICRA 2026 clean on both models, 11.12 s. Randomised physics 0/20 crashed with timing off and 3/20 with timing on. Delay tolerance 90 ms. Unseen tracks 10/10. One of 2 checkpoints out of 24 that pass every gate |
| In AutoDRIVE (Rubi's Mac) | 18 laps tried in five runs, 11 clean, fastest clean lap 10.955 s. The first 3 lap run was all clean (11.918, 11.203 s); the next three 3 lap runs each touched the wall once or twice. 0 to 9 late steps per run (during the 9 a viewer app was open on the same Mac) |

| | old 8M | refit 12M |
|---|---|---|
| Clean laps in AutoDRIVE | 11 / 19 (58 %) | 11 / 18 (61 %) |
| Best clean lap | 10.797 s | 10.955 s |
| Where it fails | spins before the start straight | mostly on the start straight just after that corner (4 of 7 touches), also twice in the first left corner after the start line |

The old spin corner is clean now, but the clean share hardly moved. The touches moved to the start straight just after that corner, a different case (the car yaws right at 12 to 14 m/s² while the policy already steers left and brakes), not diagnosed yet. At the time P5 and pure pursuit x1.15 were the reliable drivers in AutoDRIVE (10/10 each). The touches turned out to be the policy riding 0 to 5 cm from the wall, fixed in `rl_policy_v2_margin_s1_27M` above.


The training curve is one history. From scratch to 8M it ran on RunPod on the env before the refit (reward climbs from 0 to about 2,500, with one collapse near 6M), the dashed line marks the switch to the refit env, and both seeds then hold at 2,000 to 3,000 while the ICRA 2026 lap falls from 11.25 to about 10.9 s.

The gym race puts the three drivers on the same map, physics and start, 5 laps each, with lag on. Flying laps (twin model) were pure pursuit x1.15 12.59 s, P5 11.42 s and this policy 11.08 s, all clean (empirical model 12.50, 11.28 and 11.10 s). Pure pursuit and P5 share the club line, since P5 only changes the throttle. This policy picks its own line, tighter on the long left and through the top left corner, and gains its time between 20 and 25 m and out of both hairpins.

```bash
python3 tools/reset.py
python3 rl_deploy_node_v2.py rl_policy_v2_refit_s0_12M.npz --laps 3 --tag refit_3
python3 rl_deploy_node_v2.py rl_policy_v2_refit_s0_12M.npz --laps 10 --tag refit_10
```
