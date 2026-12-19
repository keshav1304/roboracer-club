# Run5: changes and decisions to review

Started 02:48 on 2026-12-02 with `bash run5_overnight.sh`. Expected to finish around 06:30.
Results: `overnight.log` (summary), `pick.log`, `final_eval.log`.

## What you asked for

1. **Teacher pull fades 1.5x more slowly.** It now reaches 0 at 30M steps instead of 20M. It is still linear and still
   starts at weight 2.0.
2. **Track mix 25 / 25 / 20 / 30** (concave / concave styled / hairpin / hairpin styled), up from 30 / 40 / 15 / 15.
   It's still 300 distinct layouts, 1,200 training entries, 100 per worker.
3. **Everything else is the same as run4:** guardrails on every run, 2,048 steps per worker per update, 3-lap episodes,
   3 seeds to 20M, the best one continued to 80M, the adaptive-lookahead teacher, and cloning 1.2M teacher steps at 85% speed.

## Decisions I made (please review)

- **The pull now carries over into phase 2.** Phase 1 stops at 20M, so a 30M fade can't finish inside it. Before,
  `train.py` switched the pull off whenever a run was resumed. I added `--shaping-until N`, which fades the pull by total
  steps, so phase 2 picks up where phase 1 left off. The pull is about 0.67 at 20M and reaches 0 at 30M.
  Without the flag `train.py` behaves exactly as before. A backup is at `~/RoboRacers/scratch_backup/train_before_run5.py`.
- **The pick at 20M happens while the pull is still on (weight about 0.67).** You asked to keep the 20M pick point.
  The pick scores each model driving on its own, with no pull, so it's still a fair comparison between seeds.
- **Validation is the same layouts as run3 and run4.** Changing the shares would have shifted which layouts the styled
  validation sets use. `bank.py` now places them with run3's shares (`_VAL_SHARES`), so validation numbers stay
  directly comparable. I checked that all four validation sets are identical to run4's.
  A backup is at `~/RoboRacers/scratch_backup/bank_before_run5.py`.
- **New layouts.** Hairpin styled gained 60 new layouts (131–190). Concave styled and plain hairpin each took 15 layouts
  that used to be in the other version of the same family; no path is in two families.
  The teacher at 72% speed drives all 1,200 training entries and all 520 validation entries cleanly.
  At 85% speed (cloning only), 3 training entries fail: hairpin_styled_0157_r, 0157_m_r and 0181_r. I left them in;
  run3 trained with 21 such failures.
- **AutoDRIVE closed.** I closed AutoDRIVE and stopped the `icra-2026-api` container so training has the CPU.
  The LiDAR recorder `deploy/tools/record_scan.py` is written but untested: the sim connection had dropped.
- **Final comparison** includes run5 at about 50M, run5 at 80M, run4 L and run3 B.

## Other files

- Pictures of run4 L's training failures: `~/RoboRacers/track_viz/run4_L_training_failures_<family>.png`.
  Run4 L failed 163 of 1,196 training entries. Of those, 73 were hairpin styled (59% of that family passed), almost
  all at the hairpin tip on lap 1 at 1–2 m/s.

## Results (finished 06:18, no errors)

Pick at 20M: s0 466/520, **s1 484/520 (picked)**, s2 464/520.

| Validation group | run3 B | run4 L 80M | run5 at 50M | run5 L 80M |
|---|---|---|---|---|
| Concave (200) | 192 | **196** | 194 | 194 |
| Concave styled (160) | 130 | 135 | **138** | **138** |
| Hairpin (100) | 97 | 98 | **99** | **99** |
| Hairpin styled (60) | 29 | 33 | **44** | 39 |
| Hard (40) | 33 | 35 | 36 | **40** |
| ICRA (gym) | crash at 40 m | crash at 40 m | crash at 40 m | crash at 40 m |

## AutoDRIVE (3 tries each, 3 laps)

| Track | run4 L 80M | run5 at 50M | run5 L 80M |
|---|---|---|---|
| 2025 ICRA | 0/3 (hairpin at (9, 5)) | **3/3 clean**, laps about 11.5 s | 0/3 (same hairpin, (8–9, 5)) |
| 2026 ICRA | 0/3 (bottom-left pocket) | 0/3 (pocket at (-5.5, -5), 1.5–1.8 m/s) | 0/3 (same pocket, 1.5–2.8 m/s) |

Policies: `deploy/rl_policy_run5_L_50M.npz`, `deploy/rl_policy_run5_L_80M.npz`.
Logs: `rl_run_run5_L{50,80}_icra25_*` (deploy_f1tenth) and `rl_run_run5_L{50,80}_icra_*` (concave_run/deploy).

## LiDAR: 2026 ICRA pocket vs training (run5 at 50M)

- Recording: `deploy/scan_run5_L50_icra.npz` (`tools/record_scan.py` now tested and working).
- AutoDRIVE scan vs the gym copy of ICRA at the same pose: median difference 6 cm (3–12 cm in the pocket). The sensor
  model is fine, and the gym copy crashes in the same pocket, at (-5.6, -5.2).
- 0.5 s before the hit, 19 of the 20 most similar training scans come from runs that crashed within 2 s, almost all
  hairpin styled. The pocket is a training failure the car already has, not something new.
- Run5 at 50M crashes on 143 of 360 hairpin-styled training entries (6–27 of 300 for the other families).
- Pictures: `~/RoboRacers/track_viz/icra26_novelty.png`, `icra26_pocket_vs_training.png`,
  `training_failures_vs_icra26.png`.
