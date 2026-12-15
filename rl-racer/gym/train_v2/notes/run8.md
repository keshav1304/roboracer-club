# Run8: changes and decisions to review

Started 02:06 on 2026-12-05 with `bash run8_overnight.sh`. 6 runs of 50M steps one after another, about 1.5 hours
each, so expect it to finish around 11:00. Results: `overnight.log` (summary), `final_eval.log`.

## What you asked for

Three training regimes, 2 seeds each (seeds 0 and 1), each straight to 50M steps (no seed picking):

| Run | Track mix |
|---|---|
| `run8_base_s0/s1` | run7's: 25% concave, 25% concave styled, 50% hairpin styled, the whole time |
| `run8_e2h_s0/s1` (easy to hard) | normal 75% → 0%, hairpin styled 25% → 100% |
| `run8_h2e_s0/s1` (hard to easy) | normal 25% → 100%, hairpin styled 75% → 0% |

"Normal" = concave and concave styled, half each. **All three use the lowered guardrail.** Everything else is as run7:
cloning on 1.2M teacher steps at 85%, the pull starting at 2.0 and fading to 0 at 30M, 2,048 steps per worker per update,
3-lap episodes, 30% targeted starts, power rule 8.0. The learning rate follows the same 50M schedule as run7.

## Decisions I made (please review)

- **Guardrail margin 0.045 m** (run4 to run7: 0.08 m). It's the largest margin at which the teacher at 72% speed still
  drives all 1,200 training and 520 validation entries for 3 laps, with the power rule on. Sweep: 0.01 to 0.045 m all
  clean, 0.05 m 114 failures. At 85% (cloning speed), 0.045 m fails the same 4 entries that fail with no margin at all
  (hairpin_styled_0157_r, 0157_m_r, 0181_r, 0116).
- **How the mix changes:** in a straight line from 0 to 50M steps, updated at the start of every rollout (about 25k
  steps), so it's effectively smooth, not in steps. Each worker keeps its usual slice of the bank. In the curriculum runs
  it picks the family by the current weights first, then a track of that family from its slice. Cloning uses the
  starting mix.
- **The base runs use run7's exact track picking** (uniform over each worker's slice), so the only change from run7 is
  the margin.
- **Order:** base, e2h, h2e for seed 0, then the same for seed 1. If something stops it early, we have one of each.
- **Checkpoints every 10M** (10, 20, 30, 40M plus the final at 50M). The final evaluation covers all of them plus run7 at
  50M, on the 4 validation families, the hard tracks and ICRA. So we can see how each family moves as the mix shifts.

## New code (off by default, earlier runs unaffected)

- `env_v2/race_env_v2.py`: `set_family_weights()` and `_pick_entry()`. With no weights set, picking is the same as before.
- `train_v2/train.py`: `--mix-start` and `--mix-end` (JSON {family: weight}) and the `MixSchedule` callback.
- Backups: `~/RoboRacers/scratch_backup/race_env_v2_before_run8.py`, `train_before_run8.py`.
- Rehearsal (`SMOKE=1`) passed. Checked the mix values over the run and the margin in each run's cfg.json.

## Results (finished 10:46, no errors, no stalls)

Clean runs out of 520 validation entries (4 families), at 50M. Each run has two rows at 50M: the checkpoint one update
before the end, and final.zip.

| Run | Concave (200) | Concave styled (160) | Hairpin (100) | Hairpin styled (60) | Total (520) | Hard (40) | Lap vs teacher |
|---|---|---|---|---|---|---|---|
| run7 L (8 cm, best of 3 seeds) | 197 | 141 | 97 | 48 | **483** | **38** | 1.05 |
| base s0 | 182 / 181 | 134 / 133 | 87 / 96 | 44 / 42 | 447 / 452 | 32 | 1.05 |
| base s1 | 188 / 193 | 139 / 133 | 94 / 97 | 46 / 48 | 467 / 471 | 32 | 1.04 |
| e2h s0 | 172 / 180 | 128 / 135 | 80 / 84 | 44 / 47 | 424 / 446 | 33 | 1.06 |
| e2h s1 | 188 / 187 | 141 / 138 | 95 / 96 | 41 / 41 | 465 / 462 | 34–35 | 1.04 |
| h2e s0 | 191 / 193 | 136 / 134 | 91 / 92 | 32 / 31 | 450 / 450 | 31–33 | **1.02** |
| h2e s1 | 184 / 185 | 133 / 133 | 91 / 94 | 37 / 36 | 445 / 448 | 29–30 | **1.02** |

ICRA (gym): every checkpoint crashes, at 33–40 m. Best single checkpoint: base s0 at 30M, 487.

- **No regime beat run7.** Averages at 50M: base about 459, e2h about 449, h2e about 448. Run7 was the best of 3 seeds at
  20M, so it had a selection advantage the run8 runs didn't.
- **Curriculum order barely matters, apart from forgetting.** h2e ends on normal tracks and loses styled hairpins
  (31–37 vs 41–48). e2h ends on 100% styled hairpins but doesn't do better on them than base, and e2h s0 lost some
  concave. h2e is the fastest (1.02 × teacher).
- **The lower guardrail (4.5 cm) didn't help.** The base runs are below run7. The 8 cm margin may have been acting as a
  useful safety buffer.
- **Noise is large.** One PPO update apart (the two 50M rows), totals move by up to 22 (e2h s0: 424 vs 446). Over time,
  every run wanders between about 436 and 487 after 10M, with no upward trend. Differences under about 20 between runs
  are not meaningful.

## AutoDRIVE 2024 CDC: Rubi's car (rl_policy_v2_margin_s1_27M.npz, 3 tries)

- 0/3. On every try it steers left off the start and hits the left wall at about (0.45, 3.8), at about 2 m/s, under
  1 s after it starts moving. Run7 instead drifts right here and drives through.
- After the sim's reset to (0.40, 2.30), try 1 hit the same wall again at (0.42, 4.27), at 4.3 m/s.
- Try 3 got through after the reset, drove the top loop, then hit at (-2.72, 6.5), at 2.8 m/s. That's the same wedge
  where run7 crashes, at (-2.85, 6.75).
- Logs: `rl_run_rubi_cdc24_t{1,2,3}.npz` in deploy_f1tenth.
- Tries 4 and 5: the same. It hits the left wall right after the start, at (0.44–0.47, 3.7–4.0), 1.9–2.7 m/s, about
  0.7–0.8 s in. After the reset it hits that wall again, at 3.6–4.3 m/s. So it's 0/5 overall, and 5 of 5 tries hit the
  start wall.

## Does hairpin-heavy training make the car worse on straights? (checked 2026-12-05, no training)

Checkpoints compared: e2h s0 at 10M and 50M (mostly normal tracks → only styled hairpins), and base s0 at 10M and 50M
(the same mix throughout, as a control). Scratchpad `straight_vs_hairpin2.py`, `crash_where.py`.

- **Same start test** (on the teacher line, 80% of its speed, validation tracks), mean throttle over the first 1.5 s:
  - Straights (196 starts): e2h 0.695 → 0.692, base 0.743 → 0.677. The speed stays at the start speed for all four.
  - Hairpin approaches (849 starts on concave tracks): e2h 0.387 → 0.366, base 0.443 → 0.415. That's a similar small
    drop in both, so the hairpin-heavy mix didn't cause it.
- **Where the validation crashes happen:** 95–100% in corners for every checkpoint, almost all near a hard corner. Only
  0–2 crashes per checkpoint on straights.
- **The trade is the same in the control:** e2h went from 20 → 13 hairpin-styled crashes and 32 → 45 concave crashes.
  But base, which never changed its mix, went 25 → 18 and 29 → 46. So the swap is drift between updates, not the
  curriculum causing forgetting.
