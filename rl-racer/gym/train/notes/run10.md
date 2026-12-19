# Run10: run9's setup on the refitted braking (changes and decisions to review)

Started 01:49 on 2026-12-07 with `TAG=run10 SEEDS="0 1" bash run9_overnight.sh`, on the 68 W charger.
Results: `overnight.log` (summary), `final_eval.log`, `power.log`.

## What you asked for

- **Same setup as run9:** 3 arms (`ep15_e10`, `ep7_e10`, `ep15_e5`), 50M steps each, 4.5 cm guardrail, everything else
  as run8 base. See `logs/run9/decisions.md`.
- **The only change is the gym's braking**, refitted to 111 controlled AutoDRIVE tests in 6 builds (see "Gym braking
  refit" in `logs/run9/decisions.md`): full brake 4.1 -> 5.37 m/s^2, lift-off 2.9 -> 5.30 (twin model), and the
  empirical model to match.
- **More seeds:** 2 per arm (seeds 0 and 1), 6 runs in total, in this order: s0 ep15_e10, ep7_e10, ep15_e5, then s1.
  At full speed that's about 8 hours, plus about 15 minutes of evaluation. A third seed per arm would take about 12
  hours, too long for one night.

## Decisions I made (please review)

- **The final evaluation also includes run9's three seed-0 finals and run9 ep7 at 40M and 50M** (old-braking
  policies, now evaluated on the new braking), next to run8 base and run7. Evaluation always uses the current gym, so
  every number in this run's `final_eval.log` is on the new braking. They are not comparable with run9's table.
- **The extension rule and the battery guard are unchanged.** On this charger the guard shouldn't need to step in.

## Results

Finished 11:07 (training 01:50-10:17, evaluation, then 2 extensions). Battery stayed at 80-100%; the guard never stepped
in. All numbers are on the new braking. Validation is out of 520, the hard set out of 40. "Lap" is lap time relative to
the teacher (lower is faster).

| run | seed 0 final | seed 1 final | best checkpoint |
|---|---|---|---|
| ep7_e10 (7.5 s, 10 epochs) | 480, hard 35, lap 1.039 | **499, hard 38, lap 1.010** | s1 final |
| ep15_e5 (15 s, 5 epochs) | 477, hard 35, lap 1.019 | 494, hard 36, lap 1.016 | s1 10M: 499, hard 39 |
| ep15_e10 (15 s, 10 epochs) | 462, hard 35, lap 1.015 | 475, hard 34, lap 1.029 | s1 10M: 489 |
| old-braking policies, re-scored | run7_L 499 / 38 / 1.064 | run8 base 462, 475 | run9 ep7 s0: 40M 491, final 477 |

- **Arm ranking is the same as run9:** 7.5 s / 10 epochs best (average 490), 15 s / 5 epochs next (486), 15 s / 10
  epochs worst (469).
- **Best new policy: `run10_ep7_e10_s1/final.zip`.** It ties run7_L on validation (499) and the hard set (38), and laps
  about 5% faster, close to the teacher's pace. The run10 policies brake later because the gym now brakes as hard as
  AutoDRIVE.
- **Seed spread is large** (up to 19 between seeds of the same arm), so differences under about 15 are noise.
- **Extensions didn't help:** ep15_e10_s0 and ep7_e10_s1 qualified, but at 60M they scored 456 and 496 (versus 462 and
  499 at 50M).
- **Gym ICRA 2026 copy (one run from the start):** almost everything hits the wall about 40 m in, including run7 and
  run8. Only run10 ep7_e10_s0 at 20M and run9 ep7 at 50M complete it. The real test is in AutoDRIVE.

## AutoDRIVE ICRA 2026 (2026-icra_compete, 3-lap attempt, all 6 finals)

All 6 hit the wall in the hairpin pocket about 9 s (about 40 m) in, at 1-2 m/s while braking and turning, where run7
also hits. None finished a clean lap (the "LAP 1" lines are laps with a wall hit and a put-back; logs
`deploy/rl_run_run10_*_icra_t1.npz`). This matches the gym ICRA copy, where nearly every policy also hits the wall
about 40 m in, so with the new braking the gym now reproduces this crash. 5 of 6 drove on after being put back; ep15_e10_s0 sat
still after its put-back for the remaining 2 minutes (the standstill-restart problem from run9).
