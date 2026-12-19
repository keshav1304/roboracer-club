# Run11: min-pooled LiDAR plus the cheap fixes (changes and decisions to review)

Started 02:26 on 2026-12-08 with `nohup bash run11_overnight.sh` (3 seeds, about 4.5 h of training, then evaluation).
Results: `overnight.log` (summary), `final_eval.log`, `jitter_eval.log`, `power.log`.

## What you asked for

- **run10's best setup:** 7.5 s episodes (150 steps), 10 epochs, 50M steps, the new braking, everything else as run10.
  3 seeds (0, 1, 2).
- **Min-pooled LiDAR**, plus the cheap points I agreed with in the review, all bundled into one run. If it looks
  better, we test each one alone later.

## What changed (all in our copy: `concave_run/`)

1. **LiDAR: 108 min-pooled bins next to the 108 mean bins** (observation v3, 222 numbers instead of 114). Each min
   bin is the closest return among its ~10 beams, so wall edges and pocket tips aren't blurred. On the ICRA start
   the two differ by up to 1.56 m at a wall edge.
   - `env/contract.py`: `preprocess_scan_min`, `obs_dim(pool)`, `pool_of_dim(n)`, `build_observation(..., pool)`,
     and `metadata(pool)` writes `obs_version 3` and `scan_pool` into exported files.
   - `env/race_env_v2.py`: new `scan_pool` option (`'mean'` default = old behaviour, `'meanmin'` = v3).
   - `deploy/rl_deploy_node_v2.py` (our copy, mounted into the icra-2026 container): reads `scan_pool` from the
     policy file. Old v2 policies (run7 to run10) run exactly as before. Ruby's and Rishabh's files are untouched.
     `deploy_f1tenth` and `tools/physics_test_node.py` are not updated yet (only v2 policies there).
   - `train/export_policy.py` and `evaluate_concave.py` work out the observation size from the checkpoint,
     so they handle old and new policies.
   - Checked: the gym and the deploy node build identical observations (including inf/nan beams), and the
     exported numpy actor matches SB3.
   - Dropped beams are set to max range, so min-pooling doesn't see fake walls. The gym adds 1-3 cm noise per beam,
     so a min bin reads ~2-4 cm short; if AutoDRIVE's LiDAR is noiseless, its min bins read slightly farther.
2. **Reward normalization** (`--norm-reward`): rewards scaled by a running estimate of the return spread. Only
   rewards; observations are untouched, so the deployed policy doesn't need it. The cloning warm-up steps through
   the same normalizer, so its critic targets are on the same scale. Value loss in the rehearsal: about 1.3 (it was
   about 1,100).
3. **Learning rate:** 3e-4 held for the first 20 %, then cosine down to 2 % (6e-6) by 50M (`--lr-hold 0.2
   --lr-end 0.02`). run10 ended at 30 % (9e-5).
4. **Weight averaging** (`--ema 0.995`): a moving average of the weights over roughly the last 200 updates (5M
   steps), saved as `ema_<steps>_steps.zip` next to every checkpoint and `ema_final.zip`. Training uses the raw
   weights; both are evaluated.
5. **Time penalty 1.0 -> 0.3 per step** (cfg `reward_weights {"time": 0.3}`). The one I'm least sure of; see the
   review discussion.
6. **Jittered evaluation** (`evaluate_concave.py --jitter N`): each entry driven N extra times with the start moved
   up to 5 cm, turned up to 2 deg, and 2 cm of LiDAR noise. Prints the clean count per repeat, so we can see how
   much of a score difference is luck.

## Decisions I made (please review)

- **No automatic extension.** The learning rate is near 0 at 50M by design, so extending makes little sense; the
  time goes to the jittered evaluation instead.
- **Baselines:** run10 ep7_e10 s0 and s1 finals and run7_L, re-evaluated in the same pass (same gym), plus run10 ep7
  s0/s1 in the jittered evaluation.
- **Order of the observation:** 108 mean bins, 108 min bins, then the same 6 numbers as v2.
- Backups of every file changed: `~/RoboRacers/scratch_backup/*_before_run11`.

## Results

Finished 07:58 (each seed 99 min, a bit slower than run10's 84 because of the bigger observation). Battery 65 -> 95 %,
the guard never stepped in. Validation is out of 520, hard out of 40; lap is lap time relative to the teacher.

**Fixed-start evaluation (the usual one):**

| | raw final | averaged (EMA) final |
|---|---|---|
| run11 s0 | 497, hard 38, lap 1.067 | **508**, hard 38, lap 1.061 |
| run11 s1 | 502, hard 39, lap 1.060 | 502, hard 37, lap 1.042 |
| run11 s2 | 499, hard 39, lap 1.048 | 504, hard 37, lap 1.046 |
| run10 ep7 s0 / s1 | 480, hard 35 / 499, hard 38, lap 1.010 | - |
| run7_L | 499, hard 38, lap 1.064 | - |

**Jittered evaluation (3 repeats, validation summed, out of 520 each):**

| | per repeat | mean | hard (of 120) |
|---|---|---|---|
| run11 s0 raw / EMA | 501, 500, 502 / 499, 501, 507 | 501.0 / 502.3 | 111 / 116 |
| run11 s1 raw / EMA | 501, 500, 505 / 503, 500, 501 | 502.0 / 501.3 | 113 / 112 |
| run11 s2 raw / EMA | 502, 497, 502 / 502, 499, 504 | 500.3 / 501.7 | 110 / 106 |
| run10 ep7 s0 | 485, 488, 492 | 488.3 | 104 |
| run10 ep7 s1 | 498, 497, 490 | 495.0 | 113 |

- **A real improvement, mostly in consistency.** All 6 run11 policies average 500-502 under jitter; run10's two
  seeds average 488 and 495. The seed spread went from 7 (run10, 2 seeds) to 2 (run11, 3 seeds), and the worst
  run11 seed beats run10's best by 5.
- **Luck is worth about +-4.** One checkpoint's score moves by up to 8 between jittered repeats, so differences under
  about 5 on a single evaluation are noise (for example the EMA's 508 vs raw 497 on s0 is mostly luck; under jitter
  it's 502 vs 501).
- **Weight averaging barely matters at the end** (mean +0.7 under jitter), because the learning rate is already near
  0. It helps a lot earlier in training: at 10-30M the EMA copies score 483-509 where the raw weights score 442-487.
- **Slower laps:** run11 laps at 1.04-1.07 of the teacher's time, versus 1.01 for run10 s1. That fits the lower time
  penalty (less push for speed). It's back to run7's pace.
- **Fewer wall hits on the restyled concave tracks** (455-464 of 480 jittered vs 445-449 for run10), which is where
  the min-pooled bins should help most. Bundled, so not proven.
- **Gym ICRA 2026 copy: still a wall hit about 40 m in** for every final (only s1's EMA at 20M got round). The pocket
  problem isn't solved by these changes.
- **Best pick for AutoDRIVE: `run11_s0/ema_final.zip`** (508, jittered 502, hard 116/120), or `run11_s1/final.zip`
  (502, jittered 502, hard 113).

## AutoDRIVE ICRA 2026 (2026-icra_compete, all 3 seeds, raw and averaged finals)

Same as run10: all 6 hit the wall in the hairpin pocket about 9 s in (logs `deploy/rl_run_run11_*_icra_t1.npz`).
Each brakes hard (throttle -0.6 to -1.0) from about 3 m/s with the wheels nearly straight (steer -0.26 to +0.03)
and runs into the pocket's far wall at 1.4-1.8 m/s. It slows down but doesn't turn in time. The new deploy node ran
the v3 policies with no late-step problems. This matches the gym copy (wall hit about 40 m in), so the gym reproduces
the crash and it can be studied there.

## AutoDRIVE IROS 2026, practice and ICRA 2026 (2026-12-18, `run11_s0/ema_final`)

`policies/rl_policy_run11_s0_ema.npz`, 3 attempts of 10 laps per track, from the spawn, with
`autodrive/rl/eval_ppo.py` (the gym policy through `gym_policy.py`, no ROS). The macOS builds from the
AutoDRIVE-RoboRacer-Sim-Racing releases (2026-iros compete, 2026-icra compete and practice), headless
(`-batchmode -ip 127.0.0.1 -port 4567`) on the M3 Pro, nothing else running. Flying laps are laps 2 to 10 on the
simulator's lap timer. The gym column is `evaluate_bank.py --laps 10` on the gym copies (nominal physics, spawn).

| Track | AutoDRIVE | Gym | Teacher (gym) |
|---|---|---|---|
| IROS 2026 | 30/30 laps clean, flying 9.19 / 9.20 / 9.23 s per attempt, best 9.10 s | clean, 9.40 s | 9.20 s |
| Practice | 30/30 laps clean, flying 6.53 / 6.50 / 6.54 s per attempt, best 6.45 s | clean, 6.45 s | 5.93 s |
| ICRA 2026 | wall at 39.9 m on all 3 attempts | wall at 39.9 m | 10.49 s |

- **The gym predicts AutoDRIVE closely.** Same clean / crash result on every track, lap times within about 2 %
  (AutoDRIVE 2 % faster on IROS 2026, 1 % slower on practice), and the ICRA 2026 crash at the same metre. Late steps:
  0 to 1 per attempt of about 1,300 to 1,850.
- **None of the three tracks was trained on** (the varied bank has no real track). For comparison on IROS 2026, the
  models trained in AutoDRIVE itself (`autodrive/README.md`): the stage 2 model 20.1 s with crashes in 3 of 5
  attempts, and the ICRA-trained model fine-tuned on IROS 2026 11.3 s average with 7-8 laps per attempt.
- **Fine-tuning in AutoDRIVE is not needed for now.** It would close a gym-to-AutoDRIVE gap, and this test shows
  little gap. The failure left (the ICRA 2026 pocket, a dead end) is reproduced exactly in the gym, so it is fixed
  there, where training is much cheaper and stays general; fine-tuning on ICRA 2026 itself would mostly teach that
  one track. A short AutoDRIVE fine-tune stays an option as a final polish once a gym policy handles dead ends.
- **Not tested:** CDC 2024 (no macOS build; it has a wedge dead end, so a good check for the next model). ICRA 2025 and
  CDC-TF 2025 are kept for the final test.
- Logs (not kept in the repo): one `eval_ppo.py --log` file per track, rows of episode, simulator time, x, y, speed,
  throttle command and the two actions.
