# Run9: more tracks per update (changes and decisions to review)

Started 01:10 on 2026-12-06 with `bash run9_overnight.sh`, on the 30 W USB-C charger. Docker container `iros-2024-api`
stopped first (restart with `docker start iros-2024-api`).
Results: `overnight.log` (summary), `final_eval.log`, `ext_eval.log` (if any run is extended), `power.log` (battery).

## What you asked for

1. **Three arms, 1 seed each (seed 0), 50M steps:**
   - `ep15_e10`: episodes cut at 15 s (300 steps), 10 epochs: about 2x the tracks per update.
   - `ep7_e10`: cut at 7.5 s (150 steps), 10 epochs: about 3.7x.
   - `ep15_e5`: cut at 15 s, 5 epochs. You left the choice between 15 s and 7.5 s to me (reason below).
2. **4.5 cm guardrail**, as in run8.
3. **Everything else is the same as run8 base:** run7's 25/25/50 mix, cloning (1.2M at 85 %), pull 2.0 fading to 0 at
   30M, 2048 steps per worker per update, 30 % targeted starts, learning rate 3e-4 fading to 30 %.
   The baseline is run8 base (2 seeds, already evaluated). It is re-evaluated alongside, together with run7 at 50M.
4. **Extension if still climbing, battery permitting:** a run whose 50M validation total beats both its ~30M and ~40M
   checkpoints by 5 or more gets 10M more steps, at its final learning rate (9e-5 constant) and the same settings, if the
   battery is at 25 % or more.

## Decisions I made (please review)

- **Third arm: 5 epochs at 15 s, not 7.5 s.** At 7.5 s, about 1 in 5 episodes starts from standstill (random starts:
  30 % of non-tip starts are at 0 m/s) and spends a large share of the episode accelerating. Every cut also relies on
  the critic's estimate, which is noisy (explained variance about 0.48). If 7.5 s turns out too short, an epochs test
  on top of it would be muddied.
- **1 seed per arm:** 3 runs is about what one night on this charger allows. With 1 seed only a large effect is
  readable (noise is ±10-20 clean runs): an arm needs to clearly beat run8 base's finals (452 / 471) to mean anything.
- **Cuts are time limits, not crashes:** checked that SB3 2.7.1 bootstraps the critic's value at a cut
  (`TimeLimit.truncated` in SubprocVecEnv).
- **Battery guard** (`battery_guard.py`): measured on this charger that full-speed training draws 44-57 W against about
  27 W from the charger (battery drain about 23 W). Efficiency-cores-only mode was tested and was 14x slower, so it isn't
  used. At 30 % the guard pauses training for part of every 20 s (SIGSTOP/SIGCONT), starting at 45 % running time and
  adjusted every 10 min from the battery trend. Back to full speed at 50 %. At 12 % it creates `logs/run9/STOP`: the
  current run saves `interrupted.zip` (resumable with `--resume`) and nothing else starts.
- **caffeinate -ims** (no -d): the screen can turn off. The lid must stay open.

## Code changes (backups in `~/RoboRacers/scratch_backup/*_before_run9.py`)

- `train_v2/train.py`: `--n-epochs` (default 10, also applied on `--resume`) and `--stop-file` (saves interrupted.zip,
  exit code 3). Both off by default.
- New: `battery_guard.py`, `run9_overnight.sh`, `run9_pick_extend.py`. The env is unchanged: `max_steps` already existed.
- Rehearsal (`SMOKE=1`) passed: all 3 arms, evaluation, the extension resume, and the stop file.

## Results (finished 06:57, no errors, battery never below 27 %)

Validation totals (520) at each checkpoint, hard set (40) in brackets. Run8 base finals: 452 [32] and 471 [32].
Run7 final: 483 [38].

| Arm | 10M | 20M | 30M | 40M | 50M | final | spread |
|---|---|---|---|---|---|---|---|
| ep15_e10 (15 s, 10 epochs) | 457 [29] | 488 [36] | 473 [33] | 470 [36] | 464 [38] | 469 [39] | 31 |
| **ep7_e10 (7.5 s, 10 epochs)** | 483 [37] | 489 [39] | 485 [38] | **497** [38] | 492 [38] | 492 [38] | 14 |
| ep15_e5 (15 s, 5 epochs) | 465 [38] | 479 [38] | 481 [36] | 481 [36] | 484 [38] | 478 [37] | 19 |

- **ep7_e10 is the best run so far.** Every checkpoint is at or above run7's 483. The best is 497 at 40M (hairpin styled
  55/60, the first time above 52). The final is 492 (concave 198/200).
- **The gym copy of ICRA 2026: ep7_e10 is the first policy to get past the pocket at about 40 m.** The 50M checkpoint
  drove all 3 laps clean (175 m). The final got to 98 m before crashing. Every other policy, including run7, crashes at
  32-40 m.
- **ep15_e5:** the steadiest climb (465 -> 484) and the fastest laps (1.036-1.05x the teacher), but not higher than run7.
- **ep15_e10:** swings like run8 base (457-488). 2x the tracks per update with 10 epochs wasn't enough.
- **No run met the extension rule** (50M score beating both 30M and 40M by 5+), so there were no extensions.
- **A second seed of ep7_e10 was queued, then cancelled at 04:56:** run3 in eco mode would end about 07:45 by the
  estimate then, so a second seed would end about 11:00, past the 8-9am limit. In the end run3 finished at 06:51.
- **1 seed only.** ep7_e10's gain over run8 base (+21 to +40 at the final) and its small spread are promising, but they
  need a second seed to confirm: `SEEDS=1 ARMS=ep7_e10 bash run9_overnight.sh`.
- **Battery:** full speed until 03:40 (100 % -> 30 %), then eco mode at 45-65 % running time, holding 30-32 %. Run
  times: 82, 104 and 137 min.

## AutoDRIVE 2026 ICRA (icra-2026-api, 1 try each, 2026-12-06)

- **ep7_e10 at 40M (the 497):** the node reported "3 laps, 1 wall contact", but it wasn't a real pass. Projected onto
  the gym ICRA centerline, it **turned around about 7 s in** (at the top-middle loop where run7 carries on) and drove
  the track **backwards**: 429 m backwards, 185 m forwards. The laps were wrong-way line crossings. Its one wall hit
  was in the pocket at (-5.62, -3.95), 86 s in.
- **ep7_e10 at 50M (clean in the gym copy):** drove the right way at up to 5.2 m/s for 40 m. Then at about 9 s it
  braked to a stop at (-4.83, -2.35), at the mouth of the pocket, with full left steer and full brake, and **stayed
  stopped for the remaining 140 s**. No wall contact.
- So neither gets through the pocket in AutoDRIVE. The 50M checkpoint's gym pass doesn't carry over: in the sim it
  sees the pocket as a dead end and stops. Picture: `~/RoboRacers/track_viz/icra26_run9_vs_run7.png`.
- Direction-check script: scratchpad `icra_dir.py` (projects AutoDRIVE logs onto the gym ICRA centerline).
- Logs: `deploy/rl_run_run9_ep7_40M_icra_t1.npz`, `deploy/rl_run_run9_ep7_50M_icra_t1.npz`.

## AutoDRIVE 2025 ICRA and 2024 CDC (iros-2024-api, 1 try each, 2026-12-06)

| Track | run7 50M | run9 ep7 40M | run9 ep7 50M |
|---|---|---|---|
| 2025 ICRA | 3/3 clean, laps 11.6-11.8 s | **U-turn** at the top-right hairpin about 10 s in, then drove 699 m the wrong way (0 laps, 0 contacts) | **3 clean laps**, 11.4 s (about the same line as run7) |
| 2024 CDC | 0/3: hit at about (-2.85, 6.75), 1.8 m/s | hit at (-2.67, 7.07), 1.6 m/s, 5.1 s in; again after the reset | hit at (-2.70, 7.07), 1.6 m/s, 4.9 s in; again after the reset |

- The 40M checkpoint (best on validation, 497) U-turns at hairpins in AutoDRIVE: 2025 ICRA here, and 2026 ICRA above.
- The 50M checkpoint matches run7 on 2025 ICRA and fails at the same CDC wedge as run7.
- Note: on CDC, normal steps at 7+ m/s on the straight look like > 0.4 m jumps. The real hits are the ones at about
  1.6 m/s. Picture: `~/RoboRacers/track_viz/icra25_run9_vs_run7.png`.

## Gym copy of ICRA 2026: how run7, run9 40M and run9 50M drive it

Picture: `~/RoboRacers/track_viz/icra26_gym_run9_40M_50M.png` (script: scratchpad `viz_icra_gym.py`, same settings as
the evaluation).
- **run7 50M:** after the middle loop it heads down-left at about 4 m/s, carries straight on into the narrowing wedge
  and hits its end at 40 m. That's the same spot as its AutoDRIVE hit (-5.1, -4.5).
- **run9 40M:** turns too tight at the top of the middle loop (down to about 1.5 m/s), swings back and hits the inner
  wall at (-2, 3.5), 32 m. AutoDRIVE's U-turn happened at this same loop.
- **run9 50M:** takes the loop wider, comes down-left, slows to about 1.3 m/s and makes the hairpin turn back north at
  about (-5.3, -2.7), before the wedge. That's the correct route. **AutoDRIVE's freeze point (-4.83, -2.35) is right
  at the start of this hairpin.** So in AutoDRIVE it braked at the same place but never turned in.

## Why run9 50M freezes at the ICRA 2026 hairpin in AutoDRIVE (2026-12-06)

Recorded AutoDRIVE's LiDAR while it drove (`deploy/scan_run9_ep7_50M_icra.npz`, control log
`deploy/rl_run_run9_ep7_50M_icra_scan.npz`). It stopped at (-5.37, -3.13), 8.9 s in. Scripts: scratchpad
`freeze_scan.py` and the speed-profile snippet. Pictures: `~/RoboRacers/track_viz/icra26_freeze_scans.png`,
`~/RoboRacers/track_viz/icra26_freeze_speed.png`.

- **It isn't the LiDAR.** At 2.0, 1.5, 1.0, 0.75, 0.5, 0.25 and 0 s before the stop, the AutoDRIVE scan and the gym
  copy's scan at the same pose differ by only 0.01-0.10 m (median over the 108 bins). Swapping the gym scan into the
  real AutoDRIVE observation leaves the policy's action unchanged (within 0.1). Both say full brake with full left
  steer from 0.75 s before the stop. The gym run does the same thing at that spot.
- **It's the speed at the end of braking.** Both runs brake fully over the last ~1.8 m. Speed at 4, 3, 2, 1 and 0 m
  before the stop point:
  - gym: 5.5, 5.3, 4.5, 3.3, **1.3** m/s.
  - AutoDRIVE: 5.2, 5.8, 5.1, 3.5, **0.0** m/s.
  AutoDRIVE arrives about 0.3-0.6 m/s faster (it braked a bit later) but over the last metre sheds speed about a third
  harder (about 6.2 vs 4.6 m/s^2, from v^2 / 2d), so it stops dead. In the gym the car is still rolling at 1.3 m/s;
  the policy then eases off the brake (throttle -1 -> -0.5 -> +1) and rolls round the hairpin.
- **Once stopped, the policy never restarts.** At 0 m/s facing the wall it keeps outputting full brake and full left.
  In training a stop lasting over 1 s is a "stall" and ends the episode as a crash, so the policy has never had to
  pull away from a standstill near a wall.
- Our gym brake model (vehicle.py: throttle 0 -> -MU x A_BRAKE 4.1 m/s^2, randomised 3.9-4.3) was fitted to 8 -> 4 m/s
  braking. AutoDRIVE seems to brake harder at low speed and hold the car at 0.

## Remaining gym vs AutoDRIVE differences: replay of all deploy logs (2026-12-06)

Method: scratchpad `replay_physics.py`, `replay_report.py`, `replay_onsets.py`. Every 5 control steps of every
AutoDRIVE deploy log, start the gym car (vehicle.py twin, nominal) from the logged state, with the last 4 commands in
flight, and feed it the next 10 logged commands at their logged times. Compare speed, acceleration, yaw rate and
curvature step by step. Windows with a wall contact or a teleport are skipped. 22,810 compared steps from 34 logs of
the 2026 builds (roboracer_1), and 35,720 from 50 logs of the 2024/2025 builds (f1tenth_1). Both cars show the same
pattern.

| What | AutoDRIVE | gym | difference |
|---|---|---|---|
| Full brake (throttle 0), 2-6 m/s | -6.3 to -6.9 m/s^2 | -5.0 to -5.7 | AutoDRIVE about 1.0-1.2 harder (about 20 %) |
| Full brake, 1-2 m/s | -6.1 | -4.0 to -4.5 | AutoDRIVE about 2 harder: it keeps braking hard to a dead stop |
| Full brake, under 1 m/s | -4.4 | -1.3 to -2.0 | |
| Engine braking (throttle on but below the current speed) | -5.7 to -6.7 | -3.9 to -4.6 | **AutoDRIVE about 2.2-2.5 harder (about 50 %)**: lifting off is almost a full brake |
| Speeding up, 0-6 m/s | 4.0-4.8 | 3.9-4.7 | matches (within about 0.05) |
| Speeding up, above 6 m/s | 3.4-4.1 | 3.5 | AutoDRIVE about 0.4-0.75 more (gym slightly weak at top speed) |
| Curvature at small steer and at full lock | | | matches (ratio 0.97-1.03) |
| Curvature at medium steer (0.5-0.9), 1-4 m/s | | | AutoDRIVE 6-46 % tighter, but the gym car is also 0.2-0.4 m/s faster there, so partly a knock-on of the braking gap |
| Timing (brake onset, first-step yaw error) | | | matches: both start slowing in the first 50 ms step |

- The extra braking is the same with and without steering, so it isn't cornering scrub.
- Over 0.5 s replays the gym car ends up faster than AutoDRIVE in most windows (10-90 %: -0.1 to +0.6 m/s).
- The full-lock "yaw rate 22 % lower in AutoDRIVE" in the first table was a knock-on of speed: the curvature matches.
- These numbers disagree with vehicle.py's calibration notes (5.7 m/s^2 at throttle 0 for 8 -> 4 m/s, 4.3-4.5 engine
  braking). Those came from straight-line probes. These come from the policies' own driving, at the speeds and
  throttle levels they actually use.
- **Main remaining gap: slowing down.** Both the full brake and lifting off slow the AutoDRIVE car much harder than the
  gym's. That is what turned run9 50M's controlled hairpin entry into a dead stop.

## Controlled braking tests in 6 AutoDRIVE builds (2026-12-06)

New test node `deploy/tools/physics_test_node.py` (also copied to deploy_f1tenth/tools; a copy of the deploy node, run7
drives and steers). Whenever the car is fast, fairly straight and has room ahead, the throttle is overridden until it
slows: `--mode brake` sends throttle 0, `--mode lift` sends throttle 0.02 (asking for about 0.5 m/s). Each test is
replayed through the gym car from its start (scratchpad `phys_analyze.py`, `phys_run.sh`). 111 clean tests: 2026 ICRA
and 2026 IROS (roboracer_1), 2025 ICRA, 2025 CDC-TF, 2024 CDC and 2024 IROS (f1tenth_1). Logs: `deploy/phys_*.npz` and
`~/RoboRacers/deploy_f1tenth/phys_*.npz`.

Median deceleration (m/s^2), AutoDRIVE / gym replay:

| build / mode | tests | 0-1 m/s | 1-2 | 2-3 | 3-4 | 4-5 | 5-6.5 |
|---|---|---|---|---|---|---|---|
| brake 2026 ICRA | 3 | 5.35 / 4.16 | 5.88 / 3.97 | 6.22 / 5.09 | 6.37 / 5.13 | 6.63 / 5.30 | - |
| brake 2026 IROS | 12 | 5.63 / 3.97 | 5.89 / 4.25 | 6.08 / 4.91 | 6.34 / 5.08 | 6.60 / 5.33 | 6.80 / 5.53 |
| brake 2025 ICRA | 5 | 5.51 / 4.20 | 5.81 / 4.36 | 6.16 / 4.94 | 6.38 / 5.22 | 6.51 / 5.34 | - |
| brake 2025 CDC-TF | 6 | 5.42 / 3.98 | 6.04 / 3.82 | 6.11 / 5.08 | 6.41 / 5.18 | 6.60 / 5.40 | - |
| brake 2024 CDC | 16 | 5.51 / 4.18 | 5.86 / 4.30 | 6.12 / 4.94 | 6.40 / 5.10 | 6.62 / 5.40 | 6.83 / 5.59 |
| brake 2024 IROS | 6 | 5.60 / 4.13 | 5.77 / 4.47 | 6.05 / 4.81 | 6.34 / 5.12 | 6.62 / 5.36 | 6.80 / 5.58 |
| lift 2026 ICRA | 3 | - | 5.82 / 3.53 | 6.16 / 3.95 | 6.37 / 4.03 | 6.62 / 4.13 | - |
| lift 2026 IROS | 14 | - | 5.87 / - | 6.06 / 3.73 | 6.34 / 3.91 | 6.61 / 4.13 | 6.78 / 4.32 |
| lift 2025 ICRA | 17 | - | 5.93 / - | 6.12 / 3.97 | 6.36 / 3.96 | 6.62 / 4.16 | 6.76 / 4.38 |
| lift 2025 CDC-TF | 6 | - | 5.93 / - | 6.15 / 3.88 | 6.39 / 4.01 | 6.62 / 4.23 | - |
| lift 2024 CDC | 16 | - | 5.83 / - | 6.11 / 3.81 | 6.40 / 3.94 | 6.58 / 4.19 | 6.81 / 4.36 |
| lift 2024 IROS | 7 | - | 5.84 / 3.30 | 6.11 / 3.65 | 6.39 / 3.94 | 6.57 / 4.16 | 6.87 / 4.40 |

- **It's real, and it's the same in every build and on both cars.** The six builds agree within about 0.1-0.2 m/s^2
  per speed band.
- **AutoDRIVE: full brake and lifting off slow the car identically**, about 5.4 + 0.25 x speed m/s^2 (5.5 at 0.5 m/s,
  6.8 at 6 m/s). The 0.25 x speed part matches the drag the gym already has (0.273 x speed), so AutoDRIVE seems to apply
  one fixed brake of about 5.4 m/s^2 whenever the throttle asks for less speed than the car has.
- **Gym:** full brake is about 1.2-1.9 weaker (4.1 m/s^2 of brake plus drag), and lifting off is about 2.2-2.5 weaker
  (2.9 m/s^2 of engine braking plus drag).
- (2026 ICRA has only 3 tests per mode, because run7 crashes in the pocket every lap, but it agrees with the rest.)

## Gym braking refit (2026-12-06), for run10 onwards

Backups: `~/RoboRacers/scratch_backup/vehicle_before_brakefit.py`, `test_v2_before_brakefit.py`. Fit script: scratchpad
`fit_brake.py` / `fit_brake2.py` / `fit_check.py` (replays all 111 controlled tests with candidate values).

| env_v2/vehicle.py | before | now |
|---|---|---|
| twin `a_brake` (throttle 0), nominal / randomised | 4.1 / 3.9-4.3 | **5.37 / 5.17-5.57** (+ drag 0.273 v as before) |
| twin `a_eb` (throttle below current speed), nominal / randomised | 2.9 / 2.7-3.1 | **5.30 / 5.10-5.50** |
| empirical `e_coast_zero` / `e_coast` (x the existing 0.9-1.1 random factor) | 5.7 / 4.5 | **5.26 / 5.26** |
| empirical model: new speed term on the slowing side (`E_SLOW_DRAG`) | none | **0.249 x v** |

- Result on the 111 tests: mean speed error after each step (gym - AutoDRIVE) went from +0.45 (brake) and +0.75 m/s
  (lift) to **-0.001 and -0.004 (twin), -0.002 and -0.000 (empirical)**. Per speed band: within 0.03 m/s^2 from 2 to
  6 m/s. Below 2 m/s the gym is still 0.1-0.3 m/s^2 weaker: near the low target speed, the gym's lift-off eases off
  gradually, while AutoDRIVE keeps braking at full strength.
- Policy-log replay (34 logs, 2026 builds): braking 2-8 m/s now matches within 0.1 m/s^2 (was 1.0-2.0 off).
- Teacher check after the change: clean on 1200/1200 training and 520/520 validation entries at 72 %.
- **Not changed:** the teacher's speed planner (`teacher.py`) still assumes A_BRAKE 4.1, so it brakes a little early,
  which is conservative. Acceleration above 6 m/s: the gym is 0.4-0.7 m/s^2 weaker than AutoDRIVE in the policy logs.
  Not tested with controlled runs yet.
- `test_v2.py`: the brake check now expects 6.94 m/s^2 / 3.43 m for 8 -> 4 m/s (gym now gives 7.02 / 3.38). test_v2.py
  and validate_v2.py can't run here because they need `deploy/rl_policy_P5.npz`, which isn't in our deploy folder.
- Every policy up to run9 was trained on the old braking.
