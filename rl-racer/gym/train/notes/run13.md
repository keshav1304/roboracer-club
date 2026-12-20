# Run13: dead ends, time penalty 1.0 and crash penalty 300, 50M steps (2026-12-19)

Run12 showed that time penalty 1.0 makes laps faster but costs reliability: a crash became cheap next to the time it
saves. Run13 keeps time 1.0 and raises the crash penalty from 100 to 300, so that a crash costs as much compared with
the time penalty as before. Everything else is run12: run11's recipe, 120 of the 300 training layouts with dead ends.

```bash
TAG=run13 DEAD=0.4 TIME_PENALTY=1.0 CRASH_PENALTY=300 WORKERS=12 bash train/train_bank.sh
```

On the Mac (M3 Pro), 3 seeds one after another: 133-138 min each at about 6,150 steps/s, then 17 min of scoring.
Results: `runs/logs/run13/` (`eval.log`, `eval_jitter.log`, `eval_jitter.json`; not in git).

## Gym results

Jittered evaluation (3 repeats, mean; final / averaged weights). ICRA 2026 and IROS 2026 count the gym copies as raced,
mirrored and reversed (12 attempts each); "as raced" is the 3 attempts on the track the way the competition runs it.
Lap / teacher: flying laps on the validation tracks each version finished.

| | Validation (of 520) | Hard (of 40) | Dead ends (of 160) | ICRA 2026 (of 12) | ICRA 2026 as raced (of 3) | IROS 2026 lap | Lap / teacher |
|---|---|---|---|---|---|---|---|
| run13 s0 | 494.0 / 493.3 | 36.3 / 34.7 | 86.0 / 76.0 | 5 / 1 | 2 / 0 | 9.87 / 9.75 s | 1.120 / 1.109 |
| **run13 s1** | 498.3 / **502.7** | 37.3 / **38.0** | 87.0 / **90.7** | 8 / **7** | 3 / **3** | 9.75 / 9.68 s | 1.111 / 1.100 |
| run13 s2 | 493.3 / 497.0 | 29.0 / 32.3 | 84.7 / 89.7 | 3 / 3 | 0 / 0 | 9.72 / 9.85 s | 1.112 / 1.113 |
| run12 (run12.md) | 461-492 | 31-35 | 69-80 | 0-6 | 0 | 9.37-9.44 s | 1.066-1.080 |
| run11 (run11.md) | 500-502 | 35-39 | 60 (s0 averaged, fixed start) | - | 0 (wall at 40 m) | 9.40 s | 1.04-1.07 (not jittered) |

IROS 2026 lap: the mean flying lap over all 12 attempts, as in run12.md. Without jitter, s1's averaged weights also go
round ICRA 2026 as raced (175 m clean, lap 1.111 of the teacher's 10.49 s, so about 11.7 s).

- **Reliability is back at run11's level.** s1's averaged weights: 502.7 of 520 and 38 of 40 hard, inside run11's
  range. The crash penalty 300 undid run12's loss. s0 and s2 are a little below.
- **Dead ends: clearly better.** 85-91 of 160 for every seed, against 60 for run11 and 69-80 for run12.
- **ICRA 2026 as raced is solved in the gym for the first time at 50M:** s1 (both weights) finishes it 3 of 3, and 7-8
  of 12 counting the mirrored and reversed copies.
- **Slower.** Laps are about 1.10-1.12 of the teacher's time on validation, against run12's 1.07 and run11's 1.04-1.07.
  IROS 2026: about 9.7 s against 9.4 s. The higher crash penalty bought the safety with about 3-4 % of lap time.
- **Pick:** `runs/run13_s1/ema_final.zip`. It is at least as reliable as run11 everywhere and finishes ICRA 2026,
  which run11 never does; the selection rule (drop the clearly less reliable, then take the fastest) puts it ahead of
  run11 despite the slower laps.

## AutoDRIVE

`run13_s1/ema_final` exported to `.npz`, run headless (`-batchmode`) on 2026-12-19, 3 attempts of 10 laps per track,
the same test as run11's (`run11.md`). Flying lap: the mean of laps 2-10 per attempt.

| Track | Clean laps | Flying lap per attempt | Best lap | run11 in AutoDRIVE |
|---|---|---|---|---|
| ICRA 2026 | **30 / 30** | 11.58 / 11.54 / 11.61 s | 11.351 s | wall at 39.9 m on all 3 attempts |
| IROS 2026 | 30 / 30 | 9.60 / 9.59 / 9.60 s | 9.451 s | 30 / 30, 9.19-9.23 s, best 9.098 s |
| Practice | 30 / 30 | 6.68 / 6.69 / 6.72 s | 6.598 s | 30 / 30, 6.50-6.54 s, best 6.445 s |

Late steps: 0-1 per attempt.

- **ICRA 2026 is solved in AutoDRIVE as well:** 30 clean laps out of 30, no crash, lap within 1 % of the gym's 11.7 s.
  Every competition track we have a Mac build for is now finished cleanly by one model trained only on generated tracks.
- **About 4 % slower than run11** on IROS 2026 and the practice track, matching the gym.
- The gym still predicts AutoDRIVE closely (IROS 2026 about 1 % faster in AutoDRIVE, as with run11), so AutoDRIVE
  fine-tuning is still not needed for reliability. The remaining work is lap time.

## Test on every AutoDRIVE competition track, against pure pursuit (2026-12-20)

The test set is every competition track with a macOS AutoDRIVE build: 2026 ICRA, IROS and practice, 2025 ICRA and
CDC-TF (AutoDRIVE-RoboRacer-Sim-Racing releases) and 2024 IROS and CDC (the older AutoDRIVE-F1TENTH-Sim-Racing
releases). The 2024 and 2025 practice builds are the same practice track, so only the 2026 one is used. None of these
tracks was trained on.

**RL:** `rl_policy_run13_s1_ema`, 3 attempts of 10 laps from the spawn, headless, as above. On the 2024 and 2025
builds laps come from the simulator's own lap counter (`--track none`), so every listed time is a flying lap.

**Pure pursuit on a race line** (tools and maps in [../../benchmark/](../../benchmark/README.md)): the gym's teacher (`env/teacher.py`: minimum-curvature line 0.35 m from the walls,
speed plan from the grip limit, pure pursuit), driven in AutoDRIVE through the same control path as the policy, with
the simulator's true pose. It needs the walls in AutoDRIVE's own coordinates:
- ICRA 2026 and IROS 2026: the gym's maps.
- Practice: recorded in AutoDRIVE with `autodrive/rl/record_centerline.py`. The gym's practice copy turned out to be
  about 0.45 m off from AutoDRIVE near the start (pure pursuit on it hit the wall at once) and wider than the real
  track. The policies never use it in AutoDRIVE, so no RL result changes.
- ICRA 2025, CDC-TF 2025, IROS 2024, CDC 2024: the 3D track models from AutoDRIVE-RoboRacer-Racetracks, sliced at
  wall height and placed by fitting to AutoDRIVE LiDAR (median wall error 5-9 cm where full LiDAR exists) or to
  driven paths (CDC 2024), with centre lines from the gym's `build_from_map`.

Speed: the planned speeds x1.0, x1.1, x1.2 (1 attempt of 3 laps each, x0.9 and x0.8 if x1.0 crashed); the fastest
clean setting then ran 3 attempts of 10 laps. If that crashed, the next slower one.

| Track | RL clean laps | RL flying lap, mean (best) | Pure pursuit speed | PP clean laps | PP flying lap, mean (best) |
|---|---|---|---|---|---|
| ICRA 2026 | 30 / 30 | 11.58 s (11.35) | x1.0 (x1.1 crashed) | 30 / 30 | **10.67 s (10.65)** |
| IROS 2026 | 30 / 30 | 9.60 s (9.45) | x1.0 (x1.1 crashed within 10 laps) | 30 / 30 | **9.36 s (9.35)** |
| Practice | 30 / 30 | 6.70 s (6.60) | x1.1 (x1.2 crashed) | 30 / 30 | **6.09 s (6.05)** |
| ICRA 2025 | 30 / 30 | **11.42 s (11.25)** | x0.9 (x1.0 crashed at 48 m) | 30 / 30 | 12.22 s (12.20) |
| CDC 2024 | 21 / 30 | 11.35 s (10.55), 10.5 to 13.0 | x1.0 (x1.1 crashed) | 30 / 30 | **9.45 s (9.45)** |
| CDC-TF 2025 | 0 / 30 | stalls 26.8 m in, all 3 attempts | x1.0 on the new line (2026-12-21) | 30 / 30 | **8.80 s (8.80)** |
| IROS 2024 | 0 / 30 | crashes 14.7-18.2 m in, all 3 attempts | x1.0 on the new line (2026-12-21) | 30 / 30 | **10.58 s (10.52)** |

On the first lines (2026-12-20) pure pursuit crashed on both: CDC-TF 2025 28-29 m in at x0.8 to x1.0, IROS 2024 at the
round section even at x0.5; the fix is in the section below. Late steps: 0-2 per attempt in every run. CDC 2024's pure pursuit ran on a line built from an earlier cut of the same driven lap (44.8 m; the committed one is 44.7 m, planned lap 9.33 s instead of 9.37 s). CDC 2024 RL: attempt 1 stalled after 1 lap, attempts 2 and 3 ran 10 clean
laps. IROS 2024 RL: the simulator did not reset the car after attempt 1, so attempts 2 and 3 ran in fresh sessions.

- **Watched live** (an AutoDRIVE window, 2026-12-20): on CDC-TF 2025 pure pursuit hit the wall 31-33 m in and the policy stopped in the pocket about 27 m in, 3 attempts each. On IROS 2024 pure pursuit crashed 7.5 m in on its first attempt, while the policy finished 1 lap (progress 85 m) before the window was closed. Headless it crashed every time, so IROS 2024 is not hopeless for it, but one lap in a window is not a result.
- **Both fail on the same two tracks, at the same places** (pure pursuit fixed on 2026-12-21, below). CDC-TF 2025 at the pocket behind the barrier tip, and
  IROS 2024 at the round section, where the track turns about 180 degrees around the ends of a curved wall. Both are
  dead-end-like features. In the gym the teacher also fails IROS 2024's exit hairpin.
- **Where both finish, pure pursuit is faster on 4 of 5 tracks**, by 0.24 s (IROS 2026) to 1.9 s (CDC 2024) a lap.
  The policy is faster only on ICRA 2025 (0.8 s), where pure pursuit had to slow to x0.9.
- **The policy is less steady:** CDC 2024 laps vary by 2.4 s and one attempt stalled. Pure pursuit's laps vary by
  0.05 s.
- Caveats: pure pursuit gets the true pose and a race line per track, which a real car does not have, and its speed
  was tuned per track. The policy uses LiDAR alone and was never tuned per track.

Next: the clear gap is lap time and the two dead-end tracks. A single-track RL model per track would show how much of
the gap is the general policy's.

## The two failing tracks, fixed for pure pursuit; why run13 still fails there (2026-12-21)

**Pure pursuit failed because of its race lines, not the controller.** On both tracks pure pursuit stayed within
0.02-0.10 m of its line right up to the crash; the lines asked for turns the car cannot make. The car's tightest turn
is 0.57 m (30 deg lock, 0.33 m wheelbase; the recorder's tightest turn in AutoDRIVE was 0.59 m).
- CDC-TF 2025: `build_from_map`'s centre line folded back on itself in the pocket behind the barrier tip, and the
  race line kept the fold: a 0.06 m turn 26.6 m in. Now the recorded centre line is the centre line.
- IROS 2024: the 3D model does not match the 2024 build. The inner wall of the round section runs about 1 m further
  down than in the model, the model's route went through it, and the old placement rested on 12 m of LiDAR. The
  track is now mapped from three slow pure pursuit drives with LiDAR plus the model, and the placement refit to all
  of it (82 % of model walls within 0.15 m of a hit).
- Both: minimum curvature minimises total bending, not the sharpest bend. `race_lines.py` now reweights the line on
  these two tracks until no turn is tighter than 0.9 (CDC-TF 2025) or 0.75 (IROS 2024) of full lock. At 0.9 on IROS
  2024 pure pursuit ran 0.56 m wide in the bottom U-turn at x1.0; at 0.75 it has steering left to correct with.
- The new CDC-TF 2025 line goes over the barrier tip straight into the channel north instead of U-turning at the
  pocket floor (the route the recorder drove). The simulator counts those laps.
- The other five lines are unchanged. Tools: [../../benchmark/README.md](../../benchmark/README.md).

Pure pursuit at x1.0 on the new lines, 3 attempts of 10 laps, headless (IROS 2024 each attempt in its own session):
CDC-TF 2025 30 / 30 clean, flying lap 8.80 s (best 8.80, 8.80-8.85; the plan is 8.72 s); IROS 2024 30 / 30 clean,
10.58 s (best 10.52, 10.52-10.63; the plan is 10.28 s). No faster setting was tried yet.

**run13 fails on these two tracks in the gym too**, on the corrected copies, at the same places as in AutoDRIVE, so
the AutoDRIVE result is the policy's and not a simulator gap or a test mistake:

| Track | Gym, nominal (1 run) | Gym, randomised physics and timing (5 runs) | AutoDRIVE (3 attempts) |
|---|---|---|---|
| CDC-TF 2025 | crash in the pocket, 19.5 m in | 5 crashes in the pocket, 20.8-21.5 m in | 3 stalls in the pocket, 26.8 m in |
| IROS 2024 | crash at the top hairpin (timing off); crash in the exit S of the round section (timing on) | 5 crashes in the exit S | circles in the round section, 1 stall and 2 crashes |

- CDC-TF 2025: after the barrier tip it turns down into the pocket, the wide open bay, instead of into the narrow
  channel north, then cannot U-turn at the pocket floor. Gym and AutoDRIVE paths lie on top of each other.
- IROS 2024: in AutoDRIVE it loops inside the round section; in the gym it reaches the exit and crashes in the S
  there (a right then left round the end of the curved wall).
- Capping its speed (throttle limited to a settled 1.5, 2.5 or 3.5 m/s) does not help: it still crashes on both, so
  it is not only a grip limit; it chooses the wrong way or the wrong line at these features.
- The gym teacher it copies first has the same flaw the race lines had: on 278 of the 2,424 cached generated-track
  teacher lines (11 %) the tightest turn is tighter than full lock, and on 44 % tighter than 0.75 of lock.
