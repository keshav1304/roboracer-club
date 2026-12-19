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
