# Run12: five versions of run11's recipe compared, then dead ends plus a higher time penalty

## Part 1: the comparison (2026-12-17)

`train_v2/compare.sh`: five versions, 3 seeds each, 10M steps (a fifth of run11's), otherwise run11's recipe. The pull
toward the teacher's line fades out over the first 60 % of each run, as in run11. Run on one RunPod CPU pod (32 vCPU,
`cpu5c`) with `runpod/compare_pod.sh`, all 15 side by side, in about 2 h 10 min of training and 25 min of scoring.

| Version | What changes |
|---|---|
| base | nothing: run11's recipe |
| memory | the observation adds a short memory: closest walls 0.25, 0.5, 1 and 2 s ago (`../env_v2/README.md`) |
| dead | 120 of the 300 training layouts get dead ends at some bends (`../track_bank/README.md`) |
| practice | half the episodes go to the tracks the policy has crashed on most lately |
| fast | time costs 1.0 a step (run10's value) instead of 0.3 |

### Results

Every cell is the share of attempts finished cleanly (3 laps, fixed start, small random changes to the start and LiDAR,
3 repeats each), as the mean over seeds. Dead ends: 160 test entries never trained on. ICRA 2026 and IROS 2026: the gym
copies, raced, mirrored and reversed. Validation: the usual 520. Lap / teacher: flying laps over the 948 validation
attempts that every run finished, so no version looks fast by crashing on slow tracks. First number: the final weights,
second: the weight average.

| Version | Dead ends | ICRA 2026 | Validation | Hard | Lap / teacher | IROS 2026 lap |
|---|---|---|---|---|---|---|
| base | 31 / 31 % | 0 / 0 % | 95.9 / 96.2 % | 92.5 / 89.7 % | 1.074 / 1.072 | 9.54 / 9.58 s |
| memory | 21 / 15 % | 6 / 11 % | 93.1 / 93.8 % | 77.2 / 81.1 % | 1.099 / 1.083 | 10.05 / 9.90 s |
| **dead** | **55 / 53 %** | **17 / 28 %** | 95.8 / 96.6 % | 95.6 / 94.2 % | 1.126 / 1.117 | 9.99 / 9.87 s |
| practice | 39 / 33 % | 0 / 0 % | 96.9 / 96.4 % | 91.4 / 92.5 % | 1.094 / 1.086 | 9.83 / 9.82 s |
| fast | 28 / 26 % | 0 / 8 % | 94.6 / 95.4 % | 90.0 / 96.1 % | **1.065 / 1.056** | **9.55 / 9.47 s** |

- **Dead ends work.** Every dead seed beats every base seed on the dead-end tracks (47 to 61 % against 27 to 34 %),
  with no loss elsewhere. It's the first version to get through the ICRA 2026 hairpin in the gym: seed 0's weight
  average finishes 9 of the 12: every mirrored or reversed attempt, none of the 3 as raced. Seeds 1 and 2 mostly still
  crash there.
- **They cost speed:** laps about 4 to 5 % slower, about 0.3 s on IROS 2026.
- **The higher time penalty buys a little speed** (1 to 1.5 % faster laps) at similar reliability, and doesn't help
  with dead ends.
- **Extra practice: a small gain on dead ends, nothing else.** Memory is worse on everything at this length.
- Full table with every seed: `runs/logs/compare/comparison.md` and `scores_s*.json` (not in git). Models kept:
  base s1 and s2, dead s0 and s1, fast s0 and s2, practice s0 to s2. The others were lost with the pod; their scores
  are in the table.

### On cloud machines

- Our gym runs on the CPU, so a CPU pod is the right kind. A GPU would sit idle.
- Hosts are shared and vary a lot: the first pod ran 40 times slower than the second. Check the speed first.
- Passing messages between a run's 10 simulator processes is slow there: together they made 3,900 steps/s where one alone
  made 1,750. `train.py --one-process` keeps them in one process with the same result, and `train_many.py` runs many such
  runs side by side sharing the loaded tracks. That made 15 runs about 4 times faster than 5 at a time.
- The pod's own disk is gone when it stops: copy results back before the stop time.

## Part 2: dead ends plus time penalty 1.0, 50M steps

Started on the Mac (M3 Pro, Low Power Mode on), 3 seeds one after another, run11's recipe with 12 workers:

```bash
TAG=run12 DEAD=0.4 TIME_PENALTY=1.0 bash train_v2/train_bank.sh
```

Results: `runs/logs/run12/` (`eval.log`, `eval_jitter.log`).
