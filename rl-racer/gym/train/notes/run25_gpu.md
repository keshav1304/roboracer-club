# run25_gpu: run18's recipe on the GPU trainer, driven with the speed rule (2027-01-01/02)

The policy to use since 2027-01-02: `policies/rl_policy_run25_gpu.npz`, driven with the straight-line speed rule
`SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}'` (the rule is described in
[run21b.md](run21b.md)). It is run18's recipe trained from scratch with `train/train_gpu.py` on the Mac's GPU. It uses
the same samples per update (512 cars x 48 steps = 24,576, run18's 12 x 2,048), schedules, std floor 0.11 and seed 0.
The raw final weights are used, not the weight average. It trained on generated tracks only.

```bash
cd rl-racer/gym
python train/train_gpu.py --name run25_gpu --recipe run18 --device mps     # 30M steps, about 95-107 min on an M3 Pro
python train/export_policy.py train/runs/run25_gpu/final.zip policies/rl_policy_run25_gpu.npz
```

## Results

AutoDRIVE, all 7 competition tracks (none seen in training), 3 attempts of 10 laps each, plus 6 fresh sessions on
IROS 2024 and CDC 2024. Two full tests on 2027-01-02 (`train/runs/analysis/speed_floor/`):

| | Failed attempts | Mean best lap | ICRA 2026 | IROS 2026 | practice | ICRA 2025 | CDC-TF 2025 | IROS 2024 | CDC 2024 |
|---|---|---|---|---|---|---|---|---|---|
| **run25_gpu + rule, test 1** | **0 of 27** | **10.621 s** | 12.246 | 10.699 | 7.249 | 13.198 | 9.651 | 10.452 | 10.849 |
| **run25_gpu + rule, test 2** | **0 of 27** | **10.606 s** | 12.198 | 10.650 | 7.250 | 13.200 | 9.695 | 10.500 | 10.752 |
| run21b + rule (the policy before) | 0 of 27 | 10.664 s | 12.399 | 10.498 | 7.200 | 12.749 | 10.053 | 10.453 | 11.298 |
| run18 (2026-12-28) | 1 of 27 | 10.986 s | | | | | | | |

run21b + rule had three full tests: 10.697, 10.664 and 10.726 s, the last with 2 of 27 failed. run25_gpu is about
0.8 % faster than run21b. It is faster on ICRA 2026, CDC-TF 2025 and CDC 2024, and slower on ICRA 2025 (13.2 vs 12.75 s).

Gym, 520 validation tracks plus the hard and trap groups, jittered, 3 repeats (run18 985.3 total):

| | Total clean | Validation (520) | Hard (40) | Dead ends (160) | Divider ends (100) | Laps vs run18 |
|---|---|---|---|---|---|---|
| run25_gpu + rule | 1007.3 | 509.7 | 34.7 | 140.3 | 96.7 | 0.975 |
| run25_gpu, no rule | 1011.3 | 509.7 | 34.0 | 147.3 | 94.3 | 1.009 |
| run21b + rule | 982.0 | 508.0 | 34.0 | 136.7 | 93.0 | 0.977 |

With the rule, +25.3 against run21b + rule (paired McNemar p < 0.001).

## What we learned from the other seeds and variants (2027-01-02)

Full log: `train/runs/analysis/overnight_2027-01-02.md`.

- **The seed matters.**
  - Seed 1 (run26_gpu_s1) is as good: gym 1019.0 with no rule and 1000.3 with it, AutoDRIVE 0 of 27, 10.738 s.
  - Seed 2 (run28_gpu_s2) only ties run18 in the gym (982.7 with no rule, 968.7 with the rule, which fails the pick
    rule). It fails AutoDRIVE, 7 of 27 (IROS 2024 0 of 3).
  - The gym pick rule caught seed 2, so screen new seeds in this order: gym, then CDC-TF 2025 3 x 10, then the full
    test. CDC-TF alone passed seed 2.
- **The seeds split apart at the end.** All three seeds are about 933 at 25M. The last 5M, where the learning rate
  falls from about 3.7e-5 to 6e-6, add 52-83.
- **More low-rate steps raise the gym score but can hurt in AutoDRIVE.**
  - 3M at 6e-6 on seed 2 (run30_tail28) gave gym 1008.7, but it crashed 2 of 3 on CDC-TF 2025.
  - Its corner lines got tighter: the top-corner line moved 0.18 m inside, and the divider-tip margin fell from
    3.2 to 0.8 cm. run24b showed the same thing.
- **The weight average is worse on GPU runs**, 20-40 below the raw weights on all 4 runs, unlike the CPU fine-tunes.
- **run21b's fine-tune on top of run25 gives nothing:** run27_ft, 3e-5 for 6M, was -12 in the gym with the rule.
- **Training with AutoDRIVE's measured actuation timing is no faster.**
  - run29_act_s0 used steering/throttle delay of about 10-15 ms, against the gym's 30-40 ms.
  - It ties run25 in the gym and is 0 of 27 in AutoDRIVE, but 10.811 s: it is slower through tight corners.
