# run21b: run18 plus a 6M fine-tune at a low fixed learning rate, driven with a speed rule (2026-12-30/31)

The policy to use from 2026-12-31 to 2027-01-02 (then [run25_gpu.md](run25_gpu.md)): `policies/rl_policy_run21b_ema.npz`, driven with the straight-line speed rule
below. It has two parts, and they do different jobs:

- **The fine-tune gives the reliability.** 6M more steps on run18's final weights at a low, fixed learning rate. Every
  fine-tune like this drives CDC-TF 2025 clean. That's the track where run18 clips the bottom divider tip.
- **The speed rule gives the speed.** The fine-tuned policy alone is about 1 % slower than run18. The rule adds
  throttle on clear straights, and with it the laps are 2-3 % faster than run18's.

## Results

AutoDRIVE, all 7 competition tracks (none seen in training), 3 attempts of 10 laps each, plus 6 fresh sessions on
IROS 2024 and CDC 2024 (2026-12-31, `train/runs/analysis/speed_floor/`):

| | Failed attempts (of 27) | Mean best lap | ICRA 2026 | IROS 2026 | practice | ICRA 2025 | CDC-TF 2025 | IROS 2024 | CDC 2024 |
|---|---|---|---|---|---|---|---|---|---|
| **run21b + rule** | **0** | **10.664 s** | 12.399 | 10.498 | 7.200 | 12.749 | 10.053 | 10.453 | 11.298 |
| run18 (2026-12-28) | 1 (CDC-TF) | 10.986 s | 12.70 | 10.70 | 7.50 | 13.00 | 10.30 | 10.80 | 11.90 |
| run21d, rule off (same kind of fine-tune) | 0 | 11.084 s | | | | | | | |

A second test on practice, 5 attempts of 10 laps: run21b + rule 5 of 5 clean, best 7.174 s, mean lap 7.335 s
(run21b alone 7.614 s). With the rule's earlier setting (`"a": 5.0`), 2 of those 5 crashed. With `"a": 6.0`, the
assumed braking is harder, so the rule holds speed a little longer before handing back to the policy.

Gym, 520 validation tracks plus the hard and trap groups, jittered, 3 repeats (run18 985.3 total):

| | Total clean | Validation (520) | Hard (40) | Dead ends (160) | Divider ends (100) | Laps vs run18 |
|---|---|---|---|---|---|---|
| run21b + rule | 982.0 | 508.0 | 34.0 | 136.7 | 93.0 | 0.977 |
| run21b alone | 992.3 | 508.7 | 33.0 | 138.3 | 94.3 | 1.015 |

The gym pick rule asks for laps at or below 0.97 x run18. This misses it by 0.007. It was made the best
anyway (2026-12-31) because it passes the AutoDRIVE rule: no more failures than run18, and a faster mean best lap.

## Training

Resumes `train/runs/run18_s0/final.zip`, the 30M weights trained by [run18.md](run18.md)'s command. That command
takes the learning rate from 3e-4 down to 6e-6 by its end. The fine-tune then holds it at 3e-5 for 6M steps, with
a new seed (3). Everything else is run18's recipe. That includes the std floor 0.11, the weight average (EMA 0.995),
the 2,048-step rollouts (kept from the saved model) and the trap and fork settings. run21b's own change, higher
penalties for changing throttle and steering from step to step, is in the `CFG` below. It did not make driving
smoother, and it did not change the results either (see the comparison below). The exported file is the
weight average at the end (`ema_final.zip`).

```bash
CFG='{"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3, "max_steps": 150, "scan_pool": "meanmin", "reward_weights": {"time": 1.0, "crash": 300, "thr_rate": 0.5, "steer_rate": 1.0}, "dead_share": 0.15, "dead_seconds": [2.0, 4.0], "memory": [5, 10, 20, 40]}'
TEACHER_TURN_CAP=0 OMP_NUM_THREADS=2 python -u train/train.py --name run21b --resume train/runs/run18_s0/final.zip \
  --seed 3 --steps 6000000 --workers 12 --lr 3e-5 --lr-hold 1.0 --lr-end 1.0 --shaping 2.0 --shaping-until 18000000 \
  --cfg "$CFG" --n-epochs 10 --norm-reward --ema 0.995 --dead-ends 0.4 --dividers 0.25 --visible-only \
  --teacher-fork-slow 0.6 --scan-conv large --trap-aux 1.0 --imitate 0 --imitate-dead 1.0 --imitate-throttle \
  --ckpt 5000000 --device mps --std-floor 0.11
python train/export_policy.py train/runs/run21b/ema_final.zip policies/rl_policy_run21b_ema.npz
```

About 65 minutes on an M3 Pro. Without run18's 30M run to start from, train run18 first (about 5 hours).

## The speed rule (driving only, not in training)

`contract.SpeedRule` in [../../env/contract.py](../../env/contract.py) changes only the throttle, and reads only the
observation, so the gym and AutoDRIVE apply it the same way. Each step:

1. It takes the free distance `d` along the arc the car is steering on, within 0.35 m of it, from the LiDAR's
   closest-wall bins.
2. It works out a safe speed:
   `vt = min(7.5, cornering limit at 0.8 g lateral, sqrt(4^2 + 2 * a * room))`, where `room = d - 1 m - v * 0.15 s`
   and `a = 6 m/s^2`.
3. If `vt >= 6 m/s` and the policy isn't slowing down, it raises the throttle to `vt`. "Slowing down" means the
   policy is braking, or asking for 2.5 m/s or more below the current speed. In those cases the policy's throttle
   stands.
4. Above 7 m/s it caps the throttle, and brakes if needed.

The rule acts on about 14 % of gym steps, all on clear straights. Corners stay the policy's. Turn it on by setting
the environment variable:

```bash
export SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}'
```

`train/policy.py` (gym scoring) and `../../autodrive/rl/gym_policy.py` (AutoDRIVE) apply it when it is set. With it
unset, the policy drives alone. `deploy/rl_deploy_node_v2.py` does not apply it yet.

Putting the rule inside training did not work (run22, `SPEED_RULE_TRAIN`). The policy learned to brake earlier to
make up for it. It ended up slower than run18 + rule, and failed 3 of 27 in AutoDRIVE.

## Why the fine-tune helped

The fine-tunes, rule off (gym; CDC-TF 2025 in AutoDRIVE, 3 attempts of 10 laps):

| Fine-tune of run18 | One change | Total clean | Laps vs run18 | CDC-TF 2025 |
|---|---|---|---|---|
| run21a | none (control) | 986.0 | 1.012 | 3 of 3 |
| run21b | step-to-step penalties | 992.3 | 1.015 | 3 of 3 |
| run21d | more room in corners | 979.3 | 1.010 | 3 of 3 |
| run21e | run21d's change, 8M steps | 980.7 | 1.010 | 3 of 3 |
| run18 | | 985.3 | 1.000 | 0 of 3 (2026-12-31; 2 of 3 on 2026-12-28) |

The control did as well as the others, so the gain comes from the fine-tune itself, not from any run's one change.

**Tested on 2027-01-01: the extra training is the fix, not the weight averaging.** Each training run keeps a running
average of its weights (EMA 0.995, about the last 200 updates), and the run21 files are that average while the
run18 file is its raw final weights. So averaging alone could have been the difference. Two AutoDRIVE tests on
CDC-TF 2025, rule off, 3 attempts of 10 laps (`train/runs/analysis/README.md`, "Weight-averaging test"):

| Weights | Clean | Where it failed |
|---|---|---|
| run18, raw final | 0 of 3 (crashed after 1, 8 and 2 laps) | bottom divider tip, all 3 |
| run18, weight average | 0 of 3 (crashed after 1, 1 and 6 laps) | bottom divider tip, all 3 |
| run21b, raw final | 3 of 3 (best lap 10.65 s) | |
| run21b, weight average (the policy file) | 3 of 3 (best lap 10.35 s) | |

run18's average is as far from its raw weights (1.4 % of their size) as the fine-tunes are (1.1 %), yet it drives
the same line into the same tip. The fine-tune's raw weights are clean without any averaging. So the 6M steps of
training changed how the policy takes that hairpin; smoothing run18's own weights did not. Averaging may still add a
little speed (best lap 10.35 against 10.65 s), but 3 attempts is too few to be sure.

Two explanations remain, not yet separated:

1. **Learning again, at a rate that suits the finish.** run18's learning rate falls from 3e-4 to 6e-6 by its end, so
   its last updates barely changed anything. The fine-tune's fixed 3e-5 is large enough to keep learning but 10 times
   below run18's peak, so the updates are small and steady. The value estimate also catches up with the policy,
   which makes the policy's updates less noisy.
2. **More practice at the failure.** The new seed brings 6M steps of fresh tracks and starts. As in run18, 30 % of
   random starts (`tip_share` 0.3) begin just before one of the track's slowest corners, such as the pointed tips of
   hairpins, so those 6M steps include a lot of practice at the kind of spot where it fails.

A test that separates them: the same 6M fine-tune from run18 at 3e-5 with those starts off (`tip_share` 0). If it
still drives CDC-TF clean, the learning rate is the cause; if not, the practice at hard corners is.

## Do more steps help more?

Not on the evidence so far. The gain comes within the first 6M steps and then flattens, or turns worse:

- run21e is run21d's settings trained 8M steps instead of 6M. It scored 980.7 against 979.3 total, with the same
  laps (1.010). With the rule it went 2 of 3 on CDC-TF, against run21d's 3 of 3.
- run20: 15M more steps at a constant low rate after its 30M took it from 948.7 to 934.7 total.
- run20a: 20M more steps with the learning rate reset higher dropped sharply mid-run and never got back.

Only one seed has been tried for each length. A longer fine-tune with a lower rate (for example 1e-5 for 10M) is
untested.
