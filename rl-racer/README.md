# RL Racer

A neural network that learns to race. It reads LiDAR and the car's own motion, and outputs steering and throttle.

![Ten laps each in AutoDRIVE: pure pursuit, P5 and the end to end policy](gym/media/autodrive_pp_p5_e2e_10laps.png)

## Results

10 laps each in the AutoDRIVE simulator, on one track (ICRA 2026), all in one session on 2026-11-02:

| Driver | Clean laps | Average flying lap |
|---|---|---|
| Pure pursuit, the fastest speed that stayed clean | 10 / 10 | 12.66 s |
| P5: pure pursuit steers, RL adjusts the throttle | 10 / 10 | 11.50 s |
| **End to end RL** | **10 / 10** | **11.24 s** |

Across six AutoDRIVE runs the end to end policy drove 31 of 31 laps clean. This track was also part of its
training. Testing on tracks it has never seen is the next step.
Details are in [gym/policies/README.md](gym/policies/README.md).

## How it fits together

| Step | Folder | What happens | Status |
|---|---|---|---|
| 1. Train | [gym/](gym/) | Learn on 1,200 generated track variants and no real ones, in a fast simulator fitted to AutoDRIVE's physics | Working. The policy in the results above is older and also trained on ICRA 2026 |
| 2. Test | [autodrive/](autodrive/) | Drive a set of test tracks in AutoDRIVE that were kept out of training | Started. Gym policies run here directly |
| 3. Fine-tune | [autodrive/](autodrive/) | Keep training in several AutoDRIVE simulators at once | Planned |

A policy exported from the gym runs in `autodrive/` as it is: `rl/eval_ppo.py --model POLICY.npz` gives it the
gym's observation and controls. Fine-tuning one there is the next step.

The best policy so far finishes 508 of 520 unseen generated tracks in the gym, but still crashes on ICRA 2026.
See [gym/track_bank/README.md](gym/track_bank/README.md).

[autodrive/](autodrive/) also trains policies from scratch today. Its best recorded model drives 7 to 8 laps
per episode on the track it was fine-tuned on.

## Try it

This drives the best policy in the gym. It does not need AutoDRIVE. Use Python 3.11 to 3.13.

```bash
git clone -b dev-humble https://github.com/f1tenth/f1tenth_gym
git -C f1tenth_gym checkout bdaec14
pip install torch -r rl-racer/gym/runpod/requirements-v2.txt
pip install --no-deps -e f1tenth_gym

cd rl-racer/gym
(cd env_v2 && python test_v2.py)      # should end with "all checks passed"
python train_v2/evaluate.py policies/rl_policy_v2_margin_s1_27M.npz
```

- Train your own policy: [gym/env_v2/README.md](gym/env_v2/README.md)
- Drive in AutoDRIVE: [gym/deploy/README.md](gym/deploy/README.md)
- Train in AutoDRIVE (Windows with an NVIDIA GPU): [autodrive/README.md](autodrive/README.md)

## Known limits

- **Not legal in a competition yet.** The policy reads speed and heading from `/odom`, and the node times
  itself with `/lap_time`. Both are restricted during official races. See
  [iros-2026-topic-rules.md](../roboracer-sim-competitions/iros-2026-topic-rules.md).
- The AutoDRIVE results cover one track, and the policy trained on it. It also drove 10 of 10 unseen generated
  tracks, but only in the gym.
- The newest model in `autodrive/` is slow and not reliable yet: on one of its training tracks it finished
  10 clean laps in 2 of 5 attempts, at 20.1 s a lap. See [autodrive/README.md](autodrive/README.md#newest-model).
