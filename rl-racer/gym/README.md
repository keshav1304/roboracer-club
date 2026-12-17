# RL pod

On the ICRA 2026 track in AutoDRIVE, our RL policy (P5) runs 10 laps with no wall contact at 11.52 s average. Pure pursuit on the same race line, at the fastest speed we could run it without crashing, averages 12.67 s. Results, video and how we got there are in [RESULTS.md](RESULTS.md).

Update 2026-11-02. Our end to end PPO policy (LiDAR in, steering and throttle out, no pure pursuit underneath) now also runs 10 of 10 clean laps there, at 11.24 s average against 11.50 s for P5 and 12.66 s for pure pursuit in the same session. It is `policies/rl_policy_v2_margin_s1_27M.npz`; the results and video are in [policies/README.md](policies/README.md#rl_policy_v2_margin_s1_27mnpz).

![Top-down replay of the 10-lap runs, RL P5 in red, RL P4 in blue, pure pursuit in green](media/autodrive_P5_vs_P4_vs_pp.png)

## Read this first

The gym and AutoDRIVE disagree most at the grip limit, and RL drives at the limit. Before changing the env, the reward or the deploy node, read [env/AUTODRIVE_PHYSICS.md](env/AUTODRIVE_PHYSICS.md). It lists every AutoDRIVE limit that crashed one of our policies, with the evidence.

## Words we use

| Word | Meaning |
|---|---|
| pure pursuit | a classic path follower. It steers toward a point a little ahead on a given line |
| club line | the team's race line for the ICRA 2026 track, `env/tracks/icra/icra_line.csv`. The env plans a speed along it from the grip limit |
| x1.15 | every speed in that plan multiplied by 1.15. Pure pursuit was clean at x1.15 and crashed at x1.20 |
| residual policy | pure pursuit drives, and the policy only adds a small correction on top |
| P, P2 to P5 | our residual policies, in the order we built them. P4 and P5 are the two that worked in AutoDRIVE. Both leave steering to pure pursuit and correct only the throttle. P5 was trained on the newer slide model with the grip shield inside the gym |
| grip shield | a safety rule in the deploy node and the gym. It sets throttle to 0 while a corner asks for more grip than the car has |
| lateral demand | the sideways acceleration the car would need to follow its wheels, v² tan(wheel angle) / wheelbase, in m/s² |
| flying lap | any lap after lap 1. Lap 1 starts from standstill, so we compare the rest |
| simulator clock | AutoDRIVE's own time. It runs slower than real time and its speed changes, so lap times and control timing use it |
| nominal physics | the gym's best-fit AutoDRIVE values with no randomisation. Training randomises around them |

## What is where

| Folder | Owner | What is in it |
|---|---|---|
| [env/](env/) | Rubi | `race_env.py`, the gym env with AutoDRIVE's physics, its tests, and `validate_vs_autodrive.py`, which checks the gym against real AutoDRIVE runs. Track files are in `env/tracks/` |
| [train/](train/) | Nathaniel | `train.py`, `evaluate.py` and `export_policy.py` from the runs behind P5, as a starting point |
| [deploy/](deploy/) | Rishabh | the P5 policy file and the ROS 2 node that ran it in AutoDRIVE, with the pitfalls we hit |
| [policies/](policies/) | | other trained policies. The end to end env_v2 policies (`rl_policy_v2_margin_s1_27M` is 10/10 clean on ICRA 2026 in AutoDRIVE, `rl_policy_run11_s0_ema` drives the most unseen tracks), R (end to end, old env, crashes on today's) and E2E_mu (end to end on Rishabh's env, not yet run in AutoDRIVE) |
| [media/](media/) | | replay of the AutoDRIVE runs and training curves |
| [env_v2/](env_v2/) | Rubi | the end to end env. AutoDRIVE's tyre friction, all-wheel drive, throttle-0 braking and steering logic from its source, fitted to our logs, plus delays and late steps, with optional short memory. Start with its README |
| [track_bank/](track_bank/) | Nathaniel | the varied tracks we train on: hairpins after long straights, dead ends, bulges, thin walls |
| [train_v2/](train_v2/) | | PPO on env_v2 from a behaviour-cloned teacher, the gates a policy must pass, export. `train_bank.sh` runs the current recipe, `compare.sh` compares four versions of it overnight, `notes/` says what each run changed and why |
| [runpod/](runpod/) | | Dockerfile and launch script for training env_v2 on a RunPod CPU pod |
| [deploy/rl_deploy_node_v2.py](deploy/rl_deploy_node_v2.py), [deploy/probe/](deploy/probe/) | | the node for env_v2 policies, and short AutoDRIVE tests that measure what env_v2 still guesses |

[STRATEGIES.md](STRATEGIES.md) has every approach we trained (end to end R, T, S, X and M, and residual P to P5), how the reward got from the whiteboard to v3, and the full training log.


## Quick start

Install the gym and training packages first (Setup in [train/README.md](train/README.md)). Then

```bash
cd rl-racer/gym/env && python test_race_env.py          # the env works and matches its contract
python validate_vs_autodrive.py                    # gym vs AutoDRIVE, side by side
cd .. && python train/evaluate.py deploy/rl_policy_P5.npz
```

Running the policy in AutoDRIVE is in [deploy/README.md](deploy/README.md).
