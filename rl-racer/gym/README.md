# RL pod

An end to end RL racer: LiDAR in, steering and throttle out, no path follower underneath. The goal is one policy that races any track, so we train on generated tracks and test on tracks it has never seen.

`policies/rl_policy_run21b_ema.npz`, driven with the straight-line speed rule (`SPEED_RULE`, see [train/notes/run21b.md](train/notes/run21b.md)), is the policy to use. It is run18 fine-tuned 6M more steps at a low fixed learning rate. It trained only on generated tracks and, in AutoDRIVE on 2026-12-31, finished all 27 attempts of 10 laps over every competition track from 2024 to 2026, none of which it saw, with a mean best lap 2.9 % faster than run18's. It is still slower than pure pursuit. `policies/rl_policy_run18_s0.npz`, the one before, failed 1 of 27 (CDC-TF 2025) ([train/notes/run18.md](train/notes/run18.md)). Older policies and their results are in [policies/README.md](policies/README.md).

## Read this first

The gym and AutoDRIVE disagree most at the grip limit, and RL drives at the limit. Before changing the env, the reward or the deploy node, read [env/AUTODRIVE_PHYSICS.md](env/AUTODRIVE_PHYSICS.md). It lists every AutoDRIVE limit that crashed one of our policies, with the evidence.

## Words we use

| Word | Meaning |
|---|---|
| pure pursuit | a classic path follower. It steers toward a point a little ahead on a given line |
| club line | the team's race line for the ICRA 2026 track, `env/tracks/icra/icra_line.csv`. `deploy/icra_club_line.npz` holds it with the pure pursuit speed plan the physics checks use |
| x1.15 | every speed in that plan multiplied by 1.15. Pure pursuit was clean at x1.15 and crashed at x1.20 |
| teacher | a planned line and speed per track that the policy copies first (behaviour cloning), before PPO |
| training tracks / test tracks | generated tracks from `track_bank/`. The test tracks are never trained on |
| grip shield | an optional rule in the gym and the deploy node. It sets throttle to 0 while a corner asks for more grip than the car has |
| lateral demand | the sideways acceleration the car would need to follow its wheels, v² tan(wheel angle) / wheelbase, in m/s² |
| flying lap | any lap after lap 1. Lap 1 starts from standstill, so we compare the rest |
| simulator clock | AutoDRIVE's own time. It runs slower than real time and its speed changes, so lap times and control timing use it |
| nominal physics | the gym's best-fit AutoDRIVE values with no randomisation. Training randomises around them |

## What is where

| Folder | Owner | What is in it |
|---|---|---|
| [env/](env/) | Rubi | the gym. AutoDRIVE's tyre friction, all-wheel drive, throttle-0 braking and steering logic from its source, fitted to our logs, plus delays and late steps, with optional short memory. The real track files are in `env/tracks/`. Start with its README |
| [track_bank/](track_bank/) | Nathaniel | the varied tracks we train on: hairpins after long straights, dead ends, bulges, thin walls |
| [train/](train/) | | PPO on the gym from a behaviour-cloned teacher (`train.py`), scoring on the validation bank (`evaluate_bank.py`), export (`export_policy.py`). `notes/` says what each run changed and why; `notes/run21b.md` has the current policy's command (a fine-tune of `notes/run18.md`'s run) |
| [benchmark/](benchmark/) | | the test on every AutoDRIVE competition track (2024 to 2026): runs a policy or pure pursuit on a race line headless in AutoDRIVE, with the track maps in AutoDRIVE's coordinates built from the tracks' 3D models |
| [policies/](policies/) | | trained policies and their results. `rl_policy_run21b_ema` with the speed rule is the one to use: 27 of 27 clean attempts on every competition track we can run in AutoDRIVE, none of them seen in training |
| [deploy/](deploy/) | Rishabh | `rl_deploy_node_v2.py`, the ROS 2 node that runs a policy in AutoDRIVE, the pitfalls we hit, and `probe/`, short AutoDRIVE tests that measure what the gym still guesses |
| [media/](media/) | | track previews |

Removed on 2026-12-31 as no longer used (all on `main` up to commit 4329338): the old policy files except run18 (how each was trained is in [policies/README.md](policies/README.md)), the multi-run scripts `train_bank.sh`, `train_many.py`, `compare.sh`, `compare_versions.py`, the old checks `evaluate.py`, `margin_gate.py`, `view_icra.py`, and the RunPod CPU scripts (RunPod CPU pods trained 3-6x slower than an M3 Pro on 2026-12-31).

The residual policy P5 (pure pursuit steering, RL correcting the throttle), the first env it trained on and its deploy node were removed on 2026-12-18. They are on `main` up to commit c49e889, under `rl-racer/gym/env`, `train` and `deploy`; those `env/` and `train/` are the old folders, not the ones here.

## Setup

```bash
git clone -b dev-humble https://github.com/f1tenth/f1tenth_gym
(cd f1tenth_gym && git checkout bdaec14 && pip install --no-deps -e .)
pip install -r rl-racer/gym/requirements.txt
cd rl-racer/gym/env && python test_v2.py              # should end with "all checks passed"
```

The gym uses f1tenth_gym only for its LiDAR.

## Training: which trainer on which machine

`train/train_gpu.py` is the entry point on every machine. With `--device auto` (the default) it picks the fastest path
there is and prints which one it took:

| Machine | What it runs | Setup beyond the above |
|---|---|---|
| Mac with Apple silicon (the default here) | the batched GPU gym on the Mac's GPU (Metal, `env/gpu/`), PPO on `mps` | none (torch with MPS; no Warp) |
| NVIDIA GPU (Linux or Windows) | the batched GPU gym in NVIDIA Warp kernels, PPO on `cuda` (TF32 off) | `pip install warp-lang==1.12.1` |
| anything else (no GPU, or CUDA without Warp) | the CPU gym: it hands over to `train/train.py` with the same flags (network on `cuda` if there is one, else `cpu`) | none |

```bash
# Mac (Apple GPU): run18's recipe, 30M steps (train/notes/run18.md)
python train/train_gpu.py --name myrun --recipe run18
# NVIDIA machine
pip install warp-lang==1.12.1
python train/train_gpu.py --name myrun --recipe run18 --device cuda
# anything else: the CPU gym (the same as train/train.py with run18's flags; hours on a laptop)
python train/train_gpu.py --name myrun --recipe run18 --device cpu
# a fine-tune like run24b: run18's final weights, a constant 1e-5 for 10M steps
python train/train_gpu.py --name myft --recipe finetune --resume train/runs/run18_s0/final.zip
```

Every flag of `train.py` means the same in `train_gpu.py` (a `--recipe` only fills in defaults). It writes the same
checkpoints (Stable-Baselines3 zips, `ema_*.zip`, `final.zip`, `ema_final.zip`, `vecnormalize.pkl`, `cfg.json`), so
`export_policy.py`, `evaluate_bank.py` and the AutoDRIVE bridge take them unchanged. The judge stays the CPU gym
(`evaluate_bank.py`) and AutoDRIVE. What the GPU trainer changes (512 cars x 48 steps per update instead of 12 workers
x 2,048) and how it was checked against run18 are in [env/gpu/README.md](env/gpu/README.md). On this Mac it waits
between updates while an AutoDRIVE test (`run_autodrive.sh`) runs.

## Quick start

```bash
cd rl-racer/gym/env && python validate_v2.py          # gym vs AutoDRIVE, side by side
cd ..                                                # train: see "Training" above (train/train_gpu.py)
SPEED_RULE='{"arc":true,"vown":7.0,"steer":1.0,"veto":2.5,"a":6.0}' python train/evaluate_bank.py policies/rl_policy_run21b_ema.npz --groups val,hard,val_concave_divv,val_hairpin_divv
```

Running a policy in AutoDRIVE is in [deploy/README.md](deploy/README.md).

## To do

- **Run the simulator on the GPU (Apple MPS or NVIDIA CUDA), so thousands of cars train in parallel.** Today every car
  is stepped one at a time on a CPU core: a 50M-step run takes about 2.5 h on an M3 Pro at about 5,900 steps/s.
  A prototype on 2026-12-18 ported the twin physics (all 200 sub-steps of a control step in one GPU thread per car),
  the LiDAR (one GPU thread per beam) and the 216 bins to two hand-written Metal kernels. On the M3 Pro's GPU it ran
  0.3M (1,024 cars) to 2.1M (65,536 cars) car-steps/s, matching the CPU physics to 0.15 mm over 2 s and the LiDAR bins
  to a median of 0 cm. Plain PyTorch ops were no faster than the CPU (one GPU launch per operation, 200 sub-steps),
  and `torch.compile` failed on MPS, so the kernels have to be written by hand (Metal for the Mac, CUDA or
  NVIDIA Warp for a cloud GPU). Still to do:
  - the rest of the env on the GPU: the empirical model (30 % of episodes), randomised physics, command delays and late
    steps, progress along the centre line, rewards and crashes, episode resets with random and corner starts, the
    teacher's line, and loading the whole track bank into GPU memory;
  - PPO on the GPU with its own rollout loop (the learner then sets the pace: about 1.0-1.45M samples/s per epoch on
    MPS for our network, so roughly 10-15x faster training overall on the Mac);
  - retuning PPO for thousands of envs (shorter rollouts per env, bigger batches), then checking the result matches
    run11's recipe on the CPU.

