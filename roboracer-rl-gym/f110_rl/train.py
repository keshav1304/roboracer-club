"""
Train an end-to-end PPO driving policy in f1tenth_gym.

    python -m f110_rl.train --run-name ppo_spielberg --maps Spielberg --timesteps 2000000

Outputs go to runs/<run-name>/:
    env_config.json      env settings (eval.py reuses them)
    checkpoints/         periodic model snapshots
    tb/                  TensorBoard logs (race/* = lap times, laps, crashes)
    final_model.zip
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from f110_rl.env import F110RaceEnv


class RaceMetricsCallback(BaseCallback):
    """Log lap times, laps per episode, and crash rate to TensorBoard."""

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if not done:
                continue
            self.logger.record_mean("race/laps", info["laps"])
            self.logger.record_mean("race/crashed", float(info["collision"]))
            self.logger.record_mean("race/progress_m", info["progress_m"])
            if info["lap_times"]:
                self.logger.record_mean("race/best_lap_s", min(info["lap_times"]))
        return True


def make_env(env_kwargs: dict, seed: int):
    def _init():
        env = F110RaceEnv(**env_kwargs)
        env.reset(seed=seed)
        return env

    return _init


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run-name", default="ppo_f110")
    p.add_argument("--maps", nargs="+", default=["Spielberg"],
                   help="Tracks to train on; envs are assigned round-robin.")
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=str, default=None, help="Path to a model .zip to continue from.")
    p.add_argument("--v-max", type=float, default=8.0, help="Top speed the policy may request (m/s).")
    p.add_argument("--n-bins", type=int, default=180)
    p.add_argument("--checkpoint-every", type=int, default=100_000, help="Env steps between snapshots.")
    args = p.parse_args()

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_kwargs = {"n_bins": args.n_bins, "v_max": args.v_max}
    with open(run_dir / "env_config.json", "w") as f:
        json.dump({"maps": args.maps, **base_kwargs}, f, indent=2)

    env_fns = [
        make_env({**base_kwargs, "map_name": args.maps[i % len(args.maps)]}, args.seed + i)
        for i in range(args.n_envs)
    ]
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    venv = VecMonitor(vec_cls(env_fns))

    if args.resume:
        model = PPO.load(args.resume, env=venv, tensorboard_log=str(run_dir / "tb"))
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs={"net_arch": [256, 256], "log_std_init": -0.5},
            tensorboard_log=str(run_dir / "tb"),
            seed=args.seed,
            verbose=1,
        )

    callbacks = [
        CheckpointCallback(
            save_freq=max(args.checkpoint_every // args.n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        ),
        RaceMetricsCallback(),
    ]
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            reset_num_timesteps=args.resume is None,
            tb_log_name="ppo",
        )
    except KeyboardInterrupt:
        print("Interrupted; saving model.")
    finally:
        model.save(run_dir / "final_model")
        venv.close()
    print(f"Saved {run_dir / 'final_model.zip'}")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
