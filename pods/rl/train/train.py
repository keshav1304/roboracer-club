"""Train a PPO driving policy on Rubi's race env (pods/rl/env/race_env.py).

    python train.py --env pendulum                  # plumbing check on a stock env, needs no race_env
    python train.py                                 # Spielberg, 8 workers, 1M steps
    python train.py --env icra --timesteps 3000000 --run-name icra_v1

Writes, next to this file (both folders are gitignored):
    tb/<run>_1/                  TensorBoard logs     ->  tensorboard --logdir tb
    runs/<run>/checkpoints/      ppo_100000_steps.zip, ppo_200000_steps.zip, ...
    runs/<run>/final.zip         the policy when training ends (also on Ctrl-C)
Then rank the checkpoints with:  python eval.py runs/<run>

Hyperparameters are the pod doc's and are not meant to be tuned. The leverage is in the reward
(Rubi's env) and in eval.py.
"""
import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

TRAIN_DIR = Path(__file__).resolve().parent
ENV_DIR = TRAIN_DIR.parent / "env"


def env_factory(env_name: str, seed: int):
    """A no-argument function that builds one env. SubprocVecEnv runs it inside each worker process,
    so the import happens there too."""
    def _init():
        if env_name == "pendulum":
            return gym.make("Pendulum-v1")
        sys.path.insert(0, str(ENV_DIR))        # race_env.py lives in ../env, not on Python's path
        from race_env import make_env
        return make_env(env_name, seed=seed)
    return _init


class RaceStatsCallback(BaseCallback):
    """Logs the race env's info to TensorBoard once per rollout:
        race/laps_per_episode, race/crash_rate, race/lap_time_s
        reward_terms/r_progress, r_center, r_lap, ...   each term summed over an episode
    The reward terms show which part of the reward is moving ep_rew_mean. Pendulum has none of
    these keys, so nothing extra is logged there."""

    def _on_training_start(self):
        self.sums = [{} for _ in range(self.training_env.num_envs)]

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if "laps" not in info:
                continue
            for k, v in info.items():
                if k.startswith("r_"):
                    self.sums[i][k] = self.sums[i].get(k, 0.0) + v
            if done:                            # info is the episode's last step, before the auto-reset
                self.logger.record_mean("race/laps_per_episode", info["laps"])
                self.logger.record_mean("race/crash_rate", float(info["collision"]))
                for t in info["lap_times"]:
                    self.logger.record_mean("race/lap_time_s", t)
                for k, v in self.sums[i].items():
                    self.logger.record_mean(f"reward_terms/{k}", v)
                self.sums[i] = {}
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="Spielberg",
                   help='track for make_env ("Spielberg", "icra", "practice"), or "pendulum"')
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8, help="parallel worker processes")
    p.add_argument("--checkpoint-every", type=int, default=100_000, help="total env steps between checkpoints")
    p.add_argument("--run-name", default=None, help="default: <env>_<MMDD_HHMM>")
    args = p.parse_args()

    run = args.run_name or f"{args.env}_{time.strftime('%m%d_%H%M')}"
    run_dir = TRAIN_DIR / "runs" / run

    # VecMonitor records each episode's total reward and length, which is what fills
    # rollout/ep_rew_mean and rollout/ep_len_mean in TensorBoard.
    env = VecMonitor(SubprocVecEnv([env_factory(args.env, seed=i) for i in range(args.n_envs)]))
    model = PPO("MlpPolicy", env, n_steps=2048, batch_size=256,
                learning_rate=3e-4, policy_kwargs={"net_arch": [256, 256]},
                tensorboard_log=str(TRAIN_DIR / "tb"), verbose=1)

    # save_freq counts calls to the callback, and each call is one step of every worker.
    checkpoints = CheckpointCallback(save_freq=max(args.checkpoint_every // args.n_envs, 1),
                                     save_path=str(run_dir / "checkpoints"), name_prefix="ppo")
    print(f"run {run}: {args.timesteps:,} steps on {args.env} with {args.n_envs} workers -> {run_dir}")
    try:
        model.learn(total_timesteps=args.timesteps, callback=CallbackList([checkpoints, RaceStatsCallback()]),
                    tb_log_name=run)
    except KeyboardInterrupt:
        print("\nstopped early, saving what we have")
    model.save(run_dir / "final")
    env.close()
    print(f"saved {run_dir / 'final.zip'}\nnext: python eval.py {run_dir.relative_to(TRAIN_DIR)}")


if __name__ == "__main__":                      # required: SubprocVecEnv re-imports this file in each worker on macOS
    main()
