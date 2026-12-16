"""
Quick end-to-end check of the environment (no training needed):
API compliance, a scripted rollout, raw throughput, and a tiny PPO run.

    python -m f110_rl.smoke_test --map Spielberg
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from f110_rl.env import F110RaceEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="Spielberg")
    args = p.parse_args()

    env = F110RaceEnv(map_name=args.map)
    check_env(env, warn=True)
    print(f"check_env OK  obs {env.observation_space.shape}  act {env.action_space.shape}  "
          f"centerline {env.progress.length:.1f} m")

    # Scripted rollout: slow and straight, should make positive progress then crash.
    obs, info = env.reset(seed=0)
    total, n, t0 = 0.0, 0, time.perf_counter()
    done = False
    while not done and n < 500:
        obs, r, terminated, truncated, info = env.step(np.array([0.0, -0.8], dtype=np.float32))
        total += r
        n += 1
        done = terminated or truncated
    dt = time.perf_counter() - t0
    print(f"straight-line rollout: {n} steps, reward {total:.1f}, progress {info['progress_m']:.1f} m, "
          f"crashed={info['collision']}, {n / dt:.0f} decisions/s ({n * env.frame_skip / dt:.0f} physics steps/s)")
    assert info["progress_m"] > 0, "car should move forward along the centerline"

    model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, verbose=0, seed=0)
    t0 = time.perf_counter()
    model.learn(total_timesteps=1024)
    print(f"PPO 1024 steps OK in {time.perf_counter() - t0:.1f}s")
    env.close()
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
