"""
Watch a trained policy drive in a live f1tenth_gym window.

    python -m f110_rl.watch runs/smoke_300k/final_model.zip
    python -m f110_rl.watch runs/ppo_spielberg/final_model.zip --map Monza --fast

Scroll to zoom, drag to pan. Runs episodes back to back; Ctrl+C (or close
the terminal) to stop. Run this natively (see README), not in Docker:
the container has no display.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pygame
from stable_baselines3 import PPO

from f110_rl.env import F110RaceEnv
from f110_rl.eval import find_env_config


def stop_on_window_close():
    """f1tenth_gym's renderer drains pygame events but ignores QUIT, so the
    window's close button does nothing. Treat QUIT like Ctrl+C instead."""
    original_get = pygame.event.get

    def get(*args, **kwargs):
        events = original_get(*args, **kwargs)
        if any(e.type == pygame.QUIT for e in events):
            raise KeyboardInterrupt
        return events

    pygame.event.get = get


def main():
    stop_on_window_close()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--map", default=None, help="Track (default: first training map).")
    p.add_argument("--laps", type=int, default=2, help="Laps per episode.")
    p.add_argument("--fast", action="store_true", help="Render as fast as possible instead of real time.")
    p.add_argument("--fixed-start", action="store_true", help="Start on the grid instead of a random spot.")
    p.add_argument("--episodes", type=int, default=0, help="0 = keep going until Ctrl+C.")
    args = p.parse_args()

    cfg = find_env_config(args.model)
    maps = cfg.pop("maps", ["Spielberg"])
    env = F110RaceEnv(
        map_name=args.map or maps[0],
        max_laps=args.laps,
        random_start=not args.fixed_start,
        render_mode="human_fast" if args.fast else "human",
        **cfg,
    )
    model = PPO.load(args.model, device="cpu")

    ep = 0
    try:
        while args.episodes == 0 or ep < args.episodes:
            ep += 1
            obs, _ = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            laps = ", ".join(f"{t:.2f}s" for t in info["lap_times"]) or "none"
            print(f"episode {ep}: {'CRASHED' if info['collision'] else 'clean'}, laps: {laps}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
