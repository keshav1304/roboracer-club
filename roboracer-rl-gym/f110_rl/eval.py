"""
Run a trained policy and report lap times; optionally draw the driven line.

    python -m f110_rl.eval runs/ppo_spielberg/final_model.zip --episodes 3 --plot runs/ppo_spielberg/eval.png

Env settings are read from env_config.json in the run folder, so the
observation layout always matches what the model was trained on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

from f110_rl.env import F110RaceEnv


def find_env_config(model_path: Path) -> dict:
    for d in (model_path.parent, model_path.parent.parent):
        cfg = d / "env_config.json"
        if cfg.exists():
            return json.loads(cfg.read_text())
    return {}


def speed_color(v: float, v_max: float) -> tuple[int, int, int]:
    """Blue (slow) -> red (fast)."""
    t = float(np.clip(v / v_max, 0.0, 1.0))
    return int(255 * t), 60, int(255 * (1 - t))


def draw_trajectory(env: F110RaceEnv, path: list[tuple[float, float, float]], out: Path, v_max: float):
    track = env.sim.track
    img = Image.open(f"{track.filepath}{track.ext}").convert("RGB")
    res = track.spec.resolution
    ox, oy = track.spec.origin[0], track.spec.origin[1]
    h = img.height

    def to_px(x, y):
        return (x - ox) / res, h - 1 - (y - oy) / res

    draw = ImageDraw.Draw(img)
    for (x0, y0, v), (x1, y1, _) in zip(path, path[1:]):
        draw.line([to_px(x0, y0), to_px(x1, y1)], fill=speed_color(v, v_max), width=3)
    if path:
        sx, sy = to_px(path[0][0], path[0][1])
        draw.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], outline=(0, 160, 0), width=3)
    img.save(out)
    print(f"Saved trajectory plot to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--map", default=None, help="Track to evaluate on (default: first training map).")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--fixed-start", action="store_true", help="Start on the grid instead of a random spot.")
    p.add_argument("--plot", type=Path, default=None, help="Save a PNG of the first episode's line.")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    cfg = find_env_config(args.model)
    maps = cfg.pop("maps", ["Spielberg"])
    map_name = args.map or maps[0]
    env = F110RaceEnv(
        map_name=map_name,
        max_laps=args.laps,
        random_start=not args.fixed_start,
        **cfg,
    )
    model = PPO.load(args.model, device="cpu")

    all_laps = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        path = [(info["pose_x"], info["pose_y"], info["speed"])]
        speeds = []
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            path.append((info["pose_x"], info["pose_y"], info["speed"]))
            speeds.append(info["speed"])
            done = terminated or truncated
        laps = ", ".join(f"{t:.2f}s" for t in info["lap_times"]) or "none"
        outcome = "CRASHED" if info["collision"] else "clean"
        print(
            f"[{map_name}] episode {ep + 1}: {outcome}, laps {info['laps']} ({laps}), "
            f"distance {info['progress_m']:.1f} m, avg speed {np.mean(speeds):.2f} m/s, "
            f"max {np.max(speeds):.2f} m/s"
        )
        all_laps += info["lap_times"]
        if ep == 0 and args.plot:
            draw_trajectory(env, path, args.plot, env.v_max)

    if all_laps:
        print(f"Best lap: {min(all_laps):.2f}s over {len(all_laps)} completed laps")
    env.close()


if __name__ == "__main__":
    main()
