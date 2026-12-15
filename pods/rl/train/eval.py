"""Rank trained policies by what we are scored on: consecutive clean laps first, lap time second.

    python eval.py runs/Spielberg_1028_1400                   # every checkpoint in a run, plus final.zip
    python eval.py runs/Spielberg_1028_1400/final.zip --render  # watch one drive
    python eval.py runs/a runs/b --track icra --episodes 5

Each policy drives --episodes episodes with deterministic=True (the mean action, as the deploy node
does). Every policy gets the same random start points (--seed), so the comparison is fair. An
episode ends on a crash, after --max-laps laps, or when the car stops making progress (a stall).
A wall contact ends a race_env episode, so the laps an episode completes are its clean streak.

Reported per policy:
    streak      mean consecutive clean laps per episode (PRIMARY), worst episode in brackets
    lap_time    mean time of the clean laps, s (secondary); includes the standing-start first lap
    best        fastest clean lap, s
    crashes     total collisions over all episodes
    stalls      episodes that ended because the car stopped moving forward
Ranked by mean streak, then lap time. Also written to eval.csv in the first folder given.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "env"))
from race_env import CONTROL_HZ, make_env  # noqa: E402

STALL_SECONDS = 10.0                            # no metre of progress in this long = stalled


def find_policies(paths):
    """Every .zip under the given files/folders, checkpoints in step order, final.zip last."""
    found = []
    for p in map(Path, paths):
        found += sorted(p.rglob("*.zip")) if p.is_dir() else [p]

    def run_dir(f):
        return f.parent.parent if f.parent.name == "checkpoints" else f.parent

    def step(f):
        m = re.search(r"_(\d+)_steps", f.name)
        return int(m.group(1)) if m else float("inf")
    return sorted(dict.fromkeys(found), key=lambda f: (str(run_dir(f)), step(f)))


def run_episode(model, env):
    obs, _ = env.reset()
    best_progress, steps_since = 0.0, 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        if info["progress_m"] > best_progress + 1.0:
            best_progress, steps_since = info["progress_m"], 0
        else:
            steps_since += 1
        stalled = steps_since >= STALL_SECONDS * CONTROL_HZ
        if terminated or truncated or stalled:
            return {"laps": info["laps"], "lap_times": info["lap_times"],
                    "crashed": info["collision"], "stalled": stalled and not terminated}


def evaluate(path, args):
    model = PPO.load(path, device="cpu")
    env = make_env(args.track, seed=args.seed, max_laps=args.max_laps,
                   max_steps=args.max_laps * 60 * CONTROL_HZ,    # 60 s per lap; stalls are caught sooner
                   render_mode="human" if args.render else None)
    if model.observation_space.shape != env.observation_space.shape:
        sys.exit(f"{path}: policy expects obs {model.observation_space.shape}, env gives "
                 f"{env.observation_space.shape}. Trained on a different env (Pendulum?).")
    episodes = [run_episode(model, env) for _ in range(args.episodes)]
    env.close()

    streaks = [e["laps"] for e in episodes]
    laps = [t for e in episodes for t in e["lap_times"]]
    return {"policy": str(path),
            "streak_mean": float(np.mean(streaks)), "streak_min": int(min(streaks)),
            "lap_time_mean": float(np.mean(laps)) if laps else None,
            "lap_time_best": float(min(laps)) if laps else None,
            "crashes": sum(e["crashed"] for e in episodes), "stalls": sum(e["stalled"] for e in episodes),
            "episodes": args.episodes}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="policy .zip files or run folders")
    p.add_argument("--track", default="Spielberg")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-laps", type=int, default=50, help="a streak this long counts as never crashing")
    p.add_argument("--seed", type=int, default=0, help="picks the start points, same for every policy")
    p.add_argument("--render", action="store_true", help="draw the car (slow)")
    args = p.parse_args()

    policies = find_policies(args.paths)
    if not policies:
        sys.exit(f"no .zip policies found in {args.paths}")
    results = []
    for path in policies:
        r = evaluate(path, args)
        results.append(r)
        print(f"  {path}: streak {r['streak_mean']:.1f}, crashes {r['crashes']}", flush=True)

    # Streak first, lap time only breaks ties. A fast policy that crashes loses to a slow one that doesn't.
    results.sort(key=lambda r: (-r["streak_mean"], r["lap_time_mean"] or float("inf")))

    def fmt(x):
        return "-" if x is None else f"{x:.2f}"
    print(f"\n{args.track}, {args.episodes} episodes x up to {args.max_laps} laps each\n")
    print(f"{'rank':>4}  {'streak (min)':>12}  {'lap_time':>8}  {'best':>6}  {'crashes':>7}  {'stalls':>6}  policy")
    for i, r in enumerate(results, 1):
        print(f"{i:>4}  {r['streak_mean']:>6.1f} ({r['streak_min']:>3})  {fmt(r['lap_time_mean']):>8}  "
              f"{fmt(r['lap_time_best']):>6}  {r['crashes']:>7}  {r['stalls']:>6}  {r['policy']}")

    first = Path(args.paths[0])
    out = (first if first.is_dir() else first.parent) / "eval.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
