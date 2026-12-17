"""Runs a trained policy on one running simulator and reports laps and lap times.

--model takes a stable-baselines3 .zip trained here, or a .npz exported from ../gym (see gym_policy.py).

Policies are ranked as in race_env.py: consecutive clean laps, then lap time.
"""
from __future__ import annotations

import argparse
from functools import partial

import numpy as np

from autodrive_env import AutoDriveEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--port', type=int, default=4567)
    ap.add_argument('--track', default='icra', help='a folder in tracks/ with a centre line, or none')
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--laps', type=int, default=10, help='laps before an episode ends')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--race-line', default=None, help='race line CSV, to count laps and distance along it')
    ap.add_argument('--stochastic', action='store_true', help='sample actions instead of the mean')
    ap.add_argument('--crash-continues', action='store_true',
                    help='keep driving after a collision (the simulator puts the car back) instead of ending')
    ap.add_argument('--stall-s', type=float, default=20.0,
                    help='end an episode when the car gains less than --stall-m in this many seconds (0: off)')
    ap.add_argument('--stall-m', type=float, default=2.0)
    ap.add_argument('--throttle-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='throttle commands at action -1 and +1 (default: full, -1 1). Models trained before '
                         '2026-12-04, such as ppo_20261107_182816, need 0 0.32')
    ap.add_argument('--log', default=None, help='save every step to this .npz: episode, time, x, y, speed, commands')
    args = ap.parse_args()

    if args.model.endswith('.npz'):
        from gym_policy import GymPolicy, GymPolicyEnv
        if args.throttle_range or args.stochastic:
            ap.error('--throttle-range and --stochastic do not apply to a gym policy')
        model = GymPolicy(args.model)
        make_env = partial(GymPolicyEnv, obs_spec=model.obs_spec)
    else:
        from stable_baselines3 import PPO
        model, make_env = PPO.load(args.model, device=args.device), AutoDriveEnv
    env = make_env(port=args.port, track_name=args.track, max_laps=args.laps,
                   max_steps=args.laps * 3000, race_line=args.race_line,
                   stall_window_s=args.stall_s, stall_min_m=args.stall_m, throttle_range=args.throttle_range,
                   crash_ends_episode=not args.crash_continues)
    print(f'waiting for a simulator on port {args.port} ...', flush=True)
    results, rows = [], []
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset()
            ret, done, info, steps, late, last_t = 0.0, False, {}, 0, 0, 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                obs, r, term, trunc, info = env.step(action)
                ret += r
                steps += 1
                done = term or trunc
                t = info.get('sim_time', last_t)
                late += t - last_t > 0.1     # the policy was trained for a step every 0.05 s
                last_t = t
                f = env.bridge.latest()
                if f is not None:
                    rows.append((ep + 1, t, f.x, f.y, info.get('speed', 0.0), info.get('throttle_cmd', 0.0), *action))
                if steps % 100 == 0:
                    print(f"  ep {ep + 1} step {steps:5d} laps={info.get('laps')} v={info.get('speed', 0):.2f} "
                          f"progress={info.get('progress_m', 0):.1f} m", flush=True)
            times = info.get('lap_times', [])
            ended = ('crash' if info.get('end_reason') == 'collision' else 'stall' if info.get('stalled')
                     else 'wrong way' if info.get('wrong_way') else 'simulator stopped' if info.get('sim_stalled') else 'lap or step limit')
            results.append((info.get('laps', 0), min(times) if times else float('inf')))
            print(f"episode {ep + 1}: laps={info.get('laps')} lap_times={times} return={ret:.1f} "
                  f"ended by {ended}, distance={info.get('progress_m', 0):.1f} m, crashes={info.get('crashes', 0)}, late steps={late} of {steps}", flush=True)
    except KeyboardInterrupt:
        print('stopped', flush=True)
    finally:
        env.close()
        if args.log:
            np.savez(args.log, rows=np.array(rows),
                     cols=np.array(['episode', 't', 'x', 'y', 'speed', 'throttle_cmd', 'action_steer', 'action_throttle']))
    if results:
        print(f'best: {max(r[0] for r in results)} clean laps, best lap {min(r[1] for r in results):.3f} s, '
              f'mean laps {np.mean([r[0] for r in results]):.1f}', flush=True)


if __name__ == '__main__':
    main()
