"""Pure pursuit on a race line (race_lines.py) in AutoDRIVE: the baseline for the RL policies.

The car goes through the same control path as a gym policy (autodrive/rl/gym_policy.py GymPolicyEnv: gym action ->
AutoDRIVE commands) and the controller is the teacher's (../env/teacher.py Teacher.commands): lookahead 0.5 m + 0.25 s
of travel, shortened before tight bends, speed target 0.15 s ahead on the plan times --scale. It uses the
simulator's true pose, which a policy does not get. Start this first, then the simulator on the same port.

  python pp_autodrive.py --line lines/icra_2026.npz --port 4567 --scale 1.0 --episodes 3 --laps 10 --log out.npz
"""
import argparse, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'autodrive', 'rl'))
from gym_policy import GymPolicyEnv, C          # noqa: E402  (C: the gym's contract.py)

V_PER_THR, LOOK_RADIUS = 24.4, 1.2               # as teacher.py


class PurePursuit:
    def __init__(self, path, scale):
        z = np.load(path)
        self.xy, self.v, self.k, self.scale, self._i = z['xy'], z['v'], z['k'], scale, None

    def commands(self, x, y, yaw, v):
        n = len(self.xy)
        idx = np.arange(n) if self._i is None else np.arange(self._i - 30, self._i + 31) % n
        d2 = (self.xy[idx, 0] - x) ** 2 + (self.xy[idx, 1] - y) ** 2
        i = self._i = int(idx[int(np.argmin(d2))])
        la = 0.5 + 0.25 * max(0.0, v)
        kmax = float(np.max(self.k[np.arange(i, i + 15) % n]))
        la = max(0.25, min(la, LOOK_RADIUS / max(kmax, 1e-6)))
        tx, ty = self.xy[int((i + round(la / 0.1)) % n)]
        dx, dy = tx - x, ty - y
        xc, yc = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        steer = math.atan(2.0 * yc / max(1e-6, xc * xc + yc * yc) * C.WHEELBASE) / C.MAX_STEER
        target = self.scale * float(self.v[int((i + round(0.15 * max(v, 1.0) / 0.1)) % n)])
        thr = 0.0 if v > target + 0.4 else min(C.MAX_THROTTLE, target / V_PER_THR)
        return float(np.clip(steer, -1, 1)), float(thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--line', required=True)
    ap.add_argument('--port', type=int, default=4567)
    ap.add_argument('--scale', type=float, default=1.0, help='times the planned speeds')
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--laps', type=int, default=10)
    ap.add_argument('--log', default=None, help='save every step to this .npz')
    ap.add_argument('--scans', action='store_true', help='also save every LiDAR scan (for place_model.py)')
    a = ap.parse_args()
    # laps from the simulator's own lap counter, so every lap time is a flying lap
    env = GymPolicyEnv(port=a.port, track_name='none', max_laps=a.laps, max_steps=a.laps * 3000,
                       stall_window_s=20.0, stall_min_m=2.0, crash_ends_episode=True)
    print(f'waiting for a simulator on port {a.port} ...', flush=True)
    results, rows, scans = [], [], []
    try:
        for ep in range(a.episodes):
            pp = PurePursuit(a.line, a.scale)
            env.reset()
            done, info, steps, late, last_t = False, {}, 0, 0, 0.0
            while not done:
                f = env.bridge.latest()
                steer, thr = pp.commands(f.x, f.y, f.yaw, f.speed)
                _, _, term, trunc, info = env.step(C.commands_to_action(steer, thr, f.speed))
                steps += 1
                done = term or trunc
                t = info.get('sim_time', last_t)
                late += t - last_t > 0.1
                last_t = t
                g = env.bridge.latest()
                if g is None:                                    # the simulator went away (window closed)
                    print('simulator disconnected', flush=True)
                    return
                rows.append((ep + 1, t, g.x, g.y, g.speed, thr, steer, g.yaw))
                if a.scans and getattr(env, '_last_lidar', None) is not None:
                    scans.append(np.asarray(env._last_lidar, np.float32))
            times = info.get('lap_times', [])
            why = 'simulator stopped' if info.get('sim_stalled') else info.get('end_reason', '?')
            results.append((info.get('laps', 0), min(times) if times else float('inf')))
            print(f"episode {ep + 1}: laps={info.get('laps')} lap_times={times} ended by {why}, "
                  f"crashes={info.get('crashes')}, late steps={late} of {steps}", flush=True)
        print(f'best: {max(r[0] for r in results)} clean laps, best lap {min(r[1] for r in results):.3f} s, '
              f'mean laps {np.mean([r[0] for r in results]):.1f}', flush=True)
    finally:
        if a.log:
            np.savez(a.log, rows=np.array(rows), scans=np.array(scans),
                     cols=np.array(['episode', 't', 'x', 'y', 'speed', 'throttle_cmd', 'steer_cmd', 'yaw']))
        env.close()


if __name__ == '__main__':
    main()
