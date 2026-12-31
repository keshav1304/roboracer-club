"""Records a centre line for a track that has none, by driving one slow lap with a LIDAR wall follower.

    python rl/record_centerline.py --port 4567 --name cdc_tf_2025

The driver steers into the widest gap (a "follow the gap" driver with a disparity extender) at about
1 m/s. At every step it logs the car's pose and the distance to the nearest wall on each side. The
centre line is the driven path shifted sideways to the middle between the two walls, smoothed and
resampled every 0.1 m. It starts at the spawn and runs in the direction the car drove.

Writes tracks/<name>/<name>_centerline.csv (x_m, y_m, w_tr_right_m, w_tr_left_m, the same format as
the ICRA file), <name>_driven.csv (the raw log) and <name>_centerline.png (a plot to check by eye).
Track.load(name) then finds it, so --track <name> works for training.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

from autodrive_env import AutoDriveEnv, MAX_STEER, THROTTLE_PER_MPS, WHEELBASE, throttle_to_action
from track import TRACKS_DIR

FOV_DEG = 270.0                 # 1081 beams from -135 deg (right) to +135 deg (left)
# m, the LIDAR ahead of the reported pose (the rear axle). Hits projected from the pose itself land up to this far
# off in the turns: repeated scans of the same walls then cover about twice as many 5 cm cells (2026-12-22)
LIDAR_X = 0.268
CAR_HALF_WIDTH = 0.25           # m, with a margin, for the disparity extender
DISPARITY_M = 0.3
GAP_FOV_DEG = 100.0             # only steer at gaps within this angle either side of straight ahead
SIDE_DEG = (20.0, 135.0)        # beams that count as "left side" (and mirrored for the right side)
MAX_OFFSET_M = 0.6              # default for --max-offset
SMOOTH_M = 1.0                  # moving average window along the path
SPACING_M = 0.1
ROUTE_LOOKAHEAD_M = 0.7
ROUTE_SPEED = 0.8               # m/s while following --route


def beam_angles(n: int, flip: bool) -> np.ndarray:
    a = np.radians(np.linspace(-FOV_DEG / 2, FOV_DEG / 2, n))
    return -a if flip else a


def gap_steer(ranges: np.ndarray, angles: np.ndarray, gain: float) -> tuple[float, float]:
    """(steering action -1..1, free distance straight ahead)."""
    r = np.clip(np.nan_to_num(ranges, nan=10.0, posinf=10.0), 0.0, 10.0).copy()
    step = abs(angles[1] - angles[0])
    ext = r.copy()
    jumps = np.nonzero(np.abs(np.diff(r)) > DISPARITY_M)[0]
    for i in jumps:                   # extend the nearer side over the car's width
        near = min(r[i], r[i + 1])
        k = int(math.atan2(CAR_HALF_WIDTH, max(near, 0.1)) / step) + 1
        if r[i] < r[i + 1]:
            ext[i + 1:i + 1 + k] = np.minimum(ext[i + 1:i + 1 + k], near)
        else:
            ext[max(0, i - k + 1):i + 1] = np.minimum(ext[max(0, i - k + 1):i + 1], near)
    window = np.abs(angles) <= math.radians(GAP_FOV_DEG)
    idx = np.nonzero(window)[0]
    best = ext[idx].max()
    # among the beams within 0.5 m of the best, aim at the middle of the widest run
    good = idx[ext[idx] >= best - 0.5]
    runs = np.split(good, np.nonzero(np.diff(good) > 1)[0] + 1)
    run = max(runs, key=len)
    target = angles[run[len(run) // 2]]
    ahead = float(r[np.abs(angles) < math.radians(10)].min())
    return float(np.clip(gain * target / MAX_STEER, -1.0, 1.0)), ahead


def side_distances(ranges: np.ndarray, angles: np.ndarray) -> tuple[float, float]:
    r = np.clip(np.nan_to_num(ranges, nan=10.0, posinf=10.0), 0.0, 10.0)
    lo, hi = (math.radians(v) for v in SIDE_DEG)
    left = float(r[(angles >= lo) & (angles <= hi)].min())
    right = float(r[(angles <= -lo) & (angles >= -hi)].min())
    return left, right


def route_steer(route: np.ndarray, route_s: np.ndarray, s: float, f, lookahead: float) -> float:
    """Pure pursuit towards the route point lookahead metres past s (steering action -1..1)."""
    i = min(int(np.searchsorted(route_s, s + lookahead)), len(route) - 1)
    alpha = math.atan2(route[i, 1] - f.y, route[i, 0] - f.x) - f.yaw
    steer = math.atan2(2 * WHEELBASE * math.sin(alpha), lookahead)
    return float(np.clip(steer / MAX_STEER, -1.0, 1.0))


def route_progress(route: np.ndarray, route_s: np.ndarray, s: float, x: float, y: float, window: float = 3.0) -> float:
    """Arc length of the nearest route point within window metres of s."""
    near = np.nonzero(np.abs(route_s - s) <= window)[0]
    d = (route[near, 0] - x) ** 2 + (route[near, 1] - y) ** 2
    return float(route_s[near[int(np.argmin(d))]])


def drive_lap(env: AutoDriveEnv, speed: float, gain: float, flip: bool, max_s: float, min_lap_m: float,
              route: np.ndarray | None = None):
    """route: optional waypoints (x, y) to follow by pure pursuit from the spawn, for corners the gap
    driver gets wrong; after the last one the gap driver takes over."""
    env.reset()
    f = env.bridge.latest()
    x0, y0, yaw0 = f.x, f.y, f.yaw
    if route is not None:
        route = resample(np.vstack([[f.x, f.y], route]), SPACING_M)
        route_s = np.arange(len(route)) * SPACING_M
        rs = 0.0
    log, dist, crashes = [], 0.0, 0
    scans = []                        # (x, y) of LIDAR hits in the world frame, for the map plot
    prev = (f.x, f.y)
    for step in range(int(max_s * 20)):
        ranges = env._last_lidar
        angles = beam_angles(len(ranges), flip)
        steer, ahead = gap_steer(ranges, angles, gain)
        v = speed if ahead > 1.5 else max(0.5, speed * 0.6)
        if route is not None:
            rs = route_progress(route, route_s, rs, f.x, f.y)
            if rs < route_s[-1] - 0.3:
                steer = route_steer(route, route_s, rs, f, ROUTE_LOOKAHEAD_M)
                v = min(speed, ROUTE_SPEED)
            elif route is not None:
                print(f'  end of the route at ({f.x:.2f}, {f.y:.2f}) after {dist:.1f} m: gap driver from here',
                      flush=True)
                route = None
        action = np.array([steer, throttle_to_action(v * THROTTLE_PER_MPS, 0.0, 1.0)], np.float32)
        _, _, _, _, info = env.step(action)
        f = env.bridge.latest() or f
        left, right = side_distances(env._last_lidar, angles)
        if step % 4 == 0:
            r = env._last_lidar[::6]
            a = angles[::6] + f.yaw
            ok = r < 9.5
            lx, ly = f.x + LIDAR_X * math.cos(f.yaw), f.y + LIDAR_X * math.sin(f.yaw)   # beams start at the LIDAR
            scans.append(np.column_stack([lx + r[ok] * np.cos(a[ok]), ly + r[ok] * np.sin(a[ok])]))
        dist += math.hypot(f.x - prev[0], f.y - prev[1])
        prev = (f.x, f.y)
        log.append((f.x, f.y, f.yaw, left, right, f.speed, info['crashes'], f.lap_count))
        if info['crashes'] > crashes:
            crashes = info['crashes']
            print(f'  crash {crashes} at ({f.x:.2f}, {f.y:.2f}) after {dist:.1f} m', flush=True)
        if step % 200 == 0:
            print(f'  t={step / 20:5.0f} s  {dist:6.1f} m  at ({f.x:6.2f}, {f.y:6.2f})  speed {f.speed:.2f}  '
                  f'walls L {left:.2f} R {right:.2f}', flush=True)
        same_heading = math.cos(f.yaw - yaw0) > 0.7          # within about 45 degrees of the start
        if dist > min_lap_m and math.hypot(f.x - x0, f.y - y0) < 1.0 and same_heading:
            print(f'  back at the start after {dist:.1f} m, {step / 20:.0f} s, {crashes} crash(es)', flush=True)
            return np.array(log), np.concatenate(scans), True
    print(f'  gave up after {max_s:.0f} s and {dist:.1f} m', flush=True)
    return np.array(log), np.concatenate(scans), False


def resample(xy: np.ndarray, spacing: float) -> np.ndarray:
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-6])
    s, xy = s[keep], xy[keep]
    t = np.arange(0.0, s[-1], spacing)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def smooth_closed(v: np.ndarray, k: int) -> np.ndarray:
    if k < 2:
        return v
    pad = np.concatenate([v[-k:], v, v[:k]])
    kern = np.ones(k) / k
    out = np.column_stack([np.convolve(pad[:, j], kern, 'same') for j in range(v.shape[1])])
    return out[k:-k]


def build_centerline(log: np.ndarray, max_offset: float = MAX_OFFSET_M) -> np.ndarray:
    x, y, yaw, left, right = log[:, 0], log[:, 1], log[:, 2], log[:, 3], log[:, 4]
    offset = np.clip((left - right) / 2, -max_offset, max_offset)       # + means the middle is to the left
    cx, cy = x - offset * np.sin(yaw), y + offset * np.cos(yaw)
    half = (left + right) / 2
    raw = np.column_stack([cx, cy])
    pts = resample(raw, SPACING_M)
    # widths at the resampled points, from the nearest logged sample
    nearest = np.argmin(((pts[:, None, :] - raw[None, ::5, :]) ** 2).sum(-1), axis=1) * 5
    w = np.minimum(half[nearest], 3.0)
    k = int(SMOOTH_M / SPACING_M)
    out = smooth_closed(np.column_stack([pts, w, w]), k)
    return resample_with_widths(out)


def splice_crashes(log: np.ndarray, back: int = 400) -> np.ndarray:
    """The drive log without the stretches the car drove twice: after each crash the simulator puts the
    car back, so cut from the last sample before the crash nearest to where it was put back."""
    keep = np.ones(len(log), bool)
    for i in np.nonzero(np.diff(log[:, 6]) > 0)[0] + 1:
        lo = max(0, i - back)
        d = np.hypot(log[lo:i, 0] - log[i, 0], log[lo:i, 1] - log[i, 1])
        keep[lo + int(np.argmin(d)) + 1:i] = False
    return log[keep]


class WallDistance:
    """Distance to the nearest LIDAR hit on a 5 cm grid (hits seen at least twice, to drop noise)."""

    CELL = 0.05

    def __init__(self, hits: np.ndarray, margin: float = 1.0):
        self.lo = hits.min(0) - margin
        cells, counts = np.unique(np.floor((hits - self.lo) / self.CELL).astype(int), axis=0, return_counts=True)
        occ = (cells[counts >= 2] + 0.5) * self.CELL + self.lo
        shape = np.ceil((hits.max(0) + margin - self.lo) / self.CELL).astype(int) + 1
        gx, gy = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
        centres = np.column_stack([gx.ravel(), gy.ravel()]) * self.CELL + self.lo + self.CELL / 2
        dist = np.empty(len(centres), np.float32)
        for a in range(0, len(centres), 4000):        # nearest hit, in chunks to bound memory
            c = centres[a:a + 4000]
            best = np.full(len(c), np.inf, np.float32)
            for b in range(0, len(occ), 4000):
                o = occ[b:b + 4000]
                d2 = ((c[:, None, :] - o[None, :, :]) ** 2).sum(-1).min(1)
                best = np.minimum(best, d2)
            dist[a:a + 4000] = np.sqrt(best)
        self.dist = dist.reshape(shape)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        ij = np.floor((np.asarray(pts) - self.lo) / self.CELL).astype(int)
        ij = np.clip(ij, 0, np.array(self.dist.shape) - 1)
        return self.dist[ij[..., 0], ij[..., 1]]


def normals(pts: np.ndarray) -> np.ndarray:
    d = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    d /= np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9
    return np.column_stack([-d[:, 1], d[:, 0]])         # to the left of the driving direction


def centre_by_walls(path: np.ndarray, walls: WallDistance, iters: int = 80, step: float = 0.05,
                    max_shift: float = 1.0) -> np.ndarray:
    """Slides each point of a closed path sideways, a little at a time, to where the walls are furthest
    away (the middle of the track), with smoothing in between so the line stays smooth."""
    pts = resample(np.vstack([path, path[:1]]), SPACING_M)
    start = pts.copy()
    offsets = np.linspace(-step, step, 5)
    k = int(SMOOTH_M / SPACING_M)
    for _ in range(iters):
        n = normals(pts)
        cand = pts[:, None, :] + offsets[None, :, None] * n[:, None, :]
        best = offsets[np.argmax(walls(cand), axis=1)]
        pts = pts + best[:, None] * n
        pts = smooth_closed(pts, k // 2)
        shift = pts - start                             # keep it within max_shift of the driven path
        far = np.hypot(shift[:, 0], shift[:, 1])
        pts = np.where((far > max_shift)[:, None], start + shift * (max_shift / np.maximum(far, 1e-9))[:, None], pts)
    pts = smooth_closed(pts, k)
    return resample(np.vstack([pts, pts[:1]]), SPACING_M)[:-1]


def side_widths(pts: np.ndarray, walls: WallDistance, reach: float = 3.0) -> np.ndarray:
    """(right, left) distance to the wall along the normal from each point."""
    n = normals(pts)
    steps = np.arange(0.0, reach, 0.025)
    out = []
    for sign in (-1.0, 1.0):
        ray = pts[:, None, :] + sign * steps[None, :, None] * n[:, None, :]
        hit = walls(ray) < 0.06
        first = np.where(hit.any(1), hit.argmax(1), len(steps) - 1)
        out.append(steps[first])
    return np.column_stack(out)


def build_centerline_from_map(log: np.ndarray, scans: np.ndarray) -> np.ndarray:
    path = splice_crashes(log)[:, :2]
    walls = WallDistance(scans)
    pts = centre_by_walls(path, walls)
    return np.column_stack([pts, side_widths(pts, walls)])


def resample_with_widths(a: np.ndarray) -> np.ndarray:
    seg = np.hypot(*np.diff(a[:, :2], axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1], SPACING_M)
    return np.column_stack([np.interp(t, s, a[:, j]) for j in range(a.shape[1])])


def plot_map(path: str, log: np.ndarray, scans: np.ndarray, name: str) -> None:
    """LIDAR hits and the driven path, to check the map and the beam direction."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(scans[:, 0], scans[:, 1], s=0.3, c='k', alpha=0.3, label='LIDAR hits')
    ax.plot(log[:, 0], log[:, 1], color='tab:orange', lw=0.8, label='driven')
    crash = np.nonzero(np.diff(log[:, 6]) > 0)[0] + 1
    if len(crash):
        ax.plot(log[crash, 0], log[crash, 1], 'rx', ms=6, label='after crash (respawn)')
    ax.plot(log[0, 0], log[0, 1], 'go', label='spawn')
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.legend(loc='best')
    ax.set_title(f'{name}: LIDAR map')
    fig.savefig(path, dpi=110, bbox_inches='tight')


def plot(path: str, log: np.ndarray, centre: np.ndarray, name: str, scans: np.ndarray | None = None) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x, y = centre[:, 0], centre[:, 1]
    seg = np.diff(centre[:, :2], axis=0, append=centre[:1, :2])
    nx, ny = -seg[:, 1], seg[:, 0]
    nrm = np.hypot(nx, ny) + 1e-9
    nx, ny = nx / nrm, ny / nrm
    fig, ax = plt.subplots(figsize=(10, 10))
    if scans is not None:
        ax.scatter(scans[:, 0], scans[:, 1], s=0.2, c='k', alpha=0.25, label='walls (LIDAR hits)')
    else:
        ax.plot(x + nx * centre[:, 3], y + ny * centre[:, 3], 'k-', lw=0.6, label='walls (estimated)')
        ax.plot(x - nx * centre[:, 2], y - ny * centre[:, 2], 'k-', lw=0.6)
    ax.plot(log[:, 0], log[:, 1], color='tab:orange', lw=0.8, label='driven')
    ax.plot(x, y, color='tab:blue', lw=1.2, label='centre line')
    for s_mark in range(0, int(len(centre) * SPACING_M), 10):
        i = int(s_mark / SPACING_M)
        ax.annotate(f'{s_mark}', (x[i], y[i]), fontsize=7, color='tab:blue')
    ax.plot(x[0], y[0], 'go', label='s = 0 (spawn)')
    ax.annotate('', xy=(x[20], y[20]), xytext=(x[0], y[0]), arrowprops=dict(arrowstyle='->', color='g'))
    crash = np.nonzero(np.diff(log[:, 6]) > 0)[0] + 1
    if len(crash):
        ax.plot(log[crash, 0], log[crash, 1], 'rx', ms=8, label='crash')
    ax.set_aspect('equal')
    ax.legend(loc='best')
    ax.set_title(f'{name}: {len(centre) * SPACING_M:.1f} m (numbers: metres along the line)')
    fig.savefig(path, dpi=110, bbox_inches='tight')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=4567)
    ap.add_argument('--name', required=True, help='track name, e.g. cdc_tf_2025')
    ap.add_argument('--speed', type=float, default=1.0, help='m/s on the straights')
    ap.add_argument('--gain', type=float, default=1.0, help='steering per radian of gap angle')
    ap.add_argument('--flip-lidar', action='store_true', help='if beam 0 is on the left, not the right')
    ap.add_argument('--max-s', type=float, default=600.0)
    ap.add_argument('--min-lap-m', type=float, default=20.0)
    ap.add_argument('--out-dir', default=TRACKS_DIR)
    ap.add_argument('--max-offset', type=float, default=MAX_OFFSET_M,
                    help='the most the driven path is moved sideways towards the middle between the walls; '
                         '0 uses the driven path as it is (best with a --route that already runs down the middle)')
    ap.add_argument('--centre', default='map', choices=['map', 'sides'],
                    help='map (default): cut out the stretches driven twice after crashes, then slide the path '
                         'to the middle of the track on a map of the walls built from all the LIDAR hits. '
                         'sides: the older way, shifting each sample by its nearest left and right walls '
                         '(see --max-offset)')
    ap.add_argument('--from-log', action='store_true',
                    help='no driving: rebuild the centre line from the saved <name>_driven.csv and _scans.npy')
    ap.add_argument('--route', default=None,
                    help='CSV of waypoints x_m,y_m to follow from the spawn before the gap driver takes over')
    args = ap.parse_args()

    out = os.path.join(args.out_dir, args.name)
    os.makedirs(out, exist_ok=True)
    if args.from_log:
        log = np.loadtxt(os.path.join(out, f'{args.name}_driven.csv'), delimiter=',', ndmin=2)
        scans = np.load(os.path.join(out, f'{args.name}_scans.npy'))
        closed = True
    else:
        env = AutoDriveEnv(port=args.port, track_name='none', max_steps=10 ** 9, throttle_range=(0.0, 1.0),
                           crash_ends_episode=False)
        print(f'waiting for the simulator on port {args.port}', flush=True)
        env.bridge.wait_connected(env.CONNECT_TIMEOUT_S)
        route = np.loadtxt(args.route, delimiter=',', comments='#', ndmin=2)[:, :2] if args.route else None
        log, scans, closed = drive_lap(env, args.speed, args.gain, args.flip_lidar, args.max_s, args.min_lap_m,
                                       route)
        env.bridge.set_command(0.0, 0.0, reset=True)
        np.savetxt(os.path.join(out, f'{args.name}_driven.csv'), log, delimiter=',', fmt='%.4f',
                   header='x_m,y_m,yaw_rad,left_wall_m,right_wall_m,speed_mps,crashes,sim_lap_count')
        np.save(os.path.join(out, f'{args.name}_scans.npy'), scans)
        plot_map(os.path.join(out, f'{args.name}_map.png'), log, scans, args.name)
    if not closed:
        print('no closed lap: wrote only the driven log', flush=True)
        return 1
    centre = (build_centerline_from_map(log, scans) if args.centre == 'map'
              else build_centerline(log, args.max_offset))
    gap = math.hypot(*(centre[-1, :2] - centre[0, :2]))
    np.savetxt(os.path.join(out, f'{args.name}_centerline.csv'), centre, delimiter=',', fmt='%.4f',
               header='x_m,y_m,w_tr_right_m,w_tr_left_m')
    plot(os.path.join(out, f'{args.name}_centerline.png'), log, centre, args.name, scans)
    print(f'centre line: {len(centre)} points, {len(centre) * SPACING_M:.1f} m, end to start {gap:.2f} m, '
          f'half width {centre[:, 2].min():.2f}..{centre[:, 2].max():.2f} m', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
