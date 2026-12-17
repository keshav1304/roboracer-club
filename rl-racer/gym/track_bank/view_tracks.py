"""Watch a policy drive several concave entries at once, live, in a grid (OpenCV window), under the same conditions
as ../train_v2/evaluate_bank.py (nominal physics, twin model, fixed start, seed 7), so crashes there replay here.

  python3 track_bank/view_tracks.py policies/rl_policy_run11_s0_ema.npz concave_0073_r concave_0128_m concave_0062
  python3 track_bank/view_tracks.py POLICY.npz NAMES... --speed 0.5 --video out.mp4      # half speed, also record it

Entry names are as ../train_v2/evaluate_bank.py prints them: concave_NNNN or hairpin_NNNN, plus _m (mirrored) and/or
_r (reversed).
Trail colour is speed (blue slow, red fast), the grey line is the teacher's line, the box is the car.
A red ring and the reason mark a crash. Space pauses, q quits.
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'env_v2'), HERE]
import bank as B                              # noqa: E402
import contract as C                          # noqa: E402
import vehicle as V                           # noqa: E402
from race_env_v2 import make_env              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('policy')
ap.add_argument('entries', nargs='+')
ap.add_argument('--laps', type=int, default=3)
ap.add_argument('--speed', type=float, default=1.0, help='playback rate, 1 = real time')
ap.add_argument('--cols', type=int, default=3)
ap.add_argument('--video', default='')
ap.add_argument('--headless', action='store_true')
a = ap.parse_args()

P = dict(np.load(a.policy))


def act(o):
    h = np.tanh(P['w1'] @ o + P['b1'])
    h = np.tanh(P['w2'] @ h + P['b2'])
    return np.clip(P['w3'] @ h + P['b3'], -1, 1).astype(np.float32)


def parse(name):
    return B.parse_name(name)


def colour(v):
    c = cv2.applyColorMap(np.uint8([[min(255, max(0, v / 8 * 255))]]), cv2.COLORMAP_TURBO)[0, 0]
    return tuple(int(x) for x in c)


PW, PH, HUD = 520, 440, 50
runs = []
for name in a.entries:
    env = make_env(bank=[parse(name)], randomize=False, random_start=False, seed=7, model=V.MODEL_TWIN, **C.obs_spec(P))
    obs, _ = env.reset()
    tr = env.track
    occ = np.asarray(tr.gym_track.occupancy_map)
    free_rc = np.argwhere(occ > 128)
    lo = np.array([tr.ox + free_rc[:, 1].min() * tr.res, tr.oy + free_rc[:, 0].min() * tr.res]) - 0.3
    hi = np.array([tr.ox + free_rc[:, 1].max() * tr.res, tr.oy + free_rc[:, 0].max() * tr.res]) + 0.3
    scale = min((PW - 20) / (hi[0] - lo[0]), (PH - HUD - 20) / (hi[1] - lo[1]))
    off = np.array([(PW - (hi[0] - lo[0]) * scale) / 2, (PH - HUD - (hi[1] - lo[1]) * scale) / 2])

    def px(p, lo=lo, scale=scale, off=off):
        p = np.atleast_2d(p)
        return np.stack([off[0] + (p[:, 0] - lo[0]) * scale, PH - off[1] - (p[:, 1] - lo[1]) * scale], 1).astype(np.int32)

    yy, xx = np.mgrid[0:PH, 0:PW]
    wx, wy = lo[0] + (xx - off[0]) / scale, lo[1] + (PH - off[1] - yy) / scale
    col, row = ((wx - tr.ox) / tr.res).astype(int), ((wy - tr.oy) / tr.res).astype(int)
    inside = (row >= 0) & (row < occ.shape[0]) & (col >= 0) & (col < occ.shape[1])
    free = np.zeros((PH, PW), bool)
    free[inside] = occ[row[inside], col[inside]] > 128
    img = np.full((PH, PW, 3), 215, np.uint8)
    img[free] = 255
    img[cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = 0
    img[:HUD] = 255
    cv2.polylines(img, [px(tr.teacher.xy)], True, (170, 170, 170), 1, cv2.LINE_AA)
    runs.append(dict(name=name, env=env, obs=obs, px=px, img=img, last=None, info=None, done=False, t=0.0))


def car_box(r):
    c = r['env'].car
    cs, sn = math.cos(c.yaw), math.sin(c.yaw)
    pts = [(c.x + cs * dx - sn * dy, c.y + sn * dx + cs * dy)
           for dx, dy in ((C.CAR_LENGTH / 2, C.CAR_WIDTH / 2), (C.CAR_LENGTH / 2, -C.CAR_WIDTH / 2),
                          (-C.CAR_LENGTH / 2, -C.CAR_WIDTH / 2), (-C.CAR_LENGTH / 2, C.CAR_WIDTH / 2))]
    return r['px'](np.array(pts))


rows = math.ceil(len(runs) / a.cols)
writer = None
if a.video:
    writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*'mp4v'), 20, (a.cols * PW, rows * PH))
dt = C.DT_CONTROL
t0, k, paused, hold = time.time(), 0, False, 0
while hold < 60:                                  # keep the last frame up for 3 s once every run has ended
    if not paused:
        for r in runs:
            if r['done']:
                continue
            r['obs'], _, term, trunc, info = r['env'].step(act(r['obs']))
            r['info'], r['t'] = info, r['t'] + dt
            c = r['env'].car
            p = tuple(r['px']((c.x, c.y))[0])
            if r['last'] is not None:
                cv2.line(r['img'], r['last'], p, colour(c.speed), 3, cv2.LINE_AA)
            r['last'] = p
            r['done'] = term or trunc or info['laps'] >= a.laps
        k += 1
        hold += all(r['done'] for r in runs)
    grid = np.full((rows * PH, a.cols * PW, 3), 255, np.uint8)
    for j, r in enumerate(runs):
        img, info, c = r['img'].copy(), r['info'], r['env'].car
        cv2.fillPoly(img, [car_box(r)], (40, 40, 220))
        if info['crash']:
            why = 'wall' if info['wall'] else 'slide' if info['slide'] else 'spin' if info['spin'] else 'stall'
            status, sc = f'CRASH ({why})', (0, 0, 220)
            cv2.circle(img, tuple(r['px']((c.x, c.y))[0]), 18, (0, 0, 220), 3)
        elif r['done']:
            status, sc = f'{info["laps"]} laps clean', (0, 140, 0)
        else:
            status, sc = f'lap {info["laps"] + 1}', (60, 60, 60)
        cv2.putText(img, r['name'], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f'{status}   {info["progress_m"]:.1f} m   {c.speed:.1f} m/s   {r["t"]:.1f} s',
                    (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sc, 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (PW - 1, PH - 1), (200, 200, 200), 1)
        y, x = (j // a.cols) * PH, (j % a.cols) * PW
        grid[y:y + PH, x:x + PW] = img
    if writer:
        writer.write(grid)
    if not a.headless:
        cv2.imshow('concave tracks', grid)
        key = cv2.waitKey(max(1, int(1000 * (t0 + k * dt / a.speed - time.time())))) & 0xFF
        if key == ord('q'):
            break
        if key == ord(' '):
            paused = not paused
if writer:
    writer.release()
for r in runs:
    i = r['info']
    print(f'{r["name"]:20s} {"crash " + ("wall" if i["wall"] else "slide") if i["crash"] else "clean":12s} '
          f'{i["progress_m"]:6.1f} m  {i["laps"]} laps')
