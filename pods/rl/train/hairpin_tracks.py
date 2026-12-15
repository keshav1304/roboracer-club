"""Track generator for a long straight into a tight hairpin, the corner that beat our concave policy on ICRA.

Last run's model got round most concave hairpins but failed where a hairpin follows a fast stretch: ICRA asks the
teacher to brake from 7.8 to 2.1 m/s within 8 m, and only 2 of the 600 concave training entries ask that much.
Each track here is a concave track (concave_tracks.py) with one "tongue" spliced into a nearly straight stretch:

  base ──╮                 ╭── base         a quarter turn out of the base (radius R_JOIN),
         │  leg     leg    │                a straight leg (STRAIGHT long), a 180 degree hairpin (radius R_PIN),
         │   ↑       ↓     │                the leg back, and a quarter turn back into the base.
         │   │ wall  │     │                The two legs are separated by a thin wall (WALL_GAP), like the divider
         ╰───╯       ╰─────╯                ICRA's top hairpin wraps around.
                ╲___╱  ← hairpin

The tongue points out of the base loop, so it cannot cut through the rest of the track. Mirrored and reversed
variants (bank.py) give both turning directions and both approach legs.

  python hairpin_tracks.py --preview 24      # stats and a picture of the first 24 tracks
  python hairpin_tracks.py --build 100       # write 100 tracks in the gym's file format
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np

from concave_tracks import (MIN_VERTICES, R_CAR, concave_hull, min_width, preview_png, remove_sharp, scatter,
                            smooth_tight, width_profile)
from hard_tracks import _catmull_rom_closed, curvature, resample, smooth, write_track

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('HAIRPIN_TRACK_CACHE', os.path.join(HERE, 'hairpin_tracks_cache'))

BASE_LENGTH = (28.0, 55.0)  # m; the concave base loop before the tongue is added
STRAIGHT = (6.0, 12.0)      # m; each leg of the tongue, the run-up to the hairpin
R_PIN = (0.6, 1.0)          # m; hairpin centre-line radius (ICRA's tightest centre line is 0.52 m, the car's ~0.57)
R_JOIN = (1.0, 2.0)         # m; the quarter turns joining the tongue to the base
WALL_GAP = 0.3              # m; the thinnest wall allowed between two parts of the track (the divider between legs)
LINE_R_MIN = 0.75           # m; the radius the best line through the hairpin gets, at least ICRA's (0.73 to 0.75 m)
LINE_MARGIN = 0.35          # m from the wall to the line's centre, as the teacher keeps (env_v2/teacher.py MARGIN)
BASE_STRAIGHT_R = 4.0       # m; the base must curve no tighter than this where the tongue is spliced in
JOIN_BLEND = 2.0            # m over which the base width blends into the tongue width


def tongue(R, r1, ls, side, ds=0.02):
    """The tongue's centre line in a local frame: x along the base's heading, y to its left. Starts at
    (-(r1 + R), 0) heading +x and ends at (r1 + R, 0) heading +x; side +1 points the tongue left, -1 right."""
    def arc(cx, cy, r, a0, a1):
        n = max(2, int(abs(a1 - a0) * r / ds))
        a = np.linspace(a0, a1, n, endpoint=False)
        return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)

    def line(p, q):
        n = max(2, int(np.hypot(*(np.subtract(q, p))) / ds))
        return np.linspace(p, q, n, endpoint=False)

    h = r1 + ls                                                           # height of the hairpin's centre
    pts = np.vstack([
        arc(-(r1 + R), r1, r1, -np.pi / 2, 0.0),                          # quarter turn left, now heading +y
        line((-R, r1), (-R, h)),                                          # leg out
        arc(0.0, h, R, np.pi, 0.0),                                       # hairpin, turning right over the top
        line((R, h), (R, r1)),                                            # leg back
        arc(R + r1, r1, r1, np.pi, 3 * np.pi / 2),                        # quarter turn left, heading +x again
    ])
    return pts * np.array([1.0, side])


def _resample_flag(xy, flag, ds=0.1):
    """Closed polyline resampled every ds, carrying a 0/1 flag along (nearest point)."""
    q = np.vstack([xy, xy[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = np.arange(0, s[-1] - 1e-9, s[-1] / round(s[-1] / ds))
    f = np.append(flag, flag[0]).astype(float)
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1), np.interp(t, s, f) > 0.5


def _base(rng, stats):
    """A concave loop scaled to BASE_LENGTH and smoothed, as generate_concave builds it."""
    n = int(rng.integers(14, 31))
    pts = scatter(rng, n, rng.uniform(0.35, 1.0))
    idx = concave_hull(pts, int(rng.integers(3, 7)))
    if idx is None or len(idx) < MIN_VERTICES:
        stats['hull too small'] += 1
        return None
    P, _ = remove_sharp(pts[idx])
    if P is None:
        stats['no clean outline'] += 1
        return None
    xy = _catmull_rom_closed(P, 20)
    length = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T).sum()
    xy = resample(smooth(resample(xy * (rng.uniform(*BASE_LENGTH) / length), 0.1), 5), 0.1)
    xy, _ = smooth_tight(xy)
    if xy is None:
        stats['corner too tight'] += 1
    return xy


def generate_hairpin(rng, stats=None, max_tries=400):
    """One random track: (xy every 0.1 m, width, info) or None. `stats` counts why attempts were rejected."""
    stats = stats if stats is not None else Counter()
    for _ in range(max_tries):
        base = _base(rng, stats)
        if base is None:
            continue
        R, r1, ls = rng.uniform(*R_PIN), rng.uniform(*R_JOIN), rng.uniform(*STRAIGHT)
        half = r1 + R                                                     # base length the tongue replaces, each side
        n = len(base)
        k = np.abs(curvature(base))
        reach = int((half + 1.0) / 0.1)
        kwin = np.array([k[np.arange(i - reach, i + reach + 1) % n].max() for i in range(n)])
        ok = np.flatnonzero(kwin < 1 / BASE_STRAIGHT_R)
        if len(ok) == 0:
            stats['no straight to splice'] += 1
            continue
        i0 = int(rng.choice(ok))
        t = base[(i0 + 1) % n] - base[i0 - 1]
        t /= np.linalg.norm(t)
        left = np.array([-t[1], t[0]])
        area = 0.5 * np.sum(base[:, 0] * np.roll(base[:, 1], -1) - np.roll(base[:, 0], -1) * base[:, 1])
        side = -1 if area > 0 else 1                                      # counter-clockwise loop: outside is right
        loc = tongue(R, r1, ls, side)
        tg = base[i0] + loc[:, :1] * t + loc[:, 1:] * left
        # cut the base where the tongue replaces it and splice the tongue in
        cut = int(round(half / 0.1))
        keep = np.arange(i0 + cut + 1, i0 - cut + n) % n                  # from just after the exit round to the entry
        xy = np.vstack([base[keep], tg])
        flag = np.r_[np.zeros(len(keep)), np.ones(len(tg))]
        xy, flag = _resample_flag(xy, flag)
        xy = resample(smooth(xy, 3), 0.1)
        if len(flag) != len(xy):
            flag = np.interp(np.linspace(0, 1, len(xy)), np.linspace(0, 1, len(flag)), flag.astype(float)) > 0.5
        kk = np.abs(curvature(xy))
        r_pin = 1 / kk[flag].max()
        if r_pin < 0.5 * (R_PIN[0] + R_CAR) - 0.05:
            stats['hairpin too tight'] += 1
            continue
        # widths: the base wanders from its own floor as concave tracks do; the tongue is one width that fits
        # round the hairpin and still leaves WALL_GAP of wall between the legs (2 R apart, centre to centre).
        # It must also be wide enough for a line of LINE_R_MIN through the hairpin, roughly r_pin + w/2 - margin.
        # Narrower, the car must be under 2 m/s at the apex to steer tight enough (the envelope allows full lock
        # only below 2 m/s), and even the teacher crashed on 8 of the first 100 layouts at 72 % speed.
        w_hi = 2 * R - WALL_GAP
        w_lo = max(min_width(r_pin), 2 * (LINE_R_MIN - r_pin + LINE_MARGIN))
        if w_hi < w_lo:
            stats['hairpin too tight for its width'] += 1
            continue
        w_leg = rng.uniform(w_lo, w_hi)
        w_floor = min_width(1 / max(kk[~flag].max(), 1e-6))
        w = width_profile(rng, len(xy), w_floor)
        ramp = np.hanning(2 * int(JOIN_BLEND / 0.1) + 1)
        ramp /= ramp.max()
        pad = len(ramp) // 2
        m = np.convolve(np.r_[flag[-pad:], flag, flag[:pad]].astype(float), ramp, 'same')[pad:-pad]
        m = np.clip(m, 0, 1)
        w = m * w_leg + (1 - m) * w
        idx3 = np.arange(0, len(xy), 3)
        d = np.linalg.norm(xy[idx3, None, :] - xy[None, idx3, :], axis=2)
        sep = np.abs(idx3[:, None] - idx3[None, :])
        sep = np.minimum(sep, len(xy) - sep) * 0.1
        if np.any((sep > 4.0) & (d < 0.5 * (w[idx3, None] + w[None, idx3]) + WALL_GAP - 1e-3)):
            stats['walls touch'] += 1
            continue
        stats['accepted'] += 1
        return xy, w, dict(radius=r_pin, straight=ls, join=r1, w_leg=w_leg, length=len(xy) * 0.1,
                           w_min=float(w.min()), tongue_share=float(flag.mean()))
    return None


# ---- tracks on disk --------------------------------------------------------------------------------
def hairpin_name(i):
    return f'hairpin_{i:04d}'


def build_hairpin(i, stats=None):
    rng = np.random.default_rng(32452843 * (i + 1) + 11)
    res = None
    while res is None:
        res = generate_hairpin(rng, stats)
    return res


def ensure_hairpin(i):
    name = hairpin_name(i)
    folder = os.path.join(CACHE, name)
    if not os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        xy, w, _ = build_hairpin(i)
        write_track(folder, name, xy, w / 2, w / 2)
    return folder


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', type=int, metavar='N')
    ap.add_argument('--preview', type=int, metavar='N')
    ap.add_argument('--png', default=os.path.join(HERE, 'hairpin_preview.png'))
    a = ap.parse_args()
    if a.build:
        for i in range(a.build):
            ensure_hairpin(i)
        print(f'{a.build} tracks in {CACHE}')
    if a.preview:
        stats, tracks = Counter(), []
        for i in range(a.preview):
            tracks.append((i, build_hairpin(i, stats)))
        print('attempts:', dict(stats), f'-> {stats["accepted"] / sum(stats.values()):.1%} accepted')
        info = [t[1][2] for t in tracks]
        for key, unit in (('radius', 'm'), ('straight', 'm'), ('w_leg', 'm'), ('length', 'm')):
            v = np.array([x[key] for x in info])
            print(f'{key:9s} min {v.min():.2f}  median {np.median(v):.2f}  max {v.max():.2f} {unit}')
        preview_png(tracks, a.png)
        print('picture:', a.png)
