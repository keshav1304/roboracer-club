"""Track generator for switchbacks: tight hairpins in alternating directions, back to back (run14).

CDC-TF 2025 asks for a hairpin round the tip of a thin barrier and, a metre later, a hairpin the other way into a
narrow channel; every hairpin in the bank (hairpin_tracks.py) is a single one. Each track here is a concave base loop
(as hairpin_tracks.py builds it) with a zigzag tongue spliced into a nearly straight stretch:

         ╭─╮   ╭─╮            a quarter turn out of the base (radius R_JOIN), an outer leg (OUTER long),
         │ │   │ │            a hairpin turning one way (radius R_PIN), a short middle leg (MIDDLE), a hairpin
         │ │ ╭─╯ │            turning the other way, the other middle leg, a third hairpin like the first, the
         │ │ │   │            other outer leg, and a quarter turn back into the base. Neighbouring legs are
  base ──╯ ╰─╯   ╰── base     2 R_PIN apart, so the walls between them are thin (WALL_GAP at the narrowest).

So every track has two S pairs of opposite hairpins. The middle legs can be short (the hairpins almost touch, as on
CDC-TF 2025) or long. Styled walls (wall_styles.py) often cut the thin walls to lines with blunt tips, and bays
(wall_styles.bay) can open straight on past a hairpin, which together make CDC-TF 2025's pocket.

  python switchback_tracks.py --preview 24      # stats and a picture of the first 24 tracks
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np

from concave_tracks import min_width, preview_png, width_profile
from hairpin_tracks import (BASE_STRAIGHT_R, JOIN_BLEND, LINE_MARGIN, LINE_R_MIN, R_CAR, R_JOIN, WALL_GAP, _base,
                            _resample_flag)
from hard_tracks import curvature, resample, smooth, write_track

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('SWITCHBACK_TRACK_CACHE', os.path.join(HERE, 'switchback_tracks_cache'))

R_PIN = (0.65, 1.0)         # m; hairpin centre-line radii, one per hairpin (narrower would leave no lane, hairpin_tracks)
OUTER = (3.0, 8.0)          # m; the outer legs, from the quarter turns up to the first and third hairpins
MIDDLE = (0.4, 4.0)         # m; the middle legs, between the hairpins (CDC-TF 2025's is about 1 m)


def zigzag(R, r1, ls, lm, side, ds=0.02):
    """The tongue's centre line in a local frame: x along the base's heading, y to its left. Starts at
    (-(r1 + sum R), 0) heading +x and ends at (r1 + sum R, 0) heading +x; side +1 points the tongue left, -1 right."""
    def arc(cx, cy, r, a0, a1):
        n = max(2, int(abs(a1 - a0) * r / ds))
        a = np.linspace(a0, a1, n, endpoint=False)
        return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)

    def line(p, q):
        n = max(2, int(np.hypot(*(np.subtract(q, p))) / ds))
        return np.linspace(p, q, n, endpoint=False)

    R1, R2, R3 = R
    x1 = -(R1 + R2 + R3)
    x2, x3, x4 = x1 + 2 * R1, x1 + 2 * R1 + 2 * R2, x1 + 2 * (R1 + R2 + R3)
    h = r1 + ls                                                           # the top hairpins' centres
    b = h - lm                                                            # the bottom hairpin's centre
    pts = np.vstack([
        arc(x1 - r1, r1, r1, -np.pi / 2, 0.0),                            # quarter turn left, now heading +y
        line((x1, r1), (x1, h)),                                          # outer leg up
        arc(x1 + R1, h, R1, np.pi, 0.0),                                  # hairpin right, over the top
        line((x2, h), (x2, b)),                                           # middle leg down
        arc(x2 + R2, b, R2, np.pi, 2 * np.pi),                            # hairpin left, under the bottom
        line((x3, b), (x3, h)),                                           # middle leg up
        arc(x3 + R3, h, R3, np.pi, 0.0),                                  # hairpin right, over the top
        line((x4, h), (x4, r1)),                                          # outer leg down
        arc(x4 + r1, r1, r1, np.pi, 3 * np.pi / 2),                       # quarter turn left, heading +x again
    ])
    return pts * np.array([1.0, side])


def generate_switchback(rng, stats=None, max_tries=400):
    """One random track: (xy every 0.1 m, width, info) or None. `stats` counts why attempts were rejected."""
    stats = stats if stats is not None else Counter()
    for _ in range(max_tries):
        base = _base(rng, stats)
        if base is None:
            continue
        R = rng.uniform(*R_PIN, size=3)
        r1, ls = rng.uniform(*R_JOIN), rng.uniform(*OUTER)
        lm = min(rng.uniform(*MIDDLE), ls)
        half = r1 + R.sum()                                               # base length the tongue replaces, each side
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
        loc = zigzag(R, r1, ls, lm, side)
        tg = base[i0] + loc[:, :1] * t + loc[:, 1:] * left
        cut = int(round(half / 0.1))
        keep = np.arange(i0 + cut + 1, i0 - cut + n) % n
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
        # one width for the tongue, as hairpin_tracks.py: round the tightest hairpin, room for a line of
        # LINE_R_MIN through it, and WALL_GAP of wall left between neighbouring legs (2 R apart)
        w_hi = 2 * R.min() - WALL_GAP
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
        m = np.clip(np.convolve(np.r_[flag[-pad:], flag, flag[:pad]].astype(float), ramp, 'same')[pad:-pad], 0, 1)
        w = m * w_leg + (1 - m) * w
        idx3 = np.arange(0, len(xy), 3)
        d = np.linalg.norm(xy[idx3, None, :] - xy[None, idx3, :], axis=2)
        sep = np.abs(idx3[:, None] - idx3[None, :])
        sep = np.minimum(sep, len(xy) - sep) * 0.1
        if np.any((sep > 4.0) & (d < 0.5 * (w[idx3, None] + w[None, idx3]) + WALL_GAP - 1e-3)):
            stats['walls touch'] += 1
            continue
        stats['accepted'] += 1
        return xy, w, dict(radius=r_pin, outer=ls, middle=lm, join=r1, w_leg=w_leg, length=len(xy) * 0.1,
                           w_min=float(w.min()), tongue_share=float(flag.mean()))
    return None


# ---- tracks on disk --------------------------------------------------------------------------------
def switchback_name(i):
    return f'switchback_{i:04d}'


def build_switchback(i, stats=None):
    rng = np.random.default_rng(49979687 * (i + 1) + 13)
    res = None
    while res is None:
        res = generate_switchback(rng, stats)
    return res


def ensure_switchback(i):
    name = switchback_name(i)
    folder = os.path.join(CACHE, name)
    if not os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        xy, w, _ = build_switchback(i)
        write_track(folder, name, xy, w / 2, w / 2)
    return folder


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', type=int, metavar='N', default=24)
    ap.add_argument('--png', default=os.path.join(HERE, 'switchback_preview.png'))
    a = ap.parse_args()
    stats, tracks = Counter(), []
    for i in range(a.preview):
        tracks.append((i, build_switchback(i, stats)))
    print('attempts:', dict(stats), f'-> {stats["accepted"] / sum(stats.values()):.1%} accepted')
    info = [t[1][2] for t in tracks]
    for key, unit in (('radius', 'm'), ('outer', 'm'), ('middle', 'm'), ('w_leg', 'm'), ('length', 'm')):
        v = np.array([x[key] for x in info])
        print(f'{key:9s} min {v.min():.2f}  median {np.median(v):.2f}  max {v.max():.2f} {unit}')
    preview_png(tracks, a.png)
    print('picture:', a.png)
