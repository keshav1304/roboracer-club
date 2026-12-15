"""Track generator that wraps a k-nearest-neighbours concave hull around random points. Our own file; Rubi's
generator (env_v2/tracks.py) wraps a convex hull instead and pushes the edge midpoints in and out.

Follows the idea in https://www.statox.fr/posts/2021/10/race_generator/ (the article gives no numbers, so every
threshold below is ours):

  1. scatter random points and push apart any that are too close
  2. concave hull: gift wrapping where each step may only pick among the k nearest unused points
     (Moreira and Santos, 2007). A small k hugs the points and gives deep notches, a large k gives a convex blob
  3. clean up: drop vertices whose angle is absurdly sharp, and require that the outline never crosses itself
  4. minimal smoothing: a Catmull-Rom spline through the vertices, then one light moving average
  5. reject tracks whose corners are tighter than the car can follow or whose walls would touch

  python concave_tracks.py --preview 24      # stats and a picture of the first 24 tracks
  python concave_tracks.py --build 100       # write 100 tracks in the gym's file format
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from hard_tracks import _catmull_rom_closed, curvature, resample, smooth, write_track

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('CONCAVE_TRACK_CACHE', os.path.join(HERE, 'concave_tracks_cache'))

MIN_VERTICES = 7
MIN_ANGLE = 40.0            # degrees; a vertex sharper than this is dropped
MIN_RADIUS = 0.45           # m; tightest centre-line corner kept after smoothing (Rubi's limit; ICRA's hairpin is 0.49 m)

# the car, copied from Rubi's env_v2/contract.py. Equal front and rear overhangs are our assumption
WHEELBASE, CAR_LENGTH, CAR_WIDTH, MAX_STEER = 0.33, 0.58, 0.31, np.radians(30.0)
FRONT = WHEELBASE + 0.5 * (CAR_LENGTH - WHEELBASE)          # rear axle to front bumper
R_CAR = WHEELBASE / np.tan(MAX_STEER)                       # tightest circle the rear axle can drive, ~0.57 m
SIDE_MARGIN = 0.15          # m of free space between the car and each wall at the tightest corner
WIDTH_TOP = (1.8, 2.6)      # m; the widest each track gets, picked per track
WIDTH_KNOTS = (4.0, 10.0)   # m between the random width control points around the lap
WIDTH_BLEND = 3.0           # m over which the width is smoothed between control points


def min_width(radius, margin=SIDE_MARGIN):
    """Narrowest track the car fits round a corner of this centre-line radius. The car drives a circle around
    the corner's centre at the corner radius, or wider if the car cannot turn that tight. Its body sweeps from
    the inner side at the rear axle out to the outer front corner, and that band plus a margin each side must fit."""
    R = max(radius, R_CAR)
    outer = np.hypot(R + CAR_WIDTH / 2, FRONT)
    inner = R - CAR_WIDTH / 2
    return 2 * (max(outer - radius, radius - inner) + margin)


def width_profile(rng, n, floor):
    """Width at each of n points (0.1 m apart) round the loop. Random control points every 4 to 10 m are
    joined and smoothed, then stretched so every track runs all the way from `floor` to its own top width."""
    L = n * 0.1
    gaps = rng.uniform(*WIDTH_KNOTS, size=int(L / WIDTH_KNOTS[0]) + 2)
    knots = np.cumsum(gaps)
    knots = knots[knots < L - WIDTH_KNOTS[0] / 2]
    if len(knots) < 3:
        knots = np.linspace(0, L, 4)[:-1]
    vals = rng.uniform(0, 1, len(knots))
    s = np.arange(n) * 0.1
    u = np.interp(s, np.concatenate([knots - L, knots, knots + L]), np.tile(vals, 3))   # wraps round the loop
    ramp = np.hanning(int(WIDTH_BLEND / 0.1) + 1)
    ramp /= ramp.sum()
    pad = len(ramp)
    u = np.convolve(np.concatenate([u[-pad:], u, u[:pad]]), ramp, 'same')[pad:-pad]
    u = (u - u.min()) / max(u.max() - u.min(), 1e-9)
    top = max(floor + 0.3, rng.uniform(*WIDTH_TOP))
    return floor + (top - floor) * u


# ---- geometry --------------------------------------------------------------------------------------
def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, p3, p4):
    """True if the segments p1p2 and p3p4 cross each other (touching at an end does not count)."""
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def is_simple(P):
    """True if the closed polygon P has no two edges crossing."""
    n = len(P)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue                                                  # these two edges share a vertex
            if _segments_cross(P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]):
                return False
    return True


def interior_angles(P):
    """Angle in degrees at every vertex between the edge to the previous and the edge to the next vertex."""
    a, b = np.roll(P, 1, 0) - P, np.roll(P, -1, 0) - P
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ---- 1. points -------------------------------------------------------------------------------------
def scatter(rng, n, aspect):
    pts = rng.uniform(0, 1, (n, 2)) * np.array([1.0, aspect])
    dmin = 0.55 * np.sqrt(aspect / n)
    for _ in range(60):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                d = pts[j] - pts[i]
                r = np.hypot(*d)
                if r < dmin:
                    if r < 1e-9:
                        d = rng.normal(size=2)
                        r = np.hypot(*d)
                    push = 0.5 * (dmin - r) * d / r
                    pts[i] -= push
                    pts[j] += push
                    moved = True
        if not moved:
            break
    return pts


# ---- 2. concave hull -------------------------------------------------------------------------------
def concave_hull(pts, k):
    """Indices of the hull, counter-clockwise, or None if this k cannot close a loop."""
    n = len(pts)
    k = min(max(k, 3), n - 1)
    first = int(np.argmin(pts[:, 1]))
    while True:
        hull, cur, heading = [first], first, 0.0
        avail = set(range(n)) - {first}
        step, dead = 2, False
        while True:
            if step == 5:
                avail.add(first)                                          # allow closing the loop
            if not avail:
                dead = True
                break
            near = sorted(avail, key=lambda j: np.hypot(*(pts[j] - pts[cur])))[:k]
            # counter-clockwise wrap: the candidate that turns most to the right comes first
            turn = {j: (np.arctan2(*(pts[j] - pts[cur])[::-1]) - heading + np.pi) % (2 * np.pi) - np.pi for j in near}
            pick = None
            for j in sorted(near, key=turn.get):
                # the new edge must not cross any earlier edge (the last one shares cur, the first shares `first`)
                last = len(hull) - 1
                ok = True
                for e in range(last - 1):
                    if j == first and e == 0:
                        continue
                    if _segments_cross(pts[cur], pts[j], pts[hull[e]], pts[hull[e + 1]]):
                        ok = False
                        break
                if ok:
                    pick = j
                    break
            if pick is None:
                dead = True
                break
            heading = np.arctan2(*(pts[pick] - pts[cur])[::-1])
            if pick == first:
                return hull
            hull.append(pick)
            avail.discard(pick)
            cur = pick
            step += 1
        if dead:
            if k >= n - 1:
                return None
            k += 1


# ---- 3. clean up -----------------------------------------------------------------------------------
def remove_sharp(P, min_angle=MIN_ANGLE, min_vertices=MIN_VERTICES):
    """Drop the sharpest vertices until none is below min_angle, keeping the outline free of crossings."""
    P = np.array(P)
    removed = 0
    while True:
        ang = interior_angles(P)
        if ang.min() >= min_angle:
            return P, removed
        for i in np.argsort(ang):
            if ang[i] >= min_angle:
                return P, removed
            Q = np.delete(P, i, 0)
            if len(Q) >= min_vertices and is_simple(Q):
                P, removed = Q, removed + 1
                break
        else:
            return None, removed


# ---- 4 and 5. smooth, check ------------------------------------------------------------------------
def smooth_tight(xy, min_radius=MIN_RADIUS, max_passes=12, reach=1.5):
    """Round off only the corners tighter than min_radius, leaving the rest of the shape alone. Each pass
    blends a moving average in within `reach` metres of every too-tight point, fading out at the edges."""
    ramp = np.hanning(2 * int(reach / 0.1) + 1)
    for passes in range(max_passes + 1):
        k = np.abs(curvature(xy))
        if k.max() <= 1 / min_radius:
            return xy, passes
        if passes == max_passes:
            return None, passes
        tight = (k > 1 / min_radius).astype(float)
        pad = len(ramp) // 2
        wgt = np.convolve(np.concatenate([tight[-pad:], tight, tight[:pad]]), ramp, 'same')[pad:-pad]
        wgt = np.clip(wgt, 0, 1)[:, None]
        xy = resample(xy + wgt * (smooth(xy, 9) - xy), 0.1)


def generate_concave(rng, stats=None, max_tries=400):
    """One random track: (xy every 0.1 m, width, info) or None. `stats` counts why attempts were rejected."""
    stats = stats if stats is not None else Counter()
    for _ in range(max_tries):
        n = int(rng.integers(14, 31))
        aspect = rng.uniform(0.35, 1.0)
        k = int(rng.integers(3, 7))
        pts = scatter(rng, n, aspect)
        idx = concave_hull(pts, k)
        if idx is None or len(idx) < MIN_VERTICES:
            stats['hull too small'] += 1
            continue
        P, removed = remove_sharp(pts[idx])
        if P is None:
            stats['no clean outline'] += 1
            continue
        xy = _catmull_rom_closed(P, 20)
        length = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T).sum()
        xy = xy * (rng.uniform(32.0, 70.0) / length)
        xy = resample(smooth(resample(xy, 0.1), 5), 0.1)
        xy, passes = smooth_tight(xy)
        if xy is None:
            stats['corner too tight'] += 1
            continue
        if len(xy) < 250:
            stats['too short'] += 1
            continue
        kmax = np.abs(curvature(xy)).max()
        # width: the tightest corner sets a floor for the whole track, and the width wanders between that
        # floor and a random top width around the lap
        w_min = min_width(1 / kmax)
        w = width_profile(rng, len(xy), w_min)
        idx3 = np.arange(0, len(xy), 3)
        d = np.linalg.norm(xy[idx3, None, :] - xy[None, idx3, :], axis=2)
        sep = np.abs(idx3[:, None] - idx3[None, :])
        sep = np.minimum(sep, len(xy) - sep) * 0.1
        if np.any((sep > 4.0) & (d < 0.5 * (w[idx3, None] + w[None, idx3]) + 0.4)):
            stats['walls touch'] += 1
            continue
        stats['accepted'] += 1
        return xy, w, dict(k=k, points=n, hull=len(idx), dropped=removed, radius=1 / kmax, length=len(xy) * 0.1,
                           passes=passes, w_min=w_min)
    return None


# ---- tracks on disk --------------------------------------------------------------------------------
def concave_name(i):
    return f'concave_{i:04d}'


def build_concave(i, stats=None):
    rng = np.random.default_rng(15485863 * (i + 1) + 7)
    res = None
    while res is None:
        res = generate_concave(rng, stats)
    return res


def ensure_concave(i):
    name = concave_name(i)
    folder = os.path.join(CACHE, name)
    if not os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        xy, w, _ = build_concave(i)
        write_track(folder, name, xy, w / 2, w / 2)
    return folder


def preview_png(tracks, path, cols=6, cell=300):
    rows = -(-len(tracks) // cols)
    img = Image.new('RGB', (cols * cell, rows * cell), (24, 24, 28))
    drw = ImageDraw.Draw(img)
    for n, (i, (xy, w, info)) in enumerate(tracks):
        ox, oy = (n % cols) * cell, (n // cols) * cell
        lo, hi = xy.min(0), xy.max(0)
        sc = (cell - 40) / max((hi - lo).max(), 1e-6)
        pix = [(ox + 20 + (x - lo[0]) * sc, oy + cell - 20 - (y - lo[1]) * sc) for x, y in xy]
        for (x, y), wi in zip(pix[::2], w[::2]):                          # the tube, drawn at each point's own width
            r = max(1.0, 0.5 * wi * sc)
            drw.ellipse([x - r, y - r, x + r, y + r], fill=(90, 110, 160))
        drw.line(pix + pix[:1], fill=(230, 230, 235), width=1)
        drw.text((ox + 8, oy + 6), f'{i}  r={info["radius"]:.2f}m  w {w.min():.2f}-{w.max():.2f}m (floor {info["w_min"]:.2f})',
                 fill=(200, 200, 205))
    img.save(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', type=int, metavar='N')
    ap.add_argument('--preview', type=int, metavar='N')
    ap.add_argument('--png', default=os.path.join(HERE, 'concave_preview.png'))
    a = ap.parse_args()
    if a.build:
        for i in range(a.build):
            ensure_concave(i)
        print(f'{a.build} tracks in {CACHE}')
    if a.preview:
        stats, tracks = Counter(), []
        for i in range(a.preview):
            tracks.append((i, build_concave(i, stats)))
        print('attempts:', dict(stats), f'-> {stats["accepted"] / sum(stats.values()):.1%} accepted')
        r = np.array([t[1][2]['radius'] for t in tracks])
        L = np.array([t[1][2]['length'] for t in tracks])
        print(f'tightest radius: min {r.min():.2f}  median {np.median(r):.2f}  max {r.max():.2f} m;  length {L.min():.0f} to {L.max():.0f} m')
        fl = np.array([t[1][2]['w_min'] for t in tracks])
        wn = np.array([t[1][1].min() for t in tracks])
        wx = np.array([t[1][1].max() for t in tracks])
        print(f'width floor {fl.min():.2f} to {fl.max():.2f} m;  narrowest point {wn.min():.2f} to {wn.max():.2f} m;  widest point {wx.min():.2f} to {wx.max():.2f} m')
        preview_png(tracks, a.png)
        print('picture:', a.png)
