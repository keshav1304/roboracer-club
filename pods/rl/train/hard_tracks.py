"""Hard-track generator for Nathaniel's training runs (own copy; Rubi's env_v2/tracks.py is untouched).

Why. Rubi's 200 generated tracks never get a corner tighter than 0.66 m, and none has the ICRA shape: long
straights, then a hairpin. This file keeps Rubi's generator as the "standard" tracks (same seeds, so the same
200 shapes) and adds a few families of harder tracks, which should stay a small share of training:

    hairpin            a normal loop with 1 to 3 hairpin "fingers" (out and back, with a thin wall between)
    hairpin_straights  a long stadium-like loop with hairpins at the ends and on the straights
    serpentine         3 to 6 hairpins in a row, left right left right
    noisy              a loop with lots of random wiggle, so corners come at random

    python hard_tracks.py --build 200 40     # write 200 standard + 40 hard tracks into hard_tracks_cache/
    python hard_tracks.py --preview          # print stats of the hard tracks, no files written
Files use the gym's track format (same as Rubi's), so env_v2 can load the folders.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('HARD_TRACK_CACHE', os.path.join(HERE, 'hard_tracks_cache'))
RES = 0.05


# ---- copied from Rubi's env_v2/tracks.py (geometry helpers, standard generator, raster writer) ----------
def resample(p, h=0.1):
    q = np.vstack([p, p[:1]])
    sd = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = np.arange(0, sd[-1] - 1e-9, h)
    return np.stack([np.interp(t, sd, q[:, 0]), np.interp(t, sd, q[:, 1])], 1)


def smooth(p, k):
    if k <= 1:
        return p
    pad = np.vstack([p[-k:], p, p[:k]])
    return np.stack([np.convolve(pad[:, j], np.ones(k) / k, 'same')[k:-k] for j in (0, 1)], 1)


def tangents(p):
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    return t / np.maximum(1e-9, np.linalg.norm(t, axis=1, keepdims=True))


def curvature(p):
    a, m, z = np.roll(p, 2, 0), p, np.roll(p, -2, 0)
    cross = (m - a)[:, 0] * (z - a)[:, 1] - (m - a)[:, 1] * (z - a)[:, 0]
    den = np.linalg.norm(m - a, axis=1) * np.linalg.norm(z - m, axis=1) * np.linalg.norm(z - a, axis=1)
    return 2 * cross / np.maximum(den, 1e-9)                                  # signed, + = left turn


def _catmull_rom_closed(ctrl, n_per=40):
    out = []
    n = len(ctrl)
    for i in range(n):
        p0, p1, p2, p3 = ctrl[(i - 1) % n], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        for t in np.linspace(0, 1, n_per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


# ---- generated tracks ----------------------------------------------------------------------------
def _hull(pts):
    """Convex hull, counter-clockwise (monotone chain)."""
    p = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def generate_shape(rng: np.random.Generator):
    """A random closed centre line with AutoDRIVE-like proportions: 30 to 80 m long, 1.3 to 2.4 m wide,
    long straights, sweepers and hairpins down to ~0.6 m radius. Returns (xy every 0.1 m, widths) or None."""
    for _ in range(400):
        # random points -> convex hull -> push edge midpoints in and out (S-bends, hairpins, chicanes)
        n = int(rng.integers(8, 20))
        pts = rng.uniform(0, 1, (n, 2)) * np.array([1.0, rng.uniform(0.25, 1.0)])
        ctrl = _hull(pts)
        for _round in range(int(rng.integers(1, 3))):
            new = []
            for i in range(len(ctrl)):
                p, q = ctrl[i], ctrl[(i + 1) % len(ctrl)]
                e = q - p
                nrm = np.array([e[1], -e[0]])                                 # outward for a CCW hull
                new.append(p)
                new.append(0.5 * (p + q) + nrm * rng.uniform(-0.45, 0.25))
            ctrl = np.array(new)
        a = rng.uniform(0, np.pi)
        ctrl = ctrl @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        xy = _catmull_rom_closed(ctrl, 20)
        length = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T).sum()
        xy = xy * (rng.uniform(28.0, 75.0) / length)
        xy = smooth(resample(xy, 0.1), 7)
        xy = resample(xy, 0.1)
        if len(xy) < 250:
            continue
        w0 = rng.uniform(1.3, 2.4)
        s = np.arange(len(xy)) * 0.1
        w = w0 * (1 + 0.15 * np.sin(2 * np.pi * rng.integers(1, 5) * s / s[-1] + rng.uniform(0, 6.3)))
        k = np.abs(curvature(xy))
        if k.max() > 1 / 0.45 or k.max() * (w.max() / 2) > 1.15:         # ICRA's hairpin is 0.49 m at the centre
            continue
        # walls of far-apart parts must not touch: centre lines at least w + 0.4 m apart
        idx = np.arange(0, len(xy), 3)
        d = np.linalg.norm(xy[idx, None, :] - xy[None, idx, :], axis=2)
        sep = np.abs(idx[:, None] - idx[None, :])
        sep = np.minimum(sep, len(xy) - sep) * 0.1
        need = 0.5 * (w[idx, None] + w[None, idx]) + 0.4
        if np.any((sep > 4.0) & (d < need)):
            continue
        return xy, w
    return None


def write_track(out_dir, name, xy, w_right, w_left, margin=1.5):
    """Rasterise a tube of the given widths into the gym's files."""
    os.makedirs(out_dir, exist_ok=True)
    lo = np.minimum(xy - np.maximum(w_right, w_left)[:, None], 1e9).min(0) - margin
    hi = (xy + np.maximum(w_right, w_left)[:, None]).max(0) + margin
    W, H = (int(math.ceil((hi[0] - lo[0]) / RES)), int(math.ceil((hi[1] - lo[1]) / RES)))
    img = Image.new('L', (W, H), 0)
    drw = ImageDraw.Draw(img)
    fine = resample(xy, 0.03)
    j = np.minimum(np.round(np.arange(len(fine)) * len(xy) / len(fine)).astype(int), len(xy) - 1)
    nrm = np.stack([-tangents(fine)[:, 1], tangents(fine)[:, 0]], 1)
    for p, n, wr, wl in zip(fine, nrm, w_right[j], w_left[j]):
        r = 0.5 * (wr + wl)
        c = p + 0.5 * (wl - wr) * n                                           # off-centre if widths differ
        cx, cy = (c[0] - lo[0]) / RES, H - 1 - (c[1] - lo[1]) / RES
        drw.ellipse([cx - r / RES, cy - r / RES, cx + r / RES, cy + r / RES], fill=255)
    img.save(os.path.join(out_dir, f'{name}_map.png'))
    with open(os.path.join(out_dir, f'{name}_map.yaml'), 'w') as f:
        f.write(f'image: {name}_map.png\nresolution: {RES}\norigin: [{lo[0]:.4f}, {lo[1]:.4f}, 0.0]\n'
                'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
    np.savetxt(os.path.join(out_dir, f'{name}_centerline.csv'), np.column_stack([xy, w_right, w_left]),
               delimiter=', ', fmt='%.4f', header='x_m, y_m, w_tr_right_m, w_tr_left_m')



# ---- hard families (new) ---------------------------------------------------------------------------
FAMILIES = ('hairpin', 'hairpin_straights', 'serpentine', 'noisy')
# how many hard tracks of each family out of every 40. Together with 200 standard tracks that makes about 17%
# of the bank hard, and each family a few percent.
FAMILY_SHARE = {'hairpin': 14, 'hairpin_straights': 12, 'serpentine': 9, 'noisy': 5}


def _base_loop(rng, length, aspect=1.0, wobble=0.12, kmax=3, flat=False):
    """A smooth closed loop: a stretched circle with a few low-frequency bumps, about `length` m round."""
    th = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    r = np.ones_like(th)
    for k in range(2, kmax + 1):
        r += rng.uniform(-wobble, wobble) / (1 if flat else k - 1) * np.cos(k * th + rng.uniform(0, 6.3))
    xy = np.stack([r * np.cos(th) * aspect, r * np.sin(th)], 1)
    a = rng.uniform(0, np.pi)
    xy = xy @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = resample(xy, 0.05)                                             # unit-ish scale, then to metres
    L = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T).sum()
    return resample(xy * (length / L), 0.1)


def _add_fingers(base, fingers, gap):
    """Insert hairpin fingers into a closed counter-clockwise loop. fingers = [(arclength m, side +1 out / -1 in,
    length m)]. A finger goes out along the normal, turns round a half circle of diameter `gap` and comes back,
    so the tube's two legs are `gap` apart. Returns the new closed polyline."""
    sd = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([base, base[:1]]), axis=0).T))])[:-1]
    tan = tangents(base)
    out, pieces = [], sorted(fingers)
    j = 0
    for i, p in enumerate(base):
        skip = False
        for s, _, _ in pieces:
            if abs(sd[i] - s) < gap / 2 + 0.15:
                skip = True
        if skip:
            continue
        out.append(p)
        # when we pass a finger position, splice the finger in before the next base point
        while j < len(pieces) and sd[i] >= pieces[j][0] - gap / 2 - 0.15 - 0.1:
            s, side, Lf = pieces[j]
            k = int(np.argmin(np.abs(sd - s)))
            A, t = base[k], tan[k]
            n = np.array([t[1], -t[0]]) * side                            # +1 = outward for a CCW loop
            leg = int(Lf / 0.1)
            out.extend(A - gap / 2 * t + n * (m * 0.1) for m in range(leg + 1))
            C = A + n * Lf
            for ph in np.linspace(np.pi, 0, 24)[1:-1]:
                out.append(C + gap / 2 * (np.cos(ph) * t + np.sin(ph) * n))
            out.extend(A + gap / 2 * t + n * (Lf - m * 0.1) for m in range(leg + 1))
            j += 1
    return np.array(out)


def _pick_positions(rng, total, count, min_gap, start=None):
    pos = []
    for _ in range(200):
        s = rng.uniform(0, total)
        if all(min(abs(s - q), total - abs(s - q)) > min_gap for q in pos):
            pos.append(s)
        if len(pos) == count:
            break
    return sorted(pos)


def generate_hard(rng, family):
    """One hard track of the given family. Returns (xy every 0.1 m, tube width in m) or None if it was rejected."""
    for _ in range(300):
        w = rng.uniform(1.0, 1.5)                                         # narrow tubes, so hairpins can be tight
        t_wall = rng.uniform(0.1, 0.5)                                    # wall between the two legs of a finger
        gap = w + t_wall                                                  # centre line radius at the tip = gap / 2
        if family == 'hairpin':
            base = _base_loop(rng, rng.uniform(26, 45), aspect=rng.uniform(1.0, 1.6))
            n = int(rng.integers(1, 4))
            tot = np.hypot(*np.diff(np.vstack([base, base[:1]]), axis=0).T).sum()
            fingers = [(s, int(rng.choice([-1, 1])), rng.uniform(2.5, 6.0)) for s in _pick_positions(rng, tot, n, 9.0)]
        elif family == 'hairpin_straights':
            base = _base_loop(rng, rng.uniform(36, 60), aspect=rng.uniform(2.2, 3.5), wobble=0.05, kmax=2)
            tot = np.hypot(*np.diff(np.vstack([base, base[:1]]), axis=0).T).sum()
            n = int(rng.integers(2, 4))
            fingers = [(s, int(rng.choice([-1, 1])), rng.uniform(3.0, 8.0)) for s in _pick_positions(rng, tot, n, 11.0)]
        elif family == 'serpentine':
            base = _base_loop(rng, rng.uniform(42, 56), aspect=rng.uniform(2.6, 3.6), wobble=0.03, kmax=2)
            tot = np.hypot(*np.diff(np.vstack([base, base[:1]]), axis=0).T).sum()
            n = int(rng.integers(3, 7))
            start = rng.uniform(0, tot)
            step = rng.uniform(gap + 2.2, gap + 3.6)                       # fingers close together, alternating sides
            Lf = rng.uniform(2.0, 3.5)
            fingers = [((start + i * step) % tot, 1 if i % 2 == 0 else -1, Lf) for i in range(n)]
        else:                                                             # noisy
            base = _base_loop(rng, rng.uniform(30, 60), aspect=rng.uniform(1.0, 2.0), wobble=rng.uniform(0.05, 0.09),
                              kmax=int(rng.integers(8, 13)), flat=True)   # same size wiggle at every frequency
            fingers = []
            gap = w + 0.4
        xy = _add_fingers(base, fingers, gap) if fingers else base
        xy = resample(xy, 0.1)
        xy = smooth(smooth(smooth(xy, 7), 7), 7) if fingers else smooth(xy, 5)   # round the 90 degree joins of the fingers
        xy = resample(xy, 0.1)
        if len(xy) < 250 or len(xy) > 1000:
            continue
        k = np.abs(curvature(xy))
        if k.max() > 1 / 0.3:                                            # tighter than 0.3 m cannot be driven at all
            continue
        idx = np.arange(0, len(xy), 3)
        d = np.linalg.norm(xy[idx, None, :] - xy[None, idx, :], axis=2)
        sep = np.abs(idx[:, None] - idx[None, :])
        sep = np.minimum(sep, len(xy) - sep) * 0.1
        if np.any((sep > 3.0) & (d < w + 0.08)):                          # tubes may not overlap, a thin wall must remain
            continue
        return xy, w
    return None


def hard_name(family, i):
    return f'hard_{family}_{i:03d}'


def hard_specs(n_hard=40):
    """[(family, index)] for n_hard hard tracks, split by FAMILY_SHARE."""
    total = sum(FAMILY_SHARE.values())
    specs = []
    for fam in FAMILIES:
        for i in range(max(1, round(n_hard * FAMILY_SHARE[fam] / total))):
            specs.append((fam, i))
    return specs


def build_hard(family, i):
    fam_id = FAMILIES.index(family)
    rng = np.random.default_rng(104729 * (i + 1) + 31 * fam_id)
    res = None
    while res is None:
        res = generate_hard(rng, family)
    return res


def ensure_hard(family, i):
    name = hard_name(family, i)
    folder = os.path.join(CACHE, name)
    if not os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        xy, w = build_hard(family, i)
        write_track(folder, name, xy, np.full(len(xy), w / 2), np.full(len(xy), w / 2))
    return folder


def ensure_standard(i):
    """Rubi's generated track i (same seed), built into our own cache."""
    name = generated_name(i)
    folder = os.path.join(CACHE, name)
    if not os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        rng = np.random.default_rng(7919 * i + 17)
        res = None
        while res is None:
            res = generate_shape(rng)
        xy, w = res
        write_track(folder, name, xy, w / 2, w / 2)
    return folder


def training_bank(n_standard=200, n_hard=40, mirror=True, reverse=True):
    """[(folder, mirror, reverse)] like Rubi's training_bank, with the standard tracks first. Hard tracks are about
    1 in 6 of the entries, so they come up a few percent of the time each family, never most of the time."""
    folders = [ensure_standard(i) for i in range(n_standard)]
    folders += [ensure_hard(f, i) for f, i in hard_specs(n_hard)]
    return [(f, m, r) for f in folders for m in ((False, True) if mirror else (False,))
            for r in ((False, True) if reverse else (False,))]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', nargs=2, type=int, metavar=('N_STANDARD', 'N_HARD'))
    ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()
    if a.build:
        bank = training_bank(*a.build)
        print(f'{len(bank)} bank entries in {CACHE}')
    if a.preview:
        for fam, i in hard_specs():
            xy, w = build_hard(fam, i)
            print(f'{hard_name(fam, i)}: {len(xy) * 0.1:5.1f} m, width {w:.2f} m, tightest radius {1 / np.abs(curvature(xy)).max():.2f} m')
