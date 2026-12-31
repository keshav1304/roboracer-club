"""Dead-end and divider tracks without the pockets no LiDAR can tell apart from the road in time.

A pocket is free map more than 0.3 m past the road's edge (as race_env_v2._dead_ends finds them); its mouth is where
it opens onto the road, by driving distance (pockets()). Only traps count: longer than their mouth is wide, so a car
that drives in must back out (a wide bowl beside a turn is not one). Driving the teacher's line, every 0.1 m over the
last 15 m before the mouth, the 1081-beam
LiDAR is cast from LIDAR_X ahead of the car and the pocket counts as SEEN CLOSED there when >= 90 % of its cells and
>= 90 % of its farthest fifth (its floor) are in view: inside the 270 deg field, inside 10 m, not behind a hit. A pocket
reaching at least MIN_DEPTH past the road's edge (the built dead ends and divider ends; plain styled tracks' wide
corners reach at most 1.5 m) that is not seen closed at least MIN_LEAD metres before its mouth, in either driving
direction, is HIDDEN: a memoryless driver on the right line cannot know it is a dead end before it has to choose
(train/runs/analysis/visibility). The *_deadv / *_divv tracks are the *_dead / *_div tracks with every hidden pocket
filled with wall; nothing else changes. style.txt records how many were filled.

  ensure_visible('hairpin', 5000, 'dead')   -> folder of hairpin_deadv_5000 (built once, cached next to the others)
"""
from __future__ import annotations

import math
import os
import shutil
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
sys.path.insert(0, HERE)

import wall_styles as WS                                                  # noqa: E402

MIN_DEPTH = 1.6         # m past the road's edge: a built dead end or divider end, not a wide corner
MIN_LEAD = 0.0          # m before the mouth it must be seen closed by (0: at all, before the mouth)
LOOK = 15.0             # m before the mouth searched
SEEN, SEEN_FLOOR = 0.9, 0.9


def driving_distance(tr, line=None):
    """Metres from the teacher's line (or `line`, points 0.1 m apart) to every free cell, moving through free map
    only (8-neighbour steps, so within about 8 % of the straight-line length). A blind lane behind a divider is far by
    this measure, however close it lies to the road. Cached on the track."""
    line = tr.teacher.xy if line is None else line
    if getattr(tr, '_drive_dist', None) is None or tr._drive_dist[0] is not line:
        free = tr.edt > 0
        r = ((line[:, 1] - tr.oy) / tr.res).astype(int)
        c = ((line[:, 0] - tr.ox) / tr.res).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < free.shape[0]) & (c < free.shape[1])
        seed = np.zeros(free.shape, bool)
        seed[r[ok], c[ok]] = True
        seed &= free
        g = np.full(free.shape, np.inf)
        g[seed] = 0.0
        reached, front, k = seed.copy(), seed, 0
        eight = np.ones((3, 3), bool)
        while front.any():
            k += 1
            front = ndimage.binary_dilation(front, eight) & free & ~reached
            g[front] = k * tr.res
            reached |= front
        tr._drive_dist = (line, g)
    return tr._drive_dist[1]


def pockets(tr, beyond=0.3, min_area=1.0, min_reach=0.8, line=None):
    """The track's pockets: free map more than `beyond` past the road's edge, at least min_area m^2 and reaching
    min_reach m past it (as race_env_v2._dead_ends finds them). Each a dict: cells (x, y); deep (the fifth of them
    farthest from the line by driving distance: the floor); mouth (x, y: the cells nearest the line by driving
    distance, where it opens onto the road); area; depth (m past the road's edge); length (driving distance from
    its mouth to its floor); mouth_w (its mean width over its first 0.5 m in from the road); trap (longer than its mouth is wide and at least 1 m
    long: a car that drives in must back out, unlike a wide bowl beside a turn); mask."""
    rows, cols = np.nonzero(tr.edt > 0)
    px, py = tr.ox + (cols + 0.5) * tr.res, tr.oy + (rows + 0.5) * tr.res
    i = cKDTree(np.c_[tr.cx, tr.cy]).query(np.c_[px, py])[1]
    ey = -(px - tr.cx[i]) * tr.ty[i] + (py - tr.cy[i]) * tr.tx[i]
    past = np.maximum(ey - tr.wl[i], -ey - tr.wr[i])
    off = np.zeros(tr.edt.shape, bool); off[rows[past > beyond], cols[past > beyond]] = True
    pm = np.zeros(tr.edt.shape); pm[rows, cols] = past
    g = driving_distance(tr, line)
    lab, k = ndimage.label(off)
    out = []
    for c in range(1, k + 1):
        m = lab == c
        if m.sum() * tr.res ** 2 < min_area or pm[m].max() < min_reach or not np.isfinite(g[m]).any():
            continue
        r, q = np.nonzero(m)
        gm = g[r, q]
        g0 = gm[np.isfinite(gm)].min()
        mouth = gm <= g0 + 2 * tr.res
        slab = gm < g0 + 0.5                                            # its first half metre in from the road
        length = float(gm[np.isfinite(gm)].max() - g0)
        mouth_w = float(slab.sum() * tr.res ** 2 / 0.5)                 # its mean width there
        out.append(dict(cells=np.c_[tr.ox + (q + 0.5) * tr.res, tr.oy + (r + 0.5) * tr.res],
                        deep=gm >= np.quantile(gm[np.isfinite(gm)], 0.8),
                        mouth=np.c_[tr.ox + (q[mouth] + 0.5) * tr.res, tr.oy + (r[mouth] + 0.5) * tr.res].mean(0),
                        area=float(m.sum() * tr.res ** 2), depth=float(pm[m].max()), length=length, mouth_w=mouth_w,
                        trap=length >= 1.0 and mouth_w <= length, mask=m))
    return out


def in_view(tr, x, y, yaw, pk):
    """(share of the pocket in view, share of its floor in view) from a car at (x, y, yaw)."""
    import contract as C
    lx, ly = x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw)
    scan = np.asarray(tr.scan(lx, ly, yaw))
    n, half = len(scan), C.FOV / 2
    d = pk['cells'] - (lx, ly)
    dist = np.hypot(d[:, 0], d[:, 1])
    b = (np.arctan2(d[:, 1], d[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
    j = np.clip(np.round((b + half) / (2 * half) * (n - 1)).astype(int), 0, n - 1)
    vis = (np.abs(b) <= half) & (dist <= C.MAX_RANGE) & (dist <= scan[j] + 0.1)
    return float(vis.mean()), float(vis[pk['deep']].mean())


def first_seen(tr, pk, line=None):
    """Metres before the pocket's mouth, along the teacher's line (or `line`), where it is first seen closed (None:
    not within LOOK m before the mouth)."""
    xy = tr.teacher.xy if line is None else line
    n = len(xy)
    yaw = np.arctan2(*(np.roll(xy, -1, 0) - np.roll(xy, 1, 0))[:, ::-1].T)
    jm = mouth_index(xy, pk)
    steps = int(round(LOOK / 0.1))
    for back in range(steps, -1, -1):
        j = (jm - back) % n
        a, f = in_view(tr, xy[j, 0], xy[j, 1], yaw[j], pk)
        if a >= SEEN and f >= SEEN_FLOOR:
            return back * 0.1
    return None


def mouth_index(line, pk):
    """Index on a line (points 0.1 m apart) nearest a pocket's mouth."""
    return int(np.argmin(np.hypot(*(line - pk['mouth']).T)))


def is_trap_track(tr):
    """Tracks built with dead ends or divider ends (and their *v copies); others have no traps by construction."""
    return any(k in os.path.basename(tr.folder.rstrip('/')) for k in ('_dead', '_div'))


def traps(tr, line=None):
    """The track's traps (pockets reaching MIN_DEPTH past the road's edge, longer than their mouth is wide), each with
    'idx' (its mouth's index on the line) and 'lead' (metres before the mouth it is first seen closed, or None).
    [] on tracks without dead ends or divider ends. Cached on the track for the last line asked about."""
    xy = tr.teacher.xy if line is None else line
    if getattr(tr, '_traps', None) is not None and tr._traps[0] is xy:   # the teacher's speed plan asks first
        return tr._traps[1]
    out = []
    if is_trap_track(tr):
        for pk in pockets(tr, line=xy):
            if pk['depth'] >= MIN_DEPTH and pk['trap']:
                out.append(dict(pk, idx=mouth_index(xy, pk), lead=first_seen(tr, pk, xy)))
    tr._traps = (xy, out)
    return out


def fork_speed_caps(tr, line, t_see, v_min=1.5, after=0.5):
    """Speed caps along a line (inf where none) so a car on it has at least t_see seconds between first seeing each
    trap closed and reaching its mouth: v <= max(v_min, lead / t_see) from where it is first seen (or 2 m before the
    mouth, if it never is) to `after` m past the mouth. Braking into the cap is left to the speed plan."""
    n = len(line)
    cap = np.full(n, np.inf)
    for t in traps(tr, line):
        lead = t['lead'] if t['lead'] is not None else 2.0
        v = max(v_min, lead / t_see)
        k = (t['idx'] + np.arange(-int(round(lead / 0.1)), int(round(after / 0.1)) + 1)) % n
        cap[k] = np.minimum(cap[k], v)
    return cap


def hidden(folder):
    """(mask of the hidden pockets' cells on the map grid, rows bottom-up as RaceTrack holds them, report rows)."""
    from race_env_v2 import load_track
    mask, report = None, []
    for reverse in (False, True):
        tr = load_track((folder, False, reverse))
        mask = np.zeros(tr.edt.shape, bool) if mask is None else mask
        for pk in pockets(tr):
            if pk['depth'] < MIN_DEPTH or not pk['trap']:
                continue
            lead = first_seen(tr, pk)
            hide = lead is None or lead < MIN_LEAD
            report.append(dict(reverse=reverse, area=round(pk['area'], 2), depth=round(pk['depth'], 2),
                               length=round(pk['length'], 2), mouth_w=round(pk['mouth_w'], 2),
                               lead_m=None if lead is None else round(lead, 1), hidden=hide))
            if hide:
                mask |= pk['mask']
    return mask, report


def visible_name(family, i, kind):
    return f'{family}_{kind}v_{i:04d}'


def _forget_teacher(name):
    import glob
    import tracks as T
    for f in glob.glob(os.path.join(T.GEN_DIR, 'teacher', f'{name}_*')):
        os.remove(f)


def ensure_visible(family, i, kind, rounds=4):
    """Folder of the track `kind` ('dead' or 'div') of layout i with its hidden pockets filled. Filling can shift the
    teacher's line a little, so the filled track is checked again (with its own line) until none is hidden."""
    name = visible_name(family, i, kind)
    folder = os.path.join(WS.CACHE, name)
    if os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        return folder
    src = WS.ensure_styled(family, i, dead=kind == 'dead', divider=kind == 'div')
    base = os.path.basename(src)
    stage = os.path.join(WS.CACHE, f'.stage{os.getpid()}', name)      # same name, so its teacher lines stay valid
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    with open(os.path.join(src, f'{base}_map.yaml')) as f:
        yaml = f.read().replace(f'{base}_map.png', f'{name}_map.png')
    with open(os.path.join(stage, f'{name}_map.yaml'), 'w') as f:
        f.write(yaml)
    shutil.copy(os.path.join(src, f'{base}_centerline.csv'), os.path.join(stage, f'{name}_centerline.csv'))
    img = cv2.imread(os.path.join(src, f'{base}_map.png'), cv2.IMREAD_GRAYSCALE)[::-1].copy()   # rows bottom-up
    mask, report = hidden(src)
    filled = 0
    for _ in range(rounds):
        if not mask.any():
            break
        img[mask] = 0
        filled += 1
        cv2.imwrite(os.path.join(stage, f'{name}_map.png'), img[::-1])
        _forget_teacher(name)
        mask, _ = hidden(stage)
    else:
        if mask.any():
            raise RuntimeError(f'{name}: pockets still hidden after {rounds} rounds of filling')
    if not filled:
        cv2.imwrite(os.path.join(stage, f'{name}_map.png'), img[::-1])
    with open(os.path.join(src, 'style.txt')) as f:
        style = f.read().strip()
    with open(os.path.join(stage, 'style.txt'), 'w') as f:
        f.write(f'{style} traps={len(report)} hidden_filled={sum(r["hidden"] for r in report)} fill_rounds={filled}\n')
        for r in report:
            f.write(f'# {r}\n')
    try:
        os.rename(stage, folder)                         # complete or absent, also with parallel builders
    except OSError:                                      # another process finished it first
        shutil.rmtree(stage, ignore_errors=True)
    shutil.rmtree(os.path.dirname(stage), ignore_errors=True)
    return folder
