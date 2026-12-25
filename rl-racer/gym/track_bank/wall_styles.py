"""Wall styles for generated tracks: the same centre-line path, with walls shaped like the real maps' walls.

The generators (concave_tracks.py, hairpin_tracks.py) draw a track as a chain of discs along a smooth centre line,
so every wall is a smooth closed curve: outer walls are always rounded and no wall ever just ends. Real maps
(ICRA, CDC, IROS) have pointed corners, big empty bulges and thin dividers that end bluntly. This module keeps the
path and its corridor (the free space the generator promises) and only ever adds free space around it:

  outer corners  every bend's outer wall gets a style u ~ U(0, 1):
                   u < 0.14          pointed: the straight walls each side of the bend carried on until they meet,
                                     and on acute corners (hairpins most) the point dragged further out with the
                                     walls pivoting on their far ends: a deep narrowing dead end that can look like
                                     more road, as at the top right of IROS 2024 and in the ICRA 2026 pocket
                   0.14 .. 0.32      sharpening: the same point pulled back toward the round wall, more the higher u
                   0.32 .. 0.82      roughly smooth: a slight point (below 0.5) or a slight bulge (above)
                   0.82 .. 0.95      bulging: the wall swells outward into empty floor, more the higher u
                   u > 0.95          oblate: a full bulge of BULGE_MAX metres, the empty space of IROS 2024
  inner walls    each wall thinner than THIN_T is, with even odds, either kept as it is (a loop) or cut down to a
                 single line LINE_W thick along its centre line (its skeleton). It narrows gradually: walls under
                 THIN_LO become all line, thicker ones keep more of their shape, so a wall that thickens ends in a
                 loop (one end a line, the other a loop: a teardrop). At a wall's tip the line stops abruptly.

  dead ends      only when asked for (the *_dead families): a lane that seems to carry straight on where the road
                 turns off, narrowing to nothing, like the pocket on ICRA 2026. See dead_end below.
  bays           only when asked for (the *_bay families, run14): the same at tight bends, but the lane keeps its
                 width or widens and ends in a round floor, like the pocket on CDC-TF 2025 and the inside of IROS
                 2024's round section. A narrowing dead end shows it is one from far off; a bay looks like road
                 until the floor. See bay below.
  divider ends   only when asked for (the *_div families, run15): the road turns 60 to 135 degrees round the free end
                 of a thin divider, and behind the divider a blind lane runs back alongside the lane the car came
                 in on, ending in a round floor. Going all the way round the divider's end, as round a hairpin's,
                 leads into it. Both failures on CDC-TF 2025 and IROS 2024 are this. See divider_end below.

Every change is checked for shortcuts: a bend's added floor stays at least GAP from any other part of the track,
and every wall must still be exactly one piece afterwards (a way through a wall cuts it in two or removes it).
Thinned walls that fail are put back; a corner that fails is shrunk or dropped.
The style has its own random generator, so the same layout keeps the same path whatever its walls.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from hard_tracks import RES, curvature, smooth, tangents

SHARP_POINTED, SHARP_BAND, OBLATE_BAND, OBLATE_FULL = 0.14, 0.32, 0.82, 0.95
SMOOTH_P, SMOOTH_Q = 0.25, 0.2  # the slight point / bulge at the edges of the smooth middle
BEND_R = 5.0                    # m; the centre line curves tighter than this in a bend
BEND_MIN_TURN = 25.0            # degrees; gentler bends keep their wall
BEND_MAX_TURN = 200.0           # degrees; a loop this tight keeps its wall
BULGE_MAX = (0.8, 1.8)          # m; the widest bulge, picked per bend
BULGE_SPREAD = (1.5, 3.0)       # m of wall past each end of the bend that a bulge also pushes out
BULGE_ASPECT = 0.2              # a bulge is at most this share of its length deep
POINT_DEPTH = (0.5, 4.0)        # m; how far an acute pointed corner may be dragged out (a hairpin's the most), per bend
OBTUSE_DRAG = 0.15              # m; the most a corner wider than 90 degrees is dragged out past where its walls meet
STRAIGHT_MAX = 2.0              # m of roughly straight wall each side of a bend taken as the corner's straight walls
STRAIGHT_MIN = 0.3              # m; with less straight wall than this on either side the corner stays round
GAP = 0.3                       # m; the thinnest wall between two parts of the track
THIN_T = 1.6                    # m; walls between two lanes thinner than this may become a line
LINE_W = (0.15, 0.3)            # m; thickness of a line wall
LINE_SHARE = 0.5                # chance a thin wall becomes a line
THIN_LO = 1.0                   # m; walls thinner than this become all line, thicker ones keep more of their shape
PRUNE = 0.5                     # m trimmed off each free end of a centre line (spurs from bumps go entirely)
THIN_MIN_AREA = 1.0             # m^2; smaller patches of thin wall (bumps on thick walls) are left alone
THIN_MIN_LEN = 1.0              # m; shorter centre lines are left alone
JOIN = 1.0                      # m over which a line widens back into the thick wall it joins
SPECK = 0.15                    # m^2; smaller scraps of wall left in open floor are removed
DEAD_MIN_TURN = 50.0            # degrees; only bends at least this tight get a dead end
DEAD_SHARE = 0.5                # chance such a bend gets one (every track gets at least one if any fits)
DEAD_DEPTH = (2.0, 6.0)         # m it runs past the road's outer wall (ICRA 2026's is about 4 m)
DEAD_MIN_DEPTH = 1.5            # m; a shorter one is not worth having and is dropped
DEAD_YAW = 20.0                 # degrees; the most it points away from the lane it seems to continue
DEAD_BEND = 0.15                # the most its axis bows sideways, as a share of its length
DEAD_MOUTH = (0.8, 1.4)         # its width where it leaves the road, as a share of the lane's
DEAD_TIP = (0.05, 0.35)         # m; half its width at the far end
DEAD_TAPER = (0.6, 1.6)         # how it narrows: 1 in a straight line, below 1 late, above 1 early
DEAD_MARGIN = 8.0               # m of map around a track with dead ends
BAY_MIN_TURN = 70.0             # degrees; only bends at least this tight get a bay (both test-track bays sit at U-turns)
BAY_SHARE = 0.5                 # chance such a bend gets one (every track gets at least one if any fits)
BAY_DEPTH = (1.2, 3.5)          # m its floor runs past the road's outer wall, round floor included
BAY_WIDTH = (1.0, 1.8)          # its width as a share of the lane's (CDC-TF 2025's pocket is wider than the exit)
BAY_SWELL = (0.0, 0.4)          # how much wider it gets halfway down, as a share of its width (a round room)
BAY_YAW = 35.0                  # degrees; the most it points away from the lane it seems to continue
DIV_TURN = (60.0, 135.0)        # degrees the road turns round the divider's end (CDC-TF 2025's and IROS 2024's ~90)
DIV_SHARE = 0.5                 # chance such a bend gets one (every track gets at least one if any fits)
DIV_DEPTH = (2.0, 4.5)          # m the blind lane runs back from where the bend starts, round floor included
DIV_MIN_DEPTH = 1.5             # m; a shorter one is not worth having and is dropped
DIV_WALL = (0.2, 0.35)          # m; the divider between the blind lane and the lane the car came in on
DIV_WIDTH = (0.8, 1.6)          # its width as a share of the lane's
DIV_SWELL = (0.0, 0.5)          # how much wider its closed end is, widening away from the lane (IROS 2024's is round)
SEP = 3.0                       # m along the track: closer than this is the same part of the track
MARGIN = 4.5                    # m of map around the track, room for bulges


# ---- the grid ----------------------------------------------------------------------------------------
class Grid:
    def __init__(self, xy, w, margin=MARGIN):
        self.lo = xy.min(0) - w.max() / 2 - margin
        hi = xy.max(0) + w.max() / 2 + margin
        self.W, self.H = int(math.ceil((hi[0] - self.lo[0]) / RES)), int(math.ceil((hi[1] - self.lo[1]) / RES))

    def px(self, p):
        """World points -> (col, row) floats, row 0 at the top as in the map image."""
        p = np.atleast_2d(p)
        return np.stack([(p[:, 0] - self.lo[0]) / RES, self.H - 1 - (p[:, 1] - self.lo[1]) / RES], 1)

    def world(self, rows, cols):
        return np.stack([self.lo[0] + cols * RES, self.lo[1] + (self.H - 1 - rows) * RES], 1)


def corridor(g, xy, w):
    """The free space the generator promises: discs of the track's width along the path (as write_track)."""
    img = np.zeros((g.H, g.W), np.uint8)
    for (c, r), rad in zip(g.px(xy), w / 2):
        cv2.circle(img, (int(round(c * 16)), int(round(r * 16))), int(round(rad / RES * 16)), 255, -1, cv2.LINE_8, 4)
    return img > 0


def fill(g, poly):
    img = np.zeros((g.H, g.W), np.uint8)
    pts = np.round(g.px(poly) * 16).astype(np.int32)
    cv2.fillPoly(img, [pts], 255, cv2.LINE_8, 4)
    return img > 0


# ---- outer corners -----------------------------------------------------------------------------------
def bends(xy):
    """(indices along the path, sign +1 left / -1 right, turn in degrees) of each bend."""
    n = len(xy)
    k = curvature(smooth(xy, 9))
    on = np.abs(k) > 1 / BEND_R
    if on.all() or not on.any():
        return []
    start = int(np.flatnonzero(~on)[0])                                   # walk from a straight so runs do not wrap
    out, run = [], []
    for j in range(n + 1):
        i = (start + j) % n
        if j < n and on[i] and (not run or np.sign(k[i]) == np.sign(k[run[-1]])):
            run.append(i)
            continue
        if run:
            turn = abs(np.degrees(k[run].sum() * 0.1))
            if BEND_MIN_TURN <= turn <= BEND_MAX_TURN:
                ext = [(run[0] - e) % n for e in range(5, 0, -1)] + run + [(run[-1] + e) % n for e in range(1, 6)]
                out.append((np.array(ext), int(np.sign(k[run].sum())), turn))
            run = [i] if j < n and on[i] else []
    return out


def corner_shape(xy, w, idx, sign, q, bulge):
    """The free space a bulge (q > 0) adds to a bend's outer wall: the wall pushed out smoothly."""
    t = tangents(xy)
    n_out = -sign * np.stack([-t[:, 1], t[:, 0]], 1)
    arc = xy[idx] + n_out[idx] * (w[idx, None] / 2)
    push = q * bulge * np.hanning(len(idx) + 2)[1:-1]
    return np.vstack([arc, (arc + n_out[idx] * push[:, None])[::-1]])


def _line(pts, forward):
    """(a point on, unit direction of) the straight line through pts, pointing along `forward`."""
    c = pts.mean(0)
    d = np.linalg.svd(pts - c)[2][0]
    return c, d if d @ forward > 0 else -d


def _proj(c, d, p):
    return c + d * ((p - c) @ d)


def corner_point(xy, w, k, idx, sign, p, depth):
    """A pointed corner: (polygon of the free space it adds, the path indices it spans) or None.
    The roughly straight wall on each side of the bend (up to STRAIGHT_MAX, while the path curves gentler than
    BEND_R) is taken as a straight line, and both lines are carried on until they meet: the sharp corner. That point
    is then dragged outward along the corner's bisector, the far ends of the two straight walls staying put, so the
    walls pivot with it. How far depends on the corner's angle (between the two walls: 0 for a hairpin, 180 for no
    corner): acute corners (under 90 degrees) drag up to `depth` metres, the more the sharper; wider ones at most
    OBTUSE_DRAG. Walls that do not meet within reach (a hairpin's nearly parallel legs) run straight on until they
    turn off in straight lines to a point past the round end, `depth` metres past for a true hairpin. p < 1 pulls the point back toward the round wall (the sharpening band)."""
    n = len(xy)
    t = tangents(xy)
    n_out = -sign * np.stack([-t[:, 1], t[:, 0]], 1)
    wall = xy + n_out * (w[:, None] / 2)
    lim = 1 / BEND_R
    ends = []
    for start, step in ((idx[0], -1), (idx[-1], 1)):                     # walk out along each straight
        j, m = int(start), 0
        while m < STRAIGHT_MAX / 0.1 and abs(k[(j + step) % n]) < lim:
            j, m = (j + step) % n, m + 1
        if m * 0.1 < STRAIGHT_MIN:
            return None
        ends.append(j)
    ie, ix = ends
    span = (ie + np.arange((ix - ie) % n + 1)) % n                        # entry straight, bend, exit straight
    seg_e = wall[(ie + np.arange((idx[0] - ie) % n + 1)) % n]
    seg_x = wall[(idx[-1] + np.arange((ix - idx[-1]) % n + 1)) % n]
    ce, de = _line(seg_e, t[idx[0]])
    cx, dx = _line(seg_x, t[idx[-1]])
    E, X = _proj(ce, de, wall[idx[0]]), _proj(cx, dx, wall[idx[-1]])     # where the bend leaves each line
    angle = 180 - math.degrees(math.acos(np.clip(de @ dx, -1, 1)))       # between the walls: hairpin 0
    b = de - dx
    b = b / np.linalg.norm(b) if np.linalg.norm(b) > 1e-6 else n_out[idx[len(idx) // 2]]
    arc = wall[span]
    M = (E + X) / 2
    m = np.array([[de[0], dx[0]], [de[1], dx[1]]])
    if abs(np.linalg.det(m)) > 1e-6:
        a, c = np.linalg.solve(m, X - E)                                  # E + a de = X - c dx
        if a > 0 and c > 0 and np.linalg.norm(E + a * de - M) <= max(2.0, 1.5 * np.linalg.norm(E - X)):
            drag = depth * np.clip((90 - angle) / 90, 0, 1) if angle < 90 else min(depth, OBTUSE_DRAG)
            P = E + a * de + b * drag
            foot = arc[np.argmin(np.linalg.norm(arc - P, axis=1))]
            return np.vstack([arc, (foot + p * (P - foot))[None]]), span
    # nearly parallel walls (a hairpin): they never meet, so the point goes straight out past the round end and
    # each wall runs straight on until it turns off in a straight line to the point (the tangents from the point)
    P = M + b * (np.max((arc - M) @ b) + depth * np.clip((90 - angle) / 90, 0, 1))
    foot = arc[np.argmin(np.linalg.norm(arc - P, axis=1))]
    P = foot + p * (P - foot)
    v, ref = arc - P, foot - P
    ang = np.arctan2(ref[0] * v[:, 1] - ref[1] * v[:, 0], v @ ref)
    i1, i2 = sorted((int(np.argmin(ang)), int(np.argmax(ang))))
    if i2 - i1 < 2:
        return None
    return np.vstack([arc[i1:i2 + 1], P[None]]), span


def dead_end(xy, w, idx, side, rng, shrink=1.0):
    """A dead end at a bend: (polygon of the free space, its depth past the road's outer wall in metres). It starts as
    wide as the lane where the bend starts (side 0) and carries on roughly the way the lane was going, narrowing to its
    tip once it has left the road. Side 1 does the same from the bend's far end, so the car meets it when the track is run in reverse."""
    i = int(idx[5] if side == 0 else idx[-6])                              # bends() adds 5 points on each side
    d = tangents(xy)[i] * (1 if side == 0 else -1)
    yaw = math.radians(rng.uniform(-DEAD_YAW, DEAD_YAW))
    d = np.array([d[0] * math.cos(yaw) - d[1] * math.sin(yaw), d[0] * math.sin(yaw) + d[1] * math.cos(yaw)])
    nrm = np.array([-d[1], d[0]])
    reach = np.arange(0.0, 6.0, 0.05)                                      # where that line leaves the road
    gap = np.linalg.norm((xy[i] + reach[:, None] * d)[:, None, :] - xy[idx][None], axis=2) - w[idx][None] / 2
    out = np.flatnonzero(gap.min(1) > 0)
    if not len(out):
        return None
    depth = rng.uniform(*DEAD_DEPTH) * shrink
    L = float(reach[out[0]]) + depth
    s = np.linspace(0, 1, 60)
    past = np.clip((s * L - float(reach[out[0]])) / depth, 0, 1)           # 0 on the road, 1 at the tip
    half0, half1 = 0.5 * w[i], rng.uniform(*DEAD_TIP)
    mouth = half0 * rng.uniform(*DEAD_MOUTH)
    half = np.where(past > 0, half1 + (mouth - half1) * (1 - past) ** rng.uniform(*DEAD_TAPER),
                    half0 + (mouth - half0) * s * L / max(float(reach[out[0]]), 1e-6))
    axis = xy[i] + s[:, None] * L * d + (rng.uniform(-DEAD_BEND, DEAD_BEND) * L * s ** 2)[:, None] * nrm
    return np.vstack([axis + half[:, None] * nrm, (axis - half[:, None] * nrm)[::-1]]), depth


def bay(xy, w, idx, side, rng, shrink=1.0):
    """A bay at a bend: (polygon of the free space, its depth past the road's outer wall in metres). Placed as
    dead_end places a dead end (roughly straight on where the road turns, from the bend's start, or from its end for
    the reversed track), but it widens to BAY_WIDTH of the lane, may swell, and ends in a half circle."""
    i = int(idx[5] if side == 0 else idx[-6])
    d = tangents(xy)[i] * (1 if side == 0 else -1)
    yaw = math.radians(rng.uniform(-BAY_YAW, BAY_YAW))
    d = np.array([d[0] * math.cos(yaw) - d[1] * math.sin(yaw), d[0] * math.sin(yaw) + d[1] * math.cos(yaw)])
    nrm = np.array([-d[1], d[0]])
    reach = np.arange(0.0, 6.0, 0.05)
    gap = np.linalg.norm((xy[i] + reach[:, None] * d)[:, None, :] - xy[idx][None], axis=2) - w[idx][None] / 2
    out = np.flatnonzero(gap.min(1) > 0)
    if not len(out):
        return None
    r0 = float(reach[out[0]])
    half0 = 0.5 * w[i]
    half_b = half0 * rng.uniform(*BAY_WIDTH)
    swell = rng.uniform(*BAY_SWELL)
    depth = max(rng.uniform(*BAY_DEPTH) * shrink - half_b, 0.2)           # straight part; the round floor adds half_b
    L = r0 + depth
    s = np.linspace(0, 1, 60)
    past = np.clip((s * L - r0) / depth, 0, 1)
    half = np.where(s * L < r0, half0 + (half_b - half0) * s * L / max(r0, 1e-6),
                    half_b * (1 + swell * np.sin(np.pi * past)))
    axis = xy[i] + s[:, None] * L * d
    a = np.linspace(0, np.pi, 21)[1:-1]                                    # the round floor, from +nrm through +d
    floor = axis[-1] + half[-1] * (np.cos(a)[:, None] * nrm + np.sin(a)[:, None] * d)
    return np.vstack([axis + half[:, None] * nrm, floor, (axis - half[:, None] * nrm)[::-1]]), depth + half_b


def divider_end(xy, w, idx, side, rng, shrink=1.0):
    """A blind lane behind a divider at a bend: (polygon of the free space, its depth in metres, the path indices of
    the lane it runs beside, where the bend starts, the way the car comes in). Side 0: the car comes in at the bend's
    start; the blind lane lies on the inside of the turn, DIV_WALL from that lane and parallel to it, and runs from
    where it meets the road after the bend back past the bend's start. The divider is the wall left between them;
    its free end is the bend's inner corner. Side 1 is the same from the bend's far end, for the reversed track."""
    n = len(xy)
    i = int(idx[5] if side == 0 else idx[-6])                              # bends() adds 5 points on each side
    d = tangents(xy)[i] * (1 if side == 0 else -1)
    left = np.array([-d[1], d[0]])
    inner = left if (xy[idx[5:-5]].mean(0) - xy[i]) @ left > 0 else -left
    h, t = 0.5 * w[i], rng.uniform(*DIV_WALL)
    width = 2 * h * rng.uniform(*DIV_WIDTH)
    o = h + t                                                              # its edge next to the divider
    reach = np.arange(0.0, 8.0, 0.05)                                      # where its middle meets the road
    mid = xy[i] + (o + width / 2) * inner + reach[:, None] * d
    gap = (np.linalg.norm(mid[:, None, :] - xy[idx][None], axis=2) - w[idx][None] / 2).min(1)
    meet = np.flatnonzero(gap < 0)
    if not len(meet) or gap[0] < width / 2:                               # never meets it, or starts on it
        return None
    end = float(reach[meet[0]]) + width / 2
    depth = rng.uniform(*DIV_DEPTH) * shrink
    swell = rng.uniform(*DIV_SWELL)
    floor_w = width * (1 + swell)
    straight = max(depth - floor_w / 2, 0.2)                               # the round floor adds floor_w / 2
    s = np.linspace(end, -straight, 60)
    wide = width * (1 + swell * np.sin(np.pi / 2 * np.clip(-s / straight, 0, 1)))   # widens away from the lane
    P = lambda s_, o_: xy[i] + np.asarray(s_)[:, None] * d + np.asarray(o_)[:, None] * inner   # noqa: E731
    c = P([-straight], [o + floor_w / 2])[0]
    a = np.linspace(0, np.pi, 21)[1:-1]                                    # the round floor, inner edge to outer
    floor = c + floor_w / 2 * (-np.cos(a)[:, None] * inner - np.sin(a)[:, None] * d)
    poly = np.vstack([P(s, np.full(len(s), o)), floor, P(s[::-1], (o + wide)[::-1])])
    back = (i - np.arange(1, int((depth + 1.0) / 0.1)) * (1 if side == 0 else -1)) % n
    return poly, depth, back, xy[i], d


def add_divider_ends(g, xy, w, free, lab, rng):
    """Divider ends (divider_end) at some of the track's 60 to 135 degree bends: (free mask, labels, their depths).
    As add_dead_ends, plus: all of the blind lane behind the bend's start stays at least most of DIV_WALL[0] from the
    floor that is already there, so the divider is whole and the lane it runs beside is untouched."""
    n, depths = len(xy), []
    todo = [b for b in bends(xy) if DIV_TURN[0] <= b[2] <= DIV_TURN[1]]
    todo = [todo[j] for j in rng.permutation(len(todo))]
    want = max(1, int((rng.random(len(todo)) < DIV_SHARE).sum()))
    to_floor = ndimage.distance_transform_edt(~free) * RES
    for idx, _, _ in todo:
        if len(depths) >= want:
            break
        side = int(rng.integers(2))
        for t in range(16):                                                # other side first, then shorter ones
            res = divider_end(xy, w, idx, (side + t // 2) % 2, rng, (1.0, 0.8, 0.6, 0.4)[t // 4])
            if res is None or res[1] < DIV_MIN_DEPTH:
                continue
            poly, depth, back, p0, d = res
            add = fill(g, poly) & ~free
            if not add.any():
                continue
            rows, cols = np.nonzero(add)
            behind = (g.world(rows, cols) - p0) @ d < -0.2
            if behind.any() and to_floor[rows[behind], cols[behind]].min() < 0.75 * DIV_WALL[0]:
                continue
            clear = ndimage.distance_transform_edt(~far_from(lab, np.r_[idx, back], n)) * RES
            edge = add[0].any() or add[-1].any() or add[:, 0].any() or add[:, -1].any()
            if not edge and clear[add].min() >= GAP and walls_sound(free, free | add):
                free = free | add
                _, (ir, ic) = ndimage.distance_transform_edt(lab < 0, return_indices=True)
                lab[add] = lab[ir[add], ic[add]]
                to_floor = ndimage.distance_transform_edt(~free) * RES
                depths.append(depth)
                break
    return free, lab, depths


def add_dead_ends(g, xy, w, free, lab, rng, kind='dead'):
    """Dead ends (kind 'dead') or bays ('bay') at some of the track's bends: (free mask, labels, depths of those
    that fit)."""
    n, depths = len(xy), []
    min_turn, share, make, min_depth = ((DEAD_MIN_TURN, DEAD_SHARE, dead_end, DEAD_MIN_DEPTH) if kind == 'dead' else
                                        (BAY_MIN_TURN, BAY_SHARE, bay, BAY_DEPTH[0] * 0.4))
    todo = [b for b in bends(xy) if b[2] >= min_turn]
    todo = [todo[j] for j in rng.permutation(len(todo))]
    want = max(1, int((rng.random(len(todo)) < share).sum()))
    for idx, _, _ in todo:
        if len(depths) >= want:
            break
        clear = ndimage.distance_transform_edt(~far_from(lab, idx, n)) * RES   # m to any other part of the track
        side = int(rng.integers(2))
        for t in range(16):                                                # other shapes first, then shorter ones
            res = make(xy, w, idx, (side + t // 2) % 2, rng, (1.0, 0.8, 0.6, 0.4)[t // 4])
            if res is None or res[1] < min_depth:
                continue
            add = fill(g, res[0]) & ~free
            edge = add[0].any() or add[-1].any() or add[:, 0].any() or add[:, -1].any()
            if add.any() and not edge and clear[add].min() >= GAP and walls_sound(free, free | add):
                free = free | add
                _, (ir, ic) = ndimage.distance_transform_edt(lab < 0, return_indices=True)
                lab[add] = lab[ir[add], ic[add]]
                depths.append(res[1])
                break
    return free, lab, depths


def outer_side(g, xy, w, span, sign, mask):
    """The pixels of mask on the outer side of the path points span (not across it, e.g. a hairpin's divider)."""
    t = tangents(xy)
    n_out = -sign * np.stack([-t[:, 1], t[:, 0]], 1)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return mask
    pts = g.world(rows, cols)
    j = span[cKDTree(xy[span]).query(pts)[1]]
    keep = np.einsum('ij,ij->i', pts - xy[j], n_out[j]) > 0
    out = np.zeros_like(mask)
    out[rows[keep], cols[keep]] = True
    return out


def corner_style(u):
    """(pointedness p, bulge share q) for a bend's style draw u."""
    if u < SHARP_POINTED:
        return 1.0, 0.0
    if u < SHARP_BAND:
        return SMOOTH_P + (1 - SMOOTH_P) * (SHARP_BAND - u) / (SHARP_BAND - SHARP_POINTED), 0.0
    if u < 0.5:
        return SMOOTH_P * (0.5 - u) / (0.5 - SHARP_BAND), 0.0
    if u < OBLATE_BAND:
        return 0.0, SMOOTH_Q * (u - 0.5) / (OBLATE_BAND - 0.5)
    if u < OBLATE_FULL:
        return 0.0, SMOOTH_Q + (1 - SMOOTH_Q) * (u - OBLATE_BAND) / (OBLATE_FULL - OBLATE_BAND)
    return 0.0, 1.0


# ---- labels: which part of the track each free pixel belongs to ---------------------------------------
# Every free pixel carries the path index it belongs to (-1 = wall). The corridor takes the nearest path point;
# floor added later takes its label from what added it (a bend's own path points, or the lane a thinned wall
# opens onto), never from whichever path point happens to be nearest, which across a wall can be another part.
def label_points(g, mask, pts_idx, xy):
    """Labels for the pixels of mask: the nearest of the path points pts_idx."""
    rows, cols = np.nonzero(mask)
    near = cKDTree(xy[pts_idx]).query(g.world(rows, cols))[1]
    return rows, cols, np.asarray(pts_idx)[near]


def far_from(lab, idx, n):
    """Free pixels belonging to parts of the track more than SEP away (along the track) from path indices idx."""
    mask = lab >= 0
    d = np.full(lab.shape, np.inf)
    i = lab[mask]
    gap = np.abs(i[:, None] - np.asarray(idx)[None, :])
    gap = np.minimum(gap, n - gap).min(1) * 0.1
    d[mask] = gap
    return mask & (d > SEP)


# ---- inner walls -------------------------------------------------------------------------------------
def _through_wall(free, r0, c0, r1, c1, k=24):
    """For each pixel pair, True if the straight segment between them crosses no floor."""
    ok = np.ones(len(r0), bool)
    for s in np.linspace(0.15, 0.85, k):                                  # the ends sit on the floor's edge
        r = np.round(r0 + s * (r1 - r0)).astype(int)
        c = np.round(c0 + s * (c1 - c0)).astype(int)
        ok &= ~free[r, c]
    return ok


def skeleton(img, iters):
    """Zhang-Suen thinning of a 0/1 image, at most `iters` rounds: walls up to about 2 x iters pixels thick end up
    as one-pixel centre lines, thicker ones as what is left of them (outside the picture counts as wall)."""
    I = img.astype(np.uint8)
    for _ in range(iters):
        changed = False
        for step in (0, 1):
            P = np.pad(I, 1, constant_values=1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(p.astype(np.int16) for p in ring[:8])
            A = sum(((ring[k] == 0) & (ring[k + 1] == 1)).astype(np.int16) for k in range(8))
            c = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if step == 0 else \
                ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            m = (I == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                I[m] = 0
                changed = True
        if not changed:
            break
    return I > 0


def _prune(S, k):
    """Trim k pixels off every free end of a one-pixel skeleton (spurs from bumps in the wall go entirely)."""
    S = S.copy()
    kern = np.ones((3, 3), np.float32)
    for _ in range(k):
        nb = cv2.filter2D(S.astype(np.float32), -1, kern, borderType=cv2.BORDER_CONSTANT) - S
        end = S & (nb <= 1)
        if not end.any():
            break
        S &= ~end
    return S


def thin_walls(free, lab, rng):
    """Walls thinner than THIN_T, each with probability LINE_SHARE, become a single line LINE_W thick along their
    centre line (their skeleton); the rest stay as they are (loops). A wall narrows into its line gradually: walls
    under THIN_LO become all line, between THIN_LO and THIN_T keep more of their shape the thicker they are, so a
    wall that thickens ends in a loop (a teardrop). Past the end of a skeleton (a wall's tip) the round end is opened
    up, so the line stops abruptly. Returns the new free mask, its labels and (lines, loops)."""
    wall = ~free
    h = ndimage.distance_transform_edt(wall) * RES                         # m from each wall pixel to the floor
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(THIN_T / RES) | 1,) * 2)
    thick = cv2.morphologyEx(wall.astype(np.uint8), cv2.MORPH_OPEN, disc, borderType=cv2.BORDER_CONSTANT,
                             borderValue=1) > 0                            # where a THIN_T disc fits: thick wall
    T = wall & ~thick                                                      # thin wall (and bumps on thick wall)
    n_t, ct, st, _ = cv2.connectedComponentsWithStats(T.astype(np.uint8), connectivity=8)
    T &= np.isin(ct, np.flatnonzero(st[:, cv2.CC_STAT_AREA] * RES ** 2 >= THIN_MIN_AREA)) & (ct > 0)
    S = _prune(skeleton(T, int(THIN_T / 2 / RES) + 4), int(PRUNE / RES)) & T     # centre lines of thin walls
    full = S | thick                                                       # thick walls count as their own blob
    n_c, comp = cv2.connectedComponents(S.astype(np.uint8), connectivity=8)
    lines = loops = 0
    lw = np.zeros(n_c)
    for c in range(1, n_c):
        if (comp == c).sum() * RES < THIN_MIN_LEN:                         # too short to be a divider: leave it
            continue
        if rng.random() < LINE_SHARE:
            lw[c] = rng.uniform(*LINE_W) / 2
            lines += 1
        else:
            loops += 1
    if not lines:
        return free, lab, lines, loops
    # nearest skeleton including thick walls' blobs, so wall where a line joins thicker wall belongs to the thick
    # wall and stays; only a line's own surroundings and its tip (past its end) open up
    dS, (sr, sc) = ndimage.distance_transform_edt(~full, return_indices=True)
    dS = dS * RES                                                          # m to the nearest centre line
    own = comp[sr, sc]
    half = lw[own]                                                         # the line's half thickness (0: no line)
    hs = h[sr, sc]                                                         # half the wall's thickness there
    ramp = np.clip((2 * hs - THIN_LO) / (THIN_T - THIN_LO), 0, 1)
    # and where it joins thick wall, over JOIN m: the skeleton forks there, and the fork stays inside the wall
    dthick = ndimage.distance_transform_edt(~thick) * RES
    ramp = np.maximum(ramp, np.clip(1 - dthick / JOIN, 0, 1))
    ramp = ramp * ramp * (3 - 2 * ramp)                                    # smooth: 0 = all line, 1 = all wall
    keep_r = half + (hs + 2 * RES - half) * ramp
    cand = T & (half > 0) & (dS > keep_r) & (dS <= hs + PRUNE + 2 * RES)
    rr, cc = np.nonzero(cand)
    ok = _through_wall(free, rr, cc, sr[rr, cc], sc[rr, cc])               # only this wall, not one across a lane
    out = free.copy()
    out[rr[ok], cc[ok]] = True
    n_w, cw, stats, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] * RES ** 2 < SPECK)  # scraps of wall left in open floor
    out |= np.isin(cw, small[small > 0]) & ~free
    lab = lab.copy()
    _, (ir, ic) = ndimage.distance_transform_edt(lab < 0, return_indices=True)
    opened = out & ~free
    lab[opened] = lab[ir[opened], ic[opened]]                              # the lane each opened pixel faces
    return out, lab, lines, loops


# ---- the whole style ---------------------------------------------------------------------------------
def walls_sound(before, after):
    """True if restyling opened no way through a wall: every wall of `before` (bigger than a speck) is still
    exactly one piece in `after`, and every wall of `after` lies in one wall of `before`. Cutting a wall in two,
    removing one, or merging two all fail. Walls are joined only edge to edge, as the floor leaks through corners."""
    def walls(free):
        n_c, comp, stats, _ = cv2.connectedComponentsWithStats((~free).astype(np.uint8), connectivity=4)
        big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] * RES ** 2 >= SPECK)
        return comp, big[big > 0]
    cb, big_b = walls(before)
    ca, big_a = walls(after)
    for c in big_a:                                                      # each new wall inside one old wall (it may
        old = np.unique(cb[ca == c])                                     # also cover old floor: a filled nick)
        if len(old[old > 0]) != 1:
            return False
    for c in big_b:                                                      # each old wall still one piece
        inside = np.unique(ca[(cb == c) & (ca > 0)])
        if len(np.intersect1d(inside, big_a)) != 1:
            return False
    return True


def style_walls(xy, w, rng, dead_rng=None, bay_rng=None, div_rng=None):
    """(free mask, Grid, info) for the path xy (every 0.1 m) with widths w. Thin walls are cut to lines first, on
    the corridor's own walls, then the bends' outer walls are reshaped around them. With dead_rng, dead ends are added
    last, from their own generator, so the rest of the track matches its twin without them. bay_rng does the same
    with bays, div_rng with divider ends."""
    n = len(xy)
    g = Grid(xy, w, MARGIN if dead_rng is None and bay_rng is None and div_rng is None else DEAD_MARGIN)
    base = corridor(g, xy, w)
    lab = np.full(base.shape, -1, np.int32)
    r, c, v = label_points(g, base, np.arange(n), xy)
    lab[r, c] = v
    info = dict(pointed=0, sharp=0, smooth=0, bulging=0, oblate=0, dropped=0, lines=0, loops=0)
    free, lab2, lines, loops = thin_walls(base, lab, rng)
    if walls_sound(base, free):
        lab, info['lines'], info['loops'] = lab2, lines, loops
    else:
        free = base.copy()
        info['thin_reverted'] = True
    k = curvature(smooth(xy, 9))
    point_rng = np.random.default_rng(int(np.abs(xy).sum() * 1e3) % 2 ** 32)   # its own draws, so rng gives each
    for idx, sign, turn in bends(xy):                                           # bend the same style as before
        u = rng.random()
        p, q = corner_style(u)
        bulge = rng.uniform(*BULGE_MAX)
        depth = point_rng.uniform(*POINT_DEPTH)
        if q > 0:                                                        # a bulge spreads past the bend, so it
            e = int(rng.uniform(*BULGE_SPREAD) / 0.1)                     # swells the wall rather than a knob
            idx = np.r_[(idx[0] - np.arange(e, 0, -1)) % n, idx, (idx[-1] + np.arange(1, e + 1)) % n]
            bulge = min(bulge, BULGE_ASPECT * len(idx) * 0.1)
        kind = ('pointed' if u < SHARP_POINTED else 'sharp' if u < SHARP_BAND else 'smooth' if u < OBLATE_BAND
                else 'bulging' if u < OBLATE_FULL else 'oblate')
        if p == 0 and q == 0:
            info[kind] += 1
            continue
        others = far_from(lab, idx, n)
        clear = ndimage.distance_transform_edt(~others) * RES             # m to any other part of the track
        for _ in range(4):                                                # shrink until it fits
            if q > 0:
                add = fill(g, corner_shape(xy, w, idx, sign, q, bulge)) & ~free
            else:
                res = corner_point(xy, w, k, idx, sign, p, depth)
                if res is None:
                    break
                add = outer_side(g, xy, w, res[1], sign, fill(g, res[0]) & ~free)
            edge = add[0].any() or add[-1].any() or add[:, 0].any() or add[:, -1].any()
            if not edge and (not add.any() or (clear[add].min() >= GAP and walls_sound(free, free | add))):
                free |= add
                _, (ir, ic) = ndimage.distance_transform_edt(lab < 0, return_indices=True)
                lab[add] = lab[ir[add], ic[add]]                          # the label of the lane it opens onto
                info[kind] += 1
                break
            p, q = p / 2, q / 2
        else:
            info['dropped'] += 1
    if dead_rng is not None:
        free, lab, depths = add_dead_ends(g, xy, w, free, lab, dead_rng)
        info['dead_ends'] = len(depths)
    if bay_rng is not None:
        free, lab, depths = add_dead_ends(g, xy, w, free, lab, bay_rng, 'bay')
        info['bays'] = len(depths)
    if div_rng is not None:
        free, lab, depths = add_divider_ends(g, xy, w, free, lab, div_rng)
        info['dividers'] = len(depths)
    # clean-up: each pixel takes the majority of its 5 x 5 neighbourhood, which removes one- and two-pixel nicks
    # and spikes (from stamping the corridor's discs and from where lines join walls) but keeps real corners and
    # line walls (3 px and up); kept only if no wall broke
    _, cw, st, _ = cv2.connectedComponentsWithStats((~free).astype(np.uint8), connectivity=4)
    scraps = np.flatnonzero(st[:, cv2.CC_STAT_AREA] * RES ** 2 < SPECK)   # wall dots alone in open floor: they
    free = free | np.isin(cw, scraps[scraps > 0])                         # separate nothing, they are only obstacles
    smooth_free = cv2.medianBlur(free.astype(np.uint8) * 255, 5) > 127
    if walls_sound(free, smooth_free):
        free = smooth_free
    else:
        info['unsmoothed'] = True
    return free, g, info


def write_styled(out_dir, name, xy, w, free, g):
    """The gym's files for a styled track: map image from the free mask, centre line as write_track writes it."""
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, f'{name}_map.png'), np.where(free, 255, 0).astype(np.uint8))
    with open(os.path.join(out_dir, f'{name}_map.yaml'), 'w') as f:
        f.write(f'image: {name}_map.png\nresolution: {RES}\norigin: [{g.lo[0]:.4f}, {g.lo[1]:.4f}, 0.0]\n'
                'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
    np.savetxt(os.path.join(out_dir, f'{name}_centerline.csv'), np.column_stack([xy, w / 2, w / 2]),
               delimiter=', ', fmt='%.4f', header='x_m, y_m, w_tr_right_m, w_tr_left_m')


# ---- styled tracks on disk ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('STYLED_TRACK_CACHE', os.path.join(HERE, 'styled_tracks_cache'))
DEAD_SEED = {'concave': 15487469, 'hairpin': 32452867}                   # the dead ends' own seeds
BAY_SEED = {'concave': 86028121, 'hairpin': 86028157, 'switchback': 86028173}   # the bays' own seeds
DIV_SEED = {'concave': 49979687, 'hairpin': 49979693}                   # the divider ends' own seeds
STYLE_SEED = {'concave': 7919, 'hairpin': 104729, 'switchback': 1299709}  # wall styles' own seeds, per family


def styled_name(family, i, dead=False, bay=False, divider=False):
    return f'{family}_{"dead" if dead else "bay" if bay else "div" if divider else "styled"}_{i:04d}'


def build_styled(family, i, dead=False, bay=False, divider=False):
    """(path, widths, free mask, Grid, info) for layout i of a family ('concave', 'hairpin' or 'switchback'), walls
    restyled, and with dead ends added if `dead`, bays if `bay`, divider ends if `divider`."""
    if family == 'concave':
        from concave_tracks import build_concave as build
    elif family == 'hairpin':
        from hairpin_tracks import build_hairpin as build
    else:
        from switchback_tracks import build_switchback as build
    xy, w, _ = build(i)
    free, g, info = style_walls(xy, w, np.random.default_rng(STYLE_SEED[family] * (i + 1) + 3),
                                np.random.default_rng(DEAD_SEED[family] * (i + 1) + 5) if dead else None,
                                np.random.default_rng(BAY_SEED[family] * (i + 1) + 7) if bay else None,
                                np.random.default_rng(DIV_SEED[family] * (i + 1) + 11) if divider else None)
    return xy, w, free, g, info


def ensure_styled(family, i, dead=False, bay=False, divider=False):
    name = styled_name(family, i, dead, bay, divider)
    folder = os.path.join(CACHE, name)
    if not os.path.isfile(os.path.join(folder, f'{name}_centerline.csv')):
        xy, w, free, g, info = build_styled(family, i, dead, bay, divider)
        write_styled(folder, name, xy, w, free, g)
        with open(os.path.join(folder, 'style.txt'), 'w') as f:
            f.write(' '.join(f'{k}={int(v)}' for k, v in info.items()) + '\n')
    return folder
