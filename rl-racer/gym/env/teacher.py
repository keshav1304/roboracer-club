"""The teacher: a good race line for any track, a speed plan that respects the friction, and pure pursuit.

It is used three ways, and none of them limits the final policy:
1. behaviour cloning, so PPO starts from a driver that already finishes laps (learning from scratch
   worked on 1 seed in 3 in our sweep),
2. a shaping term toward the teacher's line early in training (potential based, so it does not change
   which policy is best, and it is turned down to 0),
3. a baseline: the lap time the policy has to beat on each track.

Race line. Minimum curvature inside the track (keeping MARGIN from each wall): the line is
c_i + e_i n_i, e_i bounded by the widths, and the sum of squared second differences is minimised with a
bounded least squares. That is the classic outside-inside-outside line. Minimum curvature is close to
minimum time on tracks like ours; RL is left to find the rest (late apexes, where to brake).

Refinement (concave run). Solved once from the centre line, the line hugs the inside of tight hairpins: there
the centre-line normals cross, and moving points outward spreads them apart, which the squared second
differences count as more bending (ICRA's top hairpin came out at a 0.26 m radius, tighter than the car can
turn). refine_line re-solves REFINE_ITERS times, each round from the previous line resampled every 0.1 m, with
its own normals and the room to the walls measured on the map, never letting any stretch get closer to a wall
than it was. On ICRA that gives the outside-inside-outside hairpin (radius 0.75 m) and a teacher lap of 10.6 s
instead of 12.4 s.

Turn cap (run14, TURN_CAP, off by default). Minimum curvature minimises the total bending, not the sharpest bend, and
even refined it asked for a turn tighter than full lock on 11 % of the generated training tracks (44 % tighter than
0.75 of lock): behaviour cloning and the shaping term taught hairpins the car cannot drive. cap_turns runs more rounds
in which points tighter than the cap count more each round, so the hairpin spreads over all the room there is. The
same fix made pure pursuit finish CDC-TF 2025 and IROS 2024 (../benchmark/README.md). At 0.75 of lock (a 0.76 m turn)
on a sample of validation tracks: lines tighter than lock 7 % -> 0 %, planned laps 0.07 % longer.

Speed plan. v <= sqrt(f * lim(wheel) / |kappa|) where lim is the nominal grip by wheel angle
(contract.nominal_limit) and f a safety factor, then a forward pass with the friction-limited drive
(5.4 - 0.273 v m/s^2) and a backward pass with the throttle-0 brake (4.1 + 0.273 v), both reduced by
the share of grip the corner already uses (friction ellipse).
"""
from __future__ import annotations

import math
import os

import numpy as np

from contract import MAX_STEER, MAX_THROTTLE, WHEELBASE, commands_to_action, nominal_limit

MARGIN = 0.35            # m from the wall to the line's centre (car half width 0.155 + room)
REFINE_ITERS = 8         # 0 = Rubi's single solve from the centre line
REFINE_BUFFER = 0.08     # extra room kept while refining, so the line still clears MARGIN after resampling
V_PER_THR = 24.4         # settled speed per unit throttle (twin and AutoDRIVE)
LOOK_RADIUS = 1.2        # lookahead never past this x the tightest radius in the next 1.5 m (0 = off; hairpins, run4)
A_DRIVE, A_BRAKE, DRAG = 5.4, 4.1, 0.273
# Turn cap (run14): no turn of the line tighter than this share of full lock (cap_turns; 0 = off, as up to run13).
# Set it with the environment variable TEACHER_TURN_CAP (train.py --teacher-cap), so worker processes inherit it.
TURN_CAP = float(os.environ.get('TEACHER_TURN_CAP', '0') or 0)
# Slowing at forks (run17, off by default). On tracks with dead ends or divider ends, the speed plan leaves at least
# FORK_SLOW seconds between first seeing a trap is closed (LiDAR, from the line) and reaching its mouth, never below
# FORK_V_MIN (track_bank/visible_pockets.fork_speed_caps). The teacher knows the map, so without this it never slows
# where a driver without one must. Set it with TEACHER_FORK_SLOW (train.py --teacher-fork-slow), like TURN_CAP.
FORK_SLOW = float(os.environ.get('TEACHER_FORK_SLOW', '0') or 0)
FORK_V_MIN = 1.5


def bounded_least_squares(A, b, lo, hi, tol=1e-9, max_iter=60):
    """min |A x - b|^2 with lo <= x <= hi, for a sparse A (primal-dual interior point, one sparse solve per step).
    scipy's lsq_linear solves the same problem but took over a minute per track: its inner solver converges slowly on
    second differences and often stopped at the iteration limit."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    H, g = (A.T @ A).tocsc(), -(A.T @ b)
    x = 0.5 * (lo + hi)
    scale = max(1e-6, float(np.abs(H @ x + g).max()))
    zl, zu = np.full(len(x), scale), np.full(len(x), scale)                  # pressure against each bound
    for _ in range(max_iter):
        sl, su = x - lo, hi - x
        grad = H @ x + g - zl + zu
        gap = float(zl @ sl + zu @ su) / (2 * len(x))
        if gap < tol * scale and np.abs(grad).max() < tol * scale:
            break
        K = splu(H + diags(zl / sl + zu / su, format='csc'))

        def direction(mu, corr_l=0.0, corr_u=0.0):
            dx = K.solve(-grad + (mu - corr_l) / sl - zl - (mu - corr_u) / su + zu)
            return dx, (mu - corr_l) / sl - zl - zl / sl * dx, (mu - corr_u) / su - zu + zu / su * dx

        def longest(dx, dl, du):                                             # largest step that keeps all positive
            r = [1.0]
            for v, d in ((sl, dx), (su, -dx), (zl, dl), (zu, du)):
                neg = d < 0
                if neg.any():
                    r.append(float((-v[neg] / d[neg]).min()))
            return min(r)
        dx, dl, du = direction(0.0)                                          # predictor, then corrector (Mehrotra)
        a = longest(dx, dl, du)
        ahead = float((zl + a * dl) @ (sl + a * dx) + (zu + a * du) @ (su - a * dx)) / (2 * len(x))
        dx, dl, du = direction(gap * (ahead / gap) ** 3, dx * dl, -dx * du)
        a = 0.995 * longest(dx, dl, du)
        x, zl, zu = x + a * dx, zl + a * dl, zu + a * du
    return np.clip(x, lo, hi)


def min_curvature_offsets(cx, cy, wr, wl, step=2, margin=MARGIN):
    """Lateral offsets e (m, + left) of the minimum-curvature line at every centre-line point."""
    from scipy.sparse import lil_matrix
    idx = np.arange(0, len(cx), step)
    n = len(idx)
    px, py = cx[idx], cy[idx]
    t = np.stack([np.roll(px, -1) - np.roll(px, 1), np.roll(py, -1) - np.roll(py, 1)], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nx, ny = -t[:, 1], t[:, 0]
    A = lil_matrix((2 * n, n))
    b = np.zeros(2 * n)
    for i in range(n):
        im, ip = (i - 1) % n, (i + 1) % n
        for comp, nn, pp in ((0, nx, px), (1, ny, py)):
            r = 2 * i + comp
            A[r, im] += nn[im]
            A[r, i] += -2 * nn[i]
            A[r, ip] += nn[ip]
            b[r] = -(pp[ip] - 2 * pp[i] + pp[im])
    lo = -(wr[idx] - margin)
    hi = wl[idx] - margin
    bad = lo > hi                                                      # narrower than 2 x margin: stay central
    lo[bad], hi[bad] = -0.01, 0.01
    x = bounded_least_squares(A.tocsc(), b, lo, hi)
    e = np.interp(np.arange(len(cx)), np.append(idx, len(cx)), np.append(x, x[0]))
    return e


def resample_closed(xy, ds):
    """Closed polyline resampled at (almost exactly) ds spacing."""
    q = np.vstack([xy, xy[:1]])
    sd = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = np.arange(0, sd[-1] - 1e-9, sd[-1] / round(sd[-1] / ds))
    return np.stack([np.interp(t, sd, q[:, 0]), np.interp(t, sd, q[:, 1])], 1)


def edt_at(track, xy):
    r = ((xy[:, 1] - track.oy) / track.res).astype(int)
    c = ((xy[:, 0] - track.ox) / track.res).astype(int)
    return track.edt[np.clip(r, 0, track.edt.shape[0] - 1), np.clip(c, 0, track.edt.shape[1] - 1)]


def room(track, xy, nrm, clearance, reach=3.0, h=0.02):
    """Distance each point can move along +nrm (left) and -nrm (right) and keep `clearance` from every wall."""
    e = np.arange(h, reach, h)
    out = []
    for sgn in (1, -1):
        p = xy[:, None, :] + sgn * e[None, :, None] * nrm[:, None, :]
        good = edt_at(track, p.reshape(-1, 2)).reshape(p.shape[:2]) >= clearance
        first_bad = np.where(good.all(1), len(e), np.argmin(good, 1))
        out.append(np.where(first_bad > 0, e[np.maximum(first_bad - 1, 0)], 0.0))
    return out[0], out[1]


def refine_line(track, xy, margin=MARGIN, iters=REFINE_ITERS, buffer=REFINE_BUFFER, ds=0.1):
    """Re-solve the minimum-curvature line from itself (see the module docstring)."""
    xy = resample_closed(xy, ds)
    for _ in range(iters):
        tg = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
        wl, wr = room(track, xy, nrm, margin + buffer)
        wl, wr = np.maximum(wl, 0.01), np.maximum(wr, 0.01)
        # min_curvature_offsets takes widths to the wall and subtracts margin; pass room + margin
        e = min_curvature_offsets(xy[:, 0], xy[:, 1], wr + margin, wl + margin, step=1, margin=margin)
        floor = np.minimum(margin, edt_at(track, xy)) - 1e-3                # never closer to a wall than before
        keep = np.ones(len(xy))
        for _ in range(6):
            bad = edt_at(track, xy + (keep * e)[:, None] * nrm) < floor
            if not bad.any():
                break
            w = np.convolve(np.r_[bad[-6:], bad, bad[:6]].astype(float), np.hanning(13), 'same')[6:-6]
            keep = np.clip(keep - np.minimum(1, w), 0, 1)                 # pull the offending stretch back
        moved = xy + (keep * e)[:, None] * nrm
        if (edt_at(track, moved) < floor).any():
            break
        xy = resample_closed(moved, ds)
    return xy


K_LOCK = math.tan(MAX_STEER) / WHEELBASE        # curvature at full lock, 1.75 /m (a 0.57 m turn)


def curvature(xy):
    """|curvature| over +-0.3 m, as speed_plan measures it."""
    a, b, c = np.roll(xy, 3, 0), xy, np.roll(xy, -3, 0)
    cr = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return 2 * np.abs(cr) / np.maximum(1e-9, np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1)
                                       * np.linalg.norm(c - a, axis=1))


def weighted_offsets(px, py, lo, hi, w):
    """min_curvature_offsets (step 1, bounds given directly) with a weight on each point's second difference."""
    from scipy.sparse import csc_matrix
    n = len(px)
    t = np.stack([np.roll(px, -1) - np.roll(px, 1), np.roll(py, -1) - np.roll(py, 1)], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    i = np.arange(n)
    im, ip, sw = (i - 1) % n, (i + 1) % n, np.sqrt(w)
    rows, cols, vals = [], [], []
    b = np.zeros(2 * n)
    for comp, pp in ((0, px), (1, py)):
        r = 2 * i + comp
        rows += [r, r, r]
        cols += [im, i, ip]
        vals += [sw * nrm[im, comp], -2 * sw * nrm[i, comp], sw * nrm[ip, comp]]
        b[r] = -sw * (pp[ip] - 2 * pp + pp[im])
    A = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, n))
    return bounded_least_squares(A, b, lo, hi)


def cap_turns(track, xy, kcap, rounds=30, margin=MARGIN, buffer=REFINE_BUFFER, stop_early=True, fixed_floor=True):
    """Turn cap: more refine rounds (as refine_line, never closer to a wall than before) in which the points tighter
    than kcap count more and more (iteratively reweighted minimum curvature), so a hairpin spreads over all the room
    there is. Minimum curvature minimises the total bending, not the sharpest bend: alone it asked for turns tighter
    than the car can make on 11 % of the training tracks and on two test tracks. stop_early ends the rounds once no
    turn is tighter than kcap (the benchmark's lines were made with all 30 rounds). fixed_floor: no point may get closer
    to a wall than the nearest point of the line it started from (at most margin). Without it (the benchmark's lines)
    each round may only not get closer than the round before, and on generated tracks resampling let that creep 4 to
    9 cm toward pointed wall tips over 30 rounds, and the teacher clipped them."""
    if fixed_floor:
        from scipy.spatial import cKDTree
        x0 = resample_closed(xy, 0.1)
        ref, ref_floor = cKDTree(x0), np.minimum(margin, edt_at(track, x0)) - 1e-3
    w = np.ones(len(xy))
    for _ in range(rounds):
        xy = resample_closed(xy, 0.1)
        k = curvature(xy)
        if stop_early and k.max() <= kcap:
            break
        if len(w) != len(xy):
            w = np.ones(len(xy))
        w = np.maximum(1.0, w * np.clip((k / kcap) ** 4, 1.0, 50.0))
        w = np.convolve(np.r_[w[-10:], w, w[:10]], np.hanning(9) / np.hanning(9).sum(), 'same')[10:-10]
        tg = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
        wl, wr = room(track, xy, nrm, margin + buffer)
        e = weighted_offsets(xy[:, 0], xy[:, 1], -np.maximum(wr, 0.01), np.maximum(wl, 0.01), w)
        floor = ref_floor[ref.query(xy)[1]] if fixed_floor else np.minimum(margin, edt_at(track, xy)) - 1e-3
        keep = np.ones(len(xy))
        for _ in range(8):                                                   # pull offending stretches back
            bad = edt_at(track, xy + (keep * e)[:, None] * nrm) < floor
            if not bad.any():
                break
            wb = np.convolve(np.r_[bad[-6:], bad, bad[:6]].astype(float), np.hanning(13), 'same')[6:-6]
            keep = np.clip(keep - np.minimum(1, wb), 0, 1)
        moved = xy + (keep * e)[:, None] * nrm
        if (edt_at(track, moved) < floor).any():
            break
        xy = moved
    return resample_closed(xy, 0.1)


def centre_offsets(track, xy):
    """The line's lateral offset at every centre-line index, as track.project measures the car's (for shaping)."""
    acc, cnt = np.zeros(track.n), np.zeros(track.n)
    i = None
    for x, y in xy:
        _, ey, i = track.project(x, y, i)
        acc[i] += ey
        cnt[i] += 1
    have = np.flatnonzero(cnt)
    vals = acc[have] / cnt[have]
    return np.interp(np.arange(track.n), np.r_[have - track.n, have, have + track.n], np.tile(vals, 3))


def speed_plan(xy, safety=0.85, v_top=0.32 * V_PER_THR, cap=None):
    """Planned speed along a closed line (points 0.1 m apart), at most `cap` (an array) where given."""
    a, m, z = np.roll(xy, 3, 0), xy, np.roll(xy, -3, 0)
    cross = (m - a)[:, 0] * (z - a)[:, 1] - (m - a)[:, 1] * (z - a)[:, 0]
    k = 2 * np.abs(cross) / np.maximum(1e-9, np.linalg.norm(m - a, axis=1) * np.linalg.norm(z - m, axis=1)
                                       * np.linalg.norm(z - a, axis=1))
    wheel = np.arctan(WHEELBASE * k)
    lim = np.array([safety * nominal_limit(w) for w in wheel])
    v = np.minimum(v_top, np.sqrt(lim / np.maximum(k, 1e-6)))
    if cap is not None:
        v = np.minimum(v, cap)
    ds = np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)
    n = len(xy)
    for _ in range(2):
        for i in range(n):                                             # accelerate
            j = (i + 1) % n
            use = min(1.0, v[i] ** 2 * k[i] / lim[i])
            acc = max(0.0, (A_DRIVE - DRAG * v[i]) * math.sqrt(max(0.0, 1 - use ** 2)))
            v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2 * acc * ds[i]))
        for i in range(n - 1, -1, -1):                                # brake
            j = (i + 1) % n
            use = min(1.0, v[j] ** 2 * k[j] / lim[j])
            dec = (A_BRAKE + DRAG * v[j]) * math.sqrt(max(0.05, 1 - use ** 2))
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * dec * ds[i]))
    return v, k


class Teacher:
    """Race line, speed plan and pure pursuit for one RaceTrack (any variant)."""

    def __init__(self, track, safety=0.85, margin=MARGIN, cache_dir=None):
        self.track = track
        self.ey = None
        path = None
        if cache_dir:                                      # workers share the optimised line through a file
            os.makedirs(cache_dir, exist_ok=True)
            path = os.path.join(cache_dir, f'{track.name}_n{track.n}_m{margin:.2f}.npy')
            if os.path.isfile(path):
                try:
                    self.ey = np.load(path)
                except (OSError, ValueError):
                    self.ey = None
        if self.ey is None or len(self.ey) != track.n:
            self.ey = min_curvature_offsets(track.cx, track.cy, track.wr, track.wl, margin=margin)
            if path:
                tmp = path + f'.{os.getpid()}.npy'
                np.save(tmp, self.ey)
                os.replace(tmp, path)
        lx = track.cx - self.ey * track.ty
        ly = track.cy + self.ey * track.tx
        xy = np.stack([lx, ly], 1)
        if REFINE_ITERS:
            rpath = path and path.replace('.npy', f'_it{REFINE_ITERS}.npz')
            ref = None
            if rpath and os.path.isfile(rpath):
                try:
                    z = np.load(rpath)
                    ref = (z['xy'], z['ey']) if len(z['ey']) == track.n else None
                except (OSError, ValueError, KeyError):
                    ref = None
            if ref is None:
                rxy = refine_line(track, xy, margin)
                ref = (rxy, centre_offsets(track, rxy))
                if rpath:
                    tmp = rpath + f'.{os.getpid()}.npz'
                    np.savez(tmp, xy=ref[0], ey=ref[1])
                    os.replace(tmp, rpath)
            xy, self.ey = ref
        if TURN_CAP:                                       # turn cap on top of the refined line, cached alike
            cpath = path and path.replace('.npy', f'_it{REFINE_ITERS}_cap{TURN_CAP:.2f}.npz')
            ref = None
            if cpath and os.path.isfile(cpath):
                try:
                    z = np.load(cpath)
                    ref = (z['xy'], z['ey']) if len(z['ey']) == track.n else None
                except (OSError, ValueError, KeyError):
                    ref = None
            if ref is None:
                cxy = cap_turns(track, xy, TURN_CAP * K_LOCK)
                ref = (cxy, centre_offsets(track, cxy))
                if cpath:
                    tmp = cpath + f'.{os.getpid()}.npz'
                    np.savez(tmp, xy=ref[0], ey=ref[1])
                    os.replace(tmp, cpath)
            xy, self.ey = ref
        # resample the line itself every 0.1 m
        q = np.vstack([xy, xy[:1]])
        sd = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        t = np.arange(0, sd[-1] - 1e-9, 0.1)
        self.xy = np.stack([np.interp(t, sd, q[:, 0]), np.interp(t, sd, q[:, 1])], 1)
        self.s = t
        self.length = float(sd[-1])
        cap = None
        if FORK_SLOW:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'track_bank'))
            import visible_pockets
            if visible_pockets.is_trap_track(track):
                cap = visible_pockets.fork_speed_caps(track, self.xy, FORK_SLOW, FORK_V_MIN)
        self.v, self.k = speed_plan(self.xy, safety, cap=cap)
        self.lap_time = float(np.sum(0.1 / np.maximum(self.v, 0.1)))
        self._i = None

    def ey_at(self, i_centre: int) -> float:
        """Teacher's lateral offset at a centre-line index (for the shaping term)."""
        return float(self.ey[i_centre % len(self.ey)])

    def reset(self):
        self._i = None

    def commands(self, x, y, yaw, v, speed_scale=1.0):
        """Pure pursuit on the teacher line: (steering_command, throttle_command). Lookahead 0.5 m + 0.25 s
        of travel, as the club's pure pursuit, shortened before tight bends (LOOK_RADIUS): a lookahead longer than
        the bend's radius aims across the inside of a hairpin and clipped its wall on 30 entries at 85 % speed."""
        n = len(self.xy)
        if self._i is None:
            d2 = (self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2
            idx = np.arange(n)
        else:
            idx = np.arange(self._i - 30, self._i + 31) % n
            d2 = (self.xy[idx, 0] - x) ** 2 + (self.xy[idx, 1] - y) ** 2
        i = int(idx[int(np.argmin(d2))])
        self._i = i
        la = 0.5 + 0.25 * max(0.0, v)
        if LOOK_RADIUS:
            kmax = float(np.max(self.k[np.arange(i, i + 15) % n]))
            la = max(0.25, min(la, LOOK_RADIUS / max(kmax, 1e-6)))
        tx, ty = self.xy[int((i + round(la / 0.1)) % n)]
        dx, dy = tx - x, ty - y
        xc, yc = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        steer = math.atan(2.0 * yc / max(1e-6, xc * xc + yc * yc) * WHEELBASE) / MAX_STEER
        # look a little ahead for the speed target (delays)
        target = speed_scale * float(self.v[int((i + round(0.15 * max(v, 1.0) / 0.1)) % n)])
        thr = 0.0 if v > target + 0.4 else min(MAX_THROTTLE, target / V_PER_THR)
        return float(np.clip(steer, -1.0, 1.0)), float(thr)

    def action(self, x, y, yaw, v, use_envelope=True, speed_scale=1.0):
        steer, thr = self.commands(x, y, yaw, v, speed_scale)
        return commands_to_action(steer, thr, v, use_envelope)
