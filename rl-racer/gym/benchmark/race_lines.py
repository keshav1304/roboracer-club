"""The gym teacher's race line and speed plan for each test track, in AutoDRIVE's world frame: lines/<track>.npz
(xy every 0.1 m, planned speed v, curvature k, planned lap time). The teacher (../env/teacher.py) is the
minimum-curvature line 0.35 m from the walls with a grip-limited speed plan, the driver the policies copy first.

Tracks in tracks_info.TURN_CAP get more refine rounds in which points tighter than that share of full lock count
more (iteratively reweighted minimum curvature), so a hairpin spreads over all the room there is. Minimum curvature
alone minimises the total bending, not the sharpest bend, and on CDC-TF 2025 and IROS 2024 it gave turns of 0.06 to
0.4 m radius; the car's tightest is 0.57 m (30 deg lock, 0.33 m wheelbase).

  python race_lines.py                    # every track
  python race_lines.py iros_2024 cdc_2024
"""
import math, os, sys
import numpy as np

from tracks_info import HERE, TRACKS, TURN_CAP, line_path
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import teacher as T                   # noqa: E402
from contract import MAX_STEER, WHEELBASE   # noqa: E402
from tracks import RaceTrack          # noqa: E402

K_LOCK = math.tan(MAX_STEER) / WHEELBASE


def curvature(xy):
    """|curvature| over +-0.3 m, as the teacher's speed plan measures it."""
    a, b, c = np.roll(xy, 3, 0), xy, np.roll(xy, -3, 0)
    cr = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return 2 * np.abs(cr) / np.maximum(1e-9, np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1)
                                       * np.linalg.norm(c - a, axis=1))


def weighted_offsets(px, py, lo, hi, w):
    """teacher.min_curvature_offsets with a weight on each point's second difference."""
    from scipy.sparse import lil_matrix
    n = len(px)
    t = np.stack([np.roll(px, -1) - np.roll(px, 1), np.roll(py, -1) - np.roll(py, 1)], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nx, ny = -t[:, 1], t[:, 0]
    A = lil_matrix((2 * n, n)); b = np.zeros(2 * n)
    for i in range(n):
        im, ip, sw = (i - 1) % n, (i + 1) % n, math.sqrt(w[i])
        for comp, nn, pp in ((0, nx, px), (1, ny, py)):
            r = 2 * i + comp
            A[r, im] += sw * nn[im]; A[r, i] += -2 * sw * nn[i]; A[r, ip] += sw * nn[ip]
            b[r] = -sw * (pp[ip] - 2 * pp[i] + pp[im])
    return T.bounded_least_squares(A.tocsc(), b, lo, hi)


def cap_turns(track, xy, kcap, rounds=30, margin=T.MARGIN, buffer=T.REFINE_BUFFER):
    """More refine rounds (as teacher.refine_line, never closer to a wall than before) with weights that keep
    growing where the line is tighter than kcap."""
    w = np.ones(len(xy))
    for _ in range(rounds):
        xy = T.resample_closed(xy, 0.1)
        k = curvature(xy)
        if len(w) != len(xy):
            w = np.ones(len(xy))
        w = np.maximum(1.0, w * np.clip((k / kcap) ** 4, 1.0, 50.0))
        w = np.convolve(np.r_[w[-10:], w, w[:10]], np.hanning(9) / np.hanning(9).sum(), 'same')[10:-10]
        tg = np.roll(xy, -1, 0) - np.roll(xy, 1, 0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
        wl, wr = T.room(track, xy, nrm, margin + buffer)
        e = weighted_offsets(xy[:, 0], xy[:, 1], -np.maximum(wr, 0.01), np.maximum(wl, 0.01), w)
        floor = np.minimum(margin, T.edt_at(track, xy)) - 1e-3
        keep = np.ones(len(xy))
        for _ in range(8):                                                   # pull offending stretches back
            bad = T.edt_at(track, xy + (keep * e)[:, None] * nrm) < floor
            if not bad.any():
                break
            wb = np.convolve(np.r_[bad[-6:], bad, bad[:6]].astype(float), np.hanning(13), 'same')[6:-6]
            keep = np.clip(keep - np.minimum(1, wb), 0, 1)
        moved = xy + (keep * e)[:, None] * nrm
        if (T.edt_at(track, moved) < floor).any():
            break
        xy = moved
    return T.resample_closed(xy, 0.1)


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'lines'), exist_ok=True)
    for t in sys.argv[1:] or list(TRACKS):
        track = RaceTrack(TRACKS[t][2])
        te = T.Teacher(track)
        xy, v, k, lap = te.xy, te.v, te.k, te.lap_time
        if t in TURN_CAP:
            xy = cap_turns(track, xy, TURN_CAP[t] * K_LOCK)
            v, k = T.speed_plan(xy)
            lap = float(np.sum(0.1 / np.maximum(v, 0.1)))
        np.savez(line_path(t), xy=xy, v=v, k=k, lap_time=lap)
        print(f'{t}: line {0.1 * len(xy):.1f} m, planned lap {lap:.2f} s, {v.min():.2f}-{v.max():.2f} m/s, '
              f'tightest turn {1 / curvature(xy).max():.2f} m', flush=True)
