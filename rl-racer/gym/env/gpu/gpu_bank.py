"""The packed track bank for the batched env: every track's grids (sim.TrackPack) plus everything the env looks up per
step or per reset, computed once on the CPU and stored as padded torch tensors on the device.

    bank = GpuBank(entries, wall_margin=0.045, device='cpu')   # entries: (folder, mirror, reverse), as bank.py gives them
    bank = GpuBank(tracks=[RaceTrack, ...])                      # or tracks already loaded (with their teachers)

Per track (index t):
  centre line every 0.1 m   cx, cy, tx, ty, s, wr, wl [tracks, n_max] (float64), n [tracks], length [tracks]
  teacher                   tey [tracks, n_max]: the teacher line's lateral offset at each centre index (shaping)
                            line [tracks, m_max, 2], line_v, line_k [tracks, m_max], m [tracks] (teacher.py, for the
                            batched teacher action of Stage 3)
  start pools               rand_pool [tracks, P, 3]: RaceEnvV2.reset's random starts (x, y, yaw) that pass its free
                            check; tip_pool [tracks, P, 4]: its tip starts (x, y, yaw, the line's speed there);
                            fixed [tracks, 3]: the fixed start
Padding repeats the last point, and every lookup is taken modulo the track's own n, so padding is never read.

The pools hold the CPU env's own draws, filtered by its own check, so a start drawn from a pool has the CPU's
distribution (the CPU keeps drawing until a start passes, 50 times at most; the 50th is used even if it fails, which
happens on no track in the bank).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import race_env_v2 as E                                   # noqa: E402
from sim import TrackPack, torch_device                   # noqa: E402


def _random_draws(tr, r, k):
    """k of RaceEnvV2.reset's random-start draws (x, y, yaw) and whether each passes its free check."""
    out, ok = [], []
    for _ in range(k):
        s0 = float(r.uniform(0, tr.length))
        i = int(round(s0 / 0.1)) % tr.n
        ey = float(r.uniform(-1, 1)) * max(0.0, 0.6 * (min(tr.wr[i], tr.wl[i]) - 0.3))
        x, y, yaw, i = tr.pose_at(s0, ey, float(r.uniform(-0.2, 0.2)))
        out.append((x, y, yaw))
        ok.append(_free(tr, x, y, yaw))
    return np.array(out), np.array(ok)


def _tip_draws(tr, r, k, seconds):
    """k of RaceEnvV2._tip_start's draws without the speed share: (x, y, yaw, line speed), and the free check."""
    th = tr.teacher
    n = len(th.xy)
    tips = E.RaceEnvV2._tips(th)
    out, ok = [], []
    for _ in range(k):
        j = int(tips[int(r.integers(len(tips)))])
        back, t = float(r.uniform(*seconds)), 0.0
        while t < back:
            j = (j - 1) % n
            t += 0.1 / max(float(th.v[j]), 0.5)
        dx, dy = th.xy[(j + 1) % n] - th.xy[j - 1]
        yaw = math.atan2(dy, dx) + float(r.uniform(-0.05, 0.05))
        off = float(r.normal(0.0, 0.05))
        x, y = th.xy[j, 0] - off * math.sin(yaw), th.xy[j, 1] + off * math.cos(yaw)
        out.append((x, y, yaw, float(th.v[j])))
        ok.append(_free(tr, x, y, yaw))
    return np.array(out), np.array(ok)


def _free(tr, x, y, yaw):
    return all(tr.free(x + dx, y + dy, 0.2) for dx, dy in ((0, 0), (0.25 * math.cos(yaw), 0.25 * math.sin(yaw)),
                                                           (-0.25 * math.cos(yaw), -0.25 * math.sin(yaw))))


def _pool(draw, tr, r, size):
    pts, ok = draw(tr, r, size * 2)
    good = pts[ok]
    while 0 < len(good) < size:
        more, ok2 = draw(tr, r, size)
        good = np.concatenate([good, more[ok2]])
    if len(good) == 0:                                   # nothing passes: the CPU would use its 50th draw anyway
        good = pts
    return good[:size]


def _pad(rows, width, fill_last=True):
    out = np.empty((len(rows), width) + rows[0].shape[1:], np.float64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
        out[i, len(r):] = r[-1] if fill_last else 0
    return out


class GpuBank:
    def __init__(self, entries=None, tracks=None, wall_margin: float = 0.0, device: str = 'cpu',
                 pool_size: int = 1024, tip_seconds=(2.0, 3.0), seed: int = 0, lidar64: bool = False):
        import torch
        self.device, self.td = device, torch_device(device)
        self.tracks = list(tracks) if tracks is not None else [E.load_track(tuple(e)) for e in entries]
        self.names = [tr.name for tr in self.tracks]
        self.index = {nm: i for i, nm in enumerate(self.names)}
        self.pack = TrackPack(self.tracks, wall_margin, device, lidar64=lidar64)
        f64 = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=self.td)     # noqa: E731
        trs = self.tracks
        nmax = max(tr.n for tr in trs)
        self.n = torch.as_tensor([tr.n for tr in trs], dtype=torch.long, device=self.td)
        self.length = f64([tr.length for tr in trs])
        for k in ('cx', 'cy', 'tx', 'ty', 's', 'wr', 'wl'):
            setattr(self, k, f64(_pad([np.asarray(getattr(tr, k), np.float64) for tr in trs], nmax)))
        self.tey = f64(_pad([np.asarray(tr.teacher.ey, np.float64) for tr in trs], nmax))
        mmax = max(len(tr.teacher.xy) for tr in trs)
        self.m = torch.as_tensor([len(tr.teacher.xy) for tr in trs], dtype=torch.long, device=self.td)
        self.line = f64(_pad([tr.teacher.xy for tr in trs], mmax))
        self.line_v = f64(_pad([tr.teacher.v for tr in trs], mmax))
        self.line_k = f64(_pad([tr.teacher.k for tr in trs], mmax))
        r = np.random.default_rng(seed)
        self.rand_pool = f64(np.stack([_pool(_random_draws, tr, r, pool_size) for tr in trs]))
        self.tip_pool = f64(np.stack([_pool(lambda t, g, k: _tip_draws(t, g, k, tip_seconds), tr, r, pool_size)
                                      for tr in trs]))
        fixed = []
        for tr in trs:
            x, y, yaw, _ = tr.pose_at(E.RaceEnvV2._fixed_start_s(tr))
            fixed.append((x, y, yaw))
        self.fixed = f64(fixed)
        self.pool_size = pool_size

    def __len__(self):
        return len(self.tracks)

    # ---- lookups ----------------------------------------------------------------------------------
    def project(self, t, x, y, i_guess=None, window: int = 60):
        """tracks.RaceTrack.project for many cars at once: (s, ey, index), float64 / long tensors. t: track per car.
        With i_guess, the window of +-window points around it (in that order, first minimum wins, as np.argmin);
        without, the whole centre line."""
        import torch
        n = self.n[t]
        if i_guess is None:
            idx = torch.arange(self.cx.shape[1], device=self.td)[None].expand(len(t), -1)
            valid = idx < n[:, None]
        else:
            idx = (i_guess[:, None] + torch.arange(-window, window + 1, device=self.td)[None]) % n[:, None]
            valid = None
        cx = torch.gather(self.cx[t], 1, idx)
        cy = torch.gather(self.cy[t], 1, idx)
        d2 = (cx - x[:, None]) ** 2 + (cy - y[:, None]) ** 2
        if valid is not None:
            d2 = torch.where(valid, d2, torch.full_like(d2, float('inf')))
        j = torch.argmin(d2, 1)
        i = torch.gather(idx, 1, j[:, None])[:, 0]
        px, py = self.cx[t, i], self.cy[t, i]
        tx, ty = self.tx[t, i], self.ty[t, i]
        dx, dy = x - px, y - py
        along = dx * tx + dy * ty
        ey = -dx * ty + dy * tx
        s = torch.remainder(self.s[t, i] + along, self.length[t])
        return s, ey, i
