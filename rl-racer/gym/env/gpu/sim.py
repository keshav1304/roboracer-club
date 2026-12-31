"""Host side of the batched physics and LiDAR: packing tracks, command queues, exact timing, launching the kernels.

    pack = TrackPack([track_a, track_b], wall_margin=0.045, device='cpu')     # tracks.RaceTrack objects
    phys = BatchPhysics(n_cars, pack, device='cpu')
    phys.reset(np.arange(n_cars), params, x, y, yaw, speed, track_ids)        # params: vehicle.sample_params rows
    phys.command(np.arange(n_cars), steer_cmd, thr_cmd)                       # AutoDRIVE units, arrive after delays
    res = phys.step(dt, t_obs)        # dict of numpy arrays: wall, slide, spin flags, snapshot, outputs
    lidar = BatchLidar(pack); ranges = lidar.scan(pose_xyyaw, track_ids)    # [cars, 1081]
    mean_bins, min_bins = lidar.pool(ranges, noise, dropout, seed)          # [cars, 108] each

Timing is exact. The CPU car's clock is a float64 sum of 0.25 ms sub-steps from 0 at reset, so after k sub-steps it
reads time_table()[k] on every car. Every comparison the CPU makes against that clock (a command arrives once
t >= t_sent + delay, a segment runs while t < t_end - 1e-9, the empirical slide trigger, the slide-time sums against
race_env_v2.SLIDE_TIME) is done here with the same float64 numbers, turned into whole sub-step counts that the kernel
only compares integers against.

Stage 1 keeps the bookkeeping in numpy (simple, and what the tests need). Stage 2 moves it to torch tensors on the
device; the arithmetic stays the same (torch.searchsorted on the same table).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                   # env/: contract, vehicle, tracks

import contract as C                                        # noqa: E402
import vehicle as V                                         # noqa: E402

from kernels import (EV_SLOTS, NOUT, NPG, NSG, OUT_BETA, OUT_COL, OUT_NSF1, OUT_NSF2, OUT_NSR1,  # noqa: E402
                     OUT_NSR2, lidar_scan, lidar_scan64, physics_step, pool_scan)

_T = None


def time_table(seconds: float = 900.0) -> np.ndarray:
    """time_table()[k] = the CPU car's clock after k sub-steps (0.0 plus DT_PHYS k times, in float64, in order)."""
    global _T
    n = int(seconds / V.DT_PHYS) + 2
    if _T is None or len(_T) < n:
        t = np.empty(n)
        t[0] = 0.0
        np.cumsum(np.full(n - 1, V.DT_PHYS), out=t[1:])     # add.accumulate is a sequential sum, like the CPU loop
        _T = t
    return _T


def first_at_least(values) -> np.ndarray:
    """Smallest k with time_table()[k] >= value, per value."""
    return np.searchsorted(time_table(), np.asarray(values, np.float64), side='left').astype(np.int64)


class TrackPack:
    """Several tracks' grids in one flat array each, for the kernels. dt is the LiDAR's distance field (float32 copy of
    ScanSimulator2D.dt); wall is 1 where the physics sees a wall (the CPU's edt - wall_margin <= 0, in float64)."""

    def __init__(self, tracks, wall_margin: float = 0.0, device: str = 'cpu', lidar64: bool = False):
        self.tracks, self.wall_margin, self.device = list(tracks), float(wall_margin), device
        offs, hs, ws, dts, walls = [], [], [], [], []
        off = 0
        for tr in self.tracks:
            H, W = tr.edt.shape
            offs.append(off)
            hs.append(H)
            ws.append(W)
            dts.append(np.asarray(tr.scanner.dt, np.float32).ravel())
            ed = tr.edt - self.wall_margin if self.wall_margin else tr.edt
            walls.append((ed <= 0.0).astype(np.uint8).ravel())
            off += H * W
        f = lambda a, t: wp.array(np.asarray(a, t), device=device)     # noqa: E731
        self.dt = f(np.concatenate(dts), np.float32)
        self.wall = f(np.concatenate(walls), np.uint8)
        self.off, self.h, self.w = f(offs, np.int32), f(hs, np.int32), f(ws, np.int32)
        self.ox = f([tr.ox for tr in self.tracks], np.float32)
        self.oy = f([tr.oy for tr in self.tracks], np.float32)
        self.res = f([tr.res for tr in self.tracks], np.float32)
        self.cells = off
        self.lidar64 = lidar64
        if lidar64:                                             # for BatchLidar(precision='f64')
            self.dt64 = f(np.concatenate([np.asarray(tr.scanner.dt, np.float64).ravel() for tr in self.tracks]), np.float64)
            self.ox64 = f([tr.ox for tr in self.tracks], np.float64)
            self.oy64 = f([tr.oy for tr in self.tracks], np.float64)
            self.res64 = f([tr.res for tr in self.tracks], np.float64)


def gpu_params(p64: np.ndarray) -> np.ndarray:
    """vehicle parameter rows [cars, 43] (float64) -> the kernel's rows [cars, NPG] (float32) with the extras."""
    p64 = np.atleast_2d(p64)
    out = np.zeros((len(p64), NPG), np.float32)
    out[:, :V.NP] = p64
    out[:, 43] = first_at_least(p64[:, V.IDX['e_slide_trig']])          # S_OVER >= trig, in sub-steps
    out[:, 44] = np.degrees(p64[:, V.IDX['max_steer']])
    out[:, 45] = np.degrees(p64[:, V.IDX['steer_rate']])
    return out


class BatchPhysics:
    """n cars, each with its own parameters, track, command queues and clock."""

    def __init__(self, n: int, pack: TrackPack, device: str = 'cpu', kahan: bool = True, check_walls: bool = True):
        self.n, self.pack, self.device = n, pack, device
        self.kahan, self.check_walls = int(kahan), int(check_walls)
        z = lambda shape, t: wp.zeros(shape, dtype=t, device=device)    # noqa: E731
        self.st = z((n, NSG), wp.float32)
        self.prm = z((n, NPG), wp.float32)
        self.kabs = z(n, wp.int32)
        self.ev_s_k, self.ev_t_k = z((n, EV_SLOTS), wp.int32), z((n, EV_SLOTS), wp.int32)
        self.ev_s_v, self.ev_t_v = z((n, EV_SLOTS), wp.float32), z((n, EV_SLOTS), wp.float32)
        self.ev_s_head, self.ev_s_tail = z(n, wp.int32), z(n, wp.int32)
        self.ev_t_head, self.ev_t_tail = z(n, wp.int32), z(n, wp.int32)
        self.act = z((n, 2), wp.float32)
        self.n1, self.n2 = z(n, wp.int32), z(n, wp.int32)
        self.track = z(n, wp.int32)
        self.out = z((n, NOUT), wp.float32)
        self.snap = z((n, 4), wp.float32)
        # host mirrors (Stage 1 bookkeeping)
        self.p64 = np.tile(V.nominal_params(), (n, 1))
        self.k_host = np.zeros(n, np.int64)

    # -- host <-> device helpers
    def _get(self, a):
        return a.numpy()

    def _set(self, a, idx, val):
        h = a.numpy()
        h[idx] = val
        a.assign(h)

    def reset(self, idx, params, x, y, yaw, speed=0.0, track=0, wheel=0.0):
        """vehicle.Car.reset for the cars in idx: x, y is the rear axle; the state is kept at the centre of mass."""
        idx = np.atleast_1d(np.asarray(idx))
        m = len(idx)
        params = np.atleast_2d(np.asarray(params, np.float64))
        b = lambda v: np.broadcast_to(np.asarray(v, np.float64), (m,)).copy()   # noqa: E731
        x, y, yaw, speed, wheel = b(x), b(y), b(yaw), b(speed), b(wheel)
        self.p64[idx] = params
        self._set(self.prm, idx, gpu_params(params))
        lr = params[:, V.IDX['lr']]
        s = np.zeros((m, NSG), np.float32)
        s[:, 0] = x + lr * np.cos(yaw)                      # float64 on the host, then rounded, as the CPU's start
        s[:, 1] = y + lr * np.sin(yaw)
        s[:, 2] = yaw
        s[:, 3] = speed
        s[:, 6] = -np.degrees(wheel)
        self._set(self.st, idx, s)
        self._set(self.kabs, idx, 0)
        self.k_host[idx] = 0
        a = np.zeros((m, 2), np.float32)
        a[:, 0] = wheel / params[:, V.IDX['max_steer']]
        self._set(self.act, idx, a)
        for h in (self.ev_s_head, self.ev_s_tail, self.ev_t_head, self.ev_t_tail):
            self._set(h, idx, 0)
        self._set(self.track, idx, np.broadcast_to(np.asarray(track, np.int32), (m,)))

    def command(self, idx, steer_cmd, thr_cmd):
        """vehicle.Car.command: sent now, they take effect delay_s / delay_t later."""
        idx = np.atleast_1d(np.asarray(idx))
        m = len(idx)
        steer = np.clip(np.broadcast_to(np.asarray(steer_cmd, np.float64), (m,)), -1.0, 1.0)
        thr = np.clip(np.broadcast_to(np.asarray(thr_cmd, np.float64), (m,)), 0.0, 1.0)
        t_now = time_table()[self.k_host[idx]]
        for (ek, ev, head, tail, col, val) in ((self.ev_s_k, self.ev_s_v, self.ev_s_head, self.ev_s_tail, 'delay_s', steer),
                                               (self.ev_t_k, self.ev_t_v, self.ev_t_head, self.ev_t_tail, 'delay_t', thr)):
            k_act = first_at_least(t_now + self.p64[idx, V.IDX[col]])
            tl, hd = tail.numpy(), head.numpy()
            if np.any(tl[idx] - hd[idx] >= EV_SLOTS):
                raise RuntimeError('command queue full: more than EV_SLOTS commands pending')
            slot = tl[idx] % EV_SLOTS
            K, Vv = ek.numpy(), ev.numpy()
            K[idx, slot] = k_act
            Vv[idx, slot] = val
            ek.assign(K)
            ev.assign(Vv)
            tl[idx] += 1
            tail.assign(tl)

    def step(self, dt, t_obs):
        """One control step of every car: physics up to t_obs (snapshot), then to dt, as RaceEnvV2._advance."""
        dt = np.broadcast_to(np.asarray(dt, np.float64), (self.n,))
        t_obs = np.broadcast_to(np.asarray(t_obs, np.float64), (self.n,))
        T = time_table()
        k0 = self.k_host
        k1 = np.maximum(first_at_least(T[k0] + t_obs - 1e-9), k0)
        rest = dt - t_obs
        k2 = np.where(dt > t_obs, np.maximum(first_at_least(T[k1] + rest - 1e-9), k1), k1)
        self.n1.assign((k1 - k0).astype(np.int32))
        self.n2.assign((k2 - k1).astype(np.int32))
        wp.launch(physics_step, dim=self.n, device=self.device,
                  inputs=[self.st, self.prm, self.kabs, self.ev_s_k, self.ev_s_v, self.ev_s_head, self.ev_s_tail,
                          self.ev_t_k, self.ev_t_v, self.ev_t_head, self.ev_t_tail, self.act, self.n1, self.n2,
                          self.track, self.pack.wall, self.pack.off, self.pack.h, self.pack.w, self.pack.ox,
                          self.pack.oy, self.pack.res, self.check_walls, self.kahan, self.out, self.snap])
        out = self.out.numpy().copy()             # on Warp's CPU device numpy() is a view: copy
        self.k_host = self.kabs.numpy().astype(np.int64)
        tsf = T[out[:, OUT_NSF1].astype(np.int64)] + T[out[:, OUT_NSF2].astype(np.int64)]
        tsr = T[out[:, OUT_NSR1].astype(np.int64)] + T[out[:, OUT_NSR2].astype(np.int64)]
        return dict(out=out, snap=self.snap.numpy().copy(), wall=out[:, OUT_COL] > 0,
                    slide=(tsf > 0.05) | (tsr > 0.05),                # race_env_v2.SLIDE_TIME
                    spin=out[:, OUT_BETA] > math.radians(15.0),        # race_env_v2.SPIN_BETA
                    tsf=tsf, tsr=tsr, t=T[self.k_host])

    def state(self) -> np.ndarray:
        return self.st.numpy().copy()


class BatchLidar:
    """ScanSimulator2D on the packed tracks: same beams, same sine table, same stopping rule."""

    def __init__(self, pack: TrackPack, num_beams: int = C.NUM_BEAMS, fov: float = C.FOV,
                 max_range: float = C.MAX_RANGE, eps: float = 0.0001, theta_dis: int = 2000, max_iter: int = 10000,
                 precision: str = 'f32'):
        assert precision in ('f32', 'f64'), precision
        assert precision == 'f32' or pack.lidar64, "precision='f64' needs TrackPack(..., lidar64=True)"
        self.pack, self.device, self.precision = pack, pack.device, precision
        self.num_beams, self.max_range, self.eps, self.theta_dis = num_beams, max_range, eps, theta_dis
        self.angle_min = -fov / 2.0
        self.theta_inc = theta_dis * (fov / (num_beams - 1)) / (2.0 * np.pi)
        theta = np.linspace(0.0, 2 * np.pi, num=theta_dis)
        dtp = np.float64 if precision == 'f64' else np.float32
        self.sines = wp.array(np.sin(theta).astype(dtp), device=self.device)
        self.cosines = wp.array(np.cos(theta).astype(dtp), device=self.device)
        self.max_iter = max_iter
        self._buf = {}

    def _bufs(self, n):
        """Output buffers for n cars: views of the first n rows of buffers sized to the next power of two, so the many
        different batch sizes of masked resets reuse a few allocations. A later call of the same capacity overwrites
        them: copy what you keep."""
        cap = 1 << max(0, int(n - 1).bit_length())
        if cap not in self._buf:
            d = self.device
            self._buf[cap] = (wp.zeros((cap, self.num_beams), dtype=wp.float32, device=d),
                              wp.zeros((cap, self.num_beams), dtype=wp.int32, device=d),
                              wp.zeros((cap, C.LIDAR_BINS), dtype=wp.float32, device=d),
                              wp.zeros((cap, C.LIDAR_BINS), dtype=wp.float32, device=d))
        return tuple(b[:n] for b in self._buf[cap])

    def scan_wp(self, pose, track):
        """pose: warp or numpy [cars, 3] (LiDAR x, y, yaw; float64 for precision f64). Returns the warp arrays
        (ranges, iterations)."""
        dtp = np.float64 if self.precision == 'f64' else np.float32
        pose = pose if isinstance(pose, wp.array) else wp.array(np.asarray(pose, dtp), device=self.device)
        track = track if isinstance(track, wp.array) else wp.array(np.asarray(track, np.int32), device=self.device)
        n = pose.shape[0]
        ranges, iters, _, _ = self._bufs(n)
        p = self.pack
        if self.precision == 'f64':
            wp.launch(lidar_scan64, dim=n * self.num_beams, device=self.device, stream=warp_stream(self.device),
                      inputs=[pose, track, p.dt64, p.off, p.h, p.w, p.ox64, p.oy64, p.res64, self.sines, self.cosines,
                              self.num_beams, self.theta_dis, wp.float64(self.angle_min), wp.float64(self.theta_inc),
                              wp.float64(self.eps), wp.float64(self.max_range), self.max_iter, ranges, iters])
        else:
            wp.launch(lidar_scan, dim=n * self.num_beams, device=self.device, stream=warp_stream(self.device),
                      inputs=[pose, track, p.dt, p.off, p.h, p.w, p.ox, p.oy, p.res, self.sines, self.cosines,
                              self.num_beams, self.theta_dis, wp.float64(self.angle_min), wp.float64(self.theta_inc),
                              float(self.eps), float(self.max_range), self.max_iter, ranges, iters])
        return ranges, iters

    def scan(self, pose, track):
        ranges, iters = self.scan_wp(pose, track)
        return ranges.numpy().copy()

    def pool_wp(self, ranges, noise, dropout, seed: int = 0):
        n = ranges.shape[0]
        _, _, mean_b, min_b = self._bufs(n)
        f = lambda a: a if isinstance(a, wp.array) else wp.array(np.broadcast_to(np.asarray(a, np.float32), (n,)).copy(), device=self.device)   # noqa: E731
        ranges = ranges if isinstance(ranges, wp.array) else wp.array(np.asarray(ranges, np.float32), device=self.device)
        wp.launch(pool_scan, dim=n * C.LIDAR_BINS, device=self.device, stream=warp_stream(self.device),
                  inputs=[ranges, self.num_beams, C.LIDAR_BINS, float(self.max_range), f(noise), f(dropout), int(seed),
                          mean_b, min_b])
        return mean_b, min_b

    def pool(self, ranges, noise=0.0, dropout=0.0, seed: int = 0):
        mean_b, min_b = self.pool_wp(ranges, noise, dropout, seed)
        return mean_b.numpy().copy(), min_b.numpy().copy()


# ---- Stage 2: the same, with the bookkeeping in torch tensors on the device ------------------------------------
def torch_device(device: str):
    import torch
    return torch.device('cpu' if device == 'cpu' else device)


def warp_stream(device: str):
    """Launch on torch's current CUDA stream so the two never race (None on the CPU)."""
    if device == 'cpu':
        return None
    import torch
    return wp.stream_from_torch(torch.cuda.current_stream(torch_device(device)))


class TorchPhysics:
    """BatchPhysics with every array a torch tensor on the device (the kernels see them through zero-copy warp views),
    so a control step needs no copy to the host. Same exact timing (torch.searchsorted on the same float64 table)."""

    def __init__(self, n: int, pack: TrackPack, device: str = 'cpu', kahan: bool = True, check_walls: bool = True):
        import torch
        self.torch = torch
        self.n, self.pack, self.device = n, pack, device
        self.td = td = torch_device(device)
        self.kahan, self.check_walls = int(kahan), int(check_walls)
        f32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device=td)   # noqa: E731
        i32 = lambda *s: torch.zeros(*s, dtype=torch.int32, device=td)     # noqa: E731
        self.st, self.prm, self.kabs = f32(n, NSG), f32(n, NPG), i32(n)
        self.ev_k = [i32(n, EV_SLOTS), i32(n, EV_SLOTS)]                   # steering, throttle
        self.ev_v = [f32(n, EV_SLOTS), f32(n, EV_SLOTS)]
        self.ev_head, self.ev_tail = [i32(n), i32(n)], [i32(n), i32(n)]
        self.act, self.n1, self.n2, self.track = f32(n, 2), i32(n), i32(n), i32(n)
        self.out, self.snap = f32(n, NOUT), f32(n, 4)
        self.p64 = torch.as_tensor(np.tile(V.nominal_params(), (n, 1)), dtype=torch.float64, device=td)
        self.T = torch.as_tensor(time_table(), dtype=torch.float64, device=td)
        w = lambda t: wp.from_torch(t)                                     # noqa: E731
        self._inputs = [w(self.st), w(self.prm), w(self.kabs), w(self.ev_k[0]), w(self.ev_v[0]), w(self.ev_head[0]),
                        w(self.ev_tail[0]), w(self.ev_k[1]), w(self.ev_v[1]), w(self.ev_head[1]), w(self.ev_tail[1]),
                        w(self.act), w(self.n1), w(self.n2), w(self.track), pack.wall, pack.off, pack.h, pack.w,
                        pack.ox, pack.oy, pack.res, self.check_walls, self.kahan, w(self.out), w(self.snap)]

    def first_at_least(self, v):
        return self.torch.searchsorted(self.T, v.contiguous(), right=False)

    def gpu_params(self, p64):
        torch = self.torch
        out = torch.zeros(len(p64), NPG, dtype=torch.float32, device=self.td)
        out[:, :V.NP] = p64.float()
        out[:, 43] = self.first_at_least(p64[:, V.IDX['e_slide_trig']]).float()
        out[:, 44] = torch.rad2deg(p64[:, V.IDX['max_steer']]).float()
        out[:, 45] = torch.rad2deg(p64[:, V.IDX['steer_rate']]).float()
        return out

    def reset(self, idx, p64, x, y, yaw, speed, track, wheel=None):
        """vehicle.Car.reset for cars idx (long tensor); everything else float64 tensors of len(idx)."""
        torch = self.torch
        m = len(idx)
        if m == 0:
            return
        wheel = torch.zeros(m, dtype=torch.float64, device=self.td) if wheel is None else wheel
        self.p64[idx] = p64
        self.prm[idx] = self.gpu_params(p64)
        lr = p64[:, V.IDX['lr']]
        s = torch.zeros(m, NSG, dtype=torch.float32, device=self.td)
        s[:, 0] = (x + lr * torch.cos(yaw)).float()
        s[:, 1] = (y + lr * torch.sin(yaw)).float()
        s[:, 2] = yaw.float()
        s[:, 3] = speed.float()
        s[:, 6] = (-torch.rad2deg(wheel)).float()
        self.st[idx] = s
        self.kabs[idx] = 0
        a = torch.zeros(m, 2, dtype=torch.float32, device=self.td)
        a[:, 0] = (wheel / p64[:, V.IDX['max_steer']]).float()
        self.act[idx] = a
        for h in self.ev_head + self.ev_tail:
            h[idx] = 0
        self.track[idx] = track.to(torch.int32)

    def command(self, steer_cmd, thr_cmd, idx=None):
        """vehicle.Car.command for all cars (or idx): float64 tensors."""
        torch = self.torch
        idx = torch.arange(self.n, device=self.td) if idx is None else idx
        vals = (steer_cmd.clamp(-1.0, 1.0), thr_cmd.clamp(0.0, 1.0))
        t_now = self.T[self.kabs[idx].long()]
        for ch, col in ((0, V.IDX['delay_s']), (1, V.IDX['delay_t'])):
            k_act = self.first_at_least(t_now + self.p64[idx, col])
            tail = self.ev_tail[ch][idx]
            slot = (tail % EV_SLOTS).long()
            self.ev_k[ch][idx, slot] = k_act.to(torch.int32)
            self.ev_v[ch][idx, slot] = vals[ch].float()
            self.ev_tail[ch][idx] = tail + 1

    def queue_ok(self) -> bool:
        return bool(((self.ev_tail[0] - self.ev_head[0]).max() <= EV_SLOTS)
                    and ((self.ev_tail[1] - self.ev_head[1]).max() <= EV_SLOTS))

    def step(self, dt, t_obs):
        """dt, t_obs: float64 tensors [n]. Returns a dict of tensors (flags, slide times, clock after the step)."""
        torch = self.torch
        T = self.T
        k0 = self.kabs.long()
        k1 = torch.maximum(self.first_at_least(T[k0] + t_obs - 1e-9), k0)
        k2 = torch.where(dt > t_obs, torch.maximum(self.first_at_least(T[k1] + (dt - t_obs) - 1e-9), k1), k1)
        self.n1.copy_((k1 - k0).to(torch.int32))
        self.n2.copy_((k2 - k1).to(torch.int32))
        wp.launch(physics_step, dim=self.n, inputs=self._inputs, device=self.device, stream=warp_stream(self.device))
        o = self.out
        tsf = T[o[:, OUT_NSF1].long()] + T[o[:, OUT_NSF2].long()]
        tsr = T[o[:, OUT_NSR1].long()] + T[o[:, OUT_NSR2].long()]
        return dict(wall=o[:, OUT_COL] > 0, slide=(tsf > 0.05) | (tsr > 0.05), spin=o[:, OUT_BETA] > math.radians(15.0),
                    tsf=tsf, tsr=tsr, t=T[self.kabs.long()], snap=self.snap, out=o)

    def rear_axle(self):
        """(x, y, yaw, forward speed) of the rear axle now, float64 tensors (vehicle.Car.x / y / yaw / speed)."""
        torch = self.torch
        s = self.st.double()
        lr = self.p64[:, V.IDX['lr']]
        return s[:, 0] - lr * torch.cos(s[:, 2]), s[:, 1] - lr * torch.sin(s[:, 2]), s[:, 2], s[:, 3]
