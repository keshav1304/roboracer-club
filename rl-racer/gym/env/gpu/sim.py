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

try:                                                        # Warp: the CPU device and CUDA (not needed on 'mps')
    import warp as wp
except ImportError:                                         # pragma: no cover
    wp = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                   # env/: contract, vehicle, tracks

import contract as C                                        # noqa: E402
import vehicle as V                                         # noqa: E402

if wp is not None:
    from kernels import (EV_SLOTS, NOUT, NPG, NSG, OUT_BETA, OUT_COL, OUT_NSF1, OUT_NSF2, OUT_NSR1,  # noqa: E402
                         OUT_NSR2, lidar_scan, lidar_scan64, physics_step, pool_scan)
    import metal_kernels as _MK                                                                       # noqa: E402
    assert (_MK.NSG, _MK.NPG, _MK.NOUT, _MK.EV_SLOTS) == (NSG, NPG, NOUT, EV_SLOTS), 'metal_kernels layouts differ'
else:                                                       # pragma: no cover
    from metal_kernels import EV_SLOTS, NOUT, NPG, NSG                                                # noqa: E402
    OUT_COL, OUT_SF, OUT_SR, OUT_BETA, OUT_NSF1, OUT_NSR1, OUT_NSF2, OUT_NSR2 = range(8)


def is_mps(device) -> bool:
    """The Metal backend (Apple GPUs, through torch MPS) runs for device 'mps'; 'cpu' and 'cuda:N' run Warp."""
    return str(device).startswith('mps')


def _mk():
    import metal_kernels
    return metal_kernels.lib()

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
        self.mps = is_mps(device)
        if self.mps:                                            # torch tensors on the Metal device
            import torch
            if lidar64:
                raise ValueError('lidar64: Metal has no float64 (the float64 LiDAR runs on Warp devices only)')
            f = lambda a, t: torch.as_tensor(np.ascontiguousarray(np.asarray(a, t)), device=device)   # noqa: E731
        else:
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


class _TArr:
    """A torch tensor on 'mps' with the two methods of a Warp array that BatchPhysics uses (numpy, assign)."""

    def __init__(self, t):
        self.t = t
        self.shape = tuple(t.shape)

    def numpy(self):
        return self.t.cpu().numpy().copy()

    def assign(self, h):
        import torch
        self.t.copy_(torch.as_tensor(np.asarray(h), dtype=self.t.dtype))


def sync(device):
    """Wait for the device's queued work (Warp device or torch MPS)."""
    if is_mps(device):
        import torch
        torch.mps.synchronize()
    else:
        wp.synchronize_device(device)


def metal_physics(phys_arrays, pack, check_walls, kahan, n):
    """kernels.physics_step on Metal: phys_arrays = (st, prm, kabs, ev_s_k, ev_s_v, ev_s_head, ev_s_tail, ev_t_k,
    ev_t_v, ev_t_head, ev_t_tail, act, n1, n2, track, out, snap), torch tensors on 'mps'."""
    (st, prm, kabs, esk, esv, esh, est, etk, etv, eth, ett, act, n1, n2, track, out, snap) = phys_arrays
    _mk().physics_step(st, prm, kabs, esk, esv, esh, est, etk, etv, eth, ett, act, n1, n2, track, pack.wall,
                       pack.off, pack.h, pack.w, pack.ox, pack.oy, pack.res, int(check_walls), int(kahan), int(n),
                       out, snap, threads=int(n))


class BatchPhysics:
    """n cars, each with its own parameters, track, command queues and clock."""

    def __init__(self, n: int, pack: TrackPack, device: str = 'cpu', kahan: bool = True, check_walls: bool = True):
        self.n, self.pack, self.device = n, pack, device
        self.kahan, self.check_walls = int(kahan), int(check_walls)
        self.mps = is_mps(device)
        if self.mps:
            import torch
            dt = {'f32': torch.float32, 'i32': torch.int32}
            z = lambda shape, t: _TArr(torch.zeros(shape, dtype=dt[t], device=device))   # noqa: E731
            F32, I32 = 'f32', 'i32'
        else:
            z = lambda shape, t: wp.zeros(shape, dtype=t, device=device)    # noqa: E731
            F32, I32 = wp.float32, wp.int32
        self.st = z((n, NSG), F32)
        self.prm = z((n, NPG), F32)
        self.kabs = z(n, I32)
        self.ev_s_k, self.ev_t_k = z((n, EV_SLOTS), I32), z((n, EV_SLOTS), I32)
        self.ev_s_v, self.ev_t_v = z((n, EV_SLOTS), F32), z((n, EV_SLOTS), F32)
        self.ev_s_head, self.ev_s_tail = z(n, I32), z(n, I32)
        self.ev_t_head, self.ev_t_tail = z(n, I32), z(n, I32)
        self.act = z((n, 2), F32)
        self.n1, self.n2 = z(n, I32), z(n, I32)
        self.track = z(n, I32)
        self.out = z((n, NOUT), F32)
        self.snap = z((n, 4), F32)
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
        self.kernel_step()
        out = self.out.numpy().copy()             # on Warp's CPU device numpy() is a view: copy
        self.k_host = self.kabs.numpy().astype(np.int64)
        tsf = T[out[:, OUT_NSF1].astype(np.int64)] + T[out[:, OUT_NSF2].astype(np.int64)]
        tsr = T[out[:, OUT_NSR1].astype(np.int64)] + T[out[:, OUT_NSR2].astype(np.int64)]
        return dict(out=out, snap=self.snap.numpy().copy(), wall=out[:, OUT_COL] > 0,
                    slide=(tsf > 0.05) | (tsr > 0.05),                # race_env_v2.SLIDE_TIME
                    spin=out[:, OUT_BETA] > math.radians(15.0),        # race_env_v2.SPIN_BETA
                    tsf=tsf, tsr=tsr, t=T[self.k_host])

    def kernel_step(self, check_walls=None):
        """Launch the physics kernel once with the current n1 / n2 (no host bookkeeping)."""
        cw = self.check_walls if check_walls is None else int(check_walls)
        if self.mps:
            metal_physics([a.t for a in (self.st, self.prm, self.kabs, self.ev_s_k, self.ev_s_v, self.ev_s_head,
                                         self.ev_s_tail, self.ev_t_k, self.ev_t_v, self.ev_t_head, self.ev_t_tail,
                                         self.act, self.n1, self.n2, self.track, self.out, self.snap)],
                          self.pack, cw, self.kahan, self.n)
        else:
            wp.launch(physics_step, dim=self.n, device=self.device,
                      inputs=[self.st, self.prm, self.kabs, self.ev_s_k, self.ev_s_v, self.ev_s_head, self.ev_s_tail,
                              self.ev_t_k, self.ev_t_v, self.ev_t_head, self.ev_t_tail, self.act, self.n1, self.n2,
                              self.track, self.pack.wall, self.pack.off, self.pack.h, self.pack.w, self.pack.ox,
                              self.pack.oy, self.pack.res, cw, self.kahan, self.out, self.snap])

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
        self.mps = is_mps(self.device)
        self.num_beams, self.max_range, self.eps, self.theta_dis = num_beams, max_range, eps, theta_dis
        self.angle_min = -fov / 2.0
        self.theta_inc = theta_dis * (fov / (num_beams - 1)) / (2.0 * np.pi)
        theta = np.linspace(0.0, 2 * np.pi, num=theta_dis)
        dtp = np.float64 if precision == 'f64' else np.float32
        if self.mps:
            import torch
            import metal_kernels as MK
            self.sines = torch.as_tensor(np.sin(theta).astype(np.float32), device=self.device)
            self.cosines = torch.as_tensor(np.cos(theta).astype(np.float32), device=self.device)
            # the float64 numbers of the beam index as float32 pairs (metal_kernels.lidar_scan)
            self._df = (MK.df_const(self.angle_min) + MK.df_const(self.theta_inc)
                        + MK.df_const(theta_dis / (2.0 * np.pi)))
        else:
            self.sines = wp.array(np.sin(theta).astype(dtp), device=self.device)
            self.cosines = wp.array(np.cos(theta).astype(dtp), device=self.device)
        self.max_iter = max_iter
        self._buf = {}

    def _bufs(self, n):
        """Output buffers for n cars: views of the first n rows of buffers sized to the next power of two, so the many
        different batch sizes of masked resets reuse a few allocations. A later call of the same capacity overwrites
        them: copy what you keep."""
        cap = 1 << max(0, int(n - 1).bit_length())
        if cap not in self._buf and self.mps:
            import torch
            f = lambda k, t: torch.zeros(cap, k, dtype=t, device=self.device)      # noqa: E731
            self._buf[cap] = (f(self.num_beams, torch.float32), f(self.num_beams, torch.int32),
                              f(C.LIDAR_BINS, torch.float32), f(C.LIDAR_BINS, torch.float32))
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
        if self.mps:
            return self._scan_metal(pose, track)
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

    def _tensor(self, a, dtype):
        import torch
        if torch.is_tensor(a):
            return a.to(device=self.device, dtype=dtype).contiguous()
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def _scan_metal(self, pose, track):
        """scan_wp on Metal: pose and track as torch tensors (or numpy); returns torch tensors."""
        import torch
        pose = self._tensor(pose, torch.float32)
        track = self._tensor(track, torch.int32)
        n = pose.shape[0]
        ranges, iters, _, _ = self._bufs(n)
        if n == 0:
            return ranges, iters
        p = self.pack
        _mk().lidar_scan(pose, track, p.dt, p.off, p.h, p.w, p.ox, p.oy, p.res, self.sines, self.cosines,
                         *self._df, float(self.eps), float(self.max_range), int(self.num_beams),
                         int(self.theta_dis), int(self.max_iter), int(n * self.num_beams), ranges, iters,
                         threads=int(n * self.num_beams))
        return ranges, iters

    def scan(self, pose, track):
        ranges, iters = self.scan_wp(pose, track)
        return ranges.cpu().numpy().copy() if self.mps else ranges.numpy().copy()

    def pool_wp(self, ranges, noise, dropout, seed: int = 0):
        if self.mps:
            return self._pool_metal(ranges, noise, dropout, seed)
        n = ranges.shape[0]
        _, _, mean_b, min_b = self._bufs(n)
        f = lambda a: a if isinstance(a, wp.array) else wp.array(np.broadcast_to(np.asarray(a, np.float32), (n,)).copy(), device=self.device)   # noqa: E731
        ranges = ranges if isinstance(ranges, wp.array) else wp.array(np.asarray(ranges, np.float32), device=self.device)
        wp.launch(pool_scan, dim=n * C.LIDAR_BINS, device=self.device, stream=warp_stream(self.device),
                  inputs=[ranges, self.num_beams, C.LIDAR_BINS, float(self.max_range), f(noise), f(dropout), int(seed),
                          mean_b, min_b])
        return mean_b, min_b

    def _pool_metal(self, ranges, noise, dropout, seed):
        import torch
        ranges = self._tensor(ranges, torch.float32)
        n = ranges.shape[0]
        _, _, mean_b, min_b = self._bufs(n)
        if n == 0:
            return mean_b, min_b
        f = lambda a: (self._tensor(a, torch.float32) if (torch.is_tensor(a) or np.ndim(a))          # noqa: E731
                       else torch.full((n,), float(a), dtype=torch.float32, device=self.device))
        nb = C.LIDAR_BINS
        _mk().pool_scan(ranges, f(noise), f(dropout), int(self.num_beams), nb, int(seed) & 0x7fffffff, int(n * nb),
                        float(self.max_range), mean_b, min_b, threads=int(n * nb))
        return mean_b, min_b

    def pool(self, ranges, noise=0.0, dropout=0.0, seed: int = 0):
        mean_b, min_b = self.pool_wp(ranges, noise, dropout, seed)
        if self.mps:
            return mean_b.cpu().numpy().copy(), min_b.cpu().numpy().copy()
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


# ---- Stage 2 on Metal ('mps'): no float64 on the device -----------------------------------------------------------
class _Timing:
    """The CPU's float64 clock, turned into integer tables for a device without float64 (built once per process).

    The CPU car's clock after k sub-steps is T[k] = time_table()[k]. Everything the CPU decides against it becomes a
    whole number of sub-steps here, exactly as the CPU would decide it:
      - segment ends (t < t_end - 1e-9): metal_kernels.step_counts, in float32-pair arithmetic;
      - command arrival (t >= t_sent + delay) and the empirical slide trigger (S_OVER >= trigger): a count per car,
        set at reset. For a delay that is a whole number of sub-steps (the nominal 30 and 40 ms are), the float64
        sums decide it differently at different k; those delays get a table over k ("tie" tables);
      - the slide-time sums T[a] + T[b] > SLIDE_TIME: a table over (a, b);
      - the stall grace (t > STALL_GRACE): k > K_GRACE.
    """

    NS = 1024                                               # slide table size (sub-steps per control step)

    def __init__(self, device):
        import torch
        self.torch, self.device = torch, device
        self.T64 = time_table()
        self.LT = len(self.T64)
        self.T32 = torch.as_tensor(self.T64.astype(np.float32), device=device)
        a = np.arange(self.NS)
        self.slide = torch.as_tensor((self.T64[a][:, None] + self.T64[a][None, :] > 0.05).astype(np.uint8).ravel(),
                                     device=device)                        # race_env_v2.SLIDE_TIME
        self.K_GRACE = int(np.searchsorted(self.T64, 2.0, side='right') - 1)   # race_env_v2.STALL_GRACE
        self._ties, self._tie_rows = {}, []
        self.tie_tab = torch.ones(1, self.LT, dtype=torch.uint8, device=device)
        nom = V.nominal_params()
        self.nominal = {}
        for name in ('delay_s', 'delay_t'):
            v = float(nom[V.IDX[name]])
            self.nominal[name] = (np.float32(v), self.delay_info(v))
        v = float(nom[V.IDX['e_slide_trig']])
        self.nominal['e_slide_trig'] = (np.float32(v), int(first_at_least([v])[0]))

    def delay_info(self, d: float):
        """(m, tie): a command sent at sub-step k arrives at k + m (tie < 0), or at k + m + 1 - tie_tab[tie, k]."""
        if d <= 0.0:
            return 0, -1
        u = d / V.DT_PHYS
        r = int(round(u))
        if abs(u - r) > 1e-6:                                # the float64 sums are ~1e-11 s from n * DT: never close
            return int(math.ceil(u)), -1
        if d in self._ties:
            return self._ties[d]
        T = self.T64
        tab = np.ones(self.LT, np.uint8)
        tab[:self.LT - r] = T[r:] >= T[:self.LT - r] + d
        if tab[:self.LT - r].all():
            info = (r, -1)
        elif not tab[:self.LT - r].any():
            info = (r + 1, -1)
        else:
            self._tie_rows.append(tab)
            info = (r, len(self._tie_rows))                 # row 0 of tie_tab is all ones (unused)
            self.tie_tab = self.torch.as_tensor(np.stack([np.ones(self.LT, np.uint8)] + self._tie_rows),
                                                device=self.device)
        self._ties[d] = info
        return info

    def host_counts(self, p64: np.ndarray):
        """Per car (float64 parameter rows on the host): m and tie for both delays, and the slide trigger count."""
        m = np.zeros((len(p64), 2), np.int32)
        tie = np.full((len(p64), 2), -1, np.int64)
        for ch, name in enumerate(('delay_s', 'delay_t')):
            col = p64[:, V.IDX[name]]
            for v in np.unique(col):
                mm, tt = self.delay_info(float(v))
                m[col == v, ch], tie[col == v, ch] = mm, tt
        return m, tie, first_at_least(p64[:, V.IDX['e_slide_trig']]).astype(np.int32)

    def device_counts(self, p):
        """The same from float32 parameter rows on the device: the float32 value is the delay, except that the
        float32 rounding of a nominal value stands for the nominal float64 value (sample_params with randomize off)."""
        torch = self.torch
        n = p.shape[0]
        lib = _mk()
        m = torch.zeros(n, 2, dtype=torch.int32, device=self.device)
        tie = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        buf = torch.zeros(n, dtype=torch.int32, device=self.device)
        for ch, name in enumerate(('delay_s', 'delay_t')):
            col = p[:, V.IDX[name]].float().contiguous()
            lib.delay_counts(col, buf, int(n), threads=int(n))
            v32, (mn, tn) = self.nominal[name]
            nom = col == float(v32)
            m[:, ch] = torch.where(nom, torch.full_like(buf, mn), buf)
            tie[:, ch] = torch.where(nom, torch.full_like(tie[:, ch], tn), tie[:, ch])
        col = p[:, V.IDX['e_slide_trig']].float().contiguous()
        lib.delay_counts(col, buf, int(n), threads=int(n))
        v32, cn = self.nominal['e_slide_trig']
        over = torch.where(col == float(v32), torch.full_like(buf, cn), buf)
        return m, tie, over


def as_pair(v, device):
    """A time (s) for MetalTorchPhysics.step: a float32 tensor, or a (hi, lo) pair of float32 tensors for float64
    values (numpy, or a CPU float64 tensor), so a CPU env's exact times can be replayed."""
    import torch
    if isinstance(v, tuple):
        return v
    if torch.is_tensor(v) and v.device.type == 'mps':
        return v.float(), torch.zeros_like(v, dtype=torch.float32)
    import metal_kernels as MK
    hi, lo = MK.df_split(v.cpu().numpy() if torch.is_tensor(v) else v)
    return torch.as_tensor(hi, device=device), torch.as_tensor(lo, device=device)


class MetalTorchPhysics:
    """TorchPhysics for device 'mps': the kernels in Metal, float32 bookkeeping (MPS has no float64) and the clock as
    integer sub-step counts with the tables of _Timing, so every discrete timing decision is the CPU's own. Same
    interface as TorchPhysics; parameter rows may be float64 numpy (exact, for replaying a CPU env) or float32
    tensors on the device (the env's own draws). Times (dt, t_obs) are float32 tensors or as_pair pairs."""

    _timing = {}

    def __init__(self, n: int, pack: TrackPack, device: str = 'mps', kahan: bool = True, check_walls: bool = True):
        import torch
        self.torch = torch
        self.n, self.pack, self.device = n, pack, device
        self.td = td = torch_device(device)
        self.kahan, self.check_walls = int(kahan), int(check_walls)
        if str(td) not in MetalTorchPhysics._timing:
            MetalTorchPhysics._timing[str(td)] = _Timing(td)
        self.tm = MetalTorchPhysics._timing[str(td)]
        self.T = self.tm.T32
        f32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device=td)   # noqa: E731
        i32 = lambda *s: torch.zeros(*s, dtype=torch.int32, device=td)     # noqa: E731
        self.st, self.prm, self.kabs = f32(n, NSG), f32(n, NPG), i32(n)
        self.ev_k = [i32(n, EV_SLOTS), i32(n, EV_SLOTS)]
        self.ev_v = [f32(n, EV_SLOTS), f32(n, EV_SLOTS)]
        self.ev_head, self.ev_tail = [i32(n), i32(n)], [i32(n), i32(n)]
        self.act, self.n1, self.n2, self.track = f32(n, 2), i32(n), i32(n), i32(n)
        self.out, self.snap = f32(n, NOUT), f32(n, 4)
        self.p64 = torch.as_tensor(np.tile(V.nominal_params(), (n, 1)), dtype=torch.float32, device=td)  # float32 here
        m, tie, over = self.tm.host_counts(np.tile(V.nominal_params(), (1, 1)))
        self.dly_m = torch.as_tensor(np.tile(m, (n, 1)), device=td)
        self.dly_tie = torch.as_tensor(np.tile(tie, (n, 1)), device=td)
        self._arrays = [self.st, self.prm, self.kabs, self.ev_k[0], self.ev_v[0], self.ev_head[0], self.ev_tail[0],
                        self.ev_k[1], self.ev_v[1], self.ev_head[1], self.ev_tail[1], self.act, self.n1, self.n2,
                        self.track, self.out, self.snap]

    def _host(self, v, m):
        """float64 host values (numpy / CPU tensor / scalar) or a device tensor -> float32 tensor of length m."""
        torch = self.torch
        if torch.is_tensor(v) and v.device.type == 'mps':
            return v.float()
        a = v.cpu().numpy() if torch.is_tensor(v) else v
        return torch.as_tensor(np.broadcast_to(np.asarray(a, np.float64), (m,)).astype(np.float32), device=self.td)

    def reset(self, idx, p64, x, y, yaw, speed, track, wheel=None):
        """vehicle.Car.reset for cars idx. p64: float64 numpy rows (exact) or float32 device rows [m, 43]."""
        torch = self.torch
        m = len(idx)
        if m == 0:
            return
        td = self.td
        idx = torch.as_tensor(idx, device=td) if not torch.is_tensor(idx) else idx.to(td)
        if isinstance(p64, np.ndarray) or (torch.is_tensor(p64) and p64.device.type != 'mps'):
            ph = np.asarray(p64.cpu().numpy() if torch.is_tensor(p64) else p64, np.float64).reshape(m, -1)
            dm, dtie, over = self.tm.host_counts(ph)
            rows = gpu_params(ph)                              # exactly the CUDA path's rows
            rows[:, 43] = over
            prm = torch.as_tensor(rows, device=td)
            p32 = torch.as_tensor(ph.astype(np.float32), device=td)
            dm, dtie = torch.as_tensor(dm, device=td), torch.as_tensor(dtie, device=td)
            lr64, ms64 = ph[:, V.IDX['lr']], ph[:, V.IDX['max_steer']]
            host = all(not (torch.is_tensor(v) and v.device.type == 'mps') for v in (x, y, yaw))
            if host:                                           # the start in float64 on the host, then rounded
                xh, yh, yawh = (np.broadcast_to(np.asarray(v.cpu().numpy() if torch.is_tensor(v) else v, np.float64), (m,))
                                for v in (x, y, yaw))
                cxy = torch.as_tensor(np.stack([xh + lr64 * np.cos(yawh), yh + lr64 * np.sin(yawh)], 1).astype(np.float32),
                                      device=td)
            else:
                cxy = None
        else:
            p32 = p64.float()
            dm, dtie, over = self.tm.device_counts(p32)
            prm = torch.zeros(m, NPG, dtype=torch.float32, device=td)
            prm[:, :V.NP] = p32
            prm[:, 43] = over.float()
            prm[:, 44] = torch.rad2deg(p32[:, V.IDX['max_steer']])
            prm[:, 45] = torch.rad2deg(p32[:, V.IDX['steer_rate']])
            cxy = None
        wheel = torch.zeros(m, dtype=torch.float32, device=td) if wheel is None else self._host(wheel, m)
        x, y, yaw, speed = (self._host(v, m) for v in (x, y, yaw, speed))
        self.p64[idx] = p32
        self.prm[idx] = prm
        self.dly_m[idx], self.dly_tie[idx] = dm.to(torch.int32), dtie.long()
        lr = p32[:, V.IDX['lr']]
        s = torch.zeros(m, NSG, dtype=torch.float32, device=td)
        if cxy is None:
            s[:, 0] = x + lr * torch.cos(yaw)
            s[:, 1] = y + lr * torch.sin(yaw)
        else:
            s[:, :2] = cxy
        s[:, 2] = yaw
        s[:, 3] = speed
        s[:, 6] = -torch.rad2deg(wheel)
        self.st[idx] = s
        self.kabs[idx] = 0
        a = torch.zeros(m, 2, dtype=torch.float32, device=td)
        a[:, 0] = wheel / p32[:, V.IDX['max_steer']]
        self.act[idx] = a
        for h in self.ev_head + self.ev_tail:
            h[idx] = 0
        if torch.is_tensor(track):
            self.track[idx] = track.to(td, torch.int32)
        else:
            self.track[idx] = torch.as_tensor(np.broadcast_to(np.asarray(track, np.int32), (m,)).copy(), device=td)

    def command(self, steer_cmd, thr_cmd, idx=None):
        """vehicle.Car.command for all cars (or idx): float32 tensors. Arrival k from the per-car delay counts."""
        torch = self.torch
        idx = torch.arange(self.n, device=self.td) if idx is None else idx
        vals = (steer_cmd.float().clamp(-1.0, 1.0), thr_cmd.float().clamp(0.0, 1.0))
        k_now = self.kabs[idx].long()
        tm = self.tm
        kc = k_now.clamp(max=tm.LT - 1)
        for ch in (0, 1):
            tie = self.dly_tie[idx, ch]
            extra = torch.where(tie >= 0, 1 - tm.tie_tab[tie.clamp(min=0), kc].long(), torch.zeros_like(k_now))
            k_act = k_now + self.dly_m[idx, ch].long() + extra
            tail = self.ev_tail[ch][idx]
            slot = (tail % EV_SLOTS).long()
            self.ev_k[ch][idx, slot] = k_act.to(torch.int32)
            self.ev_v[ch][idx, slot] = vals[ch]
            self.ev_tail[ch][idx] = tail + 1

    def queue_ok(self) -> bool:
        return bool(((self.ev_tail[0] - self.ev_head[0]).max() <= EV_SLOTS)
                    and ((self.ev_tail[1] - self.ev_head[1]).max() <= EV_SLOTS))

    def step(self, dt, t_obs):
        """dt, t_obs: float32 tensors [n] or as_pair pairs. Returns the dict of TorchPhysics.step (times float32) plus
        'k', the clock in sub-steps."""
        torch = self.torch
        dh, dl = as_pair(dt, self.td)
        th, tl = as_pair(t_obs, self.td)
        lib = _mk()
        lib.step_counts(dh.contiguous(), dl.contiguous(), th.contiguous(), tl.contiguous(), self.n1, self.n2,
                        int(self.n), threads=int(self.n))
        metal_physics(self._arrays, self.pack, self.check_walls, self.kahan, self.n)
        o = self.out
        tm, NS = self.tm, self.tm.NS
        a1, a2 = o[:, OUT_NSF1].long().clamp(max=NS - 1), o[:, OUT_NSF2].long().clamp(max=NS - 1)
        b1, b2 = o[:, OUT_NSR1].long().clamp(max=NS - 1), o[:, OUT_NSR2].long().clamp(max=NS - 1)
        slide = (tm.slide[a1 * NS + a2] | tm.slide[b1 * NS + b2]) > 0
        T = self.T
        tsf, tsr = T[a1] + T[a2], T[b1] + T[b2]
        k = self.kabs.long()
        return dict(wall=o[:, OUT_COL] > 0, slide=slide, spin=o[:, OUT_BETA] > math.radians(15.0), tsf=tsf, tsr=tsr,
                    t=T[k.clamp(max=tm.LT - 1)], k=k, snap=self.snap, out=o)

    def rear_axle(self):
        """(x, y, yaw, forward speed) of the rear axle now, float32 tensors."""
        torch = self.torch
        s = self.st
        lr = self.p64[:, V.IDX['lr']]
        return s[:, 0] - lr * torch.cos(s[:, 2]), s[:, 1] - lr * torch.sin(s[:, 2]), s[:, 2], s[:, 3]


def make_torch_physics(n, pack, device, kahan=True, check_walls=True):
    """TorchPhysics (Warp: 'cpu', 'cuda:N') or MetalTorchPhysics ('mps')."""
    cls = MetalTorchPhysics if is_mps(device) else TorchPhysics
    return cls(n, pack, device, kahan=kahan, check_walls=check_walls)


def exact_lap_time(k_start, k_now):
    """The CPU env's lap time, round(T[k_now] - T[k_start], 3), from sub-step counts (numpy, float64)."""
    T = time_table()
    return np.round(T[np.asarray(k_now, np.int64)] - T[np.asarray(k_start, np.int64)], 3)
