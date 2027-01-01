"""RaceEnvV2 for many cars at once, on torch tensors, with the physics and LiDAR in Warp kernels. Training only: the
CPU env (race_env_v2.py) stays the reference and the judge.

    bank = GpuBank(entries, wall_margin=0.045, device='cuda:0')
    env = BatchRaceEnv(bank, n_envs=1024, seed=0, scan_pool='meanmin', memory=(5, 10, 20, 40), tip_share=0.3,
                       power_lat=8.0, max_steps=150, max_laps=3, reward_weights={'time': 1.0, 'crash': 300})
    obs = env.reset()                                  # [cars, obs_dim] float32 tensor
    obs, reward, terminated, truncated, info = env.step(actions)   # actions [cars, 2] in -1..1

Finished cars are reset in the same call (VecEnv style): obs holds the new episode's first observation and
info['terminal_obs'] the last one of the old episode, for the cars in info['done'].

Ported from RaceEnvV2 (main, 2027-01-01): the action mapping and envelope, the sensors (LiDAR noise and dropout, speed
noise, observation delay), timing (command delays via the physics queues, jitter, late steps), mean / mean+min pooling,
the scan memory, progress on the centre line (windowed projection), the v4 reward with shaping, crash checks (wall,
slide, spin, stall, power), laps, the step and lap limits, and resets: random track, physics model and parameters,
random / tip / dead-end / fixed starts drawn from the bank's pools. The teacher (expert_action: pure pursuit on the
teacher line with its speed plan, which includes the fork slowing when TEACHER_FORK_SLOW is set), and run15 / run17's
labels: set_teacher_label (info 'teacher_action', 'near_dead') and set_trap_labels (info 'trap_dirs').
Labels are computed for every car; the CPU env leaves them out of the info of a step that ends the episode, so use
them where info['done'] is False.
Not ported (not used by run18): grip_shield, focus_track, practice and family weights, SPEED_RULE_TRAIN.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

try:
    import warp as wp                                      # noqa: E402
except ImportError:                                        # pragma: no cover  ('mps' needs no Warp)
    wp = None

import contract as C                                       # noqa: E402
import race_env_v2 as E                                    # noqa: E402
import teacher as TE                                       # noqa: E402
import vehicle as V                                        # noqa: E402
from sim import BatchLidar, as_pair, is_mps, make_torch_physics   # noqa: E402

MEM_LEN_PAD = 1
_ROUND_LA_MIN = round(0.25 / 0.1)                          # 2, as teacher.py computes it (float64, Python round)
_ROUND_V_MIN = round(0.15 * max(0.0, 1.0) / 0.1)           # 1


class BatchRaceEnv:
    def __init__(self, bank, n_envs: int, seed: int = 0, randomize: bool = True, random_start: bool = True,
                 empirical_share: float = 0.3, reward_weights: dict | None = None, slide_is_crash: bool = True,
                 use_envelope: bool = True, max_steps: int = 3000, max_laps: int = 10, gamma: float = 0.995,
                 timing: bool = True, model: int | None = None, power_lat: float | None = None,
                 power_thr: float = 0.25, tip_share: float = 0.0, dead_share: float = 0.0, scan_pool: str = 'mean',
                 memory=(), kahan: bool = True, auto_reset: bool = True, lidar_precision: str = 'f32'):
        """As RaceEnvV2's arguments. tip_seconds / dead_seconds / wall_margin are the bank's (GpuBank)."""
        import torch
        self.torch = torch
        unknown = set(reward_weights or {}) - set(E.REWARD_WEIGHTS)
        if unknown:
            raise ValueError(f'unknown reward weights {sorted(unknown)}')
        self.w = dict(E.REWARD_WEIGHTS, **(reward_weights or {}))
        assert scan_pool in C.SCAN_POOLS, scan_pool
        self.bank, self.n, self.device, self.td = bank, n_envs, bank.device, bank.td
        # 'mps' (Metal): float32 bookkeeping, as MPS has no float64; the clock stays exact (sim.MetalTorchPhysics)
        self.mps = is_mps(self.device)
        self.fdt = fdt = torch.float32 if self.mps else torch.float64
        self.randomize, self.random_start, self.empirical_share = randomize, random_start, empirical_share
        self.slide_is_crash, self.use_envelope = slide_is_crash, use_envelope
        self.max_steps, self.max_laps, self.gamma, self.timing = max_steps, max_laps, gamma, timing
        self.fixed_model, self.power_lat, self.power_thr = model, power_lat, power_thr
        self.tip_share, self.scan_pool, self.auto_reset = tip_share, scan_pool, auto_reset
        self.dead_share = dead_share
        if (dead_share or random_start) and not hasattr(bank, 'rand_pool'):
            raise ValueError('random starts need a GpuBank built with pools (GpuBank(pools=True))')
        self.teacher_label, self.trap_labels = None, False
        self.offsets = tuple(int(k) for k in memory)
        self.obs_dim = C.obs_dim(scan_pool, self.offsets)
        self.gen = torch.Generator(device=self.td)
        self.gen.manual_seed(seed)
        self._noise_seed = seed * 7919 + 1
        td, n = self.td, n_envs
        f64 = lambda *s: torch.zeros(*s, dtype=fdt, device=td)             # noqa: E731
        i64 = lambda *s: torch.zeros(*s, dtype=torch.long, device=td)      # noqa: E731
        self.phys = make_torch_physics(n, bank.pack, self.device, kahan=kahan)
        self.lidar = BatchLidar(bank.pack, precision=lidar_precision)     # 'f64' needs GpuBank(lidar64=True)
        self.nominal = torch.as_tensor(np.asarray(V.nominal_params(), np.float64).astype(self._np_fdt), device=td)
        self.env_speeds = torch.as_tensor(np.asarray(C.ENV_SPEEDS, np.float64).astype(self._np_fdt), device=td)
        self.env_wheel = torch.as_tensor(np.asarray(C.ENV_WHEEL, np.float64).astype(self._np_fdt), device=td)
        # per-car episode state (float64 where the CPU env keeps Python floats)
        self.track = i64(n)
        self.params = f64(n, V.NP)
        self.lidar_noise, self.lidar_dropout, self.late_prob, self.obs_delay = f64(n), f64(n), f64(n), f64(n)
        self.prev_s, self.prev_i, self.progress = f64(n), i64(n), f64(n)
        self.steps, self.laps, self.lap_start_k = i64(n), i64(n), i64(n)      # lap start: the clock in sub-steps
        self.progress_c, self.stall_c = f64(n), f64(n)       # compensation terms (used on 'mps' only)
        self.last_steer, self.last_thr_action, self.v_obs = f64(n), f64(n), f64(n)
        self.v_hist, self.obs_pose = f64(n, 3), f64(n, 4)
        self.stall_t, self.power_over, self.prev_phi = f64(n), i64(n), f64(n)
        L = max(self.offsets, default=0) + 1
        self.mem_scan = torch.zeros(n, L, C.MEMORY_BINS, dtype=torch.float32, device=td)
        self.mem_pose, self.mem_len, self.mem_last = f64(n, L, 3), i64(n), i64(n)
        self.mem_size = L
        self.shaping_k = float(self.w['shaping'])
        self.teacher_i = torch.full((n,), -1, dtype=torch.long, device=td)   # teacher.Teacher._i, -1 = None

    # ---- small helpers -------------------------------------------------------------------------------
    @property
    def _np_fdt(self):
        return np.float32 if self.mps else np.float64

    def real(self, v):
        """Values (numpy, list, tensor) as a tensor of the env's real type on its device (float64, float32 on 'mps')."""
        torch = self.torch
        if torch.is_tensor(v):
            return v.to(device=self.td, dtype=self.fdt)
        return torch.as_tensor(np.asarray(v, np.float64).astype(self._np_fdt), device=self.td)

    def times(self, v):
        """Step times (s) given in float64 (numpy) for step(dt=..., t_obs=...): a float64 tensor, or on 'mps' a
        float32 pair that keeps them exact (sim.as_pair)."""
        return as_pair(np.asarray(v, np.float64), self.td) if self.mps else self.real(v)

    def _u(self, m, lo, hi):
        return lo + (hi - lo) * self.torch.rand(m, dtype=self.fdt, device=self.td, generator=self.gen)

    def _normal(self, m, sd):
        return sd * self.torch.randn(m, dtype=self.fdt, device=self.td, generator=self.gen)

    def set_shaping(self, k: float):
        self.shaping_k = float(k)
        self.w['shaping'] = float(k)

    def set_teacher_label(self, speed_scale: float | None):
        """RaceEnvV2.set_teacher_label: info gets 'teacher_action' (the teacher at its planned speeds x speed_scale,
        at the state after the step) and 'near_dead'. None stops it."""
        if speed_scale is not None and not self.bank.labels:
            raise ValueError('teacher labels need a GpuBank built with labels=True')
        self.teacher_label = speed_scale

    def set_trap_labels(self, on: bool = True):
        """RaceEnvV2.set_trap_labels: info gets 'trap_dirs' [cars, 108] (uint8)."""
        if on and not self.bank.labels:
            raise ValueError('trap labels need a GpuBank built with labels=True')
        self.trap_labels = bool(on)

    def envelope(self, speed):
        """contract.envelope: np.interp(|speed|, ENV_SPEEDS, ENV_WHEEL)."""
        torch = self.torch
        xp, fp = self.env_speeds, self.env_wheel
        x = speed.abs()
        j = (torch.searchsorted(xp, x, right=True) - 1).clamp(0, len(xp) - 2)
        slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
        y = slope * (x - xp[j]) + fp[j]
        return torch.where(x <= xp[0], fp[0], torch.where(x >= xp[-1], fp[-1], y))

    def action_to_commands(self, a, speed):
        a = a.clamp(-1.0, 1.0)
        limit = self.envelope(speed) / C.MAX_STEER if self.use_envelope else self.torch.ones_like(speed)
        steer = a[:, 0] * limit
        thr = self.torch.where(a[:, 1] < C.BRAKE_ZONE, self.torch.zeros_like(steer),
                               (C.MAX_THROTTLE * (a[:, 1] - C.BRAKE_ZONE) / (1.0 - C.BRAKE_ZONE)).clamp(min=C.MIN_DRIVE_THROTTLE))
        return steer, thr

    def demand_ratio(self, speed, wheel):
        torch = self.torch
        dem = speed * speed * torch.tan(wheel.abs()) / C.WHEELBASE
        w = torch.rad2deg(wheel.abs())
        lim = torch.where(w <= C.LIM_D1, torch.full_like(w, C.LIM_HI),
                          torch.where(w >= C.LIM_D2, torch.full_like(w, C.LIM_LO),
                                      C.LIM_HI + (C.LIM_LO - C.LIM_HI) * (w - C.LIM_D1) / (C.LIM_D2 - C.LIM_D1)))
        return dem / lim

    def sample_params(self, model):
        """vehicle.sample_params for len(model) cars."""
        torch = self.torch
        m = len(model)
        p = self.nominal[None].repeat(m, 1)
        p[:, 0] = model.to(self.fdt)
        if not self.randomize:
            return p
        for name, (lo, hi) in V.DR_RANGES.items():
            p[:, V.IDX[name]] = self._u(m, lo, hi)
        p[:, V.IDX['d2']] = p[:, V.IDX['d1']] + torch.deg2rad(self._u(m, 3.5, 4.5))
        p[:, V.IDX['e_d2']] = p[:, V.IDX['e_d1']] + torch.deg2rad(self._u(m, 3.5, 4.5))
        shift = self._u(m, -0.006, 0.006)
        p[:, V.IDX['lf']] = V.NOMINAL['lf'] + shift
        p[:, V.IDX['lr']] = V.NOMINAL['lr'] - shift
        f = self._u(m, 0.9, 1.1)
        p[:, V.IDX['e_coast']] *= f
        p[:, V.IDX['e_coast_zero']] *= f
        return p

    def phi(self, t, i, ey):
        if not self.w['shaping']:
            return self.torch.zeros_like(ey)
        return -self.w['shaping'] * (ey - self.bank.tey[t, i % self.bank.n[t]]) ** 2

    # ---- observation ----------------------------------------------------------------------------------
    def _scan(self, idx, x, y, yaw, traps=False):
        """Noisy LiDAR at the rear-axle pose (x, y, yaw) of cars idx: (mean bins, min bins), float32 [m, 108].
        traps: also the trap labels of that scan (before noise), kept in self._trap_dirs."""
        torch = self.torch
        lp64 = torch.stack([x + C.LIDAR_X * torch.cos(yaw), y + C.LIDAR_X * torch.sin(yaw), yaw], 1).contiguous()
        tr = self.track[idx].to(torch.int32).contiguous()
        if self.mps:                                              # Metal kernels on the torch tensors
            ranges, _ = self.lidar.scan_wp(lp64, tr)
            self._lidar_pose = lp64                               # the last scan's LiDAR poses (for the tests)
            if traps:
                self._trap_dirs = self._traps_metal(lp64, tr, ranges)
            self._noise_seed += 1
            mb, nb = self.lidar.pool_wp(ranges, self.lidar_noise[idx], self.lidar_dropout[idx], self._noise_seed)
            return mb.clone(), nb.clone()
        lp = (lp64 if self.lidar.precision == 'f64' else lp64.float()).contiguous()
        ranges, _ = self.lidar.scan_wp(wp.from_torch(lp), wp.from_torch(tr))
        if traps:
            self._trap_dirs = self._traps(lp64, tr, ranges)
        noise = self.lidar_noise[idx].float().contiguous()
        drop = self.lidar_dropout[idx].float().contiguous()
        self._noise_seed += 1
        mb, nb = self.lidar.pool_wp(ranges, wp.from_torch(noise), wp.from_torch(drop), self._noise_seed)
        return wp.to_torch(mb).clone(), wp.to_torch(nb).clone()

    def _traps(self, lp64, tr, ranges):
        """race_env_v2.trap_directions for the cars of a scan: [m, 108] uint8."""
        from kernels import trap_dirs
        b, m = self.bank, lp64.shape[0]
        if not hasattr(self, '_trap_const'):
            seg = np.array_split(np.arange(C.NUM_BEAMS), C.LIDAR_BINS)
            mid = np.array([c[len(c) // 2] for c in seg])
            ang = -C.FOV / 2 + mid * C.FOV / (C.NUM_BEAMS - 1)
            self._trap_const = (wp.array(mid.astype(np.int32), device=self.device),
                                wp.array(ang.astype(np.float64), dtype=wp.float64, device=self.device),
                                wp.array(np.arange(0.05, C.MAX_RANGE, 0.05), dtype=wp.float64, device=self.device))
        mid, ang, rays = self._trap_const
        out = self.torch.zeros(m, C.LIDAR_BINS, dtype=self.torch.uint8, device=self.td)
        from sim import warp_stream
        wp.launch(trap_dirs, dim=m * C.LIDAR_BINS, device=self.device, stream=warp_stream(self.device),
                  inputs=[wp.from_torch(lp64, dtype=wp.float64), wp.from_torch(tr), ranges, b.trap, b.pack.off,
                          b.pack.h, b.pack.w, b.trap_ox, b.trap_oy, b.trap_res, b.has_trap, mid, ang, rays,
                          C.LIDAR_BINS, wp.from_torch(out)])
        return out

    def _traps_metal(self, lp, tr, ranges):
        """_traps on Metal (metal_kernels.trap_dirs, float32)."""
        import metal_kernels as MK
        torch = self.torch
        b, m = self.bank, lp.shape[0]
        if not hasattr(self, '_trap_const'):
            seg = np.array_split(np.arange(C.NUM_BEAMS), C.LIDAR_BINS)
            mid = np.array([c[len(c) // 2] for c in seg])
            ang = -C.FOV / 2 + mid * C.FOV / (C.NUM_BEAMS - 1)
            rh, rl = MK.df_split(np.arange(0.05, C.MAX_RANGE, 0.05))
            t = lambda a: torch.as_tensor(a, device=self.td)              # noqa: E731
            self._trap_const = (t(mid.astype(np.int32)), t(ang.astype(np.float32)), t(rh), t(rl))
        mid, ang, rh, rl = self._trap_const
        out = torch.zeros(m, C.LIDAR_BINS, dtype=torch.uint8, device=self.td)
        if m:
            P = b.pack
            MK.lib().trap_dirs(lp.float().contiguous(), tr, ranges, b.trap, P.off, P.h, P.w, P.ox, P.oy, P.res,
                               b.has_trap, mid, ang, rh, rl, C.LIDAR_BINS, C.NUM_BEAMS, int(rh.shape[0]),
                               int(m * C.LIDAR_BINS), out, threads=int(m * C.LIDAR_BINS))
        return out

    def _memory(self, idx, min_bins, x, y, yaw, speed):
        """contract.ScanMemory.update for cars idx (a ring of the last max(offsets) + 1 entries per car)."""
        torch = self.torch
        if not self.offsets:
            return torch.zeros(len(idx), 0, dtype=torch.float32, device=self.td)
        L = self.mem_size
        ln, last = self.mem_len[idx], self.mem_last[idx]
        lp = self.mem_pose[idx, last]
        jump = (ln > 0) & (torch.hypot(x - lp[:, 0], y - lp[:, 1]) > 0.5 + 0.25 * speed.abs())
        ln = torch.where(jump, torch.zeros_like(ln), ln)
        slot = (last + 1) % L
        self.mem_scan[idx, slot] = min_bins.reshape(-1, C.MEMORY_BINS, 2).amin(2)
        self.mem_pose[idx, slot] = torch.stack([x, y, yaw], 1)
        ln = (ln + 1).clamp(max=L)
        self.mem_len[idx], self.mem_last[idx] = ln, slot
        c, s = torch.cos(yaw), torch.sin(yaw)
        out = []
        for k in self.offsets:
            j = (slot - torch.minimum(torch.full_like(ln, k), ln - 1)) % L
            ps = self.mem_pose[idx, j]
            dx, dy, turn = ps[:, 0] - x, ps[:, 1] - y, ps[:, 2] - yaw
            f = torch.stack([(c * dx + s * dy) / C.MEMORY_DIST_NORM, (-s * dx + c * dy) / C.MEMORY_DIST_NORM,
                             torch.atan2(torch.sin(turn), torch.cos(turn)) / math.pi], 1).clamp(-1.0, 1.0)
            out += [self.mem_scan[idx, j], f.float()]
        return torch.cat(out, 1)

    def _observe(self, idx, x, y, yaw, v, yaw_rate, traps=False):
        """RaceEnvV2._observe for cars idx: rear-axle pose, true speed, yaw rate (float64 tensors)."""
        torch = self.torch
        mean_b, min_b = self._scan(idx, x, y, yaw, traps)
        v_meas = v * (1.0 + self._normal(len(idx), E.SENSOR['speed_noise'])) if self.randomize else v
        vh = torch.stack([v_meas, self.v_hist[idx, 0], self.v_hist[idx, 1]], 1)
        self.v_hist[idx] = vh
        self.v_obs[idx] = v_meas
        acc_now = (vh[:, 0] - vh[:, 1]) / C.DT_CONTROL / C.ACCEL_NORM
        acc_prev = (vh[:, 1] - vh[:, 2]) / C.DT_CONTROL / C.ACCEL_NORM
        tail = torch.stack([(v_meas / C.SPEED_NORM).clamp(0.0, 1.0), self.last_steer[idx].clamp(-1, 1),
                            self.last_thr_action[idx].clamp(-1, 1), (yaw_rate / C.YAW_RATE_NORM).clamp(-1, 1),
                            acc_now.clamp(-1, 1), acc_prev.clamp(-1, 1)], 1).float()
        parts = [mean_b] + ([min_b] if self.scan_pool == 'meanmin' else []) + [tail]
        parts.append(self._memory(idx, min_b, x, y, yaw, v))
        return torch.cat(parts, 1)

    # ---- reset ----------------------------------------------------------------------------------------
    def reset(self):
        idx = self.torch.arange(self.n, device=self.td)
        return self.reset_cars(idx)

    def reset_cars(self, idx):
        """RaceEnvV2.reset for cars idx, with a random track, physics and start for each."""
        torch = self.torch
        m = len(idx)
        if m == 0:
            return torch.zeros(0, self.obs_dim, device=self.td)
        b = self.bank
        t = torch.randint(len(b), (m,), device=self.td, generator=self.gen)
        if self.fixed_model is not None:
            model = torch.full((m,), int(self.fixed_model), dtype=torch.long, device=self.td)
        else:
            model = (self._u(m, 0, 1) < self.empirical_share).long() * V.MODEL_EMPIRICAL
        p = self.sample_params(model)
        if not self.timing:
            p[:, V.IDX['delay_s']] = 0.0
            p[:, V.IDX['delay_t']] = 0.0
        u = (lambda lohi: self._u(m, *lohi)) if self.randomize else (lambda lohi: torch.full((m,), float(lohi[0]), dtype=self.fdt, device=self.td))   # noqa: E731
        sens = dict(lidar_noise=u(E.SENSOR['lidar_noise']), lidar_dropout=u(E.SENSOR['lidar_dropout']),
                    late_prob=u(E.TIMING['late_prob']) if self.timing else torch.zeros(m, dtype=self.fdt, device=self.td),
                    obs_delay=u(E.TIMING['obs_delay']) if self.timing else torch.zeros(m, dtype=self.fdt, device=self.td))
        # start
        if self.random_start:
            no = torch.zeros(m, dtype=torch.bool, device=self.td)
            # RaceEnvV2: a dead-end start with dead_share on tracks with traps, else a tip start with tip_share
            dead = ((self._u(m, 0, 1) < self.dead_share) & b.has_dead[t]) if self.dead_share > 0 else no
            tip = ~dead & (self._u(m, 0, 1) < self.tip_share) if self.tip_share > 0 else no
            j = torch.randint(b.pool_size, (m,), device=self.td, generator=self.gen)
            rp, tp = b.rand_pool[t, j], b.tip_pool[t, j]
            if self.dead_share > 0:
                tp = torch.where(dead[:, None], b.dead_pool[t, j], tp)
                tip = tip | dead
            v_rand = torch.where(self._u(m, 0, 1) < 0.7, self._u(m, 0.0, 5.0), torch.zeros(m, dtype=self.fdt, device=self.td))
            v_tip = tp[:, 3] * self._u(m, 0.6, 1.0)
            x = torch.where(tip, tp[:, 0], rp[:, 0])
            y = torch.where(tip, tp[:, 1], rp[:, 1])
            yaw = torch.where(tip, tp[:, 2], rp[:, 2])
            v0 = torch.where(tip, v_tip, v_rand)
        else:
            x, y, yaw = b.fixed[t, 0], b.fixed[t, 1], b.fixed[t, 2]
            v0 = torch.zeros(m, dtype=self.fdt, device=self.td)
        return self.reset_to(idx, t, p, x, y, yaw, v0, **sens)

    def reset_to(self, idx, t, p, x, y, yaw, v0, lidar_noise, lidar_dropout, late_prob, obs_delay):
        """Reset cars idx to exactly this: track index, parameter rows, rear-axle pose, speed, sensor settings (all
        tensors over idx). Used by reset_cars and by the step-for-step tests. p, x, y, yaw, v0 may also be float64
        numpy arrays: the physics is then reset from them exactly (on 'mps' too), the rest takes their env type."""
        torch = self.torch
        p_phys, pose_phys = p, (x, y, yaw, v0)
        p, x, y, yaw, v0 = (self.real(v) for v in (p, x, y, yaw, v0))
        lidar_noise, lidar_dropout, late_prob, obs_delay = (self.real(v) for v in (lidar_noise, lidar_dropout,
                                                                                  late_prob, obs_delay))
        self.track[idx] = t
        self.params[idx] = p
        self.lidar_noise[idx], self.lidar_dropout[idx] = lidar_noise, lidar_dropout
        self.late_prob[idx], self.obs_delay[idx] = late_prob, obs_delay
        if isinstance(p_phys, np.ndarray):
            if self.mps:
                self.phys.reset(idx, p_phys, *pose_phys, t)
            else:
                self.phys.reset(idx, p, x, y, yaw, v0, t)
        else:
            self.phys.reset(idx, p, x, y, yaw, v0, t)
        self.phys.command(torch.zeros_like(v0), v0 / 24.4, idx)
        s, ey, i = self.bank.project(t, x, y)
        self.prev_s[idx], self.prev_i[idx] = s, i
        z = torch.zeros_like(v0)
        self.progress[idx], self.lap_start_k[idx] = z, 0
        self.progress_c[idx], self.stall_c[idx] = z, z
        self.steps[idx], self.laps[idx] = 0, 0
        self.last_steer[idx] = z
        a1 = C.BRAKE_ZONE + (1.0 - C.BRAKE_ZONE) * (v0 / 24.4 / C.MAX_THROTTLE).clamp(0.0, 1.0)
        self.last_thr_action[idx] = torch.where(v0 == 0, torch.full_like(v0, -1.0), a1.float().to(self.fdt))
        self.v_hist[idx] = v0[:, None].repeat(1, 3)
        self.obs_pose[idx] = torch.stack([x, y, yaw, z], 1)
        self.stall_t[idx], self.power_over[idx] = z, 0
        self.prev_phi[idx] = self.phi(t, i, ey)
        self.mem_len[idx] = 0
        self.teacher_i[idx] = -1                                          # tr.teacher.reset()
        obs = self._observe(idx, x, y, yaw, v0, z)
        if not hasattr(self, '_obs'):
            self._obs = torch.zeros(self.n, self.obs_dim, dtype=torch.float32, device=self.td)
        self._obs[idx] = obs
        return self._obs.clone() if len(idx) == self.n else obs

    # ---- teacher ---------------------------------------------------------------------------------------
    def expert_action(self, speed_scale: float = 1.0):
        """RaceEnvV2.expert_action for every car: teacher.Teacher.action (pure pursuit on the teacher line, its speed
        plan x speed_scale) at the true rear-axle state, as an action [cars, 2] (float32). Keeps each car's line index
        like the CPU teacher (global search after a reset, then +-30 points)."""
        torch = self.torch
        b, t = self.bank, self.track
        x, y, yaw, v = self.phys.rear_axle()
        m = b.m[t]
        if self.mps:                                          # the line search in one Metal kernel
            i = self._teacher_nearest(t, x, y)
        else:
            i = self._teacher_nearest_torch(t, x, y, m)
        self.teacher_i = i.clone()
        return self._teacher_action(i, t, x, y, yaw, v, m, speed_scale)

    def _teacher_nearest(self, t, x, y):
        """The teacher's line index on Metal: global search where teacher_i < 0, else +-30 points around it."""
        import metal_kernels as MK
        torch = self.torch
        b = self.bank
        if not hasattr(self, '_line_xy'):
            self._line_xy = (b.line[:, :, 0].contiguous(), b.line[:, :, 1].contiguous(), b.m.to(torch.int32))
        lx, ly, m32 = self._line_xy
        out = torch.empty(self.n, dtype=torch.int32, device=self.td)
        MK.lib().nearest(t.to(torch.int32).contiguous(), x.float().contiguous(), y.float().contiguous(),
                         self.teacher_i.to(torch.int32).contiguous(), lx, ly, lx, ly, m32, int(lx.shape[1]), 30, 0,
                         int(self.n), out, threads=int(self.n))
        return out.long()

    def _teacher_nearest_torch(self, t, x, y, m):
        """The same in torch (Warp devices)."""
        torch = self.torch
        b = self.bank
        glob = self.teacher_i < 0
        lx, ly = b.line[t, :, 0], b.line[t, :, 1]
        ar = torch.arange(b.line.shape[1], device=self.td)[None]
        d2g = torch.where(ar < m[:, None], (lx - x[:, None]) ** 2 + (ly - y[:, None]) ** 2,
                          torch.full_like(lx, float('inf')))
        ig = torch.argmin(d2g, 1)
        win = (self.teacher_i.clamp(min=0)[:, None] + torch.arange(-30, 31, device=self.td)[None]) % m[:, None]
        d2w = (torch.gather(lx, 1, win) - x[:, None]) ** 2 + (torch.gather(ly, 1, win) - y[:, None]) ** 2
        iw = torch.gather(win, 1, torch.argmin(d2w, 1)[:, None])[:, 0]
        return torch.where(glob, ig, iw)

    def _teacher_action(self, i, t, x, y, yaw, v, m, speed_scale):
        """teacher.Teacher.commands from the line index on, then contract.commands_to_action."""
        torch = self.torch
        b = self.bank
        la = 0.5 + 0.25 * v.clamp(min=0.0)
        if TE.LOOK_RADIUS:
            ahead = (i[:, None] + torch.arange(15, device=self.td)[None]) % m[:, None]
            kmax = torch.gather(b.line_k[t], 1, ahead).amax(1)
            la = torch.clamp(torch.minimum(la, TE.LOOK_RADIUS / kmax.clamp(min=1e-6)), min=0.25)
        # Python's round (half to even) of the CPU's float64 quotients. Two values are hit by many cars: the speed
        # look-ahead below 1 m/s, 0.15 * 1.0 / 0.1 = 1.4999999999999998 (rounds to 1 on the CPU), and the lookahead
        # floor, 0.25 / 0.1 = 2.5 (rounds to 2). A GPU's x / 0.1 need not give those bits: CUDA divides by a scalar
        # as a multiplication by its reciprocal (0.15 * 10.0 = 1.5 exactly, rounds to 2), and 'mps' works in float32.
        # So both take the CPU's own rounding here (1 and 2). Elsewhere a tie needs an exact x.5: measure zero.
        steps_la = torch.where(la <= 0.25, torch.full_like(i, _ROUND_LA_MIN), torch.round(la / 0.1).long())
        j = (i + steps_la) % m
        tx, ty = b.line[t, j, 0], b.line[t, j, 1]
        dx, dy = tx - x, ty - y
        xc = torch.cos(yaw) * dx + torch.sin(yaw) * dy
        yc = -torch.sin(yaw) * dx + torch.cos(yaw) * dy
        steer = torch.atan(2.0 * yc / (xc * xc + yc * yc).clamp(min=1e-6) * C.WHEELBASE) / C.MAX_STEER
        steps_v = torch.where(v <= 1.0, torch.full_like(i, _ROUND_V_MIN), torch.round(0.15 * v.clamp(min=1.0) / 0.1).long())
        k = (i + steps_v) % m
        target = speed_scale * b.line_v[t, k]
        thr = torch.where(v > target + 0.4, torch.zeros_like(v), (target / TE.V_PER_THR).clamp(max=C.MAX_THROTTLE))
        steer = steer.clamp(-1.0, 1.0)
        # contract.commands_to_action
        limit = self.envelope(v) / C.MAX_STEER if self.use_envelope else torch.ones_like(v)
        a0 = (steer / limit.clamp(min=1e-6)).clamp(-1.0, 1.0)
        a1 = torch.where(thr <= 0.0, torch.full_like(thr, -1.0),
                         C.BRAKE_ZONE + (1.0 - C.BRAKE_ZONE) * (thr / C.MAX_THROTTLE).clamp(0.0, 1.0))
        return torch.stack([a0, a1], 1).float()

    # ---- step -----------------------------------------------------------------------------------------
    def step(self, actions, dt=None, t_obs=None):
        """actions [cars, 2] in -1..1 (tensor or array). dt / t_obs (float64 [cars]) override the random step timing,
        for tests. Returns obs, reward, terminated, truncated, info (tensors)."""
        torch = self.torch
        td, n = self.td, self.n
        a = torch.as_tensor(np.asarray(actions, np.float32) if not torch.is_tensor(actions) else actions,
                            device=td).float().clamp(-1.0, 1.0).to(self.fdt)
        steer_cmd, thr_cmd = self.action_to_commands(a, self.v_obs)
        a1 = a[:, 1]
        self.phys.command(steer_cmd, thr_cmd)
        if dt is None:
            dt = torch.full((n,), C.DT_CONTROL, dtype=self.fdt, device=td)
            if self.timing:
                dt = dt + self._u(n, -E.TIMING['step_jitter'], E.TIMING['step_jitter'])
                late = self._u(n, 0, 1) < self.late_prob
                dt = dt + torch.where(late, self._u(n, *E.TIMING['late_extra']), torch.zeros_like(dt))
            t_obs = (dt - self.obs_delay).clamp(min=0.001)
        res = self.phys.step(dt, t_obs)
        dt_pair = as_pair(dt, td) if self.mps else None
        if self.mps:                                              # (hi, lo) times: their float32 value from here
            dt = dt_pair[0] + dt_pair[1]
        snap = res['snap'].to(self.fdt)
        cx, cy, cyaw, cspeed = self.phys.rear_axle()
        t_now = res['t']
        k_now = self.phys.kabs.long()
        wall, slide, spin = res['wall'], res['slide'], res['spin']
        if self.mps:                                              # the clock as sub-steps, the stall time as a pair
            stalling = (cspeed < E.STALL_SPEED) & (k_now > self.phys.tm.K_GRACE)
            hi, lo = _two_sum(self.stall_t, dt_pair[0])
            lo = lo + self.stall_c + dt_pair[1]
            hi, lo = _fast_two_sum(hi, lo)
            self.stall_t = torch.where(stalling, hi, torch.zeros_like(dt))
            self.stall_c = torch.where(stalling, lo, torch.zeros_like(dt))
            stall = (self.stall_t > E.STALL_TIME) | ((self.stall_t == E.STALL_TIME) & (self.stall_c > 0))
        else:
            stalling = (cspeed < E.STALL_SPEED) & (t_now > E.STALL_GRACE)
            self.stall_t = torch.where(stalling, self.stall_t + dt, torch.zeros_like(dt))
            stall = self.stall_t > E.STALL_TIME
        if self.power_lat:
            pyaw = self.obs_pose[:, 2]
            lat = (snap[:, 3] * torch.atan2(torch.sin(snap[:, 2] - pyaw), torch.cos(snap[:, 2] - pyaw))
                   / dt.clamp(min=1e-3)).abs()
            hot = (lat > self.power_lat) & (thr_cmd >= self.power_thr)
            self.power_over = torch.where(hot, self.power_over + 1, torch.zeros_like(self.power_over))
            power = self.power_over >= 2
        else:
            power = torch.zeros_like(wall)
        crash = wall | spin | stall | power | (slide & self.slide_is_crash)
        # progress
        t = self.track
        s, ey, i = self.bank.project(t, cx, cy, self.prev_i)
        ds = s - self.prev_s
        Ltr = self.bank.length[t]
        ds = torch.where(ds < -Ltr / 2, ds + Ltr, torch.where(ds > Ltr / 2, ds - Ltr, ds))
        self.prev_s, self.prev_i = s.clone(), i.clone()          # resets write into these in place
        if self.mps:                                              # compensated sum, as float32
            self.progress, self.progress_c = _kahan(self.progress, self.progress_c, ds)
            lap = (self.progress - (self.laps + 1).to(self.fdt) * Ltr) + self.progress_c >= 0
        else:
            self.progress = self.progress + ds
            lap = self.progress >= (self.laps + 1).double() * Ltr
        self.steps = self.steps + 1
        T = self.phys.T
        lap_k0 = self.lap_start_k.clone()
        lap_time = torch.where(lap, torch.round((t_now - T[lap_k0]) * 1000.0) / 1000.0,
                               torch.full_like(t_now, float('nan')))
        self.laps = self.laps + lap.long()
        self.lap_start_k = torch.where(lap, k_now, self.lap_start_k)
        phi = self.phi(t, i, ey)
        ratio = self.demand_ratio(self.v_obs, steer_cmd * C.MAX_STEER)
        w = self.w
        terms = {'r_progress': w['progress'] * ds,
                 'r_time': -w['time'] * dt / C.DT_CONTROL,
                 'r_lap': w['lap_bonus'] * lap.to(self.fdt),
                 'r_crash': -w['crash'] * crash.to(self.fdt),
                 'r_margin': -w['margin'] * (ratio - 0.85).clamp(min=0.0) ** 2,
                 'r_steer_rate': -w['steer_rate'] * (steer_cmd - self.last_steer).abs(),
                 'r_thr_rate': -w['thr_rate'] * (a1 - self.last_thr_action).abs(),
                 'r_shaping': (self.gamma * phi - self.prev_phi) if w['shaping'] else torch.zeros_like(phi)}
        self.prev_phi = phi.clone()
        reward = sum(terms.values())
        pyaw = self.obs_pose[:, 2]
        yaw_rate = torch.atan2(torch.sin(snap[:, 2] - pyaw), torch.cos(snap[:, 2] - pyaw)) / dt.clamp(min=1e-3)
        self.obs_pose = torch.stack([snap[:, 0], snap[:, 1], snap[:, 2], t_now], 1)
        self.last_steer, self.last_thr_action = steer_cmd.clone(), a1.clone()
        idx = torch.arange(n, device=td)
        obs = self._observe(idx, snap[:, 0], snap[:, 1], snap[:, 2], snap[:, 3], yaw_rate, traps=self.trap_labels)
        terminated = crash
        truncated = (~crash) & ((self.laps >= self.max_laps) | (self.steps >= self.max_steps))
        done = terminated | truncated
        info = dict(wall=wall, slide=slide, spin=spin, stall=stall, power=power, crash=crash, laps=self.laps.clone(),
                    lap_time=lap_time, s=s, ey=ey, speed=cspeed, sim_time=t_now, steer_cmd=steer_cmd,
                    thr_cmd=thr_cmd, demand_ratio=ratio, slip_front=res['out'][:, 1].to(self.fdt),
                    slip_rear=res['out'][:, 2].to(self.fdt), progress_m=(self.progress + self.progress_c),
                    done=done, sim_k=k_now, lap_k0=lap_k0, **terms)
        if self.teacher_label is not None:          # at the state after the step, before any reset (valid where ~done)
            info['teacher_action'] = self.expert_action(self.teacher_label)
            info['near_dead'] = self.bank.near_dead[t, i]
        if self.trap_labels:
            info['trap_dirs'] = self._trap_dirs
        self._obs = obs
        if self.auto_reset and bool(done.any()):
            d = torch.nonzero(done)[:, 0]
            info['terminal_obs'] = obs[d].clone()
            info['done_idx'] = d
            obs = obs.clone()
            obs[d] = self.reset_cars(d)
            self._obs = obs
        return obs, reward.float(), terminated, truncated, info


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _fast_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _kahan(s, c, x):
    """Compensated sum: (s, c) + x, with c the running error term (s + c is the sum)."""
    hi, lo = _two_sum(s, x)
    return _fast_two_sum(hi, lo + c)
