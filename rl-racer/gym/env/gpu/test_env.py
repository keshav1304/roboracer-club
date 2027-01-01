"""Stage 2 test (a): the batched env step for step against RaceEnvV2. From rl-racer/gym:

    python env/gpu/test_env.py                  # 6 tracks x 4 settings x 2 models x 3 starts = 144 cars, 160 steps
    python env/gpu/test_env.py --lidar f64      # with the float64 LiDAR kernel (matches ScanSimulator2D beam for beam)
    python env/gpu/test_env.py --long           # up to 800 steps and 3 laps: laps and lap times
    python env/gpu/test_env.py --quick          # 3 tracks (ICRA, a dead-end and a divider-end track), 72 cars
    python env/gpu/test_env.py --device cuda:0
    python env/gpu/test_env.py --device mps     # the Metal backend (Apple GPUs); float32 LiDAR only

How. One CPU env per car (run18's settings: meanmin pooling, memory 5/10/20/40, wall margin 0.045, power rule 8.0,
tip starts 0.3, dead-end starts 0.15 over 2 to 4 s, 150 steps, 3 laps, time 1.0, crash 300, shaping 2.0, the teacher
with TEACHER_TURN_CAP=0 and TEACHER_FORK_SLOW=0.6, teacher labels at full speed and trap labels on), and one
BatchRaceEnv with that many cars. The second random start of each setting uses dead_share 1.0, so every such car on a
track with traps starts before a dead end or divider end. Each
CPU env resets itself (its own random track entry, physics, start); the batched env is then reset to exactly the same
(reset_to). Every step the teacher of each CPU env (with a little fixed noise) picks the action, both envs take it,
and observation, reward, flags, progress, laps and the labels (teacher_action, near_dead, trap_dirs) are compared
until the episode ends (crash, or truncated at run18's 150 steps). The dead-end start pool is checked against
RaceEnvV2._tip_start draw for draw.

The random parts that both envs draw (step jitter, late steps) are recorded from the CPU env's generator and passed
to the batched env as the step's dt and observation time. LiDAR noise / dropout and speed noise are set to 0 on both
sides (their statistics are checked in test_gpu.py), so this checks everything else exactly. The settings cover
randomize on and off and timing on and off (timing on: command delays, observation delay, jitter, late steps).
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GYM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GYM, 'env'))
sys.path.insert(0, os.path.join(GYM, 'track_bank'))

os.environ.setdefault('TEACHER_TURN_CAP', '0')           # run18's teacher (read when teacher.py is imported)
os.environ.setdefault('TEACHER_FORK_SLOW', '0.6')

try:
    import warp as wp                                      # noqa: E402
    wp.config.quiet = True
except ImportError:                                        # pragma: no cover
    wp = None

import contract as C                                       # noqa: E402
import race_env_v2 as E                                    # noqa: E402
import vehicle as V                                        # noqa: E402

E.SENSOR = dict(lidar_noise=(0.0, 0.0), lidar_dropout=(0.0, 0.0), speed_noise=0.0)   # see the docstring
RUN18 = dict(power_lat=8.0, wall_margin=0.045, max_laps=3, tip_share=0.3, max_steps=150, scan_pool='meanmin',
             reward_weights={'time': 1.0, 'crash': 300}, memory=(5, 10, 20, 40), dead_share=0.15,
             dead_seconds=(2.0, 4.0))
LABEL_SPEED = 1.0                                     # train.py --imitate-speed (run18: the default, 1.0)
# obs entries are 0..1 (bins: 2e-4 = 2 mm); reward: every term but progress, in reward units; s: progress and the
# step's progress (the progress term / its weight), m. The progress term is worth 10 per m, so holding the whole
# reward to 2e-3 (up to 2027-01-01) asked for each step's progress to match to 0.2 mm, less than the positions
# themselves differ at worst (float32 physics, up to 0.3 mm); the test first hit that with 144 cars.
TOL = dict(obs=2e-4, reward=2e-3, s=1e-3)
N_NOW = C.obs_dim('meanmin')
SCAN = np.zeros(C.obs_dim('meanmin', RUN18['memory']), bool)
SCAN[:N_NOW - 6] = True
TAIL = np.zeros_like(SCAN)
TAIL[N_NOW - 6:N_NOW] = True
MSCAN, MPOSE = np.zeros_like(SCAN), np.zeros_like(SCAN)
for _j in range(len(RUN18['memory'])):
    _o = N_NOW + _j * (C.MEMORY_BINS + 3)
    MSCAN[_o:_o + C.MEMORY_BINS] = True
    MPOSE[_o + C.MEMORY_BINS:_o + C.MEMORY_BINS + 3] = True


_tip_start = E.RaceEnvV2._tip_start


def _logged_tip_start(self, tr, r, targets=None, seconds=None):
    """RaceEnvV2._tip_start, noting which kind of start the env chose (for the report)."""
    self._start_kind = 'dead' if targets is not None else 'tip'
    return _tip_start(self, tr, r, targets, seconds)


E.RaceEnvV2._tip_start = _logged_tip_start


def check_dead_pool(tracks, seconds, draws=200):
    """gpu_bank's dead-end draws against RaceEnvV2._tip_start(targets=_dead_ends) from the same generator state:
    (tracks with traps, draws, worst position difference m, worst yaw difference rad, speed shares outside 0.6..1)."""
    from gpu_bank import _tip_draws
    stub = E.RaceEnvV2.__new__(E.RaceEnvV2)
    stub.tip_seconds = (2.0, 3.0)
    n_tr, n, d_pos, d_yaw, bad_v = 0, 0, 0.0, 0.0, 0
    for tr in tracks:
        dead = E.RaceEnvV2._dead_ends(tr)
        if not dead:
            continue
        n_tr += 1
        for k in range(draws):
            x, y, yaw, v = _tip_start(stub, tr, np.random.default_rng(k), dead, seconds)
            row = _tip_draws(tr, np.random.default_rng(k), 1, seconds, dead)[0][0]
            d_pos = max(d_pos, math.hypot(x - row[0], y - row[1]))
            d_yaw = max(d_yaw, abs(yaw - row[2]))
            bad_v += not (0.6 * row[3] - 1e-9 <= v <= row[3] + 1e-9)
            n += 1
    return n_tr, n, d_pos, d_yaw, bad_v


class Recorder:
    """Wraps a numpy Generator and records the uniform draws (the env's step timing)."""

    def __init__(self, g):
        self.g, self.log = g, []

    def uniform(self, *a, **k):
        v = self.g.uniform(*a, **k)
        self.log.append(v)
        return v

    def __getattr__(self, name):
        return getattr(self.g, name)


def cpu_timing(env, log):
    """(dt, t_obs) of the CPU env's last step, rebuilt from its draws exactly as RaceEnvV2._advance makes them."""
    dt = 0.05
    if env.timing:
        dt += float(log[0])
        if float(log[1]) < env.late_prob:
            dt += float(log[2])
    return dt, max(0.001, dt - env.obs_delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=160)
    ap.add_argument('--speed', type=float, default=0.9, help="the teacher's share of its planned speed")
    ap.add_argument('--lidar', choices=('f32', 'f64'), default='f32', help="the batched env's LiDAR precision")
    ap.add_argument('--long', action='store_true', help='episodes of up to 800 steps (3 laps), to check laps and lap times')
    a = ap.parse_args()
    import torch
    import bank as TB
    if a.long:
        RUN18['max_steps'] = 800
        a.steps = max(a.steps, 800)
    from gpu_bank import GpuBank
    from batch_env import BatchRaceEnv
    from sim import TrackPack, exact_lap_time, is_mps
    mps = is_mps(a.device)
    if mps and a.lidar == 'f64':
        sys.exit('--lidar f64: Metal has no float64')
    if wp is not None:
        wp.init()
    entries = [(os.path.join(E.T.V2_TRACKS, 'icra'), False, False), (E.T.ensure_generated(3), True, False),
               TB.entries([TB.split('hairpin_styled')[1][0]], 'hairpin_styled')[1],
               TB.entries([TB.split('concave_styled')[1][2]], 'concave_styled')[2],
               TB.val_entries(['concave_deadv'])[1], TB.val_entries(['hairpin_divv'])[2]]
    if a.quick:
        entries = [entries[0], entries[4], entries[5]]
    E.preload(entries)                                     # CPU envs and the bank share the same track objects
    tracks = [E.TRACKS[e] for e in entries]
    bank = GpuBank(tracks=tracks, wall_margin=RUN18['wall_margin'], device=a.device, pool_size=64, lidar64=not mps,
                   dead_seconds=RUN18['dead_seconds'])
    pool_check = check_dead_pool(tracks, RUN18['dead_seconds'])
    has_dead_ok = all(bool(bank.has_dead[k]) == bool(E.RaceEnvV2._dead_ends(tr)) for k, tr in enumerate(tracks))
    import teacher as TE
    fork = []                                              # does the fork slowing change the teacher's plan here?
    for tr in tracks:
        if E.RaceEnvV2._dead_ends(tr):
            free_v = TE.speed_plan(tr.teacher.xy)[0]          # as load_track's Teacher (safety 0.85), no cap
            fork.append((tr.name, float(np.sum(0.1 / np.maximum(free_v, 0.1))), tr.teacher.lap_time,
                         float(np.abs(free_v - tr.teacher.v).max())))
    from sim import BatchLidar
    # for telling float32 ray marching from real differences (on 'mps': Warp's float64 kernel on the CPU device)
    lidar64 = BatchLidar(TrackPack(tracks, RUN18['wall_margin'], 'cpu', lidar64=True) if mps else bank.pack,
                         precision='f64')
    settings = [dict(randomize=False, timing=False), dict(randomize=False, timing=True),
                dict(randomize=True, timing=False), dict(randomize=True, timing=True)]
    cpu, labels = [], []
    for ei, e in enumerate(entries):
        for si, st in enumerate(settings):
            for model in (V.MODEL_TWIN, V.MODEL_EMPIRICAL):
                for k in range(3):                         # starts: random (with tip starts), random, fixed
                    seed = 1000 * ei + 100 * si + 10 * model + k
                    cfg = dict(RUN18, dead_share=1.0) if k == 1 else RUN18
                    env = E.make_env(seed=seed, bank=[e], model=model, random_start=k < 2, **st, **cfg)
                    own = copy.copy(tracks[ei])                # a teacher has state (its last line index): one per env
                    own.teacher = copy.copy(tracks[ei].teacher)
                    env._cache[tuple(e)] = own
                    env.set_shaping(2.0)
                    env.set_teacher_label(LABEL_SPEED)
                    env.set_trap_labels(True)
                    cpu.append(env)
                    labels.append(f"{tracks[ei].name} rand={st['randomize']} timing={st['timing']} "
                                  f"{'twin' if model == 0 else 'emp'} {'random' if k < 2 else 'fixed'} start")
    n = len(cpu)
    genv = BatchRaceEnv(bank, n, seed=0, auto_reset=False, lidar_precision=a.lidar,
                        **{k: v for k, v in RUN18.items() if k not in ('wall_margin', 'dead_seconds')})
    genv.set_shaping(2.0)
    genv.set_teacher_label(LABEL_SPEED)
    genv.set_trap_labels(True)
    td = genv.td
    f64 = genv.real                                        # float64 tensors (float32 on 'mps')
    # reset both
    for env in cpu:
        env._start_kind = 'random' if env.random_start else 'fixed'
    obs_c = np.stack([env.reset()[0] for env in cpu])
    starts = {k: sum(env._start_kind == k for env in cpu) for k in ('random', 'tip', 'dead', 'fixed')}
    snaps = np.array([env.snapshot for env in cpu])
    idx = torch.arange(n, device=td)
    t_idx = torch.as_tensor([bank.index[env.track.name] for env in cpu], device=td)
    # parameters and start as float64 numpy: the physics is reset from them exactly on every device
    obs_g = genv.reset_to(idx, t_idx, np.stack([env.params for env in cpu]), snaps[:, 0], snaps[:, 1],
                          snaps[:, 2], snaps[:, 3], f64(np.zeros(n)), f64(np.zeros(n)),
                          f64([env.late_prob for env in cpu]), f64([env.obs_delay for env in cpu])).cpu().numpy()
    reset_d = float(np.abs(obs_c - obs_g).max())
    worst = dict(scan=0.0, tail=0.0, mem_scan=0.0, reward=0.0, s=0.0)
    worst_at = dict(worst)
    pose_explained, f32_explained, unexplained, mem_big, mem_unexplained = 0, 0, [], 0, []
    scan_off = {i: {0: float(np.abs(obs_c[i][SCAN] - obs_g[i][SCAN]).max()) > TOL['obs']} for i in range(n)}
    rec = []
    for env in cpu:
        r = Recorder(env.np_random)
        env.np_random = r
        rec.append(r)
    alive = np.ones(n, bool)
    mismatch = []
    flags_ok = laps_ok = 0
    compared = 0
    rng = np.random.default_rng(5)
    t0 = time.time()
    ended = dict(crash=0, truncated=0)
    kinds = dict(wall=0, slide=0, spin=0, stall=0, power=0)
    flips = flips_after = 0
    lap_dt, d_pos, lap_dev = [], [], []
    big_ds = []
    teach_n = teach_ok = 0
    teach_worst = []
    teach_why = []
    lab = dict(n=0, teach_ok=0, near_ok=0, near_pos=0, trap_ok=0, trap_pose=0, trap_bins=0, trap_pos=0, trap_bad=[],
               teach_worst=[])
    flipped = np.zeros(n, bool)
    lap_steps = 0
    for step in range(a.steps):
        acts = np.zeros((n, 2), np.float32)
        bstate = np.stack([v.cpu().numpy().astype(np.float64) for v in genv.phys.rear_axle()], 1)   # the batched state
        bti = genv.teacher_i.cpu().numpy()
        teach_g = genv.expert_action(a.speed).cpu().numpy()
        gti = genv.teacher_i.cpu().numpy()
        for i, env in enumerate(cpu):
            if alive[i]:
                own_i = env.track.teacher._i
                teach_c = env.expert_action(a.speed)
                dt_a = np.abs(teach_c - teach_g[i])
                teach_n += 1
                teach_ok += bool(dt_a.max() <= 1e-3)
                teach_worst.append(float(dt_a.max()))
                if dt_a.max() > 1e-3:                          # the CPU teacher at the batched state, same line index?
                    tc = copy.copy(env.track.teacher)
                    tc._i = None if bti[i] < 0 else int(bti[i])
                    t_at = tc.action(*bstate[i], env.use_envelope, a.speed)
                    teach_why.append(dict(step=step, car=i, d=float(dt_a.max()), same_i=own_i == tc._i or
                                          (own_i is None and bti[i] < 0),
                                          at_batched=float(np.abs(t_at - teach_g[i]).max()),
                                          i_cpu=env.track.teacher._i, i_gpu=int(gti[i]), i_at=tc._i,
                                          v=float(bstate[i][3]), cpu=teach_c.round(4).tolist(),
                                          gpu=teach_g[i].round(4).tolist()))
                acts[i] = np.clip(teach_c + rng.normal(0, 0.05, 2), -1, 1)
        dts, tobs = np.full(n, 0.05), np.full(n, 0.05)
        res_c = [None] * n
        before = [(env.prev_i, env.prev_s) for env in cpu]
        for i, env in enumerate(cpu):
            if alive[i]:
                rec[i].log.clear()
                res_c[i] = env.step(acts[i])
                dts[i], tobs[i] = cpu_timing(env, rec[i].log)
        og, rg, tg, trg, ig = genv.step(torch.as_tensor(acts, device=td), dt=genv.times(dts), t_obs=genv.times(tobs))
        og, rg, tg, trg = og.cpu().numpy(), rg.cpu().numpy(), tg.cpu().numpy(), trg.cpu().numpy()
        ig = {k: v.cpu().numpy() for k, v in ig.items() if torch.is_tensor(v)}
        gpose = genv.obs_pose[:, :3].cpu().numpy()           # the batched env's own snapshot poses
        g_lp = genv._lidar_pose.cpu().numpy() if mps else None   # and its LiDAR poses (float32 on 'mps')
        gx, gy = (v.cpu().numpy() for v in genv.phys.rear_axle()[:2])
        gi, gs = genv.prev_i.cpu().numpy(), genv.prev_s.cpu().numpy()
        for i in range(n):
            if not alive[i]:
                continue
            oc, rc, tc, trc, ic = res_c[i]
            compared += 1
            d = np.abs(oc - og[i])
            d_scan, d_tail, d_mpose, d_mscan = float(d[SCAN].max()), float(d[TAIL].max()), \
                float(d[MPOSE].max()) if MPOSE.any() else 0.0, float(d[MSCAN].max()) if MSCAN.any() else 0.0
            d_r = abs((rc - ic['r_progress']) - (float(rg[i]) - float(ig['r_progress'][i])))
            d_ds = abs(ic['r_progress'] - float(ig['r_progress'][i])) / E.REWARD_WEIGHTS['progress']
            if ic['r_progress'] / E.REWARD_WEIGHTS['progress'] > 1.0:     # more than 1 m of progress in one step
                big_ds.append((step, i, round(ic['r_progress'] / E.REWARD_WEIGHTS['progress'], 3),
                               round(float(ig['r_progress'][i]) / E.REWARD_WEIGHTS['progress'], 3)))
            d_s = abs(ic['progress_m'] - float(ig['progress_m'][i]))
            for k, v in (('scan', d_scan), ('tail', max(d_tail, d_mpose)), ('mem_scan', d_mscan), ('reward', d_r),
                         ('s', d_s)):
                if v > worst[k]:
                    worst[k], worst_at[k] = v, (step, i)
            same_flags = all(bool(ic[k]) == bool(ig[k][i]) for k in ('wall', 'slide', 'spin', 'stall', 'power', 'crash'))
            same_flags &= (bool(tc) == bool(tg[i])) and (bool(trc) == bool(trg[i]))
            flags_ok += same_flags
            laps_ok += ic['laps'] == int(ig['laps'][i])
            if ic['r_lap']:
                lap_steps += 1
                if mps:        # float32 clock on the device: the exact lap time from its sub-step counts
                    lap_dt.append(abs(ic['lap_times'][-1] - float(exact_lap_time(ig['lap_k0'][i], ig['sim_k'][i]))))
                    lap_dev.append(abs(ic['lap_times'][-1] - float(ig['lap_time'][i])))
                else:
                    lap_dt.append(abs(ic['lap_times'][-1] - float(ig['lap_time'][i])))
            d_pos.append(np.hypot(cpu[i].car.x - gx[i], cpu[i].car.y - gy[i]))
            scan_ok = d_scan <= TOL['obs']
            scan_off[i][step + 1] = not scan_ok
            if not scan_ok:                                    # does the CPU's own scan at the batched pose agree?
                x, y, yaw = gpose[i]
                if mps:   # float32 bookkeeping: the LiDAR pose itself is computed in float32, so use the env's own
                    lp = g_lp[i:i + 1].astype(np.float64)
                    sc = np.concatenate([C.preprocess_scan(cpu[i].track.scan(*lp[0])),
                                         C.preprocess_scan_min(cpu[i].track.scan(*lp[0]))])
                else:
                    sc = env_scan(cpu[i].track, x, y, yaw)
                d2 = float(np.abs(sc - og[i][SCAN]).max())
                if d2 <= TOL['obs']:
                    pose_explained += 1
                    scan_ok = True
                elif a.lidar == 'f32':                         # or the same kernel in float64 at that pose?
                    if not mps:
                        lp = np.array([[x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw]])
                    r64 = lidar64.scan(lp, np.array([bank.index[cpu[i].track.name]], np.int32))[0]
                    sc64 = np.concatenate([C.preprocess_scan(r64), C.preprocess_scan_min(r64)])
                    r32 = genv.lidar.scan(lp, np.array([bank.index[cpu[i].track.name]], np.int32))[0]
                    sc32 = np.concatenate([C.preprocess_scan(r32), C.preprocess_scan_min(r32)])
                    if float(np.abs(sc64 - sc).max()) <= TOL['obs'] and float(np.abs(sc32 - og[i][SCAN]).max()) <= TOL['obs']:
                        f32_explained += 1
                        scan_ok = True
                if not scan_ok:
                    unexplained.append((step, i, d_scan, d2))
            if d_mscan > TOL['obs']:                           # a past scan that was off explains it
                mem_big += 1
                ln = step + 2                                   # scans in the memory: the reset one and one per step
                causes = [scan_off[i].get(max(0, ln - 1 - k), False) for k in RUN18['memory']]
                if not any(causes):
                    mem_unexplained.append((step, i, d_mscan))
            prog_ok = d_s <= TOL['s'] and d_ds <= TOL['s'] and d_r <= TOL['reward']
            if not prog_ok and cpu[i].prev_i != gi[i]:          # nearest centre-line point flipped? (CPU's own projection)
                s2, _, i2 = cpu[i].track.project(gx[i], gy[i], before[i][0])
                if i2 == gi[i] and abs(s2 - gs[i]) < 1e-4:
                    flips += 1
                    prog_ok = flipped[i] = True
            elif not prog_ok and flipped[i]:                   # the step after a flip pays the difference back
                flips_after += 1
                prog_ok, flipped[i] = True, False
            else:
                flipped[i] = False
            if not (same_flags and scan_ok and d_tail <= TOL['obs'] and d_mpose <= TOL['obs'] and prog_ok):
                mismatch.append(dict(step=step, car=i, label=labels[i], d_scan=d_scan, d_tail=d_tail, d_mpose=d_mpose,
                                     d_reward=d_r, d_progress=d_s, terms={k: (round(float(ic[k]), 5), round(float(ig[k][i]), 5)) for k in ic if k.startswith("r_") and abs(float(ic[k]) - float(ig[k][i])) > 1e-4},
                                     cpu={k: bool(ic[k]) for k in ('wall', 'slide', 'spin', 'stall', 'power')},
                                     gpu={k: bool(ig[k][i]) for k in ('wall', 'slide', 'spin', 'stall', 'power')}))
            if not (tc or trc):                                # labels (the CPU gives none on a step that ends it)
                lab['n'] += 1
                dta = float(np.abs(ic['teacher_action'] - ig['teacher_action'][i]).max())
                lab['teach_worst'].append(dta)
                lab['teach_ok'] += dta <= 1e-3
                lab['near_ok'] += bool(ic['near_dead']) == bool(ig['near_dead'][i])
                lab['near_pos'] += bool(ic['near_dead'])
                tdc, tdg = np.asarray(ic['trap_dirs']), ig['trap_dirs'][i]
                lab['trap_pos'] += int(tdc.sum())
                if np.array_equal(tdc, tdg):
                    lab['trap_ok'] += 1
                else:                                          # the CPU's labels at the batched env's own pose?
                    lab['trap_bins'] += int((tdc != tdg).sum())
                    x, y, yaw = gpose[i]
                    lx, ly = x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw)
                    sc = cpu[i].track.scan(lx, ly, yaw)
                    if np.array_equal(E.trap_directions(cpu[i].track, lx, ly, yaw, sc), tdg):
                        lab['trap_pose'] += 1
                    else:
                        lab['trap_bad'].append((step, i))
            if tc or trc:
                alive[i] = False
                ended['crash' if tc else 'truncated'] += 1
                for k in ('wall', 'slide', 'spin', 'stall', 'power'):
                    kinds[k] += bool(ic[k])
        if not alive.any():
            break
    print(f'{n} cars ({len(entries)} tracks x {len(settings)} settings x 2 models x 3 starts), {compared} car-steps '
          f'compared in {time.time() - t0:.0f} s; episodes ended: {ended}, still running at the end: {int(alive.sum())}; crash kinds {kinds}; laps completed on {lap_steps} car-steps')
    d_pos = np.array(d_pos) * 1000
    print(f'rear-axle position, CPU vs batched: median {np.median(d_pos):.4f} mm, p99 {np.percentile(d_pos, 99):.4f} mm, '
          f'max {d_pos.max():.4f} mm; lap times: {len(lap_dt)} laps, worst difference '
          f'{max(lap_dt, default=0.0):.3f} s'
          + (f' (from the sub-step counts; the device\'s float32 lap_time: worst {max(lap_dev, default=0.0):.4f} s, '
             f'off by more than 1 ms on {sum(d > 0.0011 for d in lap_dev)})' if mps else ''))
    tw = np.array(teach_worst)
    print(f'teacher action (batched expert_action vs RaceEnvV2.expert_action): within 1e-3 on {teach_ok}/{teach_n} '
          f'car-steps, median difference {np.median(tw):.1e}, p99 {np.percentile(tw, 99):.1e}, max {tw.max():.2f} '
          f'(the CPU teacher at the CPU state, the batched one at the batched state)')
    tw_at = np.array([w['at_batched'] for w in teach_why]) if teach_why else np.zeros(0)
    print(f'teacher action off by more than 1e-3 on {len(teach_why)} car-steps: the CPU teacher at the batched state '
          f'(and its line index) agrees within 1e-3 on {int((tw_at <= 1e-3).sum())}; the nearest line point differs '
          f'on {sum(w["i_cpu"] != w["i_gpu"] for w in teach_why)} (the CPU teacher at the batched state picks the '
          f'batched point on {sum(w["i_at"] == w["i_gpu"] for w in teach_why)}); first cases {teach_why[:3]}')
    print(f'reset observations: worst |difference| {reset_d:.2e} (scan bins off on '
          f'{sum(v[0] for v in scan_off.values())} cars: same causes as below, checked from step 1 on)')
    for k, name in (('scan', 'LiDAR bins'), ('tail', 'speed / steering / yaw rate / accelerations / memory poses'),
                    ('mem_scan', 'memory scans'), ('reward', 'reward without the progress term'), ('s', 'progress (m)')):
        print(f'worst |{name} difference| {worst[k]:.2e} at (step, car) {worst_at[k]}')
    print(f'progress or reward beyond tolerance on {flips} car-steps where the nearest centre-line point flipped (the '
          f'CPU\'s own projection at the batched pose picks the batched index) and on {flips_after} steps right after')
    print(f'steps with more than 1 m of progress: {len(big_ds)}, the first (step, car, CPU m, batched m): {big_ds[:10]}')
    print(f'flags (wall, slide, spin, stall, power, crash) and done identical on {flags_ok}/{compared} car-steps, '
          f'laps on {laps_ok}/{compared}')
    print(f'LiDAR bins ({a.lidar}) within {TOL["obs"]} on {compared - pose_explained - f32_explained - len(unexplained)}'
          f'/{compared} car-steps. Off on the rest, explained: {pose_explained} by the pose (the CPU scanner at the batched '
          f'env\'s own pose, float32 physics a fraction of a mm away, agrees: a beam grazing a corner or slipping through a gap), {f32_explained} by float32 '
          f'ray marching (the float64 kernel at that pose agrees with the CPU); unexplained: {len(unexplained)} '
          f'{unexplained[:5]}')
    print(f'memory scans beyond {TOL["obs"]} on {mem_big}/{compared} car-steps, all but {len(mem_unexplained)} from a '
          f'past scan that was off {mem_unexplained[:5]}')
    tl = np.array(lab['teach_worst'])
    print(f"starts: {starts}; dead-end start pool vs RaceEnvV2._tip_start on {pool_check[0]} tracks with traps, "
          f"{pool_check[1]} draws: worst position {pool_check[2]:.1e} m, yaw {pool_check[3]:.1e} rad, speed outside "
          f"0.6-1.0 x the line's {pool_check[4]}; has_dead matches _dead_ends on every track: {has_dead_ok}")
    print(f"labels on {lab['n']} car-steps: teacher_action within 1e-3 on {lab['teach_ok']} (median {np.median(tl):.1e}, "
          f"max {tl.max():.2f}); near_dead identical on {lab['near_ok']} (true on {lab['near_pos']}); trap_dirs identical "
          f"on {lab['trap_ok']} ({lab['trap_pos']} bins set on the CPU side); off on {lab['n'] - lab['trap_ok']} car-steps "
          f"({lab['trap_bins']} bins), of which {lab['trap_pose']} equal the CPU's labels at the batched pose, "
          f"unexplained {len(lab['trap_bad'])} {lab['trap_bad'][:5]}")
    print(f"teacher: TURN_CAP {TE.TURN_CAP}, FORK_SLOW {TE.FORK_SLOW}; on the tracks with traps, planned lap without / "
          f"with the fork slowing (s) and the largest speed cut (m/s): "
          + ', '.join(f'{nm} {l0:.2f} / {l1:.2f}, {dv:.2f}' for nm, l0, l1, dv in fork))
    labels_ok = (lab['teach_ok'] >= 0.99 * lab['n'] and lab['near_ok'] == lab['n'] and not lab['trap_bad']
                 and pool_check[2] < 1e-9 and pool_check[3] < 1e-9 and pool_check[4] == 0 and has_dead_ok)
    for m in mismatch[:20]:
        print('  MISMATCH', m)
    ok = (not mismatch and not mem_unexplained and max(lap_dt, default=0.0) <= 0.0011 and teach_ok >= 0.99 * teach_n
          and labels_ok)
    print('PASS' if ok else f'FAIL ({len(mismatch)} car-steps outside tolerance {TOL})')
    sys.exit(0 if ok else 1)


def env_scan(tr, x, y, yaw):
    """The CPU env's 216 scan bins (mean, min) at a rear-axle pose, noise off."""
    sc = tr.scan(x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw)
    return np.concatenate([C.preprocess_scan(sc), C.preprocess_scan_min(sc)])


if __name__ == '__main__':
    main()
