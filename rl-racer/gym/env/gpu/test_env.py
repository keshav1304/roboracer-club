"""Stage 2 test (a): the batched env step for step against RaceEnvV2. From rl-racer/gym:

    python env/gpu/test_env.py                  # 4 tracks x 4 settings x 2 models x 3 starts = 96 cars, 160 steps
    python env/gpu/test_env.py --lidar f64      # with the float64 LiDAR kernel (matches ScanSimulator2D beam for beam)
    python env/gpu/test_env.py --long           # up to 800 steps and 3 laps: laps and lap times
    python env/gpu/test_env.py --quick          # 2 tracks, 32 cars
    python env/gpu/test_env.py --device cuda:0

How. One CPU env per car (run18's settings: meanmin pooling, memory 5/10/20/40, wall margin 0.045, power rule 8.0,
tip starts 0.3, 150 steps, 3 laps, time 1.0, crash 300, shaping 2.0), and one BatchRaceEnv with that many cars. Each
CPU env resets itself (its own random track entry, physics, start); the batched env is then reset to exactly the same
(reset_to). Every step the teacher of each CPU env (with a little fixed noise) picks the action, both envs take it,
and observation, reward, flags, progress and laps are compared until the episode ends (crash, or truncated at
run18's 150 steps).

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

import warp as wp                                          # noqa: E402

wp.config.quiet = True

import contract as C                                       # noqa: E402
import race_env_v2 as E                                    # noqa: E402
import vehicle as V                                        # noqa: E402

E.SENSOR = dict(lidar_noise=(0.0, 0.0), lidar_dropout=(0.0, 0.0), speed_noise=0.0)   # see the docstring
RUN18 = dict(power_lat=8.0, wall_margin=0.045, max_laps=3, tip_share=0.3, max_steps=150, scan_pool='meanmin',
             reward_weights={'time': 1.0, 'crash': 300}, memory=(5, 10, 20, 40))
TOL = dict(obs=2e-4, reward=2e-3, s=1e-3)             # obs entries are 0..1 (bins: 2e-4 = 2 mm), reward units, m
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
    wp.init()
    entries = [(os.path.join(E.T.V2_TRACKS, 'icra'), False, False), (E.T.ensure_generated(3), True, False),
               TB.entries([TB.split('hairpin_styled')[1][0]], 'hairpin_styled')[1],
               TB.entries([TB.split('concave_styled')[1][2]], 'concave_styled')[2]]
    if a.quick:
        entries = entries[:2]
    E.preload(entries)                                     # CPU envs and the bank share the same track objects
    tracks = [E.TRACKS[e] for e in entries]
    bank = GpuBank(tracks=tracks, wall_margin=RUN18['wall_margin'], device=a.device, pool_size=64, lidar64=True)
    from sim import BatchLidar
    lidar64 = BatchLidar(bank.pack, precision='f64')        # for telling float32 ray marching from real differences
    settings = [dict(randomize=False, timing=False), dict(randomize=False, timing=True),
                dict(randomize=True, timing=False), dict(randomize=True, timing=True)]
    cpu, labels = [], []
    for ei, e in enumerate(entries):
        for si, st in enumerate(settings):
            for model in (V.MODEL_TWIN, V.MODEL_EMPIRICAL):
                for k in range(3):                         # starts: random (with tip starts), random, fixed
                    seed = 1000 * ei + 100 * si + 10 * model + k
                    env = E.make_env(seed=seed, bank=[e], model=model, random_start=k < 2, **st, **RUN18)
                    own = copy.copy(tracks[ei])                # a teacher has state (its last line index): one per env
                    own.teacher = copy.copy(tracks[ei].teacher)
                    env._cache[tuple(e)] = own
                    env.set_shaping(2.0)
                    cpu.append(env)
                    labels.append(f"{tracks[ei].name} rand={st['randomize']} timing={st['timing']} "
                                  f"{'twin' if model == 0 else 'emp'} {'random' if k < 2 else 'fixed'} start")
    n = len(cpu)
    genv = BatchRaceEnv(bank, n, seed=0, auto_reset=False, lidar_precision=a.lidar,
                        **{k: v for k, v in RUN18.items() if k != 'wall_margin'})
    genv.set_shaping(2.0)
    td = genv.td
    f64 = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=td)   # noqa: E731
    # reset both
    obs_c = np.stack([env.reset()[0] for env in cpu])
    snaps = np.array([env.snapshot for env in cpu])
    idx = torch.arange(n, device=td)
    t_idx = torch.as_tensor([bank.index[env.track.name] for env in cpu], device=td)
    obs_g = genv.reset_to(idx, t_idx, f64(np.stack([env.params for env in cpu])), f64(snaps[:, 0]), f64(snaps[:, 1]),
                          f64(snaps[:, 2]), f64(snaps[:, 3]), f64(np.zeros(n)), f64(np.zeros(n)),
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
    lap_dt, d_pos = [], []
    teach_n = teach_ok = 0
    teach_worst = []
    flipped = np.zeros(n, bool)
    lap_steps = 0
    for step in range(a.steps):
        acts = np.zeros((n, 2), np.float32)
        teach_g = genv.expert_action(a.speed).cpu().numpy()
        for i, env in enumerate(cpu):
            if alive[i]:
                teach_c = env.expert_action(a.speed)
                dt_a = np.abs(teach_c - teach_g[i])
                teach_n += 1
                teach_ok += bool(dt_a.max() <= 1e-3)
                teach_worst.append(float(dt_a.max()))
                acts[i] = np.clip(teach_c + rng.normal(0, 0.05, 2), -1, 1)
        dts, tobs = np.full(n, 0.05), np.full(n, 0.05)
        res_c = [None] * n
        before = [(env.prev_i, env.prev_s) for env in cpu]
        for i, env in enumerate(cpu):
            if alive[i]:
                rec[i].log.clear()
                res_c[i] = env.step(acts[i])
                dts[i], tobs[i] = cpu_timing(env, rec[i].log)
        og, rg, tg, trg, ig = genv.step(torch.as_tensor(acts, device=td), dt=f64(dts), t_obs=f64(tobs))
        og, rg, tg, trg = og.cpu().numpy(), rg.cpu().numpy(), tg.cpu().numpy(), trg.cpu().numpy()
        ig = {k: v.cpu().numpy() for k, v in ig.items() if torch.is_tensor(v)}
        gpose = genv.obs_pose[:, :3].cpu().numpy()           # the batched env's own snapshot poses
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
            d_r = abs(rc - float(rg[i]))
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
                lap_dt.append(abs(ic['lap_times'][-1] - float(ig['lap_time'][i])))
            d_pos.append(np.hypot(cpu[i].car.x - gx[i], cpu[i].car.y - gy[i]))
            scan_ok = d_scan <= TOL['obs']
            scan_off[i][step + 1] = not scan_ok
            if not scan_ok:                                    # does the CPU's own scan at the batched pose agree?
                x, y, yaw = gpose[i]
                sc = env_scan(cpu[i].track, x, y, yaw)
                d2 = float(np.abs(sc - og[i][SCAN]).max())
                if d2 <= TOL['obs']:
                    pose_explained += 1
                    scan_ok = True
                elif a.lidar == 'f32':                         # or the same kernel in float64 at that pose?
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
            prog_ok = d_s <= TOL['s'] and d_r <= TOL['reward']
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
                                     d_reward=d_r, d_progress=d_s,
                                     cpu={k: bool(ic[k]) for k in ('wall', 'slide', 'spin', 'stall', 'power')},
                                     gpu={k: bool(ig[k][i]) for k in ('wall', 'slide', 'spin', 'stall', 'power')}))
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
          f'{max(lap_dt, default=0.0):.3f} s')
    tw = np.array(teach_worst)
    print(f'teacher action (batched expert_action vs RaceEnvV2.expert_action): within 1e-3 on {teach_ok}/{teach_n} '
          f'car-steps, median difference {np.median(tw):.1e}, p99 {np.percentile(tw, 99):.1e}, max {tw.max():.2f} '
          f'(the CPU teacher at the CPU state, the batched one at the batched state)')
    print(f'reset observations: worst |difference| {reset_d:.2e} (scan bins off on '
          f'{sum(v[0] for v in scan_off.values())} cars: same causes as below, checked from step 1 on)')
    for k, name in (('scan', 'LiDAR bins'), ('tail', 'speed / steering / yaw rate / accelerations / memory poses'),
                    ('mem_scan', 'memory scans'), ('reward', 'reward'), ('s', 'progress (m)')):
        print(f'worst |{name} difference| {worst[k]:.2e} at (step, car) {worst_at[k]}')
    print(f'progress or reward beyond tolerance on {flips} car-steps where the nearest centre-line point flipped (the '
          f'CPU\'s own projection at the batched pose picks the batched index) and on {flips_after} steps right after')
    print(f'flags (wall, slide, spin, stall, power, crash) and done identical on {flags_ok}/{compared} car-steps, '
          f'laps on {laps_ok}/{compared}')
    print(f'LiDAR bins ({a.lidar}) within {TOL["obs"]} on {compared - pose_explained - f32_explained - len(unexplained)}'
          f'/{compared} car-steps. Off on the rest, explained: {pose_explained} by the pose (the CPU scanner at the batched '
          f'env\'s own pose, float32 physics a fraction of a mm away, agrees: a beam grazing a corner or slipping through a gap), {f32_explained} by float32 '
          f'ray marching (the float64 kernel at that pose agrees with the CPU); unexplained: {len(unexplained)} '
          f'{unexplained[:5]}')
    print(f'memory scans beyond {TOL["obs"]} on {mem_big}/{compared} car-steps, all but {len(mem_unexplained)} from a '
          f'past scan that was off {mem_unexplained[:5]}')
    for m in mismatch[:20]:
        print('  MISMATCH', m)
    ok = not mismatch and not mem_unexplained and max(lap_dt, default=0.0) <= 0.0011 and teach_ok >= 0.99 * teach_n
    print('PASS' if ok else f'FAIL ({len(mismatch)} car-steps outside tolerance {TOL})')
    sys.exit(0 if ok else 1)


def env_scan(tr, x, y, yaw):
    """The CPU env's 216 scan bins (mean, min) at a rear-axle pose, noise off."""
    sc = tr.scan(x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw)
    return np.concatenate([C.preprocess_scan(sc), C.preprocess_scan_min(sc)])


if __name__ == '__main__':
    main()
