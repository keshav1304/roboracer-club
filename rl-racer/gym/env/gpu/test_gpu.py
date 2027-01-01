"""Stage 1 checks: the Warp physics and LiDAR against the CPU reference (vehicle.simulate, ScanSimulator2D, contract's
scan pooling), on generated tracks, with the same command sequences. From rl-racer/gym:

    python env/gpu/test_gpu.py                       # full run: 20 tracks, 600 rollouts of 2 s, throughput (~10 min)
    python env/gpu/test_gpu.py --quick               # 6 tracks, 120 rollouts, short throughput run (~2 min)
    python env/gpu/test_gpu.py --device cuda:0       # on an NVIDIA GPU
    python env/gpu/test_gpu.py --device mps          # the Metal kernels on an Apple GPU (no float64 LiDAR)
    python env/gpu/test_gpu.py --no-kahan            # plain float32 summation of the pose, to see what Kahan buys

What it does:
1. Builds ~20 tracks with the repo's own generators (env/tracks.py gen*, track_bank concave / hairpin families, plain
   and styled walls, some mirrored or reversed) plus ICRA and the practice track, each with its teacher line.
2. Drives 2 s rollouts on the CPU (vehicle.Car stepped exactly as RaceEnvV2._advance steps it, randomised physics
   with 30 % on the empirical model, the env's timing faults: command delays, observation delay, jitter, late steps,
   and run18's wall margin of 0.045 m). Half are the teacher at 0.9 to 1.3 x its planned speed with action noise (to
   reach the slide limit), half random smooth actions (walls, spins). Their commands, step lengths and observation
   times are recorded.
3. Replays the same commands on the Warp kernels, all rollouts at once (one car per rollout, several tracks in one
   pack), and compares: centre-of-mass position after 20 and 40 control steps (about 1 and 2 s) where neither side
   has crashed, and the first crash (control step and kind: wall, slide, spin) of every rollout.
4. LiDAR: at the CPU's own snapshot poses, ranges and the 108 mean and 108 min bins against ScanSimulator2D +
   contract.preprocess_scan / preprocess_scan_min; the noise and dropout path statistically against the env's.
5. Throughput, car-steps per second (one 50 ms control step of one car = 200 physics sub-steps, a 1,081-beam scan
   and the pooling), for 1, 64, 1,024 and 4,096 cars on the Warp device, against the CPU path (numba physics +
   ScanSimulator2D + contract pooling, one car after another in one process, which is what each env worker does).

Writes the tables to env/gpu/results/stage1_<device>.md and prints them. Exit code 1 if an accuracy mark fails.
"""
from __future__ import annotations

import argparse
import json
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

try:
    import warp as wp                                      # noqa: E402
    wp.config.quiet = True
except ImportError:                                        # pragma: no cover
    wp = None

import contract as C                                       # noqa: E402
import race_env_v2 as E                                    # noqa: E402
import tracks as T                                         # noqa: E402
import vehicle as V                                        # noqa: E402
from sim import BatchLidar, BatchPhysics, TrackPack, is_mps, sync   # noqa: E402


def to_np(a):
    """A Warp array or a torch tensor (any device) as a numpy copy."""
    return a.cpu().numpy().copy() if hasattr(a, 'cpu') else a.numpy().copy()

WALL_MARGIN = 0.045                                        # run18's
STEPS = 40                                                 # 2 s of control steps
MARKS = dict(pos_1s_mm=1.0, lidar_bin_median_cm=1.0, flag_agree=0.99)


# ---- tracks ---------------------------------------------------------------------------------------
def build_tracks(n: int):
    """n tracks from the repo's generators (built on first use, cached under the gitignored cache folders)."""
    import bank as B
    picks = [(os.path.join(T.V2_TRACKS, 'icra'), False, False), (os.path.join(T.V2_TRACKS, 'practice'), True, False)]
    fams = [('concave', 0), ('concave_styled', 0), ('hairpin', 0), ('hairpin_styled', 0)]
    k = 0
    while len(picks) < n:
        if k % 3 == 0:
            i = k // 3
            picks.append((T.ensure_generated(i), bool(i % 2), bool((i // 2) % 2)))
        else:
            f, _ = fams[k % 4]
            val = B.split(f)[1]
            j = (k // 4) % len(val)
            picks.append(B.entries([val[j]], f)[k % 4])
        k += 1
    out = []
    for e in picks[:n]:
        out.append(E.load_track(e))
    return out


# ---- CPU reference --------------------------------------------------------------------------------
def cpu_step(car, steer_cmd, thr_cmd, dt, t_obs, tr, edt):
    """RaceEnvV2._advance's physics part, line by line: command, run to the observation, snapshot, run the rest."""
    car.command(steer_cmd, thr_cmd)
    out1 = car.run(t_obs, edt, tr.ox, tr.oy, tr.res)
    snap = (car.x, car.y, car.yaw, car.speed)
    out2 = car.run(dt - t_obs, edt, tr.ox, tr.oy, tr.res) if out1[V.O_COL] == 0 and dt > t_obs else np.zeros(6)
    out = np.maximum(out1, out2)
    out[V.O_TSF], out[V.O_TSR] = out1[V.O_TSF] + out2[V.O_TSF], out1[V.O_TSR] + out2[V.O_TSR]
    wall = bool(out[V.O_COL] > 0)
    slide = bool(out[V.O_TSF] > E.SLIDE_TIME or out[V.O_TSR] > E.SLIDE_TIME)
    spin = bool(out[V.O_BETA] > E.SPIN_BETA)
    return snap, (wall, slide, spin), out


def random_start(tr, r):
    """RaceEnvV2.reset's random start."""
    for _ in range(50):
        s0 = float(r.uniform(0, tr.length))
        i = int(round(s0 / 0.1)) % tr.n
        ey = float(r.uniform(-1, 1)) * max(0.0, 0.6 * (min(tr.wr[i], tr.wl[i]) - 0.3))
        x, y, yaw, i = tr.pose_at(s0, ey, float(r.uniform(-0.2, 0.2)))
        v0 = float(r.uniform(0.0, 5.0)) if r.uniform() < 0.7 else 0.0
        if all(tr.free(x + dx, y + dy, 0.2) for dx, dy in ((0, 0), (0.25 * math.cos(yaw), 0.25 * math.sin(yaw)),
                                                           (-0.25 * math.cos(yaw), -0.25 * math.sin(yaw)))):
            break
    return x, y, yaw, v0


def make_rollouts(tracks, per_track, seed=0):
    """CPU closed-loop rollouts; returns a list of dicts with everything needed to replay them."""
    rng = np.random.default_rng(seed)
    rolls = []
    for ti, tr in enumerate(tracks):
        edt = np.ascontiguousarray(tr.edt - WALL_MARGIN)
        for j in range(per_track):
            teacher = j % 2 == 0
            model = V.MODEL_EMPIRICAL if rng.uniform() < 0.3 else V.MODEL_TWIN
            p = V.sample_params(rng, model, True)
            x, y, yaw, v0 = random_start(tr, rng)
            car = V.Car(p)
            car.reset(x, y, yaw, v0)
            car.command(0.0, v0 / 24.4)
            tr.teacher.reset()
            late_prob = float(rng.uniform(*E.TIMING['late_prob']))
            obs_delay = float(rng.uniform(*E.TIMING['obs_delay']))
            scale = float(rng.uniform(0.9, 1.3))
            a_ou = np.array([0.0, 0.3])
            v_obs = v0
            cmds, dts, tobs, snaps, flags, coms, outs, times = [], [], [], [], [], [], [], []
            for s in range(STEPS):
                if teacher:
                    a = tr.teacher.action(car.x, car.y, car.yaw, car.speed, True, scale)
                    a = np.clip(a + rng.normal(0, 0.1, 2), -1, 1)
                else:
                    a_ou += 0.3 * (np.array([0.0, 0.4]) - a_ou) + rng.normal(0, [0.35, 0.3])
                    a = np.clip(a_ou, -1, 1)
                steer, thr = C.action_to_commands(a, v_obs, True)
                dt = C.DT_CONTROL + float(rng.uniform(-E.TIMING['step_jitter'], E.TIMING['step_jitter']))
                if rng.uniform() < late_prob:
                    dt += float(rng.uniform(*E.TIMING['late_extra']))
                t_obs = max(0.001, dt - obs_delay)
                snap, fl, out = cpu_step(car, steer, thr, dt, t_obs, tr, edt)
                v_obs = snap[3]
                cmds.append((steer, thr)); dts.append(dt); tobs.append(t_obs)
                snaps.append(snap); flags.append(fl); coms.append(car.st[:3].copy()); outs.append(out); times.append(car.t)
            rolls.append(dict(track=ti, model=model, teacher=teacher, params=p, start=(x, y, yaw, v0),
                              cmds=np.array(cmds), dt=np.array(dts), t_obs=np.array(tobs), snaps=np.array(snaps),
                              flags=np.array(flags), com=np.array(coms), out=np.array(outs), t=np.array(times)))
    return rolls


def replay_gpu(rolls, pack, device, kahan=True):
    n = len(rolls)
    ph = BatchPhysics(n, pack, device=device, kahan=kahan)
    P = np.stack([r['params'] for r in rolls])
    st = np.array([r['start'] for r in rolls])
    ph.reset(np.arange(n), P, st[:, 0], st[:, 1], st[:, 2], st[:, 3], np.array([r['track'] for r in rolls]))
    ph.command(np.arange(n), 0.0, st[:, 3] / 24.4)
    snaps, flags, coms, outs, times = [], [], [], [], []
    for s in range(STEPS):
        c = np.array([r['cmds'][s] for r in rolls])
        ph.command(np.arange(n), c[:, 0], c[:, 1])
        res = ph.step(np.array([r['dt'][s] for r in rolls]), np.array([r['t_obs'][s] for r in rolls]))
        snaps.append(res['snap']); flags.append(np.stack([res['wall'], res['slide'], res['spin']], 1))
        coms.append(ph.state()[:, :3].copy()); outs.append(res['out'].copy()); times.append(res['t'])
    return dict(snaps=np.stack(snaps, 1), flags=np.stack(flags, 1), com=np.stack(coms, 1), out=np.stack(outs, 1),
                t=np.stack(times, 1))


def first_crash(flags):
    """(step, (wall, slide, spin)) of the first crash in a [steps, 3] flag array, or (None, None)."""
    hit = np.flatnonzero(flags.any(1))
    if not len(hit):
        return None, None
    return int(hit[0]), tuple(bool(v) for v in flags[hit[0]])


def compare_physics(rolls, g):
    rows = {}
    agree, details = [], []
    errs = {(m, s): [] for m in (0, 1) for s in (20, 40)}
    t_ok = []
    for i, r in enumerate(rolls):
        sc, kc = first_crash(r['flags'])
        sg, kg = first_crash(g['flags'][i])
        same = (sc == sg) and (kc == kg)
        agree.append(same)
        if not same:
            details.append(dict(rollout=i, track=r['track'], model=int(r['model']), teacher=bool(r['teacher']),
                                cpu=(sc, kc), gpu=(sg, kg),
                                cpu_out=r['out'][sc if sc is not None else sg].round(4).tolist(),
                                gpu_out=g['out'][i][sg if sg is not None else sc].round(4).tolist()))
        end = STEPS if sc is None else sc                     # compare while the CPU car still drives
        if same:
            t_ok.append(np.array_equal(r['t'][:end], g['t'][i][:end]))
        for s in (20, 40):
            if end >= s and (sg is None or sg >= s):
                d = r['com'][s - 1, :2] - g['com'][i][s - 1, :2]
                errs[(int(r['model']), s)].append(1000 * math.hypot(*d))
    for (m, s), e in errs.items():
        e = np.array(e)
        rows[(m, s)] = dict(n=len(e), median=float(np.median(e)) if len(e) else float('nan'),
                            p95=float(np.percentile(e, 95)) if len(e) else float('nan'),
                            p99=float(np.percentile(e, 99)) if len(e) else float('nan'),
                            max=float(e.max()) if len(e) else float('nan'),
                            within_1mm=float((e <= 1.0).mean()) if len(e) else float('nan'))
    return rows, float(np.mean(agree)), details, float(np.mean(t_ok)) if t_ok else float('nan')


# ---- LiDAR ----------------------------------------------------------------------------------------
def compare_lidar(rolls, tracks, pack, device, g=None, every=4):
    poses, tids, cpu_scans, gpu_poses = [], [], [], []
    for i, r in enumerate(rolls):
        tr = tracks[r['track']]
        sc, _ = first_crash(r['flags'])
        last = STEPS if sc is None else sc + 1
        for s in range(0, last, every):
            x, y, yaw, _ = r['snaps'][s]
            lp = (x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw)
            poses.append(lp)
            tids.append(r['track'])
            cpu_scans.append(tr.scan(*lp))
            if g is not None:
                gx, gy, gyaw, _ = g['snaps'][i][s]
                gpu_poses.append((gx + C.LIDAR_X * math.cos(gyaw), gy + C.LIDAR_X * math.sin(gyaw), gyaw))
    poses, tids, cpu_scans = np.array(poses), np.array(tids, np.int32), np.array(cpu_scans)
    lid = BatchLidar(pack)
    ranges_wp, iters_wp = lid.scan_wp(poses, tids)
    ranges, iters = to_np(ranges_wp), to_np(iters_wp)
    mean_g, min_g = lid.pool(ranges)
    mean_c = np.stack([C.preprocess_scan(s) for s in cpu_scans])
    min_c = np.stack([C.preprocess_scan_min(s) for s in cpu_scans])
    beam_err = np.abs(ranges - cpu_scans).ravel() * 100
    mean_err = np.abs(mean_g - mean_c).ravel() * C.MAX_RANGE * 100
    min_err = np.abs(min_g - min_c).ravel() * C.MAX_RANGE * 100
    out = dict(scans=len(poses), beam=stats(beam_err), mean_bins=stats(mean_err), min_bins=stats(min_err),
               capped=int((iters >= lid.max_iter).sum()), max_iters=int(iters.max()), mean_iters=float(iters.mean()))
    if pack.lidar64:                                           # the float64 kernel, same poses (in float64)
        r64 = BatchLidar(pack, precision='f64').scan(poses, tids)
        out['beam64'] = stats(np.abs(r64 - cpu_scans).ravel() * 100)
        out['mean_bins64'] = stats(np.abs(np.stack([C.preprocess_scan(s) for s in r64]) - mean_c).ravel() * C.MAX_RANGE * 100)
        out['min_bins64'] = stats(np.abs(np.stack([C.preprocess_scan_min(s) for s in r64]) - min_c).ravel() * C.MAX_RANGE * 100)
    if g is not None:                                          # end to end: GPU poses, GPU scan
        e2e = lid.scan(np.array(gpu_poses), tids)
        mg, ng = lid.pool(e2e)
        out['e2e_mean_bins'] = stats(np.abs(mg - mean_c).ravel() * C.MAX_RANGE * 100)
        out['e2e_min_bins'] = stats(np.abs(ng - min_c).ravel() * C.MAX_RANGE * 100)
    # noise and dropout: the same statistics as the env's sensor model (race_env_v2._observe), not the same draws
    rng = np.random.default_rng(1)
    sd, pd = 0.02, 0.01
    m_noisy, n_noisy = lid.pool(ranges, sd, pd, seed=123)
    noisy_cpu = []
    for s in cpu_scans:
        s2 = s + rng.normal(0.0, sd, size=s.shape)
        s2 = np.where(rng.uniform(size=s.shape) < pd, C.MAX_RANGE, s2)
        noisy_cpu.append((C.preprocess_scan(s2), C.preprocess_scan_min(s2)))
    mc = np.stack([a for a, _ in noisy_cpu])
    nc = np.stack([b for _, b in noisy_cpu])
    out['noise'] = dict(sd=sd, dropout=pd,
                        gpu_mean_shift_cm=float((m_noisy - mean_g).mean() * 1000),
                        cpu_mean_shift_cm=float((mc - mean_c).mean() * 1000),
                        gpu_mean_sd_cm=float((m_noisy - mean_g).std() * 1000),
                        cpu_mean_sd_cm=float((mc - mean_c).std() * 1000),
                        gpu_min_shift_cm=float((n_noisy - min_g).mean() * 1000),
                        cpu_min_shift_cm=float((nc - min_c).mean() * 1000))
    return out


def stats(e):
    return dict(median=float(np.median(e)), p95=float(np.percentile(e, 95)), p99=float(np.percentile(e, 99)),
                max=float(e.max()), over_1cm=float((e > 1.0).mean()))


# ---- throughput -----------------------------------------------------------------------------------
def bench_gpu(tracks, pack, device, n, steps, poses_pool, kahan=True):
    """Car-steps/s on the Warp device: physics (walls off, so every car runs all its sub-steps), then physics + LiDAR +
    pooling. Two numbers each: the whole step as Stage 1 runs it (numpy bookkeeping and copies on the host
    included), and the kernels alone (launch + synchronise)."""
    rng = np.random.default_rng(0)
    ph = BatchPhysics(n, pack, device=device, kahan=kahan, check_walls=False)
    P = np.stack([V.sample_params(rng, V.MODEL_EMPIRICAL if rng.uniform() < 0.3 else V.MODEL_TWIN) for _ in range(n)])
    pick = rng.integers(len(poses_pool[0]), size=n)
    pose, tid = poses_pool[0][pick], poses_pool[1][pick]
    ph.reset(np.arange(n), P, pose[:, 0], pose[:, 1], pose[:, 2], 3.0, tid)
    lid = BatchLidar(pack)
    mps = is_mps(device)
    if mps:
        import torch
        pose_wp = torch.as_tensor(pose.astype(np.float32), device=device)
        tid_wp = torch.as_tensor(tid.astype(np.int32), device=device)
        nz = torch.full((n,), 0.02, device=device), torch.full((n,), 0.01, device=device)
    else:
        pose_wp = wp.array(pose.astype(np.float32), device=device)
        tid_wp = wp.array(tid.astype(np.int32), device=device)
        nz = (0.02, 0.01)
    steer = 0.3 * np.sin(np.arange(n))
    # warm up (compiles)
    ph.command(np.arange(n), steer, 0.2)
    ph.step(0.05, 0.04)
    r, _ = lid.scan_wp(pose_wp, tid_wp)
    lid.pool_wp(r, *nz, 0)
    sync(device)
    # whole step, as Stage 1's host code runs it
    t = time.perf_counter()
    for s in range(steps):
        ph.command(np.arange(n), steer * math.cos(s / 7), 0.2)
        ph.step(0.05, 0.04)
    sync(device)
    phys_full = n * steps / (time.perf_counter() - t)
    # kernels alone
    ph.n1.assign(np.full(n, 160, np.int32))
    ph.n2.assign(np.full(n, 40, np.int32))
    ph.kernel_step(check_walls=0)
    sync(device)
    t = time.perf_counter()
    for s in range(steps):
        ph.kernel_step(check_walls=0)
    sync(device)
    phys_k = n * steps / (time.perf_counter() - t)
    t = time.perf_counter()
    for s in range(steps):
        r, _ = lid.scan_wp(pose_wp, tid_wp)
        lid.pool_wp(r, *nz, s)
    sync(device)
    lidar_k = n * steps / (time.perf_counter() - t)
    both_k = 1.0 / (1.0 / phys_k + 1.0 / lidar_k)
    if mps:                                                   # no float64 on Metal
        return dict(phys_full=phys_full, phys_kernel=phys_k, lidar_kernel=lidar_k, both_kernel=both_k,
                    lidar64_kernel=float('nan'))
    lid64 = BatchLidar(pack, precision='f64')
    pose64 = wp.array(pose.astype(np.float64), device=device)
    r, _ = lid64.scan_wp(pose64, tid_wp)
    wp.synchronize_device(device)
    t = time.perf_counter()
    for s in range(steps):
        r, _ = lid64.scan_wp(pose64, tid_wp)
        lid64.pool_wp(r, 0.02, 0.01, s)
    wp.synchronize_device(device)
    lidar64_k = n * steps / (time.perf_counter() - t)
    return dict(phys_full=phys_full, phys_kernel=phys_k, lidar_kernel=lidar_k, both_kernel=both_k, lidar64_kernel=lidar64_k)


def bench_cpu(tracks, poses_pool, n, steps):
    """The CPU path, one car after another in this process: numba vehicle.simulate (walls off, as bench_gpu), then
    ScanSimulator2D + contract pooling."""
    rng = np.random.default_rng(0)
    cars = []
    pick = rng.integers(len(poses_pool[0]), size=n)
    for i in range(n):
        p = V.sample_params(rng, V.MODEL_EMPIRICAL if rng.uniform() < 0.3 else V.MODEL_TWIN)
        c = V.Car(p)
        x, y, yaw = poses_pool[0][pick[i]]
        c.reset(x, y, yaw, 3.0)
        cars.append(c)
    for c in cars:                                              # warm up (numba compile is cached)
        c.command(0.1, 0.2); c.run(0.04); c.run(0.01)
    t = time.perf_counter()
    for s in range(steps):
        for i, c in enumerate(cars):
            c.command(0.3 * math.sin(i) * math.cos(s / 7), 0.2)
            c.run(0.04)
            c.run(0.01)
    phys = n * steps / (time.perf_counter() - t)
    t = time.perf_counter()
    for s in range(steps):
        for i in range(n):
            x, y, yaw = poses_pool[0][pick[i]]
            sc = tracks[poses_pool[1][pick[i]]].scan(x, y, yaw)
            sc = sc + rng.normal(0.0, 0.02, size=sc.shape)
            C.preprocess_scan(sc)
            C.preprocess_scan_min(sc)
    lidar = n * steps / (time.perf_counter() - t)
    return dict(phys=phys, lidar=lidar, both=1.0 / (1.0 / phys + 1.0 / lidar))


# ---- report ---------------------------------------------------------------------------------------
def report(res, path):
    L = []
    a = L.append
    a(f"# Stage 1 results ({res['device']}, {res['when']})\n")
    a(f"{res['n_tracks']} tracks, {res['n_rollouts']} rollouts of {STEPS} control steps (2 s), wall margin "
      f"{WALL_MARGIN} m, pose summation {'Kahan' if res['kahan'] else 'plain float32'}.\n")
    if res.get('metal_check'):
        mc = res['metal_check']
        a(f"Metal compiler check: Kahan sum {mc['kahan_sum']} (plain float32 {mc['plain_sum']}, exact {mc['exact']}), "
          f"isnan works: {mc['isnan_ok']} (so no fast math). No float64 on Metal: no float64 LiDAR rows.\n")
    a('## Physics: centre-of-mass position error vs vehicle.simulate (mm), rollouts clean on both sides at that time\n')
    a('| model | after | rollouts | median | p95 | p99 | max | share within 1 mm |')
    a('|---|---|---|---|---|---|---|---|')
    for (m, s), r in sorted(res['pos'].items()):
        a(f"| {'twin' if m == 0 else 'empirical'} | {s} steps (~{s // 20} s) | {r['n']} | {r['median']:.4f} | "
          f"{r['p95']:.4f} | {r['p99']:.4f} | {r['max']:.4f} | {100 * r['within_1mm']:.1f} % |")
    a('')
    a(f"First crash (control step and kind: wall / slide / spin) the same on {100 * res['flag_agree']:.2f} % of "
      f"rollouts ({res['n_rollouts'] - len(res['flag_details'])} of {res['n_rollouts']}). "
      f"CPU crashes in the window: {res['cpu_crashes']} (wall {res['cpu_kinds'][0]}, slide {res['cpu_kinds'][1]}, "
      f"spin {res['cpu_kinds'][2]}). Clock (sub-step count) identical on {100 * res['clock_same']:.1f} % of agreeing "
      f"rollouts.\n")
    if res['flag_details']:
        a('Disagreements:\n')
        for d in res['flag_details']:
            a(f"- rollout {d['rollout']} (track {d['track']}, {'twin' if d['model'] == 0 else 'empirical'}, "
              f"{'teacher' if d['teacher'] else 'random'}): CPU {d['cpu']}, Warp {d['gpu']}")
        a('')
    li = res['lidar']
    a(f"## LiDAR vs ScanSimulator2D + contract pooling, at the CPU's poses ({li['scans']} scans), cm\n")
    a('| quantity | median | p95 | p99 | max | share over 1 cm |')
    a('|---|---|---|---|---|---|')
    for k, name in (('beam', 'single beams (1,081)'), ('mean_bins', 'mean bins (108)'), ('min_bins', 'min bins (108)'),
                    ('beam64', 'single beams, float64 kernel'), ('mean_bins64', 'mean bins, float64 kernel'),
                    ('min_bins64', 'min bins, float64 kernel'),
                    ('e2e_mean_bins', 'mean bins, GPU poses (end to end)'),
                    ('e2e_min_bins', 'min bins, GPU poses (end to end)')):
        if k in li:
            s = li[k]
            a(f"| {name} | {s['median']:.5f} | {s['p95']:.5f} | {s['p99']:.4f} | {s['max']:.3f} | "
              f"{100 * s['over_1cm']:.4f} % |")
    a('')
    nz = li['noise']
    a(f"Ray marching: {li['mean_iters']:.1f} steps per beam on average, at most {li['max_iters']}, "
      f"{li['capped']} beams hit the iteration cap.\n")
    a(f"Noise {nz['sd']} m and dropout {nz['dropout']} (same model, different random draws): mean bins shift "
      f"{nz['gpu_mean_shift_cm']:.3f} cm (CPU {nz['cpu_mean_shift_cm']:.3f}), spread {nz['gpu_mean_sd_cm']:.3f} cm "
      f"(CPU {nz['cpu_mean_sd_cm']:.3f}); min bins shift {nz['gpu_min_shift_cm']:.3f} cm "
      f"(CPU {nz['cpu_min_shift_cm']:.3f}).\n")
    a(f"## Throughput, car-steps/s (one car, one 50 ms control step: 200 sub-steps + 1,081 beams + pooling)\n")
    B = res.get('backend', 'Warp')
    a(f"{B} device: {res['device']} ({res['device_name']}). CPU path: numba + ScanSimulator2D, one process, "
      f"one core. Physics with the wall check off on both sides, so every car runs all 200 sub-steps.\n")
    a(f'| cars | {B} physics, whole step (host bookkeeping incl.) | {B} physics kernel | {B} LiDAR + pooling kernels | {B} physics + LiDAR kernels | {B} LiDAR float64 + pooling |')
    a('|---|---|---|---|---|---|')
    for n, b in res['bench_gpu'].items():
        a(f"| {n} | {b['phys_full']:,.0f} | {b['phys_kernel']:,.0f} | {b['lidar_kernel']:,.0f} | {b['both_kernel']:,.0f} | "
          + (f"{b['lidar64_kernel']:,.0f} |" if b['lidar64_kernel'] == b['lidar64_kernel'] else 'n/a (no float64) |'))
    b = res['bench_cpu']
    a('')
    a(f"CPU path ({b['n']} cars in a loop): physics {b['phys']:,.0f}, LiDAR + pooling {b['lidar']:,.0f}, "
      f"together {b['both']:,.0f} car-steps/s per core.\n")
    a('## Pass marks\n')
    for k, v in res['marks'].items():
        a(f"- {k}: {v}")
    a('')
    txt = '\n'.join(L)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tracks', type=int, default=20)
    ap.add_argument('--per-track', type=int, default=30)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--no-kahan', action='store_true')
    ap.add_argument('--bench-steps', type=int, default=0)
    ap.add_argument('--cars', default='1,64,1024,4096')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.quick:
        a.tracks, a.per_track = 6, 20
    mps = is_mps(a.device)
    if wp is not None:
        wp.init()
    if mps:
        import platform
        import subprocess
        import metal_kernels as MK
        chk = MK.selfcheck()
        chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
        dev = type('Dev', (), dict(is_cpu=False, name=f'Metal via torch MPS, {chip or platform.machine()}'))()
        print(f'Metal compiler check: {chk}', flush=True)
        if not (chk['kahan_ok'] and chk['isnan_ok']):
            sys.exit('the Metal compiler runs with fast math here: Kahan sums / isnan broken')
    else:
        dev = wp.get_device(a.device)
    t0 = time.time()
    tracks = build_tracks(a.tracks)
    print(f'{len(tracks)} tracks ready in {time.time() - t0:.0f} s: {[tr.name for tr in tracks]}', flush=True)
    t0 = time.time()
    rolls = make_rollouts(tracks, a.per_track)
    print(f'{len(rolls)} CPU rollouts in {time.time() - t0:.0f} s', flush=True)
    pack = TrackPack(tracks, WALL_MARGIN, device=a.device, lidar64=not mps)
    t0 = time.time()
    g = replay_gpu(rolls, pack, a.device, kahan=not a.no_kahan)
    print(f'{"Metal" if mps else "Warp"} replay in {time.time() - t0:.1f} s (includes kernel build on first use)', flush=True)
    pos, agree, details, clock = compare_physics(rolls, g)
    crashes = [first_crash(r['flags']) for r in rolls]
    kinds = np.array([k for s, k in crashes if s is not None]).reshape(-1, 3).sum(0).tolist()
    t0 = time.time()
    lidar = compare_lidar(rolls, tracks, pack, a.device, g)
    print(f'LiDAR comparison in {time.time() - t0:.0f} s', flush=True)
    # throughput
    pool_p, pool_t = [], []
    for r in rolls:
        for s in range(0, STEPS, 8):
            x, y, yaw, _ = r['snaps'][s]
            pool_p.append((x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw))
            pool_t.append(r['track'])
    poses_pool = (np.array(pool_p), np.array(pool_t, np.int32))
    bench = {}
    steps = a.bench_steps or (5 if a.quick else 10)
    for n in [int(v) for v in a.cars.split(',')]:
        s = max(2, min(steps * 20, int(steps * 1024 / max(n, 1)))) if n < 1024 else steps
        bench[n] = bench_gpu(tracks, pack, a.device, n, s, poses_pool, kahan=not a.no_kahan)
        print(f'{"Metal" if mps else "Warp"} {n} cars: {bench[n]}', flush=True)
    n_cpu = 64
    bc = bench_cpu(tracks, poses_pool, n_cpu, 5 if a.quick else 10)
    bc['n'] = n_cpu
    print(f'CPU path: {bc}', flush=True)
    twin1 = pos[(0, 20)]
    marks = {
        'twin position after 1 s, p95 <= 1 mm': f"{'PASS' if twin1['p95'] <= MARKS['pos_1s_mm'] else 'FAIL'} "
                                                 f"(p95 {twin1['p95']:.4f} mm, max {twin1['max']:.4f} mm)",
        'LiDAR bins median <= 1 cm': f"{'PASS' if max(lidar['mean_bins']['median'], lidar['min_bins']['median']) <= MARKS['lidar_bin_median_cm'] else 'FAIL'} "
                                     f"(mean bins {lidar['mean_bins']['median']:.5f} cm, min bins {lidar['min_bins']['median']:.5f} cm)",
        'same crash flags on >= 99 % of 2 s rollouts': f"{'PASS' if agree >= MARKS['flag_agree'] else 'FAIL'} ({100 * agree:.2f} %)",
        '>= 20x the CPU car-steps/s': ('needs a GPU (not measured here)' if dev.is_cpu else
                                       f"{max(b['both_kernel'] for b in bench.values()) / bc['both']:.1f}x (kernels, best batch)"),
    }
    res = dict(device=a.device, device_name=dev.name, backend='Metal' if mps else 'Warp',
               metal_check=(chk if mps else None), when=time.strftime('%Y-%m-%d %H:%M'), n_tracks=len(tracks),
               n_rollouts=len(rolls), kahan=not a.no_kahan, pos=pos, flag_agree=agree, flag_details=details,
               clock_same=clock, cpu_crashes=sum(s is not None for s, _ in crashes), cpu_kinds=kinds, lidar=lidar,
               bench_gpu=bench, bench_cpu=bc, marks=marks)
    name = a.out or os.path.join(HERE, 'results', f"stage1_{a.device.replace(':', '')}{'_nokahan' if a.no_kahan else ''}{'_quick' if a.quick else ''}.md")
    print(report(res, name))
    with open(name.replace('.md', '.json'), 'w') as f:
        json.dump({k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()}) for k, v in res.items()},
                  f, indent=1, default=str)
    ok = all(not v.startswith('FAIL') for v in marks.values())
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
