"""Throughput of the whole batched env (BatchRaceEnv.step, resets included) against RaceEnvV2 in one process. From
rl-racer/gym:

    python env/gpu/bench_env.py                       # Warp CPU device: 64, 1,024 and 4,096 cars
    python env/gpu/bench_env.py --device cuda:0 --cars 1024,4096,16384
    python env/gpu/bench_env.py --device mps --cars 1024,4096,16384       # the Metal backend

Both run run18's settings (dead-end starts, the teacher with fork slowing, teacher and trap labels on every step, as
train.py's Imitate and TrapAux callbacks ask for; --no-labels turns the labels off) on the same 10 tracks (2 with
traps) with the same simple driver (steering toward the middle of the free space in the scan, throttle a little above
the brake zone), so cars crash and reset at a realistic rate. Reports car-steps per second (one car, one 50 ms control
step) and the share of steps that ended an episode.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GYM = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GYM, 'env'))
sys.path.insert(0, os.path.join(GYM, 'track_bank'))

os.environ.setdefault('TEACHER_TURN_CAP', '0')           # run18's teacher
os.environ.setdefault('TEACHER_FORK_SLOW', '0.6')

try:
    import warp as wp                                      # noqa: E402
    wp.config.quiet = True
except ImportError:                                        # pragma: no cover
    wp = None

import contract as C                                       # noqa: E402
import race_env_v2 as E                                    # noqa: E402

RUN18 = dict(power_lat=8.0, max_laps=3, tip_share=0.3, max_steps=150, scan_pool='meanmin',
             reward_weights={'time': 1.0, 'crash': 300}, memory=(5, 10, 20, 40), dead_share=0.15)
DEAD_SECONDS = (2.0, 4.0)
BEAM_ANGLE = (np.arange(C.LIDAR_BINS) + 0.5) / C.LIDAR_BINS * C.FOV - C.FOV / 2


def driver(obs):
    """Steer toward the scan-weighted direction of free space; throttle action 0.0 (about 0.17 throttle)."""
    xp = np if isinstance(obs, np.ndarray) else __import__('torch')
    scan = obs[..., :C.LIDAR_BINS]
    ang = xp.asarray(BEAM_ANGLE) if xp is np else xp.as_tensor(BEAM_ANGLE, dtype=obs.dtype, device=obs.device)
    w = scan ** 4
    steer = (w * ang).sum(-1) / (w.sum(-1) + 1e-6) / 0.6
    a = xp.stack([steer.clip(-1, 1), xp.zeros_like(steer)], -1) if xp is np else \
        xp.stack([steer.clamp(-1, 1), xp.zeros_like(steer)], -1)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--cars', default='64,1024,4096')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--lidar', choices=('f32', 'f64'), default='f32')
    ap.add_argument('--no-labels', action='store_true')
    ap.add_argument('--no-cpu', action='store_true', help='skip the RaceEnvV2 comparison')
    a = ap.parse_args()
    import torch
    import bank as TB
    from batch_env import BatchRaceEnv
    from gpu_bank import GpuBank
    from sim import is_mps, sync
    if wp is not None:
        wp.init()
    mps = is_mps(a.device)

    def mem():
        """(allocated by torch, held by the driver) in GB on the device (0, 0 on Warp's CPU device)."""
        if mps:
            return torch.mps.current_allocated_memory() / 1e9, torch.mps.driver_allocated_memory() / 1e9
        if a.device.startswith('cuda'):
            return torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9
        return 0.0, 0.0
    mem0 = None
    entries = [(os.path.join(E.T.V2_TRACKS, 'icra'), False, False)]
    entries += [TB.entries([i], 'concave_styled')[k % 4] for k, i in enumerate(TB.split('concave_styled')[1][:4])]
    entries += [TB.entries([i], 'hairpin_styled')[k % 4] for k, i in enumerate(TB.split('hairpin_styled')[1][:3])]
    entries += [TB.val_entries(['concave_deadv'])[1], TB.val_entries(['hairpin_divv'])[2]]
    E.preload(entries)
    tracks = [E.TRACKS[e] for e in entries]
    bank = GpuBank(tracks=tracks, wall_margin=0.045, device=a.device, pool_size=256, lidar64=a.lidar == 'f64',
                   dead_seconds=DEAD_SECONDS)
    mem0 = mem()
    print(f'bank on the device: {mem0[0]:.2f} GB allocated, {mem0[1]:.2f} GB held', flush=True)
    rows = []
    for n in [int(v) for v in a.cars.split(',')]:
        env = BatchRaceEnv(bank, n, seed=0, lidar_precision=a.lidar, **RUN18)
        if not a.no_labels:
            env.set_teacher_label(1.0)
            env.set_trap_labels(True)
        obs = env.reset()
        obs, *_ = env.step(driver(obs))                       # warm up (kernel build)
        sync(a.device)
        done = 0
        t = time.perf_counter()
        for _ in range(a.steps):
            obs, r, term, trunc, info = env.step(driver(obs))
            done += int((term | trunc).sum())
        sync(a.device)
        sec = time.perf_counter() - t
        mm = mem()
        rows.append((n, n * a.steps / sec, done / (n * a.steps), mm))
        print(f'batched env, {n} cars: {n * a.steps / sec:,.0f} car-steps/s, {done / (n * a.steps):.1%} of steps ended '
              f'an episode; device memory {mm[0]:.2f} GB allocated, {mm[1]:.2f} GB held', flush=True)
        del env, obs, r, term, trunc, info
        if mps:
            torch.mps.empty_cache()
    if a.no_cpu:
        print('\n| cars | batched env car-steps/s | steps ending an episode | device memory allocated / held (GB) |\n|---|---|---|---|')
        for n, sps, d, mm in rows:
            print(f'| {n} | {sps:,.0f} | {d:.1%} | {mm[0]:.2f} / {mm[1]:.2f} |')
        return
    # the CPU env, one process
    env = E.make_env(seed=0, bank=entries, wall_margin=0.045, dead_seconds=DEAD_SECONDS, **RUN18)
    if not a.no_labels:
        env.set_teacher_label(1.0)
        env.set_trap_labels(True)
    obs, _ = env.reset()
    n_steps, done = 600, 0
    t = time.perf_counter()
    for _ in range(n_steps):
        obs, r, term, trunc, info = env.step(driver(obs))
        if term or trunc:
            done += 1
            obs, _ = env.reset()
    sec = time.perf_counter() - t
    print(f'RaceEnvV2, one process: {n_steps / sec:,.0f} steps/s, {done / n_steps:.1%} of steps ended an episode')
    print('\n| cars | batched env car-steps/s | steps ending an episode | device memory allocated / held (GB) |\n|---|---|---|---|')
    for n, sps, d, mm in rows:
        print(f'| {n} | {sps:,.0f} | {d:.1%} | {mm[0]:.2f} / {mm[1]:.2f} |')
    print(f'| RaceEnvV2, 1 process | {n_steps / sec:,.0f} | {done / n_steps:.1%} | |')


if __name__ == '__main__':
    main()
