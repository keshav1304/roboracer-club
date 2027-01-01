"""Stage 2 test (b): train/evaluate_bank.py's scoring on the batched env, and the comparison with its rows. From
rl-racer/gym:

    python env/gpu/score_bank.py policies/rl_policy_run18_s0.npz --ref <evaluate_bank.py --out json> \
        --ref-ckpt runs/run18_s0/final.zip --out <rows json>
    python env/gpu/score_bank.py policies/rl_policy_run18_s0.npz --limit 5        # 5 entries per group (quick)
    ... --device cuda:0 --chunk 1080
    ... --device mps --chunk 1080             # the Metal backend (float32 bookkeeping, exact clock)

What evaluate_bank.py does, per entry and jittered repeat k (1..3): make_env(bank=[entry], randomize=False,
random_start=False, seed=7, model=twin) with the policy's observation spec and otherwise the env's defaults (no wall
margin, no power rule, 3000 steps; timing on, so +-5 ms of step jitter; LiDAR noise 0.01 m, the low end of its range),
reset, then the start moved up to 5 cm and turned up to 2 degrees (the car only: the first observation, the memory and
the progress origin stay at the fixed start), and 2 cm of noise on the LiDAR part of every observation. The policy
drives its mean action until a crash, truncation or 3 laps. Clean = no crash and 3 laps; flying lap = the mean of laps
2 and 3; the lap ratio divides it by the teacher's planned lap on that entry.

Here every (entry, repeat) is one car of a BatchRaceEnv with exactly those settings. The start jitter and the
observation noise come from the same generators as evaluate_bank.py's (seeded by repeat and entry name), so they are
the same numbers. The env's own random draws (step jitter, LiDAR noise) are the batched env's, not the CPU env's
seed-7 stream: same distributions, different samples. So single entries can differ; the test is whether the totals
agree (plan: clean finishes within the repeat spread, lap ratios within 1 %). The policy runs in float32 torch, as the
SB3 checkpoint evaluate_bank.py drove.

Groups default to run18's: val (520), hard (40), dead ends and divider ends, as built and seeable (560). Entries are
done in chunks of --chunk (their tracks loaded, packed, driven, freed), to bound memory. TEACHER_TURN_CAP is 0 and
TEACHER_FORK_SLOW unset, as when run18 was scored (the teacher's lap is only the ratio's denominator here).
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
sys.path.insert(0, os.path.join(GYM, 'train'))

os.environ.setdefault('TEACHER_TURN_CAP', '0')

try:
    import warp as wp                                      # noqa: E402
    wp.config.quiet = True
except ImportError:                                        # pragma: no cover
    wp = None

import contract as C                                       # noqa: E402
import race_env_v2 as E                                    # noqa: E402
import vehicle as V                                        # noqa: E402

RUN18_GROUPS = ('val_concave,val_hairpin,val_concave_styled,val_hairpin_styled,hard,val_concave_dead,val_hairpin_dead,'
                'val_concave_deadv,val_hairpin_deadv,val_concave_div,val_hairpin_div,val_concave_divv,val_hairpin_divv')
SETS = [('validation', lambda g: g.startswith('val') and not g.endswith(('_dead', '_div', '_deadv', '_divv'))
         and g not in ('val_switchback_styled', 'val_concave_bay', 'val_hairpin_bay', 'val_switchback_bay')),
        ('hard', lambda g: g == 'hard'),
        ('dead ends', lambda g: g.endswith('_dead')),
        ('dead ends, seeable', lambda g: g.endswith('_deadv')),
        ('divider ends', lambda g: g.endswith('_div')),
        ('divider ends, seeable', lambda g: g.endswith('_divv'))]


class TorchActor:
    """contract.actor_numpy on torch tensors for a batch: the exported policy's ScanConv (if any) and tanh MLP, mean
    action clipped to -1..1."""

    def __init__(self, p, device, dtype):
        import torch
        self.torch, self.dtype = torch, dtype
        t = lambda k: torch.as_tensor(np.asarray(p[k]), dtype=dtype, device=device)   # noqa: E731
        self.w = [(t(f'w{i}'), t(f'b{i}')) for i in (1, 2, 3)]
        self.convs = []
        if 'c1w' in p:
            strides = [int(x) for x in np.asarray(p['conv_strides']).ravel()]
            self.convs = [(t(f'c{i + 1}w'), t(f'c{i + 1}b'), st) for i, st in enumerate(strides)]
            self.bins, self.ch = int(p['scan_bins']), int(p['scan_channels'])

    def __call__(self, o):
        torch = self.torch
        F = torch.nn.functional
        o = o.to(self.dtype)
        x = o
        if self.convs:
            h = o[:, :self.ch * self.bins].reshape(-1, self.ch, self.bins)
            for cw, cb, st in self.convs:
                h = F.relu(F.conv1d(h, cw, cb, stride=st, padding=cw.shape[2] // 2))
            x = torch.cat([h.flatten(1), o], 1)
        h = torch.tanh(F.linear(x, *self.w[0]))
        h = torch.tanh(F.linear(h, *self.w[1]))
        return F.linear(h, *self.w[2]).clamp(-1.0, 1.0)


def jitter_rng(jit, entry):
    import bank as B
    return np.random.default_rng([jit, sum(map(ord, B.entry_name(entry)))])


def drive_chunk(jobs, actor, spec, a, torch):
    """jobs: [(group, entry, repeat)]. Returns evaluate_bank.run_one's rows."""
    import bank as B
    from batch_env import BatchRaceEnv
    from gpu_bank import GpuBank
    ents = list(dict.fromkeys(e for _, e, _ in jobs))
    tracks = [E.load_track(tuple(e)) for e in ents]
    bank = GpuBank(tracks=tracks, wall_margin=0.0, device=a.device, pools=False, labels=False)
    key = {e: k for k, e in enumerate(ents)}
    n = len(jobs)
    env = BatchRaceEnv(bank, n, seed=a.seed, randomize=False, random_start=False, model=V.MODEL_TWIN, timing=True,
                       max_steps=3000, max_laps=10, auto_reset=False, scan_pool=spec['scan_pool'],
                       memory=spec['memory'])
    td = env.td
    f64 = env.real                                          # float64 tensors (float32 on 'mps')
    from sim import exact_lap_time
    idx = torch.arange(n, device=td)
    t = torch.as_tensor([key[e] for _, e, _ in jobs], device=td)
    p = env.sample_params(torch.full((n,), V.MODEL_TWIN, dtype=torch.long, device=td))
    p_cpu = V.sample_params(np.random.default_rng(0), V.MODEL_TWIN, False)
    assert np.array_equal(p[0].cpu().numpy(), p_cpu.astype(p.cpu().numpy().dtype)), 'nominal parameters differ from the CPU env'
    x, y, yaw = bank.fixed[t, 0], bank.fixed[t, 1], bank.fixed[t, 2]
    z = torch.zeros(n, dtype=env.fdt, device=td)
    obs = env.reset_to(idx, t, p, x, y, yaw, z, lidar_noise=z + E.SENSOR['lidar_noise'][0],
                       lidar_dropout=z + E.SENSOR['lidar_dropout'][0], late_prob=z + E.TIMING['late_prob'][0],
                       obs_delay=z + E.TIMING['obs_delay'][0])
    # evaluate_bank.py's jitter: the car moved after the reset
    rngs = [jitter_rng(j, e) if j else None for _, e, j in jobs]
    dx, dy, dyaw = np.zeros(n), np.zeros(n), np.zeros(n)
    for k, r in enumerate(rngs):
        if r is not None:
            rr, th = 0.05 * np.sqrt(r.uniform()), r.uniform(0, 2 * np.pi)
            dx[k], dy[k] = rr * np.cos(th), rr * np.sin(th)
            dyaw[k] = np.radians(r.uniform(-2.0, 2.0))
    env.phys.reset(idx, p, x + f64(dx), y + f64(dy), yaw + f64(dyaw), z, t)
    scan = C.scan_entries(spec['scan_pool'], spec['memory'])
    n_scan = int(scan.sum())
    scan_t = torch.as_tensor(scan, device=td)
    # clearance (evaluate_bank._clearance): 8 points of the car's outline on the map's distance field, no margin
    edt = torch.as_tensor(np.concatenate([np.asarray(tr.edt, np.float32).ravel() for tr in tracks]), device=td)
    offs = torch.as_tensor(np.cumsum([0] + [tr.edt.size for tr in tracks])[:-1], device=td)
    hh = torch.as_tensor([tr.edt.shape[0] for tr in tracks], device=td)
    ww = torch.as_tensor([tr.edt.shape[1] for tr in tracks], device=td)
    ox = f64([tr.ox for tr in tracks])
    oy = f64([tr.oy for tr in tracks])
    res = f64([tr.res for tr in tracks])
    pts = [(i * 0.5 * C.CAR_LENGTH, j * 0.5 * C.CAR_WIDTH) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    plx = f64([q[0] for q in pts])[None]
    ply = f64([q[1] for q in pts])[None]

    def clearance():
        cx, cy, cyaw, _ = env.phys.rear_axle()
        cs, sn = torch.cos(cyaw)[:, None], torch.sin(cyaw)[:, None]
        px, py = cx[:, None] + cs * plx - sn * ply, cy[:, None] + sn * plx + cs * ply
        r = torch.trunc((py - oy[t][:, None]) / res[t][:, None]).long()
        q = torch.trunc((px - ox[t][:, None]) / res[t][:, None]).long()
        inside = (r >= 0) & (r < hh[t][:, None]) & (q >= 0) & (q < ww[t][:, None])
        flat = offs[t][:, None] + r.clamp(min=0) * ww[t][:, None] + q.clamp(min=0)
        v = torch.where(inside, edt[flat.clamp(max=len(edt) - 1)], torch.zeros_like(edt[:1]))
        return v.amin(1)

    alive = np.ones(n, bool)
    laps = np.zeros(n, int)
    lap_times = [[] for _ in range(n)]
    clear = []
    end = [None] * n
    steps = 0
    while alive.any():
        o = obs.clone()
        noise = np.zeros((n, n_scan), np.float32)
        for k in np.nonzero(alive)[0]:
            if rngs[k] is not None:
                noise[k] = rngs[k].normal(0.0, 0.002, n_scan)
        if any(r is not None for r in rngs):
            o[:, scan_t] = (o[:, scan_t].to(env.fdt) + torch.as_tensor(noise, device=td).to(env.fdt)).clamp(0.0, 1.0).float()
        with torch.no_grad():
            act = actor(o).float()
        obs, _, term, trunc, info = env.step(act)
        steps += 1
        c = clearance().cpu().numpy()
        clear.append(np.where(alive, c, np.nan))
        term, trunc = term.cpu().numpy(), trunc.cpu().numpy()
        lap_now = info['lap_time'].cpu().numpy()
        if env.mps:                                         # the exact lap time from the sub-step counts
            lap_now = np.where(np.isnan(lap_now), np.nan,
                               exact_lap_time(info['lap_k0'].cpu().numpy(), info['sim_k'].cpu().numpy()))
        laps_now = info['laps'].cpu().numpy()
        flags = {k: info[k].cpu().numpy() for k in ('wall', 'slide', 'spin', 'stall', 'power', 'crash')}
        prog = info['progress_m'].cpu().numpy()
        for k in np.nonzero(alive)[0]:
            if not np.isnan(lap_now[k]):
                lap_times[k].append(float(lap_now[k]))
            laps[k] = laps_now[k]
            if term[k] or trunc[k] or laps[k] >= a.laps:
                alive[k] = False
                end[k] = ({f: bool(flags[f][k]) for f in flags}, float(prog[k]))
    clear = np.array(clear)
    rows = []
    for k, (g, e, j) in enumerate(jobs):
        fl, prog = end[k]
        fly = lap_times[k][1:]
        why = next((w for w in ('wall', 'slide', 'spin', 'stall', 'power') if fl[w]), '')
        rows.append(dict(ckpt=a.policy, group=g, entry=B.entry_name(e), jitter=j,
                         clean=bool((not fl['crash']) and laps[k] >= a.laps), crash=bool(fl['crash']), why=why,
                         laps=int(laps[k]),
                         progress_m=prog, flying=float(np.mean(fly)) if fly else None,
                         teacher=float(tracks[key[e]].teacher.lap_time), min_clear=float(np.nanmin(clear[:, k])),
                         med_clear=float(np.nanmedian(clear[:, k]))))
    return rows, steps


def summary_lines(rows, ref, repeats, names=('batched', 'evaluate_bank')):
    """Per set of groups: clean per repeat (batched env, and the reference), lap ratio, and entry-level agreement."""
    out = []
    key = lambda r: (r['group'], r['entry'], r['jitter'])              # noqa: E731
    refd = {key(r): r for r in ref} if ref else {}
    totals = dict(gpu=np.zeros(repeats), cpu=np.zeros(repeats))
    for title, pick in SETS:
        part = [r for r in rows if pick(r['group'])]
        if not part:
            continue
        per = [int(sum(r['clean'] for r in part if r['jitter'] == j)) for j in range(1, repeats + 1)]
        totals['gpu'] += per
        ratio = [r['flying'] / r['teacher'] for r in part if r['clean'] and r['flying']]
        line = (f'{title:24s} of {len(part) // repeats:3d}: {names[0]} {per} mean {np.mean(per):6.1f}, lap/teacher '
                f'{np.mean(ratio):.4f}')
        if refd:
            rp = [refd[key(r)] for r in part if key(r) in refd]
            if len(rp) != len(part):
                line += f'  (reference has {len(rp)} of {len(part)} rows)'
            rper = [int(sum(r['clean'] for r in rp if r['jitter'] == j)) for j in range(1, repeats + 1)]
            totals['cpu'] += rper
            rratio = [r['flying'] / r['teacher'] for r in rp if r['clean'] and r['flying']]
            both = [(r, refd[key(r)]) for r in part if key(r) in refd]
            same = sum(r['clean'] == q['clean'] for r, q in both)
            bc = [(r['flying'], q['flying']) for r, q in both if r['clean'] and q['clean'] and r['flying'] and q['flying']]
            lr = np.mean([u / v for u, v in bc]) if bc else float('nan')
            within = min(rper) <= np.mean(per) <= max(rper)
            line += (f' | {names[1]} {rper} mean {np.mean(rper):6.1f}, lap/teacher {np.mean(rratio):.4f} | '
                     f'{names[0]} mean {"inside" if within else "OUTSIDE"} the {names[1]} repeats\' range; lap/teacher ratio '
                     f'{np.mean(ratio) / np.mean(rratio):.4f}; same clean/crash on {same}/{len(both)} runs; on the '
                     f'{len(bc)} both finished, flying lap {names[0]}/{names[1]} {lr:.4f}')
        out.append(line)
    out.append(f'total per repeat: {names[0]} {[int(v) for v in totals["gpu"]]} mean {totals["gpu"].mean():.1f}'
               + (f'; {names[1]} {[int(v) for v in totals["cpu"]]} mean {totals["cpu"].mean():.1f}' if refd else ''))
    if refd:
        both = [(r, refd[key(r)]) for r in rows if key(r) in refd]
        dt = max(abs(r['teacher'] / q['teacher'] - 1) for r, q in both)
        out.append(f"teacher's planned lap, {names[0]} vs {names[1]}: worst relative difference {dt:.1e}")
        lab = lambda r: 'clean' if r['clean'] else (r['why'] or f"{r['laps']} laps, no crash")   # noqa: E731
        diff = [(r['group'], r['entry'], r['jitter'], lab(r), lab(q)) for r, q in both if r['clean'] != q['clean']]
        by = {}
        for d in diff:
            by.setdefault((d[0], d[1]), []).append(d[2:])
        out.append(f'runs where one side finished clean and the other did not: {len(diff)} on {len(by)} entries '
                   f'({names[0]} clean, {names[1]} not: {sum(d[3] == "clean" for d in diff)}; {names[1]} clean, {names[0]} not: '
                   f'{sum(d[4] == "clean" for d in diff)})')
        flip = {}
        for r, q in both:
            flip.setdefault((r['group'], r['entry']), []).append(q['clean'])
        mixed = sum(1 for v in flip.values() if 0 < sum(v) < len(v))
        out.append(f'  for scale: entries where {names[1]} itself is clean on some repeats and not others: {mixed} of '
                   f'{len(flip)}')
        for d in diff[:40]:
            out.append(f'    {d[0]} {d[1]} repeat {d[2]}: {names[0]} {d[3]}, {names[1]} {d[4]}')
    return out


_MAKE = E.make_env


def _control_one(job):
    """evaluate_bank.run_one with the CPU env seeded job[0] instead of 7 (a worker process may run this)."""
    import evaluate_bank as EB
    seed, policy, g, e, j = job

    def seeded(**kw):
        kw['seed'] = seed
        return _MAKE(**kw)
    E.make_env = seeded
    try:
        return dict(EB.run_one((policy, g, e, 3, j)), group=g)
    finally:
        E.make_env = _MAKE


def cpu_control(jobs, policy, seed, procs=1):
    """evaluate_bank.run_one itself on these jobs, with the CPU env seeded `seed` instead of 7 (its step jitter and
    LiDAR noise draws change, nothing else): how much two CPU runs of the same entry and repeat differ by noise alone."""
    work = [(seed, policy, g, e, j) for g, e, j in jobs]
    if procs <= 1:
        return [_control_one(w) for w in work]
    from multiprocessing import Pool
    with Pool(procs) as pool:
        return pool.map(_control_one, work, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('policy', help='an exported policy (.npz, export_policy.py)')
    ap.add_argument('--groups', default=RUN18_GROUPS)
    ap.add_argument('--jitter', type=int, default=3)
    ap.add_argument('--laps', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0, help='only the first N entries of each group')
    ap.add_argument('--chunk', type=int, default=120, help='entries per batch (cars = entries x repeats)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--f64', action='store_true', help='run the policy in float64 (as contract.actor_numpy)')
    ap.add_argument('--ref', default=None, help="evaluate_bank.py's --out json (its 'rows') to compare with")
    ap.add_argument('--ref-ckpt', default=None, help='the checkpoint in --ref to compare with (path suffix)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--rows', default=None, help='rows of an earlier run of this script (its --out): compare those '
                    'instead of driving again')
    ap.add_argument('--cpu-control', type=int, default=0, help='also drive the first N entries of each group with '
                    'evaluate_bank.run_one, CPU env seed 8 instead of 7, and compare with --ref the same way')
    ap.add_argument('--cpu-procs', type=int, default=1, help='processes for --cpu-control')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    import evaluate_bank as EB
    if wp is not None:
        wp.init()
    if a.f64 and a.device.startswith('mps'):
        sys.exit('--f64: MPS has no float64')
    p = dict(np.load(a.policy))
    spec = C.obs_spec(p)
    actor = TorchActor(p, torch.device('cpu') if a.device == 'cpu' else torch.device(a.device),
                       torch.float64 if a.f64 else torch.float32)
    # the batched actor against contract.actor_numpy on random observations
    ref_act = C.actor_numpy(p)
    o = np.random.default_rng(1).uniform(0, 1, (64, C.obs_dim(spec['scan_pool'], spec['memory']))).astype(np.float32)
    d_act = float(np.abs(actor(torch.as_tensor(o, device=actor.w[0][0].device)).cpu().numpy()
                         - np.stack([ref_act(x) for x in o])).max())
    print(f'policy {a.policy}: {spec}; batched actor vs contract.actor_numpy, worst difference {d_act:.1e}', flush=True)
    jobs = []
    for g in a.groups.split(','):
        ents = EB.group_entries(g)
        ents = ents[:a.limit] if a.limit else ents
        jobs += [(g, tuple(e), j) for j in (range(1, a.jitter + 1) if a.jitter else [0]) for e in ents]
    ents = list(dict.fromkeys(e for _, e, _ in jobs))
    print(f'{len(jobs)} runs on {len(ents)} entries, chunks of {a.chunk} entries, device {a.device}', flush=True)
    rows, t0, car_steps = [], time.time(), 0
    if a.rows:
        with open(a.rows) as f:
            rows = json.load(f)['rows']
        ents = []
    for c0 in range(0, len(ents), a.chunk):
        part = set(ents[c0:c0 + a.chunk])
        cj = [jb for jb in jobs if jb[1] in part]
        t1 = time.time()
        r, steps = drive_chunk(cj, actor, spec, a, torch)
        rows += r
        car_steps += steps * len(cj)
        print(f'  chunk {c0 // a.chunk + 1}: {len(cj)} cars, {steps} steps, {time.time() - t1:.0f} s, clean '
              f'{sum(x["clean"] for x in r)}', flush=True)
    print(f'done in {time.time() - t0:.0f} s ({car_steps} car-steps incl. cars already finished)', flush=True)
    if a.out and not a.rows:
        with open(a.out, 'w') as f:
            json.dump({'rows': rows}, f)
    ref = None
    if a.ref:
        with open(a.ref) as f:
            ref = [r for r in json.load(f)['rows'] if a.ref_ckpt is None or r['ckpt'].endswith(a.ref_ckpt)]
        names = set((r['group'], r['entry'], r['jitter']) for r in rows)
        ref = [r for r in ref if (r['group'], r['entry'], r['jitter']) in names]
    for line in summary_lines(rows, ref, max(1, a.jitter)):
        print(line)
    if a.cpu_control and ref:
        keep = {}
        for g, e, j in jobs:
            keep.setdefault(g, [])
            if e not in keep[g] and len(keep[g]) < a.cpu_control:
                keep[g].append(e)
        cj = [jb for jb in jobs if jb[1] in keep[jb[0]]]
        t1 = time.time()
        ctrl = cpu_control(cj, a.policy, 8, a.cpu_procs)
        names = set((r['group'], r['entry'], r['jitter']) for r in ctrl)
        print(f'\nCPU control: evaluate_bank.run_one with env seed 8 on {len(cj)} runs ({time.time() - t1:.0f} s), '
              f'against the reference rows (seed 7), and the batched env on the same runs:')
        for line in summary_lines(ctrl, [r for r in ref if (r['group'], r['entry'], r['jitter']) in names],
                                  max(1, a.jitter), ('CPU seed 8', 'CPU seed 7')):
            print('  ', line)
        sub = [r for r in rows if (r['group'], r['entry'], r['jitter']) in names]
        for line in summary_lines(sub, [r for r in ref if (r['group'], r['entry'], r['jitter']) in names],
                                  max(1, a.jitter), ('batched', 'CPU seed 7')):
            print('  ', line)
        if a.out or a.rows:
            with open((a.out or a.rows).replace('.json', '_cpu_control.json'), 'w') as f:
                json.dump({'rows': ctrl}, f)


if __name__ == '__main__':
    main()
