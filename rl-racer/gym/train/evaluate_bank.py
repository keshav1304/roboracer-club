"""Deterministic evaluation of checkpoints on tracks they never trained on, and picking the best seed.

  python train/evaluate_bank.py train/runs/X/final.zip train/runs/Y/final.zip            # 200 validation entries
  python train/evaluate_bank.py policies/rl_policy_run11_s0_ema.npz --groups val,hard             # an exported policy
  python train/evaluate_bank.py ... --groups val,hard,icra --out results.json
  python train/evaluate_bank.py ... --pick pick.txt         # also writes "<best checkpoint> <its seed>" to pick.txt

Every entry: the policy drives 3 laps from a fixed start (on generated tracks the middle of their longest straight)
with nominal physics (no randomisation) on the twin model,
the same conditions as Rubi's gate G1. Groups:
  val   all validation entries in bank.py (130 layouts x 4 variants = 520)
  val_<family>   one family's: val_concave and val_hairpin are the first run's (200 and 100 entries),
                 val_concave_styled and val_hairpin_styled the restyled walls' (160 and 60)
  hard  our 40 hard tracks as generated (hard_tracks.py)
  val_concave_dead, val_hairpin_dead   tracks with dead ends (100 and 60 entries), not part of val
  val_switchback_styled, val_concave_bay, val_hairpin_bay, val_switchback_bay   run14's new features (bank.py), not
                 part of val either
  autodrive  the gym copies of all 7 AutoDRIVE test tracks as raced (../benchmark/tracks_info.py), one entry each;
             each also on its own by name (cdc_tf_2025, iros_2024, ...). Test tracks: never trained on, and not for
             picking between policies
  real  ICRA 2026 and IROS 2026 as raced, mirrored, reversed and both (8 entries)
  icra, iros_2026   the gym copies of the ICRA 2026 and IROS 2026 tracks, never trained on
Ranking (on the first group): clean entries, then metres driven before any crash, then mean flying lap
relative to the teacher's lap on the same entry. Clearance is the closest any of 8 points on the car's outline
came to a wall, sampled every step like the env's own collision check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
sys.path.insert(0, os.path.join(HERE, '..', 'track_bank'))                 # bank.py and the generators

sys.path.insert(0, os.path.join(HERE, '..', 'benchmark'))                 # tracks_info: the AutoDRIVE test tracks

import bank as B                                                          # noqa: E402
import tracks as T                                                        # noqa: E402
from policy import load_policy                                            # noqa: E402

_models = {}


def _policy(path):
    if path not in _models:
        _models[path] = load_policy(path)
    return _models[path]


def _clearance(env):
    import contract as C
    c, tr = env.car, env.track
    cs, sn = np.cos(c.yaw), np.sin(c.yaw)
    best = 1e9
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == 0 and j == 0:
                continue
            lx, ly = i * 0.5 * C.CAR_LENGTH, j * 0.5 * C.CAR_WIDTH
            px, py = c.x + cs * lx - sn * ly, c.y + sn * lx + cs * ly
            r, q = int((py - tr.oy) / tr.res), int((px - tr.ox) / tr.res)
            inside = 0 <= r < tr.edt.shape[0] and 0 <= q < tr.edt.shape[1]
            best = min(best, float(tr.edt[r, q]) if inside else 0.0)
    return best


def run_one(job):
    path, group, entry, laps, jit = (*job, 0) if len(job) == 4 else job
    from race_env_v2 import make_env
    import vehicle as V
    import contract as C
    act, spec = _policy(path)
    env = make_env(bank=[entry], randomize=False, random_start=False, seed=7, model=V.MODEL_TWIN,
                   **spec)
    obs, _ = env.reset()
    rng = None
    if jit:
        # run11 jittered repeat: start moved up to 5 cm and turned up to 2 deg, and the LiDAR part of every
        # observation gets 2 cm of noise. Repeat k of an entry uses the same jitter for every checkpoint.
        rng = np.random.default_rng([jit, sum(map(ord, B.entry_name(entry)))])
        r, th = 0.05 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        c = env.car
        wheel = -np.radians(c.st[V.S_STEER])
        c.reset(c.x + r * np.cos(th), c.y + r * np.sin(th), c.yaw + np.radians(rng.uniform(-2.0, 2.0)), c.speed, wheel)
    scan = C.scan_entries(**spec)
    clear = []
    while True:
        if rng is not None:
            obs = obs.copy()
            obs[scan] = np.clip(obs[scan] + rng.normal(0.0, 0.002, scan.sum()), 0.0, 1.0)
        obs, _, term, trunc, info = env.step(act(obs))
        clear.append(_clearance(env))
        if term or trunc or info['laps'] >= laps:
            break
    fly = info['lap_times'][1:]
    why = 'wall' if info['wall'] else 'slide' if info['slide'] else 'spin' if info['spin'] else \
        'stall' if info['stall'] else 'power' if info['power'] else ''
    return dict(ckpt=path, group=group, entry=B.entry_name(entry), jitter=jit, clean=(not info['crash']) and info['laps'] >= laps,
                crash=bool(info['crash']), why=why, laps=int(info['laps']), progress_m=float(info['progress_m']),
                flying=float(np.mean(fly)) if fly else None, teacher=float(info['teacher_lap']),
                min_clear=float(min(clear)), med_clear=float(np.median(clear)))


def group_entries(name):
    if name == 'val':
        return B.val_entries()
    if name.startswith('val_'):
        return B.val_entries([name[4:]])
    if name == 'hard':
        import hard_tracks as H
        return [(H.ensure_hard(f, i), False, False) for f, i in H.hard_specs()]
    if name == 'real':
        return [(T.KNOWN[t], m, r) for t in ('icra', 'iros_2026') for m in (False, True) for r in (False, True)]
    from tracks_info import TRACKS as AD
    if name == 'autodrive':
        return [(AD[t][2], False, False) for t in AD]
    if name in AD:
        return [(AD[name][2], False, False)]
    if name in T.KNOWN:
        return [(T.KNOWN[name], False, False)]
    raise ValueError(name)


def summarise(rows):
    clean = [r for r in rows if r['clean']]
    ratio = [r['flying'] / r['teacher'] for r in clean if r['flying'] and r['teacher'] > 0]
    return dict(n=len(rows), clean=len(clean),
                why={k: sum(r['why'] == k for r in rows) for k in ('wall', 'slide', 'spin', 'stall', 'power')},
                progress_m=float(sum(r['progress_m'] for r in rows)),
                lap_vs_teacher=float(np.mean(ratio)) if ratio else None,
                lap_s=float(np.mean([r['flying'] for r in clean if r['flying']])) if any(r['flying'] for r in clean) else None,
                min_clear=float(min(r['min_clear'] for r in rows)),
                med_clear=float(np.median([r['med_clear'] for r in rows])))


def seed_of(ckpt):
    with open(os.path.join(os.path.dirname(ckpt), 'cfg.json')) as f:
        return json.load(f)['args']['seed']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpts', nargs='+')
    ap.add_argument('--groups', default='val')
    ap.add_argument('--laps', type=int, default=3)
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--limit', type=int, default=0, help='only the first N entries of each group (quick checks)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--pick', default=None)
    ap.add_argument('--jitter', type=int, default=0,
                    help='run11: drive every entry this many extra times with a small random start offset and LiDAR '
                         'noise (0 = only the fixed start, as before)')
    a = ap.parse_args()
    ckpts = [os.path.abspath(c) for c in a.ckpts]
    groups = a.groups.split(',')
    jobs = []
    for g in groups:
        ents = group_entries(g)
        ents = ents[:a.limit] if a.limit else ents
        jobs += [(c, g, e, a.laps, j) for j in ([0] if not a.jitter else range(1, a.jitter + 1))
                 for e in ents for c in ckpts]
    print(f'{len(jobs)} episodes: {len(ckpts)} checkpoints x groups {groups}, {a.procs} processes', flush=True)
    with Pool(a.procs) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)
    summary = {c: {g: summarise([r for r in rows if r['ckpt'] == c and r['group'] == g]) for g in groups} for c in ckpts}
    for g in groups:
        print(f'\n== {g}')
        print(f'{"checkpoint":52s} clean   crashes (wall/slide/spin/stall/power)   metres   lap/teacher   clearance min/median')
        for c in ckpts:
            s = summary[c][g]
            name = os.path.relpath(c, HERE)
            lap = f'{s["lap_vs_teacher"]:.3f}' if s['lap_vs_teacher'] else '  -  '
            w = s['why']
            print(f'{name:52s} {s["clean"]:3d}/{s["n"]:<3d} {w["wall"]:3d}/{w["slide"]}/{w["spin"]}/{w["stall"]}/{w["power"]:<22d}'
                  f' {s["progress_m"]:8.0f}   {lap:>9s}     {s["min_clear"]:.2f} / {s["med_clear"]:.2f} m')
    if 'autodrive' in groups:
        print('\n== autodrive, per track: clean episodes, crash point, flying lap')
        for c in ckpts:
            for r in sorted((r for r in rows if r['ckpt'] == c and r['group'] == 'autodrive'), key=lambda r: r['entry']):
                fl = f'{r["flying"]:.2f} s' if r['flying'] else '-'
                print(f'{os.path.relpath(c, HERE):40s} {r["entry"]:14s} {"clean" if r["clean"] else r["why"] or "short":6s}'
                      f' {r["progress_m"]:7.1f} m  {fl}')
    if a.jitter:
        new = ('val_switchback_styled', 'val_concave_bay', 'val_hairpin_bay', 'val_switchback_bay')
        sets = [('validation', [g for g in groups if g.startswith('val') and not g.endswith('_dead') and g not in new]),
                ('dead ends', [g for g in groups if g.endswith('_dead')]),
                ('switchbacks', [g for g in groups if g == 'val_switchback_styled']),
                ('bays', [g for g in groups if g.endswith('_bay')])]
        sets += [(g, [g]) for g in groups if not g.startswith('val')]
        for title, gs in sets:
            part = [r for r in rows if r['group'] in gs]
            if not part:
                continue
            print(f'\n== {title}: clean per jittered repeat, of {len(part) // len(ckpts) // a.jitter} (spread = how much is luck)')
            for c in ckpts:
                per = [sum(r['clean'] for r in part if r['ckpt'] == c and r['jitter'] == j) for j in range(1, a.jitter + 1)]
                print(f'{os.path.relpath(c, HERE):52s} {per}  mean {np.mean(per):.1f}')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump({'summary': summary, 'rows': rows}, f, indent=1)
    if a.pick:
        g = groups[0]
        key = lambda c: (summary[c][g]['clean'], summary[c][g]['progress_m'],         # noqa: E731
                         -(summary[c][g]['lap_vs_teacher'] or 99.0))
        best = max(ckpts, key=key)
        with open(a.pick, 'w') as f:
            f.write(f'{best} {seed_of(best)}\n')
        print(f'\npicked {os.path.relpath(best, HERE)} (seed {seed_of(best)}) on {g}')
