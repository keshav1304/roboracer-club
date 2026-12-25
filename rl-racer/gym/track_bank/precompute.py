"""Before training: build the bank's tracks, compute every entry's teacher line once (cached on disk), and
check the teacher at the cloning speed drives every entry cleanly, since that is what the policy copies first.

  python track_bank/precompute.py                  # every bank.py entry (1200 training + 520 validation)
  python track_bank/precompute.py --speed 0.72 --procs 12
  python track_bank/precompute.py --dead-ends 0.4  # also the tracks with dead ends (training share, and validation)
  python track_bank/precompute.py --dead-ends 0.4 --bays 0.25 --switchbacks 60     # run14's bank (bank.py)
  python track_bank/precompute.py --dead-ends 0.4 --dividers 0.25                  # run15's bank
  python track_bank/precompute.py --dead-ends 0.4 --dividers 0.25 --visible-only   # hidden pockets filled (run17)

With TEACHER_TURN_CAP set (env/teacher.py), the teacher lines are capped, and cached under their own names.

Teacher lines are cached in env/tracks/generated/teacher under each track's name and point count. If a
generator or wall_styles.py changes, delete that folder, or a track with an unchanged point count reuses a stale
line (styled tracks keep their plain twin's path, so their line also depends on the walls).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
sys.path.insert(0, HERE)

import bank as B                                                          # noqa: E402


def check(job):
    entry, speed, laps = job
    from race_env_v2 import make_env
    import vehicle as V
    env = make_env(bank=[entry], randomize=False, random_start=False, seed=7, model=V.MODEL_TWIN)
    env.reset()                                                           # computes (or loads) the teacher line
    while True:
        _, _, term, trunc, info = env.step(env.expert_action(speed))
        if term or trunc or info['laps'] >= laps:
            break
    why = 'wall' if info['wall'] else 'slide' if info['slide'] else 'spin' if info['spin'] else 'stall' if info['stall'] else ''
    return B.entry_name(entry), (not info['crash']) and info['laps'] >= laps, why


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--speed', type=float, default=0.72)
    ap.add_argument('--laps', type=int, default=3)
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dead-ends', type=float, default=0.0)
    ap.add_argument('--bays', type=float, default=0.0)
    ap.add_argument('--switchbacks', type=int, default=0)
    ap.add_argument('--dividers', type=float, default=0.0)
    ap.add_argument('--visible-only', action='store_true')
    a = ap.parse_args()
    t = time.time()
    tr, va = B.train_entries(), B.val_entries()                           # also builds any missing tracks
    groups = [('train', tr[:a.limit] if a.limit else tr), ('val', va[:a.limit] if a.limit else va)]
    if a.dead_ends:
        new = [e for e in B.train_entries(dead=a.dead_ends, visible=a.visible_only) if '_dead' in os.path.basename(e[0])]
        val = B.val_entries([f + ('v' if a.visible_only else '') for f in B.DEAD_VAL])
        groups += [('train_dead', new[:a.limit] if a.limit else new), ('val_dead', val[:a.limit] if a.limit else val)]
    if a.bays or a.switchbacks:
        new = [e for e in B.train_entries(dead=a.dead_ends, bays=a.bays, switchbacks=a.switchbacks)
               if '_bay_' in e[0] or '/switchback_' in e[0]]
        val = B.val_entries(['switchback_styled', *B.BAY_VAL])
        groups += [('train_new', new[:a.limit] if a.limit else new), ('val_new', val[:a.limit] if a.limit else val)]
    if a.dividers:
        new = [e for e in B.train_entries(dead=a.dead_ends, bays=a.bays, switchbacks=a.switchbacks, dividers=a.dividers,
                                          visible=a.visible_only) if '_div' in os.path.basename(e[0])]
        val = B.val_entries([f + ('v' if a.visible_only else '') for f in B.DIV_VAL])
        groups += [('train_div', new[:a.limit] if a.limit else new), ('val_div', val[:a.limit] if a.limit else val)]
    ok = True
    report = {}
    with Pool(a.procs) as pool:
        for g, ents in groups:
            res = pool.map(check, [(e, a.speed, a.laps) for e in ents], chunksize=4)
            bad = [(n, w) for n, c, w in res if not c]
            report[g] = {'n': len(res), 'clean': len(res) - len(bad), 'failed': bad}
            print(f'{g}: teacher (turn cap {os.environ.get("TEACHER_TURN_CAP") or "off"}) at {a.speed:.0%} speed '
                  f'clean on {len(res) - len(bad)}/{len(res)} entries'
                  + (f'; failed: {bad}' if bad else ''), flush=True)
            ok &= not bad or not g.startswith('train')
    with open(os.path.join(HERE, 'precompute_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(f'done in {(time.time() - t) / 60:.1f} min', flush=True)
    sys.exit(0 if ok else 1)
