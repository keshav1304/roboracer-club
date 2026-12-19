"""Side by side table of the versions compare.sh trained, from the jittered scores evaluate_bank.py --jitter wrote.

  python train_v2/compare_versions.py train_v2/runs/logs/compare/scores_s*.json

A run NAME_s0 is version NAME, seed 0. Every cell is the share of attempts finished cleanly: the mean over the seeds,
then each seed. Lap times are flying laps. `Lap / teacher` compares only the validation attempts that every run in the table
finished, so a version cannot look fast by crashing on the slow tracks; under 1 is faster than the teacher's plan.
`IROS 2026 lap` is in seconds, over that track's clean attempts as raced and mirrored, forwards and in reverse. `final` is the last weights, `averaged` the weight average (ema_final.zip).
"""
import json
import os
import re
import sys

import numpy as np

COLS = [('Dead ends', lambda r: r['group'].endswith('_dead')),
        ('ICRA 2026', lambda r: r['entry'].startswith('icra')),
        ('Validation', lambda r: r['group'] == 'val'),
        ('Hard', lambda r: r['group'] == 'hard'),
        ('IROS 2026', lambda r: r['entry'].startswith('iros_2026'))]

rows = [r for p in sys.argv[1:] for r in json.load(open(p))['rows']]
runs = {}
for r in rows:
    folder, weights = os.path.split(r['ckpt'])
    version, seed = re.fullmatch(r'(.+)_s(\d+)', os.path.basename(folder)).groups()
    runs.setdefault((version, 'averaged' if weights.startswith('ema') else 'final'), {}).setdefault(int(seed), []).append(r)

def attempts(rs):
    return {(r['entry'], r['jitter']): r['flying'] / r['teacher'] for r in rs
            if r['group'] == 'val' and r['clean'] and r['flying']}


laps = {(k, s): attempts(rs) for k, seeds in runs.items() for s, rs in seeds.items()}
able = {k: v for k, v in laps.items() if len(v) > 0.5 * max(map(len, laps.values()))}    # a failed run would empty the set
shared = set.intersection(*(set(v) for v in able.values())) if able else set()

print('| Version | Weights | ' + ' | '.join(c for c, _ in COLS) + ' | Lap / teacher | IROS 2026 lap |')
print('|---' * (len(COLS) + 4) + '|')
for (version, weights), seeds in runs.items():
    cells = []
    for _, want in COLS:
        per = [100 * np.mean([r['clean'] for r in rs if want(r)]) for _, rs in sorted(seeds.items()) if any(map(want, rs))]
        cells.append(f'**{np.mean(per):.1f} %** ({", ".join(f"{x:.1f}" for x in per)})' if per else '-')
    per = [np.mean([able[(version, weights), n][a] for a in shared]) for n in sorted(seeds)
           if shared and ((version, weights), n) in able]
    cells.append(f'**{np.mean(per):.3f}** ({", ".join(f"{x:.3f}" for x in per)})' if per else '-')
    sec = [[r['flying'] for r in rs if r['entry'].startswith('iros_2026') and r['clean'] and r['flying']]
           for _, rs in sorted(seeds.items())]
    per = [np.mean(x) for x in sec if x]
    cells.append(f'**{np.mean(per):.2f} s** ({", ".join(f"{x:.2f}" for x in per)})' if per else '-')
    print(f'| {version} | {weights} | ' + ' | '.join(cells) + ' |')
print(f'\nLap / teacher is over the {len(shared)} validation attempts that all {len(able)} compared runs finished.')
