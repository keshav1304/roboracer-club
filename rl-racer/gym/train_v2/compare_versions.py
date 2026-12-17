"""Side by side table of the versions compare.sh trained, from the jittered scores evaluate_bank.py --jitter wrote.

  python train_v2/compare_versions.py train_v2/runs/logs/compare/scores_s*.json

A run NAME_s0 is version NAME, seed 0. Every cell is the share of attempts finished cleanly: the mean over the seeds,
then each seed. `final` is the last weights, `averaged` the weight average (ema_final.zip).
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

print('| Version | Weights | ' + ' | '.join(c for c, _ in COLS) + ' | Lap / teacher |')
print('|---' * (len(COLS) + 3) + '|')
for (version, weights), seeds in runs.items():
    cells = []
    for _, want in COLS:
        per = [100 * np.mean([r['clean'] for r in rs if want(r)]) for _, rs in sorted(seeds.items()) if any(map(want, rs))]
        cells.append(f'**{np.mean(per):.1f} %** ({", ".join(f"{x:.1f}" for x in per)})' if per else '-')
    lap = [r['flying'] / r['teacher'] for rs in seeds.values() for r in rs if r['clean'] and r['flying'] and r['group'] == 'val']
    cells.append(f'{np.mean(lap):.3f}' if lap else '-')
    print(f'| {version} | {weights} | ' + ' | '.join(cells) + ' |')
