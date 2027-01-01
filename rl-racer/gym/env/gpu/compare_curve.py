"""Stage 3 pass mark (b): a GPU run's learning curve against run18's CPU runs at the same step counts.

  python env/gpu/compare_curve.py train/runs/<gpu run> [--upto 5000000] [--bin 500000] [--ref <train.py log>]

References: train.py console logs (SB3's tables), by default run18_s0 (train/runs/logs/run18/run18_s0.log). Its
trial B (run18b_s0, the same recipe and seed stopped at 10M) is not a second reference: the CPU training is
deterministic for a seed, and its log equals run18's value for value up to 10M, so it says nothing about run-to-run
noise. The GPU run: its SB3 csv log (<run>/log/progress.csv). Per bin of steps (0.5M): the mean of each metric over
the updates in the bin (ep_rew_mean and ep_len_mean: SB3's are over the last 100 episodes, ours over the episodes that
ended in each rollout).

The mark (fixed on 2027-01-01 at 17:38 IST, before the GPU run had logged any PPO update): on every bin from 1M to
--upto, the GPU run's ep_rew_mean is within max(15, 10 % of |run18's|) of run18's value in the same bin, or inside
run18's range over the bins either side (the curve may lag or lead by up to 0.5M steps), widened by the same margin;
and ep_len_mean likewise with a margin of 10 %. Other metrics (std, imitation error, trap head, KL) are printed, not
judged. With more than one --ref, the band spans all of them.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np

KEYS = {'rollout/ep_rew_mean': 'ep_rew_mean', 'rollout/ep_len_mean': 'ep_len_mean', 'train/std': 'std',
        'imitate/mse_near_dead': 'imitate/mse_near_dead', 'trap/recall': 'trap/recall', 'trap/precision': 'trap/precision',
        'train/approx_kl': 'approx_kl', 'train/explained_variance': 'explained_variance',
        'train/clip_fraction': 'clip_fraction', 'train/shaping_k': 'shaping_k', 'train/learning_rate': 'learning_rate'}
SHORT = {v.split('/')[-1]: v for v in KEYS.values()}


def parse_sb3_log(path):
    """[(steps, {metric: value})] from SB3's stdout tables."""
    rows, cur, sect = [], {}, ''
    for line in open(path, errors='replace'):
        m = re.match(r'\|\s+(\S+)\s+\|\s+(\S*)\s+\|', line)
        if m:
            k, v = m.group(1), m.group(2)
            if k.endswith('/') and v == '':
                sect = k
                continue
            try:
                cur[sect + k] = float(v)
            except ValueError:
                pass
        elif line.startswith('----') and cur:
            if 'time/total_timesteps' in cur:
                rows.append((int(cur['time/total_timesteps']), {KEYS[k]: v for k, v in cur.items() if k in KEYS}))
            cur = {}
    return rows


def parse_csv(path):
    rows = []
    for r in csv.DictReader(open(path)):
        if not r.get('time/total_timesteps'):
            continue
        d = {}
        for k, n in KEYS.items():
            if r.get(k) not in (None, ''):
                d[n] = float(r[k])
        rows.append((int(float(r['time/total_timesteps'])), d))
    return rows


def binned(rows, key, width, upto):
    out = {}
    for s, d in rows:
        if key in d and s <= upto:
            out.setdefault((s - 1) // width, []).append(d[key])
    return {b: float(np.mean(v)) for b, v in out.items()}


def main():
    G = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--ref', action='append')
    ap.add_argument('--upto', type=int, default=5_000_000)
    ap.add_argument('--bin', type=int, default=500_000)
    ap.add_argument('--start', type=int, default=1_000_000, help='first bin judged')
    a = ap.parse_args()
    runs = os.environ.get('RUNS_DIR') or os.path.join(G, 'train/runs')
    refs = a.ref or [os.path.join(runs, 'logs/run18/run18_s0.log')]
    R = [parse_sb3_log(p) for p in refs]
    gpath = a.run if a.run.endswith('.csv') else os.path.join(a.run, 'log', 'progress.csv')
    Gr = parse_csv(gpath)
    names = [os.path.basename(p).replace('.log', '') for p in refs] + ['gpu']
    ok_all = True
    for key in ('ep_rew_mean', 'ep_len_mean', 'std', 'imitate/mse_near_dead', 'trap/recall', 'trap/precision',
                'approx_kl', 'explained_variance', 'clip_fraction'):
        cols = [binned(r, key, a.bin, a.upto) for r in R] + [binned(Gr, key, a.bin, a.upto)]
        judged = key in ('ep_rew_mean', 'ep_len_mean')
        print(f'\n{key}' + (' (judged)' if judged else ''))
        print(f'{"steps (M)":>10} ' + ' '.join(f'{n:>12}' for n in names) + ('   band          ok' if judged else ''))
        for b in sorted(set().union(*cols[:1])):
            lo_s, hi_s = b * a.bin / 1e6, (b + 1) * a.bin / 1e6
            vals = [c.get(b) for c in cols]
            line = f'{lo_s:4.1f}-{hi_s:<4.1f} ' + ' '.join(f'{v:12.4g}' if v is not None else f'{"-":>12}' for v in vals)
            if judged and (b + 1) * a.bin > a.start and all(v is not None for v in vals):
                ref = [c[bb] for c in cols[:-1] for bb in (b - 1, b, b + 1) if bb in c]
                mean = float(np.mean(vals[:-1]))
                m = max(0.1 * abs(mean), 15.0) if key == 'ep_rew_mean' else 0.1 * abs(mean)
                lo, hi = min(ref) - m, max(ref) + m
                ok = lo <= vals[-1] <= hi
                ok_all &= ok
                line += f'   [{lo:7.1f}, {hi:7.1f}] {"ok" if ok else "OUT"}'
            print(line)
    print('\nPASS' if ok_all else '\nFAIL', f'(bins {a.start / 1e6:.1f}M to {a.upto / 1e6:.1f}M)')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
