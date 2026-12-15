"""Run9: which runs were still climbing at 50M? Reads an evaluate_concave.py json and prints the run names whose final
validation total (520 entries) beats both of their ~30M and ~40M checkpoints by at least --margin clean runs.

Usage: python3 run9_pick_extend.py logs/run9/final_eval.json run9_ [--margin 5]
"""
import argparse, json, os, re
from collections import defaultdict

VAL = ('val_concave', 'val_concave_styled', 'val_hairpin', 'val_hairpin_styled')


def totals(path, prefix):
    rows = json.load(open(path))['summary']
    out = defaultdict(dict)                                # run -> {steps or 'final': val total}
    for ck, groups in rows.items():
        run = os.path.basename(os.path.dirname(ck))
        if not run.startswith(prefix) or run.endswith('_ext'):
            continue
        tot = sum(groups[g]['clean'] for g in VAL if g in groups)
        m = re.search(r'ckpt_(\d+)_steps', ck)
        out[run]['final' if ck.endswith('final.zip') else int(m.group(1)) if m else ck] = tot
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('prefix')
    ap.add_argument('--margin', type=int, default=5)
    a = ap.parse_args()
    for run, t in sorted(totals(a.json, a.prefix).items()):
        if 'final' not in t:
            continue
        near = lambda s: next((v for k, v in t.items() if k != 'final' and abs(k - s) < 2_000_000), None)  # noqa: E731
        c30, c40 = near(30_000_000), near(40_000_000)
        if c30 is not None and c40 is not None and t['final'] >= max(c30, c40) + a.margin:
            print(run)
