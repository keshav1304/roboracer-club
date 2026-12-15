"""The track bank for the concave run: which layouts train, which validate, and which worker gets which.

Four families. A layout is a centre-line path; each runs in 4 variants (as is, mirrored, reversed, both):
  concave          concave-hull loops (pods/rl/train/concave_tracks.py), plain walls
  concave_styled   concave-hull loops with walls shaped like real maps' (pods/rl/train/wall_styles.py): pointed,
                   sharp, smooth or bulging corners, and thin walls cut to single lines
  hairpin          a concave loop with a long straight into a tight hairpin (pods/rl/train/hairpin_tracks.py)
  hairpin_styled   the same with restyled walls (the hairpin's divider often a single line ending at its tip)
Training uses TRAIN_LAYOUTS distinct layouts (no path appears in two families) in the shares of SHARES:
  concave 25 %, concave_styled 25 %, hairpin 0 %, hairpin_styled 50 % (run6; run5 25/25/20/30, run3 and run4
  30/40/15/15). Plain hairpins still validate (val_hairpin), they just don't train.
The plain families' layouts are taken from the first concave run's training layouts and their validation layouts
are unchanged, so results on val_concave and val_hairpin compare with earlier runs. The styled families take the
rest of those training layouts plus new ones, and have new validation layouts of their own (STYLED_VAL), placed
as run3's shares placed them (_VAL_SHARES), so every run validates on the same layouts.
Layouts in EXCLUDE are left out of training because even the teacher crashes on them at 72 % speed.
The training entries are cut into one disjoint slice per worker. Every split is fixed (SPLIT_SEED), so every seed
and branch trains and validates on the same tracks.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))                              # pods/rl/train, for the generators

import concave_tracks as CT                                               # noqa: E402
import hairpin_tracks as HT                                               # noqa: E402
import wall_styles as WS                                                  # noqa: E402

SPLIT_SEED = 2026
TRAIN_LAYOUTS = 300
SHARES = {'concave': 0.25, 'concave_styled': 0.25, 'hairpin': 0.0, 'hairpin_styled': 0.50}
_VAL_SHARES = {'concave': 0.30, 'concave_styled': 0.40, 'hairpin': 0.15, 'hairpin_styled': 0.15}   # run3/run4's shares,
# which placed the styled validation layouts; kept so validation stays the same layouts whatever SHARES is
STYLED_VAL = {'concave_styled': 40, 'hairpin_styled': 15}                # new validation layouts per styled family
BUILD = {
    'concave': CT.ensure_concave,
    'concave_styled': lambda i: WS.ensure_styled('concave', i),
    'hairpin': HT.ensure_hairpin,
    'hairpin_styled': lambda i: WS.ensure_styled('hairpin', i),
}
FAMILIES = tuple(SHARES)
EXCLUDE = {'hairpin': {60}, 'hairpin_styled': {60},  # the teacher at 72 % crashes on hairpin_0060 reversed and
           'concave_styled': {211}}                    # slides on concave_styled_0211 (precompute.py)
_FIRST_RUN = {'concave': (200, 50), 'hairpin': (100, 25)}                # (layouts, validation) of the first run


def _first_run_split(base):
    """The first concave run's (training, validation) layouts of a base generator, as it drew them."""
    n, n_val = _FIRST_RUN[base]
    seed = SPLIT_SEED if base == 'concave' else SPLIT_SEED + sum(map(ord, base))
    order = np.random.default_rng(seed).permutation(n)
    return [i for i in order[n_val:].tolist() if i not in EXCLUDE.get(base, ())], sorted(order[:n_val].tolist())


def _splits():
    out = {}
    for base in ('concave', 'hairpin'):
        styled = base + '_styled'
        old_train, old_val = _first_run_split(base)
        n_plain = round(SHARES[base] * TRAIN_LAYOUTS)
        n_styled = round(SHARES[styled] * TRAIN_LAYOUTS)
        old_train = np.random.default_rng(SPLIT_SEED + 1).permutation(old_train).tolist()
        plain, rest = old_train[:n_plain], old_train[n_plain:]
        start = _FIRST_RUN[base][0]                                        # new layouts past the first run's
        n_val_skip = round(_VAL_SHARES[styled] * TRAIN_LAYOUTS) - (len(old_train) - round(_VAL_SHARES[base] * TRAIN_LAYOUTS))
        styled_val = list(range(start + n_val_skip, start + n_val_skip + STYLED_VAL[styled]))
        fresh = (i for i in range(start, 10 ** 4) if i not in styled_val)
        styled_train = rest + [next(fresh) for _ in range(n_styled - len(rest))]
        out[base] = (sorted(plain), old_val)
        out[styled] = (sorted(i for i in styled_train if i not in EXCLUDE.get(styled, ())), styled_val)
    return out


_SPLITS = _splits()


def split(family='concave'):
    """(training layouts, validation layouts) of one family, as sorted lists of layout numbers."""
    return _SPLITS[family]


def entries(layouts, family='concave'):
    build = BUILD[family]
    return [(build(i), m, r) for i in layouts for m in (False, True) for r in (False, True)]


def train_entries(families=None):
    return [e for f in (families or FAMILIES) for e in entries(split(f)[0], f)]


def val_entries(families=None):
    return [e for f in (families or FAMILIES) for e in entries(split(f)[1], f)]


def partitions(n_workers, seed):
    """The training entries shuffled (differently per seed) and dealt out like cards, one disjoint slice per
    worker, so every entry is used and slice sizes differ by at most one."""
    e = train_entries()
    order = np.random.default_rng(seed).permutation(len(e))
    return [[e[j] for j in order[w::n_workers]] for w in range(n_workers)]


def entry_name(entry):
    folder, m, r = entry
    return os.path.basename(folder) + ('_m' if m else '') + ('_r' if r else '')


def parse_name(name):
    """The entry for a name as entry_name writes it, e.g. hairpin_styled_0012_m_r."""
    fam, i, flags = re.fullmatch(r'(.+?)_(\d{4})((?:_[mr])*)', name).groups()
    return BUILD[fam](int(i)), '_m' in flags, '_r' in flags


if __name__ == '__main__':
    total = sum(len(split(f)[0]) for f in FAMILIES)
    for f in FAMILIES:
        tr, va = split(f)
        print(f'{f:15s} {len(tr):3d} training layouts ({len(tr) / total:.0%}), {len(va):3d} validation layouts')
    seen = {}
    for f in FAMILIES:
        for i in split(f)[0] + split(f)[1]:
            base = f.replace('_styled', '')
            assert (base, i) not in seen, f'layout {base} {i} in both {seen[(base, i)]} and {f}'
            seen[(base, i)] = f
    print(f'{total} distinct training layouts, no path in two families or in both training and validation')
    parts = partitions(12, 0)
    print('entries per worker (12 workers):', [len(p) for p in parts])
