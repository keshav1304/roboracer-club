"""The track bank for the concave run: which layouts train, which validate, and which worker gets which.

Four families. A layout is a centre-line path; each runs in 4 variants (as is, mirrored, reversed, both):
  concave          concave-hull loops (track_bank/concave_tracks.py), plain walls
  concave_styled   concave-hull loops with walls shaped like real maps' (track_bank/wall_styles.py): pointed,
                   sharp, smooth or bulging corners, and thin walls cut to single lines
  hairpin          a concave loop with a long straight into a tight hairpin (track_bank/hairpin_tracks.py)
  hairpin_styled   the same with restyled walls (the hairpin's divider often a single line ending at its tip)
Training uses TRAIN_LAYOUTS distinct layouts (no path appears in two families) in the shares of SHARES:
  concave 25 %, concave_styled 25 %, hairpin 0 %, hairpin_styled 50 % (run6; run5 25/25/20/30, run3 and run4
  30/40/15/15). Plain hairpins still validate (val_hairpin), they just don't train.
The plain families' layouts are taken from the first concave run's training layouts and their validation layouts
are unchanged, so results on val_concave and val_hairpin compare with earlier runs. The styled families take the
rest of those training layouts plus new ones, and have new validation layouts of their own (STYLED_VAL), placed
as run3's shares placed them (_VAL_SHARES), so every run validates on the same layouts.
Dead ends (optional, partitions(dead=0.4)): that share of the training layouts, all from the styled families, swap
their walls for a copy with dead ends (concave_dead, hairpin_dead: same path and otherwise the same walls, see
wall_styles.dead_end), so a run with them differs from one without only there. val_concave_dead and val_hairpin_dead
are 160 entries from 40 further layouts. They are scored on their own and not part of the 520.
Switchbacks and bays (optional, run14). switchbacks=N adds N layouts of a fifth family, switchback_styled
(switchback_tracks.py: three tight hairpins in alternating directions, restyled walls), to the 300. bays=0.25 swaps
that share of all training layouts, drawn from the styled ones without dead ends (switchbacks included), for a copy
with bays (*_bay: the lane carries on past a U-turn at full width or wider and ends in a round floor, see
wall_styles.bay). Validation: val_switchback_styled (20 layouts), val_concave_bay, val_hairpin_bay and
val_switchback_bay (40 layouts); all are scored on their own, not as part of the 520. With both left at 0 the bank is
exactly run13's.
Divider ends (optional, run15): dividers=0.25 swaps that share of all training layouts, drawn from the styled ones with
neither dead ends nor bays, for a copy with divider ends (*_div: a blind lane behind a thin divider whose free end the
road turns round, as on CDC-TF 2025 and IROS 2024, see wall_styles.divider_end). val_concave_div and val_hairpin_div
are 100 entries from 25 further layouts, scored on their own.
Only pockets that can be seen (optional, run17): visible=True trains on *_deadv / *_divv in place of *_dead / *_div,
the same tracks with every pocket filled that a car on the right line cannot see is closed before it must choose
(track_bank/visible_pockets.py). val_concave_deadv, val_hairpin_deadv, val_concave_divv and val_hairpin_divv are
the validation tracks so filtered.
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
sys.path.insert(0, HERE)                                                  # the generators are next to this file

import concave_tracks as CT                                               # noqa: E402
import hairpin_tracks as HT                                               # noqa: E402
import switchback_tracks as SB                                            # noqa: E402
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
    'concave_dead': lambda i: WS.ensure_styled('concave', i, dead=True),
    'hairpin_dead': lambda i: WS.ensure_styled('hairpin', i, dead=True),
    'switchback': SB.ensure_switchback,
    'switchback_styled': lambda i: WS.ensure_styled('switchback', i),
    'concave_bay': lambda i: WS.ensure_styled('concave', i, bay=True),
    'hairpin_bay': lambda i: WS.ensure_styled('hairpin', i, bay=True),
    'switchback_bay': lambda i: WS.ensure_styled('switchback', i, bay=True),
    'concave_div': lambda i: WS.ensure_styled('concave', i, divider=True),
    'hairpin_div': lambda i: WS.ensure_styled('hairpin', i, divider=True),
    'concave_deadv': lambda i: _visible('concave', i, 'dead'),
    'hairpin_deadv': lambda i: _visible('hairpin', i, 'dead'),
    'concave_divv': lambda i: _visible('concave', i, 'div'),
    'hairpin_divv': lambda i: _visible('hairpin', i, 'div'),
}
FAMILIES = tuple(SHARES)
DEAD_VAL = {'concave_dead': range(5000, 5025), 'hairpin_dead': range(5000, 5015)}   # layouts nothing else uses
SWITCHBACK_VAL = range(5000, 5020)                                       # switchback_styled validation layouts
BAY_VAL = {'concave_bay': range(6000, 6015), 'hairpin_bay': range(6000, 6010), 'switchback_bay': range(6000, 6015)}
DIV_VAL = {'concave_div': range(7000, 7015), 'hairpin_div': range(7000, 7010)}
VISIBLE_VAL = {f + 'v': r for f, r in {**DEAD_VAL, **DIV_VAL}.items()}   # the same layouts, hidden pockets filled
MAX_SWITCHBACKS = 200
EXCLUDE = {'hairpin': {60}, 'hairpin_styled': {60},  # the teacher at 72 % crashes on hairpin_0060 reversed and
           'concave_styled': {211},                    # slides on concave_styled_0211 (precompute.py)
           'switchback_bay': {11, 35, 38},             # run14, capped teacher: clips a thin wall tip at a hairpin
           'switchback_styled': {31, 54, 5006}}        # exit (layouts 0-69 and the validation ones checked)
_FIRST_RUN = {'concave': (200, 50), 'hairpin': (100, 25)}                # (layouts, validation) of the first run


def _visible(family, i, kind):
    import visible_pockets                                                # needs the gym (env/) for the check
    return visible_pockets.ensure_visible(family, i, kind)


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
    for f, val in {**DEAD_VAL, **BAY_VAL, **DIV_VAL, **VISIBLE_VAL}.items():                         # never train on their own, see train_entries
        out[f] = ([], [i for i in val if i not in EXCLUDE.get(f, ())])
    out['switchback_styled'] = ([i for i in range(MAX_SWITCHBACKS) if i not in EXCLUDE.get('switchback_styled', ())],
                                [i for i in SWITCHBACK_VAL if i not in EXCLUDE.get('switchback_styled', ())])
    return out


_SPLITS = _splits()


def split(family='concave'):
    """(training layouts, validation layouts) of one family, as sorted lists of layout numbers."""
    return _SPLITS[family]


def entries(layouts, family='concave'):
    build = BUILD[family]
    return [(build(i), m, r) for i in layouts for m in (False, True) for r in (False, True)]


def dead_layouts(dead):
    """{styled family: its training layouts that get dead ends} when `dead` of all training layouts do. A fixed
    draw, so a larger share contains a smaller one."""
    styled = [(f, i) for f in FAMILIES if f.endswith('_styled') for i in split(f)[0]
              if i not in EXCLUDE.get(f.replace('_styled', '_dead'), ())]
    n = round(dead * sum(len(split(f)[0]) for f in FAMILIES))
    assert n <= len(styled), f'at most {len(styled)} layouts can have dead ends'
    pick = [styled[j] for j in np.random.default_rng(SPLIT_SEED + 2).permutation(len(styled))[:n]]
    return {f: sorted(i for g, i in pick if g == f) for f in FAMILIES if f.endswith('_styled')}


def switchback_layouts(switchbacks):
    """The first `switchbacks` training layouts of switchback_styled."""
    return split('switchback_styled')[0][:switchbacks]


def bay_layouts(bays, dead=0.0, switchbacks=0):
    """{styled family: its training layouts that get bays} when `bays` of all training layouts do, drawn from the
    styled layouts without dead ends. A fixed draw, so a larger share contains a smaller one (for fixed dead and
    switchbacks)."""
    if not bays:
        return {}
    taken = dead_layouts(dead) if dead else {}
    pool = [(f, i) for f in FAMILIES if f.endswith('_styled') for i in split(f)[0]
            if i not in taken.get(f, ()) and i not in EXCLUDE.get(f.replace('_styled', '_bay'), ())]
    pool += [('switchback_styled', i) for i in switchback_layouts(switchbacks)
             if i not in EXCLUDE.get('switchback_bay', ())]
    n = round(bays * (sum(len(split(f)[0]) for f in FAMILIES) + len(switchback_layouts(switchbacks))))
    assert n <= len(pool), f'at most {len(pool)} layouts can have bays'
    pick = [pool[j] for j in np.random.default_rng(SPLIT_SEED + 3).permutation(len(pool))[:n]]
    return {f: sorted(i for g, i in pick if g == f) for f in {g for g, _ in pool}}


def divider_layouts(dividers, dead=0.0, bays=0.0, switchbacks=0):
    """{styled family: its training layouts that get divider ends} when `dividers` of all training layouts do,
    drawn from the styled layouts with neither dead ends nor bays. A fixed draw, so a larger share contains a smaller
    one (for fixed dead, bays and switchbacks)."""
    if not dividers:
        return {}
    taken = [dead_layouts(dead) if dead else {}, bay_layouts(bays, dead, switchbacks)]
    pool = [(f, i) for f in FAMILIES if f.endswith('_styled') for i in split(f)[0]
            if not any(i in t.get(f, ()) for t in taken) and i not in EXCLUDE.get(f.replace('_styled', '_div'), ())]
    n = round(dividers * sum(len(split(f)[0]) for f in FAMILIES))
    assert n <= len(pool), f'at most {len(pool)} layouts can have divider ends'
    pick = [pool[j] for j in np.random.default_rng(SPLIT_SEED + 4).permutation(len(pool))[:n]]
    return {f: sorted(i for g, i in pick if g == f) for f in {g for g, _ in pool}}


def train_entries(families=None, dead=0.0, bays=0.0, switchbacks=0, dividers=0.0, visible=False):
    swap = dead_layouts(dead) if dead else {}
    bay = bay_layouts(bays, dead, switchbacks)
    div = divider_layouts(dividers, dead, bays, switchbacks)
    fams = [(f, split(f)[0]) for f in (families or FAMILIES)]
    if switchbacks and not families:
        fams.append(('switchback_styled', switchback_layouts(switchbacks)))

    v = 'v' if visible else ''

    def fam(f, i):
        if i in swap.get(f, ()):
            return f.replace('_styled', '_dead' + v)
        if i in div.get(f, ()):
            return f.replace('_styled', '_div' + v)
        return f.replace('_styled', '_bay') if i in bay.get(f, ()) else f
    return [e for f, lay in fams for i in lay for e in entries([i], fam(f, i))]


def val_entries(families=None):
    return [e for f in (families or FAMILIES) for e in entries(split(f)[1], f)]


def partitions(n_workers, seed, dead=0.0, bays=0.0, switchbacks=0, dividers=0.0, visible=False):
    """The training entries shuffled (differently per seed) and dealt out like cards, one disjoint slice per
    worker, so every entry is used and slice sizes differ by at most one. Whatever `dead` and `bays` are, every
    worker gets the same paths."""
    e = train_entries(dead=dead, bays=bays, switchbacks=switchbacks, dividers=dividers, visible=visible)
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
