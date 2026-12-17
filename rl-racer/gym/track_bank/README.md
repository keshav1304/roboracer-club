# Track bank

The generated tracks the policies train on. The aim is a policy that can race on any track, so **no real track is in here**. Real tracks are for testing.

![Hairpin tracks with restyled walls](../media/track_bank/hairpin_styled_preview.png)

| Family | What it looks like | Training | Validation |
|---|---|---|---|
| `concave` | loops that bend both ways, smooth walls | 25 % | 200 |
| `concave_styled` | the same kind of loops, with walls shaped like real maps: pointed dead ends, bulges, thin dividers | 25 % | 160 |
| `hairpin` | a long straight into a tight 180° turn | none | 100 |
| `hairpin_styled` | the same with restyled walls | 50 % | 60 |

Every layout is used as is, mirrored, reversed, and both. That makes 1,200 training entries from 300 layouts and 520 validation entries from 130 others. Another 40 `hard` tracks are only for testing.

```bash
cd rl-racer/gym
python track_bank/precompute.py         # builds everything and checks the teacher on it, about 3 minutes
python track_bank/hairpin_tracks.py --preview 24
python track_bank/view_tracks.py policies/rl_policy_run11_s0_ema.npz hairpin_styled_0123 concave_0062   # watch it drive
```

Tracks are built from fixed seeds, so every machine gets the same ones. They are not committed. If you change a generator, delete its `*_cache/` folder here and `../env_v2/tracks/generated/teacher/`.

## Scores

Clean 3-lap runs from a fixed start, nominal physics, from `train_v2/evaluate_bank.py` on 2026-12-17.

| Policy | Validation (520) | Hard (40) | ICRA 2026 | IROS 2026 |
|---|---|---|---|---|
| `rl_policy_run11_s0_ema` | **508** | 37 | crashes 40 m in | clean |
| `rl_policy_run7_L_50M` | 497 | **38** | crashes 40 m in | clean |
| `rl_policy_v2_margin_s1_27M` | 189 | 2 | clean (trained on it) | clean |

Repeating a run with small changes to the start moves the validation score by about 4, so smaller gaps mean nothing. The IROS 2026 column is one run each. Over 40 runs of 10 laps, with delays and late steps, the three finish 39, 40 and 16.

**Still unsolved:** narrowing dead ends next to the real road. Every policy trained on this bank drives into the one on ICRA 2026. See [the run 7 notes](../train_v2/notes/run7.md).
