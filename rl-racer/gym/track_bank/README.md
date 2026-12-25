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

### Dead ends (optional)

On ICRA 2026 the road turns back round the tip of a wall while the lane seems to carry straight on, into a wedge that narrows to nothing. Every policy trained on this bank without dead ends drives into it. `--dead-ends 0.4` in `train.py` (`DEAD=0.4` for `train_bank.sh`) puts that shape into training: 120 of the 300 layouts, all from the styled families, swap their walls for a copy with dead ends at one or more bends. The paths stay the same, so a run with dead ends differs from one without only in those walls.

![Tracks with dead ends](../media/track_bank/dead_ends_preview.png)

Another 40 layouts (160 entries: `val_concave_dead`, `val_hairpin_dead`) are kept for testing. The teacher drives all of them cleanly. `rl_policy_run11_s0_ema` finishes 60 of the 160, against 213 of 220 on the styled validation tracks without dead ends.

### Switchbacks and bays (optional, run14)

run13 fails on two test tracks at the same kind of place. The road makes a near-full-lock U-turn, and right beside the real exit a short, wide bay carries straight on. On CDC-TF 2025 the bay is the pocket past the barrier tip. On IROS 2024 it is the inside of the round section. The dead ends above narrow to a point, so they show they are dead ends from far off. These bays keep the lane's width and end in a round floor.

- `--switchbacks 60` in `train.py` (`SWITCHBACKS=60`) adds 60 layouts of a fifth family, `switchback_styled` (`switchback_tracks.py`). Each has three hairpins of 0.6 to 0.9 m radius in alternating directions, joined by middle legs of 0.5 to 4 m. That gives two S pairs of opposite U-turns, with thin dividers between the legs.
- `--bays 0.25` (`BAYS=0.25`) swaps a quarter of all training layouts for a copy with bays (`wall_styles.bay`). They are drawn from the styled layouts without dead ends, switchbacks included.
  - A bay goes at bends of 70° or more, roughly straight on from where the road turns.
  - It is 1 to 1.8 times the lane's width, may swell to a round room, and runs 1.2 to 3.5 m past the road before its round floor.

Validation, scored on its own like the dead ends: `val_switchback_styled` (20 layouts, 80 entries) and `val_concave_bay`, `val_hairpin_bay`, `val_switchback_bay` (40 layouts, 160 entries). With both options at 0 the bank is exactly run13's.

### Divider ends and traps the LiDAR can see (optional, run15 and run17)

- `--dividers 0.25` in `train.py` swaps a quarter of the training layouts, from the styled ones with neither dead ends nor bays, for a copy with divider ends (`*_div`, `wall_styles.divider_end`). There, a blind lane runs on behind a thin divider whose free end the road turns round, as on CDC-TF 2025 and IROS 2024. Validation: `val_concave_div`, `val_hairpin_div` (25 layouts, 100 entries).
- `--visible-only` trains on `*_deadv` and `*_divv` in their place ([visible_pockets.py](visible_pockets.py)). These are the same tracks, with every trap filled that a car on the teacher's line cannot see is closed (90 % of it and of its far end in LiDAR view) before its mouth, in either direction.
  - A trap is a pocket at least 1.6 m past the road's edge and 1 m long, and longer than its mouth is wide.
  - 18 to 20 % of dead ends and 13 % of divider ends were hidden.
  - Validation: `val_concave_deadv`, `val_hairpin_deadv`, `val_concave_divv`, `val_hairpin_divv`.

```bash
cd rl-racer/gym
python track_bank/precompute.py         # builds everything and checks the teacher on it, about 3 minutes
TEACHER_TURN_CAP=0.75 python track_bank/precompute.py --dead-ends 0.4 --bays 0.25 --switchbacks 60   # run14's bank
python track_bank/switchback_tracks.py --preview 24
python track_bank/precompute.py --dead-ends 0.4     # the same plus the tracks with dead ends
python track_bank/hairpin_tracks.py --preview 24
python track_bank/view_tracks.py policies/rl_policy_run11_s0_ema.npz hairpin_styled_0123 concave_0062   # watch it drive
```

Tracks are built from fixed seeds, so every machine gets the same ones. They are not committed. If you change a generator, delete its `*_cache/` folder here and `../env/tracks/generated/teacher/`.

## Scores

Clean 3-lap runs from a fixed start, nominal physics, from `train/evaluate_bank.py` on 2026-12-17.

| Policy | Validation (520) | Hard (40) | ICRA 2026 | IROS 2026 |
|---|---|---|---|---|
| `rl_policy_run11_s0_ema` | **508** | 37 | crashes 40 m in | clean |
| `rl_policy_run7_L_50M` | 497 | **38** | crashes 40 m in | clean |
| `rl_policy_v2_margin_s1_27M` | 189 | 2 | clean (trained on it) | clean |

Repeating a run with small changes to the start moves the validation score by about 4, so smaller gaps mean nothing. The IROS 2026 column is one run each. Over 40 runs of 10 laps, with delays and late steps, the three finish 39, 40 and 16.

**Still unsolved:** narrowing dead ends next to the real road. Every policy trained on this bank drives into the one on ICRA 2026. See [the run 7 notes](../train/notes/run7.md).
