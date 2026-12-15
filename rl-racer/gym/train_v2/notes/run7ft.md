# run7ft: run7's final policy fine-tuned on styled hairpins only (2026-12-05)

`bash run7_hairpin_ft.sh`: resumed run7_L/final.zip (50M) for 10M more steps, styled hairpins only (via --mix-start),
run7's settings (8 cm guardrail + power rule, 3-lap episodes, 30% targeted starts, teacher pull already 0). The learning
rate continued run7's schedule (about 40% → 30% of the original). Took 23 min.

| Checkpoint | Concave (200) | Concave styled (160) | Hairpin (100) | Hairpin styled (60) | Total (520) | Hard (40) | Lap vs teacher |
|---|---|---|---|---|---|---|---|
| run7 50M | 197 | 141 | 97 | 48 | 483 | 38 | 1.052 |
| +2M (52M) | 196 | 148 | 99 | **54** | **497** | 38 | 1.060 |
| +4M | 196 | 147 | 97 | 49 | 489 | 38 | 1.061 |
| +6M | 195 | 144 | 99 | 49 | 487 | 39 | 1.065 |
| +8M | 195 | 148 | 100 | 49 | 492 | 37 | 1.067 |
| +10M | 196 | 145 | 96 | 47 | 484 | 37 | 1.066 |
| final | 196 | 146 | 98 | 47 | 487 | 38 | 1.067 |

- Every checkpoint is at or above run7 (484–497). Run8's runs wandered 436–487, so this is a consistent shift, not one
  lucky checkpoint. 497 at +2M is the best validation total so far.
- Concave didn't drop, even with no concave practice. The gains are mostly concave styled (+3 to +7) and plain hairpin.
  Styled hairpins, the family it trained on, only rose at +2M (54); later checkpoints are back at 47–49.
- About 1–1.5% slower laps (1.06–1.067 vs 1.052).
- ICRA (gym) still crashes at 39 m. The "0 m" for +4M is a crash right at the start.
