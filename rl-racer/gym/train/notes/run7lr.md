# run7lr: run7's final policy fine-tuned with a hold-then-drop learning rate (2026-12-05)

`bash run7_lr_ft.sh`: resumed run7_L/final.zip (50M) for 10M more steps on run7's mix (25/25/50) and settings. The
learning rate was held at 3e-4 (about 3x where run7 ended) for 7M steps, then a cosine drop to 5% over the last 3M
(train.py `--lr-hold 0.7 --lr-end 0.05`). Took 17 min.

| Checkpoint | Concave | Concave styled | Hairpin | Hairpin styled | Total (520) | Hard (40) | KL per update |
|---|---|---|---|---|---|---|---|
| run7 50M | 197 | 141 | 97 | 48 | 483 | 38 | about 0.012 (run8 base) |
| 51M | 183 | 132 | 91 | 38 | 444 | 37 | 0.026 (high rate) |
| 52M | 176 | 127 | 88 | 40 | 431 | 38 | |
| 53M | 196 | 140 | 97 | 47 | 480 | 40 | 0.022 |
| 54M | 195 | 141 | 96 | 49 | 481 | 40 | |
| 55M | 197 | 140 | 97 | 48 | 482 | 38 | 0.020 |
| 56M | 195 | 136 | 94 | 50 | 475 | 36 | |
| 57M | 191 | 133 | 93 | 45 | 462 | 33 | 0.019 |
| 58M | 196 | 139 | 95 | 46 | 476 | 36 | 0.009 (dropping) |
| 59M | 197 | 138 | 97 | 47 | 479 | 37 | |
| 60M | 198 | 144 | 97 | 51 | 490 | 35 | |
| final | 198 | 144 | 96 | 47 | 485 | 36 | |

- **The high rate didn't find anything better.** Each update changed the policy about twice as much (KL 0.02–0.026, and
  70 early KL stops vs 23 in all of run8 base). The first 2M knocked it down to 431–444, it recovered to about 480 by
  53M, then wandered 462–482.
- **The drop settled it back to about where run7 started:** 476, 479, 490, 485 over the last 3M (KL down to 0.009).
- Net: no clear gain over run7 (483). The hairpin-only fine-tune (normal schedule) beat it at every checkpoint
  (484–497), though that run also changed the track mix, so it isn't a pure comparison.
- Laps 1.06–1.07 × teacher (run7 1.05).
