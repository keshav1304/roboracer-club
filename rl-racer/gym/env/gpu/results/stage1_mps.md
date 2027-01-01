# Stage 1 results (mps, 2027-01-01 17:01)

20 tracks, 600 rollouts of 40 control steps (2 s), wall margin 0.045 m, pose summation Kahan.

Metal compiler check: Kahan sum 1025.0 (plain float32 1024.4140625, exact 1025.0), isnan works: True (so no fast math). No float64 on Metal: no float64 LiDAR rows.

## Physics: centre-of-mass position error vs vehicle.simulate (mm), rollouts clean on both sides at that time

| model | after | rollouts | median | p95 | p99 | max | share within 1 mm |
|---|---|---|---|---|---|---|---|
| twin | 20 steps (~1 s) | 211 | 0.0012 | 0.0043 | 0.0061 | 0.0095 | 100.0 % |
| twin | 40 steps (~2 s) | 129 | 0.0029 | 0.0092 | 0.0127 | 0.0132 | 100.0 % |
| empirical | 20 steps (~1 s) | 110 | 0.0078 | 0.0426 | 0.0797 | 0.1014 | 100.0 % |
| empirical | 40 steps (~2 s) | 77 | 0.0205 | 0.0931 | 0.1226 | 0.1473 | 100.0 % |

First crash (control step and kind: wall / slide / spin) the same on 100.00 % of rollouts (600 of 600). CPU crashes in the window: 394 (wall 282, slide 110, spin 2). Clock (sub-step count) identical on 100.0 % of agreeing rollouts.

## LiDAR vs ScanSimulator2D + contract pooling, at the CPU's poses (3804 scans), cm

| quantity | median | p95 | p99 | max | share over 1 cm |
|---|---|---|---|---|---|
| single beams (1,081) | 0.00000 | 0.00003 | 0.0001 | 243.353 | 0.0069 % |
| mean bins (108) | 0.00001 | 0.00003 | 0.0001 | 24.335 | 0.0049 % |
| min bins (108) | 0.00000 | 0.00003 | 0.0001 | 20.000 | 0.0063 % |
| mean bins, GPU poses (end to end) | 0.00001 | 0.00003 | 0.0001 | 58.518 | 0.0124 % |
| min bins, GPU poses (end to end) | 0.00000 | 0.00003 | 0.0001 | 20.000 | 0.0321 % |

Ray marching: 4.7 steps per beam on average, at most 159, 0 beams hit the iteration cap.

Noise 0.02 m and dropout 0.01 (same model, different random draws): mean bins shift 8.396 cm (CPU 8.438), spread 26.894 cm (CPU 26.938); min bins shift -1.998 cm (CPU -1.993).

## Throughput, car-steps/s (one car, one 50 ms control step: 200 sub-steps + 1,081 beams + pooling)

Metal device: mps (Metal via torch MPS, Apple M3 Pro). CPU path: numba + ScanSimulator2D, one process, one core. Physics with the wall check off on both sides, so every car runs all 200 sub-steps.

| cars | Metal physics, whole step (host bookkeeping incl.) | Metal physics kernel | Metal LiDAR + pooling kernels | Metal physics + LiDAR kernels | Metal LiDAR float64 + pooling |
|---|---|---|---|---|---|
| 1 | 303 | 2,982 | 43,309 | 2,790 | n/a (no float64) |
| 64 | 16,048 | 104,542 | 1,262,243 | 96,546 | n/a (no float64) |
| 1024 | 182,167 | 544,300 | 2,406,722 | 443,907 | n/a (no float64) |
| 4096 | 627,150 | 2,154,580 | 2,719,276 | 1,202,107 | n/a (no float64) |
| 16384 | 1,418,865 | 4,780,869 | 2,865,198 | 1,791,527 | n/a (no float64) |

CPU path (64 cars in a loop): physics 34,865, LiDAR + pooling 7,958, together 6,479 car-steps/s per core.

## Pass marks

- twin position after 1 s, p95 <= 1 mm: PASS (p95 0.0043 mm, max 0.0095 mm)
- LiDAR bins median <= 1 cm: PASS (mean bins 0.00001 cm, min bins 0.00000 cm)
- same crash flags on >= 99 % of 2 s rollouts: PASS (100.00 %)
- >= 20x the CPU car-steps/s: 276.5x (kernels, best batch)
