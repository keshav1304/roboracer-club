# Stage 1 results (cpu, 2026-12-31 14:29)

20 tracks, 600 rollouts of 40 control steps (2 s), wall margin 0.045 m, pose summation plain float32.

## Physics: centre-of-mass position error vs vehicle.simulate (mm), rollouts clean on both sides at that time

| model | after | rollouts | median | p95 | p99 | max | share within 1 mm |
|---|---|---|---|---|---|---|---|
| twin | 20 steps (~1 s) | 211 | 0.0131 | 0.0627 | 0.1021 | 0.1539 | 100.0 % |
| twin | 40 steps (~2 s) | 129 | 0.0337 | 0.1311 | 0.1970 | 0.2161 | 100.0 % |
| empirical | 20 steps (~1 s) | 110 | 0.0202 | 0.0688 | 0.0935 | 0.1132 | 100.0 % |
| empirical | 40 steps (~2 s) | 77 | 0.0375 | 0.1118 | 0.1505 | 0.1514 | 100.0 % |

First crash (control step and kind: wall / slide / spin) the same on 100.00 % of rollouts (600 of 600). CPU crashes in the window: 394 (wall 282, slide 110, spin 2). Clock (sub-step count) identical on 100.0 % of agreeing rollouts.

## LiDAR vs ScanSimulator2D + contract pooling, at the CPU's poses (3804 scans), cm

| quantity | median | p95 | p99 | max | share over 1 cm |
|---|---|---|---|---|---|
| single beams (1,081) | 0.00000 | 0.00003 | 0.0001 | 243.353 | 0.0070 % |
| mean bins (108) | 0.00000 | 0.00003 | 0.0001 | 24.335 | 0.0049 % |
| min bins (108) | 0.00000 | 0.00003 | 0.0001 | 20.000 | 0.0063 % |
| single beams, float64 kernel | 0.00000 | 0.00001 | 0.0000 | 0.000 | 0.0000 % |
| mean bins, float64 kernel | 0.00000 | 0.00000 | 0.0000 | 0.000 | 0.0000 % |
| min bins, float64 kernel | 0.00000 | 0.00000 | 0.0000 | 0.000 | 0.0000 % |
| mean bins, Warp poses (end to end) | 0.00000 | 0.00006 | 0.1546 | 67.937 | 0.0662 % |
| min bins, Warp poses (end to end) | 0.00000 | 0.00003 | 0.0001 | 297.202 | 0.1327 % |

Ray marching: 4.7 steps per beam on average, at most 159, 0 beams hit the iteration cap.

Noise 0.02 m and dropout 0.01 (same model, different random draws): mean bins shift 8.377 cm (CPU 8.438), spread 26.808 cm (CPU 26.938); min bins shift -1.998 cm (CPU -1.993).

## Throughput, car-steps/s (one car, one 50 ms control step: 200 sub-steps + 1,081 beams + pooling)

Warp device: cpu (arm). CPU path: numba + ScanSimulator2D, one process, one core. Physics with the wall check off on both sides, so every car runs all 200 sub-steps.

| cars | Warp physics, whole step (host bookkeeping incl.) | Warp physics kernel | Warp LiDAR + pooling kernels | Warp physics + LiDAR kernels | Warp LiDAR float64 + pooling |
|---|---|---|---|---|---|
| 64 | 73,365 | 99,423 | 7,562 | 7,027 | 7,037 |
| 1024 | 97,771 | 101,924 | 7,649 | 7,115 | 7,344 |

CPU path (64 cars in a loop): physics 32,622, LiDAR + pooling 1,567, together 1,495 car-steps/s per core.

## Pass marks

- twin position after 1 s, p95 <= 1 mm: PASS (p95 0.0627 mm, max 0.1539 mm)
- LiDAR bins median <= 1 cm: PASS (mean bins 0.00000 cm, min bins 0.00000 cm)
- same crash flags on >= 99 % of 2 s rollouts: PASS (100.00 %)
- >= 20x the CPU car-steps/s: needs a GPU (not measured here)
