# GPU gym (NVIDIA Warp)

A batched version of the gym for training on a GPU: the physics and the LiDAR are Warp kernels, everything else is
torch tensor code over all cars. The CPU gym (`../race_env_v2.py`, `../vehicle.py`) stays the reference and the
judge: scoring, pick rules and AutoDRIVE tests do not change. The plan is in
[../../GPU_GYM_PLAN_WARP.md](../../GPU_GYM_PLAN_WARP.md).

Status (2026-12-31): Stage 1 (kernels) and most of Stage 2 (the batched env) are done and tested against the CPU on
Warp's CPU device, on an M3 Pro. **Nothing has run on CUDA yet**, so there are no GPU speed numbers. Stage 2 test (b)
(run18's policy scored by evaluate_bank.py) and Stage 3 (PPO on the GPU) are not started. See [Next steps](#next-steps).

## What is here

| file | what it is |
|---|---|
| `kernels.py` | Warp kernels. `physics_step`: `vehicle.simulate` for one car per thread, both models (twin, empirical), the steering port, slide/spin outputs, the wall check every 40 sub-steps, run as the env runs it (to the observation time, snapshot, then the rest of the control step). `lidar_scan`: `ScanSimulator2D.scan` (f1tenth_gym bdaec14), one beam per thread. `lidar_scan64`: the same in float64. `pool_scan`: the env's LiDAR noise and dropout, then `contract.preprocess_scan` / `preprocess_scan_min` (108 + 108 bins). |
| `sim.py` | Host side. `TrackPack` (all tracks' grids in flat arrays), `BatchPhysics` (numpy bookkeeping, Stage 1 tests), `TorchPhysics` (the same on device tensors, no host copies), `BatchLidar`, and the exact timing (`time_table`). |
| `gpu_bank.py` | `GpuBank`: the packed track bank. Per track: grids, centre line (padded tensors), the teacher's offsets for shaping, the teacher line and speed plan, and start pools (the CPU env's own random and tip starts that pass its free check). Not named `bank.py` because `track_bank/bank.py` is on the same import path. |
| `batch_env.py` | `BatchRaceEnv`: `RaceEnvV2` for many cars, VecEnv style (finished cars reset in the same call). Also `expert_action` (the teacher's pure pursuit, batched). |
| `test_gpu.py` | Stage 1 checks and throughput, writes `results/stage1_<device>.md`. |
| `test_env.py` | Stage 2 test (a): CPU envs and one batched env in lockstep, step for step. |
| `bench_env.py` | Whole-env throughput: batched env against one `RaceEnvV2` process. |

### How it matches the CPU exactly where it matters

- **Time is an integer.** The CPU car's clock is a float64 sum of 0.25 ms sub-steps from 0, the same on every car.
  `sim.time_table()` holds that sum. Every comparison the CPU makes against its clock (a command arrives once
  `t >= t_sent + delay`, a segment runs while `t < t_end - 1e-9`, the empirical slide trigger, the slide-time sums
  against `SLIDE_TIME`) is made with the same float64 numbers outside the kernel, turned into whole sub-step counts.
  The kernels only compare integers. In the Stage 1 rollouts the sub-step count matched the CPU's on every rollout
  and step; in the env test, lap times match to the millisecond.
- **The pose uses compensated (Kahan) summation.** float32 loses part of a 0.25 ms increment against a coordinate of
  tens of metres or a heading of many radians. Kahan summation keeps it, at 3 extra floats per car.
- **float32 did not break the slide model.** The stiff tyres integrate fine in float32; slides start on the same
  control step as the CPU's (600/600 rollouts, and every step of every lockstep test). No float64 physics needed.
- **The LiDAR's beam index is float64,** as the CPU computes it (it picks the entry of the 2000-point sine table).
  float32 ray marching then lands in the neighbouring cell on roughly 1 beam in 10,000 (0.007 % to 0.014 % in our
  measurements, mostly one cell, 5 cm, off). A float32 emulation of
  `trace_ray` reproduces every such beam, so it is rounding, not a bug. `BatchLidar(precision='f64')` marches in float64 and
  matches `ScanSimulator2D` exactly (0 differences over 4.1M beams).

## Install and run

Python 3.12 with the gym's usual environment (`runpod/compare_pod.sh`: torch, `runpod/requirements-v2.txt`,
f1tenth_gym at bdaec14), plus Warp:

```bash
pip install warp-lang            # tested with 1.12.1 (CPU device only); the Linux wheels include CUDA support
```

From `rl-racer/gym`:

```bash
python env/gpu/test_gpu.py                       # Stage 1: 20 tracks, 600 rollouts, LiDAR, throughput (~3 min)
python env/gpu/test_gpu.py --quick               # 6 tracks, 120 rollouts (~30 s)
python env/gpu/test_gpu.py --no-kahan            # plain float32 pose summation, for comparison
python env/gpu/test_env.py                       # Stage 2 (a): 96 cars x up to 150 steps, run18 settings (~1 min)
python env/gpu/test_env.py --lidar f64           # the same with the float64 LiDAR kernel
python env/gpu/test_env.py --long                # up to 800 steps and 3 laps: laps and lap times (~2 min)
python env/gpu/bench_env.py                      # whole-env throughput
# on an NVIDIA GPU, add --device cuda:0 to any of them
```

Tracks are built on first use by the repo's own generators (`env/tracks.py`, `track_bank/`) into the gitignored cache
folders. Each test exits with 1 if a mark fails.

## Results (Warp CPU device, Apple M3 Pro, one core)

### Stage 1: kernels against the CPU

20 tracks (ICRA, practice, generated `gen*`, concave / hairpin, plain and styled walls, some mirrored or reversed),
600 rollouts of 2 s (40 control steps). Half are the teacher at 0.9 to 1.3 x its planned speed with action noise, to
reach the slide limit; half are random smooth actions. All use randomised physics (30 % on the empirical model), the
env's timing faults (command and observation delays, jitter, late steps) and run18's wall margin of 0.045 m. Same
command sequences on both sides. Full tables: `results/stage1_cpu.md` (Kahan) and `results/stage1_cpu_nokahan.md`.

Centre-of-mass position error against `vehicle.simulate` (mm), on rollouts still clean on both sides:

| model | after | rollouts | median | p95 | max | without Kahan: p95 / max |
|---|---|---|---|---|---|---|
| twin | 20 steps (~1 s) | 211 | 0.0011 | 0.0043 | 0.0095 | 0.063 / 0.154 |
| twin | 40 steps (~2 s) | 129 | 0.0027 | 0.0084 | 0.0137 | 0.131 / 0.216 |
| empirical | 20 steps (~1 s) | 110 | 0.0078 | 0.043 | 0.101 | 0.069 / 0.113 |
| empirical | 40 steps (~2 s) | 77 | 0.021 | 0.093 | 0.148 | 0.112 / 0.151 |

First crash (control step and kind: wall, slide or spin) the same on **600 / 600** rollouts. The CPU crashed in 394 of
them: 282 walls, 110 slides, 2 spins.

LiDAR against `ScanSimulator2D` + contract pooling, at the CPU's own poses (3,804 scans), in cm:

| quantity | median | p95 | max | share over 1 cm |
|---|---|---|---|---|
| single beams, float32 kernel | 0.00000 | 0.00003 | 243 | 0.0070 % |
| mean bins, float32 | 0.00000 | 0.00003 | 24.3 | 0.0049 % |
| min bins, float32 | 0.00000 | 0.00003 | 20.0 | 0.0063 % |
| single beams / mean bins / min bins, float64 kernel | 0 | 0.00001 | 0.000 | 0 % |
| mean bins at the Warp poses (end to end, float32) | 0.00000 | 0.00004 | 58.5 | 0.012 % |

Noise 0.02 m and dropout 0.01 give the same bin statistics as the env's own sensor model (mean shift 8.38 cm vs 8.44,
spread 26.8 vs 26.9 cm; the draws differ by design).

Pass marks:

| mark | result |
|---|---|
| twin position within 1 mm after 1 s | **pass**: p95 0.0043 mm, max 0.0095 mm (0.154 mm without Kahan) |
| LiDAR bins within 1 cm median | **pass**: median 0.00000 cm (float32); float64 kernel exact |
| same crash / slide / spin flags on >= 99 % of 2 s rollouts | **pass**: 100 % (600 / 600) |
| >= 20x the CPU's car-steps/s on a GPU | **not measured**: no CUDA device here |

### Stage 2 (a): the batched env step for step against RaceEnvV2

`test_env.py`: 96 cars on 4 tracks (ICRA, a mirrored generated track, a styled hairpin and a styled concave layout),
randomize on/off x timing on/off x twin/empirical x random (with tip starts) / random / fixed starts. Settings are
run18's: meanmin pooling, memory 5/10/20/40, wall margin 0.045, power rule 8.0, tip share 0.3, time 1.0, crash 300,
shaping 2.0. Each CPU env resets itself; the batched env is reset to the same track, physics, start and sensor settings.
The CPU teacher (0.9 x speed, a little noise) drives, and both envs take its action. The CPU's step-timing draws are
passed to the batched env. LiDAR and speed noise are 0 on both sides; their statistics are checked in Stage 1.

| check | 150-step episodes (13,263 car-steps) | `--long`, up to 800 steps (62,590 car-steps) |
|---|---|---|
| wall / slide / spin / stall / power / crash flags, terminated, truncated | identical on every car-step | identical on every car-step |
| laps; lap times | identical (no laps in 150 steps) | identical; 236 laps, lap times equal to the ms |
| rear-axle position, CPU vs batched | median 0.006 mm, max 0.13 mm | median 0.017 mm, max 0.16 mm |
| speed, steering, yaw rate, accelerations, memory poses (obs) | within 9.5e-5 | within 9.5e-5 |
| progress and reward | within 1 mm / 2e-3, except 1 step where the nearest centre-line point flipped, plus the step after | the same, 11 flips |
| LiDAR bins (obs) | within 2e-4 (2 mm) on 63 %. Every other step traced to a cause (below), 0 unexplained | the same, 0 unexplained |
| teacher action (`expert_action`) | within 1e-3 on 13,262 / 13,263 | within 1e-3 on 62,577 / 62,590; the rest at the teacher's brake / throttle switch (`v > target + 0.4`), where a sub-mm state difference flips it |
| episodes | 87 truncated at 150 steps, 9 crashes (5 wall, 4 slide) | 78 truncated, 18 crashes |

How the LiDAR differences are traced. The batched car is a fraction of a millimetre from the CPU car (float32
physics). Where bins differ, the test scans the CPU map again at the batched env's own pose. On 4,331 car-steps that
agrees, so the difference is the sensor's own sensitivity: a beam grazing a corner or slipping through a gap between
cells flips with a sub-millimetre move. On the other 591, the float64 kernel at that pose agrees with the CPU, so it is
float32 ray marching. With `--lidar f64`, all 4,787 are explained by the pose. Memory scans differ only where a past
scan differed. Progress or reward differs only on steps where the car sat almost exactly between two centre-line
points and the projection picked the other one. The CPU's own `track.project` at the batched pose picks the same
point the batched env did, and the next step's progress makes up the difference.

### Throughput (one core)

Car-steps per second, one car and one 50 ms control step: 200 physics sub-steps, a 1,081-beam scan and the pooling.
Warp's CPU device runs kernels serially on one core. The CPU path is numba + ScanSimulator2D in one process, which is
what each training worker does.

| | 1 car | 64 cars | 1,024 cars | 4,096 cars |
|---|---|---|---|---|
| Warp physics kernel (walls off, all 200 sub-steps) | 27,700 | 100,800 | 107,800 | 103,100 |
| Warp LiDAR + pooling kernels, float32 | 6,100 | 8,100 | 7,800 | 7,600 |
| Warp LiDAR + pooling kernels, float64 | 6,100 | 7,900 | 7,000 | 6,600 |
| Warp physics + LiDAR kernels | 5,000 | 7,500 | 7,300 | 7,100 |
| whole batched env (`bench_env.py`, run18 settings, resets incl.) | | 5,800 | 6,900 | 7,000 |

CPU path for comparison: physics 29,900, LiDAR + pooling 1,520, together 1,450 car-steps/s. One `RaceEnvV2`
process: 1,100 steps/s.

So on one CPU core the batched env is about 6x one env worker, and the LiDAR is the limit. This is not the GPU number
the plan asks for. The Metal prototype ran physics + LiDAR at 0.3M car-steps/s with 1,024 cars. CUDA has not been tried.

## What is not done, and what was not verified

- **CUDA.** Every kernel and test is written for `--device cuda:0`: torch and Warp share memory through
  `wp.from_torch` and launch on torch's current stream. But none of it has run on a GPU, so the speed marks are open
  and a CUDA-only bug is possible.
- **run18's own env is not on main.** run18 (`policies/rl_policy_run18_s0.npz`, the ScanConv encoder,
  `contract.actor_numpy`, dead-end starts `dead_share`, teacher and trap labels, the teacher's fork slowing) lives on
  the local branch `rl-racer/bays-turn-cap` (5c456cd), which is not pushed. This branch starts from main, so the
  batched env ports main's `RaceEnvV2`. That is the core run18 uses: its settings are all main's options, and the
  physics, contract pooling and tracks code are the same on both branches. The env's diff to run18 is additive.
- Not ported: `grip_shield`, `focus_track`, practice and family weights (run18 doesn't use them); dead-end starts and
  teacher / trap labels (not on main).
- Stage 2 test (b): run18's exported policy through evaluate_bank.py's groups on the batched env. It needs the above
  and a scoring loop on the batched env.
- Resets draw from pools of 1,024 precomputed starts per track (`GpuBank(pool_size=...)`), not fresh draws. Same
  distribution, finite sample.
- Episode bookkeeping on resets does one host sync per step (`done.any()`), and parameter sampling is in torch on the
  device. Neither has been profiled on a GPU.
- Memory, estimated not measured: the full bank (1,200 training entries, grids of about 500 x 600 cells) packs to
  about 1.8 GB on the device (float32 distance field + wall mask), plus about 2.9 GB for the float64 distance field
  if `lidar64=True`. Loading 1,200 tracks with their teachers takes CPU time once per run (teacher lines are cached
  on disk by `track_bank/precompute.py`).

## Next steps

1. On a RunPod GPU pod (any CUDA 12 card; an A100 or H100 also shows the float64 LiDAR cost):
   `pip install warp-lang`, then run `test_gpu.py`, `test_env.py` and `bench_env.py` with `--device cuda:0 --cars
   1024,4096,16384`. That gives the Stage 1 speed mark and whether the float64 LiDAR is affordable.
2. Bring run18's env pieces over once `rl-racer/bays-turn-cap` is on main: dead-end starts (a third start pool), the
   teacher's fork slowing in `expert_action`, `near_dead` and trap labels (a trap-mask ray kernel, like `lidar_scan`).
   Then extend `test_env.py` to cover them.
3. Stage 2 (b): a scoring loop on the batched env (fixed starts, nominal physics, jittered repeats, as evaluate_bank.py)
   and run18's policy through it. Compare clean finishes and lap ratios with evaluate_bank.py.
4. Stage 3: a PPO loop on the GPU around SB3's policy object (cleanrl-style rollout buffer on device tensors), with
   behaviour cloning from `expert_action`, then run18's recipe pieces.
