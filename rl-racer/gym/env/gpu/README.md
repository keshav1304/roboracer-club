# GPU gym (NVIDIA Warp; Metal on Apple GPUs)

A batched version of the gym for training on a GPU: the physics and the LiDAR are Warp kernels (CUDA, or Warp's CPU
device), or the same kernels in Metal on an Apple GPU (device `mps`, through PyTorch MPS); everything else is torch
tensor code over all cars. The CPU gym (`../race_env_v2.py`, `../vehicle.py`) stays the reference and the
judge: scoring, pick rules and AutoDRIVE tests do not change. The plan is in
[../../GPU_GYM_PLAN_WARP.md](../../GPU_GYM_PLAN_WARP.md).

Status (2027-01-01): Stage 1 (kernels) and Stage 2 (the batched env, with run18's dead-end starts, the teacher's fork
slowing and the teacher / trap labels) are done and pass both Stage 2 tests against the CPU on Warp's CPU device, on
an M3 Pro: (a) step for step against RaceEnvV2, (b) run18's policy scores as on evaluate_bank.py: 985.3, 977.0 and
977.7 clean per repeat over three batched seeds, against 985.3 (evaluate_bank.py, CPU env seed 7) and 977.3 (the
same with seed 8); lap ratios within 0.3 %.

Update (2027-01-01, afternoon): two GPUs have now run it.
- **CUDA** (the main session, RTX 4070 Ti, code at c536c9b; logs in `train/runs/analysis/gpu_gym/cuda_4070ti/`):
  Stage 1 and `test_env.py --long` pass, run18 scores 981.7 per repeat (in 58 s), the whole env runs at 783,000
  car-steps/s at 16,384 cars. `test_env.py` failed one check (teacher action, 98.9 % within 1e-3, mark 99 %): a
  rounding near-tie in the batched teacher, fixed since, see [the teacher near-tie](#the-teacher-near-tie-cuda-and-mps).
- **Metal** (this Mac's M3 Pro GPU, `--device mps`, new `metal_kernels.py`): every Stage 1 and Stage 2 mark passes
  against the CPU, run18 scores 979.0 / 979.7 / 979.3 per repeat over three seeds (3 min each), and the whole env
  runs at 663,000-681,000 car-steps/s at 16,384 cars with labels (331,000-346,000 at 4,096), about 0.85x the 4070
  Ti at 16,384 and on par at 4,096. See [the Metal results](#results-on-metal-apple-m3-pro-gpu-2027-01-01).

Update (2027-01-01, evening): **Stage 3, PPO on the GPU** (`train/train_gpu.py`, one entry point for every machine:
the Metal env on a Mac, the Warp env on an NVIDIA GPU, else the CPU gym's `train.py`). Pass marks (a) unit checks
against SB3 and the existing tools and (b) a 5M run18-recipe run whose learning curve tracks run18's: **both pass**;
it trains at about 5,500-6,000 steps/s on the M3 Pro (run18's CPU trainer: about 1,450-1,600). (c) the full 30M
run18-recipe run on `mps` (`run25_gpu`, 107 min in all against run18's 273): its final weights score **1011.3**
clean per repeat in the gym against run18's 985.3 (+26.0, McNemar p 3e-5), laps 1.009 x run18's; its weight average
983.7 (a tie, p 0.84). See [Stage 3](#stage-3-ppo-on-the-gpu-traintrain_gpupy-2027-01-01).

## What is here

| file | what it is |
|---|---|
| `metal_kernels.py` | The same four kernels in Metal (Metal Shading Language source, compiled with `torch.mps.compile_shader`), one car / beam / bin per thread, on torch tensors on `mps`: `physics_step` (line by line as `kernels.py`), `lidar_scan` (float32; the beam's float64 table index in float32-pair arithmetic), `pool_scan` (PCG hash + Box-Muller noise), `trap_dirs` (float32). Plus `step_counts` / `delay_counts` (the integer timing) and a compiler self-check. See [the Metal backend](#the-metal-backend-device-mps). |
| `kernels.py` | Warp kernels. `physics_step`: `vehicle.simulate` for one car per thread, both models (twin, empirical), the steering port, slide/spin outputs, the wall check every 40 sub-steps, run as the env runs it (to the observation time, snapshot, then the rest of the control step). `lidar_scan`: `ScanSimulator2D.scan` (f1tenth_gym bdaec14), one beam per thread. `lidar_scan64`: the same in float64. `pool_scan`: the env's LiDAR noise and dropout, then `contract.preprocess_scan` / `preprocess_scan_min` (108 + 108 bins). `trap_dirs`: `race_env_v2.trap_directions` (run17's trap labels), one bin per thread. |
| `sim.py` | Host side. `TrackPack` (all tracks' grids in flat arrays), `BatchPhysics` (numpy bookkeeping, Stage 1 tests), `TorchPhysics` (the same on device tensors, no host copies), `BatchLidar`, and the exact timing (`time_table`). The backend is picked by device (`is_mps`): Warp for `cpu` / `cuda:N`, Metal for `mps` (`MetalTorchPhysics`, `_Timing`: the same interface with float32 bookkeeping and an integer clock; `make_torch_physics` picks one). Warp is optional on `mps`. |
| `gpu_bank.py` | `GpuBank`: the packed track bank. Per track: grids, centre line (padded tensors), the teacher's offsets for shaping, the teacher line and speed plan (with the fork slowing when `TEACHER_FORK_SLOW` is set), start pools (the CPU env's own random, tip and dead-end starts that pass its free check), and the label data (`near_dead` by centre-line index, the traps' cells). `train_entries()`: run18's whole training bank (1,200 entries). Not named `bank.py` because `track_bank/bank.py` is on the same import path. |
| `batch_env.py` | `BatchRaceEnv`: `RaceEnvV2` for many cars, VecEnv style (finished cars reset in the same call). Also `expert_action` (the teacher's pure pursuit, batched), `set_teacher_label` (info `teacher_action`, `near_dead`) and `set_trap_labels` (info `trap_dirs`). |
| `score_bank.py` | Stage 2 test (b): `train/evaluate_bank.py`'s scoring on the batched env (one car per entry and repeat), and the comparison with its rows. `--cpu-control N` also reruns the first N entries of each group through evaluate_bank.py's own `run_one` with the CPU env seeded 8 instead of 7, for scale (`--cpu-procs`; `--rows` reuses saved batched rows). |
| `test_gpu.py` | Stage 1 checks and throughput, writes `results/stage1_<device>.md`. |
| `test_env.py` | Stage 2 test (a): CPU envs and one batched env in lockstep, step for step. |
| `bench_env.py` | Whole-env throughput: batched env against one `RaceEnvV2` process. |
| `test_trainer.py` | Stage 3 pass mark (a): `train/train_gpu.py`'s GAE, reward normalisation and PPO update against SB3's, resuming run18, and (`--smoke mps`) a tiny training run through `export_policy.py`, `evaluate_bank.py`, train.py's loader and `--stop-file` / `--continue`. |
| `compare_curve.py` | Stage 3 pass mark (b): a GPU run's learning curve against run18's train.py log, bin by bin (the mark is in its docstring). |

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

## The Metal backend (device `mps`)

NVIDIA Warp has no Metal backend, so `metal_kernels.py` has the four kernels again in Metal Shading Language, compiled
at first use with `torch.mps.compile_shader` (torch 2.16) and launched on torch's MPS stream, on the torch tensors
themselves: no host copies in a step, one host sync per step as on CUDA (`done.any()`). `--device mps` selects it in
every script; `cpu` and `cuda:N` still run Warp, unchanged (the Warp kernels are not touched, the CPU-device tests
pass with the same numbers as before).

**MPS has no float64.** Not in Metal and not in torch on `mps` (`torch.zeros(..., dtype=torch.float64,
device='mps')` raises). So on `mps` the env's bookkeeping, which is float64 on the other devices, is float32
(`BatchRaceEnv.fdt`, `GpuBank.fdt`), and the float64 LiDAR (`lidar_scan64`, `--lidar f64`, `lidar64=True`) does not
exist. What keeps it matching the CPU:

- **The clock stays exact** (`sim._Timing`, `MetalTorchPhysics`). Every timing decision the CPU makes against its
  float64 clock becomes an integer number of sub-steps, decided exactly as the CPU would:
  - segment ends (`t < t_end - 1e-9`): `metal_kernels.step_counts`, the ceiling of `t_obs / DT` minus the margin in
    float32-pair ("double-float") arithmetic with `fma`. Times passed from outside (the lockstep test replays the
    CPU's float64 step times) come as float32 pairs (`sim.as_pair`, `BatchRaceEnv.times`), so they stay exact too;
  - command arrival (`t >= t_sent + delay`) and the empirical slide trigger: a count per car, set at reset. A delay
    that is a whole number of sub-steps (the nominal 30 and 40 ms are: 120 and 160) is a tie that the CPU's float64
    sums decide differently at different k, so such delays get a table over k (`_Timing.delay_info`, 3.6 MB each).
    Parameter rows given as float64 numpy (the lockstep test) are handled on the host, exactly; rows drawn on the
    device are float32, whose value then is the delay, except that the float32 rounding of a nominal value stands
    for the nominal float64 value (what `sample_params` gives with randomize off, as in scoring);
  - slide time (`T[a] + T[b] > SLIDE_TIME`): a 1,024 x 1,024 table; stall grace: `k > K_GRACE`; stall time: a
    float32 pair; lap times: `info['lap_k0']` and `info['sim_k']` (sub-step counts) with `sim.exact_lap_time` on the
    host. `info['lap_time']` on `mps` is float32 and can be 1 ms off at a half-millisecond tie (worst 0.0010 s, never
    more than 1 ms, in the long test); `score_bank.py` and `test_env.py` use the exact one.
- **The beam index** into the 2,000-entry sine table is float64 on the CPU; the Metal kernel works it out in
  double-float arithmetic (about 48 bits), so it picks the CPU's entry except within about 1e-11 of an entry
  boundary. Ray marching is float32, as in Warp's float32 kernel.
- **Progress** is a compensated (double-float) float32 sum, so the lap check sees what the float64 sum would; the
  centre line's float32 rounding error is kept (`GpuBank.cx_lo`, `cy_lo`) so `project()` measures distances as in
  float64 (without it, one nearest-point flip in 93,025 car-steps was a float32 artefact, not the CPU's).
- **Trap labels** are float32 (Warp: float64 pose and angles), with the ray sample distances as float32 pairs so
  "distance >= the beam's range" is decided as in float64.
- **LiDAR noise** uses a PCG hash and Box-Muller, not Warp's generator: same distributions, other draws.
- The Metal compiler runs without fast math here (checked at the start of `test_gpu.py --device mps`: a Kahan sum
  survives and `isnan` works); the kernels call `metal::precise` functions.

Measured differences that come from float32 alone (the physics is float32 on every device anyway): the LiDAR pose is
computed in float32 on `mps` (float64 then rounded elsewhere), so the lockstep test explains LiDAR differences at the
env's own LiDAR pose (`BatchRaceEnv._lidar_pose`) on `mps`.

### The teacher near-tie (CUDA and `mps`)

The CUDA run failed `test_env.py` on one check: the batched teacher action was within 1e-3 of the CPU's on 98.9 % of
car-steps (the mark is 99 %; Warp's CPU device: 19,719 of 19,723). `mps` showed the same (99.2 % on the quick test).
It is a rounding near-tie, not a logic bug. The teacher looks ahead for its speed target by
`round(0.15 * max(v, 1) / 0.1)` points. Below 1 m/s (every car that starts from rest) that is `0.15 / 0.1`, which is
1.4999999999999998 in float64 and rounds to 1 on the CPU. torch on CUDA divides by a Python scalar as a
multiplication by its reciprocal (`0.15 * 10.0 = 1.5` exactly, rounds half to even: 2), and `mps` works in float32
(also 1.5); so the batched teacher aimed its speed target one point further and its throttle action differed (e.g.
0.6553 vs 0.6633 at standstill). The diagnostic that `test_env.py` now prints (the CPU teacher re-run at the batched
state and line index) showed that on `mps` 77 of the 78 misses were this and the rest the state's sub-mm difference.
Fix (`batch_env.expert_action`): the two quotients every car hits, this one and the lookahead floor `0.25 / 0.1`
(2.5, rounds to 2), take the CPU's own rounding; elsewhere a tie needs an exact x.5 (measure zero). After it: Warp's
CPU device 19,719 / 19,723 (unchanged), `mps` 19,720 / 19,723, all 3 remaining misses explained by the state (the
nearest line point differs by one; the CPU teacher at the batched state gives the batched action). Not re-run on
CUDA (no GPU here): that the reciprocal is the CUDA mechanism is an inference from torch's scalar division, and the
fix covers it either way.

## Install and run

Python 3.12 with the gym's usual environment (torch, `rl-racer/gym/requirements.txt`, f1tenth_gym at bdaec14 as in
`rl-racer/gym/README.md`), plus Warp:

```bash
pip install warp-lang            # tested with 1.12.1 (CPU device only); the Linux wheels include CUDA support
```

On the Mac, Warp is kept out of the training env: `uv pip install --no-deps --target envs/warp-lib warp-lang==1.12.1`,
then `PYTHONPATH=envs/warp-lib` when running these scripts.

From `rl-racer/gym`:

```bash
python env/gpu/test_gpu.py                       # Stage 1: 20 tracks, 600 rollouts, LiDAR, throughput (~30 s)
python env/gpu/test_gpu.py --quick               # 6 tracks, 120 rollouts (~25 s)
python env/gpu/test_gpu.py --no-kahan            # plain float32 pose summation, for comparison
python env/gpu/test_env.py                       # Stage 2 (a): 144 cars x up to 150 steps, run18 settings (~20 s)
python env/gpu/test_env.py --lidar f64           # the same with the float64 LiDAR kernel
python env/gpu/test_env.py --long                # up to 800 steps and 3 laps: laps and lap times (~1 min)
python env/gpu/test_env.py --quick               # 3 tracks (ICRA, a dead-end and a divider-end track), 72 cars (~10 s)
python env/gpu/bench_env.py                      # whole-env throughput (--no-labels: without the labels)
python env/gpu/score_bank.py policies/rl_policy_run18_s0.npz \
    --ref <evaluate_bank.py --out json> --ref-ckpt run18_s0/final.zip --out rows.json   # Stage 2 (b) (~13 min)
python env/gpu/score_bank.py policies/rl_policy_run18_s0.npz --limit 5                # 5 entries per group
python env/gpu/score_bank.py ... --rows rows.json --cpu-control 100000    # the CPU with env seed 8 on all runs (~100 min)
# on an NVIDIA GPU, add --device cuda:0 to any of them; on an Apple GPU, --device mps (no --lidar f64 there)
```

On `mps` Warp is not needed (it is imported if present: `test_env.py` uses Warp's CPU device for its float64 LiDAR
explanations). torch 2.16 with MPS is enough; the Metal source compiles at first use in about a second.

Tracks are built on first use by the repo's own generators (`env/tracks.py`, `track_bank/`) into the gitignored cache
folders. In a second checkout (a git worktree), point the cache variables at the main checkout's caches instead of
rebuilding them: `ENV_V2_TRACK_CACHE` (`env/tracks/generated`), `CONCAVE_TRACK_CACHE`, `HAIRPIN_TRACK_CACHE`,
`HARD_TRACK_CACHE`, `STYLED_TRACK_CACHE`, `SWITCHBACK_TRACK_CACHE` (`track_bank/<family>_tracks_cache`). The tests
set `TEACHER_TURN_CAP=0` and `TEACHER_FORK_SLOW=0.6` (run18's teacher) unless they are set already; `score_bank.py`
leaves the fork slowing off, as when run18 was scored. `test_gpu.py` and `test_env.py` exit with 1 if a mark fails;
`score_bank.py` only reports.

## Results (Warp CPU device, Apple M3 Pro, one core)

### Stage 1: kernels against the CPU

20 tracks (ICRA, practice, generated `gen*`, concave / hairpin, plain and styled walls, some mirrored or reversed),
600 rollouts of 2 s (40 control steps). Half are the teacher at 0.9 to 1.3 x its planned speed with action noise, to
reach the slide limit; half are random smooth actions. All use randomised physics (30 % on the empirical model), the
env's timing faults (command and observation delays, jitter, late steps) and run18's wall margin of 0.045 m. Same
command sequences on both sides. Full tables: `results/stage1_cpu.md` (Kahan) and `results/stage1_cpu_nokahan.md`.
Rerun on 2027-01-01 after merging main (`results/stage1_cpu.md`): the same results, except the mean bins' median
difference, 0.00000 -> 0.00001 cm (main's `preprocess_scan` now sums each bin in float64, the kernel in float32).
`results/stage1_cpu_nokahan.md` is from 2026-12-31.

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
| mean bins, float32 | 0.00001 | 0.00003 | 24.3 | 0.0049 % |
| min bins, float32 | 0.00000 | 0.00003 | 20.0 | 0.0063 % |
| single beams / mean bins / min bins, float64 kernel | 0 | 0.00001 | 0.000 | 0 % |
| mean bins at the Warp poses (end to end, float32) | 0.00001 | 0.00003 | 58.5 | 0.012 % |

Noise 0.02 m and dropout 0.01 give the same bin statistics as the env's own sensor model (mean shift 8.38 cm vs 8.44,
spread 26.8 vs 26.9 cm; the draws differ by design).

Pass marks:

| mark | result |
|---|---|
| twin position within 1 mm after 1 s | **pass**: p95 0.0043 mm, max 0.0095 mm (0.154 mm without Kahan) |
| LiDAR bins within 1 cm median | **pass**: median 0.00001 cm (float32); float64 kernel exact |
| same crash / slide / spin flags on >= 99 % of 2 s rollouts | **pass**: 100 % (600 / 600) |
| >= 20x the CPU's car-steps/s on a GPU | **not measured**: no CUDA device here |

### Stage 2 (a): the batched env step for step against RaceEnvV2

`test_env.py` (2027-01-01, after merging main): 144 cars on 6 tracks (ICRA, a mirrored generated track, a styled
hairpin and a styled concave layout, a seeable dead-end track and a seeable divider-end track), randomize on/off x
timing on/off x twin/empirical x random (with tip starts) / random with dead_share 1.0 / fixed starts. Settings are
run18's: meanmin pooling, memory 5/10/20/40, wall margin 0.045, power rule 8.0, tip share 0.3, dead-end starts 0.15
over 2 to 4 s, time 1.0, crash 300, shaping 2.0, the teacher with `TEACHER_TURN_CAP=0` and `TEACHER_FORK_SLOW=0.6`,
teacher labels (full speed, `--imitate-speed` 1.0) and trap labels on. Each CPU env resets itself; the batched env is
reset to the same track, physics, start and sensor settings. The CPU teacher (0.9 x speed, a little noise) drives,
and both envs take its action. The CPU's step-timing draws are passed to the batched env. LiDAR and speed noise are 0
on both sides; their statistics are checked in Stage 1.

| check | 150-step episodes (19,723 car-steps) | `--long`, up to 800 steps (93,025 car-steps) |
|---|---|---|
| wall / slide / spin / stall / power / crash flags, terminated, truncated | identical on every car-step | identical on every car-step |
| laps; lap times | identical (no laps in 150 steps) | identical; 334 laps, lap times equal to the ms |
| rear-axle position, CPU vs batched | median 0.005 mm, p99 0.21 mm, max 0.32 mm | median 0.017 mm, p99 0.24 mm, max 0.35 mm |
| speed, steering, yaw rate, accelerations, memory poses (obs) | within 1.8e-4 | within 1.8e-4 |
| progress, the step's progress, the rest of the reward | within 1 mm / 1 mm / 2e-3, except 3 steps where the nearest centre-line point flipped, plus the step after each | the same, 20 flips |
| LiDAR bins (obs) | within 2e-4 (2 mm) on 64 %. Every other step traced to a cause (below), 0 unexplained | within 2e-4 on 42 %, 0 unexplained |
| teacher action (`expert_action`, the driver's call) | within 1e-3 on 19,719 / 19,723 | within 1e-3 on 93,006 / 93,025; the rest at the teacher's brake / throttle switch (`v > target + 0.4`), where a sub-mm state difference flips it |
| label `teacher_action` (every step that does not end the episode) | within 1e-3 on 19,575 / 19,579 | within 1e-3 on 92,862 / 92,881 |
| label `near_dead` | identical on 19,579 / 19,579 (true on 1,425) | identical on 92,881 / 92,881 (true on 5,906) |
| label `trap_dirs` (108 bins) | identical on 19,579 / 19,579 (15,605 bins set) | identical on 92,879 / 92,881; the other 2 (one bin each) equal the CPU's own labels at the batched env's pose |
| starts | 53 random, 24 tip, 19 dead-end, 48 fixed | the same |
| dead-end start pool vs `RaceEnvV2._tip_start(targets=_dead_ends)` | 400 draws from the same generator states on the 2 trap tracks: identical pose (0 m, 0 rad), speed share in 0.6-1.0; `has_dead` equals `bool(_dead_ends)` on every track | |
| episodes | 127 truncated at 150 steps, 17 crashes (9 wall, 8 slide) | 118 truncated, 26 crashes (16 wall, 10 slide) |

The batched env's own resets (`reset_cars`, not used by the lockstep test) were checked for the start shares: 6,000
cars on ICRA and the two trap tracks with tip share 0.3 and dead share 0.15 drew 30.0 % tip and 70.0 % random starts
on ICRA; 15.1 / 15.4 % dead-end, 24.2 / 25.5 % tip and 60.7 / 59.1 % random on the trap tracks (expected 15, 25.5 and
59.5 %).

With `--lidar f64` the 150-step test also passes: LiDAR bins within 2e-4 on 12,816 car-steps, all other 6,907 explained
by the pose, labels as above. The fork slowing is live in the test: on the two trap tracks it lengthens the teacher's
planned lap from 9.28 to 10.07 s and from 13.64 to 14.34 s (speed cuts of up to 2.2 and 2.4 m/s).

Changes to the test on 2027-01-01, said plainly: (1) the reward is now checked as its progress term (held, like
progress, to 1 mm of the step's progress) and the rest (2e-3). Before, the whole reward was held to 2e-3; the
progress term is 10 per m, so that asked for each step's progress to match to 0.2 mm, less than the worst position
difference (0.3 mm). The 144-car test hit it once: an ICRA step with 2.2166 m of progress on the CPU and 2.2168 m on
the batched env (0.23 mm apart), everything else in tolerance. (2) More cars, the trap tracks and the labels.

Seen while checking that step, not changed (the CPU env is the reference): RaceEnvV2's windowed projection can jump
the nearest centre-line point forward in a tight corner. On ICRA, at 1.9 m/s, one 50 ms step gave 2.2 m of progress
(22 reward); the 150-step test had 72 steps with more than 1 m of progress in 19,723 car-steps (at up to 8 m/s the
car moves at most 0.4 m per step). Both envs agree on every one of them. Progress sums the changes of s, so the total
over a lap is right and the extra comes back as smaller steps after, but the per-step reward has spikes there.

How the LiDAR differences are traced. The batched car is a fraction of a millimetre from the CPU car (float32
physics). Where bins differ, the test scans the CPU map again at the batched env's own pose. On 6,143 of the 150-step
test's car-steps that agrees, so the difference is the sensor's own sensitivity: a beam grazing a corner or slipping
through a gap between cells flips with a sub-millimetre move. On the other 974, the float64 kernel at that pose agrees
with the CPU, so it is float32 ray marching. Memory scans differ only where a past scan differed. Progress differs only
on steps where the car sat almost exactly between two centre-line points and the projection picked the other one. The
CPU's own `track.project` at the batched pose picks the same point the batched env did, and the next step's progress
makes up the difference. Trap labels are traced the same way (the CPU's `trap_directions` at the batched pose).

### Stage 2 (b): run18 scored on the batched env against evaluate_bank.py

`score_bank.py` drives `policies/rl_policy_run18_s0.npz` (the export of `run18_s0/final.zip`) exactly as
`evaluate_bank.py --jitter 3` does on run18's groups (1,080 entries x 3 jittered repeats = 3,240 runs of 3 laps: fixed
start, nominal twin physics, the env's default settings, the start jitter and the observation noise from the same
generators), one car per run, 360 cars at a time. The reference is evaluate_bank.py's rows for `run18_s0/final.zip`
(`train/runs/logs/run21/run18_rows.json`, the numbers in `run18.md`'s table). What differs by design: the env's own
random draws (step jitter and LiDAR noise: the batched env's generators, not the CPU env's seed-7 stream) and the
policy in float32 torch (as the SB3 checkpoint was; 1.8e-6 from `contract.actor_numpy`). So the test is run18's
totals, not single runs. The batched env was run with three seeds (about 13.5 min each on one core). For scale,
`--cpu-control` ran evaluate_bank.py's own `run_one` on all 3,240 runs again with the CPU env seeded 8 instead of 7
(nothing else changed; 98 min on one core).

Clean finishes per jittered repeat (mean of 3), and the mean flying lap / teacher lap over the clean runs:

| group (entries) | evaluate_bank.py (CPU seed 7) | CPU seed 8 | batched, seed 0 | batched, seed 1 | batched, seed 2 |
|---|---|---|---|---|---|
| validation (520) | [509, 508, 506] 507.7 | [500, 504, 504] 502.7 | [511, 505, 506] 507.3 | [503, 504, 504] 503.7 | [501, 506, 503] 503.3 |
| hard (40) | [31, 33, 32] 32.0 | [32, 32, 32] 32.0 | [33, 33, 30] 32.0 | [33, 33, 32] 32.7 | [33, 32, 34] 33.0 |
| dead ends (160) | [124, 130, 124] 126.0 | [124, 128, 125] 125.7 | [126, 123, 129] 126.0 | [118, 121, 123] 120.7 | [125, 126, 130] 127.0 |
| dead ends, seeable (160) | [136, 130, 136] 134.0 | [134, 134, 133] 133.7 | [139, 136, 130] 135.0 | [140, 134, 134] 136.0 | [132, 132, 133] 132.3 |
| divider ends (100) | [90, 92, 93] 91.7 | [91, 89, 89] 89.7 | [90, 91, 92] 91.0 | [92, 94, 90] 92.0 | [91, 92, 88] 90.3 |
| divider ends, seeable (100) | [92, 95, 95] 94.0 | [94, 94, 93] 93.7 | [93, 93, 96] 94.0 | [90, 94, 92] 92.0 | [90, 92, 93] 91.7 |
| **total (1,080)** | [982, 988, 986] **985.3** | [975, 981, 976] **977.3** | [992, 981, 983] **985.3** | [976, 980, 975] **977.0** | [972, 980, 981] **977.7** |
| lap / teacher, validation | 1.2666 | 1.2665 | 1.2664 | 1.2666 | 1.2670 |
| lap / teacher per group, / CPU seed 7's | | 0.9994 to 1.0008 | 0.9994 to 1.0015 | 0.9983 to 1.0030 | 0.9996 to 1.0011 |
| not clean: wall / slide | 149 / 135 | 155 / 153 | | 147 / 162 | 146 / 161 |
| runs clean on one side only, against CPU seed 7 (of 3,240) | | 190 | 174 | 203 | 199 |

(Seed 0's rows were not saved, only its summary; its crash kinds are not known.) Other pairs, runs clean on one side
only: batched seed 1 vs seed 2 190, batched seed 1 / seed 2 vs CPU seed 8 203 / 211. The teacher's planned lap (the
ratio's denominator) is identical on every entry. On the 2,725 runs clean in all four saved runs, the mean flying
lap is 12.6237 / 12.6233 s (batched seeds 1, 2) and 12.6239 / 12.6225 s (CPU seeds 7, 8).

Against the plan's marks (clean finishes within the repeat spread, lap ratios within 1 %): **pass**, judged against
the CPU's own spread. Lap ratios: every group within 0.3 % of evaluate_bank.py's, flying laps on runs both
finished within 0.05 % per group. Clean finishes: the three batched seeds total 985.3, 977.0 and 977.7 per repeat; the CPU env with
seed 7 gives 985.3 and with seed 8 977.3. Against seed 7's three repeats alone (982-988), batched seeds 1 and 2 fall
8 short, but so does the CPU itself with another seed: CPU seed 8 is outside seed 7's range on validation and
divider ends, as batched seeds 1 and 2 are on validation (and seed 1 on dead ends). Slides too: 135 on CPU seed 7
against 153 on seed 8 and 162 / 161 on batched seeds 1 and 2. The batched env differs from the CPU run by as many
runs (174-211) as two CPU seeds (190) or two batched seeds (190) differ from each other. So every difference seen is
of the size of the env's own noise.

This also says something about the gym score itself: **run18's 985.3 per repeat is one noise draw of the CPU env**
(seed 7, fixed in evaluate_bank.py). The same policy, entries and jitter with env seed 8 score 977.3: a difference
of 8 per repeat between two scorings can come from the env's step jitter and LiDAR noise alone, on top of the spread
between the three jittered repeats.

### Throughput (one core)

Car-steps per second, one car and one 50 ms control step: 200 physics sub-steps, a 1,081-beam scan and the pooling.
Warp's CPU device runs kernels serially on one core. The CPU path is numba + ScanSimulator2D in one process, which is
what each training worker does. Measured 2027-01-01 after merging main (`test_gpu.py`, 20 tracks; `bench_env.py`, 10
tracks), the AutoDRIVE simulator not running.

| | 1 car | 64 cars | 1,024 cars | 4,096 cars |
|---|---|---|---|---|
| Warp physics kernel (walls off, all 200 sub-steps) | 30,100 | 104,500 | 106,600 | 106,700 |
| Warp LiDAR + pooling kernels, float32 | 5,000 | 8,200 | 7,700 | 7,600 |
| Warp LiDAR + pooling kernels, float64 | 5,000 | 7,400 | 7,300 | 7,700 |
| Warp physics + LiDAR kernels | 4,300 | 7,600 | 7,200 | 7,100 |
| whole batched env, run18 settings with teacher and trap labels, resets incl. | | 5,600 | 6,500 | 6,600 |
| the same without the labels | | 5,500 | 6,800 | 7,000 |

CPU path for comparison: physics 33,600, LiDAR + pooling 7,400, together 6,000 car-steps/s. One `RaceEnvV2`
process (`bench_env.py`, same tracks and driver): 2,600 steps/s with the labels, 3,450 without.

Main's `contract.preprocess_scan` now bins with `np.add.reduceat` (run17), about 5x faster than the loop it had on
2026-12-31 (CPU LiDAR + pooling 1,520 -> 7,400 car-steps/s; one RaceEnvV2 process 1,100 -> 3,450 steps/s). So on one
core the batched env is now only about 2.5x one env process (it was 6x), and the Warp LiDAR kernel on Warp's serial
CPU device is about as fast as the CPU path. That says nothing about a GPU, where the 1,081 beams per car run in
parallel: on the M3 Pro's GPU (Metal) physics + LiDAR run at 0.44M car-steps/s with 1,024 cars and 1.8M with 16,384,
on an RTX 4070 Ti (CUDA) 5.9M with 16,384 (below and in the status above).

## Results on Metal (Apple M3 Pro GPU, 2027-01-01)

`--device mps`, torch 2.16.0, the Metal kernels. Accuracy runs were taken while run24 trained on the same Mac (they
do not depend on speed); logs and rows in `train/runs/analysis/gpu_gym/metal/` (gitignored).

**Stage 1** (`test_gpu.py --device mps`, the same 20 tracks and 600 rollouts as on Warp; `results/stage1_mps.md`):
all marks pass, with Warp's numbers to the rounding. Twin position after 1 s: p95 0.0043 mm, max 0.0095 mm; empirical
after 2 s: p95 0.093 mm, max 0.147 mm. First crash the same on 600 / 600 rollouts, clock identical on all. LiDAR at
the CPU's poses (3,804 scans): single beams median 0.00000 cm, over 1 cm on 0.0069 % (Warp float32: 0.0070 %); mean
bins median 0.00001 cm, over 1 cm on 0.0049 %; end to end at the Metal poses 0.012 %. Noise 0.02 m and dropout 0.01:
mean bins shift 8.40 cm (CPU 8.44), spread 26.89 cm (CPU 26.94). No float64 LiDAR rows (no float64 on Metal).

**Stage 2 (a)** (`test_env.py --device mps`, the same 144 cars and settings as on Warp):

| check | 150-step episodes (19,723 car-steps) | `--long` (93,025 car-steps) |
|---|---|---|
| wall / slide / spin / stall / power / crash flags, terminated, truncated | identical on every car-step | identical on every car-step |
| laps; lap times | identical (no laps) | identical; 334 laps, equal to the ms from the sub-step counts (the device's float32 `lap_time`: worst 1 ms, never more) |
| rear-axle position, CPU vs batched | median 0.005 mm, p99 0.21 mm, max 0.32 mm | median 0.017 mm, p99 0.24 mm, max 0.34 mm |
| speed, steering, yaw rate, accelerations, memory poses (obs) | within 1.8e-4 | within 1.8e-4 |
| progress, the step's progress, the rest of the reward | in tolerance except 2 nearest-point flips (+ the step after each), all the CPU's own at the batched pose | the same, 18 flips |
| LiDAR bins | within 2e-4 on 12,599; 6,185 explained by the pose, 939 by float32 ray marching, 0 unexplained | within 2e-4 on 38,925; 49,239 by the pose, 4,861 by ray marching, 0 unexplained |
| teacher action | within 1e-3 on 19,720 / 19,723 (the rest: the state, nearest line point one apart) | 93,005 / 93,025 |
| labels: `teacher_action`, `near_dead`, `trap_dirs` | 19,576 / 19,579; identical 19,579; identical 19,579 (15,605 bins set) | 92,861 / 92,881; identical; 92,879 identical, the other 2 (one bin each) equal the CPU's labels at the batched pose |
| result | **PASS** | **PASS** |

Tolerances are the Warp test's, unchanged. Two things in the test changed for `mps`, said plainly: (1) it resets the
physics from the CPU's float64 parameter rows and start as numpy (exact on every device), and replays the CPU's step
times as float32 pairs (`genv.times`); (2) a LiDAR difference is traced at the env's own LiDAR pose
(`BatchRaceEnv._lidar_pose`), because on `mps` that pose is computed in float32; before that change the quick test had
4 of 10,355 car-steps "unexplained" that were this rounding (one float32 ulp of the pose). And one change in the env:
the centre line's float32 rounding error in `project()` (before it, the long test had one nearest-point flip that
the CPU's float64 projection at the same pose did not make: 3 cm of progress on one step, paid back the next).

**Stage 2 (b)** (`score_bank.py --device mps`, run18, the same 3,240 runs; 3 min per seed with run24 training
alongside, against 13.5 min on Warp's CPU device and 98 min for evaluate_bank.py in one process). Clean per repeat:

| group (entries) | evaluate_bank.py (CPU seed 7) | CPU seed 8 | Metal seed 0 | Metal seed 1 | Metal seed 2 |
|---|---|---|---|---|---|
| validation (520) | 507.7 | 502.7 | 505.7 | 507.3 | 507.0 |
| hard (40) | 32.0 | 32.0 | 30.7 | 31.7 | 31.3 |
| dead ends (160) | 126.0 | 125.7 | 124.7 | 122.7 | 124.3 |
| dead ends, seeable (160) | 134.0 | 133.7 | 134.0 | 132.7 | 132.3 |
| divider ends (100) | 91.7 | 89.7 | 91.0 | 90.3 | 90.0 |
| divider ends, seeable (100) | 94.0 | 93.7 | 93.0 | 95.0 | 94.3 |
| **total (1,080)** | [982, 988, 986] **985.3** | [975, 981, 976] **977.3** | [985, 977, 975] **979.0** | [982, 980, 977] **979.7** | [980, 980, 978] **979.3** |
| not clean: wall / slide | 149 / 135 | 155 / 153 | 150 / 153 | 153 / 148 | 146 / 156 |
| runs clean on one side only, vs CPU seed 7 (of 3,240); McNemar p | | 190; p 0.10 | 187; p 0.19 | 177; p 0.23 | 160; p 0.18 |
| the same vs CPU seed 8 | | | 193; p 0.77 | 183; p 0.66 | 174; p 0.71 |

Lap / teacher ratio per group within 0.2 % of evaluate_bank.py's (0.9979 to 1.0015), flying laps on runs both
finished within 0.05 %. Judged against the CPU's own seed-to-seed noise (`train/runs/analysis/noise/`: sd of a
difference about 5 per repeat): **pass**. The three Metal seeds sit 5.7 to 6.3 below seed 7's 985.3 (p 0.18 to 0.23)
and 1.7 to 2.3 above seed 8's 977.3 (p 0.66 to 0.77); seed 7 vs seed 8 of the CPU env itself differ by 8.0 (p 0.10).
All three are close to run18's mean over noise draws (about 979, `noise/`). CUDA (4070 Ti) gave 981.7; Metal seed 0
vs CUDA: 190 runs on one side only, p 0.61.

### Throughput on Metal (measured 17:01-17:03 IST, the Mac idle)

Taken after run24 ended (no training, no AutoDRIVE; load 3.8). Car-steps per second as in the Warp table above
(`test_gpu.py --device mps` on 20 tracks, `bench_env.py --device mps` on 10 tracks with run18's settings and resets).
The whole-env runs are short (a few seconds each), so it was run twice; both runs are given, and they differ by up
to 40 % at 1,024 cars.

| | 1 car | 64 cars | 1,024 cars | 4,096 cars | 16,384 cars |
|---|---|---|---|---|---|
| Metal physics kernel (walls off, all 200 sub-steps) | 3,000 | 104,500 | 544,300 | 2,154,600 | 4,780,900 |
| Metal physics, whole step (timing counts, slide table and torch incl.) | 300 | 16,000 | 182,200 | 627,200 | 1,418,900 |
| Metal LiDAR + pooling kernels (float32) | 43,300 | 1,262,200 | 2,406,700 | 2,719,300 | 2,865,200 |
| Metal physics + LiDAR kernels | 2,800 | 96,500 | 443,900 | 1,202,100 | 1,791,500 |
| whole batched env, run18 settings with teacher and trap labels, resets incl. (two runs) | | | 74,700 / 105,500 | 331,200 / 345,500 | 663,200 / 680,800 |
| the same without the labels (two runs) | | | 107,600 / 99,700 | 339,800 / 357,300 | 805,300 / 749,800 |

Side by side (car-steps/s):

| | Metal, M3 Pro GPU | CUDA, RTX 4070 Ti (c536c9b) | Warp CPU device, one core | CPU gym |
|---|---|---|---|---|
| physics + LiDAR kernels | 1.79M at 16,384 (276x the CPU path per core) | 5.9M at 16,384 | 7,100 at 4,096 | 6,000-6,500 per core (numba + ScanSimulator2D) |
| whole env with labels, 1,024 / 4,096 / 16,384 cars | 75-106k / 331-346k / 663-681k | 70.8k / 283k / 783k | 6,500 / 6,600 at 1,024 / 4,096 | one RaceEnvV2 process 2,500-2,600 |
| without labels | 100-108k / 340-357k / 750-805k | 81k / 326k / 1.15M | 6,800 / 7,000 | 3,450-3,570 |

For scale: training on this Mac (12 CPU workers, run24b) runs at about 1,560 steps/s with the learner, so the env
alone would no longer be the bottleneck of a GPU trainer on `mps`. What Stage 3 gets in practice depends on the PPO
update, which shares the same GPU.

Where the time goes at 16,384 cars (per step, with a sync around each part, so about 25 % slower than the table:
`profile_16384.log` in the analysis folder): LiDAR scan and pooling 8.7 ms (the trap labels 1.3 ms of it), physics
step 6.9 ms, resets 4.6 ms, teacher action 3.0 ms, scan memory 3.0 ms, `project` 1.2 ms, command 0.8 ms. The physics
kernel itself is 3.4 ms of the 6.9 (the rest: the sub-step counts, the slide table lookups and the torch around
them). Moving the nearest-point searches (`project`, the teacher's) into a Metal kernel (`metal_kernels.nearest`)
took them from 13.6 and 14.8 ms to the above.

**Memory on `mps`** (torch's `current_allocated_memory` / `driver_allocated_memory`): the 10-track bench bank 0.02 GB;
with the env at 1,024 / 4,096 / 16,384 cars 0.07 / 0.14 / 0.43 GB allocated, about 1.1 GB held by the MPS driver in
all cases (its pools, the compiled kernels and the timing tables: `time_table` and the two tie tables are 3.6M entries
each, the slide table 1M). A 16,384-car env therefore needs about 0.4 GB plus the bank; run18's 1,200-entry bank is
still only estimated (below), and on this 18 GB Mac it shares memory with everything else.

## What is not done, and what was not verified

- **CUDA** ran once (RTX 4070 Ti, c536c9b, by the main session; see the status above). The teacher near-tie fix and the
  Metal changes since then have not run on CUDA; the Warp CPU device passes with the same numbers as before.
- **Metal (`mps`)**: no float64 anywhere, so no float64 LiDAR and no `score_bank.py --f64`. Delays drawn on the
  device that happen to be exact float32 multiples of 0.25 ms (other than the nominal ones) are taken as one fixed
  count, where the CPU's float64 sums would vary it with k (a float32 draw hits one with probability about 1e-7).
  `info['lap_time']` can be 1 ms off at half-millisecond ties (use `lap_k0` / `sim_k`, as the scripts do). The
  whole env's torch bookkeeping, not the kernels, sets the speed on `mps` (see the throughput profile).
- **Stage 3 (PPO on the GPU)**: see its section for what was and was not verified.
- Not ported (run18 doesn't use them): `grip_shield`, `focus_track`, practice and family weights, and
  `SPEED_RULE_TRAIN` (main's optional straight-line speed rule inside the env, 2026-12-31; run22 used it).
- Resets draw from pools of 1,024 precomputed starts per track (`GpuBank(pool_size=...)`), not fresh draws. Same
  distribution, finite sample. The pool draws are checked against the CPU's own code draw for draw, the pools'
  statistics are not.
- Labels are computed for every car every step (the CPU env skips them on the step that ends an episode); a trainer
  must mask them with `~info['done']`, as train.py's callbacks skip `dones`.
- Episode bookkeeping on resets does one host sync per step (`done.any()`), and parameter sampling is in torch on the
  device. Neither has been profiled on a GPU. `score_bank.py` keeps driving cars that have finished (it only stops
  reading them), and draws the observation noise per car on the host, as evaluate_bank.py does.
- Memory of run18's full bank, estimated not measured (the env's own memory on `mps` is measured, above): run18's training bank (`gpu_bank.train_entries()`, 1,200 entries, grids of about
  500 x 600 cells) packs to about 1.8 GB on the device (float32 distance field + wall mask), about 0.35 GB more for
  the trap mask, plus about 2.9 GB for the float64 distance field if `lidar64=True`. Loading 1,200 tracks with their
  teachers and traps takes CPU time once per run (teacher lines are cached on disk by `track_bank/precompute.py`; the
  traps and the fork-slowing caps are not).

## Stage 3: PPO on the GPU (`train/train_gpu.py`, 2027-01-01)

### What it is

`train/train_gpu.py` is train.py's recipe around `BatchRaceEnv`: the rollout buffer, GAE and the PPO update on the
device, the SB3 model object kept only for the policy, its Adam optimizer and the counters, so every checkpoint is an
SB3 zip as before. Every train.py flag means the same; `--recipe run18` / `--recipe finetune` fill in run18's flags
(train/notes/run18.md) or a run24b-style fine-tune (1e-5 constant, 10M, thr_rate 0.5 / steer_rate 1.0, seed 3; needs
`--resume`). Pieces, each as train.py does it and in the order its callbacks run within an update: behaviour cloning
(1.2M teacher steps at 0.85 speed with 0.15 action noise, 30 epochs, then log_std -1), the shaping schedule, the
learning-rate schedules (`--lr-hold` / `--lr-end` as `LRHold`, counted from where the run starts, also on `--resume`),
`Imitate` (weight 1.0 near dead ends, steering and throttle) and `TrapAux` (BCE, pos_weight 5) on the last rollout's
labelled steps (masked by `~done`) with PPO's optimizer, the std floor (0.11, clamp after every update), EMA (0.995 per
update, from the loaded weights on `--resume`), SB3 PPO's update (clip 0.2, 10 epochs, minibatch 4,096, target_kl
0.03 with SB3's early stop, no entropy bonus, vf_coef 0.5, max_grad_norm 0.5, advantages normalised per minibatch),
SB3's bootstrap on truncation (reward + 0.995 V(terminal obs) for cars cut off by the 150-step or 3-lap limit),
reward normalisation (VecNormalize on rewards only, on the device; saved as SB3's own `vecnormalize.pkl`, and loaded
from the resumed run's), checkpoints (`ckpt_*`, `ema_*` every 5M, `best_icra`, `bc`, `final`, `ema_final`,
`cfg.json`), the ICRA evaluation every 1M on the CPU env, `--stop-at`, `--stop-file` (saves `interrupted.zip` plus
`trainer_state.json`; `--continue <run folder>` carries on with the same schedules). TF32 is off on CUDA. Logs: SB3's
console tables, `<run>/log/progress.csv` and TensorBoard (`<run>/log`).

**Design choice, batch: 512 cars x 48 steps = 24,576 samples per update**, run18's 12 workers x 2,048. Keeping the
update's size keeps everything that is counted per update the same per step: 1,221 updates in 30M, EMA 0.995 per
update (about the last 5M steps), 60 minibatches per update, the KL limit, the schedules. What changes is the horizon
per car: 48 steps (2.4 s) instead of 2,048 (102 s), so GAE bootstraps from the value at the cut more often
(lambda 0.95 x gamma 0.995 weighs about the next 20 steps). 512 rather than 1,024 cars x 24 steps for the longer
horizon; on `mps` the rollout is 0.6 s of the 4.1 s an update takes, so more cars would buy little (below). Tracks:
one env over the whole 1,200-entry bank (each reset picks any entry; train.py's workers pick from their own 100, the
same distribution overall). `--cars` and `--car-steps` change it.

**Fallback by device** (`--device auto`, the default; it prints the path it took):

| machine | path |
|---|---|
| torch sees MPS (Apple GPU) | the Metal env + PPO on `mps`. Warp not needed (checked: the training env `envs/rl` has no Warp) |
| torch sees CUDA and `import warp` works | the Warp env + PPO on `cuda:0`, TF32 off |
| CUDA but no Warp | `train.py` (the CPU gym, 12 workers by default), network on `cuda` |
| neither | `train.py`, network on `cpu` |

`--device mps`, `cuda[:N]` force the GPU path (and stop with a message if it is not there); `--device cpu` forces
train.py. The hand-over passes every shared flag explicitly (a `--recipe` expanded), so train.py runs the same recipe.
CUDA has not been run with the trainer (no NVIDIA GPU here).

**Pause rule of this Mac:** between updates (and before the bank load and PPO start) the trainer checks for a process
running the AutoDRIVE test script (`--pause-for`, a regex on `pgrep -f`; default: `bash ... run_autodrive.sh`) and
waits while one runs, with no GPU work. It ignores its own parent processes, whose command lines may mention the name.

### Pass mark (a): unit checks (`env/gpu/test_trainer.py`, all pass)

| check | result |
|---|---|
| GAE and returns vs SB3's `RolloutBuffer.compute_returns_and_advantage` (64 x 16 random steps, episode starts, last dones) | identical (max diff 0) |
| reward normalisation vs SB3's `VecNormalize` (500 steps x 8 cars, float64 and float32) | max relative diff 4.8e-7; our `vecnormalize.pkl` loads in `VecNormalize.load` and back, exact |
| one PPO update vs SB3's `PPO.train` (run18's network, 1,024 samples, 10 epochs, one minibatch each so shuffling cannot matter) | weights moved up to 2.7e-3, ours vs SB3 max diff 4.2e-7; approx_kl 0.0011 both |
| `--resume run18_s0/final.zip` on `mps` | weights and Adam state identical to `PPO.load`, 30,007,296 steps carried; actions on 1,600 observations (1,344 from the batched env) vs `policies/rl_policy_run18_s0.npz`: max diff 1.7e-6; reward statistics equal to run18's `vecnormalize.pkl` |
| smoke run on `mps` (32 tracks, 128 cars, 3 updates, run18 recipe) | writes `final`, `ema_final`, `bc`, `best_icra`, `ckpt_*`, `ema_*`, `vecnormalize.pkl`, `cfg.json`, `icra_eval.jsonl` |
| its checkpoints in the existing tools | `export_policy.py` exports `ema_final.zip` (its own check: numpy actor matches SB3); `evaluate_bank.py` drives `final.zip` and the `.npz`; train.py's `PPO.load` with a CPU VecEnv and `VecNormalize.load` take it (n_steps 2,048, batch 4,096 stored, so a CPU `--resume` trains as run18 did) |
| `--stop-file`, then `--continue` | exit 3 with `interrupted.zip` + state, then carried on to the target step count |

### Pass mark (b): a 5M run18-recipe run on `mps` against run18 (pass)

`run25_gpu_short`: `--recipe run18 --stop-at 5000000` (run18's 30M schedules, stopped at 5M; 2027-01-01 17:30-17:59,
nothing else running). Reference: run18's own train.py log (`train/runs/logs/run18/run18_s0.log`). Its trial B
(`run18b_s0`, the same recipe and seed) is not a second reference: CPU training with a seed is deterministic, and its
log equals run18's value for value up to 10M. The mark (`compare_curve.py`, fixed before the run logged its first
update): in every 0.5M bin from 1M to 5M, ep_rew_mean within max(15, 10 %) of run18's, or inside run18's range over
the neighbouring bins widened by that margin; ep_len_mean likewise with 10 %. **Pass on every bin**, and every bin is
also within the margin of run18's same bin:

| steps | ep_rew_mean run18 / GPU | ep_len_mean run18 / GPU | std run18 / GPU | imitation mse near dead ends | trap head recall | approx_kl |
|---|---|---|---|---|---|---|
| 0.5-1.0M | -154.7 / -139.8 | 79.1 / 82.8 | 0.266 / 0.257 | 0.199 / 0.210 | 0.61 / 0.59 | 0.022 / 0.023 |
| 1.0-1.5M | -97.5 / -103.5 | 95.3 / 94.4 | 0.222 / 0.212 | 0.179 / 0.188 | 0.73 / 0.71 | 0.026 / 0.027 |
| 2.0-2.5M | -17.9 / -18.1 | 116.9 / 116.3 | 0.155 / 0.144 | 0.164 / 0.160 | 0.77 / 0.78 | 0.036 / 0.038 |
| 3.0-3.5M | 10.7 / 16.5 | 121.2 / 123.4 | 0.123 / 0.118 | 0.146 / 0.151 | 0.80 / 0.80 | 0.043 / 0.042 |
| 4.0-4.5M | 19.7 / 15.6 | 123.2 / 121.6 | 0.115 / 0.110 | 0.138 / 0.142 | 0.82 / 0.81 | 0.044 / 0.043 |
| 4.5-5.0M | 24.3 / 20.5 | 124.0 / 122.5 | 0.111 / 0.110 | 0.130 / 0.138 | 0.83 / 0.82 | 0.042 / 0.043 |

(Full table: `train/runs/analysis/gpu_gym/stage3/b_curve.txt`.) Behaviour cloning ended as run18's did: action mse
0.0302 (run18 0.0296), value loss 0.567 (0.577), 0.172 episode ends per second of the teacher's driving (0.175).
The GPU run's explained variance runs a little higher (0.40-0.42 against 0.37-0.40 from 2M), the std about 0.005
lower until the floor. Two things differ: SB3's ep_rew_mean is over the last 100 episodes, ours over each rollout's
(about 300 episodes); and the ICRA evaluation (one deterministic 3-lap drive per model, noisy: run18 itself crashed on
the twin model at 17 of its 20 evaluations from 5M to 24M) finished 3 laps on the empirical model at 3M and 5M and
none on the twin model by 5M, where run18 finished both at 1M and 2M and the empirical model at 3M and 4M. Not judged.

**Real training speed** (env + PPO on the one GPU, 2027-01-01 17:45-17:59, nothing else running): **about 6,000
steps/s** (6,056 over the last update of the 5M run, counting BC's 12 min and the 16 min of setup out), against
about 1,450-1,600 for run18's CPU trainer. Per update: rollout 0.60 s (24,576 car-steps with the policy, about 41k
car-steps/s), PPO update 3.0 s (60 minibatches of 4,096, about 50 ms each), imitation and trap head about 0.45 s. So on
`mps` the learner sets the pace, not the env. Startup: 62 s to load the 1,200 tracks (10 processes), 147 s to pack the
bank and draw its start pools, then behaviour cloning 12 min (17 s of driving, 11.7 min of its 30 epochs, batch 512).
Memory: 1.7 GB resident for the trainer process on this 18 GB Mac.

### Pass mark (c): run25_gpu, run18's recipe for 30M on `mps` (2027-01-01 17:59-19:52)

`--recipe run18`, seed 0, nothing else running. 16 min of setup and behaviour cloning, then 30M steps in 90.9 min
(5,500 steps/s over the run, 5,500-6,200 as it went): 107 min in all, against run18's 273 min on the CPU trainer. Its
first 5M are the b run's to the last digit (the same ICRA evaluations and logs: on `mps` a seeded run repeats). The
curve stays with run18's to 30M (`compare_curve.py --upto 30100000 --bin 2500000`: every bin within the mark;
`train/runs/analysis/gpu_gym/stage3/c_curve.txt`): ep_rew_mean 99.5 / 103.0 (run18 / GPU) at 27.5-30M, ep_len_mean
138.1 / 138.6, std 0.114 / 0.112. ICRA at 30M: both models 3 laps, flying 12.70 / 12.65 s (run18 at 30M: twin crashed
after 2 laps, empirical 12.80 s).

Gym score, `train/runs/analysis/speed_floor/sweep.py run <name> off --jitter 3 --procs 11` (evaluate_bank.py's
drives, repeat j the same drive as run18's rows), paired with `noise/paired.py` (exact McNemar on the runs clean in
one and not the other; gym noise sd of a difference about 5, so |diff| < 10 is a tie):

| | validation (520) | hard (40) | dead ends, seeable (160) | divider ends, seeable (100) | total (1,080) | laps vs run18 | vs run18 | p |
|---|---|---|---|---|---|---|---|---|
| run18 (`run18_s0/final.zip`, CPU trainer) | 507.7 | 32.0 | 134.0 | 94.0 | 985.3 | 1 | | |
| **run25_gpu final** | **509.7** | **34.0** | **147.3** | **94.3** | **1011.3** | 1.009 | **+26.0** (210 vs 132 runs) | **3e-5** |
| run25_gpu ema_final | 499.7 | 34.0 | 137.0 | 93.7 | 983.7 | 1.024 | -1.7 (202 vs 207) | 0.84 |

Crashes of final: 143 slides, 63 walls (of 3,240 drives); ema_final 214 / 75. For scale (rule off): run21b 992.3
(final vs it +19.0, p 0.002), run24b's weight average 1008.0 (+3.3, p 0.60). **Pass:** the GPU-trained run18 recipe is
at least as good as run18 in the gym: its final weights better beyond noise, its average a tie. Said plainly: this
compares two policies, one training seed each; how much of the +26 is the recipe on the GPU rather than this seed is
not known (run18's own weight average was behind its final weights too, 957). Laps are 0.9 % slower than run18's
(final) and 2.4 % (average); neither was tested in AutoDRIVE.

## Next steps

1. run25_gpu final in AutoDRIVE (the judge), and a run24b-style fine-tune on the GPU (`--recipe finetune --resume
   ...`), from run18 or from run25_gpu. A second GPU seed would say how much of run25_gpu's +26 is the seed.
2. Faster on `mps`: the PPO update is 74 % of an update's time (about 50 ms per 4,096 minibatch for the conv encoder);
   behaviour cloning is 12 minutes of small (512) minibatches.
3. On the next CUDA run, re-run `test_env.py` (the teacher near-tie fix) and the trainer's `test_trainer.py --smoke cuda:0`.
