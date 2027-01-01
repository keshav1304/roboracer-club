# GPU gym (NVIDIA Warp)

A batched version of the gym for training on a GPU: the physics and the LiDAR are Warp kernels, everything else is
torch tensor code over all cars. The CPU gym (`../race_env_v2.py`, `../vehicle.py`) stays the reference and the
judge: scoring, pick rules and AutoDRIVE tests do not change. The plan is in
[../../GPU_GYM_PLAN_WARP.md](../../GPU_GYM_PLAN_WARP.md).

Status (2027-01-01): Stage 1 (kernels) and Stage 2 (the batched env, with run18's dead-end starts, the teacher's fork
slowing and the teacher / trap labels) are done and pass both Stage 2 tests against the CPU on Warp's CPU device, on
an M3 Pro: (a) step for step against RaceEnvV2, (b) run18's policy scores as on evaluate_bank.py: 985.3, 977.0 and
977.7 clean per repeat over three batched seeds, against 985.3 (evaluate_bank.py, CPU env seed 7) and 977.3 (the
same with seed 8); lap ratios within 0.3 %. **Nothing has run on CUDA yet**, so there are no GPU speed numbers. Stage 3 (PPO on the GPU) is not started. See [Next steps](#next-steps).

## What is here

| file | what it is |
|---|---|
| `kernels.py` | Warp kernels. `physics_step`: `vehicle.simulate` for one car per thread, both models (twin, empirical), the steering port, slide/spin outputs, the wall check every 40 sub-steps, run as the env runs it (to the observation time, snapshot, then the rest of the control step). `lidar_scan`: `ScanSimulator2D.scan` (f1tenth_gym bdaec14), one beam per thread. `lidar_scan64`: the same in float64. `pool_scan`: the env's LiDAR noise and dropout, then `contract.preprocess_scan` / `preprocess_scan_min` (108 + 108 bins). `trap_dirs`: `race_env_v2.trap_directions` (run17's trap labels), one bin per thread. |
| `sim.py` | Host side. `TrackPack` (all tracks' grids in flat arrays), `BatchPhysics` (numpy bookkeeping, Stage 1 tests), `TorchPhysics` (the same on device tensors, no host copies), `BatchLidar`, and the exact timing (`time_table`). |
| `gpu_bank.py` | `GpuBank`: the packed track bank. Per track: grids, centre line (padded tensors), the teacher's offsets for shaping, the teacher line and speed plan (with the fork slowing when `TEACHER_FORK_SLOW` is set), start pools (the CPU env's own random, tip and dead-end starts that pass its free check), and the label data (`near_dead` by centre-line index, the traps' cells). `train_entries()`: run18's whole training bank (1,200 entries). Not named `bank.py` because `track_bank/bank.py` is on the same import path. |
| `batch_env.py` | `BatchRaceEnv`: `RaceEnvV2` for many cars, VecEnv style (finished cars reset in the same call). Also `expert_action` (the teacher's pure pursuit, batched), `set_teacher_label` (info `teacher_action`, `near_dead`) and `set_trap_labels` (info `trap_dirs`). |
| `score_bank.py` | Stage 2 test (b): `train/evaluate_bank.py`'s scoring on the batched env (one car per entry and repeat), and the comparison with its rows. `--cpu-control N` also reruns the first N entries of each group through evaluate_bank.py's own `run_one` with the CPU env seeded 8 instead of 7, for scale (`--cpu-procs`; `--rows` reuses saved batched rows). |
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
# on an NVIDIA GPU, add --device cuda:0 to any of them
```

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
parallel: the Metal prototype ran physics + LiDAR at 0.3M car-steps/s with 1,024 cars. CUDA has not been tried.

## What is not done, and what was not verified

- **CUDA.** Every kernel, test and the scoring loop are written for `--device cuda:0`: torch and Warp share memory
  through `wp.from_torch` and launch on torch's current stream. But none of it has run on a GPU, so the speed marks
  are open and a CUDA-only bug is possible.
- **Stage 3 (PPO on the GPU)**: not started. What it needs is listed below.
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
- Memory, estimated not measured: run18's training bank (`gpu_bank.train_entries()`, 1,200 entries, grids of about
  500 x 600 cells) packs to about 1.8 GB on the device (float32 distance field + wall mask), about 0.35 GB more for
  the trap mask, plus about 2.9 GB for the float64 distance field if `lidar64=True`. Loading 1,200 tracks with their
  teachers and traps takes CPU time once per run (teacher lines are cached on disk by `track_bank/precompute.py`; the
  traps and the fork-slowing caps are not).

## Next steps

1. On a RunPod GPU pod: `pip install warp-lang`, the track caches (build them, or copy `env/tracks/generated` and
   `track_bank/*_tracks_cache`, about 160 MB), then `test_gpu.py`, `test_env.py`, `test_env.py --long`,
   `bench_env.py --cars 1024,4096,16384` and `score_bank.py --chunk 1080`, all with `--device cuda:0`. That gives the
   Stage 1 speed mark, whether the float64 LiDAR is affordable, and Stage 2 (b) on CUDA.
2. Stage 3, below.

## What Stage 3 needs (`train/train_gpu.py`, not started)

run18's recipe is `train/train.py` with SB3's PPO over 12 CPU workers (command in `train/notes/run18.md`). A GPU
trainer has to rebuild each piece around `BatchRaceEnv` without SB3's VecEnv:

- The policy: SB3's `ActorCriticPolicy` with `scan_net.ScanConv` ('large', shared by actor and critic), `net_arch`
  [256, 256], `log_std_init` -0.5, so checkpoints stay SB3 zips and `export_policy.py`, `evaluate_bank.py` and the
  AutoDRIVE bridge work unchanged. `model.obs_spec` saved with it.
- The rollout loop (cleanrl style): buffer on the device, [n_steps, cars], GAE with gamma 0.995 and lambda 0.95, and
  SB3's bootstrap on truncation (the value of `info['terminal_obs']` for cars truncated at 150 steps or 3 laps).
  run18 collects 12 x 2048 = 24,576 steps per update; the same on the GPU is for example 1,024 cars x 24 steps, a
  much shorter horizon per car (Stage 4 retunes it). PPO: clip 0.2, 10 epochs, batch 4,096, target_kl 0.03, no
  entropy bonus, the learning rate held for the first 20 % then a cosine to 0.02 x (`LRHold`), `max_grad_norm`.
- Reward normalisation (`--norm-reward`: VecNormalize on rewards only, a running return variance) on the device.
- Behaviour cloning first (`behaviour_cloning`: 1.2M teacher steps at 0.85 speed with 0.15 action noise, actor to the
  teacher's action and critic to the returns); `expert_action` is batched already.
- The shaping schedule (2.0 down to 0 by 18M, `Schedule` / `set_shaping`).
- `Imitate` (`--imitate 0 --imitate-dead 1.0 --imitate-throttle`: one supervised pass after each update, weight 1.0
  near dead ends, steering and throttle) from `info['teacher_action']` / `info['near_dead']`, and `TrapAux`
  (`--trap-aux 1.0`, the encoder's trap head, BCE with pos_weight 5) from `info['trap_dirs']`, both masked by
  `~done`.
- `StdFloor` (0.11, clamp log_std after every update), `EMA` (0.995 per update, saved with every checkpoint),
  checkpoints every 5M, the ICRA evaluation (`evaluate_icra`, on the CPU env), logging of episode returns, lengths,
  crash kinds and laps from `info`.
- The bank: `gpu_bank.train_entries()` (the 1,200 entries train.py deals out to its workers) with run18's
  `--cfg` (see `train/notes/run18.md`) and `dead_seconds` (2.0, 4.0), `TEACHER_TURN_CAP=0`, `TEACHER_FORK_SLOW=0.6`.
- The judge stays the CPU: a GPU-trained policy is scored by `evaluate_bank.py` (and the AutoDRIVE tests), not by
  `score_bank.py`. The plan sets no pass mark for Stage 3; a fair first check is a GPU run of run18's recipe to 10M
  steps scored against run18's CPU training at 10M (`train/notes/run18.md`, trial B).

