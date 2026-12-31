# GPU gym plan, NVIDIA Warp / CUDA version

The plan of 2026-12-29 for a GPU version of the gym, written for Apple's GPU (Metal), adapted to NVIDIA Warp: kernels
written in Python that run on Warp's CPU device (tests on any machine, including the Mac) and on CUDA (training on a
RunPod GPU). Where the work stands is in [env/gpu/README.md](env/gpu/README.md).

## Why

A 30M-step run of the current recipe (run18) takes about 4.5 h at about 1,700 steps/s on an M3 Pro: 12 CPU worker
processes with one car each. Each control step is 200 physics sub-steps (numba, 0.25 ms each), a 1,081-beam LiDAR
ray-marched on the map's distance field, then the env's own logic in Python. Target: 10x or more.

## Design principles

1. The CPU gym stays the reference and the judge. The GPU gym is for training only; scoring, pick rules and AutoDRIVE
   stay as they are.
2. Same policy class and export: the SB3 ActorCriticPolicy with ScanConv, the .npz export unchanged.
3. Hand-written kernels (Warp `@wp.kernel`) only for the inner loops: physics, LiDAR, trap rays. Everything else is
   batched torch tensor code over all cars, sharing memory with the kernels (`wp.from_torch` / `wp.to_torch`, no
   copies) on the same CUDA stream.
4. Precompute per track on the CPU once: distance field with the wall margin, centre line with tangents and widths,
   teacher line and speed plan, near-dead-end flags, trap mask, start-pose pools. The GPU only looks things up.
5. Match within float32 noise: short horizons step for step, whole episodes statistically. Where the CPU's float64
   arithmetic decides a discrete event (a command arriving, a segment ending, the slide timer), the decision is made
   exactly, with the same float64 numbers, outside the kernels.

## Inventory to port

- Twin physics: 200 sub-steps, the steering port, slide and spin outputs, the wall check every 40 sub-steps.
- The empirical model branch (30 % of episodes).
- Command delays of 20 to 60 ms and an observation delay of up to 20 ms (per-car queues).
- Step jitter of +-5 ms and late steps (up to 2 %, 100 to 200 ms).
- Randomised physics parameters: a [cars x 43] tensor (vehicle.NAMES).
- LiDAR: 1,081 beams on the distance field, noise and dropout, speed noise.
- Mean + min pooling into 108 + 108 bins, the scan memory (offsets 5, 10, 20, 40).
- Progress along the centre line (windowed projection, +-60 points), rewards, crash checks (wall, slide, spin, stall,
  power), laps, limits, truncation.
- Per-car masked resets from precomputed pools.
- Teacher action: pure pursuit + speed plan + fork slowing. Trap labels. The packed track bank.

## Stages

0. Measure today's CPU training (needs the Mac).
1. Physics + LiDAR kernels. Pass marks: twin position within 1 mm after 1 s, and LiDAR bins within 1 cm median, vs
   the CPU on the same command sequences (teacher drives and random drives) on about 20 tracks; the same crash, slide
   and spin flags on at least 99 % of 2 s rollouts; at least 20x the CPU's car-steps/s on a GPU.
2. The whole env batched, VecEnv-like, on torch tensors. Tests: (a) step for step against the CPU env with
   randomisation off; (b) run18's exported policy scores the same on the validation groups as evaluate_bank.py (clean
   finishes within the repeat spread, lap ratios within 1 %).
3. PPO loop on the GPU (cleanrl-style, reusing SB3's policy object) with run18's recipe pieces.
4. Scale up (for example 1,024 cars x 24 steps) and retune.

## Lessons from the Metal prototype (2026-12-18, code lost)

It ran physics + LiDAR at 0.3M car-steps/s with 1,024 cars and matched the CPU physics to 0.15 mm over 2 s. Plain
PyTorch ops were no faster than the CPU (one launch per op x 200 sub-steps): the inner loops must be real kernels.
Warp gives that: one thread runs all 200 sub-steps of one car.

## What changed for Warp

- Warp's CPU device runs the same kernels serially on one core. It is the test platform here (no CUDA on a Mac) and
  is already several times faster per core than the numba path, but the speed marks need a CUDA GPU.
- float64 is available in kernels. It is used for the LiDAR's beam index (as the CPU computes it), and an optional
  float64 ray-march kernel matches ScanSimulator2D beam for beam. fp64 is slow on consumer GPUs (RTX), fine on
  A100/H100: measure both kernels on the pod before choosing.
- Install: `pip install warp-lang` (tested with 1.12.1) next to the existing requirements.
