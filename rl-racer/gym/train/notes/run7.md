# Run7: changes and decisions to review

Started 03:04 on 2026-12-04 with `bash run7_overnight.sh`. Expected to finish around 06:15.
Results: `overnight.log` (summary), `pick.log`, `final_eval.log`.

## What you asked for

1. **Run6's track mix:** 25 / 25 / 0 / 50 (concave / concave styled / hairpin / hairpin styled). `bank.py` is unchanged
   since run6.
2. **Run5's teaching:** the pull starts at 2.0 (run6 4.0) and still fades to 0 at 30M. Cloning uses 1.2M teacher steps
   (run6 3M).
3. **50M steps in total:** 3 seeds to 20M, pick the best, then 30M more (run5 and run6 did 60M more). The learning rate
   now finishes its fade at 50M, as the original 50M plan intended.
4. **Targeted starts:** 30% of training episodes start 2–3 s before one of the track's hard corners.
5. **Everything else is the same as run6:** guardrails on every run, 2,048 steps per worker per update, 3-lap episodes.
   No checkpoint picking at the end.

## How the targeted starts work (new code, please review)

New setting `tip_share` in `env_v2/race_env_v2.py`. It's off by default, so evaluation and all earlier runs are
unaffected. Run7 sets it to 0.3 in the training cfg.

- **Hard corners** are the teacher line's slowest points: local speed minima, no faster than 1.3× the lap's slowest
  point. Most tracks have 1 (the hairpin tip). Concave styled tracks often have 2–5 similar tight corners.
- **The start** is 2–3 s of the teacher's driving before a randomly chosen hard corner. The car starts on the teacher's
  line, with a little noise (0.05 m sideways, ±0.05 rad heading), at 60–100% of the teacher's speed there. On fast
  straights that can be up to about 20 m back, so the car also does the approach and braking.
- Picture: `~/RoboRacers/track_viz/run7_tip_starts.png` (magenta stars = hard corners, green dots = start points).
- Cloning also uses these starts (it runs in the same environments), so about 30% of the teacher examples begin near a tip.

## Decisions I made (please review)

- **Start noise halved.** I first used 0.1 m and ±0.1 rad. With that, the teacher (72% speed, guardrails on) crashed in
  19% of tip starts within 6 s. With half the noise it's 16%. From the *ordinary* random starts training already uses,
  it's also 16%, so tip starts are no harsher than normal starts. Almost all of those crashes are the 8 cm guardrail,
  which applies to the car in the same way.
- **Start speed of 60–100% of the teacher's planned speed** (not 72%). Our policies already drive at about 95% of the
  teacher's full speed, so this matches how fast the car really arrives at the tips.
- **Final comparison:** run7 at about 36M, run7 at 50M, run5 at 50M, run6 at 50M and run6 at 80M.
- **Mac kept awake** with `caffeinate -dimsu` (in the script, plus a separate 8-hour one I started before the rehearsal).
  AutoDRIVE is closed.

## Backups

`~/RoboRacers/scratch_backup/race_env_v2_before_run7.py` (the env before `tip_share`). `bank.py` and `train.py` are
unchanged since run6.

## Results (finished 05:47, no errors, no sleep stalls)

Pick at 20M: s0 479/520, **s1 480 (picked)**, s2 464. Run6's best seed was 492 and run5's was 484.

| Validation group | run5 50M | run6 50M | run6 80M | run7 36M | run7 50M |
|---|---|---|---|---|---|
| Concave (200) | 194 | 189 | 191 | 190 | **197** |
| Concave styled (160) | 138 | 133 | 142 | **147** | 141 |
| Hairpin (100) | **99** | 96 | 97 | 97 | 97 |
| Hairpin styled (60) | 44 | 46 | **48** | 45 | **48** |
| Validation total (520) | 475 | 464 | 478 | 479 | **483** |
| Hard (40) | 36 | 36 | 33 | 33 | **38** |
| ICRA (gym) | crash 40 m | crash 40 m | crash 33 m | crash 40 m | crash 40 m |
| Lap time vs teacher (val) | 1.04–1.05 | 1.05–1.08 | 1.06–1.08 | 1.06–1.08 | 1.05–1.06 |

- Run7 at 50M is the best validation total so far (483/520) and the best on hard tracks (38/40, with no slide crashes).
  It got there with 30M fewer steps than run6 at 80M.
- Hairpin styled improved only a little (48/60, the same as run6 80M). Most of the misses there are still wall hits.
- The gym copy of ICRA 2026 still crashes at about 40 m, in the same pocket.
- One run is not proof. Seed-to-seed spread at 20M is about ±10 clean runs, so a gain of 5 to 8 runs over run6 is
  within the noise. The hard-track gain (38 vs 33–36) is the clearest signal.
- Exported to `deploy/rl_policy_run7_L_50M.npz`, also copied to `~/RoboRacers/deploy_f1tenth/`, ready for AutoDRIVE.

## AutoDRIVE (3 tries each, 3 laps)

| Track | run5 50M | run6 | run7 50M |
|---|---|---|---|
| 2025 ICRA | 3/3 clean | U-turned at the top-left hairpin, then drove in reverse | **3/3 clean**, 0 wall contacts, laps about 11.6–11.8 s |
| 2026 ICRA | 0/3 (pocket) | mostly failed | 0/3 (same pocket) |

- 2025: no U-turn. The odd lap times in the log (a repeated 16.1 s, one "inf") are a lap-timer quirk. Every try took
  about 707 steps, the same as the clean try 1.
- 2026: every try hits the wall in the pocket at about (-5.1, -4.5), at 1.5–2 m/s. That is just above run5's hit point,
  (-5.5, -5.1). The sim then teleports the car to (-4.77, -2.96), so the node reports the "wall contact" there.
  The "LAP 1" in tries 1 and 3 was driven after that teleport, so it doesn't count as a clean lap. After the teleport
  the car drove a full lap and crashed in the same pocket again.
- Logs: `rl_run_run7_L50_icra25_t{1,2,3}.npz` (deploy_f1tenth) and `rl_run_run7_L50_icra_t{1,2,3}.npz` (deploy).

## AutoDRIVE 2024 CDC compete (iros-2024-api container, 3 tries)

- 0/3. Every try hits the wall at about (-2.8, 6.9) at 1.6–1.8 m/s, about 5.4 s after the start, on a slow twisty
  section. The sim then resets the car to (-2.13, 4.63), which is where the node reports the "wall contact". After the
  reset, the car drives a full lap and hits the same spot again (the "LAP 1" in the log).
- Logs: `rl_run_run7_L50_cdc24_t{1,2,3}.npz` in deploy_f1tenth.

## LiDAR: 2024 CDC crash spot vs run7's training scans

- Recording: `~/RoboRacers/deploy_f1tenth/scan_run7_L50_cdc24.npz` (2,491 scans). There's no gym copy of CDC, so
  there's no sim-vs-gym check here.
- Training scans: run7 at 50M driven once on all 1,200 training tracks (fixed start, guardrails off). It crashed on
  6/300 concave, 19/300 concave styled and 162/600 hairpin styled.
- Real hit at (-2.85, 6.75), 1.85 m/s, the same on both laps. Coming down from the top loop, the car turns north into a
  narrowing wedge between two walls, instead of carrying on west.
- 1.5 s before the hit (the junction where it picks the wrong way): distance to the nearest training scan is 0.54.
  That is outside the range of 90% of training scans (0.32 or less), so the car hasn't seen this junction view.
- 0.5 s before (inside the wedge): distance is 0.17, which is ordinary. **All 20 nearest training scans come from runs
  that crashed within 2 s** (17 styled hairpins, 3 concave styled). At 1.0 s before, it's 15 of 20.
- This is the same story as the 2026 pocket. The car misreads an unfamiliar spot, drives into a closing wedge, and
  every training run that saw a scan like that crashed too, so it never learned a way out.
- Pictures: `~/RoboRacers/track_viz/cdc24_novelty.png`, `~/RoboRacers/track_viz/cdc24_spot_vs_training.png`.

## "Room ahead" shaping idea: measured, not recommended as is (no training done)

Proposed term: k·(γ·room' − room), where room is free space ahead from the LiDAR. Measured at k = 1 for the teacher
(85%, guardrails on) and run7 on all 1,200 training tracks.

- **Nearest wall within ±20°, capped at 3 m:** room is under 3 m on 95% of steps. Median of the 2 s before a crash is
  −1.35, while the teacher's worst 2 s per track is −2.31. Normal corners cost *more* than crash approaches.
- **Escape room (longest beam within ±60° or ±90°) and time-to-wall:** also no separation (39% vs 31%, 17% vs 26%,
  7% vs 6% for crashes vs clean runs over the teacher's 90% line).
- **Why:** with potential-based shaping, the sum over any window is just the change in room. Normal corners shrink the
  room more than the approach to a crash does.
- **"No way out" (escape room ±60° under 1.5 m):** the teacher almost never gets there (1% of tracks), and 53% of
  crashes do. But it only appears in the last 0.5–1 s, both in training and in AutoDRIVE (CDC and ICRA 2026: about
  1.6 m at 0.5 s before). By then the crash is unavoidable, and the −100 crash penalty already reaches back that far
  (0.995^20 ≈ 0.90). So it would add almost nothing to what the crash penalty does.
- The mistake happens earlier, 1.5–3 s before the hit, when the scans still look open.
- Side finding: the teacher at 85% speed **with guardrails on** crashed on 364 of 1,200 training tracks in this test.
  (The precompute checks at 85% pass, but they may not use guardrails.) Cloning runs at 85% in the guardrailed training
  envs, so worth checking.
- Scripts: scratchpad `room_measure.py`, `room_measure2.py`, `room_traces*.npy`.

## Teacher vs the training guardrail (checked 2026-12-05)

Teacher on all 1,200 training entries, 1 lap from the fixed start (scratchpad `teacher_guard.py`):

| Teacher speed | Guardrails off | Guardrails on (training) |
|---|---|---|
| 72% | 0 crashes | 206: 29 concave, 17 concave styled, 160 hairpin styled (27%) |
| 85% | 0 crashes | 364: 57, 43, 264 (44%) |
| 100% | 149 (wall 73, slide 76) | 696: 141, 113, 442 (74%) |

- With guardrails on, almost every crash is the 8 cm wall margin. The teacher's line passes within 8 cm of the walls.
- So under training rules, many training tracks can't be driven on the teacher line, even at 72%. The precompute
  checks must run without guardrails.
- 121 of run7's 268 training crashes (guardrails on) are on tracks where the teacher at 85% also crashes.

## AutoDRIVE 2025 CDC-TF compete (iros-2024-api container, 3 tries, 2026-12-05)

- 0/3, the same every try. Off the start it reaches 7.8 m/s down a long straight. The first real hit is at about
  (-1.3, -7.1), at 1.7-1.9 m/s, 7.3-7.4 s in, after braking from about 4 m/s into a tight turn at that end of the track.
- After the sim's reset to (-1.6, -5.66), it drives the other long straight at 7.8 m/s, brakes to about 1.7 m/s and hits
  at about (-0.7, 11.4) in the turn at the far end, 11.5-11.8 s in.
- The track (preview) is a long thin loop around a free-standing centre wall, with a curled inner wall at one end that
  makes a narrowing wedge where it meets the outer wall. Both hits are in the slow turns at the ends of the straights.
- Note for log analysis: on this track a normal step at top speed is about 0.4 m, so resets need a > 0.8 m jump
  threshold (0.4 m flags normal driving).
- Logs: `rl_run_run7_L50_cdc25_t{1,2,3}.npz` in deploy_f1tenth.
