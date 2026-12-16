# NeoRacer: map a track, draw a raceline, race it

Autonomous racing on our Jetson car, using LiDAR. Drive a lap to map the track, draw a raceline in the browser, then race
it with obstacle avoidance, or use follow the gap with no map at all.

Lives on the Jetson at `~/racing/` (mirrored here in `neoracer/`).
`~/bin/race` links to the `race` script, so `race` works from any terminal on the car.

| Step | Command | Result |
|---|---|---|
| 0. Connect | `ssh nvidia@<car-ip>` (USB-C: `192.168.55.1`) | |
| 1. Map | `race map`, drive the track under RC | live `/map` |
| 1b. Save | `race save track1` (second terminal) | `maps/track1.yaml` + `.pgm` |
| 2. Raceline | `race editor`, open `http://<car-ip>:8090` | `maps/track1_raceline.csv` |
| 3. Race | `race run track1` | AMCL + pure pursuit on `/drive` |

`maps/` = `~/osracer_ws/src/osracer/osracer_slam/maps/` (where `racecar mapping save` writes).
`race list` shows the maps and which ones have racelines. `race stop` kills everything and sends a zero `/drive`.

## Prerequisites

- `neoracer-teleop` service running (`racecar service status`). It provides `/scan`, `/odom` and the `/drive` mux.
- Foxglove for watching: the bridge already runs at boot (`neoracer-foxglove`, a systemd user service).
  Connect Foxglove to `ws://<car-ip>:8765`. `race foxglove` prints the URL, and starts the bridge only if it isn't running.

## 1. Map

```bash
race map                 # slam_toolbox (also: race map gmapping | cartographer)
# drive slowly under RC, cover the whole track, come back to the start to close the loop
race save track1         # in a second terminal, while SLAM is still running
# then Ctrl-C the mapping terminal
```

## 2. Raceline (browser GUI)

```bash
race editor              # prints the URL(s); Ctrl-C to stop
```

- Pick the map. **Click** to add waypoints in driving order around the track, **click on the line** to insert one,
  **drag** to move, **right-click** to delete. Scroll to zoom, drag empty space to pan, Ctrl/⌘-Z to undo.
- Waypoint 1 (blue) is the start; arrows show the driving direction. **Reverse dir** flips it.
- A closed spline is fitted through the waypoints and resampled every 5 cm.
  Green = fine, orange = tighter than the min turn radius (default 0.50 m; the car's minimum is about 0.49 m),
  red = closer to a wall or unknown space than the clearance limit (default 0.25 m).
- **Save** writes `maps/<name>_raceline.csv` (`x,y` per line, map frame, driving order) and
  `maps/<name>_waypoints.json` (so you can reload and edit it later).

## 3. Localize and race

```bash
race run track1                                  # speed 0.16..0.36, lookahead 0.45..1.45 m
race run track1 --max-speed 0.40 --full-speed-radius 1.78 --lookahead-max 1.65   # faster straights, same turns
race run track1 --max-speed 0.08 --min-speed 0.08 --lookahead 0.5   # old constant-speed behavior
```

1. In Foxglove (fixed frame `map`), show `/map`, `/scan`, `/pursuit/path`, `/pursuit/markers`.
2. Use the 2D pose estimate tool to publish the car's pose on `/initialpose`. Check that `/scan` lines up with the walls.
   If it doesn't, publish the pose again or nudge the car by hand until AMCL settles.
3. Flip **SWB down** to let it drive. SWB up or Ctrl-C stops it.

Until AMCL has a pose, the node sends zero speed. The red marker is the lookahead point and the blue one is the nearest point on the line.

### How speed and lookahead are chosen

`/drive` speed is normalized throttle: the throttle node clamps it to [-1, 1] and scales it by `max_speed_forward`
(1.0 in `~/ros2_ws/src/neoracer_ros2_driver/config/throttle.yaml`). So 0.36 is 36% throttle.

- **Speed ∝ 1 / curvature.** The node finds the sharpest bend in the next *lookahead + preview* meters of raceline
  (radius `R`) and commands `max_speed · R / full_speed_radius`, clamped to `[min_speed, max_speed]`.
  Bends looser than `full_speed_radius` run at full speed. Looking ahead means it brakes *before* the corner.
- **Rate limits.** The command rises at most `accel`/s and falls at most `decel`/s, so the throttle doesn't jump.
  It starts at `min_speed` when localization comes up.
- **Lookahead ∝ speed.** `L` goes linearly from `lookahead_min` at `min_speed` to `lookahead_max` at `max_speed`.
  Short lookahead in slow corners tracks tightly, and long lookahead on fast straights avoids wobble.

The node logs `v`, target, `L` and the radius ahead once a second.

### Tuning

| Flag | Default | Effect |
|---|---|---|
| `--max-speed` (`--speed`) | 0.36 | Throttle on straights. Raise in steps of ~0.02–0.04. To leave the turns unchanged, scale `--full-speed-radius` by the same factor (keep max_speed / radius ≈ 0.225) and set `--lookahead-max ≈ 0.45 + 5.0·(max_speed − 0.16)`. |
| `--min-speed` | 0.16 | Throttle in the tightest bends. Raise it to take tight turns faster. |
| `--full-speed-radius` | 1.6 m | Bends at or above this radius get max speed. Lower it to take medium bends faster; raise it to slow down more in corners. |
| `--lookahead-min` / `--lookahead-max` | 0.45 / 1.45 m | Lookahead at min / max speed. Wobble on straights: raise max. Cuts corners: lower min. |
| `--lookahead` | – | Fixed lookahead (sets both). |
| `--preview` | 0.8 m | Extra distance past the lookahead scanned for bends. Raise it if the car brakes too late. |
| `--accel` / `--decel` | 0.25 / 0.60 per s | Throttle ramp limits. |
| `--wheelbase` | 0.28 m | Chassis constant. |
| `--max-steer-deg` | 30 | Steering is normalized by this before it goes on `/drive`. |
| `--ttc-threshold` | 0.25 s | TTC brake trigger (see below). |
| `--ttc-fov-deg` | 45° | Only beams within ± this of forward are checked. |
| `--ttc-band` / `--ttc-margin` | 0.20 m / 0.10 m | Half-width of the band ahead that's checked; distance from lidar to the car's nose. |
| `--brake-hold` / `--stop-dist` | 0.3 s / 0.15 m | Minimum brake time; hard stop for anything in the band this close. |

### Time-to-collision brake (front band only)

Only lidar points in a **band straight ahead** count: within ±45° of forward and within 0.20 m of the car's
centerline, about the car's width plus a margin. Walls beside the car in a corner are ignored; only something in the car's path
triggers it. For those points, `TTC = (range − 0.10 m) / (v · cos(beam angle))`, with `v` the measured speed from `/odom`.

If the smallest TTC drops below **0.25 s**, or anything in the band is within 0.15 m, throttle goes to 0 for at least
0.3 s and until it's clear. Steering keeps following the raceline, then speed ramps back up from `min_speed`.
If `/scan` stops arriving for 0.5 s the car holds still. The once-a-second log shows `ttc=`, and `BRAKE` while braking.

The band is straight ahead of the car, not along the curve, so in a tight corner the outer wall can enter it.
If the car still brakes in corners with nothing in the way, lower `--ttc-threshold` or narrow `--ttc-band`.

### Obstacle avoidance (part of pure pursuit, on by default)

```bash
race run h19               # pure pursuit with obstacle avoidance
race run h19 --no-avoid    # plain pure pursuit on the raceline
```

Avoidance is built into the pure pursuit node: pure pursuit always tracks a path, and that path is the raceline
shifted sideways around anything in the way. With nothing in the way, the path is the raceline itself. Background on
the approach is in `random-obstacle-avoidance.md`.

1. **Detect.** Each lidar point is placed on the map using the AMCL pose. A point counts as an obstacle if the saved map
   says that spot is free and at least 0.15 m from any wall. Points on the raceline within 3 m ahead are grouped into
   blobs. A blob must show up in 3 scans in a row to count, and clears after 3 scans without it.
   Detection pauses while AMCL is unsure of the car's position (x+y variance above 0.05 m²), so walls don't turn
   into ghost obstacles.
2. **Plan, every tick.** Try sideways shifts of −0.4, −0.2, 0, +0.2, +0.4 m. Each blends smoothly off the line,
   is fully shifted 0.3 m before the obstacle, holds it until 0.4 m past, and blends back over 1 m.
   A shift is ruled out if it:
   - passes within the car's half-width + 0.10 m of an obstacle,
   - gets closer to a wall than the raceline itself already does there, or
   - turns tighter than 0.5 m radius (or than the raceline already does there).
   The cheapest remaining shift wins. Bigger shifts cost more, and switching sides costs extra, so it commits to one side.
3. **Drive.** Pure pursuit follows the chosen path. Speed follows that path's curvature, so it slows for the swerve.
   With no obstacles it's exactly the normal raceline, and after an obstacle it blends back onto the line.
   If **no** shift fits, it **stops** and logs "no clear shift".

The TTC brake stays on underneath all of this.

**Foxglove** (fixed frame `map`): add `/avoid/markers`.
- Red boxes: confirmed obstacles.
- Grey lines: the candidate shifts, faint when ruled out.
- Thick green line: the chosen path (red when blocked).
- Text above the car: the state, `RACING`, `AVOID +0.2`, `REJOIN` or `BLOCKED`.

The log line shows the state as well.

| Flag | Default | Effect |
|---|---|---|
| `--avoid-shifts` | `-0.4,-0.2,0,0.2,0.4` | Candidate shifts in m (+ = left). Narrow track: drop the 0.4s. |
| `--half-width` / `--car-half-length` | 0.15 / 0.20 m | Car size. |
| `--avoid-margin` | 0.10 m | Extra clearance from obstacles and walls. |
| `--wall-margin` | 0.15 m | How far from a mapped wall a lidar point must be to count. Raise it if walls show up as obstacles. |
| `--detect-range` | 3.0 m | How far ahead to look. |
| `--persist-scans` / `--min-blob-points` | 3 / 3 | Filtering against noise. |
| `--blend-len` / `--min-blend` | 1.0 / 0.4 m | Distance to swerve over (normal / when the obstacle is already close). |
| `--avoid-pre` / `--avoid-post` | 0.3 / 0.4 m | Fully shifted this far before the obstacle; stay shifted this far after. |
| `--min-turn-radius` | 0.5 m | Tightest swerve allowed. |
| `--w-shift` / `--w-switch` | 1.0 / 2.0 | Cost of shifting / of changing sides. |
| `--amcl-cov-max` | 0.05 m² | Pause detection above this AMCL uncertainty. |

**First runs:** start slow (`--max-speed 0.2`) with one box on a straight, then a box in a corner. Watch for red boxes
on an empty track: those are ghost obstacles, usually from poor localization, and the fix is a larger `--wall-margin`
or a better initial pose.

AMCL settings are in `amcl.yaml` (copied from `labs/tests/amcl_circle.yaml`).

## Follow the gap (no map needed)

```bash
race ftg                                   # throttle 0.12..0.24, drops with steering
race ftg --max-speed 0.30 --speed-k 0.6    # faster, and slows more in turns
```

Reactive driving from the lidar alone: no map, raceline or AMCL. It stops pure pursuit first if it's running,
since only one controller can publish `/drive`. Flip SWB down to drive; SWB up or Ctrl-C stops it.
In Foxglove, use fixed frame `base_footprint` and show `/scan` and `/ftg/markers`
(green = chosen gap, red = best point, blue = closest point).

The method is the F1TENTH Lab 4 node (`f1tenth_lab4/gap_follow/reactive_node.py`):
smooth the scan → disparity extension → bubble around the closest point → longest free gap →
aim at the middle of the deepest run in the gap. Lab 4's beam counts (sim lidar, 4 beams/deg) are given in degrees
so they work with this lidar.

Throttle uses the formula from the Lab 4 `levine_obs` variant: `max_speed · k / (|steering| + k)`, steering in radians.
With `k = 0.8`, a full 30° turn gives about 60% of `max_speed`. It's floored at `min_speed` and ramps up at `accel` per second.

Car-specific additions: the lidar mount angle is read from TF; the gap search is limited to ±90° (the sim searched
all 270°); and the car stops if anything is within 0.25 m straight ahead or `/scan` goes quiet.

**Time-to-collision brake** (the F1TENTH Lab 2 emergency-braking check). For every beam within ±45° ahead,
`TTC = (range − 0.10 m) / (v · cos(beam angle))`, with `v` the measured speed from `/odom`. If the smallest TTC drops
below **0.4 s**, throttle goes to 0 and stays there for at least 0.5 s and until TTC recovers. Steering keeps
pointing at the gap while it brakes, and driving resumes from `min_speed`. If `/odom` is stale, speed is estimated as
throttle × 6 m/s. The log line shows `ttc=` every second and `BRAKE` while braking.

| Flag | Default | Effect |
|---|---|---|
| `--max-speed` / `--min-speed` | 0.24 / 0.12 | Throttle straight / floor in sharp turns. |
| `--speed-k` | 0.8 | Smaller slows down more when steering. |
| `--bubble-radius` | 0.42 m | Clearance kept from the closest point. |
| `--gap-threshold` | 0.5 m | Ranges at least this far count as free. |
| `--best-threshold` | 2.5 m | Aim at the middle of the longest run beyond this. Lower it in small rooms. |
| `--disparity-threshold` / `--extend-deg` | 2.5 m / 3.75° | Range jump that counts as an edge, and how far to widen it. |
| `--window-deg` | 6.25° | Smoothing window. |
| `--gap-fov-deg` | 90 | Gap search, ± degrees from forward. |
| `--stop-dist` | 0.25 m | Stop if anything is this close straight ahead. |
| `--ttc-threshold` | 0.4 s | TTC brake trigger. Raise it if it brakes too late; lower it if it brakes for walls in tight corners. |
| `--ttc-fov-deg` / `--ttc-margin` | 45° / 0.10 m | Beams checked; distance from lidar to the car's nose. |
| `--brake-hold` | 0.5 s | Minimum time the brake stays on. |
| `--mps-per-throttle` | 6.0 | Speed estimate if `/odom` is missing. |
| `--angle-offset-deg`, `--flip` | from TF | Set by hand if steering comes out mirrored. |

## Files

| File | What |
|---|---|
| `race` | The CLI above. |
| `raceline_editor.py` + `editor.html` | Raceline GUI (stdlib HTTP server + Pillow; no ROS). |
| `pure_pursuit.py` | Pure pursuit on the raceline with curvature-based speed, speed-scaled lookahead, obstacle avoidance (sideways shifts) and the TTC brake. Generalized from `labs/tests/circle_pursuit.py`. |
| `amcl.yaml` | AMCL parameters. |
| `follow_the_gap.py` | Follow the gap (F1TENTH Lab 4 method), throttle scaled by steering. Run with `race ftg`. |
| `random-obstacle-avoidance.md` | Notes on obstacle-avoidance options and why the sideways shift was chosen. |

Sync from the Mac: `scp -r neoracer/* nvidia@<car-ip>:~/racing/`

## Built by

- **Keshav Mohta**

Missing or wrong? Please fix this list in a PR.
