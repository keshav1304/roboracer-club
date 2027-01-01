> The training code this page describes (PPO directly in AutoDRIVE) was removed on 2026-12-31; it is on `main` up to commit 4329338. Training now happens in `../../gym/`.

# Reward

The weights are in `REWARD_PRESETS` in [rl/autodrive_env.py](../rl/autodrive_env.py). Choose a preset
with `--reward`. The default is `lap_time` (since 2026-12-04). `basic` is the reward
`ppo_20261107_182816` was trained with. `race_line` needs `--race-line`. Every term is given per 20 Hz
control step unless it says otherwise.

| Term | `lap_time` preset (default) | `basic` preset | `race_line` preset |
| --- | --- | --- | --- |
| Progress | `+0.2 × metres gained` | `+20 × metres gained` | `+20 × metres gained along the race line` |
| Lap | `+2` per lap | `+50` per lap | `+100` per lap of the race line |
| Lap time | `+2 × best lap / this lap`, at most `+4`, per timed lap | none | none |
| Time | `-0.005` per step (`-0.1` per second) | none | none |
| New distance | `+1 × metres beyond the furthest point reached on this simulator` | none | none |
| Exploration | `+0.02 / √(visits to this state cell)` | none | none |
| Collision | `-10`, and the episode ends (unless crashes continue) | `-30`, and the episode ends | `-30`, and the episode ends |
| Stall (when the stall rule ends the episode) | `-20` | `-30` | `-30` |
| Speed | none | `+0.5 × forward speed (m/s)` | none |
| Race line | none | none | `-10 × distance from the race line (m)`, no cap |
| Steer rate | none | none | `-0.1 × change in the steering action` |
| Hard deceleration | none | none | `-0.05 × (deceleration - 7 m/s²)` above 7 m/s², not on a crash step |

**Scale (2026-12-05):** the first version of `lap_time` used weights 100 times larger (crash `-1000`).
Returns then swung by thousands, the value network explained almost nothing for 700k steps, and run
`ppo_20261205_025912` never finished a lap in 900k steps. The ratios are unchanged.

**Time:** the cost per step makes every second count, so a faster lap always scores more. It is
small enough that driving above 0.5 m/s more than pays for it, and a whole 3,000-step episode costs
`-15`.

Progress is measured along the centre line, or on track `none` as the distance driven forward
along the car's heading (reversing counts as negative).

**Lap time:** the best is the fastest timed lap so far on that simulator. Each simulator runs one
build, so this is per track and needs no track length. A lap that matches the best earns `+2`; a
lap 10% faster earns about `+2.22` and becomes the new best.

**First crossing on track `none`:** the first time the car crosses the line in an episode pays
neither the lap nor the lap time bonus with `lap_time`, because it starts at the spawn, not at the
line. On the IROS 2026 build the spawn is a few metres behind the line, so without this a car earned
the full lap bonus just for rolling forward. TensorBoard's lap times leave that crossing out too. `basic` still pays the lap bonus for it, as before.

**New distance:** each simulator remembers the furthest progress any of its episodes has reached.
Ground beyond that pays `+1` per metre, five times the progress term, once. It is meant to pull the
car past a spot where it keeps failing (about 26 m from the spawn on CDC-TF 2025). The record starts
again when training restarts, so the first episodes of a run pay it for the whole distance they reach.

**Changing one weight:** `--set-weight NAME=VALUE` (repeatable) changes a weight of the preset for
one run, e.g. `--set-weight explore=0.1`.

**Exploration:** the state cell is the car's position on a 0.5 m grid, its heading in 8 directions
and its speed in 2 m/s steps. A cell pays `+0.02` on the first visit, `+0.01` on the fourth and
`+0.002` on the hundredth, so new lines through a corner and new speeds on a known line pay, and the bonus fades
as the track is learned. Counts are kept for the whole run and start again when training restarts.

**Entropy bonus:** with `lap_time`, PPO also gets an entropy bonus of 0.001 (`--ent-coef`; 0.01 in
the first version kept the action noise near its start). It keeps
the policy's actions varied, so it tries different lines and throttle use. It falls linearly to 0
over the first 5,000,000 steps of the run (`--ent-decay-steps`), so the policy settles on what works
best. TensorBoard shows it as `train/ent_coef_now`.

**Training settings that go with it** (in [rl/train_ppo.py](../rl/train_ppo.py)):

- `--gamma 0.995` (was 0.99): the policy looks about 10 s ahead instead of 5 s, enough to see a lap.
- `--init-std 0.5`: a new model starts with action noise 0.5 instead of 1.0, which on the full
  throttle range meant jumping between full throttle and full reverse.
- `--throttle-ramp-steps 3000000`: the throttle range starts at 0 to 0.32, the range older models
  such as `ppo_20261107_182816` learned, and widens to -1 to +1 over 3M steps. TensorBoard shows it as
  `race/throttle_max`. Testing always uses the full range.

**Stopping:** with no speed term, standing still avoids crashes. The time cost,
the progress, lap and lap time terms, and the exploration bonus fading on a cell the car sits in,
are what push it on. If a run learns to stop, turn on the stall rule below.

**Hard deceleration:** lifting off the throttle slows the car at 6–7 m/s², so the penalty only
applies to slowdowns harder than that, such as braking with negative throttle. The car cannot reverse: negative
throttle only brakes (see [simulator-notes.md](simulator-notes.md)).

**Speed on track `none`:** driving back and forth also earns the speed term there. The Oct 24 model
was trained with it anyway and still learned to complete laps.

## Episode rules

An episode ends on any of these:

- a collision, unless crashes continue (below)
- 10 laps
- 3,000 steps (150 s)
- the end of a rollout, because the cars are held at the spawn during each policy update

Two more rules exist, but both are off by default:

| Rule | Ends the episode when the car… | Parameter |
| --- | --- | --- |
| Stall | gains less than `stall_min_m` in `stall_window_s` | `stall_window_s` |
| Wrong way | falls `wrong_way_m` behind its best progress | `wrong_way_m` |

The stall rule costs the `stall` weight and the wrong-way rule the `collision` weight. The stall rule
was added after a model learned to stop and avoid crashing (run `ppo_20261106_013220`).

**Stall penalty (2026-12-07):** the stall penalty used to be the crash penalty. In `lap_time` it is
now `-20`, twice a crash, so giving up is always worse than trying a corner and crashing. Run
`ppo_20261205_230752` ended every episode stuck on CDC-TF 2025: the car braked to a stop facing the
wall at about 26 m and asked for reverse, which the no-reverse rule turns into nothing. TensorBoard
logs it as `reward_terms/r_stall`. Change it with `--set-weight stall=VALUE`.

### Minimum speed

`--throttle-range LO HI` (train and eval) maps the throttle action -1..+1 onto LO..HI instead of the
full -1..+1. Since 2026-12-08 the CDC-TF runs use `--throttle-range 0.03 1`: 3% of full throttle,
so the car always creeps at about 0.75 m/s or more and cannot stop, which also means the stall rule
(1 m in 10 s) rarely fires except when the car is pinned. Floors of 0.2 (measured 4.92 m/s) and 0.1
(about 2.5 m/s) were tried the same day and replaced before they had trained much. The whole action range is remapped rather than cut off at 0.2, so every action
still changes what the car does. Run `ppo_20261208_021746` ended 96% of its episodes stopped at the
CDC-TF corner at about 26 m. Test such models with the same `--throttle-range`.

### Crashes that continue

With `--crash-continues` (train and eval; `crash_ends_episode=False` in the environment), a collision
costs the collision penalty but the episode goes on. The simulator puts the car back on the track
0.5-3 m before the crash, almost stopped, by itself. Each collision is counted once, the jump back
counts as negative progress on a track with a centre line (as no progress on track none, which has no
way to measure it), and the exploration and new distance bonuses are not paid on that step. The
episode then ends only by the stall and wrong-way rules, 10 laps or 3,000 steps.

This makes a crash far cheaper than stopping: a crash costs only the penalty and a few metres, but a
stall still ends the episode and loses everything after it. It was added on 2026-12-05, when 82% of
episodes in run `ppo_20261205_205448` ended stuck. TensorBoard logs `race/crashes_per_episode`.

## Random starts

The simulator ignores pose commands, so the car can't be placed on the track. For a random start, a
scripted driver follows the centre line from the spawn to a random point, slowing for hairpins, and
the episode begins there.

This lowers training throughput from about 80 to about 10 steps per second. It is therefore off by
default (`--random-start 0`). Set `--random-start 0.25`, for example, to use it for a quarter of
episodes. Track `none` can't use it.

## Centre line stage (`--reward centerline`, 2026-12-14)

Stage 1 of a fresh model: drive along the centre line, on tracks that have one (see
[tracks/README.md](../tracks/README.md)). Per step: progress along the line (1 per metre), minus
2 x ey² (ey: distance from the line in metres), minus 0.5 x (1 - cos of the angle between the car and
the line), minus 0.005. A lap pays 2. A crash, or being more than `--max-ey` from the line (0.4 m in the
first run, end reason `off_line`), costs 10 and ends the episode; stuck (10 s / 1 m) costs 10. No
exploration, new distance or lap time terms. Throttle 0.03..0.10 (about 0.75-2.5 m/s) to start with.

Stage 2 continues from that model with the `lap_time` preset and no `--max-ey`, to find its own line.

TensorBoard: `track_<name>/ey_abs_m` (mean distance from the line), `track_<name>/episode_progress_m`
and `_max_m` per track. Since 2026-12-14 an episode cut short because a rollout ended counts as an
episode with end reason `rollout_end`, so the episode stats keep moving when episodes are long.
