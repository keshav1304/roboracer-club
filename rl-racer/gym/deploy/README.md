# Deploy, running a policy in AutoDRIVE

Owner Rishabh. The node that runs a gym policy in AutoDRIVE; `rl_policy_v2_margin_s1_27M.npz` (removed 2026-12-31, see ../policies/README.md) ran 10 clean laps on the ICRA 2026 track with it at 11.24 s average. Terms like grip shield and flying lap are explained in [../README.md](../README.md#words-we-use). Change anything you like, but check the pitfalls below first. Each one cost us a crash.

| File | What it is |
|---|---|
| `rl_deploy_node_v2.py` | ROS 2 node that runs a policy file from `../policies/` (or `../train/export_policy.py`). LiDAR and odometry in, steering and throttle commands out, at 20 Hz on the simulator clock. numpy only, no torch |
| `icra_club_line.npz` | the club line on the ICRA 2026 track with the pure pursuit speed plan (x1.15), for the probes and `../env/validate_v2.py` |
| `probe/` | short scripted AutoDRIVE tests that measure what the gym still guesses, and their analysis |
| `tools/physics_test_node.py` | the node with extra physics logging |
| `tools/status.py` | prints the car's pose, speed, laps and collision count once. Quick check that the bridge is talking |
| `tools/reset.py` | zeroes both commands and puts the car back at the spawn (`--stop-only` just stops it) |

## Setup

The simulator and the ROS 2 container are set up as in [roboracer-sim-competitions/icra-2026](../../../roboracer-sim-competitions/icra-2026/README.md), with two differences.
1. Download `autodrive_simulator_compete_...zip` from the same release page. All our results are from the compete build, and several builds spawn at the same point, so it is easy to have the wrong one open.
2. Start only the bridge, not `race.launch.py`. That launch file also starts the club's pure pursuit node, which would send commands at the same time as this node. Mount this folder into the container so the node is inside it, and copy the policy file into it.

```bash
cd roboracer-sim-competitions/icra-2026
docker run --platform linux/amd64 --name icra-2026-api --rm -it -p 4567:4567 \
  -v "$(pwd)/autodrive_devkit":/home/autodrive_devkit/src/autodrive_devkit \
  -v "$(cd ../../rl-racer/gym/deploy && pwd)":/rl \
  --entrypoint /bin/bash penn-roboracer/icra-2026-api:latest \
  -c 'cd /home/autodrive_devkit && colcon build && source install/setup.bash && ros2 launch autodrive_roboracer bringup_headless.launch.py'
```

Open the simulator, click Connect and pick Autonomous. The node needs only ROS 2 and numpy, which the image already has. Run everything below from a second terminal inside the same container, in `/rl`.

```bash
docker exec -it icra-2026-api bash
source /opt/ros/humble/setup.bash && cd /rl
```

## First run

```bash
python3 tools/status.py                       # should print pos=(0.80,3.16) ... at the spawn
cp ../policies/rl_policy_run25_gpu.npz .   # (on the host) the policy file has to be in this folder
python3 rl_deploy_node_v2.py rl_policy_run25_gpu.npz --laps 3 --tag run25_gpu
# this node does not apply the speed rule yet (SPEED_RULE, train/notes/run21b.md), so run25_gpu drives at its own pace here
python3 tools/reset.py
```

With that policy expect flying laps of about 11.2 s and no wall contacts. Lap 1 starts from standstill and is slower. `--grip-shield` adds the grip shield (v2 policies are trained without it), `--power-limit A` caps throttle while speed x yaw rate is above A m/s², `--max-contacts` sets how many wall contacts stop the run (2).

The node stops on its own after `--laps` laps or `--max-contacts` wall contacts, and on Ctrl-C it sends zero throttle and steering before exiting. Every control step is saved to `rl_run_TAG.npz` (`--log-dir` to put it elsewhere), and the last line it prints counts late steps.

## Topics

| Direction | Topic (`/autodrive/roboracer_1/...`) | Type | Used for |
|---|---|---|---|
| in | `lidar` | LaserScan, best effort | 1081 ranges, binned into 108 |
| in | `odom` | Odometry, best effort | x, y, yaw, forward speed |
| in | `lap_time` | Float32 | the simulator clock |
| in | `lap_count`, `collision_count`, `last_lap_time` | Int32 / Float32 | stopping and printing |
| out | `throttle_command` | Float32 | 0 to 0.32 |
| out | `steering_command` | Float32 | -1 to 1, +1 = full left (30°) |

## What happens every control step

The observation and action contract is in the node's docstring and in `../env/contract.py`: 108 LiDAR bins (plus 108 min-pooled bins and an optional short memory, depending on the policy file's `obs_version`), speed, the last commands, yaw rate and two accelerations in; steering scaled by the steering envelope at the current speed, and throttle 0 to 0.32 (or 0, which brakes all four wheels), out. If you rewrite the node, compare its observations with `contract.build_observation` on the same inputs; the memory test in `../env/test_v2.py` does this for the node's own copy.

## Pitfalls we hit

1. Time the loop on the simulator clock. AutoDRIVE runs at 0.4 to 1.0 times real time and it changes during a run, so a wall-clock 20 Hz loop acts at a different rate from training. The node counts `lap_time` and acts every 50 ms of simulator time.
2. Keep AutoDRIVE in the background while a policy drives, and do not screen record. With AutoDRIVE as the front window, control steps arrived 100 to 250 ms late and good policies hit the wall. In the background we saw 0 late steps in 10 laps. To check a run, look at `sim_t` in the log. Steps should be 0.05 s apart, anything over 0.1 s is late.
3. The bridge keeps the last command forever. A node that dies without sending zeros leaves the car driving. Stop with Ctrl-C (the node sends zeros) or run `tools/reset.py`.
4. Use the last steering command in the observation, not the `/steering` topic. That feedback lags the car by about 300 ms.
5. If the node prints its first line and then nothing, the bridge has stopped forwarding data even though AutoDRIVE still says connected (this happened after a long session). `tools/status.py` will fail with `KeyError: 'odom'`. Quitting AutoDRIVE, restarting the bridge, reopening AutoDRIVE and clicking Connect fixed it. For long runs we wrap the node in `timeout -s INT 600` so a hang still saves the log.
6. Right after AutoDRIVE starts, the first second can have late commands. If lap 1 touches the wall at the start line, reset and run again before blaming the policy.
7. Several AutoDRIVE builds (practice, ICRA 2026 compete, IROS) spawn at the same (0.8, 3.16). Check that the ICRA 2026 compete build is the one open.
8. The simulator's own lap 1 time counts from the reset, before the first command. Compare flying laps (lap 2 on).

## Log columns

`rl_run_TAG.npz` has `rows` and `cols`. Columns are `t` (wall s), `sim_t` (simulator s), `x`, `y`, `yaw`, `v`, `yaw_rate`, `act_steer`, `act_thr` (raw policy output), `steer_cmd`, `thr_cmd` (what was sent) and `col` (collision counter, -1 before the first message).

To make your own policy file, see `../train/export_policy.py`. The AutoDRIVE limits behind the envelope, the shield and the power limit are in `../env/AUTODRIVE_PHYSICS.md`.
