"""PHYSICS TEST (copy of rl_deploy_node_v2.py): the policy drives and steers, and whenever the car is fast, fairly
straight and has room ahead, the throttle is overridden with a test command until the car slows down:
  --mode brake   throttle_command 0 (all four wheels brake) until below 0.3 m/s, held 0.5 s more
  --mode lift    throttle_command --lift-thr (default 0.02, i.e. asking for about 0.5 m/s) until below 1.0 m/s
Trigger speeds cycle through --speeds so the tests cover low to high speed. Runs for --duration simulator seconds,
whatever the laps and wall contacts. The log has an extra column 'test' (1 while the test command is applied).

  (run7's policy was removed 2026-12-31: git show 4329338:rl-racer/gym/policies/rl_policy_run7_L_50M.npz > rl_policy_run7_L_50M.npz)
  python3 tools/physics_test_node.py rl_policy_run7_L_50M.npz --car roboracer_1 --mode brake --tag brake_icra26
Original description:
Drive the AutoDRIVE car with a gym policy (train/export_policy.py). Needs numpy and ROS 2 only.

  python3 rl_deploy_node_v2.py rl_policy_v2.npz --laps 3 --tag first_try
  --grip-shield    add the grip shield (coast while a corner asks for more grip than the car has; off by default:
                   v2 policies are trained without it)
  --no-envelope    send the raw action as steering (only for policies trained with use_envelope False)
  --power-limit A  while speed x yaw rate > A m/s^2, throttle may not exceed the value that holds the current speed
                   (no extra drive force mid-corner, never 0 so the wheels do not brake). Off by default

One step every 50 ms of SIMULATOR time, with a watchdog, zero commands on exit and a log, and the
v2 contract from the .npz:
  observation  108 LiDAR bins, speed / 8, last steering command, last throttle action, yaw rate / 4 (from the
               change of odometry yaw over the last control step), two accelerations / 10 (from odometry speed)
  action       action[0] x the steering envelope at the current speed -> steering_command
               action[1] < -0.9 -> throttle_command 0 (brakes all four wheels), else 0.005 .. 0.32
Pitfalls from deploy/README.md all apply: keep AutoDRIVE in the background (late steps are what crash
policies), start only the bridge, check the compete build is open.
"""
import argparse
import math
import os
import signal
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Int32

ap = argparse.ArgumentParser()
ap.add_argument('policy')
ap.add_argument('--laps', type=int, default=3)
ap.add_argument('--tag', default='v2')
ap.add_argument('--grip-shield', action='store_true')
ap.add_argument('--no-envelope', action='store_true')
ap.add_argument('--max-contacts', type=int, default=2)
ap.add_argument('--power-limit', type=float, default=0.0)
ap.add_argument('--log-dir', default='.')
ap.add_argument('--car', default='roboracer_1')
ap.add_argument('--mode', choices=('brake', 'lift'), default='brake')
ap.add_argument('--lift-thr', type=float, default=0.02)
ap.add_argument('--speeds', default='2.5,4,5.5,7')
ap.add_argument('--duration', type=float, default=90.0)
a = ap.parse_args()
T = f'/autodrive/{a.car}/'
SPEEDS = [float(x) for x in a.speeds.split(',')]
P = dict(np.load(a.policy))
assert int(P.get('obs_version', 1)) == 2, 'this node runs gym policies only'
HZ, DT = float(P['control_hz']), 1.0 / float(P['control_hz'])
MAXT, MAXS, L = float(P['max_throttle']), float(P['max_steer']), float(P['wheelbase'])
BRAKE, MIN_T = float(P['brake_zone']), float(P['min_drive_throttle'])
ENV_V, ENV_W = P['env_speeds'], P['env_wheel']


def preprocess_scan(ranges):
    scan = np.asarray(ranges, dtype=np.float32)
    mr = float(P['max_range'])
    scan = np.clip(np.nan_to_num(scan, nan=mr, posinf=mr, neginf=0.0), 0.0, mr)
    return np.array([c.mean() for c in np.array_split(scan, int(P['lidar_bins']))], dtype=np.float32) / mr


def actor(obs):
    h = np.tanh(P['w1'] @ obs + P['b1'])
    h = np.tanh(P['w2'] @ h + P['b2'])
    return np.clip(P['w3'] @ h + P['b3'], -1.0, 1.0)


def to_commands(act, v):
    limit = 1.0 if a.no_envelope else float(np.interp(abs(v), ENV_V, ENV_W)) / MAXS
    steer = float(act[0] * limit)
    thr = 0.0 if act[1] < BRAKE else max(MIN_T, MAXT * (act[1] - BRAKE) / (1.0 - BRAKE))
    return steer, thr


rclpy.init(args=None, signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
node = rclpy.create_node('rl_deploy_v2')
be = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
S = {'scan': None, 'scan_t': 0.0, 'odom': None, 'odom_t': 0.0, 'laps': None, 'col': None, 'last_lap': None,
     'lap_time': None, 'sim': 0.0}


def on_lap_time(m):
    if S['lap_time'] is not None:
        S['sim'] += m.data - S['lap_time'] if m.data >= S['lap_time'] else m.data
    S['lap_time'] = m.data


node.create_subscription(LaserScan, T + 'lidar', lambda m: S.update(scan=m.ranges, scan_t=time.time()), be)
node.create_subscription(Odometry, T + 'odom', lambda m: S.update(odom=m, odom_t=time.time()), be)
node.create_subscription(Int32, T + 'lap_count', lambda m: S.update(laps=m.data), 10)
node.create_subscription(Int32, T + 'collision_count', lambda m: S.update(col=m.data), 10)
node.create_subscription(Float32, T + 'last_lap_time', lambda m: S.update(last_lap=m.data), 10)
node.create_subscription(Float32, T + 'lap_time', on_lap_time, 10)
pub_t = node.create_publisher(Float32, T + 'throttle_command', 1)
pub_s = node.create_publisher(Float32, T + 'steering_command', 1)
rows, laps0, col0, lap_seen, hits_seen = [], None, None, 0, 0
last_steer, last_thr_action = 0.0, -1.0
v_hist, prev_yaw, prev_sim = None, None, None
over, coasting, limited = 0, False, 0
running = True
test_on, test_t0, test_end, next_ok, trig_i, n_tests = False, 0.0, None, 0.0, 0, 0
wait_since = None


def clear_ahead(scan, half_deg=10.0):
    r = np.nan_to_num(np.asarray(scan, np.float32), nan=10.0, posinf=10.0)
    n = len(r); amin, ainc = -2.3561899, 4.712389 / (n - 1)
    ang = amin + np.arange(n) * ainc
    return float(r[np.abs(ang) < math.radians(half_deg)].min())


def send(thr, steer):
    pub_t.publish(Float32(data=float(thr)))
    pub_s.publish(Float32(data=float(steer)))


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
print(f'policy {P["source"]}, {a.laps} laps, envelope {"off" if a.no_envelope else "on"}, '
      f'grip shield {"on" if a.grip_shield else "off"}, '
      f'power limit {a.power_limit if a.power_limit else "off"}', flush=True)
t0, next_sim = time.time(), None
try:
    while running and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.002)
        now = time.time()
        if S['lap_time'] is None:
            continue
        if next_sim is None:
            next_sim = S['sim']
        if S['sim'] < next_sim:
            if now - max(S['scan_t'], S['odom_t']) > 0.5:
                send(0.0, 0.0)
            continue
        next_sim += DT
        if S['sim'] > next_sim:
            next_sim = S['sim'] + DT
        if S['scan'] is None or S['odom'] is None or now - S['scan_t'] > 0.5 or now - S['odom_t'] > 0.5:
            send(0.0, 0.0)
            continue
        o = S['odom']
        p, q, v = o.pose.pose.position, o.pose.pose.orientation, o.twist.twist.linear.x
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        sim = S['sim']
        if prev_yaw is None:
            yaw_rate, v_hist = 0.0, [v, v, v]
        else:
            dts = max(1e-3, sim - prev_sim)
            yaw_rate = math.atan2(math.sin(yaw - prev_yaw), math.cos(yaw - prev_yaw)) / dts
            v_hist = [v] + v_hist[:2]
        prev_yaw, prev_sim = yaw, sim
        acc_now = (v_hist[0] - v_hist[1]) / DT / float(P['accel_norm'])
        acc_prev = (v_hist[1] - v_hist[2]) / DT / float(P['accel_norm'])
        tail = [np.clip(v / float(P['speed_norm']), 0, 1), last_steer, last_thr_action,
                np.clip(yaw_rate / float(P['yaw_rate_norm']), -1, 1), np.clip(acc_now, -1, 1), np.clip(acc_prev, -1, 1)]
        obs = np.concatenate([preprocess_scan(S['scan']), np.asarray(tail, np.float32)]).astype(np.float32)
        act = actor(obs)
        steer_cmd, thr_cmd = to_commands(act, v)
        if a.grip_shield:
            dem = v * v * math.tan(abs(steer_cmd) * MAXS) / L
            over = over + 1 if dem > 9.2 else 0
            coasting = (coasting and dem > 8.8) or over >= 2
            if coasting:
                thr_cmd = 0.0
        if a.power_limit and abs(v * yaw_rate) > a.power_limit and thr_cmd > max(MIN_T, v / 24.6):
            thr_cmd = max(MIN_T, v / 24.6)                  # 24.6 m/s per unit throttle, measured
            limited += 1
        # ---- physics test override
        room = clear_ahead(S['scan'])
        if not test_on:                                     # skip a trigger speed that has not come up for 8 s
            wait_since = sim if wait_since is None else wait_since
            if sim - wait_since > 8.0:
                trig_i, wait_since = trig_i + 1, sim
        if not test_on and sim >= next_ok and v >= SPEEDS[trig_i % len(SPEEDS)] and abs(steer_cmd) < 0.4 \
                and room > v * v / 10.0 + 1.0:
            test_on, test_t0, test_end, wait_since = True, sim, None, None
            n_tests += 1
            print(f'TEST {n_tests} ({a.mode}) at {v:.2f} m/s, room ahead {room:.1f} m', flush=True)
        if test_on:
            low = 0.3 if a.mode == 'brake' else 1.0
            if v < low and test_end is None:
                test_end = sim + (0.5 if a.mode == 'brake' else 0.0)
            if (test_end is not None and sim >= test_end) or sim - test_t0 > 3.0 or room < 0.8:
                test_on, next_ok, trig_i = False, sim + 1.5, trig_i + 1
            else:
                thr_cmd = 0.0 if a.mode == 'brake' else a.lift_thr
        send(thr_cmd, steer_cmd)
        last_steer = steer_cmd
        last_thr_action = float(act[1]) if not test_on else (-1.0 if a.mode == 'brake' else
                                                               BRAKE + (1 - BRAKE) * a.lift_thr / MAXT)
        rows.append((now - t0, sim, p.x, p.y, yaw, v, yaw_rate, *act, steer_cmd, thr_cmd,
                     -1 if S['col'] is None else S['col'], 1.0 if test_on else 0.0))
        if next_sim is not None and rows and sim - rows[0][1] > a.duration:
            break
        if laps0 is None and S['laps'] is not None:
            laps0, col0 = S['laps'], S['col'] or 0
        if laps0 is not None and S['laps'] is not None and S['laps'] - laps0 > lap_seen:
            lap_seen = S['laps'] - laps0
            print(f'LAP {lap_seen}: {S["last_lap"]:.3f} s, wall contacts so far {(S["col"] or 0) - col0}', flush=True)
            pass
        if S['col'] is not None and col0 is not None and S['col'] - col0 > hits_seen:
            hits_seen = S['col'] - col0
            print(f'WALL CONTACT {hits_seen} at ({p.x:.2f}, {p.y:.2f}), {v:.1f} m/s', flush=True)
            pass
finally:
    for _ in range(10):
        send(0.0, 0.0)
        time.sleep(0.02)
    log = os.path.join(a.log_dir, f'phys_{a.tag}.npz')
    r = np.array(rows)
    late = int(np.sum(np.diff(r[:, 1]) > 0.1)) if len(r) > 1 else 0
    np.savez(log, rows=r, cols=np.array(['t', 'sim_t', 'x', 'y', 'yaw', 'v', 'yaw_rate', 'act_steer', 'act_thr',
                                         'steer_cmd', 'thr_cmd', 'col', 'test']))
    print(f'tests: {n_tests}', flush=True)
    print(f'stopped: {lap_seen} laps, wall contacts {(S["col"] or 0) - (col0 or 0)}, {len(rows)} steps, '
          f'{late} late steps (>0.1 s), power limit active {limited} steps, log {log}', flush=True)
    node.destroy_node()
    rclpy.shutdown()
