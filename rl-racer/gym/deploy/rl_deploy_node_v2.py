"""Drive the AutoDRIVE car with a gym policy (train/export_policy.py). Needs numpy and ROS 2 only.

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

T = '/autodrive/roboracer_1/'
ap = argparse.ArgumentParser()
ap.add_argument('policy')
ap.add_argument('--laps', type=int, default=3)
ap.add_argument('--tag', default='v2')
ap.add_argument('--grip-shield', action='store_true')
ap.add_argument('--no-envelope', action='store_true')
ap.add_argument('--max-contacts', type=int, default=2)
ap.add_argument('--power-limit', type=float, default=0.0)
ap.add_argument('--log-dir', default='.')
a = ap.parse_args()
P = dict(np.load(a.policy))
assert int(P.get('obs_version', 1)) in (2, 3, 4), 'this node runs gym policies only'
POOL = str(P.get('scan_pool', 'mean'))              # run11: 'meanmin' (obs v3) adds 108 min-pooled bins
MEMORY = [int(k) for k in P.get('memory_offsets', ())]   # obs v4: past scans, this many control steps back
HZ, DT = float(P['control_hz']), 1.0 / float(P['control_hz'])
MAXT, MAXS, L = float(P['max_throttle']), float(P['max_steer']), float(P['wheelbase'])
BRAKE, MIN_T = float(P['brake_zone']), float(P['min_drive_throttle'])
ENV_V, ENV_W = P['env_speeds'], P['env_wheel']


def preprocess_scan(ranges):
    scan = np.asarray(ranges, dtype=np.float32)
    mr = float(P['max_range'])
    scan = np.clip(np.nan_to_num(scan, nan=mr, posinf=mr, neginf=0.0), 0.0, mr)
    parts = np.array_split(scan, int(P['lidar_bins']))
    counts = np.array([len(c) for c in parts])      # summed in float64 as ../env/contract.py does, so values match
    bins = [(np.add.reduceat(scan.astype(np.float64), np.r_[0, np.cumsum(counts)[:-1]]) / counts / mr).astype(np.float32)]
    if POOL == 'meanmin':
        bins.append(np.array([c.min() for c in parts], dtype=np.float32) / mr)
    return np.concatenate(bins)


class ScanMemory:
    """Copy of ScanMemory in ../env/contract.py (this file must run alone); ../env/test_v2.py compares the two."""

    def __init__(self):
        self.past = []

    def update(self, ranges, x, y, yaw, speed):
        if not MEMORY:
            return np.zeros(0, np.float32)
        if self.past and math.hypot(x - self.past[-1][1], y - self.past[-1][2]) > 0.5 + 0.25 * abs(speed):
            self.past = []                           # AutoDRIVE moved the car after a wall hit
        mr, far = float(P['max_range']), float(P['memory_dist_norm'])
        scan = np.asarray(ranges, dtype=np.float32)
        scan = np.clip(np.nan_to_num(scan, nan=mr, posinf=mr, neginf=0.0), 0.0, mr)
        near = np.array([c.min() for c in np.array_split(scan, int(P['lidar_bins']))], dtype=np.float32) / mr
        self.past = self.past[-max(MEMORY):] + [(near.reshape(-1, 2).min(1), x, y, yaw)]
        c, s, out = math.cos(yaw), math.sin(yaw), []
        for k in MEMORY:
            old, px, py, pyaw = self.past[max(0, len(self.past) - 1 - k)]
            dx, dy, turn = px - x, py - y, pyaw - yaw
            out += [old, np.clip([(c * dx + s * dy) / far, (-s * dx + c * dy) / far,
                                  math.atan2(math.sin(turn), math.cos(turn)) / math.pi], -1.0, 1.0)]
        return np.concatenate(out).astype(np.float32)


CONVS = [(P[f'c{i + 1}w'], P[f'c{i + 1}b'], int(st)) for i, st in enumerate(np.ravel(P.get('conv_strides', ())))]


def actor(obs):
    """Copy of actor_numpy in ../env/contract.py; ../env/test_v2.py compares the two. run17 on (keys c1w...): the
    scan part of obs goes through 1D convolutions (kernel 5, padding 2, ReLU) before joining obs in front of w1."""
    x = obs
    if CONVS:
        h = obs[:int(P['scan_channels']) * int(P['scan_bins'])].reshape(int(P['scan_channels']), -1)
        for cw, cb, st in CONVS:
            k = cw.shape[2]
            win = np.lib.stride_tricks.sliding_window_view(np.pad(h, ((0, 0), (k // 2, k // 2))), k, axis=1)[:, ::st]
            h = np.maximum(np.einsum('ock,clk->ol', cw, win) + cb[:, None], 0.0)
        x = np.concatenate([h.ravel(), obs])
    h = np.tanh(P['w1'] @ x + P['b1'])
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
memory = ScanMemory()
over, coasting, limited = 0, False, 0
running = True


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
        obs = np.concatenate([preprocess_scan(S['scan']), np.asarray(tail, np.float32),
                              memory.update(S['scan'], p.x, p.y, yaw, v)]).astype(np.float32)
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
        send(thr_cmd, steer_cmd)
        last_steer, last_thr_action = steer_cmd, float(act[1])
        rows.append((now - t0, sim, p.x, p.y, yaw, v, yaw_rate, *act, steer_cmd, thr_cmd,
                     -1 if S['col'] is None else S['col']))
        if laps0 is None and S['laps'] is not None:
            laps0, col0 = S['laps'], S['col'] or 0
        if laps0 is not None and S['laps'] is not None and S['laps'] - laps0 > lap_seen:
            lap_seen = S['laps'] - laps0
            print(f'LAP {lap_seen}: {S["last_lap"]:.3f} s, wall contacts so far {(S["col"] or 0) - col0}', flush=True)
            if lap_seen >= a.laps:
                break
        if S['col'] is not None and col0 is not None and S['col'] - col0 > hits_seen:
            hits_seen = S['col'] - col0
            print(f'WALL CONTACT {hits_seen} at ({p.x:.2f}, {p.y:.2f}), {v:.1f} m/s', flush=True)
            if hits_seen >= a.max_contacts:
                print('too many wall contacts, stopping', flush=True)
                break
finally:
    for _ in range(10):
        send(0.0, 0.0)
        time.sleep(0.02)
    log = os.path.join(a.log_dir, f'rl_run_{a.tag}.npz')
    r = np.array(rows)
    late = int(np.sum(np.diff(r[:, 1]) > 0.1)) if len(r) > 1 else 0
    np.savez(log, rows=r, cols=np.array(['t', 'sim_t', 'x', 'y', 'yaw', 'v', 'yaw_rate', 'act_steer', 'act_thr',
                                         'steer_cmd', 'thr_cmd', 'col']))
    print(f'stopped: {lap_seen} laps, wall contacts {(S["col"] or 0) - (col0 or 0)}, {len(rows)} steps, '
          f'{late} late steps (>0.1 s), power limit active {limited} steps, log {log}', flush=True)
    node.destroy_node()
    rclpy.shutdown()
