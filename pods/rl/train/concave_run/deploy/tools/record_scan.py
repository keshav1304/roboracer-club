"""Record what the car sees: every LiDAR scan with the latest odometry, while another node drives.
  python3 tools/record_scan.py <seconds> <out.npz> [car]      car: roboracer_1 (ICRA 2026, default) or f1tenth_1
Saves t, x, y, yaw, v (one row per scan), ranges (n_scans x n_beams) and the scan's angle_min, angle_increment,
range_max."""
import math, sys, time, rclpy
import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
dur, out = float(sys.argv[1]), sys.argv[2]
T = f"/autodrive/{sys.argv[3] if len(sys.argv) > 3 else 'roboracer_1'}/"
be = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
rclpy.init(); n = rclpy.create_node('record_scan')
S = {'odom': None, 'meta': None}; rows, scans = [], []
def odom(m): S['odom'] = m
def scan(m):
    if S['odom'] is None: return
    o = S['odom'].pose.pose; q = o.orientation; tw = S['odom'].twist.twist.linear
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    rows.append((time.time(), o.position.x, o.position.y, yaw, math.hypot(tw.x, tw.y)))
    scans.append(np.asarray(m.ranges, np.float32))
    S['meta'] = (m.angle_min, m.angle_increment, m.range_max)
n.create_subscription(Odometry, T + 'odom', odom, be)
n.create_subscription(LaserScan, T + 'lidar', scan, be)
t0 = time.time()
while time.time() - t0 < dur: rclpy.spin_once(n, timeout_sec=0.02)
R = np.array(rows)
np.savez(out, t=R[:, 0] - R[0, 0], x=R[:, 1], y=R[:, 2], yaw=R[:, 3], v=R[:, 4], ranges=np.stack(scans),
         angle_min=S['meta'][0], angle_increment=S['meta'][1], range_max=S['meta'][2])
print(f'saved {len(rows)} scans ({len(scans[0])} beams) to {out}')
n.destroy_node(); rclpy.shutdown()
