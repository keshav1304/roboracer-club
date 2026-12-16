"""Follow the gap: reactive driving from the lidar alone. No map, no AMCL.

Port of the F1TENTH Lab 4 node (f1tenth_lab4/gap_follow/reactive_node.py) to
this car. The method is unchanged; the constants that were written as beam
counts for the sim lidar (1080 beams, 4 per degree, -135..+135 deg) are
expressed in degrees here so they work with any scan resolution.

Each /scan:
  1. Preprocess: NaN / no-return -> inf, then a sliding-window mean
     (Lab 4: 25 beams = 6.25 deg).
  2. Disparity extension: where neighbouring ranges jump by >= 2.5 m, copy the
     nearer range over the next 3.75 deg (Lab 4: 15 beams).
  3. Bubble: find the closest point within +-90 deg and zero every beam within
     atan(0.42 / d) of it (Lab 4: bubble radius 0.42 m).
  4. Max gap: the longest run of ranges >= 0.5 m.
  5. Best point: the middle of the longest run of ranges >= 2.5 m inside the
     gap. (If no beam in the gap reaches 2.5 m, aim at the gap's deepest beam;
     Lab 4 fell back to the gap's first beam.)
  6. Steering = the best point's angle, clipped to max_steer and normalized
     to [-1, 1] for /drive (positive = left).
  7. Throttle drops with steering, using the formula from the Lab 4
     levine_obs variant:  speed = max_speed * k / (|steering_rad| + k), k = 0.8,
     floored at min_speed and rate limited on the way up. /drive speed is
     normalized throttle.

Additions for the physical car (not in Lab 4):
  - Time-to-collision brake (the F1TENTH Lab 2 AEB check). For every beam
    within +-ttc_fov ahead:
        closing speed = v * cos(beam angle)         (v from /odom)
        TTC           = (range - ttc_margin) / closing speed
    If the smallest TTC drops below ttc_threshold, throttle goes to 0 and is
    held there for brake_hold seconds (and until TTC recovers), then driving
    resumes from min_speed. If /odom is stale, v is estimated from the
    throttle command (mps_per_throttle).
  - Lidar orientation from TF (base_footprint <- scan frame), including an
    upside-down mount; --angle-offset-deg / --flip override it.
  - The gap search is limited to +-gap_fov (default 90 deg) so a gap behind
    the car is never chosen. Lab 4 searched the full 270 deg in the sim.
  - Stops if anything is within stop_dist straight ahead, or if /scan goes
    quiet for 0.5 s.

Foxglove (fixed frame base_footprint):
    /ftg/markers   green line = chosen gap, red sphere = best point,
                   blue sphere = closest point (bubble center)

Usage:
    python3 follow_the_gap.py [--max-speed 0.24] [--min-speed 0.12]
"""

import argparse
import math

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def _yaw_roll(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    return yaw, roll


class FollowTheGap(Node):
    def __init__(self, p):
        super().__init__("follow_the_gap")
        self.p = p
        self.v_cmd = 0.0
        self.last_scan_t = None
        self.last_t = None
        self.mount = None  # (yaw_offset, flipped)
        self.odom_v = 0.0
        self.odom_t = None
        self.brake_until = 0.0
        if p.angle_offset_deg is not None or p.flip:
            self.mount = (math.radians(p.angle_offset_deg or 0.0), bool(p.flip))
        self.start_t = self.get_clock().now().nanoseconds * 1e-9

        drive_qos = QoSProfile(depth=1)
        drive_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        drive_qos.durability = DurabilityPolicy.VOLATILE
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", drive_qos)
        self.marker_pub = self.create_publisher(MarkerArray, "/ftg/markers", 10)
        self.create_subscription(LaserScan, p.scan_topic, self.lidar_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, p.odom_topic, self._odom_cb, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(0.1, self._watchdog)
        self.get_logger().info(
            f"follow the gap (Lab 4 method): throttle {p.min_speed}..{p.max_speed}, "
            f"drops with steering. TTC brake below {p.ttc_threshold} s. Flip SWB down to drive."
        )

    def _odom_cb(self, msg):
        self.odom_v = float(msg.twist.twist.linear.x)
        self.odom_t = self.get_clock().now().nanoseconds * 1e-9

    def time_to_collision(self, angles, raw, now):
        """Smallest TTC over valid beams within +-ttc_fov, and the speed used.

        Closing speed toward a beam's point is v * cos(angle); beams pointing
        sideways or behind (cos <= 0) can't be hit and are skipped.
        """
        p = self.p
        if self.odom_t is not None and now - self.odom_t < 0.3:
            v = self.odom_v
        else:
            v = self.v_cmd * p.mps_per_throttle   # no fresh odometry: estimate
        if v <= 0.05:
            return math.inf, v
        mask = (np.abs(angles) <= math.radians(p.ttc_fov_deg)) & np.isfinite(raw) & (raw >= p.range_min)
        if not np.any(mask):
            return math.inf, v
        closing = v * np.cos(angles[mask])
        dist = np.maximum(raw[mask] - p.ttc_margin, 0.0)
        ok = closing > 1e-3
        if not np.any(ok):
            return math.inf, v
        return float(np.min(dist[ok] / closing[ok])), v

    # ------------------------------------------------------------------
    # Lab 4 steps
    # ------------------------------------------------------------------

    def preprocess_lidar(self, ranges, window):
        """NaN / no-return -> inf, then the Lab 4 sliding-window mean.

        Same loop as Lab 4: each window's mean overwrites that window before
        the next one is taken, so the smoothing cascades along the scan.
        """
        proc = np.nan_to_num(np.asarray(ranges, dtype=float), nan=np.inf)
        proc[proc < self.p.range_min] = np.inf   # 0 = no echo on this lidar
        for i in range(len(proc) - window):
            proc[i:i + window] = np.mean(proc[i:i + window])
        return proc

    def disparity_extension(self, proc, n_extend):
        """Lab 4: where neighbours jump by >= threshold, copy the nearer range
        over the next n_extend beams."""
        thr = self.p.disparity_threshold
        for i in range(1, len(proc) - n_extend):
            if abs(proc[i] - proc[i - 1]) >= thr:
                proc[i - 1:i + n_extend - 1] = min(proc[i - 1], proc[i])
        return proc

    def find_max_gap(self, free_space_ranges, lo, hi):
        """Start (inclusive) and end (exclusive) of the longest run of beams
        >= gap_threshold, searched within [lo, hi)."""
        max_length = 0
        max_start = lo
        current = 0
        for i in range(lo, hi):
            if free_space_ranges[i] >= self.p.gap_threshold:
                current += 1
                if current > max_length:
                    max_length = current
                    max_start = i - current + 1
            else:
                current = 0
        return max_start, max_start + max_length

    def find_best_point(self, start_i, end_i, ranges):
        """Lab 4: the middle of the longest run of beams >= best_threshold in
        the gap. Falls back to the gap's deepest beam."""
        max_length = 0
        current = 0
        max_start = start_i
        for i in range(start_i, end_i):
            if ranges[i] >= self.p.best_threshold:
                current += 1
                if current > max_length:
                    max_length = current
                    max_start = i - current + 1
            else:
                current = 0
        if max_length == 0:
            return start_i + int(np.argmax(ranges[start_i:end_i]))
        return (max_start + max_start + max_length) / 2

    def lidar_callback(self, data):
        p = self.p
        now = self.get_clock().now().nanoseconds * 1e-9
        self.last_scan_t = now
        if not self._resolve_mount(data.header.frame_id):
            self._drive(0.0, 0.0)
            return
        dt = 1.0 / 30 if self.last_t is None else max(0.0, min(0.2, now - self.last_t))
        self.last_t = now

        # Beams in the vehicle frame, sorted by angle (right to left).
        n = len(data.ranges)
        beam = data.angle_min + data.angle_increment * np.arange(n)
        yaw, flipped = self.mount
        angles = yaw - beam if flipped else yaw + beam
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        order = np.argsort(angles)
        angles = angles[order]
        raw = np.asarray(data.ranges, dtype=float)[order]
        inc = abs(data.angle_increment) or math.radians(0.25)
        per_deg = math.radians(1.0) / inc   # beams per degree (Lab 4 sim lidar: 4)

        # Safety (car only): stop if something is right in front.
        front = np.abs(angles) <= math.radians(p.front_cone_deg)
        valid = np.isfinite(raw) & (raw >= p.range_min)
        if np.any(front & valid) and raw[front & valid].min() <= p.stop_dist:
            self.v_cmd = 0.0
            self._drive(0.0, 0.0)
            self.get_logger().warn("stopping: obstacle within stop distance ahead", throttle_duration_sec=1.0)
            return

        # Safety (car only): time-to-collision brake.
        ttc, v_used = self.time_to_collision(angles, raw, now)
        if ttc < p.ttc_threshold:
            self.brake_until = now + p.brake_hold
            self.get_logger().warn(
                f"TTC brake: {ttc:.2f} s < {p.ttc_threshold} s at {v_used:.2f} m/s", throttle_duration_sec=0.5)
        braking = now < self.brake_until

        # 1. Preprocess.
        window = max(1, int(round(p.window_deg * per_deg)))
        proc = self.preprocess_lidar(raw, window)

        # 2. Disparity extension.
        n_extend = max(1, int(round(p.extend_deg * per_deg)))
        proc = self.disparity_extension(proc, n_extend)

        # 3. Closest point within +-closest_fov, then the bubble around it.
        closest_mask = np.abs(angles) <= math.radians(p.closest_fov_deg)
        idx = np.nonzero(closest_mask)[0]
        if len(idx) == 0:
            self._drive(0.0, 0.0)
            return
        closest = int(idx[np.argmin(proc[idx])])
        d_closest = max(float(proc[closest]), 1e-3)
        bubble = int(math.degrees(math.atan(p.bubble_radius / d_closest)) * per_deg)
        left = max(0, closest - bubble)
        right = min(len(proc), closest + bubble)
        proc[left:right] = 0.0

        # 4. Max gap, searched within +-gap_fov.
        gap_idx = np.nonzero(np.abs(angles) <= math.radians(p.gap_fov_deg))[0]
        lo, hi = int(gap_idx[0]), int(gap_idx[-1]) + 1
        g0, g1 = self.find_max_gap(proc, lo, hi)
        if g1 <= g0:
            self.v_cmd = 0.0
            self._drive(0.0, 0.0)
            self.get_logger().warn("stopping: no gap", throttle_duration_sec=1.0)
            return

        # 5. Best point.
        best = self.find_best_point(g0, g1, proc)
        best_i = int(round(best))
        steering_angle = float(np.interp(best, np.arange(len(angles)), angles))

        # 6. Steering on /drive is normalized by max_steer.
        steering_angle = max(-p.max_steer, min(p.max_steer, steering_angle))

        # 7. Throttle drops with steering (Lab 4 levine_obs formula).
        v_target = p.max_speed * p.speed_k / (abs(steering_angle) + p.speed_k)
        v_target = max(p.min_speed, min(p.max_speed, v_target))
        if braking:
            # TTC brake overrides throttle; keep steering toward the gap.
            self.v_cmd = 0.0
        elif v_target > self.v_cmd:
            self.v_cmd = min(v_target, max(self.v_cmd, p.min_speed) + p.accel * dt)
        else:
            self.v_cmd = v_target

        self._drive(self.v_cmd, steering_angle / p.max_steer)
        best_range = float(proc[min(best_i, len(proc) - 1)])
        self._publish_markers(angles, proc, g0, g1, steering_angle, best_range, closest, d_closest)
        self.get_logger().info(
            f"v={self.v_cmd:.3f}{' BRAKE' if braking else ''}  ttc={ttc:.2f} s  "
            f"steer={math.degrees(steering_angle):+5.1f} deg  "
            f"gap {math.degrees(angles[g0]):+.0f}..{math.degrees(angles[g1 - 1]):+.0f} deg  "
            f"closest {d_closest:.2f} m @ {math.degrees(angles[closest]):+.0f} deg",
            throttle_duration_sec=1.0,
        )

    # ------------------------------------------------------------------
    # Car plumbing
    # ------------------------------------------------------------------

    def _resolve_mount(self, frame):
        """Lidar yaw and upside-down flag from TF, once. Falls back to identity."""
        if self.mount is not None:
            return True
        try:
            t = self.tf_buffer.lookup_transform(self.p.base_frame, frame, rclpy.time.Time())
            yaw, roll = _yaw_roll(t.transform.rotation)
            flipped = abs(abs(roll) - math.pi) < 0.5
            self.mount = (yaw, flipped)
            self.get_logger().info(
                f"lidar mount from TF {self.p.base_frame}<-{frame}: yaw {math.degrees(yaw):.1f} deg, "
                f"{'upside down' if flipped else 'upright'}"
            )
            return True
        except Exception:  # noqa: BLE001
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - self.start_t > 3.0:
                self.mount = (0.0, False)
                self.get_logger().warn(
                    f"no TF {self.p.base_frame}<-{frame}; assuming the lidar faces forward, upright. "
                    "Override with --angle-offset-deg / --flip if steering is mirrored."
                )
                return True
            return False

    def _drive(self, speed, steer_norm):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.p.base_frame
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steer_norm)
        self.drive_pub.publish(msg)

    def _watchdog(self):
        if self.last_scan_t is None:
            self._drive(0.0, 0.0)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_scan_t > 0.5:
            self.v_cmd = 0.0
            self._drive(0.0, 0.0)
            self.get_logger().warn("no /scan for 0.5 s; holding still", throttle_duration_sec=2.0)

    def _publish_markers(self, angles, proc, g0, g1, steer, best_range, closest, d_closest):
        stamp = self.get_clock().now().to_msg()
        cap = self.p.marker_range
        arr = MarkerArray()

        gap = Marker()
        gap.header.frame_id = self.p.base_frame
        gap.header.stamp = stamp
        gap.ns, gap.id, gap.type, gap.action = "ftg", 0, Marker.LINE_STRIP, Marker.ADD
        gap.scale.x = 0.03
        gap.color.g, gap.color.a = 0.9, 1.0
        gap.pose.orientation.w = 1.0
        for i in range(g0, g1, 2):
            rng = min(float(proc[i]), cap)
            gap.points.append(Point(x=rng * math.cos(angles[i]), y=rng * math.sin(angles[i]), z=0.05))
        arr.markers.append(gap)

        def sphere(mid, ang, rng, r, g, b):
            m = Marker()
            m.header.frame_id = self.p.base_frame
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = "ftg", mid, Marker.SPHERE, Marker.ADD
            rng = min(rng, cap)
            m.pose.position.x = rng * math.cos(ang)
            m.pose.position.y = rng * math.sin(ang)
            m.pose.position.z = 0.1
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.15
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 1.0
            return m

        arr.markers.append(sphere(1, steer, best_range, 1.0, 0.1, 0.1))
        arr.markers.append(sphere(2, float(angles[closest]), d_closest, 0.1, 0.3, 1.0))
        self.marker_pub.publish(arr)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Throttle
    p.add_argument("--max-speed", type=float, default=0.24, help="throttle driving straight (default 0.24)")
    p.add_argument("--min-speed", type=float, default=0.12, help="throttle floor in sharp turns (default 0.12)")
    p.add_argument("--speed-k", type=float, default=0.8,
                   help="speed = max_speed * k / (|steer_rad| + k); smaller k slows more in turns (default 0.8)")
    p.add_argument("--accel", type=float, default=0.25, help="max throttle increase per second (default 0.25)")
    # Lab 4 method (beam counts converted to degrees at 4 beams/deg)
    p.add_argument("--window-deg", type=float, default=6.25, help="smoothing window (Lab 4: 25 beams) (default 6.25)")
    p.add_argument("--disparity-threshold", type=float, default=2.5, help="range jump, m (default 2.5)")
    p.add_argument("--extend-deg", type=float, default=3.75, help="disparity extension (Lab 4: 15 beams) (default 3.75)")
    p.add_argument("--closest-fov-deg", type=float, default=90.0, help="closest-point search, +- deg (default 90)")
    p.add_argument("--bubble-radius", type=float, default=0.42, help="bubble around closest point, m (default 0.42)")
    p.add_argument("--gap-threshold", type=float, default=0.5, help="min range counted as free, m (default 0.5)")
    p.add_argument("--best-threshold", type=float, default=2.5,
                   help="best point = middle of the longest run beyond this, m (default 2.5)")
    p.add_argument("--gap-fov-deg", type=float, default=90.0,
                   help="gap search, +- deg; Lab 4 used the full scan in sim (default 90)")
    # Car
    p.add_argument("--max-steer-deg", type=float, default=30.0, help="deg; /drive steering is normalized by it (default 30)")
    p.add_argument("--front-cone-deg", type=float, default=10.0, help="half-angle for the stop check (default 10)")
    p.add_argument("--stop-dist", type=float, default=0.25, help="stop if anything this close ahead, m (default 0.25)")
    # Time-to-collision brake
    p.add_argument("--ttc-threshold", type=float, default=0.4, help="brake if any TTC is below this, s (default 0.4)")
    p.add_argument("--ttc-fov-deg", type=float, default=45.0, help="beams checked for TTC, +- deg (default 45)")
    p.add_argument("--ttc-margin", type=float, default=0.10,
                   help="subtracted from ranges for the car's nose and lidar offset, m (default 0.10)")
    p.add_argument("--brake-hold", type=float, default=0.5, help="hold the brake at least this long, s (default 0.5)")
    p.add_argument("--mps-per-throttle", type=float, default=6.0,
                   help="speed estimate when /odom is stale: m/s at full throttle (default 6.0)")
    p.add_argument("--odom-topic", default="/odom")
    p.add_argument("--range-min", type=float, default=0.05, help="ranges below this = no return (default 0.05)")
    p.add_argument("--marker-range", type=float, default=4.0, help="cap for drawing markers, m (default 4)")
    p.add_argument("--scan-topic", default="/scan")
    p.add_argument("--base-frame", default="base_footprint")
    p.add_argument("--angle-offset-deg", type=float, help="lidar yaw vs forward; skips the TF lookup")
    p.add_argument("--flip", action="store_true", help="lidar mounted upside down (mirrored angles)")
    args, _ros = p.parse_known_args(argv)
    args.max_steer = math.radians(args.max_steer_deg)
    args.min_speed = min(args.min_speed, args.max_speed)
    return args


def main():
    args = parse_args()
    rclpy.init()
    node = FollowTheGap(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._drive(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
