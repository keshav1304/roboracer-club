"""Pure pursuit on a saved map, following a raceline drawn in the editor.

Generalizes labs/tests/circle_pursuit.py (in ~/jupyter_ws/neoracer-os on the
car): the raceline comes from
<maps>/<name>_raceline.csv (written by raceline_editor.py) instead of a
hardcoded rounded rectangle, and the map is chosen with --map.

Steering law (same as the ICRA 2026 sim node):
    lookahead point = first raceline point >= L ahead of the nearest
    gamma           = 2 * y_local / L^2
    steering        = atan(gamma * wheelbase), clipped, normalized to [-1, 1]
On /drive, positive steering is left. /drive speed is normalized throttle
(the throttle node clamps it to [-1, 1] and scales by its cap).

Speed is inversely proportional to the upcoming curvature:
    kappa = max |curvature| over the next (L + preview) meters of raceline
    v     = clip(max_speed * (1/kappa) / full_speed_radius, min_speed, max_speed)
so any radius >= full_speed_radius runs at max_speed, and tighter turns slow
down in proportion. The command is rate limited (accel / decel per second).

Lookahead grows with the speed command:
    L = L_min + (L_max - L_min) * (v - min_speed) / (max_speed - min_speed)

Obstacle avoidance (on by default, --no-avoid to disable): lidar points in space the
saved map says is free are tracked as obstacles on the line ahead; each tick
the car tracks the cheapest sideways shift of the raceline that clears them
(blend out, pass, blend back), or stops if none fits. Foxglove: /avoid/markers.

Time-to-collision brake (the F1TENTH Lab 2 AEB check), front band only.
Only lidar points in a band straight ahead count: within +-ttc_fov (45 deg) of
forward and within ttc_band of the centerline, so walls beside the car in
corners are ignored. For those points:
    TTC = (range - ttc_margin) / (v * cos(beam angle))     v from /odom
If the smallest TTC drops below ttc_threshold, or anything in the band is
within stop_dist, throttle goes to 0 for at least brake_hold seconds
(and until it's clear); steering keeps tracking the line, and speed ramps
back up from min_speed. If /scan goes quiet for 0.5 s the car stops. If /odom
is stale, v is estimated from the throttle command (mps_per_throttle).

Foxglove, fixed frame map:
    /map                 the saved grid (AMCL reads it from here)
    /pursuit/path        the raceline
    /pursuit/markers     green line, blue nearest point, red lookahead
    /scan                lidar, once AMCL has a pose

Usage:
    python3 pure_pursuit.py --map track1 [--max-speed 0.36] [--min-speed 0.16]
        [--full-speed-radius 1.6] [--lookahead-min 0.45] [--lookahead-max 1.45]
"""

import argparse
import math
import os
from pathlib import Path

import warnings

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as NavPath
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # scipy 1.8 on the Jetson warns about numpy 1.26
    from scipy.ndimage import distance_transform_edt

MAPS_DIR = Path(
    os.environ.get(
        "RACING_MAPS_DIR",
        Path.home() / "osracer_ws/src/osracer/osracer_slam/maps",
    )
)


def load_raceline(csv_path):
    """Read x,y rows. Lines starting with # are comments."""
    points = []
    for line in Path(csv_path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        x, y = line.split(",")[:2]
        points.append((float(x), float(y)))
    if len(points) < 3:
        raise ValueError(f"{csv_path} has fewer than 3 points")
    return points


def load_occupancy(yaml_path):
    """Read a map_server yaml+pgm into an OccupancyGrid. Row 0 is the bottom."""
    meta = {}
    for line in Path(yaml_path).read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    image = Path(yaml_path).parent / meta["image"]
    resolution = float(meta["resolution"])
    origin = [float(v) for v in meta["origin"].strip("[]").split(",")]
    occupied_thresh = float(meta.get("occupied_thresh", 0.65))
    free_thresh = float(meta.get("free_thresh", 0.25))
    negate = int(meta.get("negate", 0))

    raw = image.read_bytes()
    header, rest = raw.split(b"\n", 1)
    if header != b"P5":
        raise ValueError(f"{image} is not a binary PGM")
    while rest.startswith(b"#"):
        rest = rest.split(b"\n", 1)[1]
    size, rest = rest.split(b"\n", 1)
    width, height = (int(v) for v in size.split())
    _maxv, pixels = rest.split(b"\n", 1)
    pixels = pixels[: width * height]

    data = []
    for row in range(height - 1, -1, -1):
        for col in range(width):
            shade = pixels[row * width + col] / 255.0
            occ = shade if negate else 1.0 - shade
            if occ > occupied_thresh:
                data.append(100)
            elif occ < free_thresh:
                data.append(0)
            else:
                data.append(-1)

    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.resolution = resolution
    grid.info.width = width
    grid.info.height = height
    grid.info.origin.position.x = origin[0]
    grid.info.origin.position.y = origin[1]
    grid.info.origin.orientation.w = 1.0
    grid.data = data
    return grid


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def roll_from_quaternion(x, y, z, w):
    return math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))


def closed_loop_geometry(points, span_m=0.15):
    """Per-point |curvature| (1/m) and mean spacing for a closed raceline.

    Curvature is 1 / circumradius of (p[i-k], p[i], p[i+k]) with k chosen so
    the three points span about +-span_m, which filters waypoint jitter.
    """
    n = len(points)
    seg = [math.hypot(points[(i + 1) % n][0] - points[i][0],
                      points[(i + 1) % n][1] - points[i][1]) for i in range(n)]
    ds = max(sum(seg) / n, 1e-3)
    k = max(1, int(round(span_m / ds)))
    kappa = []
    for i in range(n):
        ax, ay = points[(i - k) % n]
        px, py = points[i]
        bx, by = points[(i + k) % n]
        a = math.hypot(px - ax, py - ay)
        b = math.hypot(bx - px, by - py)
        c = math.hypot(bx - ax, by - ay)
        cross = abs((px - ax) * (by - ay) - (py - ay) * (bx - ax))
        kappa.append(0.0 if a * b * c < 1e-12 else 2.0 * cross / (a * b * c))
    return kappa, ds


# ---------------------------------------------------------------------------
# Obstacle avoidance: shift sideways from the raceline (part of pure pursuit).
#
# Detection: a lidar point (in the map frame) is an obstacle if the saved map
# says its cell is free and at least wall_margin from any wall or unknown cell.
# Obstacle points near the raceline ahead are projected to (k, d): k = steps
# ahead along the line (5 cm each), d = signed sideways offset (+ = left), and
# grouped into blobs that must persist for persist_scans scans.
#
# Planning, every control tick: candidate shifts d_target build an offset
# profile along the line (blend out with a quintic smoothstep, hold past the
# obstacles, blend back). A candidate is ruled out if it passes within
# half_width + margin of a blob, gets closer to a wall than the raceline
# already is, or turns tighter than the car can. Cost = w_shift * mean|d| +
# w_switch * |d_target - previous|. With no obstacles the only candidate is 0,
# which also rejoins the line. If nothing fits, the state is BLOCKED.
# ---------------------------------------------------------------------------

def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def _curvature(xy, step):
    """|curvature| per point of an open polyline, 3-point circumradius at +-step."""
    n = len(xy)
    k = np.zeros(n)
    if n < 2 * step + 1:
        return k
    a = xy[:-2 * step]
    p = xy[step:-step]
    b = xy[2 * step:]
    ab = np.linalg.norm(b - a, axis=1)
    ap = np.linalg.norm(p - a, axis=1)
    pb = np.linalg.norm(b - p, axis=1)
    cross = np.abs((p[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]) - (p[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]))
    den = ab * ap * pb
    k[step:-step] = np.where(den > 1e-12, 2.0 * cross / np.maximum(den, 1e-12), 0.0)
    return k


class Avoider:
    def __init__(self, points, kappa, grid, p):
        """points: raceline [(x, y)] (closed, ~uniform spacing); kappa: its
        |curvature| per point; grid: nav_msgs OccupancyGrid of the saved map;
        p: argparse namespace with the avoidance parameters."""
        self.p = p
        self.P = np.asarray(points, dtype=float)
        self.N = len(self.P)
        self.kappa_line = np.asarray(kappa, dtype=float)
        seg = np.linalg.norm(np.roll(self.P, -1, axis=0) - self.P, axis=1)
        self.ds = max(float(seg.mean()), 1e-3)
        tang = np.roll(self.P, -1, axis=0) - np.roll(self.P, 1, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        self.T = tang
        self.Nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)   # left normal

        # Distance (m) from each map cell to the nearest non-free cell.
        self.res = float(grid.info.resolution)
        self.ox = float(grid.info.origin.position.x)
        self.oy = float(grid.info.origin.position.y)
        self.W = int(grid.info.width)
        self.H = int(grid.info.height)
        occ = np.asarray(grid.data, dtype=np.int16).reshape(self.H, self.W)   # row 0 = bottom
        free = occ == 0
        self.dist = distance_transform_edt(free) * self.res
        self.base_clear = self.dist_at(self.P)

        self.tracks = []          # each: dict(k0, k1 absolute index, d0, d1, hits, misses)
        self.prev_target = 0.0
        self.state = "RACING"
        self.enabled = True       # cleared while localization is uncertain

        # Step counts from meters.
        self.steps = lambda m: max(1, int(round(m / self.ds)))
        self.shifts = [float(s) for s in str(p.avoid_shifts).split(",") if s.strip()]
        if 0.0 not in self.shifts:
            self.shifts.append(0.0)

    # ------------------------------------------------------------------ map
    def dist_at(self, xy):
        xy = np.atleast_2d(xy)
        c = np.floor((xy[:, 0] - self.ox) / self.res).astype(int)
        r = np.floor((xy[:, 1] - self.oy) / self.res).astype(int)
        inside = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
        out = np.zeros(len(xy))
        out[inside] = self.dist[r[inside], c[inside]]
        return out

    def offset_of(self, x, y, i):
        """Signed sideways offset of (x, y) from raceline point i (+ = left)."""
        return float((x - self.P[i, 0]) * self.Nrm[i, 0] + (y - self.P[i, 1]) * self.Nrm[i, 1])

    def _rel(self, k_abs, car_i):
        """Steps from the car to an absolute raceline index, in (-N/2, N/2]."""
        k = (k_abs - car_i) % self.N
        return k - self.N if k > self.N / 2 else k

    # ------------------------------------------------------------ detection
    def update_scan(self, pts_map, car_i):
        """pts_map: (M, 2) lidar points in the map frame. car_i: raceline
        index nearest the car. Updates the tracked obstacles."""
        p = self.p
        if not self.enabled:
            self.tracks = []
            return
        pts = np.asarray(pts_map, dtype=float).reshape(-1, 2)
        blobs = []
        if len(pts):
            pts = pts[self.dist_at(pts) > p.wall_margin]
        if len(pts):
            # Project onto the raceline window ahead of the car.
            back = self.steps(0.3)
            ahead = self.steps(p.detect_range)
            win = (car_i + np.arange(-back, ahead + 1)) % self.N
            diff = pts[:, None, :] - self.P[win][None, :, :]
            d2 = np.einsum("mkj,mkj->mk", diff, diff)
            j = np.argmin(d2, axis=1)
            idx = win[j]
            lateral = np.einsum("mj,mj->m", pts - self.P[idx], self.Nrm[idx])
            k_rel = j - back
            reach = max(abs(s) for s in self.shifts) + p.half_width + p.avoid_margin + 0.1
            keep = (k_rel > 0) & (np.abs(lateral) <= reach)
            k_rel, lateral = k_rel[keep], lateral[keep]
            if len(k_rel):
                order = np.argsort(k_rel)
                k_rel, lateral = k_rel[order], lateral[order]
                gap_k = self.steps(0.15)
                start = 0
                for i in range(1, len(k_rel) + 1):
                    split = (i == len(k_rel) or k_rel[i] - k_rel[i - 1] > gap_k
                             or abs(lateral[i] - lateral[i - 1]) > 0.15)
                    if split:
                        ks, ds_ = k_rel[start:i], lateral[start:i]
                        if len(ks) >= p.min_blob_points:
                            blobs.append(dict(k0=car_i + int(ks.min()), k1=car_i + int(ks.max()),
                                              d0=float(ds_.min()), d1=float(ds_.max())))
                        start = i

        # Match blobs to tracks (persistence filter).
        matched = set()
        tol_k = self.steps(0.3)
        for b in blobs:
            bc = 0.5 * (b["k0"] + b["k1"])
            bd = 0.5 * (b["d0"] + b["d1"])
            best = None
            for ti, t in enumerate(self.tracks):
                if ti in matched:
                    continue
                tc = 0.5 * (t["k0"] + t["k1"])
                if abs(self._rel(bc, 0) - self._rel(tc, 0)) <= tol_k and abs(bd - 0.5 * (t["d0"] + t["d1"])) <= 0.25:
                    best = ti
                    break
            if best is None:
                self.tracks.append(dict(b, hits=1, misses=0))
                matched.add(len(self.tracks) - 1)
            else:
                t = self.tracks[best]
                t.update(b)
                t["hits"] += 1
                t["misses"] = 0
                matched.add(best)
        keep_tracks = []
        for ti, t in enumerate(self.tracks):
            if ti not in matched:
                t["misses"] += 1
            behind = self._rel(t["k1"], car_i) < -self.steps(p.avoid_post)
            if t["misses"] < p.persist_scans and not behind:
                keep_tracks.append(t)
        self.tracks = keep_tracks

    def confirmed(self, car_i):
        """Confirmed obstacles relative to the car: list of (k0, k1, d0, d1)."""
        out = []
        for t in self.tracks:
            if t["hits"] >= self.p.persist_scans:
                out.append((self._rel(t["k0"], car_i), self._rel(t["k1"], car_i), t["d0"], t["d1"]))
        return out

    # -------------------------------------------------------------- planning
    def _profile(self, K, d_car, d_target, obstacles):
        p = self.p
        k = np.arange(K, dtype=float)
        blend = self.steps(p.blend_len)
        if not obstacles:
            # Rejoin the line from wherever the car is.
            return d_car * (1.0 - _smoothstep(k / blend))
        k_start = min(o[0] for o in obstacles)
        k_end = max(o[1] for o in obstacles)
        pre = self.steps(p.avoid_pre)
        post = self.steps(p.avoid_post)
        k_in = float(np.clip(k_start - pre, self.steps(p.min_blend), blend))
        k_hold_end = max(k_in, k_end + post)
        d = np.empty(K)
        a = k <= k_in
        d[a] = d_car + (d_target - d_car) * _smoothstep(k[a] / k_in)
        h = (k > k_in) & (k <= k_hold_end)
        d[h] = d_target
        o = k > k_hold_end
        d[o] = d_target * (1.0 - _smoothstep((k[o] - k_hold_end) / blend))
        return d

    def plan(self, x, y, car_i):
        """Returns dict(path (K,2), state, target, blocked, candidates [(xy, ok)], obstacles)."""
        p = self.p
        obstacles = [o for o in self.confirmed(car_i)
                     if o[1] > -self.steps(p.avoid_post) and o[0] < self.steps(p.detect_range)]
        d_car = self.offset_of(x, y, car_i)
        K = min(self.steps(p.detect_range + p.blend_len + p.avoid_post + 0.5), self.N - 1)
        idx = (car_i + np.arange(K)) % self.N

        targets = self.shifts if obstacles else [0.0]
        hw = p.half_width + p.avoid_margin
        min_k_allowed = 1.0 / p.min_turn_radius
        line_k = self.kappa_line[idx]
        step = self.steps(0.15)

        candidates = []
        best = None
        for dt in targets:
            d = self._profile(K, d_car, dt, obstacles)
            xy = self.P[idx] + d[:, None] * self.Nrm[idx]
            ok = True
            # Obstacles.
            for k0, k1, d0, d1 in obstacles:
                pad = self.steps(p.car_half_length)
                lo, hi = max(0, k0 - pad), min(K, k1 + pad + 1)
                if hi > lo and np.any((d[lo:hi] + hw > d0) & (d[lo:hi] - hw < d1)):
                    ok = False
                    break
            # Walls: never closer than the raceline already is, nor than half_width + margin.
            if ok:
                moved = np.abs(d) > 0.02
                if np.any(moved):
                    need = np.minimum(hw, self.base_clear[idx]) - 0.02
                    if np.any(self.dist_at(xy[moved]) < need[moved]):
                        ok = False
            # Turn radius: no tighter than the car can, or than the line already is there.
            if ok:
                kap = _curvature(xy, step)
                if np.any(kap > np.maximum(min_k_allowed, line_k * 1.1) + 0.2):
                    ok = False
            cost = p.w_shift * float(np.mean(np.abs(d))) + p.w_switch * abs(dt - self.prev_target)
            candidates.append((xy, ok, dt))
            if ok and (best is None or cost < best[0]):
                best = (cost, dt, xy)

        if best is None:
            # Nothing fits: keep the previous shift's path for steering and stop.
            d = self._profile(K, d_car, self.prev_target, obstacles)
            xy = self.P[idx] + d[:, None] * self.Nrm[idx]
            self.state = "BLOCKED"
            return dict(path=xy, state=self.state, target=self.prev_target, blocked=True,
                        candidates=candidates, obstacles=obstacles)

        _, dt, xy = best
        self.prev_target = dt
        if obstacles and abs(dt) > 1e-6:
            self.state = f"AVOID {dt:+.1f}"
        elif abs(d_car) > 0.05:
            self.state = "REJOIN"
        else:
            self.state = "RACING"
        return dict(path=xy, state=self.state, target=dt, blocked=False,
                    candidates=candidates, obstacles=obstacles)


class PurePursuit(Node):
    def __init__(self, args):
        super().__init__("pure_pursuit")
        self.max_speed = args.max_speed
        self.min_speed = min(args.min_speed, args.max_speed)
        self.full_speed_radius = args.full_speed_radius
        self.lookahead_min = args.lookahead_min
        self.lookahead_max = max(args.lookahead_max, args.lookahead_min)
        self.preview = args.preview
        self.accel = args.accel
        self.decel = args.decel
        self.wheelbase = args.wheelbase
        self.max_steer = math.radians(args.max_steer_deg)

        map_yaml = MAPS_DIR / f"{args.map}.yaml"
        raceline_csv = Path(args.raceline) if args.raceline else MAPS_DIR / f"{args.map}_raceline.csv"
        self.points = load_raceline(raceline_csv)
        self.kappa, self.ds = closed_loop_geometry(self.points)
        self.grid = load_occupancy(map_yaml)

        # State: commanded speed (rate limited), lookahead, last nearest index.
        self.v_cmd = 0.0
        self.lookahead = self.lookahead_min
        self.last_nearest = None
        self.last_tick = None

        # TTC brake state.
        self.args = args
        self.mount = None          # lidar (yaw, upside_down) vs base_footprint
        self.odom_v = 0.0
        self.odom_t = None
        self.scan_t = None
        self.ttc = math.inf
        self.brake_until = 0.0
        self.start_t = self.get_clock().now().nanoseconds * 1e-9

        map_qos = QoSProfile(depth=1)
        map_qos.reliability = ReliabilityPolicy.RELIABLE
        map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        map_qos.history = HistoryPolicy.KEEP_LAST
        drive_qos = QoSProfile(depth=1)
        drive_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        drive_qos.durability = DurabilityPolicy.VOLATILE

        self.map_pub = self.create_publisher(OccupancyGrid, "/map", map_qos)
        self.path_pub = self.create_publisher(NavPath, "/pursuit/path", map_qos)
        self.marker_pub = self.create_publisher(MarkerArray, "/pursuit/markers", 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", drive_qos)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(LaserScan, args.scan_topic, self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, args.odom_topic, self._odom_cb, 10)

        # Obstacle avoidance (on unless --no-avoid): shift sideways from the raceline.
        self.avoider = None
        self.avoid_out = None
        self.amcl_cov = 0.0
        if args.avoid:
            self.avoider = Avoider(self.points, self.kappa, self.grid, args)
            self.avoid_pub = self.create_publisher(MarkerArray, "/avoid/markers", 10)
            self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._amcl_cb, 10)

        self.create_timer(0.05, self._tick)
        self.create_timer(2.0, self._publish_map_and_path)
        self._publish_map_and_path()
        r_min = 1.0 / max(max(self.kappa), 1e-6)
        self.get_logger().info(
            f"map={map_yaml.name} raceline={raceline_csv.name} ({len(self.points)} pts, "
            f"tightest radius {r_min:.2f} m). speed {self.min_speed}..{self.max_speed} "
            f"(full at radius >= {self.full_speed_radius} m), "
            f"lookahead {self.lookahead_min}..{self.lookahead_max} m, "
            f"TTC brake below {args.ttc_threshold} s"
            f"{', obstacle avoidance ON' if self.avoider else ''}. "
            "Set the initial pose in Foxglove, then flip SWB down."
        )

    def _amcl_cb(self, msg):
        c = msg.pose.covariance
        self.amcl_cov = float(c[0] + c[7])     # x and y variance, m^2

    # ------------------------------------------------------------------
    # TTC brake
    # ------------------------------------------------------------------

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg):
        self.odom_v = float(msg.twist.twist.linear.x)
        self.odom_t = self._now()

    def _resolve_mount(self, frame):
        """Lidar yaw and upside-down flag from TF, once. Falls back to identity."""
        if self.mount is not None:
            return True
        try:
            t = self.tf_buffer.lookup_transform("base_footprint", frame, rclpy.time.Time())
            q = t.transform.rotation
            yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
            flipped = abs(abs(roll_from_quaternion(q.x, q.y, q.z, q.w)) - math.pi) < 0.5
            self.mount = (yaw, flipped)
            self.get_logger().info(
                f"lidar mount from TF: yaw {math.degrees(yaw):.1f} deg, {'upside down' if flipped else 'upright'}")
            return True
        except Exception:  # noqa: BLE001
            if self._now() - self.start_t > 3.0:
                self.mount = (0.0, False)
                self.get_logger().warn(f"no TF base_footprint<-{frame}; assuming lidar faces forward, upright")
                return True
            return False

    def _scan_cb(self, msg):
        """Update TTC from each scan and arm the brake if needed."""
        a = self.args
        now = self._now()
        self.scan_t = now
        if not self._resolve_mount(msg.header.frame_id):
            return
        n = len(msg.ranges)
        beam = msg.angle_min + msg.angle_increment * np.arange(n)
        yaw, flipped = self.mount
        angles = yaw - beam if flipped else yaw + beam
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        r = np.asarray(msg.ranges, dtype=float)
        valid = np.isfinite(r) & (r >= a.range_min)

        if self.avoider is not None:
            self._update_obstacles(msg.header.frame_id, beam, r, valid)

        # Only the band straight ahead counts: points within +-ttc_fov of
        # forward whose sideways offset is within ttc_band of the centerline.
        # Walls beside the car in a corner are ignored.
        with np.errstate(invalid="ignore"):
            x_fwd = r * np.cos(angles)
            y_side = r * np.sin(angles)
        band = (valid & (x_fwd > 0.0) & (np.abs(y_side) <= a.ttc_band)
                & (np.abs(angles) <= math.radians(a.ttc_fov_deg)))

        # Hard stop: anything in the band within stop_dist ahead.
        if np.any(band) and x_fwd[band].min() <= a.stop_dist:
            self.ttc = 0.0
            self.brake_until = now + a.brake_hold
            self.get_logger().warn("brake: obstacle within stop distance ahead", throttle_duration_sec=0.5)
            return

        # TTC over forward beams.
        if self.odom_t is not None and now - self.odom_t < 0.3:
            v = self.odom_v
        else:
            v = self.v_cmd * a.mps_per_throttle
        self.ttc = math.inf
        if v > 0.05 and np.any(band):
            closing = v * np.cos(angles[band])
            dist = np.maximum(r[band] - a.ttc_margin, 0.0)
            ok = closing > 1e-3
            if np.any(ok):
                self.ttc = float(np.min(dist[ok] / closing[ok]))
        if self.ttc < a.ttc_threshold:
            self.brake_until = now + a.brake_hold
            self.get_logger().warn(
                f"TTC brake: {self.ttc:.2f} s < {a.ttc_threshold} s at {v:.2f} m/s", throttle_duration_sec=0.5)

    def _update_obstacles(self, frame, beam, r, valid):
        """Lidar points -> map frame -> avoider (detection + tracking)."""
        a = self.args
        av = self.avoider
        av.enabled = self.amcl_cov <= a.amcl_cov_max
        if self.last_nearest is None:
            return
        use = valid & (r <= a.detect_range + 0.5)
        try:
            t = self.tf_buffer.lookup_transform("map", frame, rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return
        q = t.transform.rotation
        tr = t.transform.translation
        # Rotation matrix rows for x and y (handles an upside-down lidar too).
        x, y, z, w = q.x, q.y, q.z, q.w
        r00, r01 = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w)
        r10, r11 = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z)
        lx = r[use] * np.cos(beam[use])
        ly = r[use] * np.sin(beam[use])
        pts = np.stack([tr.x + r00 * lx + r01 * ly, tr.y + r10 * lx + r11 * ly], axis=1)
        av.update_scan(pts, self.last_nearest)

    def _publish_avoid_markers(self, out):
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        def strip(mid, xy, r, g, b, alpha, width):
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = "avoid", mid, Marker.LINE_STRIP, Marker.ADD
            m.scale.x = width
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, alpha
            m.pose.orientation.w = 1.0
            for px, py in xy[::2]:
                m.points.append(Point(x=float(px), y=float(py), z=0.03))
            return m

        mid = 1
        for xy, ok, _dt in out["candidates"]:
            arr.markers.append(strip(mid, xy, 0.6, 0.6, 0.6, 0.5 if ok else 0.15, 0.015))
            mid += 1
        color = (1.0, 0.2, 0.2) if out["blocked"] else (0.1, 0.9, 0.3)
        arr.markers.append(strip(mid, out["path"], *color, 1.0, 0.05))
        mid += 1

        av = self.avoider
        ci = self.last_nearest
        for k0, k1, d0, d1 in out["obstacles"]:
            km = int(round(0.5 * (k0 + k1)))
            i = (ci + km) % av.N
            dm = 0.5 * (d0 + d1)
            cx, cy = av.P[i] + dm * av.Nrm[i]
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = "avoid", mid, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(cx), float(cy), 0.1
            yaw = math.atan2(av.T[i, 1], av.T[i, 0])
            m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            m.scale.x = max(0.05, (k1 - k0) * av.ds)
            m.scale.y = max(0.05, d1 - d0)
            m.scale.z = 0.2
            m.color.r, m.color.a = 1.0, 0.8
            arr.markers.append(m)
            mid += 1

        label = Marker()
        label.header.frame_id = "base_footprint"
        label.header.stamp = stamp
        label.ns, label.id, label.type, label.action = "avoid", mid, Marker.TEXT_VIEW_FACING, Marker.ADD
        label.pose.position.z = 0.5
        label.pose.orientation.w = 1.0
        label.scale.z = 0.15
        label.color.r = label.color.g = label.color.b = label.color.a = 1.0
        label.text = out["state"]
        arr.markers.append(label)
        self.avoid_pub.publish(arr)

    def _publish_map_and_path(self):
        stamp = self.get_clock().now().to_msg()
        self.grid.header.stamp = stamp
        self.map_pub.publish(self.grid)

        path = NavPath()
        path.header.frame_id = "map"
        path.header.stamp = stamp
        for x, y in self.points:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        path.poses.append(path.poses[0])
        self.path_pub.publish(path)

        ring = Marker()
        ring.header.frame_id = "map"
        ring.header.stamp = stamp
        ring.ns = "raceline"
        ring.id = 0
        ring.type = Marker.LINE_STRIP
        ring.action = Marker.ADD
        ring.scale.x = 0.04
        ring.color.r = 0.1
        ring.color.g = 0.85
        ring.color.b = 0.2
        ring.color.a = 1.0
        ring.pose.orientation.w = 1.0
        for pose in path.poses:
            ring.points.append(pose.pose.position)
        array = MarkerArray()
        array.markers.append(ring)
        self.marker_pub.publish(array)

    def _nearest(self, x, y):
        """Nearest raceline index. Searches a window around the last match so
        the car can't jump to another part of the track where it passes close
        by; falls back to a global search when it is lost (> 1 m off)."""
        n = len(self.points)

        def best_in(indices):
            best_i, best_d = 0, float("inf")
            for i in indices:
                px, py = self.points[i]
                d = (px - x) ** 2 + (py - y) ** 2
                if d < best_d:
                    best_i, best_d = i, d
            return best_i, best_d

        if self.last_nearest is not None:
            back = int(0.3 / self.ds) + 1
            ahead = int(1.5 / self.ds) + 1
            window = [(self.last_nearest + j) % n for j in range(-back, ahead + 1)]
            i, d = best_in(window)
            if d < 1.0:
                self.last_nearest = i
                return i
        i, _ = best_in(range(n))
        self.last_nearest = i
        return i

    def _target_speed(self, nearest_i):
        """Inverse-curvature speed from the sharpest bend in the preview window."""
        n = len(self.points)
        count = max(1, int((self.lookahead + self.preview) / self.ds))
        kappa = max(self.kappa[(nearest_i + j) % n] for j in range(count + 1))
        if kappa < 1e-6:
            return self.max_speed
        v = self.max_speed * (1.0 / kappa) / self.full_speed_radius
        return max(self.min_speed, min(self.max_speed, v))

    def _lookahead_for(self, v):
        span = self.max_speed - self.min_speed
        frac = 0.0 if span <= 1e-9 else (v - self.min_speed) / span
        frac = max(0.0, min(1.0, frac))
        return self.lookahead_min + (self.lookahead_max - self.lookahead_min) * frac

    def _lookahead(self, x, y):
        """Walk forward from the nearest point until one is lookahead away."""
        start = self._nearest(x, y)
        count = len(self.points)
        for step in range(1, count):
            i = (start + step) % count
            px, py = self.points[i]
            if math.hypot(px - x, py - y) >= self.lookahead:
                return px, py, start
        px, py = self.points[start]
        return px, py, start

    def _lookahead_on(self, path, x, y):
        """First point of a local path (starts at the car) at least L away."""
        d = np.hypot(path[:, 0] - x, path[:, 1] - y)
        far = np.nonzero(d >= self.lookahead)[0]
        i = int(far[0]) if len(far) else len(path) - 1
        return float(path[i, 0]), float(path[i, 1])

    def _speed_for_path(self, path):
        """Inverse-curvature speed over the local path's lookahead + preview."""
        count = max(3, int((self.lookahead + self.preview) / self.ds))
        kap = _curvature(path[:count + 1], max(1, int(round(0.15 / self.ds))))
        k = float(kap.max()) if len(kap) else 0.0
        if k < 1e-6:
            return self.max_speed
        v = self.max_speed * (1.0 / k) / self.full_speed_radius
        return max(self.min_speed, min(self.max_speed, v))

    def _drive(self, speed, steering):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steering)
        self.drive_pub.publish(msg)

    def _sphere(self, marker_id, x, y, red, green, blue):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "pursuit"
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = 0.15
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 0.18
        marker.color.r = red
        marker.color.g = green
        marker.color.b = blue
        marker.color.a = 1.0
        return marker

    def _tick(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                "map", "base_footprint", rclpy.time.Time()
            )
        except Exception:
            # No localization yet: hold still and restart the speed ramp.
            self.v_cmd = 0.0
            self.last_tick = None
            self._drive(0.0, 0.0)
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.05 if self.last_tick is None else max(0.0, min(0.2, now - self.last_tick))
        self.last_tick = now

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        curr_x = translation.x
        curr_y = translation.y
        curr_yaw = yaw_from_quaternion(rotation.x, rotation.y, rotation.z, rotation.w)

        # Lookahead from the current speed command, then the target point.
        self.lookahead = self._lookahead_for(self.v_cmd)
        tx, ty, nearest_i = self._lookahead(curr_x, curr_y)
        nx, ny = self.points[nearest_i]

        # Speed: inverse to upcoming curvature, rate limited. Starts from
        # min_speed so the car gets rolling right away.
        v_target = self._target_speed(nearest_i)

        # Obstacle avoidance: track a sideways-shifted path instead of the line.
        blocked = False
        if self.avoider is not None:
            out = self.avoider.plan(curr_x, curr_y, nearest_i)
            self.avoid_out = out
            path = out["path"]
            if out["state"] != "RACING":
                tx, ty = self._lookahead_on(path, curr_x, curr_y)
                v_target = min(v_target, self._speed_for_path(path))
            blocked = out["blocked"]
            self._publish_avoid_markers(out)
        v_prev = max(self.v_cmd, self.min_speed)
        if v_target > v_prev:
            self.v_cmd = min(v_target, v_prev + self.accel * dt)
        else:
            self.v_cmd = max(v_target, v_prev - self.decel * dt)

        # TTC brake / lidar watchdog override the throttle; steering keeps tracking.
        scan_stale = self.scan_t is None or now - self.scan_t > 0.5
        braking = now < self.brake_until
        if scan_stale or braking or blocked:
            self.v_cmd = 0.0
            if scan_stale:
                self.get_logger().warn("no /scan for 0.5 s; holding still", throttle_duration_sec=2.0)
            if blocked:
                self.get_logger().warn("avoid: no clear shift around the obstacle; stopping",
                                       throttle_duration_sec=1.0)
        state = f"  [{self.avoid_out['state']}]" if self.avoider is not None and self.avoid_out else ""
        if self.avoider is not None and not self.avoider.enabled:
            state += " (detection off: AMCL uncertain)"
        self.get_logger().info(
            f"v={self.v_cmd:.3f}{' BRAKE' if braking else ''} (target {v_target:.3f})  "
            f"L={self.lookahead:.2f} m  R_ahead={1.0 / max(self.kappa[nearest_i], 1e-6):.2f} m  "
            f"ttc={self.ttc:.2f} s{state}",
            throttle_duration_sec=1.0,
        )
        dx = tx - curr_x
        dy = ty - curr_y
        # Vehicle frame: +x forward, +y left.
        y_local = -dx * math.sin(curr_yaw) + dy * math.cos(curr_yaw)

        gamma = 2.0 * y_local / (self.lookahead ** 2)
        steering_angle = math.atan(gamma * self.wheelbase)
        steering_angle = max(-self.max_steer, min(self.max_steer, steering_angle))
        norm_steering = steering_angle / self.max_steer

        markers = MarkerArray()
        markers.markers.append(self._sphere(1, tx, ty, 1.0, 0.1, 0.1))
        markers.markers.append(self._sphere(2, nx, ny, 0.1, 0.3, 1.0))
        self.marker_pub.publish(markers)
        self._drive(self.v_cmd, norm_steering)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", required=True, help="map name in the maps dir (no extension)")
    p.add_argument("--raceline", help="raceline csv (default <maps>/<map>_raceline.csv)")
    # Turn speed is set by min_speed and max_speed / full_speed_radius (0.225
    # throttle per meter of radius) and lookahead by its slope vs speed (5.0 m per unit
    # throttle). Raise max_speed, full_speed_radius and lookahead_max together
    # to make straights faster without changing the turns.
    p.add_argument("--max-speed", type=float, default=0.36,
                   help="/drive speed on straights, normalized throttle (default 0.36)")
    p.add_argument("--speed", dest="max_speed", type=float, help="alias for --max-speed")
    p.add_argument("--min-speed", type=float, default=0.16,
                   help="slowest speed, in the tightest turns (default 0.16)")
    p.add_argument("--full-speed-radius", type=float, default=1.6,
                   help="turn radius (m) at and above which max speed is used (default 1.6)")
    p.add_argument("--lookahead-min", type=float, default=0.45, help="lookahead at min speed, m (default 0.45)")
    p.add_argument("--lookahead-max", type=float, default=1.45, help="lookahead at max speed, m (default 1.45)")
    p.add_argument("--lookahead", type=float, help="fixed lookahead (sets both min and max)")
    p.add_argument("--preview", type=float, default=0.8,
                   help="extra meters past the lookahead scanned for curvature (default 0.8)")
    p.add_argument("--accel", type=float, default=0.25, help="max speed increase per second (default 0.25)")
    p.add_argument("--decel", type=float, default=0.60, help="max speed decrease per second (default 0.60)")
    p.add_argument("--wheelbase", type=float, default=0.28, help="meters (default 0.28)")
    p.add_argument("--max-steer-deg", type=float, default=30.0, help="degrees (default 30)")
    # Time-to-collision brake
    p.add_argument("--ttc-threshold", type=float, default=0.25, help="brake if any TTC is below this, s (default 0.25)")
    p.add_argument("--ttc-fov-deg", type=float, default=45.0,
                   help="TTC and hard stop only look within +- this many degrees of forward (default 45)")
    p.add_argument("--ttc-band", type=float, default=0.20,
                   help="half-width of the band ahead checked for TTC and the hard stop, m; "
                        "about half the car's width plus a margin (default 0.20)")
    p.add_argument("--ttc-margin", type=float, default=0.10,
                   help="subtracted from ranges for the car's nose and lidar offset, m (default 0.10)")
    p.add_argument("--brake-hold", type=float, default=0.3, help="hold the brake at least this long, s (default 0.3)")
    p.add_argument("--stop-dist", type=float, default=0.15, help="brake if anything in the band is this close, m (default 0.15)")
    p.add_argument("--range-min", type=float, default=0.05, help="ranges below this = no return (default 0.05)")
    p.add_argument("--mps-per-throttle", type=float, default=6.0,
                   help="speed estimate when /odom is stale: m/s at full throttle (default 6.0)")
    p.add_argument("--scan-topic", default="/scan")
    p.add_argument("--odom-topic", default="/odom")
    # Obstacle avoidance (shift sideways from the raceline), on by default
    p.add_argument("--no-avoid", dest="avoid", action="store_false",
                   help="turn obstacle avoidance off (on by default)")
    p.add_argument("--avoid", dest="avoid", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(avoid=True)
    p.add_argument("--avoid-shifts", default="-0.4,-0.2,0,0.2,0.4",
                   help="candidate sideways shifts, m, comma separated; + = left (default -0.4,-0.2,0,0.2,0.4)")
    p.add_argument("--half-width", type=float, default=0.15, help="half the car's width, m (default 0.15)")
    p.add_argument("--car-half-length", type=float, default=0.20, help="half the car's length, m (default 0.20)")
    p.add_argument("--avoid-margin", type=float, default=0.10, help="extra clearance from obstacles and walls, m (default 0.10)")
    p.add_argument("--wall-margin", type=float, default=0.15,
                   help="a lidar point counts as an obstacle only this far from mapped walls, m (default 0.15)")
    p.add_argument("--detect-range", type=float, default=3.0, help="look for obstacles this far ahead, m (default 3.0)")
    p.add_argument("--persist-scans", type=int, default=3, help="scans in a row to confirm or clear an obstacle (default 3)")
    p.add_argument("--min-blob-points", type=int, default=3, help="lidar points needed for an obstacle (default 3)")
    p.add_argument("--blend-len", type=float, default=1.0, help="distance to shift over, m (default 1.0)")
    p.add_argument("--min-blend", type=float, default=0.4, help="shortest shift distance when close, m (default 0.4)")
    p.add_argument("--avoid-pre", type=float, default=0.3, help="be fully shifted this far before the obstacle, m (default 0.3)")
    p.add_argument("--avoid-post", type=float, default=0.4, help="stay shifted this far past it, m (default 0.4)")
    p.add_argument("--min-turn-radius", type=float, default=0.5, help="tightest turn a shift may need, m (default 0.5)")
    p.add_argument("--w-shift", type=float, default=1.0, help="cost per meter of shift (default 1.0)")
    p.add_argument("--w-switch", type=float, default=2.0, help="cost of changing sides (default 2.0)")
    p.add_argument("--amcl-cov-max", type=float, default=0.05,
                   help="turn detection off while AMCL x+y variance exceeds this, m^2 (default 0.05)")
    args, _ros = p.parse_known_args()
    if args.lookahead is not None:
        args.lookahead_min = args.lookahead_max = args.lookahead
    return args


def main():
    args = parse_args()
    rclpy.init()
    node = PurePursuit(args)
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
