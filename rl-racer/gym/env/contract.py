"""One place for every number that the env, the exporter and the deploy node must agree on.

The deploy node copies these values out of the exported .npz, so a policy file always carries the
contract it was trained with. Change a value here only together with deploy/rl_deploy_node_v2.py.

Units at the boundary are AutoDRIVE's own. steering_command is -1..1 with +1 = full left = 30 deg,
throttle_command is 0..MAX_THROTTLE. Inside the physics everything is SI (m, s, rad).

Sources. AutoDRIVE source, branch AutoDRIVE-Simulator, Assets/Prefabs/F1TENTH/F1TENTH.prefab,
Assets/Scripts/VehicleController.cs and Assets/Scenes/F1TENTH - Sim Racing.unity (read 2026-11-01),
plus the club's AutoDRIVE logs summarised in AUTODRIVE_PHYSICS.md.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

OBS_VERSION = 2

# ---- vehicle geometry (prefab) ----------------------------------------------------------------
# m, between the prefab's wheel colliders (+0.17 / -0.16). VehicleController's 324 mm is only its Ackermann
# parameter. All our grip fits used 0.3302, the same within 0.1 %
WHEELBASE = 0.33
TRACK_WIDTH = 0.236          # m, VehicleController.TrackWidth 236 mm
MASS = 3.47                  # kg, Rigidbody m_Mass
# m, collision box. The gym's F1TENTH box, kept from the validated env (TBC vs the AutoDRIVE mesh)
CAR_LENGTH, CAR_WIDTH = 0.58, 0.31
# m, LiDAR ahead of the rear axle (prefab: LIDAR z 0.1133, rear wheels z -0.16, COM 4.7 mm behind the origin).
# Poses everywhere are the rear axle, F1TENTH's base_link
LIDAR_X = 0.268

# ---- steering (VehicleController) --------------------------------------------------------------
MAX_STEER_DEG = 30.0         # SteeringLimit, symmetric
MAX_STEER = math.radians(MAX_STEER_DEG)
STEER_RATE_DEG = 183.346     # SteeringRate, deg/s of simulator time, applied when the angle grows (see vehicle.py)

# ---- throttle ------------------------------------------------------------------------------------
MAX_THROTTLE = 0.32          # throttle_command at action[1] = +1 (same cap as P5, AutoDRIVE goes to 1.0)
BRAKE_ZONE = -0.9            # action[1] below this sends throttle_command exactly 0, which brakes all 4 wheels
MIN_DRIVE_THROTTLE = 0.005   # smallest non-zero throttle the policy can send (coasting on engine braking)

# ---- control and sensing -----------------------------------------------------------------------
CONTROL_HZ = 20
DT_CONTROL = 1.0 / CONTROL_HZ
NUM_BEAMS = 1081
FOV = 4.712389               # 270 deg
LIDAR_BINS = 108
MAX_RANGE = 10.0
SPEED_NORM = 8.0             # m/s
YAW_RATE_NORM = 4.0          # rad/s
ACCEL_NORM = 10.0            # m/s^2

# ---- steering envelope (shared by env and deploy node) -----------------------------------------
# The nominal front grip limit by wheel angle, from the AutoDRIVE logs: ~9.8 m/s^2 of lateral demand
# (v^2 tan(wheel) / L) up to 14 deg of wheel, falling to ~7.4 m/s^2 at 18 deg and beyond.
LIM_HI, LIM_D1 = 9.81, 14.0
LIM_LO, LIM_D2 = 7.4, 18.0
# 0.95 -> 0.82 on 2026-11-01: riding the 0.95 envelope, AutoDRIVE delivered only 72-84 % of the demand (front
# saturated at ~7-7.8 m/s^2), then over-rotated when the policy unwound (111 %, p90 10.1) and spun.
ENVELOPE_FRACTION = 0.82     # the policy can ask for at most this fraction of the nominal limit
ENVELOPE_FREE_SPEED = 2.0    # m/s, below this the full 30 deg is allowed (hairpins, recovery)


def nominal_limit(wheel_rad: float) -> float:
    """Lateral demand (m/s^2) the front holds at this wheel angle, nominal AutoDRIVE."""
    w = math.degrees(abs(wheel_rad))
    if w <= LIM_D1:
        return LIM_HI
    if w >= LIM_D2:
        return LIM_LO
    return LIM_HI + (LIM_LO - LIM_HI) * (w - LIM_D1) / (LIM_D2 - LIM_D1)


def demand(speed: float, wheel_rad: float) -> float:
    """Lateral acceleration the car needs to follow its wheels, m/s^2."""
    return speed * speed * math.tan(abs(wheel_rad)) / WHEELBASE


def _envelope_table(fraction: float = ENVELOPE_FRACTION, free_speed: float = ENVELOPE_FREE_SPEED):
    speeds = np.arange(0.0, 12.01, 0.05)
    out = np.empty_like(speeds)
    angles = np.radians(np.linspace(0.0, MAX_STEER_DEG, 601))
    for i, v in enumerate(speeds):
        if v <= free_speed:
            out[i] = MAX_STEER
            continue
        ok = [a for a in angles if demand(v, a) <= fraction * nominal_limit(a)]
        out[i] = max(ok) if ok else angles[1]
    return speeds, out


ENV_SPEEDS, ENV_WHEEL = _envelope_table()


def envelope(speed: float) -> float:
    """Largest wheel angle (rad) the policy may ask for at this speed."""
    return float(np.interp(abs(speed), ENV_SPEEDS, ENV_WHEEL))


def action_to_commands(action, speed: float, use_envelope: bool = True) -> tuple[float, float]:
    """Policy action (2 floats in [-1, 1]) -> (steering_command, throttle_command) for AutoDRIVE.

    action[0] is the fraction of the steering the envelope allows right now, so the whole action range
    stays useful at every speed (no dead zone where every action means full lock).
    action[1] below BRAKE_ZONE is a brake (throttle exactly 0). Above it, throttle grows linearly from
    MIN_DRIVE_THROTTLE to MAX_THROTTLE.
    """
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    limit = envelope(speed) / MAX_STEER if use_envelope else 1.0
    steer = float(a[0] * limit)
    if a[1] < BRAKE_ZONE:
        thr = 0.0
    else:
        thr = max(MIN_DRIVE_THROTTLE, MAX_THROTTLE * (a[1] - BRAKE_ZONE) / (1.0 - BRAKE_ZONE))
    return steer, float(thr)


def commands_to_action(steer: float, thr: float, speed: float, use_envelope: bool = True) -> np.ndarray:
    """Inverse of action_to_commands, for behaviour cloning from a classic driver."""
    limit = envelope(speed) / MAX_STEER if use_envelope else 1.0
    a0 = np.clip(steer / max(limit, 1e-6), -1.0, 1.0)
    if thr <= 0.0:
        a1 = -1.0
    else:
        a1 = BRAKE_ZONE + (1.0 - BRAKE_ZONE) * np.clip(thr / MAX_THROTTLE, 0.0, 1.0)
    return np.array([a0, a1], dtype=np.float32)


# ---- observation v2 ------------------------------------------------------------------------------
OBS_FIELDS = (['lidar'] * LIDAR_BINS
              + ['speed', 'last_steer', 'last_throttle_action', 'yaw_rate', 'accel_now', 'accel_prev'])
OBS_DIM = len(OBS_FIELDS)   # 114


def _clean_scan(ranges) -> np.ndarray:
    scan = np.asarray(ranges, dtype=np.float32)
    return np.clip(np.nan_to_num(scan, nan=MAX_RANGE, posinf=MAX_RANGE, neginf=0.0), 0.0, MAX_RANGE)


_BIN_STARTS = {}


def _bin_starts(n: int) -> np.ndarray:
    """Where each of the LIDAR_BINS bins starts in n ranges, cut as np.array_split cuts them (the first n % 108 bins
    one longer). Cached per n."""
    if n not in _BIN_STARTS:
        _BIN_STARTS[n] = np.r_[0, np.cumsum([len(c) for c in np.array_split(np.arange(n), LIDAR_BINS)])[:-1]]
    return _BIN_STARTS[n]


def preprocess_scan(ranges) -> np.ndarray:
    """1081 (or any number of) LiDAR ranges -> 108 values in 0..1: the mean of each bin. Same as the v1 contract
    (run17: summed with np.add.reduceat instead of a Python loop over np.array_split, about 10x faster; equal to the
    loop's means to float32 rounding)."""
    scan = _clean_scan(ranges)
    st = _bin_starts(len(scan))
    sums = np.add.reduceat(scan.astype(np.float64), st)
    counts = np.diff(np.r_[st, len(scan)])
    return (sums / counts / MAX_RANGE).astype(np.float32)


def preprocess_scan_min(ranges) -> np.ndarray:
    """run11 (obs v3): the closest return in each of the same 108 bins, in 0..1. Keeps wall edges and pocket tips
    that the mean blurs."""
    scan = _clean_scan(ranges)
    return (np.minimum.reduceat(scan, _bin_starts(len(scan))) / MAX_RANGE).astype(np.float32)


# run11: scan_pool 'mean' = the v2 observation (114). 'meanmin' = obs v3 (222): 108 mean bins, 108 min bins, then
# the same 6 numbers as v2.
SCAN_POOLS = ('mean', 'meanmin')


# Short memory (obs v4, optional). One scan cannot tell a dead end from a hairpin once the opening is behind the car,
# so the observation can also carry the closest returns from a few moments ago. Each comes with where the car stood
# then, seen from where it is now, so the policy can place the old walls around itself.
MEMORY_BINS = LIDAR_BINS // 2            # 54 directions, 5 degrees each
MEMORY_OFFSETS = (5, 10, 20, 40)         # control steps back: 0.25, 0.5, 1 and 2 s. The wrong turns into dead ends
                                         # happen 1.5 to 3 s before the hit (train/notes/run7.md)
MEMORY_DIST_NORM = 16.0                  # m, top speed for 2 s


class ScanMemory:
    """The past part of the observation. Used as is by the gym and the AutoDRIVE env; the deploy node has a copy."""

    def __init__(self, offsets=()):
        self.offsets = tuple(int(k) for k in offsets)
        if any(k < 1 for k in self.offsets):
            raise ValueError(f'memory offsets are control steps back, 1 or more; got {self.offsets}')
        self.past = deque(maxlen=max(self.offsets, default=0) + 1)

    def reset(self):
        self.past.clear()

    def update(self, ranges, x: float, y: float, yaw: float, speed: float) -> np.ndarray:
        """Store the current scan and pose, return the past ones. Until enough steps have passed, the oldest one
        stands in. A jump the car cannot have driven (AutoDRIVE moves it after a wall hit) starts the memory again."""
        if not self.offsets:
            return np.zeros(0, np.float32)
        if self.past and math.hypot(x - self.past[-1][1], y - self.past[-1][2]) > 0.5 + 0.25 * abs(speed):
            self.past.clear()
        self.past.append((preprocess_scan_min(ranges).reshape(MEMORY_BINS, 2).min(1), x, y, yaw))
        c, s, out = math.cos(yaw), math.sin(yaw), []
        for k in self.offsets:
            scan, px, py, pyaw = self.past[max(0, len(self.past) - 1 - k)]
            dx, dy, turn = px - x, py - y, pyaw - yaw
            out += [scan, np.clip([(c * dx + s * dy) / MEMORY_DIST_NORM, (-s * dx + c * dy) / MEMORY_DIST_NORM,
                                   math.atan2(math.sin(turn), math.cos(turn)) / math.pi], -1.0, 1.0)]
        return np.concatenate(out).astype(np.float32)


def obs_dim(scan_pool: str = 'mean', memory=()) -> int:
    return OBS_DIM + (LIDAR_BINS if scan_pool == 'meanmin' else 0) + len(memory) * (MEMORY_BINS + 3)


def obs_low(scan_pool: str = 'mean', memory=()) -> np.ndarray:
    """Lowest value of every observation entry (the highest is always 1): 0 for scans and speed, -1 for the rest."""
    n_scan = obs_dim(scan_pool) - 6
    return np.concatenate([np.zeros(n_scan + 1), -np.ones(5)]
                          + [np.r_[np.zeros(MEMORY_BINS), -np.ones(3)] for _ in memory]).astype(np.float32)


def scan_entries(scan_pool: str = 'mean', memory=()) -> np.ndarray:
    """True for the observation entries that are LiDAR distances."""
    return np.concatenate([np.ones(obs_dim(scan_pool) - 6, bool), np.zeros(6, bool)]
                          + [np.r_[np.ones(MEMORY_BINS, bool), np.zeros(3, bool)] for _ in memory])


def obs_spec(policy) -> dict:
    """What a policy expects to see, as make_env arguments. policy: a stable-baselines3 model or an exported file's
    dict. Policies from before the memory say nothing about it, so their size decides."""
    if isinstance(policy, dict):
        n = int(policy['obs_dim']) if 'obs_dim' in policy else policy['w1'].shape[1]   # run17: conv encoders record it
        pool, memory = policy.get('scan_pool'), policy.get('memory_offsets', ())
        spec = None if pool is None else {'scan_pool': str(pool), 'memory': tuple(int(k) for k in memory)}
    else:
        n, spec = policy.observation_space.shape[0], getattr(policy, 'obs_spec', None)
    if spec is None:
        spec = {'scan_pool': {OBS_DIM: 'mean', OBS_DIM + LIDAR_BINS: 'meanmin'}[int(n)], 'memory': ()}
    if obs_dim(**spec) != n:
        raise ValueError(f'policy takes {n} numbers, its description {spec} gives '
                         f'{obs_dim(**spec)}')
    return spec


def build_observation(ranges, speed: float, last_steer: float, last_thr_action: float,
                      yaw_rate: float, speed_hist, pool: str = 'mean', memory=None) -> np.ndarray:
    """The v2 observation. speed_hist = (v_now, v_prev, v_prev2), all from odometry, one control step apart.
    yaw_rate is the heading change over the last control step divided by its length (not /odom twist,
    so the deploy node can build the same number from poses). memory = ScanMemory.update()'s result, if used."""
    v0, v1, v2 = speed_hist
    acc_now = (v0 - v1) / DT_CONTROL / ACCEL_NORM
    acc_prev = (v1 - v2) / DT_CONTROL / ACCEL_NORM
    tail = [np.clip(speed / SPEED_NORM, 0.0, 1.0), np.clip(last_steer, -1, 1), np.clip(last_thr_action, -1, 1),
            np.clip(yaw_rate / YAW_RATE_NORM, -1, 1), np.clip(acc_now, -1, 1), np.clip(acc_prev, -1, 1)]
    scan = [preprocess_scan(ranges)] + ([preprocess_scan_min(ranges)] if pool == 'meanmin' else [])
    past = [] if memory is None else [memory]
    return np.concatenate(scan + [np.asarray(tail, np.float32)] + past).astype(np.float32)


def metadata(scan_pool: str = 'mean', memory=()) -> dict:
    """Everything the deploy node needs, written into the exported .npz."""
    version = 4 if memory else OBS_VERSION if scan_pool == 'mean' else 3
    past = dict(memory_offsets=np.array(memory, int), memory_dist_norm=MEMORY_DIST_NORM) if memory else {}
    return dict(**past, obs_version=version, scan_pool=scan_pool, wheelbase=WHEELBASE, max_steer=MAX_STEER, max_throttle=MAX_THROTTLE,
                brake_zone=BRAKE_ZONE, min_drive_throttle=MIN_DRIVE_THROTTLE, control_hz=CONTROL_HZ,
                lidar_bins=LIDAR_BINS, max_range=MAX_RANGE, speed_norm=SPEED_NORM, yaw_rate_norm=YAW_RATE_NORM,
                accel_norm=ACCEL_NORM, env_speeds=ENV_SPEEDS, env_wheel=ENV_WHEEL)


# ---- the exported actor ------------------------------------------------------------------------------
def actor_numpy(p):
    """act(obs) -> action in -1..1 for an exported policy's weights (train/export_policy.py), numpy only. Plain:
    tanh(w1 o + b1) -> tanh(w2 . + b2) -> w3 . + b3. run17 (scan_net.ScanConv, keys c1w...): the scan part of o
    (scan_channels x scan_bins) goes through the 1D convolutions (kernel 5, padding 2, ReLU, strides conv_strides),
    flattened and joined to o in front of w1."""
    w = [(np.asarray(p[f'w{i}'], np.float64), np.asarray(p[f'b{i}'], np.float64)) for i in (1, 2, 3)]
    convs = []
    if 'c1w' in p:
        strides = [int(x) for x in np.asarray(p['conv_strides']).ravel()]
        convs = [(np.asarray(p[f'c{i + 1}w'], np.float64), np.asarray(p[f'c{i + 1}b'], np.float64), st)
                 for i, st in enumerate(strides)]
        bins, ch = int(p['scan_bins']), int(p['scan_channels'])

    def act(o):
        o = np.asarray(o, np.float64)
        x = o
        if convs:
            h = o[:ch * bins].reshape(ch, bins)
            for cw, cb, st in convs:
                k = cw.shape[2]
                win = np.lib.stride_tricks.sliding_window_view(np.pad(h, ((0, 0), (k // 2, k // 2))), k, axis=1)[:, ::st]
                h = np.maximum(np.einsum('ock,clk->ol', cw, win) + cb[:, None], 0.0)
            x = np.concatenate([h.ravel(), o])
        h = np.tanh(w[0][0] @ x + w[0][1])
        h = np.tanh(w[1][0] @ h + w[1][1])
        return np.clip(w[2][0] @ h + w[2][1], -1.0, 1.0).astype(np.float32)
    return act



# ---- straight-line speed rule (2026-12-31, optional, off unless asked for) ----------------------------------------
# run18 rarely sends throttle above 0.25 (about 6.3 m/s), also on long clear straights where pure pursuit runs at
# 7.7-7.8 m/s. The rule leaves steering to the policy and only changes action[1]:
#   floor    when the policy is steering little (|action[0]| <= steer) the throttle is at least the speed from which
#            the car can still slow to vh before the first return in a corridor straight ahead (half width w,
#            buffer d0, latency tl, deceleration a), capped at vmax;
#            only where that speed is at least von, so only on clear straights (stage 1 without von raised every
#            tight section to vh and doubled the wall crashes);
#   arc      (2026-12-31) the corridor follows the arc the car is steering (action[0] x envelope) instead of the
#            heading, so a gentle bend is not mistaken for a wall ahead, and the target also keeps the arc's lateral
#            demand within lat x the nominal grip;
#   veto     (2026-12-31, None = off) no floor while the policy is slowing on purpose: its throttle asks for a speed
#            more than veto m/s below the current one (forks, hairpin entries it has seen coming);
#   ceiling  above vown (faster than the policy drove in training) the rule owns the speed: throttle at most that
#            target, and full brake (throttle 0) once the car is more than `brake` m/s over it.
SPEED_RULE_DEFAULTS = dict(vmax=7.5, a=4.0, vh=4.0, w=0.35, d0=1.0, tl=0.15, steer=0.35, von=6.0, vown=6.0,
                           brake=0.8, vpt=24.6, arc=False, lat=0.8, veto=None)


class SpeedRule:
    """rule = SpeedRule(**params); action = rule(obs, action). Reads only the observation (min LiDAR bins if the
    policy has them, and speed), so the gym and AutoDRIVE apply it the same way. Counts what it did in self.n."""

    def __init__(self, scan_pool: str = 'meanmin', **params):
        bad = set(params) - set(SPEED_RULE_DEFAULTS)
        if bad:
            raise ValueError(f'unknown speed rule settings {sorted(bad)}')
        self.p = {**SPEED_RULE_DEFAULTS, **params}
        self.scan = slice(LIDAR_BINS, 2 * LIDAR_BINS) if scan_pool == 'meanmin' else slice(0, LIDAR_BINS)
        self.speed_i = obs_dim(scan_pool) - 6
        half = FOV / LIDAR_BINS / 2
        ang = -FOV / 2 + (np.arange(LIDAR_BINS) + 0.5) * 2 * half
        self.front = np.abs(ang) < math.pi / 2
        self.cos, self.sin_near = np.cos(ang), np.sin(np.maximum(0.0, np.abs(ang) - half))   # closest edge of the bin
        edges = np.stack([ang - half, ang, ang + half])                 # arc mode: both edges and the centre of a bin
        self.ecos, self.esin = np.cos(edges), np.sin(edges)
        self.n = dict(steps=0, floor=0, ceiling=0, brake=0)

    @staticmethod
    def thr_to_action(thr: float) -> float:
        return BRAKE_ZONE + (1.0 - BRAKE_ZONE) * min(1.0, max(0.0, thr / MAX_THROTTLE))

    def clear_ahead(self, obs) -> float:
        r = np.asarray(obs[self.scan], np.float64) * MAX_RANGE
        hit = self.front & (r * self.sin_near < self.p['w']) & (r < MAX_RANGE - 1e-3)
        return float(np.min(r[hit] * self.cos[hit])) if hit.any() else MAX_RANGE

    def clear_along(self, obs, kappa: float) -> float:
        """Free distance along the arc of curvature kappa (1/m, + = left) through the LiDAR, within w of it."""
        if abs(kappa) < 1e-3:
            return self.clear_ahead(obs)
        r = np.asarray(obs[self.scan], np.float64) * MAX_RANGE
        ok = r < MAX_RANGE - 1e-3
        x, y = (r * self.ecos)[:, ok], (r * self.esin)[:, ok]
        R = 1.0 / kappa
        off = np.abs(np.hypot(x, y - R) - abs(R))
        phi = np.arctan2(x, (R - y) * np.sign(R))          # angle swept round the arc's centre to reach the point
        s = abs(R) * phi
        hit = (off < self.p['w']) & (phi > 0)
        return float(min(MAX_RANGE, s[hit].min())) if hit.any() else MAX_RANGE

    def target(self, obs, steer: float = 0.0) -> tuple[float, float]:
        p, v = self.p, float(obs[self.speed_i]) * SPEED_NORM
        if p['arc']:
            wheel = steer * envelope(v)
            kappa = math.tan(wheel) / WHEELBASE
            d = self.clear_along(obs, kappa)
            vlat = math.sqrt(p['lat'] * nominal_limit(wheel) / abs(kappa)) if abs(kappa) > 1e-3 else 99.0
        else:
            d, vlat = self.clear_ahead(obs), 99.0
        room = max(0.0, d - p['d0'] - v * p['tl'])
        return v, min(p['vmax'], vlat, math.sqrt(p['vh'] ** 2 + 2.0 * p['a'] * room))

    def __call__(self, obs, action):
        p, a = self.p, np.array(action, np.float32, copy=True)
        v, vt = self.target(obs, float(np.clip(a[0], -1.0, 1.0)))
        self.n['steps'] += 1
        slowing = p['veto'] is not None and (a[1] < BRAKE_ZONE or
                                             MAX_THROTTLE * (a[1] - BRAKE_ZONE) / (1.0 - BRAKE_ZONE) * p['vpt'] < v - p['veto'])
        if abs(a[0]) <= p['steer'] and vt >= p['von'] and not slowing:
            lo = self.thr_to_action(vt / p['vpt'])
            if lo > a[1]:
                a[1] = lo
                self.n['floor'] += 1
        if v > p['vown']:
            if p['brake'] is not None and v > vt + p['brake']:
                a[1] = -1.0
                self.n['brake'] += 1
            else:
                hi = self.thr_to_action(max(vt, p['vown']) / p['vpt'])
                if a[1] > hi:
                    a[1] = hi
                    self.n['ceiling'] += 1
        return a


def speed_rule_from_env(scan_pool: str):
    """SPEED_RULE='{"vmax": 7.5, ...}' (JSON, {} for the defaults) turns the rule on; unset = off."""
    import json
    import os
    s = os.environ.get('SPEED_RULE')
    return None if not s else SpeedRule(scan_pool, **json.loads(s))
