"""Gymnasium environment on the real AutoDRIVE Simulator, for stable-baselines3.

Same action and observation layout as the gym environment (reference/race_env_gym.py, removed 2026-12-31; on main up to 4329338). The reward
weights differ (see REWARD_PRESETS), and since 2026-12-04 the throttle covers the simulator's whole
range, -1..+1, where the gym caps it at 0..0.32 (see MIN_THROTTLE).

What is different, because the real simulator provides it:
- Physics: f1tenth_gym, the throttle fit, the grip cap and the random friction are gone.
- Collisions come from the simulator's own counter. On a collision the simulator itself puts the
  car back on the track 0.5-3 m before the crash, almost stopped (measured 2026-12-05). With
  crash_ends_episode False the episode goes on from there; the crash still costs the collision
  penalty.
- Time: the simulator runs in real time, so one 20 Hz control step takes 50 ms of simulator time.
  Steps are timed on the simulator's clock, not the wall clock.
- Starts: the simulator can only reset to its spawn and ignores pose commands (tested 2026-11-06).
  For a random start, a scripted driver follows the centre line from the spawn to a random point
  before the episode begins. Those approach steps are not part of the episode.
- Stall and wrong-way rules (off by default): end the episode when the car gains less than
  STALL_MIN_M in STALL_WINDOW_S (with the stall penalty), or falls WRONG_WAY_M behind its best
  (with the collision penalty).
- Track 'none': for a simulator whose track has no centre line file, progress is the distance
  driven forward and laps come from the simulator's lap counter.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_bridge import SimBridge, Telemetry, decode_lidar
from track import Track

# ---- shared contract, values and functions as in race_env.py ----------------------------------
LIDAR_BINS = 108
MAX_RANGE = 10.0
MAX_STEER = 0.5236               # rad at steering command 1.0, the simulator's full lock
# Full control (2026-12-04): action[1] -1..+1 maps to the simulator's whole throttle range, -1..+1.
# Negative throttle brakes, then reverses. Before this the range was 0..0.32 (about 8 m/s top speed,
# no braking); set MIN_THROTTLE, MAX_THROTTLE = 0.0, 0.32 to get that back for older models.
MIN_THROTTLE = -1.0              # throttle_command at action[1] = -1
MAX_THROTTLE = 1.0               # throttle_command at action[1] = +1
# No reverse (2026-12-05): negative throttle brakes a car moving forward but would then drive it
# backwards. Unless allow_reverse is set, negative throttle is replaced by 0 (coasting) once the car is
# below NO_REVERSE_MIN_SPEED. Full braking takes off about 0.3 m/s in one 50 ms step, so this stops it
# before it can roll backwards.
NO_REVERSE_MIN_SPEED = 0.3       # m/s
RAMP_START_THROTTLE = (0.0, 0.32)  # with throttle_ramp_steps: the range at the start, the old one
SPEED_NORM = 8.0                 # m/s, speed scale in the observation (kept so older models read it the same)
THROTTLE_PER_MPS = 1 / 24.86     # throttle command per m/s of steady speed (measured)
SPEED_OBS_MAX = 1 / THROTTLE_PER_MPS / SPEED_NORM   # observation at full-throttle top speed, about 3.1
CONTROL_HZ = 20
MAX_LAPS = 10
MAX_STEPS = 3000                 # 150 s at 20 Hz
OBS_DIM = LIDAR_BINS + 2
# Changed from race_env.py on 2026-11-05: centre and steer-rate terms removed, progress 10 -> 20,
# collision 10 -> 30, speed 0 -> 0.5. 2026-11-06: stall penalty added, equal to a crash.
# 2026-11-07: back to four terms (now the 'basic' preset); the stall and wrong-way rules are off by
# default and the wall term is gone. 2026-11-07, later: the 'race_line' preset, the default, measures
# progress and laps along a given race line and adds the line-following, steer-rate and hard
# deceleration terms. Every term is listed in both presets so the logs have the same columns.
# 2026-12-04: the 'lap_time' preset, the training default: a large crash penalty, a lap time bonus in
# place of the speed term, and an exploration bonus (see LAP_TIME_* and EXPLORE_*). The 'time' weight
# is a cost per step. 2026-12-05, later: 'new_distance', a bonus per metre driven past the furthest
# point this simulator has reached (see NEW_DISTANCE). 2026-12-07: 'stall', the penalty when the stall
# rule ends an episode, apart from 'collision' (it used to be the collision penalty). It is 20 in
# 'lap_time', twice the crash, because crashes there need not end the episode and stopping should never
# be the safer choice; the other presets keep it equal to their crash penalty.
REWARD_PRESETS = {
    'race_line': {'progress': 20.0, 'lap_bonus': 100.0, 'collision': 30.0, 'speed': 0.0,
                  'race_line': 10.0, 'steer_rate': 0.1, 'decel': 0.05, 'lap_time': 0.0, 'explore': 0.0,
                  'time': 0.0, 'new_distance': 0.0, 'stall': 30.0, 'centerline': 0.0, 'heading': 0.0},
    'basic': {'progress': 20.0, 'lap_bonus': 50.0, 'collision': 30.0, 'speed': 0.5,
              'race_line': 0.0, 'steer_rate': 0.0, 'decel': 0.0, 'lap_time': 0.0, 'explore': 0.0,
              'time': 0.0, 'new_distance': 0.0, 'stall': 30.0, 'centerline': 0.0, 'heading': 0.0},
    # 2026-12-05: 100x smaller than first set (the -1000 crash kept the value network from learning
    # for 700k steps of ppo_20261205_025912), plus a cost per step so every second saved counts.
    'lap_time': {'progress': 0.2, 'lap_bonus': 2.0, 'collision': 10.0, 'speed': 0.0,
                 'race_line': 0.0, 'steer_rate': 0.0, 'decel': 0.0, 'lap_time': 2.0, 'explore': 0.02,
                 'time': 0.005, 'new_distance': 1.0, 'stall': 20.0, 'centerline': 0.0, 'heading': 0.0},
    # 2026-12-14: stage 1 of a fresh model, follow the centre line strictly (needs a track with one).
    # Progress along the line per metre, a cost on the distance from it (squared, per step) and on the
    # heading error (1 - cos, per step); a crash or leaving the band (max_ey) costs 'collision' and ends
    # the episode. No exploration, new distance or lap time terms.
    'centerline': {'progress': 1.0, 'lap_bonus': 2.0, 'collision': 10.0, 'speed': 0.0,
                   'race_line': 0.0, 'steer_rate': 0.0, 'decel': 0.0, 'lap_time': 0.0, 'explore': 0.0,
                   'time': 0.005, 'new_distance': 0.0, 'stall': 10.0, 'centerline': 2.0, 'heading': 0.5},
}
REWARD_WEIGHTS = REWARD_PRESETS['race_line']
DECEL_FREE_MPS2 = 7.0            # deceleration up to this is free: lifting off the throttle alone gives
                                 # 6-7 m/s^2 (measured 2026-11-07); negative throttle brakes harder
# Lap time bonus: lap_time weight x (best lap time so far on this simulator / this lap's time), so
# matching the best earns the weight and beating it earns more, capped at LAP_TIME_MAX_RATIO times.
# The best is kept per environment, and each environment drives one build, so it is per track and
# works without knowing the track's length. On track 'none' the first lap of an episode is not timed,
# because it starts at the spawn, not the line, and may be a part lap.
LAP_TIME_MAX_RATIO = 2.0
# NEW_DISTANCE: the new_distance weight pays per metre of progress beyond the furthest progress any
# episode on this simulator has reached, so each metre of new ground pays once. It pulls the car past
# the point where it keeps failing (on CDC-TF 2025, about 26 m from the spawn). The record is kept per
# environment, so per track, and starts again when training restarts.
# Exploration bonus: explore weight / sqrt(visits) for the cell the car is in: position on a
# EXPLORE_CELL_M grid, heading in EXPLORE_HEADING_BINS and speed in EXPLORE_SPEED_MPS steps. New lines
# through a corner, and new speeds on a known line, pay; it fades as cells are visited again. Counts
# are kept per environment (so per track) for the whole run and start again when training restarts.
EXPLORE_CELL_M = 0.5
EXPLORE_HEADING_BINS = 8
EXPLORE_SPEED_MPS = 2.0
WRONG_WAY_M = 2.0                # with wrong_way_m on: end if the car falls this far behind its furthest point
NO_TRACK = 'none'                # track name for a simulator with no centre line file: see __init__
STALL_WINDOW_S = 2.0             # with stall_window_s on: end if the car gains less than STALL_MIN_M in this time
STALL_MIN_M = 1.0
APPROACH_MAX_SPEED = 3.0         # m/s, scripted driver on the way to a random start
APPROACH_MIN_SPEED = 1.2
APPROACH_LATERAL_ACCEL = 2.0     # m/s^2: the scripted driver slows to sqrt(this * radius) for corners
APPROACH_PREVIEW_M = 3.0         # how far ahead it looks for the tightest corner
HAIRPIN_RADIUS_M = 1.5           # corners tighter than this count as hairpins for random starts
HAIRPIN_LEAD_M = (3.0, 8.0)      # a hairpin start is this far before the corner
WHEELBASE = 0.33


def preprocess_scan(ranges) -> np.ndarray:
    """1081 (or any number of) LiDAR ranges -> 108 values in 0..1."""
    scan = np.asarray(ranges, dtype=np.float32)
    scan = np.clip(np.nan_to_num(scan, nan=MAX_RANGE, posinf=MAX_RANGE, neginf=0.0), 0.0, MAX_RANGE)
    bins = np.array([c.mean() for c in np.array_split(scan, LIDAR_BINS)], dtype=np.float32)
    return bins / MAX_RANGE


def build_observation(ranges, speed_mps: float, steering_rad: float) -> np.ndarray:
    return np.concatenate([preprocess_scan(ranges),
                           [np.clip(speed_mps / SPEED_NORM, -SPEED_OBS_MAX, SPEED_OBS_MAX),
                            np.clip(steering_rad / MAX_STEER, -1.0, 1.0)]]).astype(np.float32)


def pursuit_steer(track: Track, f: Telemetry, s: float, lookahead: float = 1.0) -> float:
    """Steering action (-1..1) that follows the centre line: pure pursuit, lookahead in metres."""
    target = (s + lookahead) % track.length
    i = int(np.searchsorted(track.s_at, target, side='right')) - 1
    tx, ty = track.points[i]
    alpha = math.atan2(ty - f.y, tx - f.x) - f.yaw
    steer = math.atan2(2 * WHEELBASE * math.sin(alpha), lookahead)
    return float(np.clip(steer / MAX_STEER, -1.0, 1.0))


def action_to_autodrive(action, lo: float = MIN_THROTTLE, hi: float = MAX_THROTTLE) -> tuple[float, float]:
    """(throttle_command, steering_command); action[1] -1..+1 maps to throttle lo..hi."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    return float(lo + (a[1] + 1.0) * 0.5 * (hi - lo)), float(a[0])


def throttle_to_action(throttle_cmd: float, lo: float = MIN_THROTTLE, hi: float = MAX_THROTTLE) -> float:
    """The action[1] that gives this throttle command: the inverse of action_to_autodrive."""
    return float(np.clip(2 * (throttle_cmd - lo) / (hi - lo) - 1, -1.0, 1.0))


# ---- environment ------------------------------------------------------------------------------
class AutoDriveEnv(gym.Env):
    metadata = {'render_modes': [], 'render_fps': CONTROL_HZ}

    CONNECT_TIMEOUT_S = 300.0        # a simulator may need restarting
    STEP_TIMEOUT_S = 10.0
    SETTLE_S = 0.6                   # the car drops onto its suspension after a reset
    SETTLE_SPEED = 0.05

    def __init__(self, port: int = 4567, track_name: str = 'icra', reward_weights: dict | None = None,
                 race_line: str | None = None,
                 max_laps: int = MAX_LAPS, max_steps: int = MAX_STEPS, random_start: float = 0.0,
                 stall_window_s: float = 0.0, stall_min_m: float = STALL_MIN_M, wrong_way_m: float = 0.0,
                 throttle_ramp_steps: int = 0, throttle_range: tuple[float, float] | None = None,
                 allow_reverse: bool = False, crash_ends_episode: bool = True, max_ey: float = 0.0):
        """random_start: chance (0..1) that an episode starts away from the spawn; half of those start
        just before a hairpin. stall_window_s and wrong_way_m above 0 turn on those episode rules,
        which end the episode with the stall and collision penalties.

        track_name 'none' is for a track with no centre line file: progress is then the distance
        driven forward (displacement along the car's heading), laps come from the simulator's own lap
        counter, and random starts are not possible.

        race_line: path of a race line CSV (x_m, y_m in the simulator's frame, in driving order). With
        it, progress and laps are measured along the race line instead of the centre line, and the
        race_line weight penalises the distance from it. Random starts still follow the centre line.

        throttle_ramp_steps above 0: the throttle range starts at RAMP_START_THROTTLE (0..0.32, the
        range older models were trained with) and widens linearly to MIN_THROTTLE..MAX_THROTTLE over
        this many steps of this environment, so a model that already laps keeps lapping while it
        learns to use more throttle and the brake.

        throttle_range (lo, hi): a fixed throttle range instead, e.g. (0, 0.32) to test a model trained
        before 2026-12-04.

        allow_reverse: False (the default) stops negative throttle from driving the car backwards;
        it still brakes while the car moves forward (see NO_REVERSE_MIN_SPEED).

        crash_ends_episode: False keeps the episode going after a collision. Each collision costs the
        collision penalty, and the simulator has already put the car back just before the crash; the
        jump back counts as negative progress on a track with a centre line (so a stretch cannot pay
        twice) and as no progress on track none. The episode then ends only by the stall and wrong-way rules,
        max_laps or max_steps.

        max_ey above 0 (needs a centre line): end the episode, with the collision penalty, when the car is
        further than this from the centre line (or race line)."""
        super().__init__()
        unknown = set(reward_weights or {}) - set(REWARD_WEIGHTS)
        if unknown:
            raise ValueError(f'unknown reward weights {sorted(unknown)}; have {sorted(REWARD_WEIGHTS)}')
        self.w = dict(REWARD_WEIGHTS, **(reward_weights or {}))
        self.throttle_ramp_steps, self.total_steps = throttle_ramp_steps, 0
        self.fixed_throttle = tuple(throttle_range) if throttle_range else None
        self.allow_reverse = allow_reverse
        self.crash_ends_episode = crash_ends_episode
        self.max_ey = max_ey
        self.track_name = track_name
        self.record_progress_m = 0.0         # furthest progress on this simulator, for new_distance
        self.best_lap_s = None               # fastest timed lap on this simulator, for the lap time bonus
        self.visits = defaultdict(int)       # visits per state cell, for the exploration bonus
        self.max_laps, self.max_steps = max_laps, max_steps
        self.random_start = random_start
        self.stall_steps = int(round(stall_window_s * CONTROL_HZ))
        self.stall_min_m = stall_min_m
        self.wrong_way_m = wrong_way_m
        self.has_track = track_name != NO_TRACK
        if not self.has_track:
            if random_start > 0:
                raise ValueError('random starts need a centre line; track none has none')
            self.track, self.track_len, self.hairpin_s = None, float('inf'), np.zeros(0)
        else:
            self._load_track(track_name)
        self.line = Track.from_csv(race_line) if race_line else None
        if self.line is not None and not self.has_track:
            raise ValueError('a race line needs a track with a centre line, not track none')
        if max_ey > 0 and not self.has_track:
            raise ValueError('max_ey needs a centre line; track none has none')
        self.bridge = SimBridge(port)
        self._init_spaces(port)

    def _load_track(self, track_name: str) -> None:
        self.track = Track.load(track_name)
        self.track_len = self.track.length
        heading = np.unwrap(np.arctan2(self.track.seg[:, 1], self.track.seg[:, 0]))
        turn = np.abs(np.diff(np.append(heading, heading[0] + 2 * np.pi * round((heading[-1] - heading[0]) / (2 * np.pi)))))
        turn = np.minimum(turn, 2 * np.pi - turn)
        # radius at each centre line point, from the heading change over about 1 m
        k = max(1, int(round(1.0 / (self.track_len / len(heading)))))
        turn_1m = np.convolve(np.concatenate([turn, turn[:k]]), np.ones(k), 'valid')[:len(turn)]
        self.radius = np.where(turn_1m > 1e-6, k * self.track.seg_len.mean() / np.maximum(turn_1m, 1e-6), 1e6)
        tight = self.radius < HAIRPIN_RADIUS_M
        self.hairpin_s = self.track.s_at[tight & ~np.roll(tight, 1)]     # where each tight corner begins

    def throttle_range(self) -> tuple[float, float]:
        """The throttle commands at action[1] = -1 and +1 now (see throttle_ramp_steps)."""
        if self.fixed_throttle:
            return self.fixed_throttle
        if self.throttle_ramp_steps <= 0:
            return MIN_THROTTLE, MAX_THROTTLE
        k = min(1.0, self.total_steps / self.throttle_ramp_steps)
        lo0, hi0 = RAMP_START_THROTTLE
        return lo0 + k * (MIN_THROTTLE - lo0), hi0 + k * (MAX_THROTTLE - hi0)

    def _init_spaces(self, port: int) -> None:
        self.port = port
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # LIDAR 0..1, speed -SPEED_OBS_MAX..SPEED_OBS_MAX (negative when reversing), steering -1..1.
        low = np.concatenate([np.zeros(LIDAR_BINS), [-SPEED_OBS_MAX, -1.0]]).astype(np.float32)
        high = np.concatenate([np.ones(LIDAR_BINS), [SPEED_OBS_MAX, 1.0]]).astype(np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._last_lidar = np.full(1081, MAX_RANGE, dtype=np.float32)

    # ---- helpers ------------------------------------------------------------------------------
    def _observe(self, f: Telemetry) -> np.ndarray:
        if f.lidar_b64:
            self._last_lidar = decode_lidar(f.lidar_b64)
        return build_observation(self._last_lidar, f.speed, f.steering)   # V1 Steering is in radians

    def _commands(self, action) -> tuple[float, float]:
        """(throttle_command, steering_command) for a policy action. GymPolicyEnv replaces this."""
        return action_to_autodrive(action, *self.throttle_range())

    def _require_connection(self) -> None:
        if not self.bridge.wait_connected(self.CONNECT_TIMEOUT_S):
            raise TimeoutError(f'no simulator connected on port {self.port} after {self.CONNECT_TIMEOUT_S:.0f} s')

    def hold(self) -> None:
        """Freeze the car at the spawn while the policy updates: the simulator does not pause,
        and a car left on its last command would drive off during a slow update."""
        self.bridge.set_command(0.0, 0.0, reset=True)

    # ---- gym API ------------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        while True:
            self._require_connection()
            self.bridge.set_command(0.0, 0.0, reset=True)
            if self.bridge.wait_frames(5, self.STEP_TIMEOUT_S) is None:
                continue
            self.bridge.set_command(0.0, 0.0, reset=False)
            f = self.bridge.wait_sim_time(self.SETTLE_S, self.STEP_TIMEOUT_S)
            while f is not None and abs(f.speed) > self.SETTLE_SPEED:
                f = self.bridge.wait_sim_time(0.05, self.STEP_TIMEOUT_S)
            if f is None or not f.lidar_b64:
                continue
            start_action = np.zeros(2, np.float32)
            if self.random_start > 0 and self.np_random.random() < self.random_start:
                if len(self.hairpin_s) and self.np_random.random() < 0.5:
                    target = (self.np_random.choice(self.hairpin_s)
                              - self.np_random.uniform(*HAIRPIN_LEAD_M))
                else:
                    target = self.np_random.uniform(0.0, self.track_len)
                s0 = self.track.cartesian_to_frenet(f.x, f.y)[0]
                f, start_action = self._approach(f, float((target - s0) % self.track_len))
                if f is None:
                    continue                 # crashed or stalled on the way: start again from the spawn
            break

        if self.line is not None:
            self.prev_s = self.line.cartesian_to_frenet(f.x, f.y)[0]
        else:
            self.prev_s = self.track.cartesian_to_frenet(f.x, f.y)[0] if self.has_track else 0.0
        self.prev_speed, self.prev_t = f.speed, self.bridge.sim_clock
        self._follow_s = None                # scripted test drivers keep their centre-line position here
        self.prev_xy, self.prev_lap_count = (f.x, f.y), f.lap_count
        self.base_collisions = f.collisions
        self.prev_action = start_action
        self.recent_progress = deque([0.0], maxlen=self.stall_steps + 1)
        self.max_progress = 0.0
        self.progress, self.steps, self.laps, self.crashes = 0.0, 0, 0, 0
        self.t0 = self.bridge.sim_clock
        self.next_step_t = self.t0
        self.lap_start_t, self.lap_times = 0.0, []
        return self._observe(f), {'s': float(self.prev_s)}

    def _approach(self, f: Telemetry, distance: float):
        """Drive the scripted line `distance` metres from the spawn. Returns (frame, last action), or
        (None, None) if the car crashed or stopped responding on the way."""
        s = self.track.cartesian_to_frenet(f.x, f.y)[0]
        base_collisions, done = f.collisions, 0.0
        dt = 1.0 / CONTROL_HZ
        n = len(self.radius)
        preview = max(1, int(APPROACH_PREVIEW_M / (self.track_len / n)))
        limit = self.bridge.sim_clock + 2 * distance / APPROACH_MIN_SPEED + 5.0
        while done < distance:
            i = int(np.searchsorted(self.track.s_at, s % self.track_len, side='right')) - 1
            r_min = float(self.radius[(i + np.arange(preview)) % n].min())
            speed = float(np.clip(math.sqrt(APPROACH_LATERAL_ACCEL * r_min), APPROACH_MIN_SPEED, APPROACH_MAX_SPEED))
            throttle_action = throttle_to_action(speed * THROTTLE_PER_MPS, *self.throttle_range())
            lookahead = float(np.clip(0.4 * abs(f.speed) + 0.6, 0.8, 2.0))   # longer when faster, or it weaves
            action = np.array([pursuit_steer(self.track, f, s, lookahead), throttle_action], np.float32)
            throttle_cmd, steering_cmd = action_to_autodrive(action, *self.throttle_range())
            self.bridge.set_command(throttle_cmd, steering_cmd)
            f = self.bridge.wait_sim_time(dt, self.STEP_TIMEOUT_S)
            if f is None or f.collisions > base_collisions or self.bridge.sim_clock > limit:
                return None, None
            s_new = self.track.cartesian_to_frenet(f.x, f.y, s_guess=s)[0]
            done += self.track.wrap_ds(s_new, s)
            s = s_new
        return f, action

    def step(self, action):
        action = np.clip(np.asarray(action, np.float32).reshape(2), -1.0, 1.0)
        throttle_lo, throttle_hi = self.throttle_range()
        throttle_cmd, steering_cmd = self._commands(action)
        if not self.allow_reverse and throttle_cmd < 0.0:
            f_now = self.bridge.latest()
            if f_now is None or f_now.speed < NO_REVERSE_MIN_SPEED:
                throttle_cmd = 0.0           # brake while moving forward, but never drive backwards
        self.bridge.set_command(throttle_cmd, steering_cmd)
        self.total_steps += 1
        # A fixed schedule, so overshooting to the next frame does not build up and slow the rate.
        # If a step ran late by more than a whole period, start the schedule again from now.
        dt = 1.0 / CONTROL_HZ
        now = self.bridge.sim_clock
        self.next_step_t = max(self.next_step_t + dt, now + 0.5 * dt)
        f = self.bridge.wait_sim_clock(self.next_step_t, self.STEP_TIMEOUT_S)
        if f is None:                      # simulator crashed or was closed: end the episode cleanly
            obs = np.zeros(self.observation_space.shape, np.float32)
            return obs, 0.0, False, True, {'sim_stalled': True, 'collision': False, 'stalled': False,
                                           'wrong_way': False, 'off_line': False, 'track': self.track_name, 'laps': self.laps, 'crashes': self.crashes,
                                           'end_reason': 'other', 'lap_times': list(self.lap_times)}

        new_collisions = max(0, f.collisions - self.base_collisions)
        collision = new_collisions > 0
        if collision and not self.crash_ends_episode:
            self.base_collisions = f.collisions   # count each collision once; the episode goes on
            self.crashes += new_collisions
        if self.line is not None:            # progress and laps along the race line; ey is the distance from it
            s, ey = self.line.cartesian_to_frenet(f.x, f.y, s_guess=self.prev_s)
            ds = self.line.wrap_ds(s, self.prev_s)
            lap_completed = self.progress + ds >= (self.laps + 1) * self.line.length
        elif self.has_track:
            s, ey = self.track.cartesian_to_frenet(f.x, f.y, s_guess=self.prev_s)
            ds = self.track.wrap_ds(s, self.prev_s)
            lap_completed = self.progress + ds >= (self.laps + 1) * self.track_len
        else:                              # distance driven forward, laps from the simulator's counter
            ds = (f.x - self.prev_xy[0]) * math.cos(f.yaw) + (f.y - self.prev_xy[1]) * math.sin(f.yaw)
            s, ey = self.progress + ds, 0.0
            lap_completed = f.lap_count > self.prev_lap_count
        if collision and not self.crash_ends_episode:
            # The simulator moved the car back. With a centre line the jump back counts as negative
            # progress, so the same stretch cannot pay twice; with track none it counts as none.
            if not self.has_track:
                ds = 0.0
            lap_completed = lap_completed and not self.has_track
        self.prev_s, self.prev_xy, self.prev_lap_count = s, (f.x, f.y), f.lap_count
        self.progress += ds
        self.steps += 1
        t = self.bridge.sim_clock - self.t0

        r_lap_time, r_lap = 0.0, 0.0
        if lap_completed:
            lap_s = t - self.lap_start_t
            # On track 'none' the first line crossing of an episode may come a few metres after the
            # spawn, so with the lap_time preset it pays neither bonus; 'basic' keeps paying it as before.
            full_lap = self.has_track or self.laps > 0
            r_lap = self.w['lap_bonus'] if full_lap or not self.w['lap_time'] else 0.0
            if full_lap and lap_s > 0:      # see LAP_TIME_MAX_RATIO
                best = self.best_lap_s or lap_s
                r_lap_time = self.w['lap_time'] * min(best / lap_s, LAP_TIME_MAX_RATIO)
                self.best_lap_s = min(best, lap_s)
            self.laps += 1
            if full_lap:                     # the first crossing on track 'none' is not a whole lap
                self.lap_times.append(round(lap_s, 3))
            self.lap_start_t = t
        r_explore = 0.0
        if self.w['explore'] and not collision:
            cell = (int(f.x // EXPLORE_CELL_M), int(f.y // EXPLORE_CELL_M),
                    int((f.yaw % (2 * math.pi)) / (2 * math.pi) * EXPLORE_HEADING_BINS) % EXPLORE_HEADING_BINS,
                    int(f.speed // EXPLORE_SPEED_MPS))
            self.visits[cell] += 1
            r_explore = self.w['explore'] / math.sqrt(self.visits[cell])
        obs = self._observe(f)
        self.recent_progress.append(self.progress)
        if collision and not self.crash_ends_episode:
            self.max_progress = self.progress    # wrong way counts from where the car was put back
        self.max_progress = max(self.max_progress, self.progress)
        new_m = max(0.0, self.progress - self.record_progress_m) if not collision else 0.0
        self.record_progress_m += new_m
        wrong_way = (not collision and self.wrong_way_m > 0
                     and self.progress < self.max_progress - self.wrong_way_m)
        off_line = not collision and not wrong_way and self.max_ey > 0 and abs(ey) > self.max_ey
        heading_err = 0.0
        if self.w['heading'] and self.has_track:
            ref = self.line if self.line is not None else self.track
            i = int(np.searchsorted(ref.s_at, s % ref.length, side='right')) - 1
            heading_err = 1.0 - math.cos(f.yaw - math.atan2(ref.seg[i, 1], ref.seg[i, 0]))
        stalled = (not collision and not wrong_way and not off_line and self.stall_steps > 0
                   and len(self.recent_progress) > self.stall_steps
                   and self.progress - self.recent_progress[0] < self.stall_min_m)
        now_t = self.bridge.sim_clock
        decel = (self.prev_speed - f.speed) / (now_t - self.prev_t) if now_t > self.prev_t else 0.0
        self.prev_speed, self.prev_t = f.speed, now_t
        terms = {'r_progress': self.w['progress'] * ds,
                 'r_lap': r_lap,
                 'r_collision': -self.w['collision'] * (
                     new_collisions if collision and not self.crash_ends_episode
                     else 1 if (collision or wrong_way or off_line) else 0),
                 'r_stall': -self.w['stall'] if stalled else 0.0,
                 'r_speed': self.w['speed'] * f.speed,
                 'r_race_line': -self.w['race_line'] * abs(ey) if self.line is not None else 0.0,
                 'r_steer_rate': -self.w['steer_rate'] * abs(float(action[0]) - float(self.prev_action[0])),
                 'r_decel': -self.w['decel'] * max(0.0, decel - DECEL_FREE_MPS2) if not collision else 0.0,
                 'r_lap_time': r_lap_time,
                 'r_time': -self.w['time'],
                 'r_new_distance': self.w['new_distance'] * new_m,
                 'r_explore': r_explore,
                 'r_centerline': -self.w['centerline'] * ey * ey if self.has_track else 0.0,
                 'r_heading': -self.w['heading'] * heading_err}
        reward = sum(terms.values())

        crash_end = collision and self.crash_ends_episode
        terminated = crash_end or stalled or wrong_way or off_line
        truncated = self.laps >= self.max_laps or self.steps >= self.max_steps
        end_reason = ('collision' if crash_end else 'stalled' if stalled else 'wrong_way' if wrong_way
                      else 'off_line' if off_line else 'other' if truncated else None)
        self.prev_action = action
        info = {'collision': collision, 'stalled': stalled, 'wrong_way': wrong_way, 'off_line': off_line,
                'track': self.track_name, 'decel_mps2': float(decel),
                'laps': self.laps, 'lap_times': list(self.lap_times),
                'crashes': self.crashes + (1 if crash_end else 0), 'end_reason': end_reason,
                's': float(s), 'ey': float(ey), 'speed': f.speed, 'yaw_rate': f.yaw_rate,
                'progress_m': float(self.progress), 'sim_time': round(t, 3), 'throttle_cmd': throttle_cmd,
                'throttle_lo': throttle_lo, 'throttle_hi': throttle_hi,
                'record_progress_m': float(self.record_progress_m),
                'steering_feedback': f.steering, 'sim_lap_count': f.lap_count, 'sim_last_lap_time': f.last_lap_time,
                **{k: float(v) for k, v in terms.items()}}
        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.bridge.set_command(0.0, 0.0)
