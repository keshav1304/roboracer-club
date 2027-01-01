"""The gym: end to end PPO on a car that brakes, slides and lags like AutoDRIVE's, on many tracks.

    from race_env_v2 import make_env
    env = make_env(seed=0)                           # training: random track, random physics, random start
    env = make_env(tracks=['icra'], randomize=False, random_start=False, seed=0)   # evaluation on ICRA
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

What the policy does not get to rely on, by design (the reasons are in README.md):
- the physics. Each episode draws one friction value MU that scales accelerating, braking and turning
  together, plus the tyre curve, steering, delays and mass around the values fitted to AutoDRIVE
  (vehicle.DR_RANGES). 30 % of episodes use the older KS + slide model instead (vehicle.MODEL_EMPIRICAL).
- the timing. Steering and throttle reach the car 20 to 50 ms and 20 to 60 ms after they are sent, the
  observation can be up to 20 ms old, the control step is 50 ms +/- 5 ms, and up to 2 % of steps arrive
  100 to 200 ms late (what AutoDRIVE does when its window has the focus). The late steps are what crash
  drivers, so they are what the policy most needs to see.
- the track. Random track from the bank (tracks.training_bank), mirrored and reversed, random start.

Action, 2 floats in [-1, 1] (contract.action_to_commands)
    action[0]  share of the steering the envelope allows at the current speed, +1 = left
    action[1]  below -0.9: throttle 0, which brakes all four wheels. Above: throttle 0.005 to 0.32.
Observation, 114 float32 (contract.build_observation)
    108 LiDAR bins, speed, last steering command, last throttle action, yaw rate, two accelerations.
Reward per control step (REWARD_WEIGHTS), "v4"
    10 * metres along the centre line - 1 per 50 ms + 50 per lap - 100 on a crash (wall, slide, spin or
    stall, all end the episode) - 3.5 * max(0, demand / limit - 0.85)^2 - 0.1 * |steering change|
    - 0.02 * |throttle action change| + shaping (gamma * phi(s') - phi(s), phi = -k (ey - ey_teacher)^2, k
    set by the trainer and turned down to 0).
"""
from __future__ import annotations

import math
import os
import re
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'track_bank'))   # visible_pockets

import contract as C                                    # noqa: E402
import tracks as T                                      # noqa: E402
import vehicle as V                                     # noqa: E402
from teacher import Teacher                             # noqa: E402

REWARD_WEIGHTS = {'progress': 10.0, 'time': 1.0, 'lap_bonus': 50.0, 'crash': 100.0, 'margin': 3.5,
                  'steer_rate': 0.1, 'thr_rate': 0.02, 'shaping': 0.0}
# Late steps are the timing fault that matters: 2 % of steps arriving 100 to 200 ms late crash pure pursuit
# x1.15 in 14 of 20 episodes, while 20 ms of observation delay or +/-5 ms of jitter crash none (validate_v2.py).
TIMING = dict(late_prob=(0.0, 0.02), late_extra=(0.05, 0.15), step_jitter=0.005, obs_delay=(0.0, 0.020))
SENSOR = dict(lidar_noise=(0.01, 0.03), lidar_dropout=(0.0, 0.01), speed_noise=0.02)
SPIN_BETA = math.radians(15.0)
SLIDE_TIME = 0.05             # s of tyre sliding in one step that counts as a slide
PRACTICE_RATE = 0.2           # weight of the newest episode in a track's running crash rate (set_practice)
STALL_SPEED, STALL_TIME, STALL_GRACE = 0.3, 1.0, 2.0


TRACKS = {}    # {entry: track with its teacher}, filled by preload() and used by every environment made in this process


def load_track(entry):
    folder, mirror, reverse = entry
    if os.path.basename(folder).startswith('gen'):
        T.ensure_generated(int(os.path.basename(folder)[3:]))
    tr = T.RaceTrack(folder, mirror=mirror, reverse=reverse)
    tr.teacher = Teacher(tr, cache_dir=os.path.join(T.GEN_DIR, 'teacher'))
    return tr


def preload(entries):
    """Load tracks once for several trainings: processes forked after this share them in memory.
    Within a process, no two environments may have an entry in common, as a track's teacher has state."""
    for e in entries:
        TRACKS[tuple(e)] = load_track(tuple(e))


class RaceEnvV2(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, tracks=None, seed: int = 0, randomize: bool = True, random_start: bool = True,
                 empirical_share: float = 0.3, reward_weights: dict | None = None, slide_is_crash: bool = True,
                 use_envelope: bool = True, grip_shield: bool = False, n_generated: int = 200,
                 tracks_per_worker: int = 40, max_steps: int = 3000, max_laps: int = 10, gamma: float = 0.995,
                 timing: bool = True, model: int | None = None, holdout=T.HOLDOUT,
                 focus_track: str | None = None, focus_share: float = 0.0,
                 power_lat: float | None = None, power_thr: float = 0.25, wall_margin: float = 0.0,
                 bank: list | None = None, tip_share: float = 0.0, tip_seconds=(2.0, 3.0),
                 dead_share: float = 0.0, dead_seconds=(2.5, 4.5),
                 scan_pool: str = 'mean', memory=()):
        super().__init__()
        unknown = set(reward_weights or {}) - set(REWARD_WEIGHTS)
        if unknown:
            raise ValueError(f'unknown reward weights {sorted(unknown)}; have {sorted(REWARD_WEIGHTS)}')
        self.w = dict(REWARD_WEIGHTS, **(reward_weights or {}))
        assert scan_pool in C.SCAN_POOLS, scan_pool
        self.scan_pool = scan_pool                           # run11: 'meanmin' adds 108 min-pooled bins (obs v3)
        self.memory = C.ScanMemory(memory)                   # past scans in the observation, e.g. C.MEMORY_OFFSETS
        self.randomize, self.random_start, self.empirical_share = randomize, random_start, empirical_share
        self.slide_is_crash, self.use_envelope, self.grip_shield = slide_is_crash, use_envelope, grip_shield
        # 2026-12-31: SPEED_RULE_TRAIN='{...}' (JSON) applies contract.SpeedRule to every action inside the env, so a
        # policy can be trained with the straight-line speed rule as part of the car (off when unset).
        _sr = os.environ.get('SPEED_RULE_TRAIN')
        self.speed_rule = C.SpeedRule(scan_pool, **__import__('json').loads(_sr)) if _sr else None
        self._last_obs = None
        self.max_steps, self.max_laps, self.gamma, self.timing = max_steps, max_laps, gamma, timing
        self.fixed_model = model
        # focus_share of episodes run on focus_track as raced (not mirrored or reversed), the rest on the bank
        self.focus = (T.REAL[focus_track], False, False) if focus_track and focus_share > 0 else None
        self.focus_share = focus_share
        # optional crash rule from AutoDRIVE logs (2026-11-02): lateral accel (speed x yaw rate over the control step)
        # above power_lat with throttle >= power_thr for 2 steps. Every AutoDRIVE spin of the refit policy came after
        # this; pure pursuit x1.15 and P5, always clean in AutoDRIVE, never do it at 8.0 in this env
        self.power_lat, self.power_thr = power_lat, power_thr
        # optional room around the collision box (m): a wall closer than this to the car's outline is a crash. In AutoDRIVE
        # pure pursuit and P5 never came closer than 0.10 m, the end to end policies rode at 0 to 0.05 m and touched there
        self.wall_margin, self._edt_m = wall_margin, (None, None)
        # optional targeted starts (run7): tip_share of random-start episodes begin tip_seconds (of the teacher's
        # driving) before one of the track's slowest teacher corners, on the teacher's line at 60-100 % of its speed
        # there, so the hard corners (the styled hairpins' pointed tips) get practised far more often
        self.tip_share, self.tip_seconds = tip_share, tuple(tip_seconds)
        # optional dead-end starts (run14): on tracks with dead ends, dead_share of random-start episodes begin
        # dead_seconds (of the teacher's driving) before the place where a dead end leaves the road, on the teacher's
        # line at 60-100 % of its speed there. run13 failed 67 of its 160 dead-end validation tracks, every time at a
        # dead end, mostly by taking it for the road at about 5 m/s; it meets each dead end once or twice a lap
        self.dead_share, self.dead_seconds = dead_share, tuple(dead_seconds)
        # optional teacher labels (run15, set_teacher_label): every step's info carries the teacher's action for the
        # state the returned observation shows, and whether the car is near a dead end, for imitation during PPO
        self.teacher_label = None
        self.trap_labels = False      # run17: put trap_dirs (set_trap_labels) in every step's info
        self._rng0 = np.random.default_rng(seed)
        if bank is not None:                                 # (folder, mirror, reverse) entries given by the trainer
            self.bank = [tuple(b) for b in bank]
        elif tracks is None:                                 # training bank, a fixed subset per worker
            bank = T.training_bank(n_generated, holdout=tuple(holdout or ()))
            pick = self._rng0.choice(len(bank), size=min(tracks_per_worker, len(bank)), replace=False)
            real = [b for b in bank if not os.path.basename(b[0]).startswith('gen')]
            self.bank = list({b: None for b in real + [bank[i] for i in pick]})
        else:
            self.bank = []
            for name in tracks:
                folder = T.KNOWN.get(name) or (T.ensure_generated(int(name[3:])) if name.startswith('gen') else name)
                self.bank.append((folder, name.endswith('_m'), name.endswith('_r')))
        self._cache = {}
        # optional curriculum (run8): set_family_weights() picks each episode's family by weight first, then an
        # entry of that family from this worker's bank. None (the default) = uniform over the bank, as before.
        self.fam_weights, self._fam_idx = None, None
        # optional extra practice: set_practice(share) makes that share of episodes pick their track by how often the
        # policy has lately crashed on it, the rest stay uniform. Per entry of this worker's bank: a running crash rate
        # (new tracks start at 0.5, so they get tried) and the episodes driven. 0 (the default) = off, nothing changes.
        self.practice, self._entry = 0.0, None
        self.crash_rate, self.episodes = np.full(len(self.bank), 0.5), np.zeros(len(self.bank), int)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        low = C.obs_low(scan_pool, self.memory.offsets)
        self.observation_space = spaces.Box(low, np.ones(len(low), np.float32), dtype=np.float32)
        self._seed = seed
        self.car = None

    # ---- setup ---------------------------------------------------------------------------------
    def _track(self, entry):
        if entry not in self._cache:
            self._cache[entry] = TRACKS.get(entry) or load_track(entry)
        return self._cache[entry]

    def set_shaping(self, k: float):
        self.w['shaping'] = float(k)

    def set_family_weights(self, weights):
        """{family: weight} for the run8 curriculum (families as in bank.py, e.g. concave_styled), or None."""
        self.fam_weights = {k: float(v) for k, v in weights.items()} if weights else None

    def set_practice(self, share: float):
        """Start counting crashes afresh and give `share` of the episodes to the tracks with the most."""
        self.practice = float(share)
        self.crash_rate[:], self.episodes[:], self._entry = 0.5, 0, None    # the episode under way is not counted

    def set_trap_labels(self, on: bool = True):
        """Put 'trap_dirs' in every step's info: for each of the 108 LiDAR bins, 1 if its middle beam crosses a trap
        (a dead end or divider end, track_bank/visible_pockets.traps) before it hits a wall. What the policy's trap
        head learns to predict (train.py --trap-aux); all 0 on tracks without traps."""
        self.trap_labels = bool(on)

    def set_teacher_label(self, speed_scale: float | None):
        """Put the teacher's action (its planned speeds x speed_scale) in every step's info as 'teacher_action', and
        'near_dead' (see _near_dead); None stops it."""
        self.teacher_label = speed_scale

    def practice_stats(self):
        """[(entry, crash rate, episodes)] of this worker's bank."""
        return [((os.path.basename(f) + ('_m' if m else '') + ('_r' if v else '')), float(c), int(n))
                for (f, m, v), c, n in zip(self.bank, self.crash_rate, self.episodes)]

    def _pick_entry(self, r):
        if self.practice and r.uniform() < self.practice:
            return int(r.choice(len(self.bank), p=self.crash_rate / self.crash_rate.sum()))
        if not self.fam_weights:
            return int(r.integers(len(self.bank)))
        if self._fam_idx is None:
            self._fam_idx = {}
            for i, b in enumerate(self.bank):
                self._fam_idx.setdefault(re.sub(r'_\d+$', '', os.path.basename(b[0])), []).append(i)
        fams = [f for f in self._fam_idx if self.fam_weights.get(f, 0.0) > 0]
        if not fams:
            return int(r.integers(len(self.bank)))
        p = np.array([self.fam_weights[f] for f in fams]); p = p / p.sum()
        idx = self._fam_idx[fams[int(r.choice(len(fams), p=p))]]
        return idx[int(r.integers(len(idx)))]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed)
        self._seed = None
        r = self.np_random
        if self.focus is not None and r.uniform() < self.focus_share:
            self._entry, self.track = None, self._track(self.focus)
        else:
            self._entry = self._pick_entry(r)
            self.track = self._track(self.bank[self._entry])
        model = self.fixed_model if self.fixed_model is not None else (
            V.MODEL_EMPIRICAL if r.uniform() < self.empirical_share else V.MODEL_TWIN)
        self.params = V.sample_params(r, model, self.randomize)
        if not self.timing:
            self.params[V.IDX['delay_s']] = self.params[V.IDX['delay_t']] = 0.0
        self.car = V.Car(self.params)
        # sensors and timing for this episode
        u = (lambda lo_hi: float(r.uniform(*lo_hi))) if self.randomize else (lambda lo_hi: float(lo_hi[0]))
        self.lidar_noise = u(SENSOR['lidar_noise'])
        self.lidar_dropout = u(SENSOR['lidar_dropout'])
        self.late_prob = u(TIMING['late_prob']) if self.timing else 0.0
        self.obs_delay = u(TIMING['obs_delay']) if self.timing else 0.0
        # start
        tr = self.track
        dead = self.random_start and self.dead_share > 0 and r.uniform() < self.dead_share and bool(self._dead_ends(tr))
        tip = not dead and self.random_start and self.tip_share > 0 and r.uniform() < self.tip_share
        for _ in range(50):
            if dead:
                x, y, yaw, v0 = self._tip_start(tr, r, self._dead_ends(tr), self.dead_seconds)
            elif tip:
                x, y, yaw, v0 = self._tip_start(tr, r)
            elif self.random_start:
                s0 = float(r.uniform(0, tr.length))
                i = int(round(s0 / 0.1)) % tr.n
                ey = float(r.uniform(-1, 1)) * max(0.0, 0.6 * (min(tr.wr[i], tr.wl[i]) - 0.3))
                x, y, yaw, i = tr.pose_at(s0, ey, float(r.uniform(-0.2, 0.2)))
                v0 = float(r.uniform(0.0, 5.0)) if r.uniform() < 0.7 else 0.0
            else:
                x, y, yaw, i = tr.pose_at(self._fixed_start_s(tr))
                v0 = 0.0
            if all(tr.free(x + dx, y + dy, 0.2) for dx, dy in ((0, 0), (0.25 * math.cos(yaw), 0.25 * math.sin(yaw)),
                                                               (-0.25 * math.cos(yaw), -0.25 * math.sin(yaw)))):
                break
        self.car.reset(x, y, yaw, v0)
        self.car.command(0.0, v0 / 24.4)
        tr.teacher.reset()
        self.prev_s, _, self.prev_i = tr.project(x, y)
        self.progress, self.steps, self.laps, self.lap_start_t, self.lap_times = 0.0, 0, 0, 0.0, []
        self.last_steer, self.last_thr_action = 0.0, -1.0 if v0 == 0 else float(C.commands_to_action(0, v0 / 24.4, v0)[1])
        self.v_hist = [v0, v0, v0]
        self._obs_pose = (x, y, yaw, 0.0)
        self.snapshot = (x, y, yaw, v0)
        self._stall_t, self._shield_over, self._coasting = 0.0, 0, False
        self._power_over = 0
        self.prev_phi = self._phi(self.prev_i, self._ey(x, y))
        self.memory.reset()
        obs = self._observe(x, y, yaw, v0, 0.0)
        self._last_obs = obs
        return obs, self._info_base()

    # ---- helpers --------------------------------------------------------------------------------
    @staticmethod
    def _tips(th):
        """Indices on the teacher line of the track's hard corners: local speed minima (over +-2 m) no faster
        than 1.3 x the lap's slowest point. Cached on the teacher."""
        if getattr(th, '_tips', None) is None:
            v, n = th.v, len(th.v)
            w = 20
            idx = [i for i in range(n) if v[i] <= v[np.arange(i - w, i + w + 1) % n].min() + 1e-9
                   and v[i] <= 1.3 * v.min()]
            keep = []                                            # one index per flat minimum
            for i in idx:
                if not keep or i - keep[-1] > w:
                    keep.append(i)
            if len(keep) > 1 and keep[0] + n - keep[-1] <= w:
                keep.pop()
            th._tips = keep or [int(np.argmin(v))]
        return th._tips

    @classmethod
    def _near_dead(cls, tr, before=4.0, after=2.0):
        """Centre-line mask: from `before` m ahead of to `after` m past each trap's mouth (track_bank/visible_pockets:
        where a dead end or divider end opens onto the road, by driving distance), the stretch where a driver must
        choose. Cached."""
        if getattr(tr, '_near_dead_mask', None) is None:
            m = np.zeros(tr.n, bool)
            dead = cls._dead_ends(tr)
            if dead:
                from scipy.spatial import cKDTree
                step = tr.length / tr.n
                tree = cKDTree(np.c_[tr.cx, tr.cy])
                for j in dead:
                    k = int(tree.query(tr.teacher.xy[j])[1])
                    m[(k + np.arange(-int(before / step), int(after / step) + 1)) % tr.n] = True
            tr._near_dead_mask = m
        return tr._near_dead_mask

    @staticmethod
    def _dead_ends(tr):
        """Indices on the teacher line of the mouths of the track's traps, in driving order: dead ends and divider
        ends (pockets >= 1.6 m past the road's edge, longer than their mouth is wide), with the mouth where the pocket
        opens onto the road by driving distance (track_bank/visible_pockets.traps). [] on tracks built without them.
        Until run17 this was the first centre-line point any free map > 0.3 m past the edge lay beside, which put a
        divider end's mouth at the start of its blind lane, well before the divider's tip. Cached on the track."""
        if getattr(tr, '_dead_idx', None) is None:
            import visible_pockets
            tr._dead_idx = sorted(t['idx'] for t in visible_pockets.traps(tr))
        return tr._dead_idx

    def _tip_start(self, tr, r, targets=None, seconds=None):
        """A start tip_seconds before a random hard corner (or `seconds` before one of `targets`, indices on the
        teacher line): (x, y, yaw, speed), on the teacher's line with a little noise."""
        th = tr.teacher
        n = len(th.xy)
        tips = self._tips(th) if targets is None else targets
        j = int(tips[int(r.integers(len(tips)))])
        back, t = float(r.uniform(*(self.tip_seconds if seconds is None else seconds))), 0.0
        while t < back:                                          # walk back along the line by teacher time
            j = (j - 1) % n
            t += 0.1 / max(float(th.v[j]), 0.5)
        dx, dy = th.xy[(j + 1) % n] - th.xy[j - 1]
        yaw = math.atan2(dy, dx) + float(r.uniform(-0.05, 0.05))
        off = float(r.normal(0.0, 0.05))
        x, y = th.xy[j, 0] - off * math.sin(yaw), th.xy[j, 1] + off * math.cos(yaw)
        return x, y, yaw, float(th.v[j]) * float(r.uniform(0.6, 1.0))

    @staticmethod
    def _fixed_start_s(tr, straight_r=3.0):
        """Where a fixed start puts the car: the real tracks' own spawn (s = 0), and on generated tracks the middle
        of the longest stretch curving no tighter than straight_r, since their s = 0 can sit in a tight corner
        (concave run: 2 of the best policy's 23 validation crashes came within 1.5 m of the spawn)."""
        if tr.folder in T.KNOWN.values():
            return 0.0
        if getattr(tr, 'start_s', None) is None:
            h = np.unwrap(np.arctan2(tr.ty, tr.tx))
            k = np.abs(np.gradient(h)) / 0.1
            k = np.convolve(np.r_[k[-5:], k, k[:5]], np.ones(11) / 11, 'same')[5:-5]
            low = k < 1 / straight_r
            if low.all() or not low.any():
                tr.start_s = 0.0
            else:
                first = int(np.argmin(low))                       # start scanning just after a curved point
                run, best, best_i = 0, 0, 0
                for j in range(1, tr.n + 1):
                    idx = (first + j) % tr.n
                    run = run + 1 if low[idx] else 0
                    if run > best:
                        best, best_i = run, idx
                tr.start_s = float(((best_i - best / 2) % tr.n) * 0.1)
        return tr.start_s

    def _ey(self, x, y):
        return self.track.project(x, y, self.prev_i)[1]

    def _phi(self, i, ey):
        if not self.w['shaping']:
            return 0.0
        return -self.w['shaping'] * (ey - self.track.teacher.ey_at(i)) ** 2

    def _observe(self, x, y, yaw, v, yaw_rate):
        r = self.np_random
        scan = self.track.scan(x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw)
        self._scan_at = (x + C.LIDAR_X * math.cos(yaw), y + C.LIDAR_X * math.sin(yaw), yaw, scan)   # before noise
        if self.lidar_noise:
            scan = scan + r.normal(0.0, self.lidar_noise, size=scan.shape)
        if self.lidar_dropout:
            scan = np.where(r.uniform(size=scan.shape) < self.lidar_dropout, C.MAX_RANGE, scan)
        v_meas = v * (1.0 + r.normal(0.0, SENSOR['speed_noise'])) if self.randomize else v
        self.v_hist = [v_meas] + self.v_hist[:2]
        self.v_obs = v_meas
        return C.build_observation(scan, v_meas, self.last_steer, self.last_thr_action, yaw_rate, self.v_hist,
                                   self.scan_pool, self.memory.update(scan, x, y, yaw, v))

    def _info_base(self):
        p = self.params
        return {'track': self.track.name, 'model': 'twin' if p[0] == V.MODEL_TWIN else 'empirical',
                'mu': float(p[V.IDX['mu']]), 'k_couple': float(p[V.IDX['k_couple']]),
                'delay_s': float(p[V.IDX['delay_s']]), 'teacher_lap': self.track.teacher.lap_time}

    def expert_action(self, speed_scale: float = 1.0) -> np.ndarray:
        """The teacher's action for the current (true) state, its planned speeds scaled by speed_scale."""
        c = self.car
        return self.track.teacher.action(c.x, c.y, c.yaw, c.speed, self.use_envelope, speed_scale)

    # ---- step -------------------------------------------------------------------------------------
    def step(self, action):
        action = np.clip(np.asarray(action, np.float32).reshape(2), -1.0, 1.0)
        if self.speed_rule is not None and self._last_obs is not None:
            action = self.speed_rule(self._last_obs, action)
        steer_cmd, thr_cmd = C.action_to_commands(action, self.v_obs, self.use_envelope)
        return self._advance(steer_cmd, thr_cmd, float(action[1]))

    def step_commands(self, steer_cmd: float, thr_cmd: float):
        """Step with raw AutoDRIVE commands (for classic drivers and validation), no envelope."""
        a1 = float(C.commands_to_action(steer_cmd, thr_cmd, self.v_obs, False)[1])
        return self._advance(float(np.clip(steer_cmd, -1, 1)), float(np.clip(thr_cmd, 0, 1)), a1)

    def _advance(self, steer_cmd, thr_cmd, a1):
        shielded = False
        if self.grip_shield:                                     # the P5 deploy node's rule, optional here
            dem = C.demand(self.v_obs, steer_cmd * C.MAX_STEER)
            self._shield_over = self._shield_over + 1 if dem > 9.2 else 0
            self._coasting = (self._coasting and dem > 8.8) or self._shield_over >= 2
            if self._coasting:
                thr_cmd, shielded = 0.0, True
        self.car.command(steer_cmd, thr_cmd)
        r = self.np_random
        dt = C.DT_CONTROL
        if self.timing:
            dt += float(r.uniform(-TIMING['step_jitter'], TIMING['step_jitter']))
            if r.uniform() < self.late_prob:
                dt += float(r.uniform(*TIMING['late_extra']))
        ed, ox, oy, res = self.track.edt, self.track.ox, self.track.oy, self.track.res
        if self.wall_margin:
            if self._edt_m[0] is not self.track:
                self._edt_m = (self.track, np.ascontiguousarray(ed - self.wall_margin))
            ed = self._edt_m[1]
        t_obs = max(0.001, dt - self.obs_delay)
        out1 = self.car.run(t_obs, ed, ox, oy, res)
        snap = (self.car.x, self.car.y, self.car.yaw, self.car.speed)
        out2 = self.car.run(dt - t_obs, ed, ox, oy, res) if out1[V.O_COL] == 0 and dt > t_obs else np.zeros(6)
        out = np.maximum(out1, out2)
        out[V.O_TSF], out[V.O_TSR] = out1[V.O_TSF] + out2[V.O_TSF], out1[V.O_TSR] + out2[V.O_TSR]
        c = self.car
        wall = bool(out[V.O_COL] > 0)
        slide = bool(out[V.O_TSF] > SLIDE_TIME or out[V.O_TSR] > SLIDE_TIME)
        spin = bool(out[V.O_BETA] > SPIN_BETA)
        self._stall_t = self._stall_t + dt if (c.speed < STALL_SPEED and c.t > STALL_GRACE) else 0.0
        stall = self._stall_t > STALL_TIME
        power = False
        if self.power_lat:
            pyaw = self._obs_pose[2]
            lat = abs(snap[3] * math.atan2(math.sin(snap[2] - pyaw), math.cos(snap[2] - pyaw)) / max(1e-3, dt))
            self._power_over = self._power_over + 1 if (lat > self.power_lat and thr_cmd >= self.power_thr) else 0
            power = self._power_over >= 2
        crash = wall or spin or stall or power or (slide and self.slide_is_crash)
        # progress
        s, ey, i = self.track.project(c.x, c.y, self.prev_i)
        ds = s - self.prev_s
        L = self.track.length
        if ds < -L / 2:
            ds += L
        elif ds > L / 2:
            ds -= L
        self.prev_s, self.prev_i = s, i
        self.progress += ds
        self.steps += 1
        lap = self.progress >= (self.laps + 1) * L
        if lap:
            self.laps += 1
            self.lap_times.append(round(c.t - self.lap_start_t, 3))
            self.lap_start_t = c.t
        phi = self._phi(i, ey)
        dem = C.demand(self.v_obs, steer_cmd * C.MAX_STEER)
        ratio = dem / C.nominal_limit(steer_cmd * C.MAX_STEER)
        w = self.w
        terms = {'r_progress': w['progress'] * ds,
                 'r_time': -w['time'] * dt / C.DT_CONTROL,
                 'r_lap': w['lap_bonus'] if lap else 0.0,
                 'r_crash': -w['crash'] if crash else 0.0,
                 'r_margin': -w['margin'] * max(0.0, ratio - 0.85) ** 2,
                 'r_steer_rate': -w['steer_rate'] * abs(steer_cmd - self.last_steer),
                 'r_thr_rate': -w['thr_rate'] * abs(a1 - self.last_thr_action),
                 'r_shaping': (self.gamma * phi - self.prev_phi) if w['shaping'] else 0.0}
        self.prev_phi = phi
        reward = float(sum(terms.values()))
        # observation from the (possibly stale) snapshot
        px, py, pyaw, _ = self._obs_pose
        yaw_rate = math.atan2(math.sin(snap[2] - pyaw), math.cos(snap[2] - pyaw)) / max(1e-3, dt)
        self._obs_pose = (*snap[:3], c.t)
        self.last_steer, self.last_thr_action = steer_cmd, a1
        self.snapshot = snap                                    # what the sensors saw, for validation tools
        obs = self._observe(snap[0], snap[1], snap[2], snap[3], yaw_rate)
        terminated = crash
        truncated = (not crash) and (self.laps >= self.max_laps or self.steps >= self.max_steps)
        if self.practice and self._entry is not None and (terminated or truncated):
            self.crash_rate[self._entry] += PRACTICE_RATE * (crash - self.crash_rate[self._entry])
            self.crash_rate[self._entry] = max(self.crash_rate[self._entry], 0.01)
            self.episodes[self._entry] += 1
        info = dict(self._info_base(), wall=wall, slide=slide, spin=spin, stall=stall, power=power, crash=crash, laps=self.laps,
                    lap_times=list(self.lap_times), s=float(s), ey=float(ey), speed=c.speed, sim_time=c.t,
                    steer_cmd=steer_cmd, thr_cmd=thr_cmd, shield=shielded, demand_ratio=ratio,
                    slip_front=float(out[V.O_SF]), slip_rear=float(out[V.O_SR]), progress_m=self.progress,
                    **{k: float(v) for k, v in terms.items()})
        if self.teacher_label is not None and not (terminated or truncated):   # after a reset obs is the next track's
            info['teacher_action'] = self.expert_action(self.teacher_label)
            info['near_dead'] = bool(self._near_dead(self.track)[i])
        if self.trap_labels and not (terminated or truncated):
            info['trap_dirs'] = trap_directions(self.track, *self._scan_at)
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


_BIN_MID = np.array([c[len(c) // 2] for c in np.array_split(np.arange(C.NUM_BEAMS), C.LIDAR_BINS)])
_BIN_ANG = -C.FOV / 2 + _BIN_MID * C.FOV / (C.NUM_BEAMS - 1)
_RAY = np.arange(0.05, C.MAX_RANGE, 0.05)


def trap_directions(tr, lx, ly, yaw, scan):
    """108 values, 1 where the middle beam of a LiDAR bin crosses a trap's free map before its hit (see
    RaceEnvV2.set_trap_labels). The traps' cells are cached on the track."""
    if getattr(tr, '_trap_mask', None) is None:
        import visible_pockets
        t = visible_pockets.traps(tr)
        tr._trap_mask = np.any([x['mask'] for x in t], axis=0) if t else False
    out = np.zeros(C.LIDAR_BINS, np.uint8)
    if tr._trap_mask is False:
        return out
    a = yaw + _BIN_ANG
    reach = np.asarray(scan)[_BIN_MID]
    px = lx + np.cos(a)[:, None] * _RAY[None]
    py = ly + np.sin(a)[:, None] * _RAY[None]
    r = ((py - tr.oy) / tr.res).astype(int)
    c = ((px - tr.ox) / tr.res).astype(int)
    h, w = tr._trap_mask.shape
    ok = (_RAY[None] < reach[:, None]) & (r >= 0) & (c >= 0) & (r < h) & (c < w)
    hit = np.zeros(ok.shape, bool)
    hit[ok] = tr._trap_mask[r[ok], c[ok]]
    out[hit.any(1)] = 1
    return out


def make_env(seed: int = 0, **kwargs) -> RaceEnvV2:
    return RaceEnvV2(seed=seed, **kwargs)
