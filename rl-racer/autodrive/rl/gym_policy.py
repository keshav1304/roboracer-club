"""Runs a policy trained in ../../gym (env_v2) on the real AutoDRIVE Simulator.

The gym policy and this folder's own policies read different inputs and steer differently. GymPolicyEnv
is AutoDriveEnv with the gym's inputs and controls: the observation the policy was trained on, steering as a share of what the
grip limit allows at this speed, and throttle 0 (brake) or 0.005 to 0.32. Rewards, laps, resets and
timing stay AutoDriveEnv's, so the same class can also fine-tune a gym policy here.

The rules come from gym/env_v2/contract.py itself, so there is no second copy to keep in step.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from gymnasium import spaces

from autodrive_env import CONTROL_HZ, AutoDriveEnv
from sim_bridge import Telemetry, decode_lidar

CONTRACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gym', 'env_v2')
sys.path.insert(0, CONTRACT_DIR)
import contract as C  # noqa: E402

assert C.CONTROL_HZ == CONTROL_HZ, 'the gym and AutoDRIVE environments must run at the same rate'


class GymPolicy:
    """The actor in an exported .npz (gym/train_v2/export_policy.py). Same predict() as stable-baselines3."""

    def __init__(self, path: str):
        p = dict(np.load(path))
        if int(p.get('obs_version', 1)) < C.OBS_VERSION:
            raise ValueError(f'{path} uses observation version {int(p.get("obs_version", 1))}; '
                             f'only env_v2 policies (version {C.OBS_VERSION} and up) run here')
        self.obs_spec = C.obs_spec(p)                 # what it sees: LiDAR bins and memory
        p.setdefault('scan_pool', self.obs_spec['scan_pool'])     # files from before the choice existed
        for key, value in C.metadata(**self.obs_spec).items():
            same = key in p and (str(p[key]) == value if isinstance(value, str) else np.array_equal(p[key], value)
                                 if np.ndim(value) else np.isclose(p[key], value))
            if not same:                              # the file records the rules it was trained with
                raise ValueError(f'{path} was trained with a different {key} than gym/env_v2/contract.py')
        self.layers = [(p[f'w{i}'], p[f'b{i}']) for i in (1, 2, 3)]
        self.source = str(p['source'])

    def predict(self, obs, deterministic: bool = True):
        if not deterministic:
            raise ValueError('an exported gym policy has no exploration noise; it only runs deterministic')
        (w1, b1), (w2, b2), (w3, b3) = self.layers
        h = np.tanh(w2 @ np.tanh(w1 @ obs + b1) + b2)
        return np.clip(w3 @ h + b3, -1.0, 1.0).astype(np.float32), None


class GymPolicyEnv(AutoDriveEnv):
    """AutoDriveEnv with the gym's observation and action. obs_spec: GymPolicy.obs_spec, or make_env's scan_pool and
    memory."""

    def __init__(self, *args, obs_spec: dict | None = None, **kwargs):
        spec = obs_spec or {'scan_pool': 'mean', 'memory': ()}
        self.scan_pool, self.memory = spec['scan_pool'], C.ScanMemory(spec['memory'])
        super().__init__(*args, **kwargs)

    def _init_spaces(self, port: int) -> None:
        super()._init_spaces(port)
        low = C.obs_low(self.scan_pool, self.memory.offsets)
        self.observation_space = spaces.Box(low, np.ones(len(low), np.float32), dtype=np.float32)
        self._start_history()

    def _start_history(self) -> None:
        self._prev_frame: Telemetry | None = None
        self._speeds: list[float] = []
        self._last_steer, self._last_throttle_action = 0.0, -1.0
        self.memory.reset()

    def reset(self, *, seed=None, options=None):
        self._start_history()
        return super().reset(seed=seed, options=options)

    def _observe(self, f: Telemetry) -> np.ndarray:
        if f.lidar_b64:
            self._last_lidar = decode_lidar(f.lidar_b64)
        prev = self._prev_frame
        if prev is None:
            yaw_rate, self._speeds = 0.0, [f.speed] * 3
        else:
            # Time between the two frames themselves. The lap clock restarts at the line.
            dt = f.lap_time - prev.lap_time
            if dt <= 0:
                dt += f.last_lap_time
            if not 0 < dt < 1:
                dt = C.DT_CONTROL
            turn = f.yaw - prev.yaw
            yaw_rate = math.atan2(math.sin(turn), math.cos(turn)) / dt
            self._speeds = [f.speed] + self._speeds[:2]
        self._prev_frame = f
        return C.build_observation(self._last_lidar, f.speed, self._last_steer, self._last_throttle_action,
                                   yaw_rate, self._speeds, self.scan_pool,
                                   self.memory.update(self._last_lidar, f.x, f.y, f.yaw, f.speed))

    def _commands(self, action) -> tuple[float, float]:
        # The speed in the observation the policy has just acted on, as in the gym and the deploy node
        steer, throttle = C.action_to_commands(action, self._speeds[0])
        self._last_steer, self._last_throttle_action = steer, float(action[1])
        return throttle, steer
