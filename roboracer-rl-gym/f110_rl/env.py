"""
Single-car, end-to-end racing environment on top of f1tenth_gym (v1.0.0).

The policy sees a binned LiDAR scan plus its own speed and previous action,
and outputs normalized [steering, speed] in [-1, 1]. Reward is progress
along the track centerline, so the fastest clean lap is the best policy.

The inner f1tenth_gym simulator steps physics at `timestep` (0.01 s);
each policy decision is held for `frame_skip` physics steps (default
10 -> 10 Hz control).
"""
from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from f1tenth_gym.envs import F110Env

from f110_rl.tracks import ensure_track

# f1tenth_gym default vehicle steering limit (params["s_max"]), radians.
STEER_MAX = 0.4189


class CenterlineProgress:
    """Tracks arc-length progress of a point along a closed centerline."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray, window: int = 60):
        self.xy = np.stack([xs, ys], axis=1).astype(np.float64)
        seg = np.linalg.norm(np.diff(self.xy, axis=0, append=self.xy[:1]), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.length = float(seg.sum())
        self.window = window
        self.idx = 0

    def _nearest(self, x: float, y: float, local: bool) -> int:
        n = len(self.xy)
        if local:
            ids = (self.idx + np.arange(-self.window, self.window + 1)) % n
        else:
            ids = np.arange(n)
        d = np.sum((self.xy[ids] - (x, y)) ** 2, axis=1)
        best = int(np.argmin(d))
        # Lost track of the car (e.g. after a spin): fall back to global search.
        if local and d[best] > 25.0:
            return self._nearest(x, y, local=False)
        return int(ids[best])

    def reset(self, x: float, y: float) -> None:
        self.idx = self._nearest(x, y, local=False)

    def update(self, x: float, y: float) -> float:
        """Move to the new position; return signed progress in meters."""
        new_idx = self._nearest(x, y, local=True)
        ds = self.s[new_idx] - self.s[self.idx]
        if ds < -self.length / 2:
            ds += self.length
        elif ds > self.length / 2:
            ds -= self.length
        self.idx = new_idx
        return float(ds)


class F110RaceEnv(gym.Env):
    # human: real-time pygame window; human_fast: same window, as fast as possible
    metadata = {"render_modes": ["human", "human_fast", "rgb_array"]}

    def __init__(
        self,
        map_name: str = "Spielberg",
        n_bins: int = 180,
        max_range: float = 10.0,
        v_min: float = 1.0,
        v_max: float = 8.0,
        frame_skip: int = 10,
        timestep: float = 0.01,
        max_steps: int = 3000,
        max_laps: int = 2,
        random_start: bool = True,
        progress_weight: float = 1.0,
        collision_penalty: float = 20.0,
        steer_change_penalty: float = 0.05,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.map_name = map_name
        self.n_bins = n_bins
        self.max_range = max_range
        self.v_min = v_min
        self.v_max = v_max
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.max_laps = max_laps
        self.progress_weight = progress_weight
        self.collision_penalty = collision_penalty
        self.steer_change_penalty = steer_change_penalty

        ensure_track(map_name)
        self.sim = F110Env(
            config={
                "map": map_name,
                "num_agents": 1,
                "timestep": timestep,
                "integrator": "rk4",
                "model": "st",
                "control_input": ["speed", "steering_angle"],
                "observation_config": {
                    "type": "features",
                    "features": ["scan", "pose_x", "pose_y", "linear_vel_x", "collision"],
                },
                # cl = sample start poses along the centerline; random = anywhere
                # on the track (better coverage) vs. grid = fixed start line.
                "reset_config": {
                    "type": "cl_random_random" if random_start else "cl_grid_static"
                },
            },
            render_mode=render_mode,
        )
        centerline = self.sim.track.centerline
        if centerline is None:
            raise ValueError(
                f"Track '{map_name}' has no centerline; progress reward and "
                f"random starts need <name>_centerline.csv next to the map."
            )
        self.progress = CenterlineProgress(centerline.xs, centerline.ys)

        # [binned LiDAR (n_bins) | speed / v_max | prev steer | prev speed cmd]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(n_bins + 3,), dtype=np.float32
        )
        # [steering, speed], both normalized to [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self._prev_action = np.zeros(2, dtype=np.float32)
        self._steps = 0
        self._total_progress = 0.0
        self._lap_start_time = 0.0
        self._lap_times: list[float] = []

    # ------------------------------------------------------------------ helpers

    def action_to_command(self, action: np.ndarray) -> tuple[float, float]:
        """Normalized action -> (steering angle rad, target speed m/s)."""
        a = np.clip(action, -1.0, 1.0)
        steer = float(a[0]) * STEER_MAX
        speed = self.v_min + (float(a[1]) + 1.0) / 2.0 * (self.v_max - self.v_min)
        return steer, speed

    def _bin_scan(self, scan: np.ndarray) -> np.ndarray:
        scan = np.nan_to_num(scan, nan=self.max_range, posinf=self.max_range)
        scan = np.clip(scan, 0.0, self.max_range)
        # min per bin: a thin obstacle anywhere in the bin still shows up
        bins = np.array([b.min() for b in np.array_split(scan, self.n_bins)])
        return bins / self.max_range

    def _make_obs(self, ego: dict) -> np.ndarray:
        speed = float(ego["linear_vel_x"]) / self.v_max
        obs = np.concatenate(
            [self._bin_scan(ego["scan"]), [speed], self._prev_action]
        ).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    # ------------------------------------------------------------- gym methods

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        # f1tenth_gym samples start poses with the global numpy RNG.
        obs, _ = self.sim.reset(seed=None if seed is None else int(seed), options=options)
        ego = obs["agent_0"]
        self.progress.reset(float(ego["pose_x"]), float(ego["pose_y"]))
        self._prev_action[:] = 0.0
        self._steps = 0
        self._total_progress = 0.0
        self._lap_start_time = self.sim.current_time
        self._lap_times = []
        return self._make_obs(ego), self._info(ego, collision=False)

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steer, speed = self.action_to_command(action)
        cmd = np.array([[steer, speed]], dtype=np.float64)

        collision = False
        for _ in range(self.frame_skip):
            obs, _, _, _, _ = self.sim.step(cmd)
            if self.render_mode in ("human", "human_fast"):
                self.sim.render()  # every physics step, so motion is smooth
            if obs["agent_0"]["collision"]:
                collision = True
                break
        ego = obs["agent_0"]
        self._steps += 1

        ds = self.progress.update(float(ego["pose_x"]), float(ego["pose_y"]))
        laps_before = int(self._total_progress // self.progress.length)
        self._total_progress += ds
        if int(self._total_progress // self.progress.length) > laps_before:
            self._lap_times.append(self.sim.current_time - self._lap_start_time)
            self._lap_start_time = self.sim.current_time

        reward = self.progress_weight * ds
        reward -= self.steer_change_penalty * abs(float(action[0] - self._prev_action[0]))
        if collision:
            reward -= self.collision_penalty
        self._prev_action = action

        terminated = collision
        truncated = (
            len(self._lap_times) >= self.max_laps or self._steps >= self.max_steps
        )
        return self._make_obs(ego), float(reward), terminated, truncated, self._info(
            ego, collision
        )

    def _info(self, ego: dict, collision: bool) -> dict:
        return {
            "pose_x": float(ego["pose_x"]),
            "pose_y": float(ego["pose_y"]),
            "speed": float(ego["linear_vel_x"]),
            "collision": bool(collision),
            "laps": len(self._lap_times),
            "lap_times": list(self._lap_times),
            "progress_m": self._total_progress,
            "sim_time": float(self.sim.current_time),
        }

    def render(self):
        if self.render_mode is not None:
            return self.sim.render()
        return None

    def close(self):
        self.sim.close()
