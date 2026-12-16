"""Lap on the raceline with pure pursuit. Hand off to the Stage 4 passer when LiDAR sees a car or an unknown obstacle.

The passer is AUnknownZ's HybridCorridorStage4. It only receives the ego car's
own scan, pose, and speed. Simulator truth is not given to either controller.
"""
import numpy as np

from hybrid_corridor_stage4 import HybridCorridorStage4
from maneuver_core import delta_s
from track_geometry import PathTracker


class RacelineHandoff:
    """Pure pursuit until a tracked object is ahead, then the passing model, then back."""

    def __init__(self, track, angles, **kwargs):
        self.passer = HybridCorridorStage4(track, angles, **kwargs)
        self.pursuit = PathTracker(self.passer.planner.track)
        self.sensor = self.passer.sensor
        self.planner = self.passer.planner
        self.vmax = self.passer.vmax
        self.model_path = self.passer.model_path
        self.model_sha256 = self.passer.model_sha256
        self.value_model_path = self.passer.value_model_path
        self.value_model_sha256 = self.passer.value_model_sha256
        self.network_times = self.passer.network_times
        self.control_times = self.passer.control_times
        self.mode = "raceline"
        self.action = "RACELINE"
        self.telemetry = self._raceline_telemetry(None, None, 0., 0.)
        self._last_rel = None
        self._clear_time = 0.
        self._pursuit_used = False
        self.switches = 0

    @property
    def steering(self):
        return self.passer.steering

    @steering.setter
    def steering(self, value):
        self.passer.steering = float(value)

    @property
    def command_speed(self):
        return self.passer.command_speed

    @command_speed.setter
    def command_speed(self, value):
        self.passer.command_speed = float(value)

    def plan(self, obs, dt=.01):
        if self.mode == "raceline":
            target = self.sensor.update(obs, dt=dt)
            rel = self._relative(obs, target)
            if self._should_pass(target, rel):
                self._engage(obs)
                return self._pass(obs, dt, already=target)
            vmax = self.vmax
            if target is not None and rel is not None and rel > 0:
                vmax = min(vmax, max(float(target.speed) + 0.35, 0.8))
            steer, speed = self.pursuit.control(obs, vmax=vmax, dt=dt)
            self._pursuit_used = True
            self.steering, self.command_speed = steer, speed
            self.action = "RACELINE"
            self.telemetry = self._raceline_telemetry(target, rel, steer, speed)
            self._caption()
            return steer, speed
        return self._pass(obs, dt, already=None)

    def _should_pass(self, target, rel):
        if target is None or rel is None:
            return False
        # Walls are removed before tracking. Stay on the raceline until the object
        # is close enough that the passing model is in the situation it was tested for.
        return target.confidence >= 0.45 and -0.5 < rel < 3.5

    def _engage(self, obs):
        self.mode = "pass"
        self.switches += 1
        self._clear_time = 0.
        if self._pursuit_used:
            self.passer.steering = float(self.pursuit.last_steer)
        self.passer.command_speed = max(self.passer.command_speed, float(obs["linear_vel_x"]))
        target = self.sensor.target
        rel = self._relative(obs, target)
        confidence = None if target is None else round(float(target.confidence), 2)
        print(f"HANDOFF raceline -> pass  (switch {self.switches})  ahead={None if rel is None else round(rel, 2)}m  confidence={confidence}  speed={float(obs['linear_vel_x']):.2f}", flush=True)

    def _pass(self, obs, dt, already):
        if already is not None:
            real = self.sensor.update

            def once(obs, dt=.01, _real=real, _target=already):
                self.sensor.update = _real
                return _target

            self.sensor.update = once
        steer, speed = self.passer.plan(obs, dt=dt)
        self.steering, self.command_speed = steer, speed
        target = self.sensor.target
        rel = self._relative(obs, target)
        if rel is not None:
            self._last_rel = rel
        # Back to the raceline only after the other object is behind us.
        clear = (rel is not None and rel < -1.0) or (
            target is None and self._last_rel is not None and self._last_rel < -0.4 and self.passer.pass_target_was_ahead
        )
        self._clear_time = self._clear_time + dt if clear else 0.
        if self._clear_time >= 0.35:
            self.mode = "raceline"
            self._clear_time = 0.
            self.passer.commit = None
            self.pursuit.last_steer = float(self.passer.steering)
            print("HANDOFF pass -> raceline", flush=True)
        te = dict(getattr(self.passer, "telemetry", {}))
        te["mode"] = self.mode
        self.action = "RACELINE" if self.mode == "raceline" else getattr(self.passer, "action", "PASS")
        te["action"] = self.action
        te.setdefault("safety_mask_override", 0)
        te.setdefault("commitment_override", 0)
        te.setdefault("probabilities", [0., 0., 1., 0.])
        te.setdefault("target", None)
        self.telemetry = te
        self._caption()
        return steer, speed

    def _raceline_telemetry(self, target, rel, steer, speed):
        return {
            "action": "RACELINE",
            "mode": "raceline",
            "features": np.zeros(1, np.float32),
            "probabilities": [0., 0., 1., 0.],
            "safety_mask_override": 0,
            "commitment_override": 0,
            "target": None if rel is None else {"distance": rel, "d": float(target.d), "speed": float(target.speed),
                                                "width": float(target.width), "confidence": float(target.confidence)},
            "planned_speed": speed,
            "lidar_speed_cap": speed,
            "padding_recovery_certified": False,
            "padding_released_beams": 0,
            "pass_completion_recovery_eligible": False,
            "command": [steer, speed],
        }

    def _relative(self, obs, target):
        if target is None:
            return None
        geometry = self.passer.planner.track
        s, _ = geometry.project(float(obs["pose_x"]), float(obs["pose_y"]))
        return float(delta_s(s, target.s, geometry.length))

    def _caption(self):
        try:
            import pygame
            if pygame.display.get_init():
                label = "PURE PURSUIT" if self.mode == "raceline" else "PASSING MODEL"
                pygame.display.set_caption(f"RoboRacer  |  {label}")
        except Exception:
            pass
