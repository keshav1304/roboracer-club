"""Compare the two cars in two modes.

Free run keeps both cars racing lap after lap. Test clips are the short
published passes and reset when a pass is scored. Press F in the window to
switch. The camera stays on the purple car, which runs AUnknownZ's passing
decision model. The red car only follows the raceline with pure pursuit.
Close the window to stop.
"""
import argparse
import json
import time
from pathlib import Path
import sys

import run_experiment as experiment
from benchmark import offline_only
from hybrid_corridor_stage4 import HybridCorridorStage4
from track_geometry import TrackGeometry
from world import make_env


LATEST = {"driver": None, "scene": "", "race": {"mode": "free", "laps": 0, "passes": 0}}
ACTIONS = ("LEFT", "RIGHT", "WAIT", "PROBE")
MODE = {"name": "free", "switch": False, "quit": False}
SPEEDS = {"purple": 4.0, "red": 3.2}
SPEED_MIN, SPEED_MAX = 1.5, 7.0
SLIDERS = []
ACTIVE_SCENARIO = None


class ModeSwitch(Exception):
    """The window asked to change between free run and test clips."""


class StopDemo(Exception):
    """The Gym window was closed."""


class FocusedDecisionModel:
    """Stage 4 passer. The window reads this object's last decision."""

    def __init__(self, track, angles, **kwargs):
        self.inner = HybridCorridorStage4(track, angles, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name == "inner":
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    @property
    def action(self):
        return f"DECISION {self.inner.action}"

    def plan(self, obs, dt=.01):
        vmax = float(SPEEDS["purple"])
        self.inner.vmax = vmax
        planner = getattr(self.inner, "planner", None)
        if planner is not None:
            planner.vmax = vmax
        command = self.inner.plan(obs, dt=dt)
        LATEST["driver"] = self.inner
        return command


def _speed(env, index):
    try:
        return float(env.unwrapped.sim.agents[index].state[3])
    except Exception:
        return None


def _hold(key, value, delay=0.25):
    """Keep the last shown value until a new one has lasted long enough to trust."""
    now = time.monotonic()
    slot = LATEST.setdefault("hold", {}).setdefault(key, {"value": value, "pending": value, "since": now})
    if value != slot["pending"]:
        slot["pending"] = value
        slot["since"] = now
    elif now - slot["since"] >= delay:
        slot["value"] = value
    return slot["value"]


def _approach(key, value, seconds=0.22):
    now = time.monotonic()
    slot = LATEST.setdefault("smooth", {}).setdefault(key, {"value": float(value), "t": now})
    dt = min(0.1, max(0.0, now - slot["t"]))
    weight = 1.0 if seconds <= 0 else min(1.0, dt / seconds)
    slot["value"] += (float(value) - slot["value"]) * weight
    slot["t"] = now
    return slot["value"]


def _fonts():
    import pygame
    cached = LATEST.get("fonts")
    if cached is None:
        cached = (
            pygame.font.SysFont("segoeui", 15),
            pygame.font.SysFont("segoeui", 13),
            pygame.font.SysFont("segoeui", 16, bold=True),
        )
        LATEST["fonts"] = cached
    return cached


def _slider(panel, small, y, key, color, label):
    import pygame
    lo, hi = SPEED_MIN, SPEED_MAX
    value = min(hi, max(lo, float(SPEEDS[key])))
    SPEEDS[key] = value
    span = hi - lo
    portion = 0.0 if span <= 0 else (value - lo) / span
    panel.blit(small.render(f"{label}  {value:.1f} m/s", True, color), (12, y))
    track = pygame.Rect(12, y + 16, 290, 8)
    pygame.draw.rect(panel, (42, 46, 58), track, border_radius=3)
    pygame.draw.rect(panel, color, (track.x, track.y, max(6, int(track.w * portion)), track.h), border_radius=3)
    pygame.draw.circle(panel, (255, 255, 255), (track.x + int(track.w * portion), track.centery), 6)
    SLIDERS.append({
        "key": key,
        "rect": pygame.Rect(track.x + 8, y + 28, track.w, 26),
        "min": lo,
        "max": hi,
    })
    return y + 32


def _slider_at(pos):
    for slider in SLIDERS:
        if slider["rect"].collidepoint(pos):
            return slider
    return None


def _set_slider(slider, x):
    rect = slider["rect"]
    portion = min(1.0, max(0.0, (x - rect.x) / max(1, rect.w)))
    SPEEDS[slider["key"]] = round(slider["min"] + portion * (slider["max"] - slider["min"]), 1)


def _draw_hud(canvas, env):
    import pygame
    SLIDERS.clear()
    driver = LATEST.get("driver")
    telemetry = getattr(driver, "telemetry", None) or {}
    height = canvas.get_height()
    panel = pygame.Surface((324, height - 56), pygame.SRCALPHA)
    panel.fill((14, 16, 24, 214))
    font, small, bold = _fonts()

    def line(text, y, color=(232, 234, 240), face=font):
        panel.blit(face.render(text, True, color), (12, y))
        return y + face.get_linesize() + 2

    y = 10
    y = line("PURPLE  decision model", y, (186, 140, 214), bold)
    chosen = _hold("action", getattr(driver, "action", "—") if driver is not None else "—")
    raw = _hold("raw", telemetry.get("raw_action") or "—")
    y = line(f"driving  {chosen}", y, (255, 255, 255), bold)
    if raw != chosen:
        y = line(f"network wanted  {raw}", y, (255, 196, 120), small)
    else:
        y = line("network agrees", y, (140, 146, 160), small)
    commit = getattr(driver, "commit", None) if driver is not None else None
    holding = _hold("commit", commit[0] if commit else "")
    y = line(f"holding  {holding}" if holding else "holding  none", y, (186, 140, 214), small)

    candidates = {item.get("action"): item for item in telemetry.get("candidates") or []}
    probabilities = list(telemetry.get("probabilities") or [])
    success = telemetry.get("action_success_probabilities") or []
    y += 4
    muted = (160, 166, 180)
    panel.blit(small.render("option", True, muted), (12, y))
    panel.blit(small.render("chance", True, muted), (148, y))
    panel.blit(small.render("likely", True, muted), (196, y))
    panel.blit(small.render("status", True, muted), (240, y))
    y += small.get_linesize() + 3
    for i, name in enumerate(ACTIONS):
        chance = _approach(f"p{i}", probabilities[i] if i < len(probabilities) else 0.)
        item = candidates.get(name) or {}
        allowed = _hold(f"open{i}", "open" if item.get("feasible") else "blocked") == "open"
        likely = _approach(f"s{i}", success[i] if i < len(success) and success[i] is not None else 0.)
        bar_x, bar_w = 68, 74
        pygame.draw.rect(panel, (42, 46, 58), (bar_x, y + 5, bar_w, 8), border_radius=2)
        pygame.draw.rect(panel, (152, 120, 196) if name == chosen else (120, 168, 214),
                         (bar_x, y + 5, int(bar_w * max(0., min(1., chance))), 8), border_radius=2)
        outcome = f"{likely * 100:3.0f}%" if i < len(success) and success[i] is not None else " —"
        state = "open" if allowed else "blocked"
        color = (232, 234, 240) if name == chosen else (176, 182, 196)
        panel.blit(small.render(name, True, color), (12, y))
        panel.blit(small.render(f"{chance * 100:3.0f}%", True, color), (148, y))
        panel.blit(small.render(outcome, True, (150, 196, 150) if allowed else (150, 150, 158)), (196, y))
        panel.blit(small.render(state, True, (126, 196, 146) if allowed else (196, 130, 130)), (240, y))
        y += 18

    y += 8
    target = telemetry.get("target")
    y = line("SEEN BY LIDAR", y, (160, 166, 180), small)
    if not target:
        y = line("no car or obstacle", y)
        y = line(" ", y, face=small)
        y = line(" ", y, face=small)
    else:
        distance = _approach("distance", float(target.get("distance", 0.)))
        where = f"{abs(distance):.2f} m ahead" if distance >= 0 else f"{abs(distance):.2f} m behind"
        y = line(where, y)
        y = line(f"confidence {_approach('confidence', float(target.get('confidence', 0.))):.2f}    width {_approach('width', float(target.get('width', 0.))):.2f} m", y, (210, 214, 224), small)
        y = line(f"their speed {_approach('target_speed', float(target.get('speed', 0.))):.2f} m/s", y, (210, 214, 224), small)
    interaction = telemetry.get("interaction") or {}
    phase = _hold("phase", str(interaction.get("encounter_phase") or interaction.get("mode") or ""))
    y = line(phase or "no encounter yet", y, (255, 206, 140), small)

    y += 8
    y = line("CARS", y, (160, 166, 180), small)
    purple = _speed(env, 0)
    red = _speed(env, 1)
    commands = LATEST.get("commands") or {}
    if purple is not None:
        throttle = commands.get("purple")
        extra = f"   throttle {_approach('purple_thr', throttle) * 100:3.0f}%" if throttle is not None else ""
        y = line(f"purple  {_approach('purple_speed', purple):.2f} m/s{extra}", y, (186, 140, 214))
    if red is not None:
        throttle = commands.get("red")
        extra = f"   throttle {_approach('red_thr', throttle) * 100:3.0f}%" if throttle is not None else ""
        y = line(f"red     {_approach('red_speed', red):.2f} m/s{extra}", y, (228, 96, 98))
    y += 6
    y = line("TOP SPEED", y, (160, 166, 180), small)
    y = _slider(panel, small, y, "purple", (186, 140, 214), "purple")
    y = _slider(panel, small, y, "red", (228, 96, 98), "red")
    y = line("drag a slider", y, (140, 146, 160), small)
    race = LATEST.get("race") or {}
    mode = race.get("mode") or MODE["name"]
    y += 8
    if mode == "free":
        y = line("FREE RUN", y, (140, 186, 214), small)
        y = line(f"laps {int(race.get('laps') or 0)}     passes {int(race.get('passes') or 0)}", y, (210, 214, 224), small)
    else:
        y = line("TEST CLIPS", y, (140, 186, 214), small)
        y = line((LATEST.get("scene") or "").replace("-response", ""), y, (210, 214, 224), small)
    y = line("press F to switch modes", y, (140, 146, 160), small)
    canvas.blit(panel.subsurface((0, 0, panel.get_width(), min(panel.get_height(), y + 14))), (8, 28))


def attach_hud(env):
    renderer = getattr(env.unwrapped, "renderer", None)
    window = None if renderer is None else getattr(renderer, "window", None)
    if window is None or getattr(renderer, "_hud_attached", False):
        return
    import pygame
    original = renderer.render
    original_update = pygame.display.update

    def render():
        poll_keys()
        # A contact paints a car red and the renderer never puts the original
        # color back, so the purple car stays red after the first touch.
        cars = getattr(renderer, "cars", None)
        palette = getattr(renderer, "car_colors", None)
        if cars and palette:
            for index, car in enumerate(cars):
                car.color = tuple(palette[index % len(palette)])
        # The gym draws the track and then shows it. Hold that show until the
        # panel is on the same frame, otherwise the panel blinks every tick.
        pygame.display.update = lambda *args, **kwargs: None
        try:
            frame = original()
        finally:
            pygame.display.update = original_update
        _draw_hud(renderer.canvas, env)
        if pygame.mouse.get_pressed()[0]:
            hit = _slider_at(pygame.mouse.get_pos())
            if hit is not None:
                _set_slider(hit, pygame.mouse.get_pos()[0])
                _draw_hud(renderer.canvas, env)
        if ACTIVE_SCENARIO is not None:
            ACTIVE_SCENARIO.ego_speed = float(SPEEDS["purple"])
            ACTIVE_SCENARIO.opponent_speed = float(SPEEDS["red"])
        window.blit(renderer.canvas, renderer.canvas.get_rect())
        action = LATEST.get("hold", {}).get("action", {}).get("value") or "…"
        mode = "Free run" if MODE["name"] == "free" else "Test clips"
        caption = f"{mode}   |   Purple {action}   |   Red pure pursuit"
        if pygame.display.get_caption()[0] != caption:
            pygame.display.set_caption(caption)
        original_update()
        return frame

    renderer.render = render
    renderer._hud_attached = True

ROOT = Path(__file__).resolve().parent


def scenes(experiment_dir: Path, count: int):
    chosen = []
    for path in experiment_dir.glob("*.json"):
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            continue
        job = data.get("job")
        if not job or job.get("policy") != "response" or job.get("mode") != "reactive":
            continue
        result = data.get("result") or {}
        if result.get("success") and result.get("collision") is None:
            chosen.append((result.get("passed_at") or 999., job["id"], job["scenario"]))
    if not chosen:
        raise RuntimeError(f"No successful reactive passes in {experiment_dir}")
    chosen.sort()
    return [(4, name, scenario) for _, name, scenario in chosen[:count]]


def poll_keys():
    import pygame
    if not pygame.display.get_init():
        return
    if pygame.event.get(pygame.QUIT):
        MODE["quit"] = True
        return
    kept = []
    for event in pygame.event.get(pygame.MOUSEBUTTONDOWN):
        hit = _slider_at(getattr(event, "pos", (0, 0))) if event.button == 1 else None
        if hit is not None:
            _set_slider(hit, event.pos[0])
        else:
            kept.append(event)
    for event in pygame.event.get(pygame.KEYDOWN):
        if event.key == pygame.K_f and not MODE["switch"]:
            MODE["name"] = "test" if MODE["name"] == "free" else "free"
            MODE["switch"] = True
            LATEST["race"] = {"mode": MODE["name"], "laps": 0, "passes": 0}
            print(f"MODE -> {MODE['name']}", flush=True)
        else:
            kept.append(event)
    for event in kept:
        pygame.event.post(event)


def install_controls(env):
    import pygame
    original_get = pygame.event.get

    def get(*args, **kwargs):
        events = original_get(*args, **kwargs)
        for event in events:
            if getattr(event, "type", None) == pygame.QUIT:
                MODE["quit"] = True
        return events

    pygame.event.get = get
    original_step = env.step

    def step(action, *args, **kwargs):
        if MODE["quit"]:
            raise StopDemo()
        if MODE["switch"]:
            raise ModeSwitch()
        return original_step(action, *args, **kwargs)

    env.step = step


def _quicken(driver, vmax, acceleration, braking):
    """Let the passer use a higher, corner-aware speed instead of the 2.4 m/s test cap."""
    model = driver.inner
    model.vmax = vmax
    planner = model.planner
    planner.vmax = vmax
    for tracker in (planner.tracker,):
        tracker.acceleration = acceleration
        tracker.braking = braking


def race_free(env, geometry, raw_scenario, render, playback=2.0):
    """Keep racing until the window closes, F is pressed, or both cars stop."""
    import numpy as np
    from bootstrap import DT
    from world import reset_scenario, restore_base_map
    from track_geometry import PathTracker
    scenario = experiment.Scenario(**raw_scenario)
    control_dt = 0.05
    decision_ticks = round(control_dt / DT)
    restore_base_map(env)
    sim = env.unwrapped
    for agent, seed in zip(sim.sim.agents, (int(scenario.seed), int(scenario.seed) + 1)):
        agent.seed = seed
    setup = min(scenario.ego_speed, scenario.opponent_speed)
    warmup_ticks = round(scenario.warmup_seconds / DT) if scenario.warmup_seconds else 0
    if scenario.stage == 3 and warmup_ticks:
        setup = experiment.stage3_setup_speed(geometry, [scenario.s, scenario.s + scenario.gap], setup)
    obs, _ = reset_scenario(env, geometry, scenario.s, scenario.gap, scenario.opponent_speed,
                            ego_speed=setup, lateral=scenario.lateral, blocked=False)
    warm = []
    trackers = [PathTracker(geometry), PathTracker(geometry)]
    commands = [(0.0, setup), (0.0, setup)]
    for warm_tick in range(warmup_ticks):
        if warm_tick % decision_ticks == 0:
            warm.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs["agent_0"].items()})
            commands = [trackers[i].control(obs[f"agent_{i}"], vmax=setup, dt=control_dt) for i in (0, 1)]
        obs, *_ = env.step(np.asarray(commands, float))
        if render:
            env.render()
    purple_vmax, red_vmax = 4.0, 3.2
    acceleration, braking = 3.5, 5.0
    driver = FocusedDecisionModel(geometry, sim.sim.agents[0].scan_angles, vmax=purple_vmax)
    _quicken(driver, purple_vmax, acceleration, braking)
    driver.command_speed = max(0.0, float(obs["agent_0"]["linear_vel_x"]))
    driver.steering = float(sim.sim.agents[0].state[2])
    for sample in warm:
        driver.sensor.update(sample, dt=control_dt)
    opponent = PathTracker(geometry, lateral_acceleration=2.0, acceleration=acceleration, braking=braking)
    opponent.last_steer = float(sim.sim.agents[1].state[2])
    length = float(geometry.length)
    positions = [float(geometry.project(float(obs[f"agent_{i}"]["pose_x"]), float(obs[f"agent_{i}"]["pose_y"]))[0]) for i in (0, 1)]
    progress = [0.0, 0.0]
    # Red's starting lead along the racing direction. The short way around the
    # loop flips once the cars are half a lap apart, which was scoring fake passes.
    red_lead0 = (positions[1] - positions[0]) % length
    passes = 0
    pass_line = 1.0
    stopped = 0.0
    action = (0.0, float(obs["agent_0"]["linear_vel_x"]))
    other = (0.0, float(obs["agent_1"]["linear_vel_x"]))
    LATEST["scene"] = "free run"
    LATEST["race"] = {"mode": "free", "laps": 0, "passes": 0}
    print(f"FREE RUN  purple vmax {purple_vmax:.0f} m/s  red vmax {red_vmax:.0f} m/s  playback {playback:.0f}x  press F for test clips", flush=True)
    tick = 0
    stride = max(1, int(round(playback)))
    while True:
        if tick % decision_ticks == 0:
            steer, speed = driver.plan(obs["agent_0"], dt=control_dt)
            planned = float(driver.telemetry.get("planned_speed") or speed)
            actual = max(0.0, float(obs["agent_0"]["linear_vel_x"]))
            purple_cap = float(SPEEDS["purple"])
            red_cap = float(SPEEDS["red"])
            speed = min(purple_cap, planned, actual + acceleration * control_dt)
            speed = max(speed, actual - braking * control_dt)
            driver.command_speed = speed
            action = (steer, speed)
            other = opponent.control(obs["agent_1"], vmax=red_cap, dt=control_dt)
            LATEST["commands"] = {"purple": speed / purple_cap, "red": float(other[1]) / red_cap}
        obs, *_ = env.step(np.asarray([action, other], float))
        if render and tick % stride == 0:
            env.render()
        current = [float(geometry.project(float(obs[f"agent_{i}"]["pose_x"]), float(obs[f"agent_{i}"]["pose_y"]))[0]) for i in (0, 1)]
        for i in range(2):
            delta = float(experiment.delta_s(positions[i], current[i], length))
            if abs(delta) < 2.0:
                progress[i] += delta
        positions = current
        laps = max(0, int(progress[0] // length)) if length else 0
        ahead = (progress[0] - progress[1]) - red_lead0
        if ahead > pass_line:
            passes += 1
            pass_line += length
            print(f"PASS {passes}  lap {laps}  ahead {ahead:.1f} m", flush=True)
        elif ahead < -1.0:
            pass_line = 1.0
        LATEST["race"] = {"mode": "free", "laps": laps, "passes": passes}
        if obs["agent_0"].get("collision") or obs["agent_1"].get("collision"):
            print("contact, putting both cars back on the line", flush=True)
            return "contact"
        moving = abs(float(obs["agent_0"]["linear_vel_x"])) + abs(float(obs["agent_1"]["linear_vel_x"]))
        stopped = stopped + DT if moving < 0.08 else 0.0
        if stopped > 3.0 and tick * DT > 2.0:
            print("both cars stopped, putting them back on the line", flush=True)
            return "contact"
        tick += 1


def race_tests(env, geometry, selected, once, render):
    global ACTIVE_SCENARIO
    results = []
    while not MODE["quit"]:
        for _stage, name, scenario in selected:
            experiment.MODELS[3] = FocusedDecisionModel
            LATEST["scene"] = name
            LATEST["driver"] = None
            LATEST["hold"] = {}
            LATEST["smooth"] = {}
            LATEST["race"] = {"mode": "test", "laps": 0, "passes": 0}
            LATEST["commands"] = {}
            print(f"TEST CLIP: {name}  purple=decision model  red=pure pursuit  press F for free run", flush=True)
            live = experiment.Scenario(**scenario)
            live.ego_speed = float(SPEEDS["purple"])
            live.opponent_speed = float(SPEEDS["red"])
            ACTIVE_SCENARIO = live
            try:
                result, *_ = experiment.episode(
                    live, env=env, geometry=geometry,
                    render=render, control_dt=.05)
            finally:
                ACTIVE_SCENARIO = None
            if MODE["quit"]:
                raise StopDemo()
            if MODE["switch"]:
                raise ModeSwitch()
            results.append({"scene": name, "result": result})
            print(f"{name}: {result['outcome']}; pass={result['passed_at']}; collision={result['collision']}", flush=True)
            if render:
                time.sleep(1.5)
        if once:
            return results
    raise StopDemo()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=2.0, help="Free-run playback multiplier")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--test", action="store_true", help="Start on the short test clips instead of free run")
    parser.add_argument("--demo-count", type=int, default=4)
    parser.add_argument("--scene", action="append", default=None, help="Run only these scene ids")
    parser.add_argument("--approach", action="store_true",
                        help="Start the first case farther back so pure pursuit is visible before the pass")
    parser.add_argument("--response-experiment", type=Path,
                        default=ROOT / "artifacts" / "hybrid_corridor_demo_20261114")
    args = parser.parse_args()
    selected = scenes(args.response_experiment, args.demo_count)
    if args.scene:
        wanted = set(args.scene)
        selected = [item for item in scenes(args.response_experiment, 8) if item[1] in wanted]
        if not selected:
            raise SystemExit(f"No matching scene in {sorted(wanted)}")
    if args.approach and selected:
        stage, name, scenario = selected[0]
        further = dict(scenario)
        further["gap"] = 6.0
        further["seconds"] = max(float(further.get("seconds", 40.0)), 40.0)
        selected = [(stage, f"{name}-from-6m", further), *selected]
    # The other car stays on the raceline. "line" is PathTracker, not the reactive opponent.
    selected = [(stage, name, {**scenario, "opponent": "line"}) for stage, name, scenario in selected]
    experiment.MODELS[3] = FocusedDecisionModel
    MODE["name"] = "test" if args.headless or args.test else "free"
    LATEST["race"] = {"mode": MODE["name"], "laps": 0, "passes": 0}
    with offline_only():
        env = make_env(render=not args.headless, seed=12701)
        install_controls(env)
        if not args.headless:
            attach_hud(env)
        geometry = TrackGeometry(env.unwrapped.track)
        results = []
        try:
            while not MODE["quit"]:
                MODE["switch"] = False
                try:
                    if MODE["name"] == "free":
                        if race_free(env, geometry, selected[0][2], not args.headless, playback=args.speed) == "quit":
                            break
                    else:
                        results = race_tests(env, geometry, selected, args.once, not args.headless)
                        break
                except ModeSwitch:
                    continue
        except (KeyboardInterrupt, StopDemo):
            pass
        finally:
            env.close()
    if args.headless and results:
        failed = [item for item in results if item["result"]["outcome"] != "pass" or item["result"]["collision"]]
        if failed:
            print(f"FAILED {len(failed)} of {len(results)}", flush=True)
            return 1
        print(f"OK {len(results)} pass(es)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
