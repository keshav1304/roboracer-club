"""Checks the gym against AutoDRIVE. Run from rl-racer/gym/env:  python test_v2.py   (about 1 minute)

If you change vehicle.py and this fails, the env no longer matches what we measured in AutoDRIVE.
"""
import ast
import math
import os
import sys

import numpy as np

import calibrate as K
import contract as C
import vehicle as V
from race_env_v2 import make_env
from validate_v2 import drive


HERE = os.path.dirname(os.path.abspath(__file__))


def close(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f'  {"ok " if ok else "BAD"} {name}: {got:.3f} (AutoDRIVE {want}, tolerance {tol})')
    return ok


def deploy_node(policy):
    """preprocess_scan and ScanMemory as the deploy node defines them, without starting ROS."""
    tree = ast.parse(open(os.path.join(HERE, '..', 'deploy', 'rl_deploy_node_v2.py')).read())
    keep = [n for n in tree.body if getattr(n, 'name', '') in ('preprocess_scan', 'ScanMemory')]
    ns = {'np': np, 'math': math, 'P': policy, 'POOL': str(policy['scan_pool']),
          'MEMORY': [int(k) for k in policy.get('memory_offsets', ())]}
    exec(compile(ast.Module(keep, []), 'deploy node', 'exec'), ns)
    return ns


def check_deploy_actor():
    """The deploy node's actor gives the same actions as contract.actor_numpy, for the conv policies run25_gpu, run21b and run18 (the plain MLP
    policies were removed 2026-12-31; on main up to 4329338)."""
    tree = ast.parse(open(os.path.join(HERE, '..', 'deploy', 'rl_deploy_node_v2.py')).read())
    keep = [n for n in tree.body if getattr(n, 'name', '') == 'actor'
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'CONVS')]
    rng, names = np.random.default_rng(0), []
    for name in ('rl_policy_run25_gpu.npz', 'rl_policy_run21b_ema.npz', 'rl_policy_run18_s0.npz'):
        path = os.path.join(HERE, '..', 'policies', name)
        if not os.path.exists(path):
            continue
        p = dict(np.load(path))
        ns = {'np': np, 'P': p}
        exec(compile(ast.Module(keep, []), 'deploy node', 'exec'), ns)
        ref = C.actor_numpy(p)
        for _ in range(50):
            o = rng.uniform(-1, 1, C.obs_dim(**C.obs_spec(p))).astype(np.float32)
            assert np.abs(ns['actor'](o) - ref(o)).max() < 1e-5, name
        names.append(name)
    return names


def check_memory():
    spec = dict(scan_pool='meanmin', memory=C.MEMORY_OFFSETS)
    env = make_env(tracks=['icra'], randomize=False, random_start=False, seed=3, model=V.MODEL_TWIN, timing=False, **spec)
    node = deploy_node(C.metadata(**spec))
    past_dep, seen = node['ScanMemory'](), []
    real_update = env.memory.update

    def spy(scan, *pose):
        seen.append((scan, pose))
        return real_update(scan, *pose)
    env.memory.update = spy
    obs, _ = env.reset()
    n_now = C.obs_dim('meanmin')
    assert obs.shape == (C.obs_dim(**spec),)
    beam = (np.arange(C.MEMORY_BINS) + 0.5) / C.MEMORY_BINS * C.FOV - C.FOV / 2
    for step in range(150):
        assert env.observation_space.contains(obs)
        scan, pose = seen[-1]
        sent = np.concatenate([node['preprocess_scan'](scan), obs[n_now - 6:n_now], past_dep.update(scan, *pose)])
        assert np.array_equal(obs, sent), f'the deploy node differs at step {step}'
        for j, k in enumerate(C.MEMORY_OFFSETS):
            part = obs[n_now + j * (C.MEMORY_BINS + 3):][:C.MEMORY_BINS + 3]
            old_scan, (px, py, pyaw, _) = seen[max(0, len(seen) - 1 - k)]
            assert np.allclose(part[:C.MEMORY_BINS], C.preprocess_scan_min(old_scan).reshape(-1, 2).min(1))
            x, y, yaw, _ = pose                          # put the car back where the memory says it was
            fx, fy, turn = part[-3] * C.MEMORY_DIST_NORM, part[-2] * C.MEMORY_DIST_NORM, part[-1] * math.pi
            back = (x + math.cos(yaw) * fx - math.sin(yaw) * fy, y + math.sin(yaw) * fx + math.cos(yaw) * fy)
            assert np.allclose(back, (px, py), atol=1e-4) and abs(math.sin(yaw + turn - pyaw)) < 1e-4
        obs, _, term, trunc, _ = env.step(env.expert_action(0.8))
        assert not (term or trunc)
    assert env.progress > 10.0
    assert len(env.memory.past) == max(C.MEMORY_OFFSETS) + 1
    x, y, yaw, v = seen[-1][1]
    env.memory.update(seen[-1][0], x + 1.6, y, yaw, 0.0)  # what AutoDRIVE does after a wall hit
    assert len(env.memory.past) == 1
    obs, _ = env.reset()
    assert len(env.memory.past) == 1 and np.all(obs[-3:] == 0.0)


def main():
    ok = []
    tw = V.MODEL_TWIN
    print('longitudinal (twin)')
    ok.append(close('settled speed per unit throttle', K.settle_speed(tw, 0.2) / 0.2, 24.6, 0.4))
    ok.append(close('ramp from rest, throttle 0.20', K.ramp(tw, 0.20), 4.7, 0.3))
    t, d = K.decel(tw, 8.0, 4.0, 0.0)
    # 2026-12-06: 111 controlled AutoDRIVE tests in 6 builds give 5.46 + 0.249 v m/s^2 -> 6.94 mean, 3.43 m (was 5.7, 4.2)
    ok.append(close('throttle 0 (brakes), 8 -> 4 m/s mean decel', 4 / t, 6.94, 0.3))
    ok.append(close('throttle 0, 8 -> 4 m/s distance', d, 3.43, 0.3))
    print('lateral (twin)')
    ok.append(close('yaw rate / kinematic at 4 deg', K.steady_turn(tw, 4.0, 0.16)[3], 1.0, 0.03))   # refit 2026-11-01
    held16, slide16, axle16 = K.grip_limit(tw, 16)
    ok.append(close('sliding lateral accel', slide16, 4.9, 0.8))
    ok.append(axle16 == 'front')
    print(f'  {"ok " if axle16 == "front" else "BAD"} slides at the front (every AutoDRIVE slide was)')
    print('steering (twin, VehicleController.Steer)')
    un, gr = K.steering_response(tw)
    ok.append(close('unwind 15 -> 3 deg incl. 30 ms delay (s)', un, 0.031, 0.005))
    ok.append(close('grow 3 -> 15 deg incl. 30 ms delay (s)', gr, 0.091, 0.008))
    print('closed loop on ICRA, nominal (validate_v2.py)')
    want = {1.10: (False, 13.21), 1.15: (False, 12.67), 1.20: (True, None)}
    for scale, (crash, lap) in want.items():
        info, _ = drive(tw, scale, laps=3)
        good = info['crash'] == crash
        if lap and not crash:
            good = good and abs(np.mean(info['lap_times'][1:]) - lap) < 0.15
        print(f'  {"ok " if good else "BAD"} pure pursuit x{scale:.2f}: crash {info["crash"]}, laps {info["lap_times"]}')
        ok.append(good)
    print('contract')
    for v in (1.0, 4.0, 7.0):
        for a in ((0.3, 0.2), (-1.0, -1.0), (0.9, 0.95)):
            s, t = C.action_to_commands(a, v)
            back = C.commands_to_action(s, t, v)
            assert abs(back[0] - a[0]) < 1e-6 and (t == 0.0 or abs(back[1] - a[1]) < 1e-6)
    assert C.action_to_commands((0, -0.95), 3.0)[1] == 0.0 and C.action_to_commands((0, -0.85), 3.0)[1] > 0.0
    w7 = math.degrees(C.envelope(7.0))
    assert 2.0 < w7 < 6.0, w7
    print(f'  ok action mapping round trip, brake zone, envelope at 7 m/s {w7:.1f} deg')
    env = make_env(tracks=['practice'], seed=1)
    obs, _ = env.reset()
    assert obs.shape == (C.OBS_DIM,) and env.observation_space.contains(obs)
    for _ in range(20):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs), obs
        if term or trunc:
            break
    print('  ok env reset / step / observation space')
    check_memory()
    print('  ok memory: old walls line up with new ones, a reset or jump clears it, the deploy node builds the same')
    print('  ok deploy node actor matches contract.actor_numpy:', ', '.join(check_deploy_actor()))
    n_bad = ok.count(False)
    print('all checks passed' if n_bad == 0 else f'{n_bad} checks FAILED')
    sys.exit(1 if n_bad else 0)


if __name__ == '__main__':
    main()
