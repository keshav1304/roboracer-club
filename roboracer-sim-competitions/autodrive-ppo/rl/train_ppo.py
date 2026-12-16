"""PPO training on one or more running AutoDRIVE simulators, one environment per port."""
from __future__ import annotations

import argparse
import datetime
import os
import signal
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from async_ppo import AsyncPPO
from autodrive_env import REWARD_PRESETS
from light_vec_env import LightSubprocVecEnv
from track import TRACKS_DIR

BASE_PORT = 4567
REWARD_TERMS = ('r_progress', 'r_lap', 'r_collision', 'r_stall', 'r_speed', 'r_race_line', 'r_steer_rate', 'r_decel',
                'r_lap_time', 'r_explore', 'r_time', 'r_new_distance', 'r_centerline', 'r_heading')
DEFAULT_ENT_COEF = {'lap_time': 0.001}  # entropy bonus per preset; others 0, as their models were trained


INFO_KEYWORDS = ('laps', 'collision', 'stalled', 'wrong_way', 'off_line', 'crashes')


class RaceLogCallback(BaseCallback):
    """Logs the reward terms and race results to TensorBoard."""

    def __init__(self):
        super().__init__()
        self.sums = {k: 0.0 for k in REWARD_TERMS}
        self.count = 0
        self.best_laps = 0
        self.ends = {'collision': 0, 'stalled': 0, 'wrong_way': 0, 'off_line': 0, 'rollout_end': 0, 'other': 0}
        self.ey_sum: dict[str, float] = {}    # per track: sum of |distance from the centre line| ...
        self.ey_n: dict[str, int] = {}        # ... and steps, for race/ey_abs_<track>
        self.ep_progress: dict[str, list[float]] = {}   # per track: progress of each finished episode
        self.lap_times: list[float] = []
        self.t_start = time.time()
        self.steps_at_start = None
        self.throttle_hi = None
        self.record_m = 0.0
        self.crashes: list[int] = []         # collisions per finished episode

    def _on_rollout_end(self) -> None:
        if self.count:
            for k, v in self.sums.items():
                self.logger.record(f'reward_terms/{k}', v / self.count)
            self.sums = {k: 0.0 for k in REWARD_TERMS}
            self.count = 0
        self.logger.record('race/best_laps_in_episode', self.best_laps)
        self.logger.record('race/record_distance_m', self.record_m)
        if self.throttle_hi is not None:
            self.logger.record('race/throttle_max', self.throttle_hi)
        total = sum(self.ends.values())
        if total:
            for k, v in self.ends.items():
                self.logger.record(f'race/episode_end_{k}', v / total)
            self.ends = {k: 0 for k in self.ends}
        for tr, n in self.ey_n.items():
            if n:
                self.logger.record(f'track_{tr}/ey_abs_m', self.ey_sum[tr] / n)
        self.ey_sum, self.ey_n = {}, {}
        for tr, v in self.ep_progress.items():
            if v:
                self.logger.record(f'track_{tr}/episode_progress_m', float(np.mean(v)))
                self.logger.record(f'track_{tr}/episode_progress_max_m', float(np.max(v)))
        self.ep_progress = {}
        if self.crashes:
            self.logger.record('race/crashes_per_episode', float(np.mean(self.crashes)))
            self.crashes = []
        if self.lap_times:
            self.logger.record('race/mean_lap_time_s', float(np.mean(self.lap_times)))
            self.logger.record('race/best_lap_time_s', float(np.min(self.lap_times)))
            self.lap_times = []
        self.logger.record('time/env_steps_per_s',
                           (self.num_timesteps - self.steps_at_start) / max(time.time() - self.t_start, 1e-6))

    def _on_step(self) -> bool:
        if self.steps_at_start is None:
            self.steps_at_start = self.num_timesteps - 1
            self.t_start = time.time()
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            if 'r_progress' in info:
                for k in REWARD_TERMS:
                    self.sums[k] += info[k]
                self.throttle_hi = info.get('throttle_hi', self.throttle_hi)
                self.record_m = max(self.record_m, info.get('record_progress_m', 0.0))
                self.count += 1
                tr = info.get('track')
                if tr and tr != 'none':
                    self.ey_sum[tr] = self.ey_sum.get(tr, 0.0) + abs(info.get('ey', 0.0))
                    self.ey_n[tr] = self.ey_n.get(tr, 0) + 1
            if done:
                end = info.get('end_reason') or next(
                    (k for k in ('collision', 'stalled', 'wrong_way', 'off_line') if info.get(k)), 'other')
                self.ends[end] = self.ends.get(end, 0) + 1
                if info.get('track'):
                    self.ep_progress.setdefault(info['track'], []).append(info.get('progress_m', 0.0))
                self.crashes.append(info.get('crashes', 0))
                self.best_laps = max(self.best_laps, info.get('laps', 0))
                self.lap_times.extend(info.get('lap_times', []))
            if info.get('sim_stalled'):
                print('warning: a simulator stopped responding; waiting for it to come back', flush=True)
        return True


class EntropyDecayCallback(BaseCallback):
    """Lowers the entropy bonus linearly from its start value to 0 over decay_steps of this run."""

    def __init__(self, start: float, decay_steps: int):
        super().__init__()
        self.start, self.decay_steps, self.steps0 = start, decay_steps, None

    def _on_step(self) -> bool:
        if self.steps0 is None:
            self.steps0 = self.num_timesteps
        if self.start and self.decay_steps:
            done = (self.num_timesteps - self.steps0) / self.decay_steps
            self.model.ent_coef = self.start * max(0.0, 1.0 - done)
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record('train/ent_coef_now', float(self.model.ent_coef))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-envs', type=int, default=1)
    ap.add_argument('--track', default='icra',
                    help='a folder in tracks/ with a centre line (icra, practice, cdc_tf_2025, ...) or none (no '
                         'centre line: progress is distance driven forward). A comma list gives each simulator '
                         'its own, in port order and repeating, e.g. cdc_tf_2025,cdc_tf_2025,none for a build mix')
    ap.add_argument('--total-steps', type=int, default=1_000_000)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--resume', default=None, help='path of a saved model .zip to continue from')
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--n-steps', type=int, default=2048, help='steps per simulator between updates')
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--n-epochs', type=int, default=10)
    ap.add_argument('--learning-rate', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.995,
                    help='discount: 0.995 looks about 10 s ahead, enough to see a lap (was 0.99, about 5 s)')
    ap.add_argument('--init-std', type=float, default=None,
                    help='action noise (std) at the start: default 0.5 for a new model; a resumed model keeps '
                         'its own unless this is given')
    ap.add_argument('--throttle-ramp-steps', type=int, default=3_000_000,
                    help='total steps over which the throttle range widens from 0..0.32 (the range older models '
                         'learned) to the full -1..+1; 0: full range from the start')
    ap.add_argument('--throttle-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='fixed throttle commands at action -1 and +1, instead of the full -1..+1 and the ramp. '
                         'A LO above 0 is a minimum speed: 0.2 keeps the car at about 5 m/s or more '
                         '(24.86 m/s per unit of throttle)')
    ap.add_argument('--race-line', default=None,
                    help='race line CSV (x_m, y_m): progress, laps and the line-following term use it')
    ap.add_argument('--reward', default=None, choices=sorted(REWARD_PRESETS),
                    help='reward weights preset (default: lap_time; basic is the reward ppo_20261107_182816 '
                         'was trained with)')
    ap.add_argument('--set-weight', action='append', default=[], metavar='NAME=VALUE',
                    help='change one weight of the preset, e.g. --set-weight explore=0.1 (can repeat)')
    ap.add_argument('--ent-coef', type=float, default=None,
                    help='entropy bonus: keeps the policy trying different actions (default 0.001 with the '
                         'lap_time preset, else 0)')
    ap.add_argument('--ent-decay-steps', type=int, default=5_000_000,
                    help='the entropy bonus falls linearly to 0 over this many steps of this run, so the '
                         'policy explores first and settles later (0: no decay)')
    ap.add_argument('--random-start', type=float, default=0.0,
                    help='chance that an episode starts at a random point on the track instead of the spawn '
                         '(default 0: off, because driving to the start point slows training to about '
                         '10 steps/s; track none cannot use it)')
    ap.add_argument('--stall-s', type=float, default=0.0,
                    help='end an episode, with the stall penalty, when the car gains less than --stall-m in '
                         'this many seconds (default 0: off)')
    ap.add_argument('--stall-m', type=float, default=1.0)
    ap.add_argument('--max-ey', type=float, default=0.0,
                    help='end an episode, with the collision penalty, when the car is further than this from the '
                         'centre line (default 0: off; only simulators with a centre line)')
    ap.add_argument('--wrong-way-m', type=float, default=0.0,
                    help='end an episode, with the collision penalty, when the car falls this far behind its '
                         'furthest point along the centre line (default 0: off; only simulators with a centre line)')
    ap.add_argument('--crash-continues', action='store_true',
                    help='a collision costs the collision penalty but does not end the episode; the simulator '
                         'puts the car back just before the crash and it drives on')
    ap.add_argument('--checkpoint-every', type=int, default=50_000, help='total steps between checkpoints')
    args = ap.parse_args()
    tracks_list = [t.strip() for t in args.track.split(',') if t.strip()]
    for t in tracks_list:
        if t != 'none' and not os.path.isfile(os.path.join(TRACKS_DIR, t, f'{t}_centerline.csv')):
            ap.error(f'track {t!r} has no centre line at tracks/{t}/{t}_centerline.csv')
    if args.race_line and len(set(tracks_list)) > 1:
        ap.error('a race line needs a single track')

    def on_sigterm(signum, frame):      # `docker stop` should save the model like Ctrl+C does
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_sigterm)

    if args.reward is None:
        args.reward = 'lap_time'
    if args.ent_coef is None:
        args.ent_coef = DEFAULT_ENT_COEF.get(args.reward, 0.0)
    weights = dict(REWARD_PRESETS[args.reward])
    for item in args.set_weight:
        name, _, value = item.partition('=')
        if name not in weights or not value:
            ap.error(f'--set-weight {item}: use NAME=VALUE with NAME one of {sorted(weights)}')
        weights[name] = float(value)
    if args.reward == 'race_line' and not args.race_line:
        ap.error('--reward race_line needs --race-line')
    print(f'reward preset {args.reward}: {weights}'
          + (f', race line {args.race_line}' if args.race_line else ''), flush=True)
    if args.throttle_range:
        print(f'gamma {args.gamma}, fixed throttle range {args.throttle_range[0]}..{args.throttle_range[1]}',
              flush=True)
    else:
        print(f'gamma {args.gamma}, throttle range widens to full over {args.throttle_ramp_steps:,} steps'
              if args.throttle_ramp_steps else f'gamma {args.gamma}, full throttle range', flush=True)
    print(f'entropy bonus {args.ent_coef}'
          + (f', falling to 0 over {args.ent_decay_steps:,} steps' if args.ent_coef and args.ent_decay_steps else ''),
          flush=True)
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print('CUDA is not available in this container; using the CPU', flush=True)
        device = 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        print(f'training on {torch.cuda.get_device_name(0)}', flush=True)

    run = args.run_name or datetime.datetime.now().strftime('ppo_%Y%m%d_%H%M%S')
    model_dir = os.path.join('models', run)
    os.makedirs(model_dir, exist_ok=True)

    tracks = [tracks_list[i % len(tracks_list)] for i in range(args.num_envs)]
    print(f'tracks by simulator: {", ".join(tracks)}', flush=True)
    env = LightSubprocVecEnv([dict(port=BASE_PORT + i, track_name=tracks[i],
                                   random_start=args.random_start if tracks[i] != 'none' else 0.0,
                                   wrong_way_m=args.wrong_way_m if tracks[i] != 'none' else 0.0,
                                   max_ey=args.max_ey if tracks[i] != 'none' else 0.0,
                                   race_line=args.race_line, reward_weights=weights,
                                   throttle_ramp_steps=args.throttle_ramp_steps // args.num_envs,
                                   throttle_range=args.throttle_range,
                                   stall_window_s=args.stall_s, stall_min_m=args.stall_m,
                                   crash_ends_episode=not args.crash_continues)
                              for i in range(args.num_envs)], info_keywords=INFO_KEYWORDS)

    if args.resume:
        print(f'resuming from {args.resume}', flush=True)
        # Models from before 2026-12-04 saved a speed bound of 0..1; the layout is the same, only the
        # bound widened for reverse and full throttle, so load them with the current space.
        model = AsyncPPO.load(args.resume, env=env, device=device, tensorboard_log='runs', ent_coef=args.ent_coef,
                              gamma=args.gamma,
                              custom_objects={'observation_space': env.observation_space})
        if args.init_std is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(float(np.log(args.init_std)))
        print(f'action noise (std) {[round(v, 3) for v in model.policy.log_std.exp().tolist()]}', flush=True)
    else:
        model = AsyncPPO('MlpPolicy', env, device=device, tensorboard_log='runs', verbose=1,
                    n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
                    learning_rate=args.learning_rate, gamma=args.gamma, ent_coef=args.ent_coef,
                    policy_kwargs=dict(log_std_init=float(np.log(args.init_std or 0.5))))

    checkpoints = CheckpointCallback(save_freq=args.checkpoint_every,
                                     save_path=model_dir, name_prefix='ppo')
    rate = args.num_envs * 20
    print(f'run {run}: {args.num_envs} simulator(s), about {rate} steps/s, so {args.total_steps:,} steps '
          f'takes about {args.total_steps / rate / 3600:.1f} h plus updates', flush=True)
    try:
        model.learn(total_timesteps=args.total_steps, callback=[RaceLogCallback(), EntropyDecayCallback(args.ent_coef, args.ent_decay_steps), checkpoints],
                    tb_log_name=run, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print('stopping: saving the model first', flush=True)
    finally:
        final = os.path.join(model_dir, 'final')
        model.save(final)
        print(f'saved {final}.zip after {model.num_timesteps:,} steps', flush=True)
        try:
            env.env_method('close')
            env.close()
        except (EOFError, BrokenPipeError, ConnectionError):
            pass                        # the job is ending and the model is already saved


if __name__ == '__main__':
    main()
