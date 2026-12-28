"""PPO on the gym (../env), started from the teacher. The setup for the end to end (fully RL) policy.

Nathaniel's changes to Rubi's first version:
- --bank varied (default): each worker trains on its own disjoint slice of the 1200 training entries in
  ../track_bank/bank.py (300 layouts: concave and hairpin, plain and restyled walls). --bank smooth keeps the 200 generated
  tracks of env/tracks.py plus the practice track.
- --bc-speed: the teacher drives at this share of its planned speed during behaviour cloning (default 0.85;
  the first concave run used 0.72), so the policy learns the teacher's braking points near race pace.
- --stop-at: stop once this many steps are done, with the learning rate and shaping still scheduled over --steps.
  Run phase 1 as --steps 50000000 --stop-at 20000000, then --resume final.zip --steps 30000000: Stable Baselines
  adds the steps already done to the total, so the learning rate carries on as if it were one 50M run.
- --dead-ends 0.4: that share of the training layouts get dead ends in their walls (../track_bank/bank.py).
- --practice 0.5: after cloning, that share of the episodes go to the tracks the policy crashes on most
  (set_practice in env/race_env_v2.py). The final crash rate of every track is saved as practice.json.
- --imitate W --imitate-dead W2 (run15): teacher imitation during PPO (DAgger style). Every step of a rollout also records
  the teacher's action for the state the policy saw; after each PPO update the actor takes one supervised pass over
  them, pulling its mean steering toward the teacher's, with weight W everywhere plus W2 near a dead end
  (race_env_v2._near_dead). RL alone did not teach the policy to pass the divider ends; the teacher passes them all.
- run17: --visible-only (dead-end and divider tracks without the traps no LiDAR shows closed in time,
  track_bank/visible_pockets.py), --teacher-fork-slow T (the teacher slows so it has T seconds between first seeing a
  trap is closed and reaching its mouth), --scan-conv (a 1D convolutional LiDAR encoder shared by actor and critic,
  scan_net.py) and --trap-aux W (a head on that encoder learns which LiDAR directions lead into a trap; weight W, after
  every PPO update, TrapAux).
- run18: --std-floor S keeps the exploration std at or above S (StdFloor).
- --resume also reseeds the model, so two branches from the same checkpoint with the same --seed differ only
  in what --cfg changes.

Usage (from rl-racer/gym):
  python train/train.py --name e2e_s0 --seed 0 --steps 40000000              # the default recipe
  python train/train.py --name smoke --steps 200000 --workers 4 --bc-steps 20000 --gen 8   # quick check
  python train/train.py --name e2e_s0_more --resume train/runs/e2e_s0/final.zip --steps 20000000
  tensorboard --logdir train/runs/tb

The recipe, in order (env/README.md explains why each part is there):
1. Build the generated tracks once (--gen of them, default 200) so the workers do not race to build them.
2. Behaviour cloning. The teacher (pure pursuit on each track's minimum-curvature line) drives the training
   envs with some action noise (so we also see recoveries), the actor learns its actions and the critic
   learns the discounted returns. End to end PPO from scratch learned on 1 seed in 3 in our sweep.
3. PPO, gamma 0.995 (10 s of look-ahead, so a wide corner entry that pays off on the next straight counts),
   with the shaping toward the teacher's line turned down from --shaping to 0 over the first 30 %.
4. Every --eval-every steps: ICRA (never trained on) on both physics models from the spawn. Best-by-ICRA and
   periodic checkpoints are saved; pick the final one with train/evaluate.py, not by reward.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
sys.path.insert(0, os.path.join(HERE, '..', 'track_bank'))                 # bank.py and the generators

import torch                                                            # noqa: E402
from stable_baselines3 import PPO                                       # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize  # noqa: E402
from chunked_vec import ChunkedSubprocVecEnv  # noqa: E402

import bank as B                                                        # noqa: E402
import contract as C                                                    # noqa: E402
import tracks as T                                                      # noqa: E402
from race_env_v2 import make_env                                        # noqa: E402
import vehicle as V                                                     # noqa: E402

PRESETS = {
    # the default: everything on
    'e2e_v2': {},
    # ablations, to see what each part buys
    'no_timing': {'timing': False},                     # no delays / late steps
    'twin_only': {'empirical_share': 0.0},
    'no_envelope': {'use_envelope': False},
    'slide_ok': {'slide_is_crash': False},
}


def factory(seed, cfg, entries=None):
    if entries is not None:
        cfg = dict(cfg, bank=entries)
    return lambda: make_env(seed=seed, **cfg)


def evaluate_icra(model, laps=3):
    """Deterministic policy on ICRA from the spawn, nominal physics, both models."""
    out = {}
    for m, name in ((V.MODEL_TWIN, 'twin'), (V.MODEL_EMPIRICAL, 'empirical')):
        env = make_env(tracks=['icra'], randomize=False, random_start=False, seed=7, model=m,
                       **C.obs_spec(model))
        obs, _ = env.reset()
        slides = 0
        while True:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            slides += info['slide']
            if term or trunc or info['laps'] >= laps:
                break
        fly = info['lap_times'][1:]
        out[name] = {'laps': info['laps'], 'crash': bool(info['crash']), 'flying': float(np.mean(fly)) if fly else None,
                     'progress_m': float(info['progress_m']), 'slide_steps': int(slides)}
    return out


class Schedule(BaseCallback):
    """Turns the shaping down to 0 and evaluates on ICRA."""

    def __init__(self, total, shaping0, frac, eval_every, out_dir, until=0):
        super().__init__()
        self.total, self.k0, self.frac, self.every, self.out = total, shaping0, frac, eval_every, out_dir
        self.until = until
        self.next_eval = eval_every
        self.best = (-1, -1e9)
        self.t0 = None

    def _on_rollout_start(self):
        if self.t0 is None:
            self.t0 = self.num_timesteps
            self.next_eval = (self.t0 // self.every + 1) * self.every    # a resumed run does not catch up on evals
        done = (self.num_timesteps - self.t0) / max(1, self.total)
        k = self.k0 * max(0.0, 1.0 - done / self.frac) if self.frac > 0 else 0.0
        if self.until:                                                  # by absolute steps, so it carries over a resume
            k = self.k0 * max(0.0, 1.0 - self.num_timesteps / self.until)
        self.training_env.env_method('set_shaping', k)
        self.logger.record('train/shaping_k', k)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            res = evaluate_icra(self.model)
            for name, r in res.items():
                self.logger.record(f'icra/{name}_laps', r['laps'])
                self.logger.record(f'icra/{name}_progress_m', r['progress_m'])
                if r['flying']:
                    self.logger.record(f'icra/{name}_flying_lap', r['flying'])
            with open(os.path.join(self.out, 'icra_eval.jsonl'), 'a') as f:
                f.write(json.dumps({'steps': int(self.num_timesteps), **res}) + '\n')
            score = (min(r['laps'] for r in res.values()),
                     -max((r['flying'] or 99.0) for r in res.values()))
            if score > self.best:
                self.best = score
                self.model.save(os.path.join(self.out, 'best_icra'))
        return True


class MixSchedule(BaseCallback):
    """Run8 curriculum: the training families' weights move in a straight line from `start` to `end` over `total`
    steps (by absolute steps), updated at the start of every rollout (about 25k steps with 12 workers)."""

    def __init__(self, start, end, total):
        super().__init__()
        self.start, self.end, self.total = start, end, total

    def weights(self, steps):
        f = min(1.0, steps / max(1, self.total))
        return {k: self.start.get(k, 0.0) + (self.end.get(k, 0.0) - self.start.get(k, 0.0)) * f
                for k in set(self.start) | set(self.end)}

    def _on_rollout_start(self):
        w = self.weights(self.num_timesteps)
        self.training_env.env_method('set_family_weights', w)
        for k, v in w.items():
            self.logger.record(f'train/mix_{k}', v)

    def _on_step(self):
        return True


class Practice(BaseCallback):
    """Switches extra practice on when PPO starts (so the teacher's crashes during cloning do not count), logs how hard
    the practised tracks are, and saves every track's crash rate at the end."""

    def __init__(self, share, out_dir):
        super().__init__()
        self.share, self.out = share, out_dir

    def _on_training_start(self):
        self.training_env.env_method('set_practice', self.share)

    def _on_rollout_start(self):
        st = [x for w in self.training_env.env_method('practice_stats') for x in w]
        rate = np.array([c for _, c, _ in st])
        self.logger.record('practice/crash_rate', rate.mean())                       # over all tracks alike
        self.logger.record('practice/crash_rate_practised', (rate ** 2).sum() / rate.sum())   # as practice picks them

    def _on_step(self):
        return True

    def _on_training_end(self):
        st = sorted((x for w in self.training_env.env_method('practice_stats') for x in w), key=lambda x: -x[1])
        with open(os.path.join(self.out, 'practice.json'), 'w') as f:
            json.dump([dict(entry=n, crash_rate=round(c, 3), episodes=k) for n, c, k in st], f, indent=1)


class Imitate(BaseCallback):
    """run15: teacher imitation on the states the policy visits. Collects (observation, teacher action, near a dead
    end) from each step's info (race_env_v2.set_teacher_label) and, once PPO has updated on the rollout, takes one pass
    of minibatches of the actor's mean action toward the teacher's: loss = mean over samples of
    (w_all + w_dead x near) x squared error, on steering only (dims=(0,)) or also throttle (0, 1). Uses PPO's own
    optimizer at its current learning rate."""

    def __init__(self, w_all, w_dead, speed, dims=(0,), batch=1024):
        super().__init__()
        self.w_all, self.w_dead, self.speed, self.dims, self.batch = w_all, w_dead, speed, list(dims), batch
        self.O, self.A, self.N = [], [], []

    def _on_training_start(self):
        self.training_env.env_method('set_teacher_label', self.speed)

    def _on_step(self):
        obs, infos, dones = self.locals['new_obs'], self.locals['infos'], self.locals['dones']
        for k, info in enumerate(infos):
            if not dones[k] and 'teacher_action' in info:
                self.O.append(obs[k])
                self.A.append(info['teacher_action'])
                self.N.append(info['near_dead'])
        return True

    def _on_rollout_start(self):                       # PPO has just trained on the last rollout
        if not self.O:
            return
        pol, dev = self.model.policy, self.model.device
        O = torch.as_tensor(np.asarray(self.O, np.float32), device=dev)
        A = torch.as_tensor(np.asarray(self.A, np.float32), device=dev)[:, self.dims]
        W = self.w_all + self.w_dead * torch.as_tensor(np.asarray(self.N, np.float32), device=dev)
        self.O, self.A, self.N = [], [], []
        idx = torch.randperm(len(O), device=dev)
        pol.set_training_mode(True)
        for i in range(0, len(idx), self.batch):
            j = idx[i:i + self.batch]
            err = ((pol.get_distribution(O[j]).distribution.mean[:, self.dims] - A[j]) ** 2).sum(1)
            loss = (W[j] * err).mean()
            pol.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), self.model.max_grad_norm)
            pol.optimizer.step()
        with torch.no_grad():
            err = ((pol.get_distribution(O).distribution.mean[:, self.dims] - A) ** 2).sum(1)
            near = W > self.w_all
            self.logger.record('imitate/mse', float(err.mean()))
            self.logger.record('imitate/mse_near_dead', float(err[near].mean()) if near.any() else 0.0)
            self.logger.record('imitate/near_dead_share', float(near.float().mean()))


class TrapAux(BaseCallback):
    """run17: trains the encoder's trap head (scan_net.ScanConv.trap_logits) to say which LiDAR bins lead into a trap
    (race_env_v2.set_trap_labels), on the observations of every rollout from tracks with traps: after each PPO update,
    one pass of minibatches of weight x binary cross entropy (positives weighted `pos_weight`, as few bins are), with
    PPO's optimizer. The gradient reaches the shared encoder, not the actor's or critic's own layers."""

    def __init__(self, weight, pos_weight=5.0, batch=1024):
        super().__init__()
        self.weight, self.pos_weight, self.batch = weight, pos_weight, batch
        self.O, self.Y = [], []

    def _on_training_start(self):
        self.training_env.env_method('set_trap_labels', True)

    def _on_step(self):
        obs, infos, dones = self.locals['new_obs'], self.locals['infos'], self.locals['dones']
        for k, info in enumerate(infos):
            if not dones[k] and 'trap_dirs' in info:
                self.O.append(obs[k])
                self.Y.append(info['trap_dirs'])
        return True

    def _on_rollout_start(self):
        if not self.O:
            return
        pol, dev = self.model.policy, self.model.device
        fe = pol.features_extractor
        O = torch.as_tensor(np.asarray(self.O, np.float32), device=dev)
        Y = torch.as_tensor(np.asarray(self.Y, np.float32), device=dev)
        self.O, self.Y = [], []
        bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight, device=dev))
        idx = torch.randperm(len(O), device=dev)
        pol.set_training_mode(True)
        for i in range(0, len(idx), self.batch):
            j = idx[i:i + self.batch]
            loss = self.weight * bce(fe.trap_logits(O[j]), Y[j])
            pol.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), self.model.max_grad_norm)
            pol.optimizer.step()
        with torch.no_grad():
            p = fe.trap_logits(O) > 0
            y = Y > 0.5
            self.logger.record('trap/bce', float(bce(fe.trap_logits(O), Y)))
            self.logger.record('trap/positive_share', float(y.float().mean()))
            self.logger.record('trap/recall', float((p & y).sum() / max(1, int(y.sum()))))
            self.logger.record('trap/precision', float((p & y).sum() / max(1, int(p.sum()))))


class LRHold(BaseCallback):
    """Learning rate held at `peak` for the first `hold` share of this run's steps, then a cosine drop to `end` x peak
    by the run's last step. Counts steps from where this run started (also after --resume). Replaces the model's
    schedule: PPO reads the rate from `holder` at every update."""

    def __init__(self, peak, hold, end, total, holder):
        super().__init__()
        self.peak, self.hold, self.end, self.total, self.holder = peak, hold, end, total, holder
        self.t0 = None

    def rate(self, done):
        f = min(1.0, done / max(1, self.total))
        if f <= self.hold:
            return self.peak
        x = (f - self.hold) / max(1e-9, 1.0 - self.hold)
        return self.peak * (self.end + (1.0 - self.end) * 0.5 * (1.0 + math.cos(math.pi * x)))

    def _on_rollout_start(self):
        if self.t0 is None:
            self.t0 = self.num_timesteps
        self.holder['lr'] = self.rate(self.num_timesteps - self.t0)

    def _on_step(self):
        return True


class StdFloor(BaseCallback):
    """run18: keeps the policy's exploration std at or above `floor` (run17's fell to 0.029 by 30M; run13's stayed
    near 0.11). Clamps log_std after every PPO update; the mean actions (what the exported policy drives) are free."""

    def __init__(self, floor):
        super().__init__()
        self.low = math.log(floor)

    def _clamp(self):
        with torch.no_grad():
            self.model.policy.log_std.clamp_(min=self.low)

    def _on_training_start(self):
        self._clamp()

    def _on_rollout_start(self):
        self._clamp()

    def _on_step(self):
        return True


class StopAt(BaseCallback):
    """Ends training once `at` steps are done (0 = never), leaving the schedules planned over the full --steps."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def _on_step(self):
        return not (self.at and self.num_timesteps >= self.at)


class StopFile(BaseCallback):
    """run9: ends training as soon as `path` exists (the overnight script's battery guard creates it). The run is then
    saved as interrupted.zip instead of final.zip, and can be continued with --resume."""

    def __init__(self, path):
        super().__init__()
        self.path, self.hit = path, False

    def _on_step(self):
        if self.path and os.path.exists(self.path):
            self.hit = True
        return not self.hit


class EMA(BaseCallback):
    """run11: an exponential moving average of the policy's weights, updated after every PPO update (decay per update;
    0.995 averages over about the last 200 updates, about 5M steps). Saved as ema_<steps>_steps.zip next to every
    checkpoint and as ema_final.zip, for evaluation next to the raw weights. Training itself uses the raw weights."""

    def __init__(self, decay, every, out_dir):
        super().__init__()
        self.decay, self.every, self.out = decay, every, out_dir
        self.shadow, self.next_save = None, every

    def _on_rollout_start(self):
        sd = self.model.policy.state_dict()
        if self.shadow is None:
            self.shadow = {k: v.detach().clone() for k, v in sd.items()}
            self.next_save = (self.num_timesteps // self.every + 1) * self.every
            return
        with torch.no_grad():
            for k, v in sd.items():
                if v.dtype.is_floating_point:
                    self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def _on_step(self):
        if self.shadow is not None and self.num_timesteps >= self.next_save:
            self.save(f'ema_{self.num_timesteps}_steps')
            self.next_save += self.every
        return True

    def save(self, name):
        if self.shadow is None:
            return
        pol = self.model.policy
        raw = {k: v.detach().clone() for k, v in pol.state_dict().items()}
        pol.load_state_dict(self.shadow)
        self.model.save(os.path.join(self.out, name))
        pol.load_state_dict(raw)


def behaviour_cloning(model, vec, steps, gamma, noise=0.15, epochs=30, batch=512, lr=1e-3, log=print, speed=1.0):
    """Teacher drives (with noise) at `speed` of its planned speed, the actor learns its actions, the critic
    learns the returns."""
    n = vec.num_envs
    obs = vec.reset()
    T = steps // n
    O = np.empty((T, *obs.shape), np.float32)                                 # filled in place: with a memory it is GBs
    A, R, D = np.empty((T, n, 2), np.float32), np.empty((T, n)), np.empty((T, n), bool)
    rng = np.random.default_rng(0)
    for t in range(T):
        expert = np.array(vec.env_method('expert_action', speed), dtype=np.float32)
        act = np.clip(expert + rng.normal(0, noise, expert.shape), -1, 1).astype(np.float32)
        O[t], A[t] = obs, expert
        obs, R[t], D[t], _ = vec.step(act)
    G = np.zeros_like(R)
    run = np.zeros(n)
    for t in range(len(R) - 1, -1, -1):                                       # discounted returns per env
        run = R[t] + gamma * run * (1.0 - D[t])
        G[t] = run
    keep = slice(0, max(1, int(len(R) * 0.8)))                                # last 20 %: returns are cut short
    dev = model.device
    obs_t = torch.as_tensor(O[keep].reshape(-1, O.shape[-1]), device=dev)
    act_t = torch.as_tensor(A[keep].reshape(-1, 2), device=dev)
    ret_t = torch.as_tensor(G[keep].reshape(-1), dtype=torch.float32, device=dev)
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    idx = np.arange(len(obs_t))
    for ep in range(epochs):
        rng.shuffle(idx)
        la = lv = 0.0
        for i in range(0, len(idx), batch):
            j = torch.as_tensor(idx[i:i + batch], device=dev)
            dist = pol.get_distribution(obs_t[j])
            mean = dist.distribution.mean
            loss_a = ((mean - act_t[j]) ** 2).mean()
            v = pol.predict_values(obs_t[j]).flatten()
            loss_v = ((v - ret_t[j]) ** 2).mean() / max(1.0, float(ret_t.var()))
            loss = loss_a + 0.5 * loss_v
            opt.zero_grad()
            loss.backward()
            opt.step()
            la, lv = loss_a.item(), loss_v.item()
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f'  BC epoch {ep + 1}/{epochs}: action mse {la:.4f}, value loss {lv:.4f}')
    with torch.no_grad():
        pol.log_std.fill_(-1.0)                                               # start exploring close to the teacher
    crash = float(D.mean() * 20)
    log(f'  teacher data: {len(obs_t)} samples, {crash:.3f} episode ends per second of driving')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=time.strftime('v2_%m%d_%H%M'))
    ap.add_argument('--steps', type=int, default=40_000_000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--envs-per-worker', type=int, default=1, help='envs (cars) each worker process steps per message. '
                    'More cars share each message round trip, so the simulators wait less (chunked_vec.py). '
                    'Total envs = workers x this; shorten --n-steps to keep the rollout size')
    ap.add_argument('--one-process', action='store_true', help='all workers\' simulators in this process, one after '
                    'another. Same result. Slower for one run, but takes one core, so many runs fit side by side')
    ap.add_argument('--preset', choices=sorted(PRESETS), default='e2e_v2')
    ap.add_argument('--cfg', default='{}', help='JSON of make_env overrides on top of the preset')
    ap.add_argument('--bank', choices=('varied', 'smooth'), default='varied',
                    help='varied: ../track_bank, a disjoint slice of its training entries per worker. smooth: the '
                         'generated tracks of env/tracks.py')
    ap.add_argument('--dead-ends', type=float, default=0.0, help='share of the training layouts with dead ends '
                    '(--bank varied)')
    ap.add_argument('--bays', type=float, default=0.0, help='run14: share of the training layouts with bays '
                    '(--bank varied, ../track_bank/bank.py)')
    ap.add_argument('--dividers', type=float, default=0.0, help='run15: share of the training layouts with divider '
                    'ends (--bank varied, ../track_bank/bank.py)')
    ap.add_argument('--switchbacks', type=int, default=0, help='run14: switchback layouts added to the training bank')
    ap.add_argument('--teacher-fork-slow', type=float, default=-1.0, help='run17: seconds the teacher leaves between first '
                    'seeing a trap closed and reaching its mouth (env/teacher.py FORK_SLOW; 0 = off). Default: the '
                    'TEACHER_FORK_SLOW variable, else off')
    ap.add_argument('--scan-conv', default='', choices=['', 'small', 'large'], help='run17: 1D convolutional LiDAR '
                    'encoder of this size (scan_net.py)')
    ap.add_argument('--trap-aux', type=float, default=0.0, help='run17: weight of the trap head\'s loss (needs '
                    '--scan-conv)')
    ap.add_argument('--visible-only', action='store_true', help='run17: dead-end and divider tracks with the pockets '
                    'a car cannot see are closed in time filled (*_deadv, *_divv; track_bank/visible_pockets.py)')
    ap.add_argument('--teacher-cap', type=float, default=-1.0, help='run14: the teacher line\'s turn cap as a share '
                    'of full lock (env/teacher.py TURN_CAP; 0 = off). Default: the TEACHER_TURN_CAP variable, else off')
    ap.add_argument('--practice', type=float, default=0.0, help='share of episodes on the tracks that crash most')
    ap.add_argument('--gen', type=int, default=200, help='generated tracks in the training bank (--bank smooth)')
    ap.add_argument('--holdout', default='icra', help="real tracks kept out of training, comma separated, or 'none'")
    ap.add_argument('--bc-steps', type=int, default=400_000, help='teacher samples for behaviour cloning (0 = off)')
    ap.add_argument('--bc-epochs', type=int, default=30)
    ap.add_argument('--bc-speed', type=float, default=0.85, help="teacher's share of its planned speed during cloning")
    ap.add_argument('--stop-at', type=int, default=0, help='stop after this many steps, schedules still over --steps')
    ap.add_argument('--shaping', type=float, default=2.0, help='initial weight of the pull toward the teacher line')
    ap.add_argument('--shaping-frac', type=float, default=0.3, help='share of training over which it goes to 0')
    ap.add_argument('--shaping-until', type=int, default=0,
                    help='if set, the pull fades to 0 at this many total steps (counting from 0, also after --resume), '
                         'replacing --shaping-frac')
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--n-steps', type=int, default=512, help='rollout length per worker')
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--eval-every', type=int, default=1_000_000)
    ap.add_argument('--ckpt', type=int, default=2_000_000)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--lr-hold', type=float, default=-1.0,
                    help='if >= 0: hold --lr for this share of the run, then cosine down to --lr-end x --lr (replaces '
                         'the linear schedule)')
    ap.add_argument('--lr-end', type=float, default=0.05)
    ap.add_argument('--mix-start', default='', help='run8 curriculum: JSON {family: weight} at step 0 (empty = off, '
                    'uniform over each worker\'s slice as before)')
    ap.add_argument('--mix-end', default='', help='JSON {family: weight} reached at --steps')
    ap.add_argument('--device', default='cpu', help="torch device for the networks: cpu, mps or cuda")
    ap.add_argument('--n-epochs', type=int, default=10, help='run9: passes over each rollout per update (also on --resume)')
    ap.add_argument('--stop-file', default='', help='run9: stop and save interrupted.zip once this file exists')
    ap.add_argument('--norm-reward', action='store_true',
                    help='run11: scale rewards by a running estimate of the return spread (VecNormalize, rewards only; '
                         'observations untouched, so the deployed policy is unaffected). Saved as vecnormalize.pkl')
    ap.add_argument('--imitate', type=float, default=0.0, help='run15: weight of teacher imitation on every visited state')
    ap.add_argument('--imitate-dead', type=float, default=0.0, help='run15: extra imitation weight near dead ends')
    ap.add_argument('--imitate-speed', type=float, default=1.0, help="run15: the teacher's share of its planned speed")
    ap.add_argument('--imitate-throttle', action='store_true', help='run15: imitate the throttle too, not only steering')
    ap.add_argument('--std-floor', type=float, default=0.0, help='run18: lowest exploration std (0 = no floor)')
    ap.add_argument('--ema', type=float, default=0.0, help='run11: also save weight averages with this decay per update')
    a = ap.parse_args()

    out = os.path.join(HERE, 'runs', a.name)
    os.makedirs(out, exist_ok=True)
    holdout = [] if a.holdout == 'none' else [h for h in a.holdout.split(',') if h]
    cfg = dict(PRESETS[a.preset], n_generated=a.gen, gamma=a.gamma, holdout=holdout, **json.loads(a.cfg))
    n_envs = a.workers * a.envs_per_worker
    if a.teacher_cap >= 0:                         # workers read it at import (spawn) or inherit the module (fork)
        os.environ['TEACHER_TURN_CAP'] = str(a.teacher_cap)
        import teacher
        teacher.TURN_CAP = a.teacher_cap
    a.teacher_cap = float(os.environ.get('TEACHER_TURN_CAP', '0') or 0)
    print(f'teacher turn cap: {a.teacher_cap or "off"}', flush=True)
    if a.teacher_fork_slow >= 0:
        os.environ['TEACHER_FORK_SLOW'] = str(a.teacher_fork_slow)
        import teacher
        teacher.FORK_SLOW = a.teacher_fork_slow
    a.teacher_fork_slow = float(os.environ.get('TEACHER_FORK_SLOW', '0') or 0)
    print(f'teacher slowing at forks: {f"{a.teacher_fork_slow} s to see each trap" if a.teacher_fork_slow else "off"}',
          flush=True)
    if a.trap_aux and not a.scan_conv:
        raise SystemExit('--trap-aux needs --scan-conv')
    parts = (B.partitions(n_envs, a.seed, a.dead_ends, a.bays, a.switchbacks, a.dividers, a.visible_only) if a.bank == 'varied'
             else [None] * n_envs)
    with open(os.path.join(out, 'cfg.json'), 'w') as f:
        info = {'preset': a.preset, 'cfg': cfg, 'args': vars(a)}
        if a.bank == 'varied':
            info['bank'] = {f: {'train_layouts': B.split(f)[0], 'val_layouts': B.split(f)[1]} for f in B.FAMILIES}
            info['bank']['per_worker'] = [[B.entry_name(e) for e in p] for p in parts]
        json.dump(info, f, indent=1)
    if a.bank == 'smooth':
        print(f'building {a.gen} generated tracks in {T.GEN_DIR} (once per machine)', flush=True)
        for i in range(a.gen):
            T.ensure_generated(i)
    else:
        print(f'bank: {sum(map(len, parts))} training entries ({", ".join(B.FAMILIES)}), '
              f'{[len(p) for p in parts]} per worker', flush=True)

    fns = [factory(1000 * a.seed + i, cfg, parts[i]) for i in range(n_envs)]
    if a.one_process:
        vec = VecMonitor(DummyVecEnv(fns))
    elif a.envs_per_worker > 1:
        vec = VecMonitor(ChunkedSubprocVecEnv(fns, a.envs_per_worker))
        print(f'{a.workers} worker processes x {a.envs_per_worker} envs = {n_envs} envs', flush=True)
    else:
        vec = VecMonitor(SubprocVecEnv(fns))
    if a.norm_reward:
        stats = os.path.join(os.path.dirname(a.resume), 'vecnormalize.pkl') if a.resume else ''
        if stats and os.path.isfile(stats):
            vec = VecNormalize.load(stats, vec)
            print(f'reward normalization: loaded {stats}', flush=True)
        else:
            vec = VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=a.gamma)
            print('reward normalization: on (new statistics)', flush=True)
    tb = os.path.join(HERE, 'runs', 'tb')
    mix = MixSchedule(json.loads(a.mix_start), json.loads(a.mix_end or a.mix_start), a.steps) if a.mix_start else None
    if mix:
        vec.env_method('set_family_weights', mix.weights(0))           # cloning uses the starting mix too
        print(f'curriculum: {mix.start} at 0 -> {mix.end} at {a.steps} steps', flush=True)
    if a.resume:
        # the schedules are pickled lambdas, which segfault on another Python version; rebuild them here
        lr_fn = lambda f: a.lr * (0.3 + 0.7 * f)                       # noqa: E731
        model = PPO.load(a.resume, env=vec, device=a.device, tensorboard_log=tb,
                         custom_objects={'learning_rate': lr_fn, 'lr_schedule': lr_fn, 'clip_range': lambda _: 0.2})
        model.set_random_seed(a.seed)
        model.n_epochs = a.n_epochs
        print(f'resumed {a.resume} at {model.num_timesteps} steps', flush=True)
    else:
        policy_kwargs = {'net_arch': [256, 256], 'log_std_init': -0.5}
        if a.scan_conv:
            from scan_net import ScanConv
            policy_kwargs.update(features_extractor_class=ScanConv, features_extractor_kwargs=dict(
                bins=C.LIDAR_BINS, channels=2 if cfg.get('scan_pool', 'mean') == 'meanmin' else 1, size=a.scan_conv))
            print(f'LiDAR encoder: 1D convolutions, {a.scan_conv} (scan_net.ScanConv), shared by actor and critic', flush=True)
        model = PPO('MlpPolicy', vec, n_steps=a.n_steps, batch_size=min(4096, a.n_steps * n_envs),
                    n_epochs=a.n_epochs, gamma=a.gamma,
                    gae_lambda=0.95, learning_rate=lambda f: a.lr * (0.3 + 0.7 * f), clip_range=0.2,
                    ent_coef=0.0, target_kl=0.03, policy_kwargs=policy_kwargs,
                    tensorboard_log=tb, verbose=1, device=a.device, seed=a.seed)
        model.obs_spec = {'scan_pool': cfg.get('scan_pool', 'mean'), 'memory': tuple(cfg.get('memory', ()))}   # saved with it
        if a.bc_steps:
            print(f'behaviour cloning on {a.bc_steps} teacher steps at {a.bc_speed:.0%} of its speed', flush=True)
            behaviour_cloning(model, vec, a.bc_steps, a.gamma, epochs=a.bc_epochs,
                              log=lambda s: print(s, flush=True), speed=a.bc_speed)
            model.save(os.path.join(out, 'bc'))
            print('after BC on ICRA:', evaluate_icra(model), flush=True)
    lrhold = None
    if a.lr_hold >= 0:
        holder = {'lr': a.lr}
        model.lr_schedule = lambda _: holder['lr']                     # noqa: E731
        lrhold = LRHold(a.lr, a.lr_hold, a.lr_end, a.steps, holder)
        print(f'learning rate: {a.lr} for {a.lr_hold:.0%} of {a.steps} steps, then cosine to {a.lr_end:.0%} of it', flush=True)
    cbs = [CheckpointCallback(save_freq=max(1, a.ckpt // n_envs), save_path=out, name_prefix='ckpt'),
           Schedule(a.steps, a.shaping if (not a.resume or a.shaping_until) else 0.0, a.shaping_frac, a.eval_every, out,
                    a.shaping_until),
           StopAt(a.stop_at)] + ([mix] if mix else []) + ([lrhold] if lrhold else [])
    if a.practice:
        cbs.append(Practice(a.practice, out))
        print(f'extra practice: {a.practice:.0%} of episodes on the tracks that crash most', flush=True)
    if a.imitate or a.imitate_dead:
        cbs.append(Imitate(a.imitate, a.imitate_dead, a.imitate_speed, (0, 1) if a.imitate_throttle else (0,)))
        print(f'teacher imitation: weight {a.imitate} everywhere + {a.imitate_dead} near dead ends, '
              f'{"steering and throttle" if a.imitate_throttle else "steering"}, teacher at {a.imitate_speed:.0%} speed',
              flush=True)
    if a.trap_aux:
        cbs.append(TrapAux(a.trap_aux))
        print(f'trap head: weight {a.trap_aux}, which LiDAR bins lead into a dead end or divider end', flush=True)
    if a.std_floor:
        cbs.append(StdFloor(a.std_floor))
        print(f'exploration std kept at or above {a.std_floor}', flush=True)
    stopper = StopFile(a.stop_file)
    cbs.append(stopper)
    ema = EMA(a.ema, a.ckpt, out) if a.ema > 0 else None
    if ema:
        cbs.append(ema)
        print(f'weight averaging: decay {a.ema} per update, saved every {a.ckpt} steps', flush=True)
    print(f'PPO: {model.n_epochs} epochs per update, cfg {json.loads(a.cfg)}', flush=True)
    t = time.time()
    model.learn(total_timesteps=a.steps, callback=cbs, tb_log_name=a.name, reset_num_timesteps=not a.resume)
    if stopper.hit:
        model.save(os.path.join(out, 'interrupted'))
        if ema:
            ema.save('ema_interrupted')
        if a.norm_reward:
            vec.save(os.path.join(out, 'vecnormalize.pkl'))
        print(f'STOPPED by {a.stop_file}: at {model.num_timesteps} steps after {(time.time() - t) / 60:.1f} min, '
              f'saved {out}/interrupted.zip', flush=True)
        vec.close()
        sys.exit(3)
    model.save(os.path.join(out, 'final'))
    if ema:
        ema.save('ema_final')
    if a.norm_reward:
        vec.save(os.path.join(out, 'vecnormalize.pkl'))
    print(f'done: at {model.num_timesteps} steps after {(time.time() - t) / 60:.1f} min, saved {out}/final.zip', flush=True)
    vec.close()
