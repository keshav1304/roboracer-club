"""PPO on the batched GPU gym (../env/gpu): train.py's recipe, with thousands of cars stepped on the GPU.

One entry point for every machine (--device auto, the default):
  mps   (an Apple GPU)                       -> the Metal batched env (env/gpu, no Warp needed) + PPO on mps
  cuda  (an NVIDIA GPU, with warp-lang)      -> the Warp batched env + PPO on cuda (TF32 off)
  else  (no GPU, or CUDA without Warp)       -> the CPU gym trainer, train/train.py, with the same recipe flags
                                                (network on cuda if there is one, else cpu)
It prints which path it took. --device mps / cuda[:N] / cpu forces one (cpu = train.py on the CPU gym).

Usage (from rl-racer/gym):
  python train/train_gpu.py --name myrun --recipe run18                 # run18's recipe (train/notes/run18.md), 30M
  python train/train_gpu.py --name myft --recipe finetune --resume train/runs/run18_s0/final.zip   # run24b-style
  python train/train_gpu.py --name smoke --recipe run18 --steps 300000 --bc-steps 50000 --bank-limit 40
  python train/train_gpu.py --continue train/runs/myrun                 # carry on after --stop-file / interrupted
Every flag of train.py means the same here (a --recipe fills in its defaults; flags given override them).

Checkpoints are Stable-Baselines3 zips, as train.py's: ckpt_<steps>_steps.zip, ema_<steps>_steps.zip, best_icra.zip,
final.zip, ema_final.zip, bc.zip, vecnormalize.pkl (--norm-reward) and cfg.json, so export_policy.py,
evaluate_bank.py, the sweep scripts, the AutoDRIVE bridge and train.py --resume take them unchanged. The SB3 model
object only holds the policy, its optimizer and the counters; the rollout loop, GAE and the PPO update are here, on
the device (the update is SB3 2.x's PPO.train line for line: clipped surrogate, no value clipping, advantages
normalised per minibatch, vf_coef 0.5, max_grad_norm 0.5, early stop at 1.5 x target_kl).

What is train.py's and what differs (see env/gpu/README.md, Stage 3):
- Same: behaviour cloning (the teacher at --bc-speed with 0.15 action noise, actor to its actions, critic to the
  returns, then log_std -1), PPO (gamma 0.995, lambda 0.95, clip 0.2, 10 epochs, minibatch 4,096, target_kl 0.03, no
  entropy bonus), SB3's bootstrap on truncation (reward + gamma V(terminal obs) for cars cut off by the step or lap
  limit), reward normalisation (VecNormalize on rewards only: running variance of the discounted return, clip 10),
  the learning-rate schedules (SB3's linear 1 -> 0.3, or --lr-hold / --lr-end), the shaping schedule, imitation near
  dead ends (Imitate), the trap head (TrapAux), the std floor, the weight average (EMA, per update, from the loaded
  weights on --resume), checkpoints, the ICRA evaluation on the CPU env, --stop-at, --stop-file, and the order of
  all of them within an update (as SB3's callbacks run them).
- Different by design: one batched env over the whole bank (each reset picks any of the 1,200 entries; train.py's
  12 workers each pick from their own 100, the same distribution overall), and --cars x --car-steps per update
  (default 512 x 48 = 24,576, run18's 12 x 2,048): the same batch, updates, EMA and schedules per step, but a 2.4 s
  horizon per car instead of 102 s, with bootstrapped values at the cut. Pool-drawn starts (GpuBank, 1,024 per
  track). The env's noise draws are the GPU's own.
- The pause rule of this Mac: between updates, if a process matching --pause-for (default run_autodrive.sh) is
  running, training waits (no GPU work) until it has ended.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GYM = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(GYM, 'env'), os.path.join(GYM, 'env', 'gpu'), os.path.join(GYM, 'track_bank')]

CFG18 = {"power_lat": 8.0, "wall_margin": 0.045, "max_laps": 3, "tip_share": 0.3, "max_steps": 150,
         "scan_pool": "meanmin", "reward_weights": {"time": 1.0, "crash": 300}, "dead_share": 0.15,
         "dead_seconds": [2.0, 4.0], "memory": [5, 10, 20, 40]}
RUN18 = dict(steps=30_000_000, seed=0, n_steps=2048, lr=3e-4, lr_hold=0.2, lr_end=0.02, bc_steps=1_200_000,
             bc_speed=0.85, shaping=2.0, shaping_until=18_000_000, cfg=json.dumps(CFG18), n_epochs=10,
             norm_reward=True, ema=0.995, dead_ends=0.4, dividers=0.25, visible_only=True, teacher_fork_slow=0.6,
             teacher_cap=0.0, scan_conv='large', trap_aux=1.0, imitate=0.0, imitate_dead=1.0, imitate_throttle=True,
             ckpt=5_000_000, std_floor=0.11, workers=12)
RECIPES = {
    # train/notes/run18.md: the 30M run from behaviour cloning
    'run18': RUN18,
    # the fine-tunes on top of run18 (run21b: 3e-5 for 6M, seed 3; run24b: 1e-5 for 10M): a constant low rate, the
    # reward's rate penalties thr_rate 0.5 / steer_rate 1.0, EMA 0.995 from the loaded weights. Needs --resume.
    'finetune': dict(RUN18, steps=10_000_000, seed=3, lr=1e-5, lr_hold=1.0, lr_end=1.0, bc_steps=0,
                     cfg=json.dumps(dict(CFG18, reward_weights={"time": 1.0, "crash": 300, "thr_rate": 0.5,
                                                                "steer_rate": 1.0}))),
}
# flags only this trainer has (left out when handing over to train.py)
# the AutoDRIVE test script as bash runs it ("bash run_autodrive.sh ..."), not any command line that mentions it
PAUSE_DEFAULT = r'^(/bin/|/usr/bin/|/opt/homebrew/bin/)?bash ([^ ]*/)?run_autodrive\.sh'
GPU_ONLY = ('recipe', 'cars', 'car_steps', 'batch', 'pause_for', 'load_procs', 'bank_limit', 'continue_dir', 'runs_dir')


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # ---- train.py's flags, same names, defaults and meaning --------------------------------------------------------
    ap.add_argument('--name', default=time.strftime('v2_%m%d_%H%M'))
    ap.add_argument('--steps', type=int, default=40_000_000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1), help='CPU path only')
    ap.add_argument('--envs-per-worker', type=int, default=1, help='CPU path only')
    ap.add_argument('--one-process', action='store_true', help='CPU path only')
    ap.add_argument('--preset', default='e2e_v2')
    ap.add_argument('--cfg', default='{}', help='JSON of make_env overrides on top of the preset')
    ap.add_argument('--bank', choices=('varied', 'smooth'), default='varied', help='GPU path: varied only')
    ap.add_argument('--dead-ends', type=float, default=0.0)
    ap.add_argument('--bays', type=float, default=0.0)
    ap.add_argument('--dividers', type=float, default=0.0)
    ap.add_argument('--switchbacks', type=int, default=0)
    ap.add_argument('--teacher-fork-slow', type=float, default=-1.0)
    ap.add_argument('--scan-conv', default='', choices=['', 'small', 'large'])
    ap.add_argument('--trap-aux', type=float, default=0.0)
    ap.add_argument('--visible-only', action='store_true')
    ap.add_argument('--teacher-cap', type=float, default=-1.0)
    ap.add_argument('--practice', type=float, default=0.0, help='CPU path only')
    ap.add_argument('--gen', type=int, default=200, help='CPU path only (--bank smooth)')
    ap.add_argument('--holdout', default='icra', help='CPU path only')
    ap.add_argument('--bc-steps', type=int, default=400_000)
    ap.add_argument('--bc-epochs', type=int, default=30)
    ap.add_argument('--bc-speed', type=float, default=0.85)
    ap.add_argument('--stop-at', type=int, default=0)
    ap.add_argument('--shaping', type=float, default=2.0)
    ap.add_argument('--shaping-frac', type=float, default=0.3)
    ap.add_argument('--shaping-until', type=int, default=0)
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--n-steps', type=int, default=512, help='CPU path: rollout length per worker. GPU path: only '
                    'stored in the checkpoint, for a later train.py --resume (the GPU rollout is --cars x --car-steps)')
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--eval-every', type=int, default=1_000_000)
    ap.add_argument('--ckpt', type=int, default=2_000_000)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--lr-hold', type=float, default=-1.0)
    ap.add_argument('--lr-end', type=float, default=0.05)
    ap.add_argument('--mix-start', default='', help='CPU path only')
    ap.add_argument('--mix-end', default='', help='CPU path only')
    ap.add_argument('--device', default='auto', help='auto (default), mps, cuda, cuda:N, or cpu (the CPU gym, '
                    'train.py)')
    ap.add_argument('--n-epochs', type=int, default=10)
    ap.add_argument('--stop-file', default='')
    ap.add_argument('--norm-reward', action='store_true')
    ap.add_argument('--imitate', type=float, default=0.0)
    ap.add_argument('--imitate-dead', type=float, default=0.0)
    ap.add_argument('--imitate-speed', type=float, default=1.0)
    ap.add_argument('--imitate-throttle', action='store_true')
    ap.add_argument('--std-floor', type=float, default=0.0)
    ap.add_argument('--ema', type=float, default=0.0)
    # ---- this trainer's own -----------------------------------------------------------------------------------------
    ap.add_argument('--recipe', default='', choices=[''] + sorted(RECIPES),
                    help='fill in the defaults of a known recipe (run18, finetune); flags given still win')
    ap.add_argument('--cars', type=int, default=512, help='GPU path: cars stepped together')
    ap.add_argument('--car-steps', type=int, default=48, help='GPU path: steps per car per update '
                    '(cars x car-steps = samples per update; run18: 12 x 2048 = 24,576)')
    ap.add_argument('--batch', type=int, default=4096, help='PPO minibatch (train.py: min(4096, rollout))')
    ap.add_argument('--pause-for', default=PAUSE_DEFAULT, help="GPU path: between updates, wait while a "
                    "process whose command line matches this regex (pgrep -f) runs ('' = never). Default: the "
                    "AutoDRIVE test script run by bash")
    ap.add_argument('--load-procs', type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help='processes that load the track bank (once, at the start)')
    ap.add_argument('--bank-limit', type=int, default=0, help='use only the first N training entries (quick tests)')
    ap.add_argument('--runs-dir', default=os.path.join(HERE, 'runs'), help='GPU path: where <name>/ goes (train.py: '
                    'train/runs)')
    ap.add_argument('--continue', dest='continue_dir', default='',
                    help='carry on a GPU run stopped by --stop-file, from its folder (interrupted.zip and state)')
    return ap


def parse_args(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.recipe:
        ap.set_defaults(**RECIPES[a.recipe])
        a = ap.parse_args(argv)
    return a


# ---- which path -----------------------------------------------------------------------------------------------------
def pick_path(device):
    """('gpu', torch device) for the batched env, or ('cpu-gym', network device for train.py), and why."""
    import torch
    has_mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
    has_cuda = torch.cuda.is_available()
    try:
        import warp  # noqa: F401
        has_warp = True
    except ImportError:
        has_warp = False
    if device == 'auto':
        if has_mps:
            return 'gpu', 'mps', 'Apple GPU (mps): the Metal batched env'
        if has_cuda and has_warp:
            return 'gpu', 'cuda:0', 'NVIDIA GPU (cuda) with Warp: the Warp batched env'
        if has_cuda:
            return 'cpu-gym', 'cuda', 'NVIDIA GPU but warp-lang is not installed: the CPU gym (train.py), network on cuda'
        return 'cpu-gym', 'cpu', 'no GPU: the CPU gym (train.py), network on cpu'
    if device.startswith('mps'):
        if not has_mps:
            raise SystemExit('--device mps: torch sees no MPS device')
        return 'gpu', 'mps', 'Apple GPU (mps): the Metal batched env'
    if device.startswith('cuda'):
        if not has_cuda:
            raise SystemExit(f'--device {device}: torch sees no CUDA device')
        if not has_warp:
            raise SystemExit(f'--device {device}: the batched env needs warp-lang (pip install warp-lang==1.12.1); '
                             'or use --device cpu for the CPU gym')
        return 'gpu', device if ':' in device else 'cuda:0', 'NVIDIA GPU (cuda): the Warp batched env'
    if device == 'cpu':
        return 'cpu-gym', 'cpu', 'the CPU gym (train.py), network on cpu'
    raise SystemExit(f'unknown --device {device}')


def train_py_argv(a, net_device):
    """train.py's command line for the same recipe."""
    ap = build_parser()
    out = []
    for act in ap._actions:
        d = act.dest
        if d in ('help',) + GPU_ONLY or not act.option_strings:
            continue
        v = getattr(a, d)
        flag = act.option_strings[0]
        if d == 'device':
            out += [flag, net_device]
        elif isinstance(act, argparse._StoreTrueAction):
            out += [flag] if v else []
        elif v is not None:
            out += [flag, str(v)]
    return out


# ---- small pieces (also used by env/gpu/test_trainer.py) -------------------------------------------------------------
def gae(rewards, values, starts, last_values, last_dones, gamma, lam):
    """SB3's RolloutBuffer.compute_returns_and_advantage on [T, N] tensors. starts[t]: an episode began at step t
    (SB3's episode_starts); last_dones: the dones of the last step. Returns (advantages, returns)."""
    import torch
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_values)
    for t in range(T - 1, -1, -1):
        if t == T - 1:
            nnt, nv = 1.0 - last_dones, last_values
        else:
            nnt, nv = 1.0 - starts[t + 1], values[t + 1]
        delta = rewards[t] + gamma * nv * nnt - values[t]
        last = delta + gamma * lam * nnt * last
        adv[t] = last
    return adv, adv + values


class RewardNorm:
    """VecNormalize(norm_obs=False, norm_reward=True) on the device: a running mean / variance (SB3's RunningMeanStd,
    parallel update) of each car's discounted return, rewards divided by its std and clipped. No host syncs."""

    def __init__(self, n, gamma, device, dtype, epsilon=1e-8, clip=10.0):
        import torch
        self.torch, self.gamma, self.eps, self.clip = torch, gamma, epsilon, clip
        self.mean = torch.zeros((), dtype=dtype, device=device)
        self.var = torch.ones((), dtype=dtype, device=device)
        self.count = torch.full((), 1e-4, dtype=dtype, device=device)
        self.returns = torch.zeros(n, dtype=dtype, device=device)

    def __call__(self, reward, done):
        r = reward.to(self.returns.dtype)
        self.returns = self.returns * self.gamma + r
        x = self.returns
        bm, bv, bc = x.mean(), x.var(unbiased=False), float(x.numel())
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.var, self.count = m2 / tot, tot
        out = (r / self.torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)
        self.returns = self.torch.where(done, self.torch.zeros_like(self.returns), self.returns)
        return out.float()

    def reset(self):
        self.returns.zero_()

    def load(self, path):
        import pickle
        with open(path, 'rb') as f:
            vn = pickle.load(f)
        rms = vn.ret_rms
        t = lambda v: self.torch.as_tensor(np.float64(v).astype(np.float32 if self.mean.dtype == self.torch.float32  # noqa: E731
                                                                  else np.float64), device=self.mean.device)
        self.mean, self.var, self.count = t(rms.mean), t(rms.var), t(rms.count)
        self.gamma, self.eps, self.clip = float(vn.gamma), float(vn.epsilon), float(vn.clip_reward)

    def save(self, path, obs_space, act_space):
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        vn = VecNormalize(DummyVecEnv([lambda: SpacesEnv(obs_space, act_space)]), norm_obs=False, norm_reward=True,
                          gamma=self.gamma, epsilon=self.eps, clip_reward=self.clip)
        vn.ret_rms.mean = np.float64(self.mean.item())
        vn.ret_rms.var = np.float64(self.var.item())
        vn.ret_rms.count = float(self.count.item())
        vn.save(path)


def SpacesEnv(obs_space, act_space):
    import gymnasium as gym

    class _E(gym.Env):
        def __init__(self):
            self.observation_space, self.action_space = obs_space, act_space

        def reset(self, seed=None, options=None):
            return np.zeros(obs_space.shape, np.float32), {}

        def step(self, a):
            return np.zeros(obs_space.shape, np.float32), 0.0, False, False, {}
    return _E()


def lr_hold_rate(peak, hold, end, total, done):
    """train.LRHold.rate."""
    f = min(1.0, done / max(1, total))
    if f <= hold:
        return peak
    x = (f - hold) / max(1e-9, 1.0 - hold)
    return peak * (end + (1.0 - end) * 0.5 * (1.0 + math.cos(math.pi * x)))


def spaces_for(spec):
    import gymnasium as gym
    import contract as C
    low = C.obs_low(spec['scan_pool'], tuple(spec['memory']))
    return (gym.spaces.Box(low, np.ones(len(low), np.float32), dtype=np.float32),
            gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32))


def _load_one(entry):
    import race_env_v2 as E
    import gpu_bank as GB
    tr = E.load_track(tuple(entry))
    GB._trap_mask(tr)
    return tr


def load_tracks(entries, procs, log=print):
    t0 = time.time()
    if procs > 1 and len(entries) > 8:
        from multiprocessing import get_context
        with get_context('spawn').Pool(procs) as pool:
            trs = pool.map(_load_one, [tuple(e) for e in entries], chunksize=4)
    else:
        trs = [_load_one(e) for e in entries]
    log(f'loaded {len(trs)} tracks with their teachers and traps in {time.time() - t0:.0f} s ({procs} processes)')
    return trs


ENV_KEYS = ('randomize', 'random_start', 'empirical_share', 'reward_weights', 'slide_is_crash', 'use_envelope',
            'max_steps', 'max_laps', 'timing', 'model', 'power_lat', 'power_thr', 'tip_share', 'dead_share',
            'scan_pool', 'memory')
BANK_KEYS = ('wall_margin', 'tip_seconds', 'dead_seconds')
CPU_ONLY_KEYS = ('n_generated', 'holdout', 'tracks_per_worker', 'gamma')


def split_cfg(cfg):
    env, bank = {}, {}
    for k, v in cfg.items():
        if k in ENV_KEYS:
            env[k] = tuple(v) if k == 'memory' else v
        elif k in BANK_KEYS:
            bank[k] = tuple(v) if k != 'wall_margin' else v
        elif k in CPU_ONLY_KEYS:
            pass
        else:
            raise SystemExit(f'--cfg {k}: not in the batched env (env/gpu/batch_env.py); use --device cpu')
    return env, bank


def _ancestors():
    """This process and its parents (their command lines may mention the pattern)."""
    pids, p = {os.getpid()}, os.getppid()
    for _ in range(64):
        if p <= 1 or p in pids:
            break
        pids.add(p)
        try:
            p = int(subprocess.run(['ps', '-o', 'ppid=', '-p', str(p)], capture_output=True, text=True).stdout.strip() or 1)
        except ValueError:
            break
    return pids


def autodrive_running(pattern):
    if not pattern:
        return False
    try:
        out = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        return False
    return any(int(p) not in _ancestors() for p in out)


def wait_while(pattern, log=print):
    """Wait (no GPU work) while a process matching pattern runs."""
    if autodrive_running(pattern):
        log(f'[{time.strftime("%H:%M:%S")}] {pattern} is running: waiting')
        while autodrive_running(pattern):
            time.sleep(30)
        log(f'[{time.strftime("%H:%M:%S")}] {pattern} ended: going on')


# ---- the trainer ----------------------------------------------------------------------------------------------------
class GpuPPO:
    def __init__(self, a, device, out, log=print):
        import torch
        self.torch, self.a, self.dev, self.out, self.log = torch, a, device, out, log
        self.td = torch.device(device)

    # -- setup --
    def build(self):
        import torch
        a, log = self.a, self.log
        import train as TR                               # train.py (PRESETS, evaluate_icra); after the env variables
        import gpu_bank as GB
        from batch_env import BatchRaceEnv
        self.TR = TR
        cfg = dict(TR.PRESETS[a.preset], **json.loads(a.cfg))
        self.cfg = cfg
        env_kw, bank_kw = split_cfg(cfg)
        self.spec = {'scan_pool': env_kw.get('scan_pool', 'mean'), 'memory': tuple(env_kw.get('memory', ()))}
        self.obs_space, self.act_space = spaces_for(self.spec)
        if a.bank != 'varied':
            raise SystemExit('--bank smooth is CPU only (use --device cpu)')
        entries = GB.train_entries(dead=a.dead_ends, dividers=a.dividers, visible=a.visible_only, bays=a.bays,
                                   switchbacks=a.switchbacks)
        if a.bank_limit:
            entries = [entries[j] for j in np.random.default_rng(a.seed).permutation(len(entries))[:a.bank_limit]]
        self.entries = entries
        log(f'bank: {len(entries)} training entries, one batched env of {a.cars} cars over all of them')
        tracks = load_tracks(entries, a.load_procs, log)
        t0 = time.time()
        self.bank = GB.GpuBank(tracks=tracks, device=self.dev, seed=a.seed, labels=True, **bank_kw)
        log(f'packed the bank on {self.dev} in {time.time() - t0:.0f} s')
        self.env = BatchRaceEnv(self.bank, n_envs=a.cars, seed=a.seed, gamma=a.gamma, **env_kw)
        assert self.env.obs_dim == self.obs_space.shape[0]
        self.norm = RewardNorm(a.cars, a.gamma, self.td, self.env.fdt) if a.norm_reward else None
        self._make_model()

    def _make_model(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        import contract as C
        a, log = self.a, self.log
        dummy = DummyVecEnv([lambda: SpacesEnv(self.obs_space, self.act_space)])
        lr_fn = lambda f: a.lr * (0.3 + 0.7 * f)          # noqa: E731  train.py's schedules
        if a.resume:
            model = PPO.load(a.resume, env=dummy, device=self.dev,
                             custom_objects={'learning_rate': lr_fn, 'lr_schedule': lr_fn, 'clip_range': lambda _: 0.2})
            model.set_random_seed(a.seed)
            model.n_epochs = a.n_epochs
            log(f'resumed {a.resume} at {model.num_timesteps} steps')
            if getattr(model, 'obs_spec', None) is not None:
                sp = C.obs_spec(model)
                assert (sp['scan_pool'], tuple(sp['memory'])) == (self.spec['scan_pool'], tuple(self.spec['memory'])), \
                    f'checkpoint expects {sp}, --cfg gives {self.spec}'
        else:
            policy_kwargs = {'net_arch': [256, 256], 'log_std_init': -0.5}
            if a.scan_conv:
                from scan_net import ScanConv
                policy_kwargs.update(features_extractor_class=ScanConv, features_extractor_kwargs=dict(
                    bins=C.LIDAR_BINS, channels=2 if self.spec['scan_pool'] == 'meanmin' else 1, size=a.scan_conv))
                log(f'LiDAR encoder: 1D convolutions, {a.scan_conv} (scan_net.ScanConv), shared by actor and critic')
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model = PPO('MlpPolicy', dummy, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.n_epochs,
                            gamma=a.gamma, gae_lambda=0.95, learning_rate=lr_fn, clip_range=0.2, ent_coef=0.0,
                            target_kl=0.03, policy_kwargs=policy_kwargs, verbose=0, device=self.dev, seed=a.seed)
            model.obs_spec = {'scan_pool': self.spec['scan_pool'], 'memory': tuple(self.spec['memory'])}
        self.model = model
        self.policy = model.policy
        if a.trap_aux and not hasattr(self.policy.features_extractor, 'trap_logits'):
            raise SystemExit('--trap-aux needs --scan-conv')

    # -- behaviour cloning (train.behaviour_cloning) --
    def behaviour_cloning(self, steps, noise=0.15, epochs=30, batch=512, lr=1e-3, speed=1.0):
        torch, env, pol, log = self.torch, self.env, self.policy, self.log
        n = env.n
        T = steps // n
        g = torch.Generator(device=self.td)
        g.manual_seed(self.a.seed)
        obs = env.reset()
        if self.norm:
            self.norm.reset()
        O = torch.empty((T, n, env.obs_dim), dtype=torch.float32, device=self.td)
        A = torch.empty((T, n, 2), dtype=torch.float32, device=self.td)
        R = torch.empty((T, n), dtype=torch.float32, device=self.td)
        D = torch.empty((T, n), dtype=torch.bool, device=self.td)
        t0 = time.time()
        for t in range(T):
            expert = env.expert_action(speed)
            act = (expert + noise * torch.randn(expert.shape, device=self.td, generator=g)).clamp(-1, 1)
            O[t], A[t] = obs, expert
            obs, r, term, trunc, info = env.step(act)
            done = term | trunc
            R[t] = self.norm(r, done) if self.norm else r
            D[t] = done
        log(f'  teacher drove {T * n} steps in {time.time() - t0:.0f} s')
        G = torch.zeros_like(R)
        run = torch.zeros(n, dtype=torch.float32, device=self.td)
        for t in range(T - 1, -1, -1):
            run = R[t] + self.a.gamma * run * (~D[t]).float()
            G[t] = run
        keep = max(1, int(T * 0.8))                                # the last 20 %: returns are cut short
        obs_t = O[:keep].reshape(-1, env.obs_dim)
        act_t = A[:keep].reshape(-1, 2)
        ret_t = G[:keep].reshape(-1)
        del O
        rv = max(1.0, float(ret_t.var()))
        opt = torch.optim.Adam(pol.parameters(), lr=lr)
        pol.set_training_mode(True)
        for ep in range(epochs):
            idx = torch.randperm(len(obs_t), device=self.td, generator=g)
            la = lv = None
            for i in range(0, len(idx), batch):
                j = idx[i:i + batch]
                mean = pol.get_distribution(obs_t[j]).distribution.mean
                loss_a = ((mean - act_t[j]) ** 2).mean()
                v = pol.predict_values(obs_t[j]).flatten()
                loss_v = ((v - ret_t[j]) ** 2).mean() / rv
                loss = loss_a + 0.5 * loss_v
                opt.zero_grad()
                loss.backward()
                opt.step()
                la, lv = loss_a, loss_v
            if (ep + 1) % 5 == 0 or ep == 0:
                log(f'  BC epoch {ep + 1}/{epochs}: action mse {la.item():.4f}, value loss {lv.item():.4f} '
                    f'({time.time() - t0:.0f} s)')
        with torch.no_grad():
            pol.log_std.fill_(-1.0)
        log(f'  teacher data: {len(obs_t)} samples, {float(D.float().mean()) * 20:.3f} episode ends per second of driving')

    # -- PPO --
    def learn(self, state=None):
        torch, a, env, pol, model, log = self.torch, self.a, self.env, self.policy, self.model, self.log
        from stable_baselines3.common.logger import configure
        from stable_baselines3.common.utils import explained_variance
        N, T = a.cars, a.car_steps
        td = self.td
        logger = configure(os.path.join(self.out, 'log'), ['stdout', 'csv', 'tensorboard'])
        model.set_logger(logger)
        t_start = model.num_timesteps                              # SB3: total = steps + what the checkpoint did
        total = t_start + a.steps if a.resume or state else a.steps
        if state:
            total, t0_sched = state['total'], state['t0']
        else:
            t0_sched = t_start
        # schedules and marks
        holder = {'lr': a.lr}
        if a.lr_hold >= 0:
            model.lr_schedule = lambda _: holder['lr']            # noqa: E731
            log(f'learning rate: {a.lr} for {a.lr_hold:.0%} of {a.steps} steps, then cosine to {a.lr_end:.0%} of it')
        shaping0 = state['shaping0'] if state else (a.shaping if (not a.resume or a.shaping_until) else 0.0)
        every = a.eval_every
        next_eval = (t_start // every + 1) * every
        next_ckpt = state['next_ckpt'] if state else t_start + a.ckpt
        next_ema = state['next_ema'] if state else (t_start // a.ckpt + 1) * a.ckpt
        best = tuple(state['best']) if state else (-1, -1e9)
        low_std = math.log(a.std_floor) if a.std_floor else None
        # labels (Imitate / TrapAux _on_training_start)
        imitate = bool(a.imitate or a.imitate_dead)
        dims = [0, 1] if a.imitate_throttle else [0]
        if imitate:
            env.set_teacher_label(a.imitate_speed)
            log(f'teacher imitation: weight {a.imitate} everywhere + {a.imitate_dead} near dead ends, '
                f'{"steering and throttle" if a.imitate_throttle else "steering"}, teacher at {a.imitate_speed:.0%} speed')
        if a.trap_aux:
            env.set_trap_labels(True)
            log(f'trap head: weight {a.trap_aux}, which LiDAR bins lead into a dead end or divider end')
        if low_std is not None:
            self._clamp(low_std)
            log(f'exploration std kept at or above {a.std_floor}')
        ema = None
        if a.ema > 0:
            log(f'weight averaging: decay {a.ema} per update, saved every {a.ckpt} steps')
            if state and os.path.isfile(os.path.join(self.out, 'ema_interrupted.zip')):
                ema = self._load_shadow(os.path.join(self.out, 'ema_interrupted.zip'))
        log(f'PPO on {self.dev}: {N} cars x {T} steps = {N * T} samples per update, minibatch {a.batch}, '
            f'{model.n_epochs} epochs, cfg {json.loads(a.cfg)}')
        # buffers
        D = env.obs_dim
        B_obs = torch.zeros((T, N, D), dtype=torch.float32, device=td)
        B_act = torch.zeros((T, N, 2), dtype=torch.float32, device=td)
        B_logp, B_val, B_rew, B_start = (torch.zeros((T, N), dtype=torch.float32, device=td) for _ in range(4))
        B_keep = torch.zeros((T, N), dtype=torch.bool, device=td)
        L_obs = torch.zeros((T, N, D), dtype=torch.float32, device=td) if (imitate or a.trap_aux) else None
        L_teach = torch.zeros((T, N, 2), dtype=torch.float32, device=td) if imitate else None
        L_near = torch.zeros((T, N), dtype=torch.float32, device=td) if imitate else None
        L_trap = torch.zeros((T, N, 108), dtype=torch.uint8, device=td) if a.trap_aux else None
        have_labels = False
        obs = env.reset()                                          # SB3 learn() resets the env
        if self.norm:
            self.norm.reset()
        starts = torch.ones(N, dtype=torch.float32, device=td)
        ep_ret = torch.zeros(N, dtype=torch.float64 if not env.mps else torch.float32, device=td)
        ep_len = torch.zeros(N, dtype=torch.long, device=td)
        stop_hit = False
        t_wall, n_upd = time.time(), 0
        steps_at_start = model.num_timesteps
        paused_s = 0.0
        while model.num_timesteps < total:
            # ---- pause while AutoDRIVE runs (this Mac's rule) ----
            if autodrive_running(a.pause_for):
                tp = time.time()
                log(f'[{time.strftime("%H:%M:%S")}] {a.pause_for} is running: training paused at '
                    f'{model.num_timesteps} steps')
                while autodrive_running(a.pause_for):
                    if a.stop_file and os.path.exists(a.stop_file):
                        break
                    time.sleep(30)
                paused_s += time.time() - tp
                log(f'[{time.strftime("%H:%M:%S")}] resumed after {(time.time() - tp) / 60:.1f} min')
            # ---- on_rollout_start, in the order of train.py's callbacks ----
            done_frac = (model.num_timesteps - t0_sched) / max(1, a.steps)
            k = shaping0 * max(0.0, 1.0 - done_frac / a.shaping_frac) if a.shaping_frac > 0 else 0.0
            if a.shaping_until:
                k = shaping0 * max(0.0, 1.0 - model.num_timesteps / a.shaping_until)
            env.set_shaping(k)
            logger.record('train/shaping_k', k)
            if a.lr_hold >= 0:
                holder['lr'] = lr_hold_rate(a.lr, a.lr_hold, a.lr_end, a.steps, model.num_timesteps - t0_sched)
            if have_labels and imitate:
                self._imitate(L_obs, L_teach, L_near, B_keep, dims, logger)
            if have_labels and a.trap_aux:
                self._trap_aux(L_obs, L_trap, B_keep, logger)
            if low_std is not None:
                self._clamp(low_std)
            if a.ema > 0:
                if ema is None:
                    ema = {k_: v.detach().clone() for k_, v in pol.state_dict().items()}
                else:
                    with torch.no_grad():
                        for k_, v in pol.state_dict().items():
                            if v.dtype.is_floating_point:
                                ema[k_].mul_(a.ema).add_(v.detach(), alpha=1.0 - a.ema)
            # ---- rollout ----
            pol.set_training_mode(False)
            t_roll = time.time()
            ep_sum = torch.zeros((), dtype=torch.float64 if not env.mps else torch.float32, device=td)
            len_sum = torch.zeros((), dtype=torch.long, device=td)
            n_ep = torch.zeros((), dtype=torch.long, device=td)
            kinds = {kk: torch.zeros((), dtype=torch.long, device=td) for kk in ('wall', 'slide', 'spin', 'stall',
                                                                                'power', 'crash', 'laps3')}
            for t in range(T):
                with torch.no_grad():
                    actions, values, logp = pol(obs)
                new_obs, r, term, trunc, info = env.step(actions.clamp(-1.0, 1.0))
                done = term | trunc
                model.num_timesteps += N
                ep_ret += r.to(ep_ret.dtype)
                ep_len += 1
                rn = self.norm(r, done) if self.norm else r
                if 'done_idx' in info:                              # some cars finished (a host sync, as the env's)
                    di = info['done_idx']
                    tr_d = trunc[di]
                    if bool(tr_d.any()):
                        with torch.no_grad():
                            tv = pol.predict_values(info['terminal_obs'][tr_d]).flatten()
                        rn = rn.clone()
                        rn[di[tr_d]] += a.gamma * tv
                    ep_sum += ep_ret[di].sum()
                    len_sum += ep_len[di].sum()
                    n_ep += len(di)
                    for kk in ('wall', 'slide', 'spin', 'stall', 'power', 'crash'):
                        kinds[kk] += (info[kk][di] & term[di]).sum()
                    kinds['laps3'] += (info['laps'][di] >= env.max_laps).sum()
                    ep_ret[di] = 0
                    ep_len[di] = 0
                B_obs[t], B_act[t], B_logp[t], B_val[t] = obs, actions, logp, values.flatten()
                B_rew[t], B_start[t] = rn, starts
                keep = ~done
                B_keep[t] = keep
                if L_obs is not None:
                    L_obs[t] = new_obs                              # the obs the labels belong to (where ~done)
                if imitate:
                    L_teach[t], L_near[t] = info['teacher_action'], info['near_dead'].float()
                if a.trap_aux:
                    L_trap[t] = info['trap_dirs']
                obs = new_obs
                starts = done.float()
                # ---- on_step: checkpoints, EMA saves, ICRA eval, stop ----
                ts = model.num_timesteps
                if ts >= next_ckpt:
                    next_ckpt += a.ckpt
                    model.save(os.path.join(self.out, f'ckpt_{ts}_steps'))
                if ema is not None and ts >= next_ema:
                    self._save_ema(ema, f'ema_{ts}_steps')
                    next_ema += a.ckpt
                if ts >= next_eval:
                    next_eval += every
                    best = self._eval_icra(logger, best)
                if a.stop_at and ts >= a.stop_at:
                    break
                if a.stop_file and os.path.exists(a.stop_file):
                    stop_hit = True
                    break
            if (a.stop_at and model.num_timesteps >= a.stop_at) or stop_hit:
                break                                              # as SB3: the partial rollout is not trained on
            have_labels = True
            with torch.no_grad():
                last_v = pol.predict_values(obs).flatten()
            adv, ret = gae(B_rew, B_val, B_start, last_v, starts, a.gamma, model.gae_lambda)
            t_upd = time.time()
            n_ep_i = int(n_ep)
            if n_ep_i:
                logger.record('rollout/ep_rew_mean', float(ep_sum) / n_ep_i)
                logger.record('rollout/ep_len_mean', float(len_sum) / n_ep_i)
                logger.record('rollout/episodes', n_ep_i)
                for kk, v in kinds.items():
                    logger.record(f'rollout/end_{kk}', int(v) / n_ep_i)
            # ---- PPO update (SB3 PPO.train) ----
            model._current_progress_remaining = 1.0 - float(model.num_timesteps - t0_sched) / float(max(1, a.steps))
            self._ppo_update(B_obs, B_act, B_logp, B_val, adv, ret, logger, explained_variance)
            n_upd += 1
            now = time.time()
            done_here = model.num_timesteps - steps_at_start
            logger.record('time/fps', int(done_here / max(1e-9, now - t_wall - paused_s)))
            logger.record('time/rollout_s', t_upd - t_roll)
            logger.record('time/update_s', now - t_upd)
            logger.record('time/iterations', n_upd)
            logger.record('time/time_elapsed', int(now - t_wall))
            logger.record('time/total_timesteps', model.num_timesteps)
            logger.dump(step=model.num_timesteps)
        # ---- end ----
        if ema is not None:
            self.ema_shadow = ema
        self.final_state = dict(total=total, t0=t0_sched, next_ckpt=next_ckpt, next_ema=next_ema, best=list(best),
                                shaping0=shaping0)
        return stop_hit

    def _clamp(self, low):
        with self.torch.no_grad():
            self.policy.log_std.clamp_(min=low)

    def _ppo_update(self, B_obs, B_act, B_logp, B_val, adv, ret, logger, explained_variance):
        import torch.nn.functional as F
        torch, model, pol = self.torch, self.model, self.policy
        pol.set_training_mode(True)
        model._update_learning_rate(pol.optimizer)
        clip = model.clip_range(model._current_progress_remaining)
        D = B_obs.shape[-1]
        O, A = B_obs.reshape(-1, D), B_act.reshape(-1, 2)
        LP, V, ADV, RET = B_logp.reshape(-1), B_val.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        n = len(O)
        ent_l, pg_l, v_l, cf_l = [], [], [], []
        cont = True
        approx = []
        loss = None
        for epoch in range(model.n_epochs):
            approx = []
            perm = torch.randperm(n, device=self.td)
            for i in range(0, n, model.batch_size):
                j = perm[i:i + model.batch_size]
                values, log_prob, entropy = pol.evaluate_actions(O[j], A[j])
                values = values.flatten()
                advantages = ADV[j]
                if model.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - LP[j])
                pl1 = advantages * ratio
                pl2 = advantages * torch.clamp(ratio, 1 - clip, 1 + clip)
                policy_loss = -torch.min(pl1, pl2).mean()
                value_loss = F.mse_loss(RET[j], values)
                entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                loss = policy_loss + model.ent_coef * entropy_loss + model.vf_coef * value_loss
                with torch.no_grad():
                    log_ratio = log_prob - LP[j]
                    kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)
                    cf = torch.mean((torch.abs(ratio - 1) > clip).float())
                    stats = torch.stack([policy_loss.detach(), value_loss.detach(), entropy_loss.detach(), cf, kl]).cpu()
                pg_l.append(float(stats[0])); v_l.append(float(stats[1])); ent_l.append(float(stats[2]))  # noqa: E702
                cf_l.append(float(stats[3]))
                approx_kl = float(stats[4])
                approx.append(approx_kl)
                if model.target_kl is not None and approx_kl > 1.5 * model.target_kl:
                    cont = False
                    break
                pol.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), model.max_grad_norm)
                pol.optimizer.step()
            model._n_updates += 1
            if not cont:
                break
        ev = explained_variance(V.cpu().numpy(), RET.cpu().numpy())
        logger.record('train/entropy_loss', np.mean(ent_l))
        logger.record('train/policy_gradient_loss', np.mean(pg_l))
        logger.record('train/value_loss', np.mean(v_l))
        logger.record('train/approx_kl', np.mean(approx))
        logger.record('train/clip_fraction', np.mean(cf_l))
        logger.record('train/loss', loss.item())
        logger.record('train/explained_variance', ev)
        logger.record('train/std', torch.exp(pol.log_std).mean().item())
        logger.record('train/n_updates', model._n_updates)
        logger.record('train/clip_range', clip)
        logger.record('train/learning_rate', pol.optimizer.param_groups[0]['lr'])

    def _imitate(self, L_obs, L_teach, L_near, keep, dims, logger, batch=1024):
        """train.Imitate._on_rollout_start on the last rollout's labelled steps."""
        torch, pol, model, a = self.torch, self.policy, self.model, self.a
        m = keep.reshape(-1)
        O = L_obs.reshape(-1, L_obs.shape[-1])[m]
        A = L_teach.reshape(-1, 2)[m][:, dims]
        W = a.imitate + a.imitate_dead * L_near.reshape(-1)[m]
        idx = torch.randperm(len(O), device=self.td)
        pol.set_training_mode(True)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            err = ((pol.get_distribution(O[j]).distribution.mean[:, dims] - A[j]) ** 2).sum(1)
            loss = (W[j] * err).mean()
            pol.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), model.max_grad_norm)
            pol.optimizer.step()
        with torch.no_grad():
            err = torch.cat([((pol.get_distribution(O[i:i + 8192]).distribution.mean[:, dims] - A[i:i + 8192]) ** 2)
                             .sum(1) for i in range(0, len(O), 8192)])
            near = W > a.imitate
            logger.record('imitate/mse', float(err.mean()))
            logger.record('imitate/mse_near_dead', float(err[near].mean()) if bool(near.any()) else 0.0)
            logger.record('imitate/near_dead_share', float(near.float().mean()))

    def _trap_aux(self, L_obs, L_trap, keep, logger, batch=1024, pos_weight=5.0):
        """train.TrapAux._on_rollout_start on the last rollout's labelled steps."""
        torch, pol, model, a = self.torch, self.policy, self.model, self.a
        fe = pol.features_extractor
        m = keep.reshape(-1)
        O = L_obs.reshape(-1, L_obs.shape[-1])[m]
        Y = L_trap.reshape(-1, L_trap.shape[-1])[m].float()
        bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=self.td))
        idx = torch.randperm(len(O), device=self.td)
        pol.set_training_mode(True)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            loss = a.trap_aux * bce(fe.trap_logits(O[j]), Y[j])
            pol.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), model.max_grad_norm)
            pol.optimizer.step()
        with torch.no_grad():
            lg = torch.cat([fe.trap_logits(O[i:i + 8192]) for i in range(0, len(O), 8192)])
            p, y = lg > 0, Y > 0.5
            logger.record('trap/bce', float(bce(lg, Y)))
            logger.record('trap/positive_share', float(y.float().mean()))
            logger.record('trap/recall', float((p & y).sum()) / max(1, int(y.sum())))
            logger.record('trap/precision', float((p & y).sum()) / max(1, int(p.sum())))

    def _eval_icra(self, logger, best):
        res = self.TR.evaluate_icra(self.model)
        for name, r in res.items():
            logger.record(f'icra/{name}_laps', r['laps'])
            logger.record(f'icra/{name}_progress_m', r['progress_m'])
            if r['flying']:
                logger.record(f'icra/{name}_flying_lap', r['flying'])
        with open(os.path.join(self.out, 'icra_eval.jsonl'), 'a') as f:
            f.write(json.dumps({'steps': int(self.model.num_timesteps), **res}) + '\n')
        score = (min(r['laps'] for r in res.values()), -max((r['flying'] or 99.0) for r in res.values()))
        if score > best:
            best = score
            self.model.save(os.path.join(self.out, 'best_icra'))
        return best

    def _save_ema(self, shadow, name):
        pol = self.policy
        raw = {k: v.detach().clone() for k, v in pol.state_dict().items()}
        pol.load_state_dict(shadow)
        self.model.save(os.path.join(self.out, name))
        pol.load_state_dict(raw)

    def _load_shadow(self, path):
        from stable_baselines3 import PPO
        m = PPO.load(path, device=self.dev, custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
                                                            'clip_range': lambda _: 0.0})
        return {k: v.detach().clone() for k, v in m.policy.state_dict().items()}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    state = None
    if a.continue_dir:                                       # the same recipe from the run's own cfg.json
        d = os.path.abspath(a.continue_dir)
        saved = json.load(open(os.path.join(d, 'cfg.json')))['args']
        state = json.load(open(os.path.join(d, 'trainer_state.json')))
        dev = a.device
        a = argparse.Namespace(**saved)
        a.device, a.continue_dir = dev, d
        a.resume = os.path.join(d, 'interrupted.zip')
    import torch
    path, dev, why = pick_path(a.device)
    print(f'train_gpu: {why} (--device {a.device})', flush=True)
    if path == 'cpu-gym':
        if a.continue_dir:
            raise SystemExit('--continue is for GPU runs; on the CPU gym use train.py --resume')
        cmd = [sys.executable, '-u', os.path.join(HERE, 'train.py')] + train_py_argv(a, dev)
        print('train_gpu: handing over to ' + ' '.join(cmd[2:]), flush=True)
        os.execv(sys.executable, cmd)
    if dev.startswith('cuda'):                               # TF32 changes the actor by ~1e-3 (env/gpu/README.md)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    # the teacher reads these at import (as train.py sets them)
    if a.teacher_cap >= 0:
        os.environ['TEACHER_TURN_CAP'] = str(a.teacher_cap)
    if a.teacher_fork_slow >= 0:
        os.environ['TEACHER_FORK_SLOW'] = str(a.teacher_fork_slow)
    import teacher
    teacher.TURN_CAP = float(os.environ.get('TEACHER_TURN_CAP', '0') or 0)
    teacher.FORK_SLOW = float(os.environ.get('TEACHER_FORK_SLOW', '0') or 0)
    a.teacher_cap, a.teacher_fork_slow = teacher.TURN_CAP, teacher.FORK_SLOW
    print(f'teacher turn cap: {a.teacher_cap or "off"}', flush=True)
    print(f'teacher slowing at forks: {f"{a.teacher_fork_slow} s to see each trap" if a.teacher_fork_slow else "off"}',
          flush=True)
    for flag, v in (('--practice', a.practice), ('--mix-start', a.mix_start)):
        if v:
            raise SystemExit(f'{flag} is not in the batched env; use --device cpu')
    out = a.continue_dir or os.path.join(a.runs_dir, a.name)
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(s, flush=True)                     # noqa: E731
    wait_while(a.pause_for, log)
    tr = GpuPPO(a, dev, out, log)
    tr.build()
    if not state:
        with open(os.path.join(out, 'cfg.json'), 'w') as f:
            json.dump({'preset': a.preset, 'cfg': tr.cfg, 'args': vars(a), 'trainer': 'train_gpu.py',
                       'device': dev, 'torch': torch.__version__,
                       'bank': {'entries': len(tr.entries), 'per_car': 'any entry (one batched env)'}}, f, indent=1)
    if a.norm_reward:
        stats = os.path.join(os.path.dirname(a.resume), 'vecnormalize.pkl') if a.resume else ''
        if stats and os.path.isfile(stats):
            tr.norm.load(stats)
            log(f'reward normalization: loaded {stats}')
        else:
            log('reward normalization: on (new statistics)')
    if not a.resume and a.bc_steps:
        log(f'behaviour cloning on {a.bc_steps} teacher steps at {a.bc_speed:.0%} of its speed')
        tr.behaviour_cloning(a.bc_steps, epochs=a.bc_epochs, speed=a.bc_speed)
        tr.model.save(os.path.join(out, 'bc'))
        log(f'after BC on ICRA: {tr.TR.evaluate_icra(tr.model)}')
    t = time.time()
    wait_while(a.pause_for, log)
    stopped = tr.learn(state)
    ema = getattr(tr, 'ema_shadow', None)
    name = 'interrupted' if stopped else 'final'
    tr.model.save(os.path.join(out, name))
    if ema is not None:
        tr._save_ema(ema, f'ema_{name}')
    if a.norm_reward:
        tr.norm.save(os.path.join(out, 'vecnormalize.pkl'), tr.obs_space, tr.act_space)
    if stopped:
        with open(os.path.join(out, 'trainer_state.json'), 'w') as f:
            json.dump(tr.final_state, f)
        log(f'STOPPED by {a.stop_file}: at {tr.model.num_timesteps} steps after {(time.time() - t) / 60:.1f} min, '
            f'saved {out}/interrupted.zip (carry on: train_gpu.py --continue {out})')
        sys.exit(3)
    log(f'done: at {tr.model.num_timesteps} steps after {(time.time() - t) / 60:.1f} min, saved {out}/final.zip')


if __name__ == '__main__':
    main()
