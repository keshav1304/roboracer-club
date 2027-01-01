"""Stage 3 pass mark (a): unit checks of train/train_gpu.py against Stable-Baselines3 and the existing tools.

  python env/gpu/test_trainer.py                 # the CPU checks (GAE, reward normalisation, PPO update, resume)
  python env/gpu/test_trainer.py --smoke mps     # also: a tiny GPU training run, its checkpoints through
                                                 # export_policy.py, evaluate_bank.py and train.py's loader
Checks:
  gae        train_gpu.gae == SB3 RolloutBuffer.compute_returns_and_advantage (random rewards, values, episode starts)
  rewardnorm train_gpu.RewardNorm == SB3 VecNormalize(norm_obs=False) on the same reward / done stream, and its
             vecnormalize.pkl round trip (saved by us, loaded by SB3's VecNormalize.load, and back)
  ppo        one GpuPPO._ppo_update == SB3's PPO.train on the same rollout from the same weights (one minibatch per
             epoch, so the shuffling cannot matter; run18's network)
  resume     GpuPPO with --resume run18_s0/final.zip: the same weights and optimizer state as SB3's PPO.load, the
             deterministic actions equal to policies/rl_policy_run18_s0.npz (contract.actor_numpy) on observations
             of the batched env, and the reward statistics equal to run18_s0/vecnormalize.pkl
  smoke      (--smoke DEVICE) a 3-update run18-recipe run on 32 tracks: final.zip, ema_final.zip, bc.zip,
             vecnormalize.pkl, cfg.json written; export_policy.py exports it and its numpy actor matches; evaluate_bank.py
             drives it on 2 entries; train.py's PPO.load with a CPU env takes it; --stop-file then --continue works
Exits 1 if a check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GYM = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(GYM, 'train'), os.path.join(GYM, 'env'), HERE, os.path.join(GYM, 'track_bank')]

import torch                                                     # noqa: E402

import train_gpu as TG                                           # noqa: E402

RESULTS = []
# the runs folder (gitignored): this checkout's, or RUNS_DIR (e.g. the main checkout's, from a worktree)
RUNS = os.environ.get('RUNS_DIR') or os.path.join(GYM, 'train/runs')


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f'{"PASS" if ok else "FAIL"}  {name}: {detail}', flush=True)


def test_gae():
    from stable_baselines3.common.buffers import RolloutBuffer
    import gymnasium as gym
    rng = np.random.default_rng(0)
    T, N, gamma, lam = 64, 16, 0.995, 0.95
    obs_sp = gym.spaces.Box(-1, 1, (3,), np.float32)
    act_sp = gym.spaces.Box(-1, 1, (2,), np.float32)
    buf = RolloutBuffer(T, obs_sp, act_sp, device='cpu', gamma=gamma, gae_lambda=lam, n_envs=N)
    R = rng.normal(0, 1, (T, N)).astype(np.float32)
    V = rng.normal(0, 1, (T, N)).astype(np.float32)
    S = (rng.uniform(size=(T, N)) < 0.08).astype(np.float32)
    S[0] = 1.0
    for t in range(T):
        buf.add(np.zeros((N, 3), np.float32), np.zeros((N, 2), np.float32), R[t], S[t], torch.as_tensor(V[t]),
                torch.zeros(N))
    lastv = rng.normal(0, 1, N).astype(np.float32)
    lastd = (rng.uniform(size=N) < 0.1)
    buf.compute_returns_and_advantage(torch.as_tensor(lastv), lastd)
    adv, ret = TG.gae(torch.as_tensor(R), torch.as_tensor(V), torch.as_tensor(S), torch.as_tensor(lastv),
                      torch.as_tensor(lastd.astype(np.float32)), gamma, lam)
    e1 = float(np.abs(adv.numpy() - buf.advantages).max())
    e2 = float(np.abs(ret.numpy() - buf.returns).max())
    check('gae', max(e1, e2) < 1e-4, f'{T} x {N} steps, max |diff| advantages {e1:.2e}, returns {e2:.2e}')


def test_rewardnorm():
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import gymnasium as gym
    N, gamma = 8, 0.995
    rng = np.random.default_rng(1)
    obs_sp = gym.spaces.Box(-1, 1, (3,), np.float32)
    act_sp = gym.spaces.Box(-1, 1, (2,), np.float32)
    vn = VecNormalize(DummyVecEnv([lambda: TG.SpacesEnv(obs_sp, act_sp)] * N), norm_obs=False, norm_reward=True,
                      gamma=gamma)
    worst = 0.0
    for dt in (torch.float64, torch.float32):
        vn.ret_rms.mean, vn.ret_rms.var, vn.ret_rms.count = np.float64(0), np.float64(1), 1e-4
        vn.returns = np.zeros(N)
        ours = TG.RewardNorm(N, gamma, torch.device('cpu'), dt)
        for _ in range(500):
            r = rng.normal(0, 30, N).astype(np.float32)
            d = rng.uniform(size=N) < 0.05
            vn._update_reward(r)
            ref = vn.normalize_reward(r)
            vn.returns[d] = 0
            got = ours(torch.as_tensor(r), torch.as_tensor(d)).numpy()
            worst = max(worst, float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-6)))
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, 'vecnormalize.pkl')
    ours.save(p, obs_sp, act_sp)
    back = VecNormalize.load(p, DummyVecEnv([lambda: TG.SpacesEnv(obs_sp, act_sp)]))
    again = TG.RewardNorm(N, gamma, torch.device('cpu'), torch.float64)
    again.load(p)
    rt = abs(back.ret_rms.var - float(ours.var)) / float(ours.var) + abs(float(again.var) - float(ours.var)) / float(ours.var)
    check('rewardnorm', worst < 1e-4 and rt < 1e-6 and not back.norm_obs and back.norm_reward,
          f'500 steps x {N} cars, max relative diff {worst:.1e} (float64 and float32); pkl round trip through '
          f'VecNormalize.load: var rel. error {rt:.1e}')
    shutil.rmtree(tmp)


def _run18_args(extra=()):
    return TG.parse_args(['--recipe', 'run18', '--device', 'cpu'] + list(extra))


def test_ppo_update():
    """The same rollout, the same weights: our update and SB3's PPO.train end at the same weights."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.utils import explained_variance
    torch.manual_seed(0)
    a = _run18_args(['--batch', '1024'])
    tr = TG.GpuPPO(a, 'cpu', tempfile.mkdtemp(), log=lambda s: None)
    import contract as C
    tr.spec = {'scan_pool': 'meanmin', 'memory': (5, 10, 20, 40)}
    tr.obs_space, tr.act_space = TG.spaces_for(tr.spec)
    tr._make_model()
    model = tr.model
    n = 1024
    rng = np.random.default_rng(2)
    O = torch.as_tensor(rng.uniform(tr.obs_space.low, 1.0, (n, tr.obs_space.shape[0])).astype(np.float32))
    with torch.no_grad():
        act, val, logp = model.policy(O)
    adv = torch.as_tensor(rng.normal(0, 1, n).astype(np.float32))
    ret = val.flatten() + adv
    sd0 = {k: v.clone() for k, v in model.policy.state_dict().items()}
    import copy
    opt_state = copy.deepcopy(model.policy.optimizer.state_dict())
    # ours
    model.set_logger(configure(None, []))
    model._current_progress_remaining = 1.0
    tr._ppo_update(O[None], act[None], logp[None], val.flatten()[None], adv[None], ret[None], model.logger,
                   explained_variance)
    ours = {k: v.clone() for k, v in model.policy.state_dict().items()}
    ours_kl = model.logger.name_to_value.get('train/approx_kl')
    # SB3's, from the same start
    model.policy.load_state_dict(sd0)
    model.policy.optimizer.load_state_dict(opt_state)
    from stable_baselines3.common.buffers import RolloutBuffer
    buf = RolloutBuffer(n, tr.obs_space, tr.act_space, device='cpu', gamma=a.gamma, gae_lambda=0.95, n_envs=1)
    for i in range(n):
        buf.add(O[i:i + 1].numpy(), act[i:i + 1].numpy(), np.zeros(1, np.float32), np.zeros(1, np.float32),
                val[i:i + 1].flatten(), logp[i:i + 1])
    buf.advantages = adv.numpy()[:, None].copy()
    buf.returns = ret.numpy()[:, None].copy()
    model.rollout_buffer = buf
    model.batch_size = 1024
    model.train()
    sb3 = model.policy.state_dict()
    diff = max(float((ours[k] - sb3[k]).abs().max()) for k in ours if ours[k].dtype.is_floating_point)
    moved = max(float((ours[k] - sd0[k]).abs().max()) for k in ours if ours[k].dtype.is_floating_point)
    check('ppo', diff < 1e-5 and moved > 1e-4, f'10 epochs on 1,024 samples: weights moved up to {moved:.2e}, '
          f'ours vs SB3 max |diff| {diff:.2e} (approx_kl ours {ours_kl:.4f}, SB3 '
          f'{model.logger.name_to_value.get("train/approx_kl"):.4f})')


def test_resume(device):
    from stable_baselines3 import PPO
    import contract as C
    ckpt = os.path.join(RUNS, 'run18_s0/final.zip')
    npz = os.path.join(GYM, 'policies/rl_policy_run18_s0.npz')
    if not os.path.isfile(ckpt):
        check('resume', False, f'{ckpt} missing')
        return
    a = _run18_args(['--resume', ckpt, '--recipe', 'finetune'])
    tr = TG.GpuPPO(a, device, tempfile.mkdtemp(), log=lambda s: None)
    tr.spec = {'scan_pool': 'meanmin', 'memory': (5, 10, 20, 40)}
    tr.obs_space, tr.act_space = TG.spaces_for(tr.spec)
    tr._make_model()
    ref = PPO.load(ckpt, device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
                                                       'clip_range': lambda _: 0.0})
    sd, sr = tr.model.policy.state_dict(), ref.policy.state_dict()
    wdiff = max(float((sd[k].cpu() - sr[k]).abs().max()) for k in sr)
    o1 = tr.model.policy.optimizer.state_dict()['state']
    o2 = ref.policy.optimizer.state_dict()['state']
    odiff = max(float((o1[k]['exp_avg_sq'].cpu() - o2[k]['exp_avg_sq']).abs().max()) for k in o2)
    # observations: from the batched env on a few tracks (the states a fine-tune starts from), plus random ones
    obs = _env_obs(device)
    rng = np.random.default_rng(3)
    obs = np.concatenate([obs, rng.uniform(tr.obs_space.low, 1.0, (256, obs.shape[1])).astype(np.float32)])
    act = C.actor_numpy(dict(np.load(npz)))
    ref_a = np.stack([act(o) for o in obs])
    with torch.no_grad():
        got = tr.model.policy.get_distribution(torch.as_tensor(obs, device=tr.td)).distribution.mean.clamp(-1, 1)
    adiff = float(np.abs(got.cpu().numpy() - ref_a).max())
    norm = TG.RewardNorm(4, 0.995, tr.td, torch.float32 if device == 'mps' else torch.float64)
    norm.load(os.path.join(os.path.dirname(ckpt), 'vecnormalize.pkl'))
    import pickle
    vn = pickle.load(open(os.path.join(os.path.dirname(ckpt), 'vecnormalize.pkl'), 'rb'))
    ndiff = abs(float(norm.var) - vn.ret_rms.var) / vn.ret_rms.var
    check('resume', wdiff == 0 and odiff == 0 and adiff < 1e-4 and ndiff < 1e-6 and tr.model.num_timesteps == ref.num_timesteps,
          f'{device}: weights and Adam state equal to PPO.load (max |diff| {wdiff:.1e} / {odiff:.1e}), '
          f'{tr.model.num_timesteps} steps; actions on {len(obs)} observations ({len(obs) - 256} from the batched env) '
          f'vs rl_policy_run18_s0.npz: max |diff| {adiff:.1e}; reward variance {float(norm.var):.4f} vs pkl '
          f'{vn.ret_rms.var:.4f}')


def _env_obs(device):
    import gpu_bank as GB
    from batch_env import BatchRaceEnv
    ents = GB.train_entries()[:6]
    tracks = TG.load_tracks(ents, 1, log=lambda s: None)
    env_kw, bank_kw = TG.split_cfg(TG.CFG18)
    bank = GB.GpuBank(tracks=tracks, device=device, labels=False, **bank_kw)
    env = BatchRaceEnv(bank, n_envs=64, seed=0, **env_kw)
    obs = [env.reset()]
    for _ in range(20):
        o, *_ = env.step(env.expert_action(0.9))
        obs.append(o)
    return torch.cat(obs).cpu().numpy()


def test_smoke(device):
    py = sys.executable
    out = os.path.join(RUNS, '_test_train_gpu')
    shutil.rmtree(out, ignore_errors=True)
    base = [py, os.path.join(GYM, 'train/train_gpu.py'), '--name', '_test_train_gpu', '--recipe', 'run18',
            '--device', device, '--bank-limit', '32', '--cars', '128', '--car-steps', '16', '--bc-steps', '20000',
            '--bc-epochs', '2', '--steps', str(128 * 16 * 3), '--ckpt', str(128 * 16 * 2), '--eval-every',
            str(128 * 16 * 2), '--load-procs', '4', '--runs-dir', RUNS]
    r = subprocess.run(base, capture_output=True, text=True, cwd=GYM)
    log = r.stdout + r.stderr
    open(os.path.join(HERE, 'results', f'smoke_{device}.log'), 'w').write(log)
    files = ['final.zip', 'ema_final.zip', 'bc.zip', 'vecnormalize.pkl', 'cfg.json', 'icra_eval.jsonl', 'best_icra.zip']
    have = [f for f in files if os.path.isfile(os.path.join(out, f))]
    ck = sorted(f for f in os.listdir(out) if f.startswith(('ckpt_', 'ema_')) and f.endswith('_steps.zip')) if os.path.isdir(out) else []
    check('smoke run', r.returncode == 0 and len(have) == len(files) and len(ck) == 2,
          f'exit {r.returncode}, wrote {have} and {ck}' + ('' if r.returncode == 0 else f'; tail: {log[-800:]}'))
    if r.returncode:
        return
    # export_policy.py (it checks its numpy actor against SB3 itself)
    npz = os.path.join(out, 'ema_final.npz')
    r = subprocess.run([py, os.path.join(GYM, 'train/export_policy.py'), os.path.join(out, 'ema_final.zip'), npz],
                       capture_output=True, text=True, cwd=GYM)
    check('export_policy.py', r.returncode == 0 and 'numpy actor matches SB3' in r.stdout, r.stdout.strip()[-200:] or r.stderr[-400:])
    # evaluate_bank.py on the zip and the npz, 2 entries of the hard group
    for p in (os.path.join(out, 'final.zip'), npz):
        r = subprocess.run([py, os.path.join(GYM, 'train/evaluate_bank.py'), p, '--groups', 'hard', '--limit', '2',
                            '--procs', '2', '--out', os.path.join(out, 'eval.json')], capture_output=True, text=True, cwd=GYM)
        ok = r.returncode == 0 and os.path.isfile(os.path.join(out, 'eval.json'))
        check(f'evaluate_bank.py {os.path.basename(p)}', ok, (r.stdout.strip().splitlines() or [''])[-1][:200] if ok else r.stderr[-400:])
    # train.py's resume path: PPO.load with a CPU gym VecEnv
    code = (f"import sys; sys.path[:0]=['{GYM}/train','{GYM}/env','{GYM}/track_bank']\n"
            "from stable_baselines3 import PPO\nfrom stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize\n"
            "from race_env_v2 import make_env\nimport json\n"
            f"cfg = json.load(open('{out}/cfg.json'))['cfg']\n"
            "vec = DummyVecEnv([lambda: make_env(tracks=['icra'], **{k: v for k, v in cfg.items() if k not in ('n_generated',)})])\n"
            f"vec = VecNormalize.load('{out}/vecnormalize.pkl', vec)\n"
            f"m = PPO.load('{out}/final.zip', env=vec, device='cpu', custom_objects={{'learning_rate': lambda f: 1e-5, 'lr_schedule': lambda f: 1e-5, 'clip_range': lambda _: 0.2}})\n"
            "print('loaded', m.num_timesteps, m.n_steps, m.batch_size, m.obs_spec)\n")
    r = subprocess.run([py, '-c', code], capture_output=True, text=True, cwd=GYM)
    check('train.py resume load', r.returncode == 0 and 'loaded' in r.stdout, (r.stdout.strip() or r.stderr[-400:])[-300:])
    # --stop-file, then --continue
    stop = os.path.join(out, 'STOP')
    shutil.rmtree(out + '_c', ignore_errors=True)
    b2 = [x.replace('_test_train_gpu', '_test_train_gpu_c') for x in base]
    b2[b2.index('--steps') + 1] = str(128 * 16 * 6)
    b2 += ['--stop-at', '0', '--stop-file', stop + '_c']
    p = subprocess.Popen(b2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=GYM)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if 'total_timesteps' in line and int(line.split('|')[2]) >= 128 * 16 * 2:
            open(stop + '_c', 'w').close()
    p.wait()
    os.remove(stop + '_c')
    ok1 = p.returncode == 3 and os.path.isfile(out + '_c/interrupted.zip') and os.path.isfile(out + '_c/trainer_state.json')
    r = subprocess.run([py, os.path.join(GYM, 'train/train_gpu.py'), '--continue', out + '_c', '--device', device],
                       capture_output=True, text=True, cwd=GYM)
    open(os.path.join(HERE, 'results', f'smoke_{device}_continue.log'), 'w').write(''.join(lines) + r.stdout + r.stderr)
    ok2 = r.returncode == 0 and os.path.isfile(out + '_c/final.zip')
    fin = ''
    if ok2:
        from stable_baselines3 import PPO
        fin = PPO.load(out + '_c/final.zip', device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
                                                                          'clip_range': lambda _: 0.0}).num_timesteps
    check('stop-file and --continue', ok1 and ok2 and fin >= 128 * 16 * 6,
          f'stopped with exit {p.returncode}, continued with exit {r.returncode}, final at {fin} steps (target {128 * 16 * 6})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', default='', help='also run the tiny training run on this device (mps, cuda:0)')
    ap.add_argument('--resume-device', default='cpu', help='device for the resume check (cpu, mps, cuda:0)')
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    tests = {'gae': test_gae, 'rewardnorm': test_rewardnorm, 'ppo': test_ppo_update,
             'resume': lambda: test_resume(a.resume_device)}
    if a.smoke:
        tests['smoke'] = lambda: test_smoke(a.smoke)
    for k, f in tests.items():
        if not a.only or k in a.only.split(','):
            f()
    bad = [n for n, ok, _ in RESULTS if not ok]
    print('all checks passed' if not bad else f'FAILED: {bad}')
    sys.exit(1 if bad else 0)
