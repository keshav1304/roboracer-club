"""SB3 checkpoint -> .npz the v2 deploy node reads (numpy only, no torch), with the gym contract inside.

Usage (from rl-racer/gym):  python train/export_policy.py train/runs/NAME/best_icra.zip deploy/rl_policy_v2.npz
Checks the numpy actor against SB3 on random observations before writing.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))

import contract as C                         # noqa: E402


def export(ckpt, out):
    from stable_baselines3 import PPO
    # the schedules are pickled lambdas, which segfault on another Python version; only the weights are needed
    model = PPO.load(ckpt, device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.0})
    pol = model.policy
    if not pol.share_features_extractor:
        raise SystemExit('expected the actor and critic to share their features extractor')
    lin = [m for m in pol.mlp_extractor.policy_net if hasattr(m, 'weight')]
    assert len(lin) == 2, 'expected net_arch [256, 256]'
    W = {'w1': lin[0].weight, 'b1': lin[0].bias, 'w2': lin[1].weight, 'b2': lin[1].bias,
         'w3': pol.action_net.weight, 'b3': pol.action_net.bias}
    W = {k: v.detach().numpy().astype(np.float64) for k, v in W.items()}

    fe = pol.features_extractor
    if type(fe).__name__ == 'ScanConv':                 # run17: the convolutional encoder in front (scan_net.py)
        conv = [m for m in fe.conv if hasattr(m, 'weight')]
        for i, m in enumerate(conv):
            W[f'c{i + 1}w'] = m.weight.detach().numpy().astype(np.float64)
            W[f'c{i + 1}b'] = m.bias.detach().numpy().astype(np.float64)
        W['conv_strides'] = np.array([m.stride[0] for m in conv])
        W['scan_bins'], W['scan_channels'] = np.array(fe.bins), np.array(fe.channels)
        W['obs_dim'] = np.array(model.observation_space.shape[0])
    actor = C.actor_numpy(W)
    rng = np.random.default_rng(0)
    for _ in range(200):
        o = rng.uniform(model.observation_space.low, model.observation_space.high).astype(np.float32)
        a_sb3, _ = model.predict(o, deterministic=True)
        assert np.max(np.abs(actor(o) - a_sb3)) < 1e-4, 'numpy actor does not match SB3'
    spec = C.obs_spec(model)
    meta = C.metadata(**spec)
    cfg_path = os.path.join(os.path.dirname(ckpt), 'cfg.json')
    cfg = open(cfg_path).read() if os.path.isfile(cfg_path) else '{}'
    np.savez(out, **W, **meta, residual=0.0, steer_residual=0.0,
             source=f'gym end to end PPO, {os.path.basename(os.path.dirname(ckpt))}/{os.path.basename(ckpt)}',
             train_cfg=json.dumps(json.loads(cfg)))
    print(f'wrote {out} (obs {model.observation_space.shape[0]}, contract v{meta["obs_version"]}, {spec}), '
          'numpy actor matches SB3')


if __name__ == '__main__':
    export(sys.argv[1], sys.argv[2])
