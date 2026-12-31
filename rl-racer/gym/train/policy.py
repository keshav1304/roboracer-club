"""Load a policy for the gym, from a checkpoint (.zip) or an exported file (.npz), with the observation it expects."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'env'))
import contract as C  # noqa: E402


def load_policy(path):
    """(act, spec): act(obs) -> action, and make_env(**spec) gives the observation act expects."""
    if path.endswith('.npz'):
        p = dict(np.load(path))
        act = C.actor_numpy(p)
        return act, C.obs_spec(p)
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    # the schedules are pickled lambdas, which segfault on another Python version; only the weights are needed
    m = PPO.load(path, device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
                                                     'clip_range': lambda _: 0.0})
    return (lambda o: m.predict(o, deterministic=True)[0]), C.obs_spec(m)
