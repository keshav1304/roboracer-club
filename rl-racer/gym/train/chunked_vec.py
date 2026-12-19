"""SubprocVecEnv with several envs per process (train.py --envs-per-worker).

With one env per process, the learner waits on a message round trip for every single step of every car, and the
simulators sit idle while it does. Here each process steps K envs one after another per message, so the round
trips are shared by K cars. Each process runs a DummyVecEnv over its envs, so resets, terminal observations and
infos behave exactly as in SB3's own vec envs; env i here is env i of DummyVecEnv/SubprocVecEnv on the same list."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper


def _worker(remote, parent, fns_wrapper):
    parent.close()
    vec = DummyVecEnv(fns_wrapper.var)
    vec.buf_rews = np.zeros(vec.num_envs, dtype=np.float64)    # as SubprocVecEnv returns them (DummyVecEnv: float32)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                vec.step_async(data)
                remote.send(vec.step_wait())
            elif cmd == 'reset':
                seeds, options = data
                for j, (s, o) in enumerate(zip(seeds, options)):
                    vec._seeds[j], vec._options[j] = s, o
                remote.send((vec.reset(), vec.reset_infos))
            elif cmd == 'env_method':
                name, args, kwargs, idx = data
                remote.send(vec.env_method(name, *args, indices=idx, **kwargs))
            elif cmd == 'get_attr':
                remote.send(vec.get_attr(data[0], indices=data[1]))
            elif cmd == 'set_attr':
                remote.send(vec.set_attr(data[0], data[1], indices=data[2]))
            elif cmd == 'is_wrapped':
                remote.send(vec.env_is_wrapped(data[0], indices=data[1]))
            elif cmd == 'spaces':
                remote.send((vec.observation_space, vec.action_space))
            elif cmd == 'close':
                vec.close()
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class ChunkedSubprocVecEnv(VecEnv):
    def __init__(self, env_fns, per_worker: int, start_method: str | None = None):
        self.k = max(1, int(per_worker))
        self.chunks = [list(range(i, min(i + self.k, len(env_fns)))) for i in range(0, len(env_fns), self.k)]
        ctx = mp.get_context(start_method or ('forkserver' if 'forkserver' in mp.get_all_start_methods() else 'spawn'))
        self.remotes, self.procs = [], []
        for ch in self.chunks:
            r, w = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(w, r, CloudpickleWrapper([env_fns[i] for i in ch])), daemon=True)
            p.start()
            w.close()
            self.remotes.append(r)
            self.procs.append(p)
        self.remotes[0].send(('spaces', None))
        obs_space, act_space = self.remotes[0].recv()
        super().__init__(len(env_fns), obs_space, act_space)
        self.waiting, self.closed = False, False

    def _where(self, indices):
        """{chunk: [local indices]} for global indices, in the order given."""
        out = {}
        for i in self._get_indices(indices):
            out.setdefault(i // self.k, []).append(i % self.k)
        return out

    def step_async(self, actions):
        for c, (r, ch) in enumerate(zip(self.remotes, self.chunks)):
            r.send(('step', actions[ch[0]:ch[-1] + 1]))
        self.waiting = True

    def step_wait(self):
        res = [r.recv() for r in self.remotes]
        self.waiting = False
        obs = np.concatenate([x[0] for x in res])
        rews = np.concatenate([x[1] for x in res])
        dones = np.concatenate([x[2] for x in res])
        infos = [i for x in res for i in x[3]]
        return obs, rews, dones, infos

    def reset(self):
        for r, ch in zip(self.remotes, self.chunks):
            r.send(('reset', ([self._seeds[i] for i in ch], [self._options[i] for i in ch])))
        res = [r.recv() for r in self.remotes]
        self.reset_infos = [i for x in res for i in x[1]]
        self._reset_seeds()
        self._reset_options()
        return np.concatenate([x[0] for x in res])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for r in self.remotes:
                r.recv()
        for r in self.remotes:
            r.send(('close', None))
        for p in self.procs:
            p.join()
        self.closed = True

    def _call(self, cmd, make, indices):
        where = self._where(indices)
        for c, loc in where.items():
            self.remotes[c].send((cmd, make(loc)))
        got = {c: self.remotes[c].recv() for c in where}
        # back to the caller's order
        pos = {c: 0 for c in where}
        out = []
        for i in self._get_indices(indices):
            c = i // self.k
            out.append(got[c][pos[c]])
            pos[c] += 1
        return out

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self._call('env_method', lambda loc: (method_name, method_args, method_kwargs, loc), indices)

    def get_attr(self, attr_name, indices=None):
        return self._call('get_attr', lambda loc: (attr_name, loc), indices)

    def set_attr(self, attr_name, value, indices=None):
        where = self._where(indices)
        for c, loc in where.items():
            self.remotes[c].send(('set_attr', (attr_name, value, loc)))
        for c in where:
            self.remotes[c].recv()

    def env_is_wrapped(self, wrapper_class, indices=None):
        return self._call('is_wrapped', lambda loc: (wrapper_class, loc), indices)

    def get_images(self):
        raise NotImplementedError
