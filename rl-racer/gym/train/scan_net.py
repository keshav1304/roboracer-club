"""run17: a 1D convolutional encoder over the LiDAR bins, shared by the actor and the critic, and a trap head.

The scan part of the observation (108 mean bins, then 108 min bins with scan_pool 'meanmin') is read as channels x 108
and goes through convolutions (kernel 5, ReLU; 'small': 16, 32, 32 channels, the last two halving the length,
108 -> 54 -> 27; 'large': 32, 64, 64, 64 channels, 108 -> 54 -> 27 -> 14), which see local
shapes such as a wall's end or a break in the outline the same way in every direction. Their output, flattened, is
joined to the whole observation unchanged (so nothing an MLP could use is lost) and the actor's and critic's own
[256, 256] tanh layers sit on top, as before.

The trap head (trap_logits) reads the flattened convolution output and gives one logit per LiDAR bin: does this
direction lead into a dead end or divider end (race_env_v2.set_trap_labels)? It is trained on the side
(train.py --trap-aux, TrapAux) so the shared encoder learns what a trap looks like without the steering being told
where to go. Deployment ignores it (export_policy.py writes only the encoder and the actor).
"""
from __future__ import annotations

import gymnasium as gym
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

SIZES = {'small': ((16, 1), (32, 2), (32, 2)),               # (channels, stride) per layer, kernel 5, padding 2
         'large': ((32, 1), (64, 2), (64, 2), (64, 2))}


class ScanConv(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, bins: int = 108, channels: int = 2, size: str = 'small'):
        n_obs = int(observation_space.shape[0])
        convs, c_in, length = [], channels, bins
        for c_out, stride in SIZES[size]:
            convs += [nn.Conv1d(c_in, c_out, 5, stride=stride, padding=2), nn.ReLU()]
            c_in, length = c_out, (length - 1) // stride + 1
        flat = c_in * length
        super().__init__(observation_space, features_dim=flat + n_obs)
        self.bins, self.channels = bins, channels
        self.conv = nn.Sequential(*convs)
        self.trap = nn.Linear(flat, bins)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        scan = obs[:, :self.channels * self.bins].reshape(-1, self.channels, self.bins)
        return self.conv(scan).flatten(1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.encode(obs), obs], 1)

    def trap_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trap(self.encode(obs))
