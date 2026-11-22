"""Frozen simple_tag prey from EPyMARL (Papoudakis et al., 2021, NeurIPS Datasets & Benchmarks).

EPyMARL's Predator-Prey ("Tag") results are reported against a fixed prey "obtained by
training all agents using the MADDPG algorithm for 25,000 episodes". Its weights ship as
src/envs/pretrained/prey_params.pt in github.com/uoe-agents/epymarl
(3,037,831 bytes, SHA1 a4ef354fefe9d97464a2be606945c18b8ac50cb4); index -1 of
'agent_params' is the prey. The network and greedy action below copy
src/envs/pretrained/ddpg.py and tag.py of that repo.

Compatibility with this code base: the prey's 14-dim observation (own velocity, own
position, 2 landmark offsets, 3 predator offsets) has the same layout here, and the
one-hot action order (1 = +x, 2 = -x, 3 = +y, 4 = -y) matches the MPE fork it was
trained in. PettingZoo uses a mirrored order, so do not reuse this prey there.

The weights are not committed (*.pt is git-ignored). Download them once, from on-policy/onpolicy/:
    mkdir -p pretrained_models && curl -L -o pretrained_models/epymarl_prey_params.pt \
        https://raw.githubusercontent.com/uoe-agents/epymarl/main/src/envs/pretrained/prey_params.pt
FrozenPrey checks the SHA1 above, so a changed upstream file is caught.
"""
import hashlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PREY_SHA1 = "a4ef354fefe9d97464a2be606945c18b8ac50cb4"


class PreyMLP(nn.Module):
    def __init__(self, input_dim=14, output_dim=5, hidden=128):
        super().__init__()
        self.in_fn = nn.BatchNorm1d(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, output_dim)

    def forward(self, x):
        h = F.relu(self.fc1(self.in_fn(x)))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


class FrozenPrey(object):
    """Greedy, frozen prey policy. act(obs[n, 14]) -> int actions [n]."""

    def __init__(self, path, check_hash=True):
        if check_hash:
            with open(path, "rb") as f:
                digest = hashlib.sha1(f.read()).hexdigest()
            assert digest == PREY_SHA1, "unexpected prey_params.pt (sha1 %s)" % digest
        # weights_only: the file is a plain dict of tensors, never unpickle code
        params = torch.load(path, map_location="cpu", weights_only=True)
        self.net = PreyMLP()
        self.net.load_state_dict(params["agent_params"][-1]["policy"])
        self.net.eval()  # BatchNorm uses its stored running statistics

    @torch.no_grad()
    def act(self, obs):
        obs = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        return self.net(obs).argmax(dim=-1).numpy()
