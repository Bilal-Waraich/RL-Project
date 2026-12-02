"""Shared BenchMARL setup reproducing onpolicy rmappo (train_mpe_comm.sh settings).

Used by train_benchmarl_comm.py and train_benchmarl_tag.py so that both scenarios run with
identical hyperparameters. See train_benchmarl_comm.py for the full onpolicy -> BenchMARL
mapping table.
"""
import argparse
import itertools
import os
import sys
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from benchmarl.algorithms import MappoConfig
from benchmarl.algorithms.mappo import Mappo
from benchmarl.environments.pettingzoo.common import PettingZooClass
from benchmarl.experiment import Callback, Experiment, ExperimentConfig
from benchmarl.models import GruConfig, MlpConfig, SequenceModelConfig
from benchmarl.models.gru import Gru
from torchrl.data import LazyTensorStorage, SamplerWithoutReplacement, TensorDictReplayBuffer
from torchrl.envs import Compose
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.data import Composite, Unbounded
from torchrl.modules import ProbabilisticActor
from torchrl.objectives import ClipPPOLoss, ValueEstimators

N_ROLLOUT_THREADS = 128
EPISODE_LENGTH = 25
FRAMES_PER_BATCH = N_ROLLOUT_THREADS * EPISODE_LENGTH  # 3200
HIDDEN = 64
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


class _OnpolicyBlock(torch.nn.Module):
    """One onpolicy MLP layer: Linear -> activation -> LayerNorm (onpolicy MLPLayer order;
    torchrl's MLP would do Linear -> LayerNorm -> activation). The first layer (input size
    != HIDDEN) also gets onpolicy's input LayerNorm (use_feature_normalization)."""

    act = torch.nn.ReLU

    def __init__(self, in_features, out_features, device=None, **kwargs):
        super().__init__()
        self.feature_norm = (torch.nn.LayerNorm(in_features, device=device)
                             if in_features != HIDDEN else torch.nn.Identity())
        self.linear = torch.nn.Linear(in_features, out_features, device=device, **kwargs)
        self.activation = self.act()
        self.post_norm = torch.nn.LayerNorm(out_features, device=device)

    def forward(self, x):
        return self.post_norm(self.activation(self.linear(self.feature_norm(x))))


class OnpolicyBlockReLU(_OnpolicyBlock):
    act = torch.nn.ReLU


class OnpolicyBlockTanh(_OnpolicyBlock):
    act = torch.nn.Tanh


ONPOLICY_BLOCKS = {"relu": OnpolicyBlockReLU, "tanh": OnpolicyBlockTanh}


class ChunkGru(Gru):
    """BenchMARL GRU that can (a) start a training sequence from a given hidden state
    instead of zeros and (b) record its per-step outputs (= hidden states for 1 layer).
    Used to train on onpolicy-style 10-step chunks that start from the hidden state the
    policy had at that step during collection (onpolicy's recurrent_generator)."""

    def _keys(self):
        # role is set by OnpolicyMappo.process_batch (BenchMARL's is_critic is True for
        # the policy's model too, so it cannot tell the two apart)
        role = getattr(self, "role", "critic" if self.is_critic else "actor")
        return ((self.agent_group, f"_chunk_h0_{role}_{self.model_index}"),
                (self.agent_group, f"_gru_out_{role}_{self.model_index}"))

    def _forward(self, tensordict):
        h0_key, rec_key = self._keys()
        record = getattr(self, "record", False)
        chunk_h0 = tensordict.get(h0_key, None)
        if tensordict.get(self.hidden_state_name, None) is not None or (
            chunk_h0 is None and not record
        ):
            return super()._forward(tensordict)  # collection, or plain training

        input = torch.cat([tensordict.get(k) for k in self.in_keys if k not in self.rnn_keys], dim=-1)
        is_init = tensordict.get("is_init")
        B, T = input.shape[:2]
        if chunk_h0 is not None:
            chunk_h0 = chunk_h0[:, 0]                  # hidden state before the chunk's 1st step
        if self.input_has_agent_dim:
            gru = self.gru
            n = gru.n_agents
            ii = is_init.unsqueeze(-2).expand(B, T, n, 1)
            h0 = chunk_h0 if chunk_h0 is not None else torch.zeros(
                B, n, gru.n_layers, gru.hidden_size, device=input.device)
            assert not gru.centralised, "chunked GRU supports decentralised actors only"
            output, _ = gru.run_net(input, ii, h0)
            if not self.output_has_agent_dim:
                output = output[..., 0, :]
        else:  # global-state critic: one GRU per agent, or one shared GRU
            zeros = lambda: torch.zeros(B, self.n_layers, self.hidden_size, device=input.device)
            if self.share_params:
                h0 = chunk_h0[:, 0] if chunk_h0 is not None else zeros()
                output = self.gru[0](input, is_init, h0)[0]            # [B, T, H]
            else:
                outs = []
                for i, net in enumerate(self.gru):
                    h0 = chunk_h0[:, i] if chunk_h0 is not None else zeros()
                    outs.append(net(input, is_init, h0)[0])
                output = torch.stack(outs, dim=-2)                     # [B, T, A, H]
        if record:   # always stored with the group's agent dim: [B, T, n_agents, H]
            rec = (output.unsqueeze(-2).expand(*output.shape[:-1], self.n_agents, output.shape[-1])
                   if output.dim() == 3 else output)   # shared critic: same state for all agents
            tensordict.set(rec_key, rec.detach())
        if self.output_has_agent_dim:
            output = self.mlp.forward(output)
        else:
            output = (torch.stack([net(output) for net in self.mlp], dim=-2)
                      if not self.share_params else self.mlp[0](output))
        tensordict.set(self.out_key, output)
        return tensordict


@dataclass
class ChunkGruConfig(GruConfig):
    @staticmethod
    def associated_class():
        return ChunkGru


class FactoredCategorical(torch.distributions.Distribution):
    """Distribution over a joint discrete action a = move + sizes[0] * say (PettingZoo's
    encoding of a move+communicate action), built as independent categorical heads like
    onpolicy's MultiDiscrete ACTLayer. Logits: [..., sum(sizes)]. log_prob = sum of head
    log-probs; entropy = MEAN of head entropies (onpolicy: sum(dist_entropy)/len)."""

    arg_constraints = {}

    def __init__(self, logits, sizes=(5, 10)):
        self.sizes = tuple(int(x) for x in sizes)
        assert len(self.sizes) == 2, "two heads supported"
        l1, l2 = logits.split(list(self.sizes), dim=-1)
        self.heads = (torch.distributions.Categorical(logits=l1),
                      torch.distributions.Categorical(logits=l2))
        super().__init__(batch_shape=logits.shape[:-1], validate_args=False)

    def split(self, action):
        action = action.long()
        return action % self.sizes[0], action // self.sizes[0]

    def head_log_probs(self, action):
        return torch.stack([h.log_prob(a) for h, a in zip(self.heads, self.split(action))], -1)

    def log_prob(self, action):
        return self.head_log_probs(action).sum(-1)

    def entropy(self):
        return (self.heads[0].entropy() + self.heads[1].entropy()) / 2

    def sample(self, sample_shape=torch.Size()):
        return self.heads[0].sample(sample_shape) + self.sizes[0] * self.heads[1].sample(sample_shape)

    @property
    def mode(self):
        return self.heads[0].probs.argmax(-1) + self.sizes[0] * self.heads[1].probs.argmax(-1)

    @property
    def deterministic_sample(self):
        return self.mode


class ValueNorm:
    """Running return statistics, identical to onpolicy/utils/valuenorm.py (beta=0.99999,
    debiased, var clamped to >= 1e-2). A plain object, not an nn.Module, so the loss's
    functional parameter copies never include (and freeze) these statistics."""

    def __init__(self, beta=0.99999, epsilon=1e-5):
        self.beta, self.epsilon = beta, epsilon
        self.running_mean = torch.zeros(())
        self.running_mean_sq = torch.zeros(())
        self.debiasing_term = torch.zeros(())

    def mean_var(self):
        d = self.debiasing_term.clamp(min=self.epsilon)
        mean = self.running_mean / d
        var = (self.running_mean_sq / d - mean ** 2).clamp(min=1e-2)
        return mean, var

    @torch.no_grad()
    def update(self, x):
        x = x.detach().float().cpu()
        b = self.beta
        self.running_mean.mul_(b).add_(x.mean() * (1 - b))
        self.running_mean_sq.mul_(b).add_((x ** 2).mean() * (1 - b))
        self.debiasing_term.mul_(b).add_(1 - b)


class Denormalize(torch.nn.Module):
    """Critic head: normalised value -> return scale (onpolicy's value_normalizer.denormalize).
    GAE and the PPO loss therefore see values on the return scale, as in onpolicy."""

    def __init__(self, value_norm):
        super().__init__()
        self.__dict__["value_norm"] = value_norm  # not registered as a submodule/buffer

    def forward(self, value):
        mean, var = self.value_norm.mean_var()
        return value * var.sqrt().to(value) + mean.to(value)


class OnpolicyClipPPOLoss(ClipPPOLoss):
    """ClipPPOLoss whose critic loss is computed in normalised-value space, as onpolicy does.

    onpolicy: v_hat = critic output (normalised), loss = 0.5*(normalize(R) - v_hat)^2, value
    clip |v_hat - v_hat_old| <= 0.2. With V = sigma*v_hat + mu this equals
    0.5*(R - V)^2 / sigma^2 with clip |V - V_old| <= 0.2*sigma, which is what this computes
    (critic_coef 0.5 * l2 loss, divided by var; clip_value set to 0.2*sigma). Statistics
    are updated with each mini-batch's returns before the loss, like onpolicy's
    cal_value_loss.
    """

    value_norm = None        # set via set_value_norm
    factored_logits_key = None   # set via set_factored for multi-head (MultiDiscrete) actions

    def set_value_norm(self, value_norm, clip):
        self.__dict__["value_norm"] = value_norm
        self.__dict__["base_clip"] = clip

    def set_factored(self, logits_key):
        self.__dict__["factored_logits_key"] = logits_key

    def _factored_objective(self, tensordict, out, old_logits):
        """onpolicy r_mappo with a MultiDiscrete action: per-head importance ratios, each
        clipped separately, summed over heads; entropy = mean over heads. `old_logits` are the
        collection-time logits, read before anything evaluates the current policy (evaluating
        it writes the new logits into the same tensordict key)."""
        with self.actor_network_params.to_module(self.actor_network):
            dist = self.actor_network.get_dist(tensordict.clone(False))
        action = tensordict.get(self.tensor_keys.action)
        old = FactoredCategorical(old_logits, dist.sizes)
        lp_new = dist.head_log_probs(action)                       # [..., 2]
        lp_old = old.head_log_probs(action).detach()
        adv = tensordict.get(self.tensor_keys.advantage)           # [..., 1]
        ratio = torch.exp(lp_new - lp_old)
        eps = float(self.clip_epsilon)
        surr = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
        out.set("loss_objective", -surr.sum(-1).mean())
        entropy = dist.entropy().mean()
        out.set("entropy", entropy.detach())
        out.set("loss_entropy", -self.entropy_coeff * entropy)
        return out

    def forward(self, tensordict):
        old_logits = (tensordict.get(self.factored_logits_key).detach().clone()
                      if self.factored_logits_key is not None else None)
        if self.value_norm is not None:
            self.value_norm.update(tensordict.get(self.tensor_keys.value_target))
            _, var = self.value_norm.mean_var()
            self.clip_value.fill_(float(self.base_clip * var.sqrt()))
        out = super().forward(tensordict)
        if self.value_norm is not None:
            out.set("loss_critic", out.get("loss_critic") / var.to(out.get("loss_critic")))
        if self.factored_logits_key is not None:
            out = self._factored_objective(tensordict, out, old_logits)
        return out


class OnpolicyMappo(Mappo):
    """MAPPO with onpolicy's advantage normalisation, clipped value loss and (optionally)
    ValueNorm (onpolicy default: use_valuenorm=True)."""

    def __init__(self, value_norm=True, adv_norm=True, chunk_length=0,
                 factored_action_sizes=None, **kwargs):
        self.value_norm = value_norm
        self.adv_norm = adv_norm
        self.chunk_length = chunk_length
        self.factored_action_sizes = tuple(factored_action_sizes) if factored_action_sizes else None
        self._value_norms = {}
        super().__init__(**kwargs)

    # ---- onpolicy-style recurrent mini-batches (data_chunk_length) ----
    def _chunking(self):
        T = -(-self.experiment_config.collected_frames_per_batch(True)
              // self.experiment_config.n_envs_per_worker(True))
        return self.has_rnn and 0 < self.chunk_length < T

    def get_replay_buffer(self, group, transforms=None):
        if not self._chunking():
            return super().get_replay_buffer(group, transforms)
        L = self.chunk_length
        frames = self.experiment_config.collected_frames_per_batch(True)
        assert frames % L == 0, "frames per batch must be divisible by the chunk length"
        n_chunks = frames // L
        n_mb = -(-frames // self.experiment_config.train_minibatch_size(True))
        return TensorDictReplayBuffer(
            storage=LazyTensorStorage(n_chunks, device=self.device),
            sampler=SamplerWithoutReplacement(),
            batch_size=n_chunks // n_mb,            # onpolicy: data_chunks // num_mini_batch
            transform=Compose(*transforms) if transforms is not None else None,
        )

    @torch.no_grad()
    def process_batch(self, group, batch):
        batch = super().process_batch(group, batch)   # GAE on full 25-step episodes
        # onpolicy (r_mappo.train) normalises advantages once over the whole batch of each
        # agent, before splitting it into mini-batches: (A - nanmean) / (nanstd + 1e-5).
        # torchrl would normalise inside every mini-batch instead (differs for D, E).
        if self.adv_norm:
            adv = batch.get((group, "advantage"))
            batch.set((group, "advantage"), (adv - adv.mean()) / (adv.std(correction=0) + 1e-5))
        if not self._chunking():
            return batch
        L = self.chunk_length
        nets = {"actor": self.get_policy_for_loss(group),
                "critic": self.get_loss_and_updater(group)[0].critic_network}
        grus = []
        for role, net in nets.items():
            for m in net.modules():
                if isinstance(m, ChunkGru):
                    m.role = role
                    grus.append(m)
        nets = list(nets.values())
        for g in grus:
            g.record = True
        try:
            outs = [net(batch.clone()) for net in nets]   # current (= collection) weights
        finally:
            for g in grus:
                g.record = False
        is_init = batch.get("is_init")                    # [B, T, 1]
        B, T = batch.shape
        for g in grus:
            h0_key, rec_key = g._keys()
            src = outs[0] if g.role == "actor" else outs[1]
            out = src.get(rec_key)                          # [B, T, A, H] = h_t
            prev = torch.cat([torch.zeros_like(out[:, :1]), out[:, :-1]], dim=1)
            reset = is_init.unsqueeze(-2).expand_as(prev[..., :1])
            h_in = torch.where(reset, torch.zeros_like(prev), prev).unsqueeze(-2)  # [B,T,A,1,H]
            batch.set(h0_key, h_in)
        # onpolicy flattens env-major (env0 t0..T-1, env1 ...) and cuts chunks of L steps;
        # chunks may span episodes, the GRU resets at is_init inside a chunk
        n = B * T
        assert n % L == 0
        return batch.reshape(n).reshape(n // L, L)

    def get_critic(self, group):
        critic = super().get_critic(group)
        if not self.value_norm:
            return critic
        vn = self._value_norms.setdefault(group, ValueNorm())
        denorm = TensorDictModule(
            Denormalize(vn),
            in_keys=[(group, "state_value")],
            out_keys=[(group, "state_value")],
        )
        return TensorDictSequential(critic, denorm)

    def _get_policy_for_loss(self, group, model_config, continuous):
        if continuous or not self.factored_action_sizes:
            return super()._get_policy_for_loss(group, model_config, continuous)
        # onpolicy MultiDiscrete actor: one logit per head option, factored distribution
        n_agents = len(self.group_map[group])
        n = self.action_spec[group, "action"].space.n
        sizes = self.factored_action_sizes
        assert sizes[0] * sizes[1] == n, f"factored sizes {sizes} do not match {n} actions"
        logits_shape = [*self.action_spec[group, "action"].shape, sum(sizes)]
        actor_module = model_config.get_model(
            input_spec=Composite({group: self.observation_spec[group].clone().to(self.device)}),
            output_spec=Composite({group: Composite({"logits": Unbounded(shape=logits_shape)},
                                                    shape=(n_agents,))}),
            agent_group=group, input_has_agent_dim=True, n_agents=n_agents, centralised=False,
            share_params=self.experiment_config.share_policy_params, device=self.device,
            action_spec=self.action_spec,
        )
        return ProbabilisticActor(
            module=actor_module, spec=self.action_spec[group, "action"],
            in_keys=[(group, "logits")], out_keys=[(group, "action")],
            distribution_class=FactoredCategorical, distribution_kwargs={"sizes": sizes},
            return_log_prob=True, log_prob_key=(group, "log_prob"),
        )

    def _get_loss(self, group, policy_for_loss, continuous):
        loss_module = OnpolicyClipPPOLoss(
            actor=policy_for_loss,
            critic=self.get_critic(group),
            clip_epsilon=self.clip_epsilon,
            entropy_coeff=self.entropy_coef,
            critic_coeff=self.critic_coef,
            loss_critic_type=self.loss_critic_type,
            normalize_advantage=False,   # done per batch in process_batch, as onpolicy
            clip_value=float(self.clip_epsilon),
        )
        loss_module.set_keys(
            reward=(group, "reward"),
            action=(group, "action"),
            done=(group, "done"),
            terminated=(group, "terminated"),
            advantage=(group, "advantage"),
            value_target=(group, "value_target"),
            value=(group, "state_value"),
            sample_log_prob=(group, "log_prob"),
        )
        loss_module.make_value_estimator(
            ValueEstimators.GAE, gamma=self.experiment_config.gamma, lmbda=self.lmbda
        )
        if self.value_norm:
            loss_module.set_value_norm(self._value_norms[group], float(self.clip_epsilon))
        if self.factored_action_sizes and not continuous:
            loss_module.set_factored((group, "logits"))
        return loss_module, False


@dataclass
class OnpolicyMappoConfig(MappoConfig):
    value_norm: bool = True
    adv_norm: bool = True
    chunk_length: int = 0
    factored_action_sizes: Optional[Sequence[int]] = None

    @staticmethod
    def associated_class():
        return OnpolicyMappo


class PerEnvSeedPettingZoo(PettingZooClass):
    """PettingZoo task whose envs each get their own seed, like onpolicy's
    make_train_env (env.seed(seed + rank * 1000)).

    BenchMARL builds the 128 training envs as SerialEnv(128, env_func), and env_func creates
    every env with the *same* seed. MPE draws random numbers only at reset, so all 128 envs
    then start every episode from the identical state, and each update learns from a single
    task instead of 128 different ones. Here the n-th env created by a factory gets
    seed + n * 1000.
    """

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        base = super().get_env_fun
        rank = itertools.count()

        def make_env():
            env_seed = None if seed is None else seed + next(rank) * 1000
            return base(num_envs, continuous_actions, env_seed, device)()

        return make_env


class TruncationAsTermination(Callback):
    """onpolicy MPE sets done=True at episode_length and masks the bootstrap value
    (use_proper_time_limits=False). Mirror that: terminated := done."""

    def on_batch_collected(self, batch):
        nxt = batch.get("next")
        for group in self.experiment.group_map.keys():
            if (group, "done") in nxt.keys(True):
                nxt.set((group, "terminated"), nxt.get((group, "done")).clone())
        if "done" in nxt.keys():
            nxt.set("terminated", nxt.get("done").clone())


ACTIVATIONS = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}


class LNLinear(torch.nn.Module):
    """LayerNorm on the input, then Linear. Used as the MLP layer class it reproduces
    onpolicy's input feature normalisation (use_feature_normalization) and, as the GRU's
    output head, the LayerNorm onpolicy's RNNLayer applies after the GRU."""

    def __init__(self, in_features, out_features, device=None, **kwargs):
        super().__init__()
        self.norm = torch.nn.LayerNorm(in_features, device=device)
        self.linear = torch.nn.Linear(in_features, out_features, device=device, **kwargs)

    def forward(self, x):
        return self.linear(self.norm(x))


def onpolicy_model_config(activation, gru_config_cls, blocks=None):
    """onpolicy's rmappo network (MLPBase + RNNLayer) exactly: LN(obs) -> [Linear -> act -> LN]
    x 2 (fc1 + layer_N=1 fc2), then GRU(64) -> LN -> output layer. The activation lives inside
    the block. Also used for the QMIX/MADDPG baselines so all algorithms share one network."""
    mlp = MlpConfig(
        num_cells=[HIDDEN],
        layer_class=(blocks or ONPOLICY_BLOCKS)[activation],
        activation_class=torch.nn.Identity,
    )
    gru = gru_config_cls(
        hidden_size=HIDDEN, n_layers=1, bias=True, dropout=0.0, compile=False,
        mlp_num_cells=[], mlp_layer_class=LNLinear,
        mlp_activation_class=ACTIVATIONS[activation],
    )
    return SequenceModelConfig(model_configs=[mlp, gru], intermediate_sizes=[HIDDEN])


@torch.no_grad()
def onpolicy_init_(module, activation, out_gain):
    """In-place init matching onpolicy (use_orthogonal=True): hidden Linear weights
    orthogonal with gain calculate_gain(activation), GRU weights orthogonal (gain 1), output
    layer orthogonal with `out_gain` (actor: --gain 0.01, critic: 1), all biases 0,
    LayerNorms untouched. BenchMARL's multi-agent layers store weights with a leading agent
    dim, which is initialised per agent."""
    hidden_gain = torch.nn.init.calculate_gain(activation)
    for name, p in module.named_parameters():
        if name.endswith("bias") or "bias_" in name:
            p.zero_()
            continue
        if "norm" in name or p.dim() < 2:     # LayerNorms (onpolicy blocks / LNLinear)
            continue
        multi = p.dim() == 3                  # per-agent stacked weights [n_agents, out, in]
        if "grus" in name:
            gain = 1.0
        elif ".module.1.mlp." in name:        # head after the GRU = output layer
            gain = out_gain
        else:
            gain = hidden_gain
        for w in (p if multi else [p]):
            torch.nn.init.orthogonal_(w, gain=gain)


def use_onpolicy_landmark_spawn(scenario_cls, factor):
    """onpolicy draws landmark positions from factor * U(-1, 1) (factor 0.8 for spread,
    reference and tag's obstacles); PettingZoo draws them from U(-1, 1) (tag: U(-0.9, 0.9)).
    Rescale the landmarks after PettingZoo's reset, which gives exactly onpolicy's spawn
    distribution while keeping PettingZoo's random-number stream."""
    if getattr(scenario_cls, "_onpolicy_spawn", None) is not None:
        return
    original = scenario_cls.reset_world

    def reset_world(self, world, np_random):
        original(self, world, np_random)
        for lm in world.landmarks:
            if not getattr(lm, "boundary", False):
                lm.state.p_pos = lm.state.p_pos * factor

    scenario_cls.reset_world = reset_world
    scenario_cls._onpolicy_spawn = factor


def use_onpolicy_reference_reward():
    """PettingZoo simple_reference rewards -dist (sqrt); onpolicy's scenario uses -dist^2.
    Patch the scenario to -dist^2; with local_ratio=0 every agent then receives the mean of
    both agents' rewards = 1/2 of onpolicy's shared sum (same 2x factor as comm)."""
    import numpy as np
    from pettingzoo.mpe.simple_reference.simple_reference import Scenario

    def reward(self, agent, world):
        if agent.goal_a is None or agent.goal_b is None:
            return 0.0
        return -float(np.sum(np.square(agent.goal_a.state.p_pos - agent.goal_b.state.p_pos)))

    Scenario.reward = reward
    use_onpolicy_landmark_spawn(Scenario, 0.8)   # onpolicy: 0.8 * U(-1, 1)


def use_onpolicy_spread_reward():
    """onpolicy simple_spread: agent reward = -sum_l min_a dist(a, l) - (#agents it collides
    with, INCLUDING itself, i.e. a constant -1), and every agent receives the SUM over agents.
    PettingZoo: global = -sum_l min dist, local = -collisions excluding self, mixed by
    local_ratio. Patch global_reward to the mean over agents of onpolicy's agent reward; with
    local_ratio=0 every agent then gets exactly 1/N of onpolicy's reward (N=3: multiply by 3)."""
    import numpy as np
    from pettingzoo.mpe.simple_spread.simple_spread import Scenario

    def onpolicy_agent_reward(self, agent, world):
        rew = 0.0
        for lm in world.landmarks:
            rew -= min(np.sqrt(np.sum(np.square(a.state.p_pos - lm.state.p_pos))) for a in world.agents)
        if agent.collide:
            for a in world.agents:
                if self.is_collision(a, agent):     # includes a == agent, as onpolicy does
                    rew -= 1
        return rew

    def global_reward(self, world):
        return float(np.mean([onpolicy_agent_reward(self, a, world) for a in world.agents]))

    Scenario.global_reward = global_reward
    use_onpolicy_landmark_spawn(Scenario, 0.8)   # onpolicy: 0.8 * U(-1, 1)


def use_onpolicy_physics():
    """Make PettingZoo's MPE integrate like onpolicy's MPE core: damp, add force, clip
    speed, *then* move with the new velocity. PettingZoo moves first with the old velocity,
    so every action takes effect one step later than in onpolicy. Patches the class, so
    it applies to all envs in this process (SerialEnv; not ParallelEnv subprocesses)."""
    import numpy as np
    from pettingzoo.mpe._mpe_utils.core import World

    def integrate_state(self, p_force):
        for i, entity in enumerate(self.entities):
            if not entity.movable:
                continue
            entity.state.p_vel = entity.state.p_vel * (1 - self.damping)
            if p_force[i] is not None:
                entity.state.p_vel += (p_force[i] / entity.mass) * self.dt
            if entity.max_speed is not None:
                speed = np.sqrt(np.square(entity.state.p_vel[0]) + np.square(entity.state.p_vel[1]))
                if speed > entity.max_speed:
                    entity.state.p_vel = entity.state.p_vel / speed * entity.max_speed
            entity.state.p_pos += entity.state.p_vel * self.dt

    World.integrate_state = integrate_state


def build(task, ppo_epoch, num_mini_batch, seed, max_frames, save_folder, loggers,
          device, parallel, share_policy, project_name, activation="relu", value_norm=True,
          onpolicy_net=True, onpolicy_physics=True, onpolicy_init=True, chunk_length=10,
          factored_action_sizes=None, adv_norm=True):
    assert FRAMES_PER_BATCH % num_mini_batch == 0
    if onpolicy_physics:
        assert not parallel, "onpolicy_physics patches the class in this process only"
        use_onpolicy_physics()
    task = PerEnvSeedPettingZoo(name=task.name, config=task.config)
    task.config["max_cycles"] = EPISODE_LENGTH

    algo = OnpolicyMappoConfig(**vars(MappoConfig.get_from_yaml()))
    algo.share_param_critic = share_policy
    algo.clip_epsilon = 0.2
    algo.entropy_coef = 0.01
    algo.critic_coef = 0.5
    algo.loss_critic_type = "l2"
    algo.lmbda = 0.95
    algo.minibatch_advantage = False
    algo.value_norm = value_norm
    algo.adv_norm = adv_norm
    algo.chunk_length = chunk_length
    algo.factored_action_sizes = factored_action_sizes

    if onpolicy_net:
        model = onpolicy_model_config(activation, ChunkGruConfig)
    else:  # previous BenchMARL-style net: Linear -> LN -> act, Linear
        mlp = MlpConfig(
            num_cells=[HIDDEN],
            layer_class=torch.nn.Linear,
            activation_class=ACTIVATIONS[activation],
            norm_class=torch.nn.LayerNorm,
            norm_kwargs={"normalized_shape": HIDDEN},
        )
        gru = ChunkGruConfig(
            hidden_size=HIDDEN, n_layers=1, bias=True, dropout=0.0, compile=False,
            mlp_num_cells=[], mlp_layer_class=torch.nn.Linear,
            mlp_activation_class=ACTIVATIONS[activation],
        )
        model = SequenceModelConfig(model_configs=[mlp, gru], intermediate_sizes=[HIDDEN])

    exp = ExperimentConfig.get_from_yaml()
    exp.sampling_device = device
    exp.train_device = device
    exp.buffer_device = device
    exp.share_policy_params = share_policy
    exp.prefer_continuous_actions = False
    exp.parallel_collection = parallel
    exp.gamma = 0.99
    exp.lr = 7e-4
    exp.adam_eps = 1e-5
    exp.clip_grad_norm = True
    exp.clip_grad_val = 10.0
    exp.max_n_iters = None
    exp.max_n_frames = max_frames
    exp.on_policy_collected_frames_per_batch = FRAMES_PER_BATCH
    exp.on_policy_n_envs_per_worker = N_ROLLOUT_THREADS
    exp.on_policy_n_minibatch_iters = ppo_epoch
    exp.on_policy_minibatch_size = FRAMES_PER_BATCH // num_mini_batch
    exp.evaluation = True
    exp.render = False
    exp.evaluation_interval = FRAMES_PER_BATCH * 20  # every 20 updates
    exp.evaluation_episodes = 32
    exp.loggers = loggers
    exp.project_name = project_name
    exp.save_folder = save_folder
    exp.checkpoint_at_end = True
    exp.exclude_buffer_from_checkpoint = True   # the rollout buffer is most of the file

    experiment = Experiment(
        task=task,
        algorithm_config=algo,
        model_config=model,
        critic_model_config=model,
        seed=seed,
        config=exp,
        callbacks=[TruncationAsTermination()],
    )
    if onpolicy_init:
        for group in experiment.group_map:
            # the policy and critic share storage with the loss's parameters and the
            # collector's policy, so in-place init reaches training and collection
            onpolicy_init_(experiment.group_policies[group], activation, out_gain=0.01)
            onpolicy_init_(experiment.losses[group].critic_network, activation, out_gain=1.0)
    return experiment


def base_parser(default_out):
    p = argparse.ArgumentParser()
    p.add_argument("--ppo_epoch", type=int, default=15)
    p.add_argument("--num_mini_batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_env_steps", type=int, default=2_000_000)
    p.add_argument("--save_folder", type=str, default=os.path.join(RESULTS_DIR, default_out))
    p.add_argument("--loggers", type=str, nargs="*", default=["csv"],
                   help="any of csv wandb tensorboard")
    p.add_argument("--n_training_threads", type=int, default=1,
                   help="torch threads, as onpolicy --n_training_threads 1")
    p.add_argument("--activation", choices=sorted(ACTIVATIONS), default="relu",
                   help="hidden activation: relu = onpolicy default (train_mpe_comm.sh), "
                        "tanh = onpolicy with --use_ReLU")
    # Each of these matches the onpolicy implementation; all are on by default. Only
    # together do they reproduce onpolicy's comm learning curve (see README).
    p.add_argument("--no_value_norm", action="store_true",
                   help="disable ValueNorm (onpolicy use_valuenorm); on by default")
    p.add_argument("--no_adv_norm", action="store_true",
                   help="disable advantage normalisation (onpolicy always normalises; this is an ablation)")
    p.add_argument("--onpolicy_net", action=argparse.BooleanOptionalAction, default=True,
                   help="input LayerNorm and post-GRU LayerNorm as in onpolicy")
    p.add_argument("--onpolicy_physics", action=argparse.BooleanOptionalAction, default=True,
                   help="onpolicy's MPE integration order (no 1-step action delay)")
    p.add_argument("--onpolicy_init", action=argparse.BooleanOptionalAction, default=True,
                   help="onpolicy's orthogonal init (action layer gain 0.01, zero biases)")
    p.add_argument("--data_chunk_length", type=int, default=10,
                   help="train the GRU on chunks of this many steps starting from the "
                        "collection-time hidden state, as onpolicy (default 10); "
                        "0 = full episodes from a zero state (plain BenchMARL)")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--parallel_collection", action="store_true",
                   help="step the 128 PettingZoo envs in subprocesses")
    return p


COMPLETE_MARKER = "RUN COMPLETE"


def flush_to_disk(folder):
    """Force every file the run wrote (CSV scalars, marl-eval json, checkpoints, logs) out of
    the OS write cache onto the disk, so nothing is lost or late on network/cloud mounts."""
    sys.stdout.flush()
    sys.stderr.flush()
    n = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                fd = os.open(os.path.join(root, name), os.O_RDONLY)
                try:
                    os.fsync(fd)
                    n += 1
                finally:
                    os.close(fd)
            except OSError:
                pass
    if hasattr(os, "sync"):
        os.sync()
    return n


def run(task, args, share_policy, project_name, factored_action_sizes=None):
    torch.set_num_threads(args.n_training_threads)
    save_folder = os.path.abspath(args.save_folder)
    os.makedirs(save_folder, exist_ok=True)
    experiment = build(task, args.ppo_epoch, args.num_mini_batch, args.seed, args.num_env_steps,
                       save_folder, args.loggers, args.device,
                       args.parallel_collection, share_policy, project_name, args.activation,
                       not args.no_value_norm, args.onpolicy_net, args.onpolicy_physics,
                       args.onpolicy_init, args.data_chunk_length, factored_action_sizes,
                       adv_norm=not args.no_adv_norm)
    experiment.run()          # also closes the loggers and writes the final checkpoint
    n = flush_to_disk(save_folder)
    # last line of train.log; the sweep scripts only count a run as finished if it is there
    print(f"{COMPLETE_MARKER}: {n} result files flushed to disk in {save_folder}", flush=True)
