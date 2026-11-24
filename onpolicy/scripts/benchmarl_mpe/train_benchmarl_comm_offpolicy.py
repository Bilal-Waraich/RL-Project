"""QMIX or MADDPG on MPE simple_speaker_listener (comm), set up exactly like the MAPPO comm runs.

Shared with train_benchmarl_comm.py (MAPPO):
  * environment: onpolicy's MPE physics, per-env seeds, 25-step episodes treated as terminal,
    128 envs x 25 steps (3200 frames) per collection, 2M env steps;
  * network: onpolicy's rmappo network, LN(obs) -> [Linear -> Tanh -> LN] x 2 -> GRU(64) ->
    LN -> output, with onpolicy's orthogonal init (hidden gain 5/3, output gain 0.01 for the
    policy / Q-network and 1 for the MADDPG critic, zero biases); --activation relu switches both;
  * optimiser: Adam, lr 7e-4, eps 1e-5, gradient-norm clip 10, gamma 0.99;
  * inputs: each agent's policy / Q-network sees only its own observation, the critic (MADDPG)
    and mixer (QMIX) the global state, as MAPPO's critic;
  * evaluation: every 20 collections, 32 episodes, greedy actions; BenchMARL reward scale
    (multiply by 2 for onpolicy's).
Being recurrent, the replay buffer stores whole 25-step episodes and trains on them from a zero
hidden state, as the original recurrent QMIX/MADDPG implementations do. Off-policy settings
with no MAPPO counterpart: buffer 5000 episodes, 32 episodes per gradient step, gradient
steps per collection of 128 episodes 25 (QMIX) / 100 (MADDPG), soft target updates (tau 0.005), epsilon (QMIX) / Gaussian noise
(MADDPG) annealed over the first 500k frames. QMIX uses fewer gradient steps because at 100
(each stored step replayed ~25 times) its state-conditioned mixer overfits rarely seen states
and Q_tot diverges (|Q_tot| in the hundreds by 0.2M frames, TD loss growing to 1e10-1e20, return
collapsing), while the agents' Qs stay bounded; at 25 it is stable.

Joint group (default, as in the original algorithms): BenchMARL centralises only *within* an
agent group, and PettingZoo's speaker and listener differ in observation size (3 vs 11) and
action count (3 vs 5). JointSpeakerListener pads them to one shape so both agents form ONE
group, without changing what any network sees:
  * the speaker's observation is padded to 11 with NaN, and the first layer's input LayerNorm
    ignores NaN entries and zeroes them before the Linear layer, so the speaker's network
    computes exactly what it would on its 3-dim observation (MAPPO's speaker network);
  * discrete actions: Discrete(5) for both, with an action mask hiding the speaker's 2 extra
    actions (QMIX never picks them); continuous: the speaker's 2 extra action dims are ignored;
  * the global state (concatenation of the real observations) is unchanged.
QMIX then mixes both agents' Qs into Q_tot with a state-conditioned monotonic mixer trained on
the team reward, and each MADDPG critic is Q_i(state, a_speaker, a_listener), as in the papers.
--separate_groups restores BenchMARL's default grouping (QMIX ~ independent Q-learning,
MADDPG critics without the other agent's action).

Actions are discrete for both, as in the MAPPO paper's benchmark. QMIX acts greedily on its Qs
(epsilon-greedy exploration). MADDPG uses the Gumbel-softmax actor of the original MADDPG
(Lowe et al. 2017) and the MAPPO authors' off-policy code: the actor outputs logits, actions are
hard one-hot Gumbel-softmax samples (straight-through gradient into the critic), greedy argmax
at evaluation, and the speaker's 2 padding actions are masked out. --continuous_maddpg restores
BenchMARL's continuous-action MADDPG, which plays an easier task (diagonal, graded moves and
real-valued messages; a lookahead planner gains ~+1.7 return, ~+3.5 on onpolicy's scale).
"""
import argparse
import os

import torch
from benchmarl.algorithms import MaddpgConfig, QmixConfig
from benchmarl.algorithms.maddpg import Maddpg
from benchmarl.algorithms.qmix import Qmix
from tensordict import TensorDict
from torchrl.objectives import QMixerLoss
from torchrl.objectives.utils import distance_loss
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.data import Composite, Unbounded
from torchrl.envs.utils import ExplorationType, exploration_type, set_exploration_type
from torchrl.modules import EGreedyModule
from torchrl.objectives import DDPGLoss, ValueEstimators
from torchrl.objectives.utils import _reduce
from benchmarl.environments import PettingZooTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.gru import GruConfig
from benchmarl.models.mlp import MlpConfig
from benchmarl.models.common import SequenceModelConfig

import gymnasium
import numpy as np
from pettingzoo.utils.env import ParallelEnv
from torchrl.envs.libs.pettingzoo import PettingZooWrapper

from onpolicy_mappo import (COMPLETE_MARKER, EPISODE_LENGTH, FRAMES_PER_BATCH, N_ROLLOUT_THREADS,
                            RESULTS_DIR, PerEnvSeedPettingZoo, TruncationAsTermination,
                            _OnpolicyBlock, flush_to_disk, onpolicy_init_,
                            onpolicy_model_config, use_onpolicy_physics)


OBS_DIM, N_ACT = 11, 5          # listener's sizes; the speaker (3 obs, 3 actions) is padded


class _PaddedOnpolicyBlock(_OnpolicyBlock):
    """onpolicy block whose input LayerNorm skips NaN padding: mean/variance over the real
    entries only, padded entries set to 0 before the Linear layer. For an input without NaN this
    is exactly LayerNorm; for the speaker's NaN-padded observation it equals LayerNorm on the
    3 real entries, so its network computes the same function as on the unpadded input."""

    def forward(self, x):
        norm = self.feature_norm
        if isinstance(norm, torch.nn.LayerNorm):
            valid = ~torch.isnan(x)
            n = valid.sum(-1, keepdim=True).clamp_min(1)
            x0 = torch.where(valid, x, torch.zeros_like(x))
            mean = x0.sum(-1, keepdim=True) / n
            var = torch.where(valid, (x0 - mean) ** 2, torch.zeros_like(x)).sum(-1, keepdim=True) / n
            xn = (x0 - mean) / torch.sqrt(var + norm.eps) * norm.weight + norm.bias
            x = torch.where(valid, xn, torch.zeros_like(xn))
        return self.post_norm(self.activation(self.linear(x)))


class PaddedBlockReLU(_PaddedOnpolicyBlock):
    act = torch.nn.ReLU


class PaddedBlockTanh(_PaddedOnpolicyBlock):
    act = torch.nn.Tanh


PADDED_BLOCKS = {"relu": PaddedBlockReLU, "tanh": PaddedBlockTanh}


class JointSpeakerListener(ParallelEnv):
    """PettingZoo speaker-listener with both agents padded to the listener's spaces."""

    def __init__(self, env, continuous):
        self.env, self.continuous = env, continuous
        self.possible_agents = list(env.possible_agents)
        self.metadata = env.metadata
        self.render_mode = None
        self._obs_space = gymnasium.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self._act_space = (gymnasium.spaces.Box(0.0, 1.0, (N_ACT,), np.float32) if continuous
                           else gymnasium.spaces.Discrete(N_ACT))
        self._n_act = {a: (env.action_space(a).shape[0] if continuous else env.action_space(a).n)
                       for a in self.possible_agents}

    @property
    def agents(self):
        return self.env.agents

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def _pad(self, obs):
        out = {}
        for a, o in obs.items():
            p = np.full(OBS_DIM, np.nan, dtype=np.float32)    # see _PaddedOnpolicyBlock
            p[: len(o)] = o
            out[a] = p
        return out

    def _infos(self, infos):
        if self.continuous:
            return infos
        out = {}
        for a in self.possible_agents:
            mask = np.zeros(N_ACT, dtype=np.int8)
            mask[: self._n_act[a]] = 1
            out[a] = dict(infos.get(a, {}), action_mask=mask)
        return out

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        return self._pad(obs), self._infos(infos)

    def step(self, actions):
        real = {}
        for a, act in actions.items():
            n = self._n_act[a]
            real[a] = (np.asarray(act, dtype=np.float32)[:n] if self.continuous
                       else min(int(act), n - 1))     # masked, so always < n anyway
        obs, rew, term, trunc, infos = self.env.step(real)
        return self._pad(obs), rew, term, trunc, self._infos(infos)

    def state(self):
        return self.env.state()

    def render(self):
        return None

    def close(self):
        self.env.close()


class GumbelOneHot(torch.nn.Module):
    """logits (+ action mask) -> hard one-hot action. Training / collection: Gumbel-softmax sample
    with a straight-through gradient (torch gumbel_softmax(hard=True), tau 1); evaluation with
    deterministic actions: argmax."""

    def forward(self, logits, mask=None):
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -1e9)
        if exploration_type() in (ExplorationType.DETERMINISTIC, ExplorationType.MODE):
            return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
        return torch.nn.functional.gumbel_softmax(logits, tau=1.0, hard=True)


class DoubleQMixerLoss(QMixerLoss):
    """QMIX loss with double Q-learning (pymarl's QMIX default, double_q: True): the next action
    is the online network's greedy (masked) choice, valued by the target agent networks and the
    target mixer. Plain QMIX takes the max of the target network itself, which overestimates;
    here that overestimation made Q_tot positive (rewards are all negative) and diverge."""

    gamma = 0.99
    reward_norm_buffer = None    # authors' --use_reward_normalization (see GumbelDDPGLoss)

    def _next_step_values(self, tensordict, params):
        """Agent Q-values at s_{t+1} for every t, with the GRU run over the WHOLE episode from
        its first step (obs_0 .. obs_T), as the authors' recurrent QMIX does. Running the network
        on the 'next' observations alone would restart the GRU from a zero hidden state at step 1,
        so the target's hidden state at t+1 would not match the online network's."""
        net = self.local_value_network
        in_keys = [k for k in net.in_keys]
        cur = tensordict.select(*in_keys, strict=False)
        last = tensordict.get("next")[..., -1:].select(*in_keys, strict=False)
        ext = torch.cat([cur, last], dim=-1)               # [B, T+1]
        with params.to_module(net):
            net(ext)
        return ext[..., 1:]                                # Q / greedy action at s_{t+1}

    def forward(self, tensordict):
        keys = self.tensor_keys
        td = tensordict.clone(False)
        with self.local_value_network_params.to_module(self.local_value_network):
            self.local_value_network(td)
        action = tensordict.get(keys.action)
        action_value = td.get(keys.action_value)
        if action.shape != action_value.shape:
            action = action.unsqueeze(-1)
        td.set(keys.local_value, torch.gather(action_value, -1, action))
        with self.mixer_network_params.to_module(self.mixer_network):
            self.mixer_network(td)
        pred = td.get(keys.global_value).squeeze(-1)

        with torch.no_grad():
            best = self._next_step_values(tensordict, self.local_value_network_params).get(
                keys.action)                                       # online greedy, masked
            target_av = self._next_step_values(
                tensordict, self.target_local_value_network_params).get(keys.action_value)
            nxt = tensordict.get("next").clone(False)              # next state for the mixer
            if best.shape != target_av.shape:
                best = best.unsqueeze(-1)
            nxt.set(keys.local_value, torch.gather(target_av, -1, best))
            with self.target_mixer_network_params.to_module(self.mixer_network):
                self.mixer_network(nxt)
            q_next = nxt.get(keys.global_value)
            reward = tensordict.get(("next", keys.reward))
            buf = self.reward_norm_buffer
            if buf is not None and len(buf):
                stored = buf.storage[: len(buf)].get(("next", keys.reward))
                reward = (reward - stored.mean()) / stored.std(correction=0).clamp_min(1e-8)
            terminated = tensordict.get(("next", keys.terminated))
            target = (reward + self.gamma * (~terminated).float() * q_next).squeeze(-1)
            tensordict.set(keys.priority, (pred - target).pow(2).unsqueeze(-1), inplace=True)
        loss = distance_loss(pred, target, self.loss_function)
        return TensorDict({"loss": loss.mean()}, [])


class DoubleQmix(Qmix):
    def _get_loss(self, group, policy_for_loss, continuous):
        base, delay = super()._get_loss(group, policy_for_loss, continuous)
        loss = DoubleQMixerLoss(policy_for_loss, self.get_mixer(group), delay_value=self.delay_value,
                                loss_function=self.loss_function,
                                action_space=self.action_spec[group, "action"])
        loss.set_keys(**{k: getattr(base.tensor_keys, k) for k in (
            "reward", "action", "done", "terminated", "action_value", "local_value",
            "global_value", "priority")})
        loss.gamma = self.experiment_config.gamma
        return loss, delay


class DoubleQmixConfig(QmixConfig):
    @staticmethod
    def associated_class():
        return DoubleQmix


class GumbelDDPGLoss(DDPGLoss):
    """DDPG loss for a Gumbel-softmax actor, plus the original MADDPG's logit regulariser:
    actor loss = -Q(s, a(o)) + p_reg * mean(logits^2), p_reg = 1e-3 (Lowe et al.'s code), which
    keeps the logits, and so the policy's randomness, from collapsing."""

    logits_key = None
    p_reg = 1e-3
    argmax_target = False        # authors' maddpg: target actions = argmax of the target actor
    reward_norm_buffer = None    # authors' --use_reward_normalization: replay buffer to take
                                 # the reward mean / std from

    def _normalised(self, tensordict):
        buf = self.reward_norm_buffer
        if buf is None or len(buf) == 0:
            return tensordict
        key = ("next", *self.tensor_keys.reward)
        stored = buf.storage[: len(buf)].get(key)
        mean, std = stored.mean(), stored.std(correction=0).clamp_min(1e-8)
        td = tensordict.clone(False)
        td.set(key, (tensordict.get(key) - mean) / std)
        return td

    def loss_value(self, tensordict):
        """torchrl's DDPG value loss, with optional reward standardisation by the replay
        buffer's statistics (off-policy repo rec/mlp buffers) and argmax target actions."""
        weights = self._maybe_get_priority_weight(tensordict)
        td_copy = tensordict.select(*self.value_network.in_keys, strict=False).detach()
        with self.value_network_params.to_module(self.value_network):
            self.value_network(td_copy)
        pred_val = td_copy.get(self.tensor_keys.state_action_value).squeeze(-1)
        mode = ExplorationType.DETERMINISTIC if self.argmax_target else ExplorationType.RANDOM
        with set_exploration_type(mode):
            target_value = self.value_estimator.value_estimate(
                self._normalised(tensordict), target_params=self._cached_target_params
            ).squeeze(-1)
        loss_value = distance_loss(pred_val, target_value, loss_function=self.loss_function)
        td_error = (pred_val - target_value).pow(2).detach()
        tensordict.set(self.tensor_keys.priority, td_error, inplace=True)
        with torch.no_grad():
            metadata = {"target_value_max": target_value.max(), "pred_value_max": pred_val.max()}
        return _reduce(loss_value, self.reduction, weights=weights), metadata

    def loss_actor(self, tensordict):
        weights = self._maybe_get_priority_weight(tensordict)
        td_copy = tensordict.select(*self.actor_in_keys, *self.value_exclusive_keys,
                                    strict=False).detach()
        with self.actor_network_params.to_module(self.actor_network):
            td_copy = self.actor_network(td_copy)
        with self._cached_detached_value_params.to_module(self.value_network):
            td_copy = self.value_network(td_copy)
        loss_actor = -td_copy.get(self.tensor_keys.state_action_value).squeeze(-1)
        loss_actor = _reduce(loss_actor, self.reduction, weights=weights)
        if self.p_reg:
            loss_actor = loss_actor + self.p_reg * td_copy.get(self.logits_key).pow(2).mean()
        return loss_actor, {}


class GumbelMaddpg(Maddpg):
    """BenchMARL MADDPG extended to discrete (one-hot) actions with a Gumbel-softmax actor.
    Class-level options (set by --authors_maddpg): eps_greedy adds annealed epsilon-greedy
    random actions on top of the Gumbel samples during collection; p_reg / argmax_target are
    copied into the loss."""

    eps_greedy = False
    p_reg = 1e-3
    argmax_target = False

    def _get_loss(self, group, policy_for_loss, continuous):
        if continuous:
            return super()._get_loss(group, policy_for_loss, True)
        loss = GumbelDDPGLoss(actor_network=policy_for_loss, value_network=self.get_value_module(group),
                              delay_value=self.delay_value, loss_function=self.loss_function)
        loss.logits_key = (group, "logits")
        loss.p_reg = self.p_reg
        loss.argmax_target = self.argmax_target
        loss.set_keys(state_action_value=(group, "state_action_value"), reward=(group, "reward"),
                      priority=(group, "td_error"), done=(group, "done"),
                      terminated=(group, "terminated"))
        loss.make_value_estimator(ValueEstimators.TD0, gamma=self.experiment_config.gamma)
        # torchrl runs losses in deterministic mode, which would make the actor take the
        # (gradient-free) argmax; MADDPG's actor update and target actions use Gumbel samples
        loss.deterministic_sampling_mode = ExplorationType.RANDOM
        return loss, True

    def _get_policy_for_loss(self, group, model_config, continuous):
        if continuous:
            return super()._get_policy_for_loss(group, model_config, continuous)
        n_agents = len(self.group_map[group])
        n_actions = self.action_spec[group, "action"].shape[-1]
        actor = model_config.get_model(
            input_spec=Composite({group: self.observation_spec[group].clone().to(self.device)}),
            output_spec=Composite({group: Composite(
                {"logits": Unbounded(shape=(n_agents, n_actions))}, shape=(n_agents,))}),
            agent_group=group, input_has_agent_dim=True, n_agents=n_agents, centralised=False,
            share_params=self.experiment_config.share_policy_params, device=self.device,
            action_spec=self.action_spec,
        )
        in_keys = [(group, "logits")]
        if self.action_mask_spec is not None:
            in_keys.append((group, "action_mask"))
        sampler = TensorDictModule(GumbelOneHot(), in_keys=in_keys, out_keys=[(group, "action")])
        return TensorDictSequential(actor, sampler)

    def _get_policy_for_collection(self, policy_for_loss, group, continuous):
        if continuous:
            return super()._get_policy_for_collection(policy_for_loss, group, continuous)
        if not self.eps_greedy:
            return policy_for_loss      # the Gumbel noise is the exploration
        greedy = EGreedyModule(
            annealing_num_steps=self.experiment_config.get_exploration_anneal_frames(self.on_policy),
            action_key=(group, "action"), spec=self.action_spec[(group, "action")],
            action_mask_key=(group, "action_mask") if self.action_mask_spec is not None else None,
            eps_init=self.experiment_config.exploration_eps_init,
            eps_end=self.experiment_config.exploration_eps_end, device=self.device)
        return TensorDictSequential(*policy_for_loss, greedy)


class GumbelMaddpgConfig(MaddpgConfig):
    @staticmethod
    def associated_class():
        return GumbelMaddpg

    @staticmethod
    def supports_discrete_actions():
        return True


class JointSpeakerListenerTask(PerEnvSeedPettingZoo):
    """Both agents in one group; per-env seeds as in onpolicy (seed + rank * 1000).
    one_hot_actions: one-hot instead of index actions (for the Gumbel-softmax MADDPG)."""

    one_hot_actions = False

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        import itertools
        from pettingzoo.mpe import simple_speaker_listener_v4
        rank = itertools.count()

        def make_env():
            env_seed = None if seed is None else seed + next(rank) * 1000
            pz = simple_speaker_listener_v4.parallel_env(max_cycles=EPISODE_LENGTH,
                                                         continuous_actions=continuous_actions)
            return PettingZooWrapper(
                JointSpeakerListener(pz, continuous_actions), return_state=True,
                group_map={"agents": list(pz.possible_agents)},
                categorical_actions=not self.one_hot_actions,
                seed=env_seed, device=device)

        return make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["qmix", "maddpg"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_env_steps", type=int, default=2_000_000)
    p.add_argument("--lr", type=float, default=7e-4, help="as MAPPO (onpolicy lr 7e-4)")
    p.add_argument("--updates_per_collection", type=int, default=None,
                   help="gradient steps per collection of 128 episodes (default: QMIX 25, "
                        "MADDPG 100; QMIX's mixer diverges at 100)")
    p.add_argument("--hard_target_every", type=int, default=0,
                   help="copy the online nets into the targets every N gradient steps "
                        "(pymarl QMIX: 200 episodes); 0 = soft updates with tau 0.005")
    p.add_argument("--batch_episodes", type=int, default=32, help="episodes per gradient step")
    p.add_argument("--buffer_episodes", type=int, default=5000, help="replay buffer size")
    p.add_argument("--anneal_frames", type=int, default=500_000,
                   help="epsilon (QMIX) / Gaussian noise (MADDPG) annealed over these frames")
    p.add_argument("--activation", choices=["tanh", "relu"], default="tanh",
                   help="hidden activation (tanh, as the MAPPO comm runs)")
    p.add_argument("--no_double_q", action="store_true",
                   help="plain QMIX target (max of the target network) instead of double Q")
    p.add_argument("--authors_maddpg", action="store_true",
                   help="MADDPG exactly as the MAPPO authors' off-policy repo runs it on MPE "
                        "(train_mpe_maddpg.sh, algo maddpg): non-recurrent MLP, buffer 500k / "
                        "batch 1000 transitions, 1 gradient step per 128 env steps (25 per "
                        "collection), Gumbel + epsilon-greedy (1 -> 0.05 over 50k steps), argmax "
                        "target actions, no logit regulariser, reward normalisation, 128 random "
                        "warm-up episodes. Use --num_env_steps 10000000 for their length.")
    p.add_argument("--authors_qmix", action="store_true",
                   help="QMIX as the MAPPO authors' off-policy repo runs it on MPE "
                        "(train_mpe_qmix.sh, recurrent): double Q, reward normalisation, "
                        "1 gradient step of 32 episodes per 25 env steps (128 per collection), "
                        "epsilon 1 -> 0.05 over 50k steps, buffer 5000 episodes, soft targets "
                        "tau 0.005, random warm-up collection. Use --num_env_steps 10000000 for "
                        "their length.")
    p.add_argument("--continuous_maddpg", action="store_true",
                   help="BenchMARL's continuous-action MADDPG instead of discrete Gumbel-softmax")
    p.add_argument("--separate_groups", action="store_true",
                   help="BenchMARL's default grouping (speaker and listener in separate groups)")
    p.add_argument("--save_folder", type=str, default=None)
    p.add_argument("--loggers", nargs="*", default=["csv"])
    p.add_argument("--n_training_threads", type=int, default=1)
    args = p.parse_args()
    authors = args.algo == "maddpg" and args.authors_maddpg
    authors_qmix = args.algo == "qmix" and args.authors_qmix
    if authors_qmix:
        assert not args.no_double_q, "the authors' QMIX uses double Q"
        if args.updates_per_collection is None:
            args.updates_per_collection = FRAMES_PER_BATCH // EPISODE_LENGTH   # 128
        args.anneal_frames = 50_000
    if authors:
        assert not args.continuous_maddpg, "--authors_maddpg is the discrete version"
        if args.updates_per_collection is None:
            args.updates_per_collection = FRAMES_PER_BATCH // N_ROLLOUT_THREADS  # 25
        args.anneal_frames = 50_000
    if args.updates_per_collection is None:
        args.updates_per_collection = 25 if args.algo == "qmix" else 100
    torch.set_num_threads(args.n_training_threads)
    save_folder = os.path.abspath(args.save_folder or os.path.join(
        RESULTS_DIR, f"MPE/simple_speaker_listener/benchmarl_{args.algo}/single_run"))
    os.makedirs(save_folder, exist_ok=True)

    use_onpolicy_physics()
    base = PettingZooTask.SIMPLE_SPEAKER_LISTENER.get_from_yaml()
    task_cls = PerEnvSeedPettingZoo if args.separate_groups else JointSpeakerListenerTask
    task = task_cls(name=base.name, config=base.config)
    discrete_maddpg = args.algo == "maddpg" and not args.continuous_maddpg
    if discrete_maddpg:
        assert not args.separate_groups, "discrete MADDPG is implemented for the joint group"
        task.one_hot_actions = True
    task.config["max_cycles"] = EPISODE_LENGTH

    if args.algo == "qmix":
        algo = QmixConfig.get_from_yaml()
        if not args.no_double_q:
            algo = DoubleQmixConfig(**vars(algo))
    else:
        algo = MaddpgConfig.get_from_yaml()
        if discrete_maddpg:
            algo = GumbelMaddpgConfig(**vars(algo))
        algo.share_param_critic = False

    # MAPPO's network (onpolicy MLPBase + GRU), with the NaN-aware input LayerNorm
    model = onpolicy_model_config(args.activation, GruConfig, blocks=PADDED_BLOCKS)
    if authors:
        # off-policy repo MLPBase + ACTLayer: LN(in) -> [Linear -> act -> LN] x 2 -> Linear
        model = SequenceModelConfig(
            model_configs=[MlpConfig(num_cells=[64], layer_class=PADDED_BLOCKS[args.activation],
                                     activation_class=torch.nn.Identity),
                           MlpConfig(num_cells=[], layer_class=torch.nn.Linear,
                                     activation_class=torch.nn.Identity)],
            intermediate_sizes=[64])

    exp = ExperimentConfig.get_from_yaml()
    exp.share_policy_params = False
    exp.prefer_continuous_actions = args.algo == "maddpg" and args.continuous_maddpg
    exp.gamma = 0.99
    exp.lr = args.lr
    exp.adam_eps = 1e-5
    exp.clip_grad_norm = True
    exp.clip_grad_val = 10.0
    exp.max_n_iters = None
    exp.max_n_frames = args.num_env_steps
    exp.off_policy_collected_frames_per_batch = FRAMES_PER_BATCH
    exp.off_policy_n_envs_per_worker = N_ROLLOUT_THREADS
    exp.off_policy_n_optimizer_steps = args.updates_per_collection
    exp.off_policy_train_batch_size = args.batch_episodes * EPISODE_LENGTH    # frames
    exp.off_policy_memory_size = args.buffer_episodes * EPISODE_LENGTH
    if authors_qmix:
        exp.off_policy_init_random_frames = FRAMES_PER_BATCH   # >= 32 random episodes
    if authors:
        exp.off_policy_train_batch_size = 1000         # transitions
        exp.off_policy_memory_size = 500_000
        exp.off_policy_init_random_frames = FRAMES_PER_BATCH   # 128 random episodes
    if args.hard_target_every:
        exp.soft_target_update = False
        exp.hard_target_update_frequency = args.hard_target_every
    exp.exploration_eps_init = 1.0 if (args.algo == "qmix" or authors) else 0.8
    exp.exploration_eps_end = 0.05 if args.algo == "qmix" else 0.05
    exp.exploration_anneal_frames = args.anneal_frames
    exp.evaluation = True
    exp.render = False
    exp.evaluation_interval = FRAMES_PER_BATCH * 20     # same schedule as the MAPPO runs
    exp.evaluation_episodes = 32
    exp.evaluation_deterministic_actions = True
    exp.loggers = args.loggers
    exp.project_name = "benchmarl_mpe_comm"
    exp.save_folder = save_folder
    exp.checkpoint_at_end = True
    exp.exclude_buffer_from_checkpoint = True

    if authors:
        GumbelMaddpg.eps_greedy, GumbelMaddpg.p_reg, GumbelMaddpg.argmax_target = True, 0.0, True
    experiment = Experiment(task=task, algorithm_config=algo, model_config=model,
                            critic_model_config=model, seed=args.seed, config=exp,
                            callbacks=[TruncationAsTermination()])
    # onpolicy's orthogonal init, as for MAPPO; then copy it into the target networks
    for group in experiment.group_map:
        onpolicy_init_(experiment.group_policies[group], args.activation, out_gain=0.01)
        loss, updater = experiment.algorithm.get_loss_and_updater(group)
        if args.algo == "maddpg":
            onpolicy_init_(loss.value_network, args.activation, out_gain=1.0)
        if updater is not None:
            updater.init_()
        if authors or authors_qmix:
            loss.reward_norm_buffer = experiment.replay_buffers[group]
    experiment.run()
    n = flush_to_disk(save_folder)
    print(f"{COMPLETE_MARKER}: {n} result files flushed to disk in {save_folder}", flush=True)


if __name__ == "__main__":
    main()
