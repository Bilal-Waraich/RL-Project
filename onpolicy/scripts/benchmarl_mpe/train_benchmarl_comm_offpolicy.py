"""QMIX or MADDPG on MPE simple_speaker_listener (comm), for comparison with the MAPPO runs.

Uses the same environment as train_benchmarl_comm.py: onpolicy's MPE physics, per-env seeds,
25-step episodes treated as terminal, 128 envs x 25 steps (3200 frames) per collection, and
the same evaluation schedule (every 20 collections, 32 episodes, greedy actions). Returns are
on BenchMARL's scale (multiply by 2 for onpolicy's), exactly like the MAPPO runs.

Joint group (default, as in the original algorithms): BenchMARL centralises only *within* an
agent group, and PettingZoo's speaker and listener differ in observation size (3 vs 11) and
action count (3 vs 5), so BenchMARL would put them in separate groups. JointSpeakerListener pads
them to one shape so both agents form ONE group:
  * observations are zero-padded to 11 (each agent keeps its own network, so padding carries no
    information and changes nothing it can compute);
  * discrete actions: Discrete(5) for both, with an action mask hiding the speaker's 2 extra
    actions (QMIX never picks them); continuous: the speaker's 2 extra action dims are ignored;
  * the global state (concatenation of the real observations) is unchanged.
QMIX then mixes both agents' Qs into Q_tot with a state-conditioned monotonic mixer trained on
the team reward, and each MADDPG critic is Q_i(state, a_speaker, a_listener), as in the papers.
--separate_groups restores BenchMARL's default grouping (QMIX ~ independent Q-learning,
MADDPG critics without the other agent's action).

QMIX uses discrete actions; MADDPG needs continuous actions (PettingZoo's continuous MPE action
space, same dynamics). Both use a 64x64 MLP (Tanh by default, --activation relu) like onpolicy's hidden size.
"""
import argparse
import os

import torch
from benchmarl.algorithms import MaddpgConfig, QmixConfig
from benchmarl.environments import PettingZooTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

import gymnasium
import numpy as np
from pettingzoo.utils.env import ParallelEnv
from torchrl.envs.libs.pettingzoo import PettingZooWrapper

from onpolicy_mappo import (COMPLETE_MARKER, EPISODE_LENGTH, FRAMES_PER_BATCH, N_ROLLOUT_THREADS,
                            RESULTS_DIR, PerEnvSeedPettingZoo, TruncationAsTermination,
                            flush_to_disk, use_onpolicy_physics)


OBS_DIM, N_ACT = 11, 5          # listener's sizes; the speaker (3 obs, 3 actions) is padded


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
            p = np.zeros(OBS_DIM, dtype=np.float32)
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


class JointSpeakerListenerTask(PerEnvSeedPettingZoo):
    """Both agents in one group; per-env seeds as in onpolicy (seed + rank * 1000)."""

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
                group_map={"agents": list(pz.possible_agents)}, categorical_actions=True,
                seed=env_seed, device=device)

        return make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["qmix", "maddpg"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_env_steps", type=int, default=2_000_000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--updates_per_collection", type=int, default=200,
                   help="gradient steps per 3200 collected frames")
    p.add_argument("--batch_size", type=int, default=256, help="transitions per gradient step")
    p.add_argument("--buffer_size", type=int, default=1_000_000)
    p.add_argument("--anneal_frames", type=int, default=500_000,
                   help="epsilon (QMIX) / Gaussian noise (MADDPG) annealed over these frames")
    p.add_argument("--activation", choices=["tanh", "relu"], default="tanh",
                   help="hidden activation of the 64x64 MLP (tanh, as the MAPPO comm runs)")
    p.add_argument("--separate_groups", action="store_true",
                   help="BenchMARL's default grouping (speaker and listener in separate groups)")
    p.add_argument("--save_folder", type=str, default=None)
    p.add_argument("--loggers", nargs="*", default=["csv"])
    p.add_argument("--n_training_threads", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.n_training_threads)
    save_folder = os.path.abspath(args.save_folder or os.path.join(
        RESULTS_DIR, f"MPE/simple_speaker_listener/benchmarl_{args.algo}/single_run"))
    os.makedirs(save_folder, exist_ok=True)

    use_onpolicy_physics()
    base = PettingZooTask.SIMPLE_SPEAKER_LISTENER.get_from_yaml()
    task_cls = PerEnvSeedPettingZoo if args.separate_groups else JointSpeakerListenerTask
    task = task_cls(name=base.name, config=base.config)
    task.config["max_cycles"] = EPISODE_LENGTH

    if args.algo == "qmix":
        algo = QmixConfig.get_from_yaml()
    else:
        algo = MaddpgConfig.get_from_yaml()
        algo.share_param_critic = False

    model = MlpConfig(num_cells=[64, 64], activation_class={"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[args.activation],
                      layer_class=torch.nn.Linear)

    exp = ExperimentConfig.get_from_yaml()
    exp.share_policy_params = False
    exp.prefer_continuous_actions = args.algo == "maddpg"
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
    exp.off_policy_train_batch_size = args.batch_size
    exp.off_policy_memory_size = args.buffer_size
    exp.exploration_eps_init = 1.0 if args.algo == "qmix" else 0.8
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

    experiment = Experiment(task=task, algorithm_config=algo, model_config=model,
                            critic_model_config=model, seed=args.seed, config=exp,
                            callbacks=[TruncationAsTermination()])
    experiment.run()
    n = flush_to_disk(save_folder)
    print(f"{COMPLETE_MARKER}: {n} result files flushed to disk in {save_folder}", flush=True)


if __name__ == "__main__":
    main()
