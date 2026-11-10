"""Shared BenchMARL setup reproducing onpolicy rmappo (train_mpe_comm.sh settings).

Used by train_benchmarl_comm.py and train_benchmarl_tag.py so that both scenarios run with
identical hyperparameters. See train_benchmarl_comm.py for the full onpolicy -> BenchMARL
mapping table.
"""
import argparse
import itertools
import os

import torch
from benchmarl.algorithms import MappoConfig
from benchmarl.algorithms.mappo import Mappo
from benchmarl.environments.pettingzoo.common import PettingZooClass
from benchmarl.experiment import Callback, Experiment, ExperimentConfig
from benchmarl.models import GruConfig, MlpConfig, SequenceModelConfig

N_ROLLOUT_THREADS = 128
EPISODE_LENGTH = 25
FRAMES_PER_BATCH = N_ROLLOUT_THREADS * EPISODE_LENGTH  # 3200
HIDDEN = 64
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


class OnpolicyMappo(Mappo):
    """MAPPO with onpolicy's advantage normalisation and clipped value loss."""

    def _get_loss(self, group, policy_for_loss, continuous):
        loss_module, flag = super()._get_loss(group, policy_for_loss, continuous)
        loss_module.normalize_advantage = True
        del loss_module.clip_value  # plain attribute (None) -> buffer
        loss_module.register_buffer("clip_value", torch.tensor(self.clip_epsilon))
        return loss_module, flag


class OnpolicyMappoConfig(MappoConfig):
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


def build(task, ppo_epoch, num_mini_batch, seed, max_frames, save_folder, loggers,
          device, parallel, share_policy, project_name, activation="relu"):
    assert FRAMES_PER_BATCH % num_mini_batch == 0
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

    mlp = MlpConfig(
        num_cells=[HIDDEN],
        layer_class=torch.nn.Linear,
        activation_class=ACTIVATIONS[activation],
        norm_class=torch.nn.LayerNorm,
        norm_kwargs={"normalized_shape": HIDDEN},
    )
    gru = GruConfig(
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

    return Experiment(
        task=task,
        algorithm_config=algo,
        model_config=model,
        critic_model_config=model,
        seed=seed,
        config=exp,
        callbacks=[TruncationAsTermination()],
    )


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
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--parallel_collection", action="store_true",
                   help="step the 128 PettingZoo envs in subprocesses")
    return p


def run(task, args, share_policy, project_name):
    torch.set_num_threads(args.n_training_threads)
    os.makedirs(args.save_folder, exist_ok=True)
    build(task, args.ppo_epoch, args.num_mini_batch, args.seed, args.num_env_steps,
          os.path.abspath(args.save_folder), args.loggers, args.device,
          args.parallel_collection, share_policy, project_name, args.activation).run()
