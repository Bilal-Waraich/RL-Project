"""Reproduce onpolicy's MPE "comm" run (train_mpe_comm.sh, simple_speaker_listener,
rmappo) with BenchMARL, for one (ppo_epoch, num_mini_batch, seed) setting.

Hyperparameters copied from onpolicy/scripts/train_mpe_scripts/train_mpe_comm.sh and the
defaults in onpolicy/config.py:

  onpolicy                               BenchMARL
  --------------------------------------------------------------------------------------
  scenario simple_speaker_listener       pettingzoo/simple_speaker_listener_v4 (discrete)
  episode_length 25                      task.max_cycles = 25
  n_rollout_threads 128                  on_policy_n_envs_per_worker = 128
  128 * 25 = 3200 steps / update         on_policy_collected_frames_per_batch = 3200
  num_env_steps 2e6                      max_n_frames = 2_000_000
  ppo_epoch E                            on_policy_n_minibatch_iters = E
  num_mini_batch M                       on_policy_minibatch_size = 3200 / M
  --share_policy (=> separated policies) speaker / listener are separate groups + share_policy_params=False
  use_centralized_V                      MAPPO critic on the global state (concat of all obs)
  separate critic per agent              share_param_critic = False
  lr = critic_lr = 7e-4, opti_eps 1e-5   lr = 7e-4, adam_eps = 1e-5
  max_grad_norm 10                       clip_grad_norm = True, clip_grad_val = 10
  gamma 0.99, gae_lambda 0.95            gamma = 0.99, lmbda = 0.95
  clip_param 0.2                         clip_epsilon = 0.2
  entropy_coef 0.01                      entropy_coef = 0.01
  use_clipped_value_loss (0.2)           ClipPPOLoss.clip_value = 0.2
  huber(delta=10) * value_loss_coef 1    l2 loss * 0.5  (== huber for |err| < 10)
  advantage normalisation                ClipPPOLoss.normalize_advantage = True
  n_training_threads 1                   torch.set_num_threads(1)
  rmappo: MLP 64 (ReLU, LayerNorm)+GRU64 Sequence[MLP(64, ReLU, LayerNorm) -> GRU(64) -> linear head]
  done at episode_length => no bootstrap truncation is treated as termination (callback below)

Not reproducible 1:1 in BenchMARL (documented, not emulated): ValueNorm on the critic
targets, input-feature LayerNorm, orthogonal init with gain 0.01, GRU data_chunk_length 10
(BenchMARL trains the GRU on the full 25-step episode).
"""
import argparse
import os

import torch
from benchmarl.algorithms import MappoConfig
from benchmarl.algorithms.mappo import Mappo
from benchmarl.environments import PettingZooTask
from benchmarl.experiment import Callback, Experiment, ExperimentConfig
from benchmarl.models import GruConfig, MlpConfig, SequenceModelConfig

N_ROLLOUT_THREADS = 128
EPISODE_LENGTH = 25
FRAMES_PER_BATCH = N_ROLLOUT_THREADS * EPISODE_LENGTH  # 3200
HIDDEN = 64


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


class TruncationAsTermination(Callback):
    """onpolicy MPE sets done=True at episode_length and masks the bootstrap value
    (use_proper_time_limits=False). Mirror that: terminated := done."""

    def on_batch_collected(self, batch):
        for group in self.experiment.group_map.keys():
            nxt = batch.get("next")
            if (group, "done") in nxt.keys(True):
                nxt.set((group, "terminated"), nxt.get((group, "done")).clone())
        if "done" in batch.get("next").keys():
            batch.set(("next", "terminated"), batch.get(("next", "done")).clone())


def build(ppo_epoch, num_mini_batch, seed, max_frames, save_folder, loggers, device, parallel):
    assert FRAMES_PER_BATCH % num_mini_batch == 0

    task = PettingZooTask.SIMPLE_SPEAKER_LISTENER.get_from_yaml()
    task.config["max_cycles"] = EPISODE_LENGTH

    algo = OnpolicyMappoConfig(**vars(MappoConfig.get_from_yaml()))
    algo.share_param_critic = False
    algo.clip_epsilon = 0.2
    algo.entropy_coef = 0.01
    algo.critic_coef = 0.5
    algo.loss_critic_type = "l2"
    algo.lmbda = 0.95
    algo.minibatch_advantage = False

    mlp = MlpConfig(
        num_cells=[HIDDEN],
        layer_class=torch.nn.Linear,
        activation_class=torch.nn.ReLU,
        norm_class=torch.nn.LayerNorm,
        norm_kwargs={"normalized_shape": HIDDEN},
    )
    gru = GruConfig(
        hidden_size=HIDDEN, n_layers=1, bias=True, dropout=0.0, compile=False,
        mlp_num_cells=[], mlp_layer_class=torch.nn.Linear,
        mlp_activation_class=torch.nn.ReLU,
    )
    model = SequenceModelConfig(model_configs=[mlp, gru], intermediate_sizes=[HIDDEN])

    exp = ExperimentConfig.get_from_yaml()
    exp.sampling_device = device
    exp.train_device = device
    exp.buffer_device = device
    exp.share_policy_params = False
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
    exp.project_name = "benchmarl_mpe_comm"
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ppo_epoch", type=int, default=15)
    p.add_argument("--num_mini_batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_env_steps", type=int, default=2_000_000)
    p.add_argument("--save_folder", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "benchmarl_comm"))
    p.add_argument("--loggers", type=str, nargs="*", default=["csv"],
                   help="any of csv wandb tensorboard")
    p.add_argument("--n_training_threads", type=int, default=1,
                   help="torch threads, as onpolicy --n_training_threads 1")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--parallel_collection", action="store_true",
                   help="step the 128 PettingZoo envs in subprocesses")
    a = p.parse_args()
    torch.set_num_threads(a.n_training_threads)

    os.makedirs(a.save_folder, exist_ok=True)
    build(a.ppo_epoch, a.num_mini_batch, a.seed, a.num_env_steps,
          os.path.abspath(a.save_folder), a.loggers, a.device,
          a.parallel_collection).run()


if __name__ == "__main__":
    main()
