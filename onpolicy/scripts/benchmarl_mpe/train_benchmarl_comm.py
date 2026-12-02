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
  rmappo: MLP 64 (Tanh, LayerNorm)+GRU64 Sequence[MLP(64, Tanh, LayerNorm) -> GRU(64) -> linear head]
  done at episode_length => no bootstrap truncation is treated as termination (callback below)

The shared setup lives in onpolicy_mappo.py.

Not reproducible 1:1 in BenchMARL (documented, not emulated): ValueNorm on the critic
targets, input-feature LayerNorm, orthogonal init with gain 0.01, GRU data_chunk_length 10
(BenchMARL trains the GRU on the full 25-step episode).
"""
from benchmarl.environments import PettingZooTask

from onpolicy_mappo import base_parser, run


def main():
    p = base_parser("MPE/simple_speaker_listener/benchmarl_rmappo/single_run")
    # Tanh by default (as onpolicy with --use_ReLU); train_mpe_comm.sh itself uses ReLU,
    # which --activation relu restores.
    p.set_defaults(activation="tanh")
    args = p.parse_args()
    task = PettingZooTask.SIMPLE_SPEAKER_LISTENER.get_from_yaml()
    # --share_policy in train_mpe_comm.sh disables sharing -> separated policies/critics
    run(task, args, share_policy=False, project_name="benchmarl_mpe_comm")


if __name__ == "__main__":
    main()
