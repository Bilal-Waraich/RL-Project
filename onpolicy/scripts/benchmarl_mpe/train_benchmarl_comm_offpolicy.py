"""QMIX or MADDPG on MPE simple_speaker_listener (comm), for comparison with the MAPPO runs.

Uses the same environment as train_benchmarl_comm.py: onpolicy's MPE physics, per-env seeds,
25-step episodes treated as terminal, 128 envs x 25 steps (3200 frames) per collection, and
the same evaluation schedule (every 20 collections, 32 episodes, greedy actions). Returns are
on BenchMARL's scale (multiply by 2 for onpolicy's), exactly like the MAPPO runs.

Caveat: BenchMARL centralises only *within* an agent group, and the speaker and listener are
separate groups (different observation and action spaces). QMIX therefore mixes a single Q per
group (it is closer to independent Q-learning on the shared reward), and MADDPG's critic sees
the global state but only its own group's action. MAPPO's critic sees the global state, as in
onpolicy, so it is not affected.

QMIX uses discrete actions; MADDPG needs continuous actions (PettingZoo's continuous MPE action
space, same dynamics). Both use a 64x64 ReLU MLP like onpolicy's hidden size.
"""
import argparse
import os

import torch
from benchmarl.algorithms import MaddpgConfig, QmixConfig
from benchmarl.environments import PettingZooTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from onpolicy_mappo import (COMPLETE_MARKER, EPISODE_LENGTH, FRAMES_PER_BATCH, N_ROLLOUT_THREADS,
                            RESULTS_DIR, PerEnvSeedPettingZoo, TruncationAsTermination,
                            flush_to_disk, use_onpolicy_physics)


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
    task = PerEnvSeedPettingZoo(name=base.name, config=base.config)
    task.config["max_cycles"] = EPISODE_LENGTH

    if args.algo == "qmix":
        algo = QmixConfig.get_from_yaml()
    else:
        algo = MaddpgConfig.get_from_yaml()
        algo.share_param_critic = False

    model = MlpConfig(num_cells=[64, 64], activation_class=torch.nn.ReLU, layer_class=torch.nn.Linear)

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
