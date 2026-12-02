"""BenchMARL MAPPO on MPE simple_tag (predator-prey), with exactly the same
hyperparameters as the comm reproduction (onpolicy_mappo.py / train_mpe_comm.sh):
128 envs x 25 steps, 2M env steps, lr 7e-4, GRU 64, clip 0.2, entropy 0.01, ...

Scenario (onpolicy defaults): 3 adversaries (predators), 1 good agent (prey), 2 obstacles,
25-step episodes, discrete actions. Both teams are learned with MAPPO at the same time;
BenchMARL puts them in separate groups ("adversary", "agent"), each with its own policy,
critic and optimiser. Each critic sees the global state (all agents' observations).

Parameter sharing: --share_policy shares one policy/critic among agents *within* a team
(the 3 predators). Teams never share parameters. Default: sharing off, as in the comm run.

Main metrics in the logs: eval/adversary/reward/episode_reward_mean (predators) and
eval/agent/reward/episode_reward_mean (prey). They are opposed, so read them together.
"""
from benchmarl.environments import PettingZooTask

from onpolicy_mappo import base_parser, run, use_onpolicy_landmark_spawn


def main():
    p = base_parser("MPE/simple_tag/benchmarl_rmappo/single_run")
    p.add_argument("--num_adversaries", type=int, default=3)
    p.add_argument("--num_good_agents", type=int, default=1)
    p.add_argument("--num_landmarks", type=int, default=2, help="obstacles")
    p.add_argument("--share_policy", action="store_true",
                   help="share parameters within each team")
    args = p.parse_args()

    task = PettingZooTask.SIMPLE_TAG.get_from_yaml()
    task.config["num_adversaries"] = args.num_adversaries
    task.config["num_good"] = args.num_good_agents
    task.config["num_obstacles"] = args.num_landmarks
    # obstacles: onpolicy 0.8 * U(-1, 1), PettingZoo U(-0.9, 0.9)
    from pettingzoo.mpe.simple_tag.simple_tag import Scenario
    use_onpolicy_landmark_spawn(Scenario, 0.8 / 0.9)
    run(task, args, share_policy=args.share_policy, project_name="benchmarl_mpe_tag")


if __name__ == "__main__":
    main()
