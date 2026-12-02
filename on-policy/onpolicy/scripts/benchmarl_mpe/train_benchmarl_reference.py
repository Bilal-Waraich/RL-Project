"""BenchMARL MAPPO on MPE simple_reference, matching onpolicy's train_mpe_reference.sh:
2 agents, 3 landmarks, rmappo (GRU), 128 envs x 25 steps, 3M env steps, lr 7e-4,
ppo_epoch 15 / 1 mini-batch by default, and a SHARED policy and critic (that script does not
pass --share_policy, so onpolicy's default share_policy=True applies).

Everything in onpolicy_mappo.py applies (ValueNorm, onpolicy network/init/physics, 10-step
GRU chunks, whole-batch advantage normalisation, per-env seeds). On top of that, two
reference-specific differences between PettingZoo and onpolicy are removed:

* Reward: PettingZoo's simple_reference rewards -dist and mixes local/global rewards
  (local_ratio=0.5); onpolicy rewards -dist^2 and gives every agent the sum over agents.
  The scenario is patched to -dist^2 and local_ratio=0, so each agent gets the mean over
  agents = exactly 1/2 of onpolicy's reward (as for comm: multiply BenchMARL's numbers by 2).
* Actions: PettingZoo encodes move (5) x say (10) as one Discrete(50) action; onpolicy uses a
  MultiDiscrete action with two separate heads. The policy uses a factored distribution with
  the same two heads, and the PPO loss uses onpolicy's per-head clipped ratios (summed) and
  mean-over-heads entropy.
"""
from benchmarl.environments import PettingZooTask

from onpolicy_mappo import base_parser, run, use_onpolicy_reference_reward

MOVE, SAY = 5, 10


def main():
    p = base_parser("MPE/simple_reference/benchmarl_rmappo/single_run")
    p.set_defaults(num_env_steps=3_000_000, ppo_epoch=15, num_mini_batch=1)
    p.add_argument("--no_share_policy", action="store_true",
                   help="separate policy/critic per agent (onpolicy --share_policy)")
    p.add_argument("--pettingzoo_reward", action="store_true",
                   help="keep PettingZoo's -dist reward with local_ratio=0.5 (not onpolicy's)")
    p.add_argument("--joint_actions", action="store_true",
                   help="plain 50-way categorical instead of onpolicy's two action heads")
    args = p.parse_args()

    task = PettingZooTask.SIMPLE_REFERENCE.get_from_yaml()
    if not args.pettingzoo_reward:
        use_onpolicy_reference_reward()
        task.config["local_ratio"] = 0.0
    run(task, args, share_policy=not args.no_share_policy, project_name="benchmarl_mpe_reference",
        factored_action_sizes=None if args.joint_actions else (MOVE, SAY))


if __name__ == "__main__":
    main()
