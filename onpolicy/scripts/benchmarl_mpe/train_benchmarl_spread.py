"""BenchMARL MAPPO on MPE simple_spread, matching onpolicy's train_mpe_spread.sh:
3 agents, 3 landmarks, rmappo (GRU), 128 envs x 25 steps, 20M env steps, lr 7e-4,
ppo_epoch 10 / 1 mini-batch by default, Tanh activations (that script passes --use_ReLU, which
in onpolicy's config means "use Tanh") and a SHARED policy and critic (no --share_policy).

Everything in onpolicy_mappo.py applies. On top of that the reward is made identical to
onpolicy's: PettingZoo splits it into a global distance term and a local collision term mixed by
local_ratio (0.5), and does not count an agent's collision with itself; onpolicy gives every
agent the sum over agents of (-sum of closest-agent landmark distances - collisions incl.
itself). The scenario is patched and local_ratio=0, so each agent receives exactly 1/3 of
onpolicy's reward: multiply BenchMARL's numbers by 3 to compare.
"""
from benchmarl.environments import PettingZooTask

from onpolicy_mappo import base_parser, run, use_onpolicy_spread_reward


def main():
    p = base_parser("MPE/simple_spread/benchmarl_rmappo/single_run")
    p.set_defaults(num_env_steps=20_000_000, ppo_epoch=10, num_mini_batch=1, activation="tanh")
    p.add_argument("--no_share_policy", action="store_true",
                   help="separate policy/critic per agent (onpolicy --share_policy)")
    p.add_argument("--pettingzoo_reward", action="store_true",
                   help="keep PettingZoo's reward with local_ratio=0.5 (not onpolicy's)")
    args = p.parse_args()

    task = PettingZooTask.SIMPLE_SPREAD.get_from_yaml()
    task.config["N"] = 3
    if not args.pettingzoo_reward:
        use_onpolicy_spread_reward()
        task.config["local_ratio"] = 0.0
    run(task, args, share_policy=not args.no_share_policy, project_name="benchmarl_mpe_spread")


if __name__ == "__main__":
    main()
