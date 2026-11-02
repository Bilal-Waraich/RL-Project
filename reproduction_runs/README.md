# Reproduction runs - MAPPO epochs / mini-batch study (MPE)

Runs for RQ1 of our proposal: the effect of PPO epochs and mini-batches on MAPPO in the cooperative MPE
scenarios (Yu et al. 2022, Sec. 5.3, Fig. 6). Configs vary only `ppo_epoch` / `num_mini_batch`:

| Config | PPO epochs | Mini-batches |
|---|---|---|
| A | 5 | 1 |
| B | 10 | 1 |
| C | 15 | 1 |
| D | 10 | 2 |
| E | 10 | 4 |

## How these runs were produced
- Code: `marlbenchmark/on-policy` at commit `de66d7a` + `setup/mappo_modern_python.patch`
  (replaces the removed `imp` module; lets agents with different observation sizes be stacked on NumPy >= 1.24)
  + `setup/sweep_mpe.py` (one run per scenario/config/seed; records versions, command and final return).
- Platform: Kaggle CPU notebooks, each a copy of `setup/mappo_launcher.ipynb` with only SCENARIOS / CONFIGS / SEEDS changed,
  all pinned to the same Kaggle image (Python 3.13, torch 2.11 CPU, NumPy 2.1). Links per run in `runs_index.csv`.
- Settings (paper appendix, Table 16): recurrent MAPPO (`rmappo`), lr 7e-4, gain 0.01, episode length 25, 128 parallel envs.
  Spread: 3 agents, 20M steps, Tanh. Reference: 2 agents, 3M steps, ReLU. Comm: 2 agents, 2M steps, Tanh, separate policies.
- Metric: final return = mean of the last 10% of logged training `average_episode_rewards` (what the paper's figures plot).
- `setup/` holds the executed code with comments condensed afterwards; the code itself is unchanged (verified by AST comparison).

## Folder contents
- `<scenario>_<config>_seed<n>/`: `DONE.json` (result + exact command + versions), `summary.json` (learning curve),
  `train.log`, `models/` (actor/critic weights).
- `runs_index.csv`: every planned run with status and Kaggle link. Planned: Spread 10 seeds, Reference and Comm 5 seeds.
- Re-aggregate: `python setup/sweep_mpe.py --out reproduction_runs --summarize`

## Results so far
Updated 2026-11-02T14:40:37+00:00 UTC. Final return = mean of last 10% of training episode-reward points.
Paper values read off Fig. 6 by eye (about +-2).

## Spread

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 2 | -112.46, -112.20 | -112.33 +- 0.18 | ~ -112 | running s3, pending s4, pending s5, pending s6, pending s7, pending s8, pending s9, pending s10 |
| B | 10 | 1 | 2 | -112.43, -113.26 | -112.84 +- 0.59 | ~ -112 | running s3, pending s4, pending s5, pending s6, pending s7, pending s8, pending s9, pending s10 |
| C | 15 | 1 | 2 | -114.60, -115.49 | -115.04 +- 0.63 | ~ -115 | running s3, pending s4, pending s5, pending s6, pending s7, pending s8, pending s9, pending s10 |
| D | 10 | 2 | 2 | -114.41, -115.67 | -115.04 +- 0.89 | ~ -115 | running s3, pending s4, pending s5, pending s6, pending s7, pending s8, pending s9, pending s10 |
| E | 10 | 4 | 2 | -117.54, -117.41 | -117.47 +- 0.09 | ~ -118 | running s3, pending s4, pending s5, pending s6, pending s7, pending s8, pending s9, pending s10 |

## Reference

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 1 | -9.66 | -9.66 | ~ -10 (all configs; 5 epochs slower) | pending s2, pending s3, pending s4, pending s5 |
| B | 10 | 1 | 1 | -9.62 | -9.62 | ~ -10 (all configs; 5 epochs slower) | pending s2, pending s3, pending s4, pending s5 |
| C | 15 | 1 | 0 | - | - | ~ -10 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |
| D | 10 | 2 | 0 | - | - | ~ -10 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |
| E | 10 | 4 | 0 | - | - | ~ -10 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |

## Comm

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 0 | - | - | ~ -12 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |
| B | 10 | 1 | 0 | - | - | ~ -12 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |
| C | 15 | 1 | 0 | - | - | ~ -12 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |
| D | 10 | 2 | 0 | - | - | ~ -12 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |
| E | 10 | 4 | 0 | - | - | ~ -12 (all configs; 5 epochs slower) | pending s1, pending s2, pending s3, pending s4, pending s5 |

