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
Updated 2026-11-04T22:14:38+00:00 UTC. Final return = mean of last 10% of training episode-reward points.
Paper values read off Fig. 6 by eye (about +-2).

## Spread

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 10 | -112.46, -112.20, -111.90, -111.90, -112.86, -112.03, -112.06, -111.99, -112.96, -112.52 | -112.29 +- 0.39 | ~ -112 | - |
| B | 10 | 1 | 10 | -112.43, -113.26, -112.99, -112.76, -113.27, -112.81, -113.26, -112.18, -112.73, -113.13 | -112.88 +- 0.37 | ~ -112 | - |
| C | 15 | 1 | 10 | -114.60, -115.49, -114.99, -115.47, -114.39, -114.55, -115.89, -114.28, -115.72, -114.71 | -115.01 +- 0.59 | ~ -115 | - |
| D | 10 | 2 | 10 | -114.41, -115.67, -115.32, -115.69, -115.36, -115.78, -115.47, -115.57, -115.54, -115.70 | -115.45 +- 0.40 | ~ -115 | - |
| E | 10 | 4 | 9 | -117.54, -117.41, -117.22, -117.87, -117.79, -118.31, -118.01, -116.58, -117.80 | -117.61 +- 0.51 | ~ -118 | running s10 |

## Reference

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 2 | -9.66, -9.69 | -9.68 +- 0.02 | ~ -10 (all configs; 5 epochs slower) | running s3, pending s4, pending s5 |
| B | 10 | 1 | 2 | -9.62, -9.65 | -9.63 +- 0.02 | ~ -10 (all configs; 5 epochs slower) | running s3, pending s4, pending s5 |
| C | 15 | 1 | 2 | -9.73, -9.83 | -9.78 +- 0.07 | ~ -10 (all configs; 5 epochs slower) | running s3, pending s4, pending s5 |
| D | 10 | 2 | 2 | -9.69, -9.85 | -9.77 +- 0.11 | ~ -10 (all configs; 5 epochs slower) | pending s3, pending s4, pending s5 |
| E | 10 | 4 | 2 | -9.89, -9.89 | -9.89 +- 0.00 | ~ -10 (all configs; 5 epochs slower) | pending s3, pending s4, pending s5 |

## Comm

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 2 | -12.52, -12.31 | -12.41 +- 0.15 | ~ -12 (all configs; 5 epochs slower) | pending s3, pending s4, pending s5 |
| B | 10 | 1 | 2 | -12.15, -12.01 | -12.08 +- 0.10 | ~ -12 (all configs; 5 epochs slower) | pending s3, pending s4, pending s5 |
| C | 15 | 1 | 2 | -12.08, -12.44 | -12.26 +- 0.25 | ~ -12 (all configs; 5 epochs slower) | pending s3, pending s4, pending s5 |
| D | 10 | 2 | 2 | -12.06, -11.98 | -12.02 +- 0.06 | ~ -12 (all configs; 5 epochs slower) | pending s3, pending s4, pending s5 |
| E | 10 | 4 | 1 | -12.59 | -12.59 | ~ -12 (all configs; 5 epochs slower) | running s2, pending s3, pending s4, pending s5 |

