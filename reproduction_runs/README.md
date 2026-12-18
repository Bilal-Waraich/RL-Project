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

All runs are organized by `<env>/<activation>/<env>_<epochs>x<mini-batches>_seed<n>/` (former A–E labels correspond to `5x1`, `10x1`, `15x1`, `10x2`, `10x4`):
- Mini-batch sweep at 15 epochs (`15x2`, `15x4`) for Reference and Comm, the paper's adopted epochs for these tasks
  (our `10x2`/`10x4` match the paper only for Spread).
- 5×4 (5 epochs, 4 mini-batches) on Spread, Reference, Comm Tanh and Comm ReLU (`<env>/<activation>/<env>_5x4_seed<n>`),
  added 2026-12-11 to complete the 3×3 epochs × mini-batches grid.
- Comm with Tanh at 15 epochs (`comm/tanh/comm_15x2_seed<n>`, `comm/tanh/comm_15x4_seed<n>`), added
  2026-12-10 so the Comm mini-batch sweep also exists with the activation in Table 16.
- Epoch sweep at 2 mini-batches (`5x2`, `10x2`, `15x2`) for Spread, Reference, and Comm ReLU (Comm Tanh omits `5x2`),
  to test whether epochs and mini-batches interact; `5x2` has as many gradient updates per batch as `10x1`.

## How these runs were produced
- Code: `marlbenchmark/on-policy` at commit `de66d7a` + `setup/mappo_modern_python.patch`
  (replaces the removed `imp` module; lets agents with different observation sizes be stacked on NumPy >= 1.24)
  + `setup/sweep_mpe.py` (one run per scenario/config/seed; records versions, command and final return).
- Platform: Kaggle CPU notebooks, each a copy of `setup/mappo_launcher.ipynb` with only SCENARIOS / CONFIGS / SEEDS changed,
  all pinned to the same Kaggle image (Python 3.13, torch 2.11 CPU, NumPy 2.1). Links per run in `runs_index.csv`.
- Settings (paper appendix, Table 16): recurrent MAPPO (`rmappo`), lr 7e-4, gain 0.01, episode length 25, 128 parallel envs.
  Spread: 3 agents, 20M steps, Tanh (`spread/tanh/`). Reference: 2 agents, 3M steps, ReLU (`reference/relu/`). Comm: 2 agents, 2M steps, separate policies,
  run twice: Tanh as in Table 16 (`comm/tanh/`) and ReLU as in the authors' `train_mpe_comm.sh` (`comm/relu/`).
- Metric: final return = mean of the last 10% of logged training `average_episode_rewards` (what the paper's figures plot).
- `setup/` holds the executed code with comments condensed afterwards; the code itself is unchanged (verified by AST comparison).

## Folder contents
- `spread/tanh/`, `reference/relu/`, `comm/tanh/`, `comm/relu/`: one folder per run, `<env>_<epochs>x<mini-batches>_seed<n>/`, with `DONE.json` (result + exact command + versions), `summary.json` (learning curve),
  `train.log`, `models/` (actor/critic weights).
- `runs_index.csv`: every planned run with status and Kaggle link. Planned: 10 seeds for every scenario (as in the paper).
- Re-aggregate: `python setup/sweep_mpe.py --out reproduction_runs --summarize`

## Results so far
Updated 2026-11-15T11:22:29+00:00 UTC. Final return = mean of last 10% of training episode-reward points.
Paper values read off Fig. 6 by eye (about +-2).

## Spread

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 10 | -112.46, -112.20, -111.90, -111.90, -112.86, -112.03, -112.06, -111.99, -112.96, -112.52 | -112.29 +- 0.39 | ~ -112 | - |
| B | 10 | 1 | 10 | -112.43, -113.26, -112.99, -112.76, -113.27, -112.81, -113.26, -112.18, -112.73, -113.13 | -112.88 +- 0.37 | ~ -112 | - |
| C | 15 | 1 | 10 | -114.60, -115.49, -114.99, -115.47, -114.39, -114.55, -115.89, -114.28, -115.72, -114.71 | -115.01 +- 0.59 | ~ -115 | - |
| D | 10 | 2 | 10 | -114.41, -115.67, -115.32, -115.69, -115.36, -115.78, -115.47, -115.57, -115.54, -115.70 | -115.45 +- 0.40 | ~ -115 | - |
| E | 10 | 4 | 10 | -117.54, -117.41, -117.22, -117.87, -117.79, -118.31, -118.01, -116.58, -117.80, -116.94 | -117.55 +- 0.52 | ~ -118 | - |
| 5x2 | 5 | 2 | 10 | -112.06, -112.21, -111.72, -111.98, -111.70, -111.90, -111.89, -112.03, -111.93, -112.11 | -111.95 +- 0.16 | - (ablation) | - |
| 15x2 | 15 | 2 | 10 | -118.39, -118.41, -116.88, -118.40, -117.91, -117.69, -116.84, -118.08, -120.40, -118.81 | -118.18 +- 1.02 | - (ablation) | - |
| 15x4 | 15 | 4 | 10 | -129.41, -132.98, -125.34, -122.75, -127.82, -126.89, -124.22, -123.95, -126.39, -136.48 | -127.62 +- 4.30 | - (ablation) | - |

## Reference

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 10 | -9.66, -9.69, -9.42, -9.86, -9.54, -9.48, -9.49, -9.67, -9.66, -9.85 | -9.63 +- 0.15 | ~ -10 (all configs; 5 epochs slower) | - |
| B | 10 | 1 | 10 | -9.62, -9.65, -9.51, -9.64, -9.49, -9.32, -9.51, -9.63, -9.65, -9.79 | -9.58 +- 0.13 | ~ -10 (all configs; 5 epochs slower) | - |
| C | 15 | 1 | 10 | -9.73, -9.83, -9.58, -9.75, -9.46, -9.39, -9.59, -9.77, -9.68, -9.97 | -9.68 +- 0.17 | ~ -10 (all configs; 5 epochs slower) | - |
| D | 10 | 2 | 10 | -9.69, -9.85, -9.51, -9.75, -9.52, -9.41, -9.62, -9.80, -9.71, -9.92 | -9.68 +- 0.16 | ~ -10 (all configs; 5 epochs slower) | - |
| E | 10 | 4 | 10 | -9.89, -9.89, -9.71, -9.89, -9.66, -9.54, -9.75, -9.86, -9.88, -10.02 | -9.81 +- 0.14 | ~ -10 (all configs; 5 epochs slower) | - |
| 5x2 | 5 | 2 | 10 | -9.63, -9.65, -9.42, -9.61, -9.41, -9.40, -9.49, -9.68, -9.73, -9.74 | -9.58 +- 0.13 | - (ablation) | - |
| 15x2 | 15 | 2 | 10 | -9.88, -9.86, -9.83, -10.02, -9.58, -9.65, -9.73, -9.93, -9.96, -10.19 | -9.86 +- 0.18 | - (ablation) | - |
| 15x4 | 15 | 4 | 10 | -10.41, -10.30, -9.97, -10.23, -9.96, -9.85, -9.90, -9.94, -10.47, -10.32 | -10.13 +- 0.23 | - (ablation) | - |

## Comm (Tanh, as in Table 16)

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 10 | -12.52, -12.31, -12.84, -13.26, -12.69, -13.00, -13.30, -21.40, -14.27, -13.07 | -13.87 +- 2.70 | ~ -12 (all configs; 5 epochs slower) | - |
| B | 10 | 1 | 10 | -12.15, -12.01, -12.38, -12.81, -12.31, -12.60, -12.64, -12.36, -13.50, -12.66 | -12.54 +- 0.42 | ~ -12 (all configs; 5 epochs slower) | - |
| C | 15 | 1 | 10 | -12.08, -12.44, -12.33, -12.62, -12.20, -12.43, -12.65, -12.29, -13.29, -12.56 | -12.49 +- 0.34 | ~ -12 (all configs; 5 epochs slower) | - |
| D | 10 | 2 | 10 | -12.06, -11.98, -12.28, -12.70, -12.28, -12.47, -12.57, -12.29, -13.36, -12.67 | -12.47 +- 0.40 | ~ -12 (all configs; 5 epochs slower) | - |
| E | 10 | 4 | 10 | -12.59, -12.01, -12.32, -12.72, -12.26, -12.52, -12.63, -12.31, -13.32, -12.66 | -12.53 +- 0.35 | ~ -12 (all configs; 5 epochs slower) | - |

## Comm (ReLU, as in the authors' train_mpe_comm.sh)

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 10 | -12.13, -12.24, -12.43, -12.84, -12.63, -12.57, -12.68, -12.59, -13.49, -12.72 | -12.63 +- 0.37 | ~ -12 (all configs; 5 epochs slower) | - |
| B | 10 | 1 | 10 | -11.96, -11.99, -12.25, -12.61, -12.21, -12.37, -12.45, -12.30, -13.29, -12.50 | -12.39 +- 0.38 | ~ -12 (all configs; 5 epochs slower) | - |
| C | 15 | 1 | 10 | -11.95, -11.87, -12.24, -12.56, -12.11, -12.33, -12.43, -12.21, -13.20, -12.46 | -12.34 +- 0.37 | ~ -12 (all configs; 5 epochs slower) | - |
| D | 10 | 2 | 10 | -12.01, -12.03, -12.18, -12.50, -12.21, -12.35, -12.45, -12.20, -13.17, -12.45 | -12.36 +- 0.33 | ~ -12 (all configs; 5 epochs slower) | - |
| E | 10 | 4 | 10 | -11.99, -12.29, -12.19, -12.57, -12.11, -12.37, -12.46, -12.17, -13.19, -12.44 | -12.38 +- 0.34 | ~ -12 (all configs; 5 epochs slower) | - |
| 5x2 | 5 | 2 | 10 | -12.13, -12.03, -12.27, -12.67, -12.22, -12.46, -12.54, -12.38, -13.27, -12.58 | -12.46 +- 0.35 | - (ablation) | - |
| 15x2 | 15 | 2 | 10 | -11.93, -11.88, -12.16, -12.53, -12.09, -12.31, -12.44, -12.20, -13.14, -12.48 | -12.32 +- 0.36 | - (ablation) | - |
| 15x4 | 15 | 4 | 10 | -11.97, -11.92, -12.22, -12.55, -12.13, -12.37, -12.49, -12.22, -13.15, -12.46 | -12.35 +- 0.35 | - (ablation) | - |

