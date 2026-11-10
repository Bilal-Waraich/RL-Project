# MAPPO reproduction - all results (Kaggle CPU, 128 envs)

Updated 2026-11-10T09:58:37+00:00 UTC. Final return = mean of last 10% of training episode-reward points.
Paper values read off Fig. 6 by eye (about +-2).

## Spread

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 10 | -112.46, -112.20, -111.90, -111.90, -112.86, -112.03, -112.06, -111.99, -112.96, -112.52 | -112.29 +- 0.39 | ~ -112 | - |
| B | 10 | 1 | 10 | -112.43, -113.26, -112.99, -112.76, -113.27, -112.81, -113.26, -112.18, -112.73, -113.13 | -112.88 +- 0.37 | ~ -112 | - |
| C | 15 | 1 | 10 | -114.60, -115.49, -114.99, -115.47, -114.39, -114.55, -115.89, -114.28, -115.72, -114.71 | -115.01 +- 0.59 | ~ -115 | - |
| D | 10 | 2 | 10 | -114.41, -115.67, -115.32, -115.69, -115.36, -115.78, -115.47, -115.57, -115.54, -115.70 | -115.45 +- 0.40 | ~ -115 | - |
| E | 10 | 4 | 10 | -117.54, -117.41, -117.22, -117.87, -117.79, -118.31, -118.01, -116.58, -117.80, -116.94 | -117.55 +- 0.52 | ~ -118 | - |

## Reference

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 6 | -9.66, -9.69, -9.42, -9.86, -9.54, -9.48 | -9.61 +- 0.16 | ~ -10 (all configs; 5 epochs slower) | running s7, running s8, running s9, running s10 |
| B | 10 | 1 | 6 | -9.62, -9.65, -9.51, -9.64, -9.49, -9.32 | -9.54 +- 0.13 | ~ -10 (all configs; 5 epochs slower) | running s7, running s8, running s9, running s10 |
| C | 15 | 1 | 6 | -9.73, -9.83, -9.58, -9.75, -9.46, -9.39 | -9.62 +- 0.18 | ~ -10 (all configs; 5 epochs slower) | running s7, running s8, running s9, running s10 |
| D | 10 | 2 | 6 | -9.69, -9.85, -9.51, -9.75, -9.52, -9.41 | -9.62 +- 0.17 | ~ -10 (all configs; 5 epochs slower) | running s7, running s8, running s9, running s10 |
| E | 10 | 4 | 6 | -9.89, -9.89, -9.71, -9.89, -9.66, -9.54 | -9.76 +- 0.15 | ~ -10 (all configs; 5 epochs slower) | running s7, running s8, running s9, running s10 |

## Comm

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 5 | -12.52, -12.31, -12.84, -13.26, -12.69 | -12.72 +- 0.36 | ~ -12 (all configs; 5 epochs slower) | running s6, running s7, running s8, running s9, running s10 |
| B | 10 | 1 | 5 | -12.15, -12.01, -12.38, -12.81, -12.31 | -12.33 +- 0.30 | ~ -12 (all configs; 5 epochs slower) | running s6, running s7, running s8, running s9, running s10 |
| C | 15 | 1 | 5 | -12.08, -12.44, -12.33, -12.62, -12.20 | -12.33 +- 0.21 | ~ -12 (all configs; 5 epochs slower) | running s6, running s7, running s8, running s9, running s10 |
| D | 10 | 2 | 5 | -12.06, -11.98, -12.28, -12.70, -12.28 | -12.26 +- 0.28 | ~ -12 (all configs; 5 epochs slower) | running s6, running s7, running s8, running s9, running s10 |
| E | 10 | 4 | 5 | -12.59, -12.01, -12.32, -12.72, -12.26 | -12.38 +- 0.28 | ~ -12 (all configs; 5 epochs slower) | running s6, running s7, running s8, running s9, running s10 |

