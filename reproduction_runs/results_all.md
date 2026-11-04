# MAPPO reproduction - all results (Kaggle CPU, 128 envs)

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

