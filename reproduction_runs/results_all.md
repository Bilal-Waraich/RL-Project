# MAPPO reproduction - all results (Kaggle CPU, 128 envs)

Updated 2026-11-02T11:03:51+00:00 UTC. Final return = mean of last 10% of training episode-reward points.
Paper values read off Fig. 6 by eye (about +-2).

## Spread

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 2 | -112.46, -112.20 | -112.33 +- 0.18 | ~ -112 | pending s3, pending s4, pending s5 |
| B | 10 | 1 | 2 | -112.43, -113.26 | -112.84 +- 0.59 | ~ -112 | pending s3, pending s4, pending s5 |
| C | 15 | 1 | 1 | -114.60 | -114.60 | ~ -115 | running s2, pending s3, pending s4, pending s5 |
| D | 10 | 2 | 1 | -114.41 | -114.41 | ~ -115 | running s2, pending s3, pending s4, pending s5 |
| E | 10 | 4 | 1 | -117.54 | -117.54 | ~ -118 | running s2, pending s3, pending s4, pending s5 |

## Reference

| Config | Epochs | Mini-batches | Seeds done | Final returns | Mean +- std | Paper | Running/pending |
|---|---|---|---|---|---|---|---|
| A | 5 | 1 | 0 | - | - | ~ -10 (all configs; 5 epochs slower) | running s1, pending s2, pending s3, pending s4, pending s5 |
| B | 10 | 1 | 0 | - | - | ~ -10 (all configs; 5 epochs slower) | running s1, pending s2, pending s3, pending s4, pending s5 |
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

