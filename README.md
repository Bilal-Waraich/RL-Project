# MAPPO on MPE: BenchMARL reproduction

This repository reproduces the MPE experiments of the original MAPPO code
([on-policy](https://github.com/marlbenchmark/on-policy), "The Surprising Effectiveness of PPO in
Cooperative Multi-Agent Games") with [BenchMARL](https://github.com/facebookresearch/BenchMARL).

## Results and training logs

**All result data and training logs are here:
https://drive.switch.ch/index.php/s/rCWRbEaiNkmZzqP**

The folder holds the output of the training sweeps in this repository. Each run is stored as

```
MPE/<scenario>/benchmarl_rmappo/<config>/seed<N>/
    train.log           full console log of the run
    .../scalars/*.csv   one CSV per logged metric (returns, losses, entropy, ...)
    .../*.json          marl-eval summary of the evaluation episodes
    .../checkpoints/    final policy and critic weights
```

where `<scenario>` is `simple_speaker_listener` (the "comm" task), `simple_tag`,
`simple_reference` or `simple_spread`, and `<config>` is one of the PPO settings swept:

| Configuration | PPO epochs | Mini-batches |
|---|---|---|
| A | 5  | 1 |
| B | 10 | 1 |
| C | 15 | 1 |
| D | 10 | 2 |
| E | 10 | 4 |

All other settings follow the original `train_mpe_<scenario>.sh` scripts (recurrent MAPPO with a
GRU, 128 parallel environments × 25-step episodes, lr 7e-4, clip 0.2, GAE λ 0.95).

**Reward scale.** The original MPE environment gives every agent the sum of all agents' rewards;
BenchMARL gives each agent the mean. To compare with the original MAPPO numbers, multiply the
BenchMARL returns by 2 for comm and reference and by 3 for spread.

## Reproducing the results

The code is in `onpolicy/scripts/benchmarl_mpe/` (see the docstrings of `onpolicy_mappo.py` for
every change made to match the original implementation).

```bash
cd onpolicy/scripts/benchmarl_mpe
python -m pip install -r requirements.txt
SEEDS="1 2 3" JOBS=5 bash train_benchmarl_comm_sweep.sh
```

The other sweeps are `train_benchmarl_tag_sweep.sh`, `train_benchmarl_reference_sweep.sh` and
`train_benchmarl_spread_sweep.sh`. Results are written to `onpolicy/scripts/results/`. Each run
needs about 1.1 GB of RAM and one CPU core; `JOBS=N` runs N at a time. To log to Weights & Biases
add `LOGGERS="csv wandb"` and set `WANDB_API_KEY`.
