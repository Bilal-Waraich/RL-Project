# BenchMARL runs on MPE

Training results of the BenchMARL implementation (TorchRL) on the three MPE tasks, copied from the
SWITCHdrive share `xafyTjjtyFpCoaD`. The folder layout matches the run output folder
`onpolicy/scripts/results/MPE/` (which is gitignored).

The code that produced these runs is in
[`on-policy/onpolicy/scripts/benchmarl_mpe/`](../on-policy/onpolicy/scripts/benchmarl_mpe/), which has its own
README on setup and on how to rerun each folder.

Only results are kept: scalar CSVs, BenchMARL JSON summaries, `hparams0.txt`, `train.log` and
`wandb/.../output.log`. Model checkpoints (`*.pt`), `config.pkl`, wandb binaries and debug logs are left out.

| Folder | What it is |
| --- | --- |
| `MPE/simple_spread/benchmarl_rmappo/` | MAPPO configs A–E (epochs × mini-batches), 3 seeds |
| `MPE/simple_reference/benchmarl_rmappo/` | MAPPO configs A–E, 3 seeds |
| `MPE/simple_speaker_listener/benchmarl_rmappo/` | Comm, MAPPO ReLU, configs A–E |
| `MPE/simple_speaker_listener/benchmarl_rmappo_tanh/` | Comm, MAPPO Tanh, configs A–E, 3 seeds |
| `MPE/simple_speaker_listener/benchmarl_rmappo_tanh_nonorm/` | Comm, MAPPO Tanh without value/advantage normalisation |
| `MPE/simple_speaker_listener/compare_tanh_same/` | Comm, off-policy baselines with Tanh networks: QMIX, double-Q QMIX variants, MADDPG (continuous, Gumbel, authors' settings) |

Configs: A = 5×1, B = 10×1, C = 15×1, D = 10×2, E = 10×4 (PPO epochs × mini-batches).

Notes for reading the data:

- BenchMARL logs the **mean** of the agents' rewards; the on-policy MPE code logs the **sum**. Multiply BenchMARL
  returns by the number of agents (Spread ×3, Reference ×2, Comm ×2) before comparing with `reproduction_runs/`.
- One BenchMARL iteration is 3200 environment steps; CSV row `i` is the state after `i + 1` iterations.
- Some seeds were uploaded without `scalars/` CSVs; their training return is in the tqdm lines of `output.log` /
  the `*_seedN.log` files.
- `FAILED` marker files come from the run script as uploaded. In Reference and Comm they are left over from earlier
  attempts: those runs finished (`RUN COMPLETE` in `train.log`, full CSVs). The `simple_spread` runs in this share
  stopped with an error and have no scalar CSVs.
