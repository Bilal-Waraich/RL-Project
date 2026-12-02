# BenchMARL MAPPO on MPE

A reimplementation of the original `rmappo` MPE runs in [BenchMARL](https://github.com/facebookresearch/BenchMARL)
(TorchRL), written by Xingrun. `onpolicy_mappo.py` holds the setup that all tasks share. Its docstrings list every
change made to match the original code (ValueNorm, network and initialisation, MPE physics, reward, action heads).
These scripts do not import the `onpolicy` package: the environments come from PettingZoo.

The results of these runs are in [`benchmarl_runs/`](../../../../benchmarl_runs/) at the repo root.

## Setup

Separate from the environment used for the original code (tested on Python 3.13, CPU):

```bash
cd on-policy/onpolicy/scripts/benchmarl_mpe
python -m pip install -r requirements.txt
```

`pettingzoo` is pinned to 1.24.3 because later versions moved MPE into `mpe2`, and torchrl still imports
`pettingzoo.mpe`.

The runs in `benchmarl_runs/` were made on Renku with the conda environment in
[`environment-benchmarl.yml`](../../../../environment-benchmarl.yml) at the repo root (Python 3.11). It installs
[`requirements-benchmarl.txt`](../../../../requirements-benchmarl.txt): the original code's dependencies plus the
same BenchMARL pins as `requirements.txt`. From the repo root:

```bash
conda env create -n benchmarl -f environment-benchmarl.yml
```

## Sweeps (configs A–E)

| Script | Task | Defaults |
| --- | --- | --- |
| `train_benchmarl_spread_sweep.sh` | `simple_spread` | 20M steps, shared policy, Tanh |
| `train_benchmarl_reference_sweep.sh` | `simple_reference` | 3M steps, shared policy, ReLU |
| `train_benchmarl_comm_sweep.sh` | `simple_speaker_listener` | 2M steps, separate policies, Tanh |
| `train_benchmarl_tag_sweep.sh` | `simple_tag` | 2M steps, predators and prey both learned, each team in its own group |
| `train_benchmarl_tag_comm_sweep.sh` | Comm and Tag | runs both sweeps with the same settings |

```bash
SEEDS="1 2 3" CONFIGS="A B C D E" JOBS=5 bash train_benchmarl_comm_sweep.sh
```

Environment variables: `SEEDS`, `CONFIGS`, `JOBS` (runs in parallel, about 1.1 GB of RAM and one core each),
`NUM_ENV_STEPS`, `LOGGERS` (`"csv wandb"` also logs to Weights & Biases, which needs `WANDB_API_KEY`), `DEVICE`,
`PYTHON` and `OUT` (output folder). The Comm and Tag sweeps also take `EXTRA` (flags added to every run).

Output goes to `../results/MPE/<scenario>/benchmarl_rmappo/<config>/seed<N>/`, which is gitignored. Copy finished runs
to `benchmarl_runs/` by hand: pointing `OUT` at `benchmarl_runs/` directly would overwrite the committed results.

The Comm variants in `benchmarl_runs/MPE/simple_speaker_listener/`:

- `benchmarl_rmappo` (ReLU, as in the shipped `train_mpe_comm.sh`): `EXTRA="--activation relu"`
- `benchmarl_rmappo_tanh` (Tanh, as in paper Table 16): the default
- `benchmarl_rmappo_tanh_nonorm`: `EXTRA="--no_value_norm --no_adv_norm"`

Set `OUT` to keep the variants in separate folders.

## Off-policy baselines on Comm

`train_benchmarl_comm_offpolicy.py` trains QMIX or MADDPG on `simple_speaker_listener` with the same network and
environment as the MAPPO runs (`compare_tanh_same/` in `benchmarl_runs/`). See its docstring for the options,
including the `--authors_qmix` and `--authors_maddpg` presets.

```bash
python train_benchmarl_comm_offpolicy.py --algo qmix --seed 1
```

The folders in `benchmarl_runs/MPE/simple_speaker_listener/compare_tanh_same/` and the flags that reproduce them
(add `--seed N`; every run is 2M steps with Tanh networks):

| Folder | Flags | Settings |
| --- | --- | --- |
| `qmix` | `--algo qmix --no_double_q --updates_per_collection 100` | plain QMIX target, 100 gradient steps per collection |
| `qmix_doubleq` | `--algo qmix` | double Q, 25 gradient steps per collection (default) |
| `qmix_doubleq_u10` | `--algo qmix --updates_per_collection 10` | double Q, 10 gradient steps per collection |
| `qmix_authors` | `--algo qmix --authors_qmix` | authors' preset: reward normalisation, 128 steps, epsilon over 50k, warm-up |
| `qmix_doubleq_fix` | `--algo qmix` | as `qmix_doubleq`, rerun after the target fix below |
| `qmix_authors_fix` | `--algo qmix --authors_qmix` | as `qmix_authors`, rerun after the target fix below |
| `maddpg` | `--algo maddpg --continuous_maddpg` | BenchMARL's continuous-action MADDPG (easier task, see the docstring) |
| `maddpg_discrete` | `--algo maddpg` | Gumbel-softmax MADDPG, 100 gradient steps per collection |
| `maddpg_authors` | `--algo maddpg --authors_maddpg` | authors' preset: MLP, reward normalisation, epsilon over 50k, warm-up |

`qmix_doubleq`, `qmix_doubleq_u10` and `qmix_authors` were made before a fix to the double-Q target (24 Nov):
before it, the target ran the GRU on the next observations only, restarting from a zero hidden state, so the target
Q(s_{t+1}) did not match the online network's. The script here has the fix, so its flags reproduce the `_fix` runs,
not those three folders. The plain-QMIX target (`--no_double_q`, folder `qmix`) and MADDPG were not changed.

## Reward scale

The original MPE code gives every agent the sum of all agents' rewards. BenchMARL logs the mean. Multiply BenchMARL
returns by 2 for Comm and Reference and by 3 for Spread before comparing them with `reproduction_runs/`.
