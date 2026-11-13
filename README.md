# MAPPO

## Reproduction with BenchMARL

This repository reproduces the MPE MAPPO experiments of this codebase with
[BenchMARL](https://github.com/facebookresearch/BenchMARL), using the hyperparameters and
settings of `onpolicy/scripts/train_mpe_scripts/train_mpe_comm.sh` (rmappo with a GRU policy,
128 parallel envs x 25-step episodes, 2M env steps, lr 7e-4, clip 0.2, entropy 0.01, GAE 0.95).
It sweeps PPO epochs and mini-batches on two MPE scenarios, `simple_speaker_listener` (comm)
and `simple_tag`:

| Configuration | PPO epochs | Mini-batches |
|---|---|---|
| A | 5  | 1 |
| B | 10 | 1 |
| C | 15 | 1 |
| D | 10 | 2 |
| E | 10 | 4 |

**Training logs:** the training logs and results of these runs are available at
https://drive.switch.ch/index.php/s/rCWRbEaiNkmZzqP

Code: `onpolicy/scripts/benchmarl_mpe/`. Install the dependencies (they are also listed in
`requirements-pip.txt`) and run the sweep:

```bash
cd onpolicy/scripts/benchmarl_mpe
python -m pip install -r requirements.txt
SEEDS=1 JOBS=5 bash train_benchmarl_tag_comm_sweep.sh
```

`simple_reference` has its own sweep, `train_benchmarl_reference_sweep.sh` (same configs A–E,
3M steps, shared policy as in `train_mpe_reference.sh`). PettingZoo's reference task differs
from onpolicy's in two more ways, both removed by `train_benchmarl_reference.py`: the reward is
patched from −dist to onpolicy's −dist² with `local_ratio=0` (again exactly ½ of onpolicy's
shared reward), and the 50 joint move×say actions use onpolicy's two-headed MultiDiscrete
policy (per-head PPO ratios summed, mean-over-heads entropy).

`simple_spread` has `train_benchmarl_spread_sweep.sh` (configs A–E, 20M steps, 3 agents,
shared policy and Tanh activations as in `train_mpe_spread.sh`). Its reward is patched to
onpolicy's (closest-agent landmark distances plus collisions, counting an agent's
self-collision as onpolicy does) with `local_ratio=0`, so each agent gets exactly ⅓ of
onpolicy's shared reward: multiply BenchMARL's spread returns by 3.

Each run needs about 1.1 GB of RAM and one CPU core; `JOBS=N` runs N at a time. Rerunning a
sweep skips runs that are already complete.

Results are written to `onpolicy/scripts/results/MPE/<scenario>/benchmarl_rmappo/<config>/seed<N>/`
(`train.log`, per-metric CSVs in `scalars/`, a marl-eval `.json` and the final checkpoint).

**Matching the original implementation.** Out of the box, BenchMARL differs from onpolicy in
ways that stop the comm task from learning to communicate (the speaker's policy collapses
early and the return plateaus). `onpolicy_mappo.py` therefore adds, all on by default:

- per-env seeds `seed + rank * 1000` (BenchMARL gave all 128 envs the same seed, so every batch
  had a single start state);
- onpolicy's ValueNorm, with the value clip and critic loss computed on normalised values;
- onpolicy's MPE integration order (PettingZoo applies each action one step later);
- onpolicy's network, layer for layer: LN(obs) → [Linear → act → LN] × 2 → GRU → LN → output;
- onpolicy's orthogonal init (action layer gain 0.01, zero biases);
- onpolicy's recurrent mini-batches: the GRU is trained on 10-step chunks (`data_chunk_length`)
  that start from the hidden state the policy had during collection, `320 / num_mini_batch`
  chunks per mini-batch.

Only all of these together reproduce onpolicy's learning curve (config A, seed 1: −12.75 vs
−12.26 for the original at 410k frames, on BenchMARL's scale). Each can be switched off
(`--no_value_norm`, `--no-onpolicy_physics`, `--no-onpolicy_net`, `--no-onpolicy_init`,
`--data_chunk_length 0`). Advantages are normalised once over each agent's whole batch, as in
onpolicy (torchrl would normalise per mini-batch).

**Reward scale.** The onpolicy MPE env gives each agent the *sum* of both agents' rewards, so
its logged comm returns are exactly 2× BenchMARL's for the same behaviour. Halve onpolicy's
numbers (or double BenchMARL's) before comparing.


## New Update！！！We support SMAC V2 now～

Chao Yu*, Akash Velu*, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu. 

This repository implements MAPPO, a multi-agent variant of PPO. The implementation in this repositorory is used in the paper "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (https://arxiv.org/abs/2103.01955). This repository is heavily based on https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail. We also make the off-policy repo public, please feel free to try that. [off-policy link](https://github.com/marlbenchmark/off-policy)

<font color="red"> All hyperparameters and training curves are reported in appendix, we would strongly suggest to double check the important factors before runing the code, such as the rollout threads, episode length, ppo epoch, mini-batches, clip term and so on. <font color='red'>Besides, we have updated the newest results on google football testbed and suggestions about the episode length and parameter-sharing in appendix, welcome to check that. </font>

<font color="red"> We have recently noticed that a lot of papers do not reproduce the mappo results correctly, probably due to the rough hyper-parameters description. We have updated training scripts for each map or scenario in /train/train_xxx_scripts/*.sh. Feel free to try that.</font>


## Environments supported:

- [StarCraftII (SMAC)](https://github.com/oxwhirl/smac)
- [Hanabi](https://github.com/deepmind/hanabi-learning-environment)
- [Multiagent Particle-World Environments (MPEs)](https://github.com/openai/multiagent-particle-envs)
- [Google Research Football (GRF)](https://github.com/google-research/football)
- [StarCraftII (SMAC) v2](https://github.com/oxwhirl/smacv2)

## 1. Usage
**WARNING: by default all experiments assume a shared policy by all agents i.e. there is one neural network shared by all agents**

All core code is located within the onpolicy folder. The algorithms/ subfolder contains algorithm-specific code
for MAPPO. 

* The envs/ subfolder contains environment wrapper implementations for the MPEs, SMAC, and Hanabi. 

* Code to perform training rollouts and policy updates are contained within the runner/ folder - there is a runner for 
each environment. 

* Executable scripts for training with default hyperparameters can be found in the scripts/ folder. The files are named
in the following manner: train_algo_environment.sh. Within each file, the map name (in the case of SMAC and the MPEs) can be altered. 
* Python training scripts for each environment can be found in the scripts/train/ folder. 

* The config.py file contains relevant hyperparameter and env settings. Most hyperparameters are defaulted to the ones
used in the paper; however, please refer to the appendix for a full list of hyperparameters used. 


## 2. Installation

 Here we give an example installation on CUDA == 10.1. For non-GPU & other CUDA version installation, please refer to the [PyTorch website](https://pytorch.org/get-started/locally/). We remark that this repo. does not depend on a specific CUDA version, feel free to use any CUDA version suitable on your own computer.

``` Bash
# create conda environment
conda create -n marl python==3.6.1
conda activate marl
pip install torch==1.5.1+cu101 torchvision==0.6.1+cu101 -f https://download.pytorch.org/whl/torch_stable.html
```

```
# install on-policy package
cd on-policy
pip install -e .
```

Even though we provide requirement.txt, it may have redundancy. We recommend that the user try to install other required packages by running the code and finding which required package hasn't installed yet.

### 2.1 StarCraftII [4.10](http://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip)

   

``` Bash
unzip SC2.4.10.zip
# password is iagreetotheeula
echo "export SC2PATH=~/StarCraftII/" >> ~/.bashrc
```

* download SMAC Maps, and move it to `~/StarCraftII/Maps/`.

* To use a stableid, copy `stableid.json` from https://github.com/Blizzard/s2client-proto.git to `~/StarCraftII/`.

For SMAC v2, please refer to https://github.com/oxwhirl/smacv2.git. Make sure you have the `32x32_flat.SC2Map` map file in your `SMAC_Maps` folder.

### 2.2 Hanabi
Environment code for Hanabi is developed from the open-source environment code, but has been slightly modified to fit the algorithms used here.  
To install, execute the following:
``` Bash
pip install cffi
cd envs/hanabi
mkdir build & cd build
cmake ..
make -j
```
Here are all hanabi [models](https://drive.google.com/drive/folders/1RIcP_rG9NY9UzaWfFsIncDcjASk5h4Nx?usp=sharing).

### 2.3 MPE

``` Bash
# install this package first
pip install seaborn
```

There are 3 Cooperative scenarios in MPE:

* simple_spread
* simple_speaker_listener, which is 'Comm' scenario in paper
* simple_reference

### 2.4 GRF

Please see the [football](https://github.com/google-research/football/blob/master/README.md) repository to install the football environment.

## 3.Train
Here we use train_mpe.sh as an example:
```
cd onpolicy/scripts
chmod +x ./train_mpe.sh
./train_mpe.sh
```
Local results are stored in subfold scripts/results. Note that we use Weights & Bias as the default visualization platform; to use Weights & Bias, please register and login to the platform first. More instructions for using Weights&Bias can be found in the official [documentation](https://docs.wandb.ai/). Adding the `--use_wandb` in command line or in the .sh file will use Tensorboard instead of Weights & Biases. 

We additionally provide `./eval_hanabi_forward.sh` for evaluating the hanabi score over 100k trials. 

## 4. Publication

If you find this repository useful, please cite our [paper](https://arxiv.org/abs/2103.01955):
```
@inproceedings{
yu2022the,
title={The Surprising Effectiveness of {PPO} in Cooperative Multi-Agent Games},
author={Chao Yu and Akash Velu and Eugene Vinitsky and Jiaxuan Gao and Yu Wang and Alexandre Bayen and Yi Wu},
booktitle={Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
year={2022}
}
```

