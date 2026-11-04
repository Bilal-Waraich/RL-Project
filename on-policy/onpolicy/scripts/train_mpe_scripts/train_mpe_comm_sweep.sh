#!/bin/sh
# Hyperparameter sweep over PPO epochs / mini-batches for the comm
# (simple_speaker_listener) scenario, to reproduce the paper results.
#
#   Configuration | PPO epochs | Mini-batches
#   A             |  5         |  1
#   B             | 10         |  1
#   C             | 15         |  1
#   D             | 10         |  2
#   E             | 10         |  4
#
# All other hyperparameters are identical to train_mpe_comm.sh.
# Run from this directory:  sh train_mpe_comm_sweep.sh
#
# Each run writes learning_curve.csv (per-timestep episode reward) into
# ../results/MPE/simple_speaker_listener/rmappo/<exp>/runN/; after each run the
# curve is copied to ../results/comm_sweep/<exp>_seed<seed>.csv for merging.

env="MPE"
scenario="simple_speaker_listener"
num_landmarks=3
num_agents=2
algo="rmappo" #"mappo" "ippo"
seed_max=3

collect_dir="../results/comm_sweep"
mkdir -p ${collect_dir}

PYTHON_BIN=${PYTHON_BIN:-python}

for cfg in "A 5 1" "B 10 1" "C 15 1" "D 10 2" "E 10 4";
do
    set -- ${cfg}
    cfg_name=$1
    ppo_epoch=$2
    num_mini_batch=$3

    for seed in `seq ${seed_max}`;
    do
        exp="comm_${cfg_name}_ep${ppo_epoch}_mb${num_mini_batch}"
        echo "=== config ${cfg_name} (ppo_epoch=${ppo_epoch}, num_mini_batch=${num_mini_batch}), seed ${seed} ==="
        CUDA_VISIBLE_DEVICES= ${PYTHON_BIN} ../train/train_mpe.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
        --scenario_name ${scenario} --num_agents ${num_agents} --num_landmarks ${num_landmarks} --seed ${seed} \
        --n_training_threads 1 --n_rollout_threads 128 --num_mini_batch ${num_mini_batch} --episode_length 25 --num_env_steps 2000000 \
        --ppo_epoch ${ppo_epoch} --gain 0.01 --lr 7e-4 --critic_lr 7e-4 --use_wandb --share_policy

        # collect the per-timestep episode reward curve of this run
        csv=`ls -t ../results/MPE/${scenario}/${algo}/${exp}/run*/learning_curve.csv | head -1`
        cp "${csv}" "${collect_dir}/${exp}_seed${seed}.csv"
        echo "collected ${csv} -> ${collect_dir}/${exp}_seed${seed}.csv"
    done
done

echo "all runs done, curves in ${collect_dir}"
