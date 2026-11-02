#!/bin/bash
# Sweep of PPO epoch x num_mini_batch configs (A-E) for MPE simple_reference.
# Usage:  bash train_mpe_reference_sweep.sh            # all configs, seeds 1 2
#         SEEDS="1" bash train_mpe_reference_sweep.sh   # only seed 1
#         CONFIGS="A B" bash train_mpe_reference_sweep.sh
cd "$(dirname "$0")" || exit 1
# make the repo-root package `onpolicy` importable (RL-Project/onpolicy)
export PYTHONPATH="$(cd ../../.. && pwd):$PYTHONPATH"

env="MPE"
scenario="simple_reference"
num_landmarks=3
num_agents=2
algo="rmappo"

SEEDS=${SEEDS:-"1 2"}
CONFIGS=${CONFIGS:-"A B C D E"}

# name:ppo_epoch:num_mini_batch
declare -A EPOCH=( [A]=5  [B]=10 [C]=15 [D]=10 [E]=10 )
declare -A MB=(    [A]=1  [B]=1  [C]=1  [D]=2  [E]=4  )

for cfg in ${CONFIGS}; do
  for seed in ${SEEDS}; do
    exp="${cfg}"
    echo "=== config ${cfg}: ppo_epoch=${EPOCH[$cfg]} num_mini_batch=${MB[$cfg]} seed=${seed} ==="
    CUDA_VISIBLE_DEVICES=0 python ../train/train_mpe.py \
      --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
      --scenario_name ${scenario} --num_agents ${num_agents} --num_landmarks ${num_landmarks} \
      --seed ${seed} --n_training_threads 1 --n_rollout_threads 128 \
      --num_mini_batch ${MB[$cfg]} --episode_length 25 --num_env_steps 3000000 \
      --ppo_epoch ${EPOCH[$cfg]} --gain 0.01 --lr 7e-4 --critic_lr 7e-4 \
      --wandb_name "quanxingrun" --user_name "quanxingrun-university-of-z-rich"
  done
done