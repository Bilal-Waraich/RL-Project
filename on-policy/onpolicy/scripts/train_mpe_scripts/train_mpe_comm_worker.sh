#!/bin/sh
# Parallel worker for the comm (simple_speaker_listener) PPO epoch / mini-batch
# sweep. Start as many copies of this script as you want concurrent runs; each
# worker claims jobs atomically (mkdir), so runs are never duplicated.
#
# NOTE: --use_ReLU is inverted in this repo (action='store_false'): passing the
# flag selects nn.Tanh() in algorithms/utils/mlp.py (the paper's activation).
#
#   Configuration | PPO epochs | Mini-batches
#   A             |  5         |  1
#   B             | 10         |  1
#   C             | 15         |  1
#   D             | 10         |  2
#   E             | 10         |  4
#
# All other hyperparameters are identical to train_mpe_comm.sh.
# Run from this directory:  PYTHON_BIN=<python> sh train_mpe_comm_worker.sh
#
# Per-timestep episode reward curves land in ../results/comm_sweep/
# comm_<CFG>_ep<EPOCHS>_mb<MB>_seed<SEED>.csv  (625 rows: one per PPO update).
# A job whose curve already exists is skipped; a claimed job is never re-run
# (remove its directory under .claims/ to retry a crashed job).

env="MPE"
scenario="simple_speaker_listener"
num_landmarks=3
num_agents=2
algo="rmappo" #"mappo" "ippo"
seed_max=3

collect_dir="../results/comm_sweep"
claim_dir="${collect_dir}/.claims"
mkdir -p "${claim_dir}"

PYTHON_BIN=${PYTHON_BIN:-python}

# jobs interleaved across configs so parallel workers stay balanced
for seed in `seq ${seed_max}`;
do
    for cfg_spec in "A 5 1" "B 10 1" "C 15 1" "D 10 2" "E 10 4";
    do
        set -- ${cfg_spec}
        cfg=$1
        ppo_epoch=$2
        num_mini_batch=$3

        exp="comm_${cfg}_ep${ppo_epoch}_mb${num_mini_batch}_seed${seed}"
        out_csv="${collect_dir}/${exp}.csv"

        # skip if done already, claim atomically otherwise
        [ -f "${out_csv}" ] && continue
        mkdir "${claim_dir}/${exp}" 2>/dev/null || continue

        echo "=== worker $$: config ${cfg} (ppo_epoch=${ppo_epoch}, num_mini_batch=${num_mini_batch}), seed ${seed} ==="
        CUDA_VISIBLE_DEVICES= MALLOC_ARENA_MAX=2 ${PYTHON_BIN} ../train/train_mpe.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
        --scenario_name ${scenario} --num_agents ${num_agents} --num_landmarks ${num_landmarks} --seed ${seed} \
        --n_training_threads 1 --n_rollout_threads 128 --num_mini_batch ${num_mini_batch} --episode_length 25 --num_env_steps 2000000 \
        --ppo_epoch ${ppo_epoch} --use_ReLU --gain 0.01 --lr 7e-4 --critic_lr 7e-4 --use_wandb --share_policy

        # collect the per-timestep episode reward curve of this run
        csv=`ls -t ../results/MPE/${scenario}/${algo}/${exp}/run*/learning_curve.csv | head -1`
        cp "${csv}" "${out_csv}"
        echo "worker $$: collected ${csv} -> ${out_csv}"
    done
done

echo "worker $$: no jobs left"
