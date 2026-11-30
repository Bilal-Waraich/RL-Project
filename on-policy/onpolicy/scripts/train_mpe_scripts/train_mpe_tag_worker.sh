#!/bin/sh
# Parallel worker for the competitive simple_tag (3 predators vs 1 prey) PPO
# epoch / mini-batch sweep. Start as many copies of this script as you want
# concurrent runs; each worker claims jobs atomically (mkdir), so runs are
# never duplicated.
#
# Every agent gets its own policy and critic (--share_policy -> separated
# runner): predators (agents 0-2) and prey (agent 3) have different
# observation sizes (16 vs 14) and opposing rewards.
#
#   VARIANT=ippo  (default) local critics (--use_centralized_V turns them off)
#   VARIANT=mappo centralized critics on all agents' observations
#
#   Configuration | PPO epochs | Mini-batches
#   A             |  5         |  1
#   B             | 10         |  1
#   C             | 15         |  1
#   D             | 10         |  2
#   E             | 10         |  4
#   5x2           |  5         |  2   (extra grid points, as E2/E3 of the cooperative sweep)
#   15x2          | 15         |  2
#
# Other hyperparameters as in train_mpe_comm.sh (2M steps, tanh, lr 7e-4).
# NOTE: --use_ReLU is inverted in this repo: passing it selects nn.Tanh().
# Run from this directory:  PYTHON_BIN=<python> sh train_mpe_tag_worker.sh
#
# STEPS=<env steps> (default 2000000). Other lengths use the prefix tag<N>M,
# e.g. STEPS=10000000 -> ../results/tag10M_sweep/ and tag10M_ippo_... runs.
# SNAPSHOT=<env steps> keeps a copy of all actors every N steps (default off).
# STANDARD=1 runs with the original MPE physics (--standard_mpe: action force scaled
#   by accel once instead of twice, landmarks in [-0.9, 0.9]).
# FIXED_PREY=<path to EPyMARL prey_params.pt> freezes the prey (agent 3) to EPyMARL's
#   pretrained MADDPG prey; only the predators learn.
# PREFIX=<name> overrides the run/folder prefix (default tag / tag<N>M, see above).
# N_ENV_WORKERS=<n> (default 8) runs the 128 rollout envs in n processes instead of 128
#   (--n_env_workers). Results are bit-identical (each env keeps its own random stream),
#   but a run needs ~3 GB instead of ~40 GB (every process loads PyTorch, ~360 MB).
#   N_ENV_WORKERS=0 restores the original one-process-per-env behaviour.
#
# Per-update curves land in ../results/<prefix>_sweep/
# <prefix>_<VARIANT>_<CFG>_ep<EPOCHS>_mb<MB>_seed<SEED>.csv with per-agent returns,
# predator_return, prey_return and touches_per_episode. Final models stay in
# ../results/MPE/simple_tag/rmappo/<exp>/run*/models/ (for cross-play).
# A job whose curve already exists is skipped; remove its directory under
# .claims/ to retry a crashed job.

env="MPE"
scenario="simple_tag"
num_landmarks=2
num_adversaries=3
num_good_agents=1
num_agents=4
algo="rmappo"
seed_max=${SEED_MAX:-3}
configs=${CONFIGS:-"A B C D E"}
variant=${VARIANT:-ippo}
steps=${STEPS:-2000000}
snapshot=${SNAPSHOT:-0}
standard=${STANDARD:-0}
fixed_prey=${FIXED_PREY:-}
n_env_workers=${N_ENV_WORKERS:-8}

if [ -n "${PREFIX}" ]; then
    prefix="${PREFIX}"
elif [ "${steps}" = "2000000" ]; then
    prefix="tag"
else
    prefix="tag$(( steps / 1000000 ))M"
fi

extra_flags="--n_env_workers ${n_env_workers}"
[ "${standard}" = "1" ] && extra_flags="${extra_flags} --standard_mpe"
if [ -n "${fixed_prey}" ]; then
    [ -f "${fixed_prey}" ] || { echo "FIXED_PREY ${fixed_prey} not found"; exit 1; }
    extra_flags="${extra_flags} --fixed_prey_path ${fixed_prey}"
fi

case "${variant}" in
    ippo)  critic_flag="--use_centralized_V" ;;
    mappo) critic_flag="" ;;
    *) echo "unknown VARIANT ${variant}"; exit 1 ;;
esac

collect_dir="../results/${prefix}_sweep"
claim_dir="${collect_dir}/.claims"
mkdir -p "${claim_dir}"

PYTHON_BIN=${PYTHON_BIN:-python}

# jobs interleaved across configs so parallel workers stay balanced
for seed in `seq ${seed_max}`;
do
    for cfg in ${configs};
    do
        case "${cfg}" in
            A) ppo_epoch=5;  num_mini_batch=1 ;;
            B) ppo_epoch=10; num_mini_batch=1 ;;
            C) ppo_epoch=15; num_mini_batch=1 ;;
            D) ppo_epoch=10; num_mini_batch=2 ;;
            E) ppo_epoch=10; num_mini_batch=4 ;;
            5x2)  ppo_epoch=5;  num_mini_batch=2 ;;
            15x2) ppo_epoch=15; num_mini_batch=2 ;;
            *) echo "worker $$: unknown config ${cfg}, skipped"; continue ;;
        esac

        exp="${prefix}_${variant}_${cfg}_ep${ppo_epoch}_mb${num_mini_batch}_seed${seed}"
        out_csv="${collect_dir}/${exp}.csv"

        # skip if done already, claim atomically otherwise
        [ -f "${out_csv}" ] && continue
        mkdir "${claim_dir}/${exp}" 2>/dev/null || continue

        echo "=== worker $$: ${variant} config ${cfg} (ppo_epoch=${ppo_epoch}, num_mini_batch=${num_mini_batch}), seed ${seed} ==="
        start=`date +%s`
        CUDA_VISIBLE_DEVICES= MALLOC_ARENA_MAX=2 ${PYTHON_BIN} ../train/train_mpe.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
        --scenario_name ${scenario} --num_agents ${num_agents} --num_landmarks ${num_landmarks} \
        --num_adversaries ${num_adversaries} --num_good_agents ${num_good_agents} --seed ${seed} \
        --n_training_threads 1 --n_rollout_threads 128 --num_mini_batch ${num_mini_batch} --episode_length 25 --num_env_steps ${steps} --snapshot_interval ${snapshot} \
        --ppo_epoch ${ppo_epoch} --use_ReLU --gain 0.01 --lr 7e-4 --critic_lr 7e-4 --use_wandb --share_policy ${critic_flag} ${extra_flags} \
        > "${claim_dir}/${exp}/train.log" 2>&1 || { echo "worker $$: ${exp} FAILED, see ${claim_dir}/${exp}/train.log"; continue; }

        # collect the per-update curve of this run
        csv=`ls -t ../results/MPE/${scenario}/${algo}/${exp}/run*/learning_curve.csv | head -1`
        cp "${csv}" "${out_csv}"
        echo "worker $$: ${exp} done in $(( `date +%s` - start ))s -> ${out_csv}"
    done
done

echo "worker $$: no jobs left"
