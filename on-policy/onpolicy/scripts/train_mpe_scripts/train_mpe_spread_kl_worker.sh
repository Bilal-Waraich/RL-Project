#!/bin/sh
# Parallel worker for the Spread KL diagnostics: why do more PPO updates per
# batch hurt?  Two modes, selected with MODE:
#
#   MODE=log   rerun the key configs unchanged, but log the approximate KL of
#              every mini-batch update to kl_curve.csv inside the run dir
#   MODE=stop  same configs with KL-based early stopping: the PPO update is
#              aborted as soon as one mini-batch update exceeds KL_THRESHOLD
#
#   Configuration | PPO epochs | Mini-batches   (names follow the E2/E3 ablations)
#   A             |  5         |  1             (good config, control)
#   5x2           |  5         |  2             (splitting harmless at 5 epochs)
#   C             | 15         |  1             (epochs hurt)
#   15x2          | 15         |  2             (worst cell: epochs x mini-batches)
#
# Hyperparameters follow train_mpe_spread_worker.sh (20M env steps, 3 agents,
# --use_ReLU, shared policy). NOTE: --use_wandb is a store_false flag, so it
# must be PASSED to disable wandb (omitting it leaves wandb on, which then
# demands an API key). Runs without wandb, so the per-run outputs live under
# .../runN/ and are collected with find.
# Run from this directory:
#   MODE=log              PYTHON_BIN=<python> sh train_mpe_spread_kl_worker.sh
#   MODE=stop KL_THR=0.02 PYTHON_BIN=<python> sh train_mpe_spread_kl_worker.sh
#
# Outputs land in ../results/spread_kl/:
#   spr_<cfg>_ep<E>_mb<M>_seed<S>_kllog.csv        learning curve of the run
#   spr_<cfg>_ep<E>_mb<M>_seed<S>_kllog_kl.csv     per-update KL trace
#   ..._klstop<T><same names>                      for the early-stop mode
# Runs with NUM_ENV_STEPS != 20000000 get a _smoke<N>k suffix (cloud smoke queue).
# A job whose learning-curve CSV already exists is skipped; a claimed job is
# never re-run (remove its directory under .claims/ to retry a crashed job).
#
# KL_THRESHOLD should be calibrated from the MODE=log runs, e.g. the ~95th
# percentile of config A's per-update KL, so that early stopping barely
# touches A while truncating the late updates of the 15-epoch configs.

MODE=${MODE:-log}
KL_THRESHOLD=${KL_THRESHOLD:-0.02}

env="MPE"
scenario="simple_spread"
num_landmarks=3
num_agents=3
algo="rmappo"
seed_max=3

case "${MODE}" in
    log)  mode_tag="kllog"; extra_flags="" ;;
    stop) thr_tag=`echo "${KL_THRESHOLD}" | tr -d '.'`
          mode_tag="klstop${thr_tag}"; extra_flags="--use_kl_early_stop --kl_threshold ${KL_THRESHOLD}" ;;
    *) echo "MODE must be 'log' or 'stop'"; exit 1 ;;
esac

# Tag any run that is not the real 20M steps (e.g. the 60k smoke queue on the
# cloud worker) so its CSVs never collide with 20M-step results in the collect
# dir: spr_A_ep5_mb1_seed1_kllog_smoke60k.csv vs spr_A_ep5_mb1_seed1_kllog.csv.
steps=${NUM_ENV_STEPS:-20000000}
steps_tag=""
if [ "${steps}" != "20000000" ]; then
    steps_tag="_smoke$((steps / 1000))k"
fi

collect_dir="../results/spread_kl"
claim_dir="${collect_dir}/.claims"
mkdir -p "${claim_dir}"

PYTHON_BIN=${PYTHON_BIN:-python}

# jobs interleaved across configs so parallel workers stay balanced
for seed in `seq ${seed_max}`;
do
    for cfg_spec in "A 5 1" "5x2 5 2" "C 15 1" "15x2 15 2";
    do
        set -- ${cfg_spec}
        cfg=$1
        ppo_epoch=$2
        num_mini_batch=$3

        exp="spr_${cfg}_ep${ppo_epoch}_mb${num_mini_batch}_seed${seed}_${mode_tag}${steps_tag}"
        out_csv="${collect_dir}/${exp}.csv"
        out_kl_csv="${collect_dir}/${exp}_kl.csv"

        # skip if done already, claim atomically otherwise
        [ -f "${out_csv}" ] && continue
        mkdir "${claim_dir}/${exp}" 2>/dev/null || continue

        echo "=== worker $$: mode ${MODE} config ${cfg} (ppo_epoch=${ppo_epoch}, num_mini_batch=${num_mini_batch}), seed ${seed} ==="
        CUDA_VISIBLE_DEVICES= MALLOC_ARENA_MAX=2 ${PYTHON_BIN} ../train/train_mpe.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
        --scenario_name ${scenario} --num_agents ${num_agents} --num_landmarks ${num_landmarks} --seed ${seed} \
        --n_training_threads 1 --n_rollout_threads 128 --num_mini_batch ${num_mini_batch} --episode_length 25 --num_env_steps ${NUM_ENV_STEPS:-20000000} \
        --ppo_epoch ${ppo_epoch} --use_ReLU --gain 0.01 --lr 7e-4 --critic_lr 7e-4 --use_wandb ${extra_flags}

        # collect the learning curve and the per-update KL trace of this run
        run_dir=`find ../results/MPE/${scenario}/${algo}/${exp} -name learning_curve.csv | sed 's|/learning_curve.csv||' | head -1`
        if [ -z "${run_dir}" ]; then
            echo "worker $$: ERROR: no learning_curve.csv under ../results/MPE/${scenario}/${algo}/${exp} for ${exp}; job failed, not collected"
            continue
        fi
        cp "${run_dir}/learning_curve.csv" "${out_csv}"
        cp "${run_dir}/kl_curve.csv" "${out_kl_csv}"
        echo "worker $$: collected ${run_dir} -> ${out_csv}, ${out_kl_csv}"
    done
done

echo "worker $$: no jobs left"
