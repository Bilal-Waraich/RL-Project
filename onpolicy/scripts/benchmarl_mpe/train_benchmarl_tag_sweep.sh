#!/bin/bash
# BenchMARL MAPPO on MPE simple_tag (3 predators vs 1 prey, 2 obstacles) with the same
# settings as the comm sweep (MAPPO+GRU, 128 envs x 25 steps, 2M env steps, lr 7e-4),
# swept over:
#
#   config  ppo_epoch  num_mini_batch
#     A         5            1
#     B        10            1
#     C        15            1
#     D        10            2
#     E        10            4
#   seeds 1 2 3
#
# Usage:  bash train_benchmarl_tag_sweep.sh                    # all 15 runs, sequentially
#         CONFIGS="A B" SEEDS="1" bash train_benchmarl_tag_sweep.sh
#         LOGGERS="csv wandb" DEVICE=cuda bash train_benchmarl_tag_sweep.sh
#         PYTHON=/path/to/env/bin/python bash train_benchmarl_tag_sweep.sh
#         JOBS=5 bash train_benchmarl_tag_sweep.sh             # run 5 jobs in parallel
#         EXTRA="--share_policy" bash train_benchmarl_tag_sweep.sh  # share params within team
cd "$(dirname "$0")" || exit 1

SEEDS=${SEEDS:-"1 2 3"}
CONFIGS=${CONFIGS:-"A B C D E"}
NUM_ENV_STEPS=${NUM_ENV_STEPS:-2000000}
LOGGERS=${LOGGERS:-"csv"}
DEVICE=${DEVICE:-"cpu"}
JOBS=${JOBS:-1}
PYTHON=${PYTHON:-python}
OUT=${OUT:-"../results/MPE/simple_tag/benchmarl_rmappo"}
EXTRA=${EXTRA:-""}

# Fail fast if the BenchMARL stack is missing from this python (see requirements.txt).
if ! "${PYTHON}" -c "import benchmarl, torchrl, pygame; from pettingzoo.mpe import simple_tag_v3" >/dev/null 2>&1; then
  echo "ERROR: '${PYTHON}' cannot import benchmarl / torchrl / pygame / pettingzoo.mpe:" >&2
  "${PYTHON}" -c "import benchmarl, torchrl, pygame; from pettingzoo.mpe import simple_tag_v3" 2>&1 | tail -n 3 >&2
  echo "Install with: ${PYTHON} -m pip install -r requirements.txt  (or set PYTHON=...)" >&2
  exit 1
fi

# Run one training job; report success/failure and show the log tail on failure.
run_one() {
  local dir=$1 tag=$2; shift 2
  local start=$(date +%s)
  rm -f "${dir}/FAILED"
  if "${PYTHON}" "$@" > "${dir}/train.log" 2>&1; then
    echo "[OK]     ${tag} ($(( $(date +%s) - start ))s)"
  else
    touch "${dir}/FAILED"
    echo "[FAILED] ${tag} after $(( $(date +%s) - start ))s -- last lines of ${dir}/train.log:" >&2
    tail -n 15 "${dir}/train.log" | sed 's/^/    /' >&2
  fi
}

declare -A EPOCH=( [A]=5 [B]=10 [C]=15 [D]=10 [E]=10 )
declare -A MB=(    [A]=1 [B]=1  [C]=1  [D]=2  [E]=4  )

for cfg in ${CONFIGS}; do
  for seed in ${SEEDS}; do
    dir="${OUT}/${cfg}_ep${EPOCH[$cfg]}_mb${MB[$cfg]}/seed${seed}"
    mkdir -p "${dir}"
    echo "=== config ${cfg}: ppo_epoch=${EPOCH[$cfg]} num_mini_batch=${MB[$cfg]} seed=${seed} -> ${dir} ==="
    run_one "${dir}" "config ${cfg} seed ${seed}" train_benchmarl_tag.py \
      --ppo_epoch "${EPOCH[$cfg]}" --num_mini_batch "${MB[$cfg]}" --seed "${seed}" \
      --num_env_steps "${NUM_ENV_STEPS}" --save_folder "${dir}" \
      --loggers ${LOGGERS} --device "${DEVICE}" ${EXTRA} &
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do wait -n; done
  done
done
wait
n_failed=$(find "${OUT}" -name FAILED | wc -l)
if [ "${n_failed}" -gt 0 ]; then
  echo "done with ${n_failed} FAILED run(s); see the train.log next to each FAILED marker in ${OUT}" >&2
  exit 1
fi
echo "done. all runs OK, results in ${OUT}"
