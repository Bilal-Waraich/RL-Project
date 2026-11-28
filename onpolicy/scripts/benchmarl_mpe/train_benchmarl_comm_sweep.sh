#!/bin/bash
# BenchMARL reproduction of train_mpe_comm.sh (MPE simple_speaker_listener, MAPPO+GRU,
# separated policies, 128 envs x 25 steps, 2M env steps, lr 7e-4) swept over:
#
#   config  ppo_epoch  num_mini_batch
#     A         5            1
#     B        10            1
#     C        15            1
#     D        10            2
#     E        10            4
#   seeds 1 2 3
#
# Usage:  bash train_benchmarl_comm_sweep.sh                    # all 15 runs, sequentially
#         CONFIGS="A B" SEEDS="1" bash train_benchmarl_comm_sweep.sh
#         LOGGERS="csv wandb" DEVICE=cuda bash train_benchmarl_comm_sweep.sh
#         PYTHON=/path/to/env/bin/python bash train_benchmarl_comm_sweep.sh
#         JOBS=5 bash train_benchmarl_comm_sweep.sh             # run 5 jobs in parallel
#         FORCE=1 bash train_benchmarl_comm_sweep.sh            # also rerun runs that are already complete
# Rerunning the same command only runs what is missing: complete runs in OUT are skipped.
# Each run trains in a local work folder (WORK, default $TMPDIR or /tmp) and is copied into
# OUT only when it has finished, so OUT (e.g. a cloud-storage mount) only ever receives
# finished, closed files; while it runs, OUT/.../train.log.partial shows its progress.
cd "$(dirname "$0")" || exit 1

SEEDS=${SEEDS:-"1 2 3"}
CONFIGS=${CONFIGS:-"A B C D E"}
NUM_ENV_STEPS=${NUM_ENV_STEPS:-2000000}
LOGGERS=${LOGGERS:-"csv"}
DEVICE=${DEVICE:-"cpu"}
JOBS=${JOBS:-1}
PYTHON=${PYTHON:-python}
EXTRA=${EXTRA:-}             # extra flags for every run, e.g. EXTRA="--no_value_norm --no_adv_norm"
WORK=${WORK:-${TMPDIR:-/tmp}/benchmarl_work/comm}
LIVE_COPY=${LIVE_COPY:-60}   # seconds between copies of the running log into OUT
OUT=${OUT:-"../results/MPE/simple_speaker_listener/benchmarl_rmappo"}

# Fail fast if the BenchMARL stack is missing from this python (see requirements.txt).
if ! "${PYTHON}" -c "import benchmarl, torchrl, pygame; from pettingzoo.mpe import simple_speaker_listener_v4" >/dev/null 2>&1; then
  echo "ERROR: '${PYTHON}' cannot import benchmarl / torchrl / pygame / pettingzoo.mpe:" >&2
  "${PYTHON}" -c "import benchmarl, torchrl, pygame; from pettingzoo.mpe import simple_speaker_listener_v4" 2>&1 | tail -n 3 >&2
  echo "Install with: ${PYTHON} -m pip install -r requirements.txt  (or set PYTHON=...)" >&2
  exit 1
fi

# Python output goes straight into train.log (no buffering), so nothing is lost on exit.
# Fail fast if W&B logging is requested but no API key is available (wandb.init would stop
# every run after ~20 s). An offline/disabled WANDB_MODE needs no key.
case " ${LOGGERS} " in *" wandb "*)
  if [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs "api.wandb.ai" "${NETRC:-${HOME}/.netrc}" \
     && [ "${WANDB_MODE:-}" != offline ] && [ "${WANDB_MODE:-}" != disabled ]; then
    echo "ERROR: LOGGERS includes wandb but no W&B API key is set (WANDB_API_KEY or wandb login)." >&2
    echo "Set the key, use WANDB_MODE=offline (sync later with wandb sync), or drop wandb from LOGGERS." >&2
    exit 1
  fi ;;
esac

export PYTHONUNBUFFERED=1
MARKER="RUN COMPLETE"   # last line train_benchmarl_*.py prints after flushing all results to disk

# A run counts as finished only if its train.log, synced to disk, ends with the marker.
is_complete() { [ -s "$1/train.log" ] && tail -n 3 "$1/train.log" | grep -q "^${MARKER}"; }

# Run one training job in its local work folder, then publish the finished run into OUT.
run_one() {
  local dir=$1 work=$2 tag=$3; shift 3
  local start=$(date +%s)
  rm -rf "${work}"; mkdir -p "${work}" "${dir}"; rm -f "${dir}/FAILED"
  "${PYTHON}" "$@" --save_folder "${work}" > "${work}/train.log" 2>&1 &
  local pid=$!
  # mirror the running log into OUT as train.log.partial, so progress is visible there
  ( while kill -0 ${pid} 2>/dev/null; do
      cp "${work}/train.log" "${dir}/train.log.partial" 2>/dev/null
      for _ in $(seq $(( LIVE_COPY / 5 + 1 ))); do kill -0 ${pid} 2>/dev/null || break; sleep 5; done
    done ) &
  local mirror=$!
  wait ${pid}; local rc=$?
  wait ${mirror} 2>/dev/null
  sync
  # publish: copy the whole finished run folder into OUT, sync, and verify train.log arrived intact
  cp -a "${work}/." "${dir}/" && sync && cmp -s "${work}/train.log" "${dir}/train.log"
  local copied=$?
  rm -f "${dir}/train.log.partial"
  if [ ${rc} -eq 0 ] && [ ${copied} -eq 0 ] && is_complete "${dir}"; then
    rm -rf "${work}"
    echo "[OK]     ${tag} ($(( $(date +%s) - start ))s) -> ${dir}"
  else
    touch "${dir}/FAILED"; sync
    if [ ${rc} -ne 0 ]; then
      echo "[FAILED] ${tag} after $(( $(date +%s) - start ))s (exit ${rc}) -- last lines of train.log:" >&2
    elif [ ${copied} -ne 0 ]; then
      echo "[FAILED] ${tag}: could not copy the finished run into ${dir} (kept in ${work})" >&2
    else
      echo "[INCOMPLETE] ${tag}: exited without '${MARKER}' in train.log (kept in ${work})" >&2
    fi
    tail -n 15 "${work}/train.log" | sed 's/^/    /' >&2
  fi
}

declare -A EPOCH=( [A]=5 [B]=10 [C]=15 [D]=10 [E]=10 )
declare -A MB=(    [A]=1 [B]=1  [C]=1  [D]=2  [E]=4  )

for cfg in ${CONFIGS}; do
  for seed in ${SEEDS}; do
    run="${cfg}_ep${EPOCH[$cfg]}_mb${MB[$cfg]}/seed${seed}"
    dir="${OUT}/${run}"
    if [ "${FORCE:-0}" != "1" ] && is_complete "${dir}"; then
      echo "[SKIP]   config ${cfg} seed ${seed}: already complete in ${dir}"
      continue
    fi
    echo "=== config ${cfg}: ppo_epoch=${EPOCH[$cfg]} num_mini_batch=${MB[$cfg]} seed=${seed} -> ${dir} ==="
    run_one "${dir}" "${WORK}/${run}" "config ${cfg} seed ${seed}" train_benchmarl_comm.py \
      --ppo_epoch "${EPOCH[$cfg]}" --num_mini_batch "${MB[$cfg]}" --seed "${seed}" \
      --num_env_steps "${NUM_ENV_STEPS}" \
      --loggers ${LOGGERS} --device "${DEVICE}" ${EXTRA} &
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do wait -n; done
  done
done
wait            # every background run has finished and been copied into OUT
sync            # flush anything still cached for the whole results tree
# Final check: every run of this sweep must have a complete train.log on disk.
n_bad=0
for cfg in ${CONFIGS}; do
  for seed in ${SEEDS}; do
    dir="${OUT}/${cfg}_ep${EPOCH[$cfg]}_mb${MB[$cfg]}/seed${seed}"
    if ! is_complete "${dir}"; then
      echo "NOT COMPLETE on disk: ${dir}/train.log" >&2
      n_bad=$((n_bad + 1))
    fi
  done
done
if [ "${n_bad}" -gt 0 ]; then
  echo "done with ${n_bad} incomplete/FAILED run(s); see the train.log in each listed folder" >&2
  exit 1
fi
echo "done. all runs complete and written to disk, results in ${OUT}"
