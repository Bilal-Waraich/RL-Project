#!/bin/bash
# Run BOTH BenchMARL MPE sweeps with identical settings (see onpolicy_mappo.py):
#   simple_speaker_listener (comm)  -> ../results/MPE/simple_speaker_listener/benchmarl_rmappo
#   simple_tag                      -> ../results/MPE/simple_tag/benchmarl_rmappo
# each over 5 PPO settings x 3 seeds = 15 runs per scenario, 30 runs total:
#
#   config  ppo_epoch  num_mini_batch
#     A         5            1
#     B        10            1
#     C        15            1
#     D        10            2
#     E        10            4
#   seeds 1 2 3
#
# Usage:  bash train_benchmarl_tag_comm_sweep.sh
#         SCENARIOS="tag" bash train_benchmarl_tag_comm_sweep.sh      # only one scenario
#         JOBS=4 PYTHON=/path/to/env/bin/python bash train_benchmarl_tag_comm_sweep.sh
#         LOGGERS="csv wandb" DEVICE=cuda bash train_benchmarl_tag_comm_sweep.sh
# Any of SEEDS / CONFIGS / NUM_ENV_STEPS / LOGGERS / DEVICE / JOBS / PYTHON / EXTRA
# is passed through to the per-scenario sweep scripts. (OUT is not: each scenario keeps
# its own results folder.)
cd "$(dirname "$0")" || exit 1
unset OUT

SCENARIOS=${SCENARIOS:-"comm tag"}
export SEEDS=${SEEDS:-"1 2 3"}
export CONFIGS=${CONFIGS:-"A B C D E"}

status=0
for sc in ${SCENARIOS}; do
  echo "################ scenario: ${sc} ################"
  if ! bash "train_benchmarl_${sc}_sweep.sh"; then
    echo "scenario ${sc}: some runs FAILED" >&2
    status=1
  fi
done
exit ${status}
