#!/bin/sh
# Guarded launcher for the simple_tag runs on a 32 GB laptop.
#
#   PLAN=nov21 (default; the first batch, all finished)
#     tagstd     : configs A,B,C,E x 5 seeds, 2M steps, original MPE physics
#     tagfixprey : config B x 5 seeds, 20M steps, original MPE physics, frozen EPyMARL prey
#   PLAN=nov23
#     1. tagfixprey : configs A,C,D,E x 3 seeds, 10M steps, frozen EPyMARL prey
#     3. tagstd     : config D x 5 seeds, 2M steps (completes A-E)
#     2. evaluation : every snapshot of the tagstd runs (self-play) vs EPyMARL's prey,
#                     and every snapshot of all tagfixprey runs vs that prey
#   PLAN=nov24 (cooperative vs competitive comparison)
#     3. tagfixprey : IPPO configs 5x2, 15x2 x 3 seeds, 10M steps (the E3 grid points on Tag)
#     2. tagfixprey : MAPPO (centralized critic) configs A-E x 3 seeds, 10M steps
#     then analyse_cross_env.py (cooperative vs Tag comparison, ../results/cross_env/)
#
# Two training runs at a time, each with 8 env processes (N_ENV_WORKERS, ~3 GB per run).
# Finished runs are skipped, so the script can simply be started again after an
# interruption (remove the .claims/<run> folder of a run that was cut off first; the
# guard log lists them).
#
# Guard (every 15 s, training and evaluation): if free memory < 15 %, swap > 6 GB or
# free disk < 10 GB, everything is ended (including this script, so no later step
# starts) before macOS starts killing processes or the disk fills with swap.
#
# Run from this directory:  PLAN=nov23 sh run_tag_overnight.sh
# Logs: ../results/tag_<plan>_slot1.log, _slot2.log, _eval.log / _analysis.log, _guard.log

cd "$(dirname "$0")"
export PYTHON_BIN=${PYTHON_BIN:-../../../../.venv/bin/python}
MIN_FREE_PCT=${MIN_FREE_PCT:-15}   # guard thresholds (override only to test the guard)
MAX_SWAP_MB=${MAX_SWAP_MB:-6144}
export N_ENV_WORKERS=${N_ENV_WORKERS:-8}
PREY="$(pwd)/../../pretrained_models/epymarl_prey_params.pt"
PLAN=${PLAN:-nov21}
LOG=../results
MAIN=$$

std() { STANDARD=1 PREFIX=tagstd CONFIGS="A B C E" SEED_MAX=5 SNAPSHOT=500000 sh train_mpe_tag_worker.sh; }
fix() { STANDARD=1 PREFIX=tagfixprey STEPS=20000000 CONFIGS="B" SEED_MAX=5 SNAPSHOT=500000 FIXED_PREY="$PREY" sh train_mpe_tag_worker.sh; }
fix10() { STANDARD=1 PREFIX=tagfixprey STEPS=10000000 CONFIGS="A C D E" SEED_MAX=3 SNAPSHOT=500000 FIXED_PREY="$PREY" sh train_mpe_tag_worker.sh; }
stdD() { STANDARD=1 PREFIX=tagstd CONFIGS="D" SEED_MAX=5 SNAPSHOT=500000 sh train_mpe_tag_worker.sh; }
fixGrid() { STANDARD=1 PREFIX=tagfixprey STEPS=10000000 CONFIGS="5x2 15x2" SEED_MAX=3 SNAPSHOT=500000 FIXED_PREY="$PREY" sh train_mpe_tag_worker.sh; }
fixMappo() { VARIANT=mappo STANDARD=1 PREFIX=tagfixprey STEPS=10000000 CONFIGS="A B C D E" SEED_MAX=3 SNAPSHOT=500000 FIXED_PREY="$PREY" sh train_mpe_tag_worker.sh; }

evals() {
    set -e
    $PYTHON_BIN eval_tag_crossplay.py --baseline tagfixprey --configs A,B,C,D,E --seeds 1-5 \
        --standard_mpe --episodes 100 --independent_seeds --skip_missing
    $PYTHON_BIN eval_tag_crossplay.py --baseline tagstd --configs A,B,C,D,E --seeds 1-5 \
        --standard_mpe --episodes 500 --independent_seeds
}

guard() {
    while sleep 15; do
        kill -0 $MAIN 2>/dev/null || exit 0
        free_pct=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')
        swap_mb=$(sysctl -n vm.swapusage | awk '{for (i=1;i<=NF;i++) if ($i=="used") {v=$(i+2); sub("M","",v); print int(v)}}')
        disk_kb=$(df -k / | awk 'NR==2 {print $4}')
        reason=""
        [ -n "$free_pct" ] && [ "$free_pct" -lt "$MIN_FREE_PCT" ] && reason="free memory ${free_pct}%"
        [ -n "$swap_mb" ] && [ "$swap_mb" -gt "$MAX_SWAP_MB" ] && reason="${reason} swap ${swap_mb} MB"
        [ "$disk_kb" -lt 10000000 ] && reason="${reason} free disk $((disk_kb / 1024)) MB"
        if [ -n "$reason" ]; then
            echo "$(date '+%F %T') GUARD: ${reason} -> ending everything"
            echo "runs cut off (move their .claims/<run> and MPE/simple_tag/rmappo/<run> folders away before restarting):"
            # train_mpe.py renames its process to rmappo-MPE-<run>@marl (setproctitle),
            # so it has to be matched by that title, not by the script name
            ps -A -o command= | sed -n 's/^rmappo-MPE-\(.*\)@marl.*/  \1/p'
            kill $MAIN 2>/dev/null
            pkill -f train_mpe_tag_worker.sh; pkill -f '^rmappo-MPE-.*@marl'; pkill -f eval_tag_crossplay.py
            sleep 5   # env / pool workers exit when their parent is gone; catch any that do not
            pkill -f 'on-policy/onpolicy/.*\.venv/bin/python.*multiprocessing'
            exit 1
        fi
        # one status line every 10 minutes
        [ $(( $(date +%s) / 15 % 40 )) -eq 0 ] && echo "$(date '+%F %T') ok: free ${free_pct}%, swap ${swap_mb} MB, disk $((disk_kb / 1048576)) GB"
    done
}

guard > $LOG/tag_${PLAN}_guard.log 2>&1 &
case "$PLAN" in
    nov21)
        (std; fix) > $LOG/tag_${PLAN}_slot1.log 2>&1 &
        s1=$!; sleep 20
        (fix; std) > $LOG/tag_${PLAN}_slot2.log 2>&1 &
        s2=$!
        wait $s1 $s2 ;;
    nov23)
        (fix10; stdD) > $LOG/tag_${PLAN}_slot1.log 2>&1 &
        s1=$!; sleep 20
        (fix10; stdD) > $LOG/tag_${PLAN}_slot2.log 2>&1 &
        s2=$!
        wait $s1 $s2
        echo "$(date '+%F %T') training finished, starting evaluation" >> $LOG/tag_${PLAN}_guard.log
        (evals) > $LOG/tag_${PLAN}_eval.log 2>&1 ;;
    nov24)
        (fixGrid; fixMappo) > $LOG/tag_${PLAN}_slot1.log 2>&1 &
        s1=$!; sleep 20
        (fixGrid; fixMappo) > $LOG/tag_${PLAN}_slot2.log 2>&1 &
        s2=$!
        wait $s1 $s2
        echo "$(date '+%F %T') training finished, starting the cross-environment analysis" >> $LOG/tag_${PLAN}_guard.log
        $PYTHON_BIN analyse_cross_env.py > $LOG/tag_${PLAN}_analysis.log 2>&1 ;;
    guardtest)   # MIN_FREE_PCT=99 PLAN=guardtest sh run_tag_overnight.sh: the guard must end both runs
        (STANDARD=1 PREFIX=guardtest STEPS=50000000 CONFIGS="A" SEED_MAX=1 sh train_mpe_tag_worker.sh) > $LOG/tag_${PLAN}_slot1.log 2>&1 &
        s1=$!; sleep 5
        (STANDARD=1 PREFIX=guardtest STEPS=50000000 CONFIGS="C" SEED_MAX=1 sh train_mpe_tag_worker.sh) > $LOG/tag_${PLAN}_slot2.log 2>&1 &
        s2=$!
        wait $s1 $s2 ;;
    *) echo "unknown PLAN $PLAN"; exit 1 ;;
esac
echo "$(date '+%F %T') all done" >> $LOG/tag_${PLAN}_guard.log
