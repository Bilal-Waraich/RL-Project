#!/bin/sh
# Overnight launcher for the simple_tag runs on a 32 GB laptop, with a memory guard.
#
#   tagstd     : configs A,B,C,E x 5 seeds, 2M steps, original MPE physics
#   tagfixprey : config B x 5 seeds, 20M steps, original MPE physics, frozen EPyMARL prey
#
# Two slots run at a time (slot 1: tagstd first, slot 2: tagfixprey first; whichever
# finishes its list helps with the other). Each run uses 8 env processes
# (N_ENV_WORKERS, ~3 GB per run). Finished runs are skipped, so this script can simply
# be started again after an interruption (remove the .claims/<run> folder of a run that
# was cut off first; the guard log lists them).
#
# Guard (every 15 s): if free memory < 15 %, swap > 6 GB or free disk < 10 GB, all runs
# are ended before macOS starts killing processes or the disk fills with swap.
#
# Run from this directory:  sh run_tag_overnight.sh   (logs in ../results/tag_overnight_*.log)

cd "$(dirname "$0")"
export PYTHON_BIN=${PYTHON_BIN:-../../../../.venv/bin/python}
export N_ENV_WORKERS=${N_ENV_WORKERS:-8}
PREY="$(pwd)/../../pretrained_models/epymarl_prey_params.pt"
LOG=../results

std() { STANDARD=1 PREFIX=tagstd CONFIGS="A B C E" SEED_MAX=5 SNAPSHOT=500000 sh train_mpe_tag_worker.sh; }
fix() { STANDARD=1 PREFIX=tagfixprey STEPS=20000000 CONFIGS="B" SEED_MAX=5 SNAPSHOT=500000 FIXED_PREY="$PREY" sh train_mpe_tag_worker.sh; }

guard() {
    while sleep 15; do
        free_pct=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}')
        swap_mb=$(sysctl -n vm.swapusage | awk '{for (i=1;i<=NF;i++) if ($i=="used") {v=$(i+2); sub("M","",v); print int(v)}}')
        disk_kb=$(df -k / | awk 'NR==2 {print $4}')
        reason=""
        [ -n "$free_pct" ] && [ "$free_pct" -lt 15 ] && reason="free memory ${free_pct}%"
        [ -n "$swap_mb" ] && [ "$swap_mb" -gt 6144 ] && reason="${reason} swap ${swap_mb} MB"
        [ "$disk_kb" -lt 10000000 ] && reason="${reason} free disk $((disk_kb / 1024)) MB"
        if [ -n "$reason" ]; then
            echo "$(date '+%F %T') GUARD: ${reason} -> ending all runs"
            echo "runs cut off (remove their .claims folders before restarting):"
            ps -A -o command= | grep '[t]rain_mpe.py' | sed -n 's/.*--experiment_name \([^ ]*\).*/  \1/p'
            pkill -f train_mpe_tag_worker.sh; pkill -f train/train_mpe.py
            exit 1
        fi
        pgrep -f train_mpe_tag_worker.sh > /dev/null || { echo "$(date '+%F %T') all workers finished"; exit 0; }
        # one status line every 10 minutes
        [ $(( $(date +%s) / 15 % 40 )) -eq 0 ] && echo "$(date '+%F %T') ok: free ${free_pct}%, swap ${swap_mb} MB, disk $((disk_kb / 1048576)) GB"
    done
}

(std; fix) > $LOG/tag_overnight_slot1.log 2>&1 &
sleep 20
(fix; std) > $LOG/tag_overnight_slot2.log 2>&1 &
sleep 5
guard > $LOG/tag_overnight_guard.log 2>&1 &
wait
