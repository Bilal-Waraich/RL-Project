#!/bin/sh
# Auto-pusher for the phase-2 stop kernels: pushes the remaining kernels as
# Kaggle's 5-session slots free up, all night, from a detached process.
# Results land as kernel outputs; kaggle/watch_stop_phase.sh (already running)
# pulls and verifies them once they appear on origin/kaggle-runs... and the
# results branch now carries them after local collection.
#
#   setsid nohup sh kaggle/push_remaining.sh > kaggle/kernels/push.log 2>&1 &
# Log: kaggle/kernels/push.log

REPO=/home/matthi/Work/rl/RL-Project
LOG="$REPO/kaggle/kernels/push.log"
ACCOUNT=iammatthi

# remaining stop kernels in priority order (all 12 tracked; only pending ones get pushed)
PENDING="kaggle/kernels/mappo-spread-klstop00078-c-seed-1
kaggle/kernels/mappo-spread-klstop00078-c-seed-2
kaggle/kernels/mappo-spread-klstop00078-c-seed-3
kaggle/kernels/mappo-spread-klstop00078-15x2-seed-1
kaggle/kernels/mappo-spread-klstop00078-15x2-seed-2
kaggle/kernels/mappo-spread-klstop00078-15x2-seed-3
kaggle/kernels/mappo-spread-klstop00078-5x2-seed-3"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

status() { kaggle kernels status "$ACCOUNT/$1" 2>/dev/null; }

running_count() {
    n=0
    for k in kaggle/kernels/mappo-spread-klstop00078-*; do
        k=$(basename "$k")
        case "$(status $k)" in
            *RUNNING*|*QUEUED*) n=$((n+1)) ;;
        esac
    done
    echo $n
}

log "stop-phase pusher starting; pending: $(echo "$PENDING" | grep -c .)"

while [ -n "$PENDING" ]; do
    running=$(running_count)
    log "running=$running pending=$(echo "$PENDING" | grep -c .)"
    if [ "$running" -lt 5 ]; then
        next=$(echo "$PENDING" | head -1)
        name=$(basename "$next")
        log "pushing $name"
        if (cd "$REPO" && kaggle kernels push -p "$next") >> "$LOG" 2>&1; then
            PENDING=$(echo "$PENDING" | tail -n +2)
        else
            log "push of $name failed, will retry"
        fi
    fi
    sleep 300
done
log "all stop kernels pushed"
