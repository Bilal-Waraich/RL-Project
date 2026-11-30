#!/bin/sh
# Pushes the pending KL kernels as Kaggle batch-CPU slots free up (limit: 5
# concurrent sessions per account). Run from the repo root:
#   sh kaggle/kl_queue_runner.sh            # foreground
#   nohup sh kaggle/kl_queue_runner.sh &    # detached
# States: each kernel is pushed once its directory is listed in PENDING and a
# slot is free. Polls every 5 minutes. Exits when every kernel is finished.

ACCOUNT="iammatthi"
POLL_SECONDS=300

# pending kernel dirs, in priority order (edit as needed)
PENDING="kaggle/kernels/mappo-spread-kllog-5x2-seed-3
kaggle/kernels/mappo-spread-kllog-a-seed-1
kaggle/kernels/mappo-spread-kllog-a-seed-2
kaggle/kernels/mappo-spread-kllog-a-seed-3
kaggle/kernels/mappo-spread-kllog-c-seed-1
kaggle/kernels/mappo-spread-kllog-c-seed-2
kaggle/kernels/mappo-spread-kllog-c-seed-3"

MAX_CONCURRENT=5

is_finished() {
    # 0 if the kernel is complete/error/cancelled, 1 otherwise (or unknown)
    s=`kaggle kernels status ${ACCOUNT}/$1 2>/dev/null`
    case "$s" in
        *COMPLETE*|*ERROR*|*CANCEL*) return 0 ;;
        *) return 1 ;;
    esac
}

is_running() {
    s=`kaggle kernels status ${ACCOUNT}/$1 2>/dev/null`
    case "$s" in
        *RUNNING*|*QUEUED*) return 0 ;;
        *) return 1 ;;
    esac
}

while true; do
    running=0
    finished=0
    for dir in kaggle/kernels/mappo-spread-kllog-*; do
        name=`basename "$dir"`
        if is_running "$name"; then
            running=$((running + 1))
        elif is_finished "$name"; then
            finished=$((finished + 1))
        fi
    done

    remaining=`echo "$PENDING" | grep -c .`
    echo "`date '+%F %T'` running=$running finished=$finished pending=$remaining"

    if [ "$remaining" -eq 0 ] && [ "$((running + finished))" -ge 12 ]; then
        echo "`date '+%F %T'` all 12 kernels accounted for; done"
        break
    fi

    if [ "$running" -lt "$MAX_CONCURRENT" ]; then
        next=""
        rest=""
        for dir in $PENDING; do
            if [ -z "$next" ]; then next="$dir"; else rest="$rest
$dir"; fi
        done
        if [ -n "$next" ]; then
            echo "`date '+%F %T'` pushing `basename "$next"`"
            if kaggle kernels push -p "$next" 2>&1 | tail -1; then
                PENDING="$rest"
            fi
            running=$((running + 1))
        fi
    fi

    sleep "$POLL_SECONDS"
done
