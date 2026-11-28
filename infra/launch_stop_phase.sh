#!/bin/sh
# Launches the Hetzner stop-phase server once placement opens up, then watches
# it until the queue drains and the server self-destructs. Safe to run while
# the operator's PC sleeps: all progress is on Hetzner / in the results branch.
#
#   setsid nohup sh infra/launch_stop_phase.sh > infra/launcher.out 2>&1 &
#
# Launcher log: <repo>/infra/launcher.log
# Re-invocation is a no-op if a klstop server already exists.
REPO=/home/matthi/Work/rl/RL-Project
LOG="$REPO/infra/launcher.log"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# list exit code: 0=exists a klstop server, 1=no servers
exists() {
    (cd "$REPO" && python3 infra/run_cloud.py list --job klstop > /tmp/klstop_list.txt 2>&1)
    [ $? -eq 0 ] && grep -qv "^no servers" /tmp/klstop_list.txt
}

log "launcher starting"
tries=0
while ! exists; do
    tries=$((tries+1))
    if [ $tries -gt 24 ]; then
        log "placement still unavailable after ~2h, giving up"
        exit 1
    fi
    log "attempt $tries: launching (placement may 412)..."
    (cd "$REPO" && PYTHONUNBUFFERED=1 python3 infra/run_cloud.py up --job klstop --mode stop --threshold 0.0078 \
        --type cx53 --workers 2 --hours 14) >> "$LOG" 2>&1
    if exists; then
        log "server launched"
        break
    fi
    sleep 300
done

# watch until the server is gone (queue drained + self-destruct)
while exists; do
    (cd "$REPO" && python3 infra/run_cloud.py list --job klstop) >> "$LOG" 2>&1
    sleep 1800
done
log "server gone; stop phase finished"
