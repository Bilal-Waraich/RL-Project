#!/bin/sh
# Pulls the stop-phase outputs from origin/kaggle-runs (they appear there as
# the Hetzner server finishes runs) and verifies them. Safe to run while the
# PC sleeps; the loop until 12/12 DONE.json files exist or 16h pass.
#
#   setsid nohup sh kaggle/watch_stop_phase.sh > /dev/null 2>&1 &
# Log: kaggle/kernels/verify_stop.log

REPO=/home/matthi/Work/rl/RL-Project
OUT=/tmp/opencode/stopresults
LOG="$REPO/kaggle/kernels/verify_stop.log"
mkdir -p "$OUT"

# repo view of the results branch (shallow, object-only)
cd "$REPO" || exit 1
for round in $(seq 1 190); do
    git fetch -q origin kaggle-runs 2>/dev/null
    want="spr_A_ep5_mb1_seed1_klstop00078 spr_A_ep5_mb1_seed2_klstop00078 spr_A_ep5_mb1_seed3_klstop00078
spr_5x2_ep5_mb2_seed1_klstop00078 spr_5x2_ep5_mb2_seed2_klstop00078 spr_5x2_ep5_mb2_seed3_klstop00078
spr_C_ep15_mb1_seed1_klstop00078 spr_C_ep15_mb1_seed2_klstop00078 spr_C_ep15_mb1_seed3_klstop00078
spr_15x2_ep15_mb2_seed1_klstop00078 spr_15x2_ep15_mb2_seed2_klstop00078 spr_15x2_ep15_mb2_seed3_klstop00078"
    done_count=0
    for level in 0 1 2; do
        for exp in $want; do
            [ -f "$OUT/$exp/.verified" ] && { done_count=$((done_count+1)); continue; }
            for f in $(git ls-tree -r --name-only origin/kaggle-runs 2>/dev/null | grep "spread_kl/$exp" || true); do
                mkdir -p "$OUT/$exp"
                git show "origin/kaggle-runs:$f" > "$OUT/$exp/$(basename $f)" 2>/dev/null
            done
            lc="$OUT/$exp/spr_${exp#spr_*_}_learning_curve.csv"
            # collect via glob instead (naming differs by file type)
            lc=$(ls "$OUT/$exp"/*learning_curve.csv 2>/dev/null | head -1)
            kl=$(ls "$OUT/$exp"/*kl_curve.csv 2>/dev/null | head -1)
            if [ -n "$lc" ] && [ -n "$kl" ]; then
                verdict=$(python3 - "$lc" "$kl" "$exp" <<'EOF'
import csv, sys
lc, kl, exp = sys.argv[1], sys.argv[2], sys.argv[3]
lc_rows = sum(1 for _ in open(lc)) - 1
kl_rows = sum(1 for _ in open(kl)) - 1
stops = sum(1 for line in open(kl) if line.rstrip().endswith(",1"))
rew = [float(r['average_episode_rewards']) for r in csv.DictReader(open(lc))]
tail = rew[-max(1, len(rew)//10):]
fr = sum(tail)/len(tail)
ok = (lc_rows == 6250 and kl_rows % 6250 == 0 and stops > 0)
print("%s %s: lc=%d kl=%d early_stops=%d final_return=%.2f -> %s" % (
    "PASS" if ok else "FAIL", exp, lc_rows, kl_rows, stops, fr, ""))
EOF
)
                echo "$(date '+%F %T') $verdict" >> "$LOG"
                touch "$OUT/$exp/.verified"
                done_count=$((done_count+1))
            fi
        done
    done
    echo "$(date '+%F %T') stop-phase verified $done_count/12" >> "$LOG"
    [ "$done_count" -eq 12 ] && break
    sleep 300
done
echo "$(date '+%F %T') stop-phase watcher finished" >> "$LOG"
