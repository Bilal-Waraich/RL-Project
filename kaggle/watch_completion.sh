#!/bin/sh
# Verifies the 5 running kllog kernels as they complete: pulls each output and
# checks the artifacts. Writes a running verdict to kaggle/kernels/verify.log.
# Detached:  setsid nohup sh kaggle/watch_completion.sh >/dev/null 2>&1 &

KERNELS="mappo-spread-kllog-15x2-seed-1 mappo-spread-kllog-15x2-seed-2 mappo-spread-kllog-15x2-seed-3 mappo-spread-kllog-5x2-seed-1 mappo-spread-kllog-5x2-seed-2"
OUT_BASE=/tmp/opencode/klverify
LOG=kaggle/kernels/verify.log

mkdir -p "$OUT_BASE"

for round in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    done_count=0
    for k in $KERNELS; do
        [ -f "$OUT_BASE/$k/.verified" ] && { done_count=$((done_count+1)); continue; }
        status=`kaggle kernels status iammatthi/$k 2>/dev/null`
        case "$status" in
            *COMPLETE*)
                mkdir -p "$OUT_BASE/$k"
                kaggle kernels output "iammatthi/$k" -p "$OUT_BASE/$k" > /dev/null 2>&1
                verdict=`python3 - "$OUT_BASE/$k" "$k" <<'EOF'
import glob, json, os, sys
base, k = sys.argv[1], sys.argv[2]
runs = glob.glob(os.path.join(base, "runs", "*", "DONE.json"))
if not runs:
    print("FAIL: no DONE.json in output"); sys.exit()
d = json.load(open(runs[0]))
tag = d["tag"]
lc = os.path.join(base, "runs", tag, "learning_curve.csv")
kl = os.path.join(base, "runs", tag, "kl_curve.csv")
lc_rows = sum(1 for _ in open(lc)) - 1
kl_rows = sum(1 for _ in open(kl)) - 1
expected_lc = 6250
expected_kl = 6250 * d["epochs"] * d["minibatches"]
header = open(kl).readline().strip()
stops = sum(1 for line in open(kl) if line.rstrip().endswith(",1"))
fr = d["final_return"]
ok_lc = abs(lc_rows - expected_lc) <= 1
ok_kl = abs(kl_rows - expected_kl) <= expected_kl * 0.02
ok_fr = -125 < fr < -80
ok_hdr = header == "total_num_steps,episode,update_idx,approx_kl,early_stop"
verdict = "PASS" if (ok_lc and ok_kl and ok_fr and ok_hdr and stops == 0) else "FAIL"
print("%s %s: lc_rows=%d/%d kl_rows=%d/%d final_return=%.2f header=%s early_stops=%d"
      % (verdict, tag, lc_rows, expected_lc, kl_rows, expected_kl, fr,
         "ok" if ok_hdr else "BAD", stops))
EOF
`
                echo "`date '+%F %T'` $k -> $verdict" >> "$LOG"
                touch "$OUT_BASE/$k/.verified"
                done_count=$((done_count+1))
                ;;
            *ERROR*|*CANCEL*)
                echo "`date '+%F %T'` $k -> FAILED: $status" >> "$LOG"
                touch "$OUT_BASE/$k/.verified"
                done_count=$((done_count+1))
                ;;
        esac
    done
    echo "`date '+%F %T'` verified $done_count/5" >> "$LOG"
    [ "$done_count" -eq 5 ] && break
    sleep 300
done
echo "`date '+%F %T'` watcher finished" >> "$LOG"
