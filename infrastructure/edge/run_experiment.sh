#!/usr/bin/env bash
# Run one measured experiment on this Edge VM and print a summary.
#
# Usage:   ./run_experiment.sh <label> [messages] [rate]
# Example: ./run_experiment.sh baseline 150 10
#          ./run_experiment.sh noisy    150 10
#
# Results are saved in ~/experiments/<hostname>/<label>/ :
#   edge_metrics.csv  one line per message (from the edge-service)
#   vmstat.txt        CPU of this VM every second during the run (us, sy, id, st)
#   summary.txt       the summary printed at the end
set -euo pipefail

LABEL=${1:?usage: ./run_experiment.sh <label> [messages] [rate]}
MESSAGES=${2:-150}
RATE=${3:-10}

cd "$(dirname "$0")"
METRICS=results/edge_metrics.csv
OUT=~/experiments/$(hostname)/$LABEL
mkdir -p "$OUT"

# Remember how many lines the metrics file has, so we keep only this run's lines.
BEFORE=$( [ -f "$METRICS" ] && wc -l < "$METRICS" || echo 0 )
MODE=$(grep -E '^PROCESSING_MODE=' .env | cut -d= -f2)
SITE=$(grep -E '^EDGE_SITE=' .env | cut -d= -f2)

echo "Run '$LABEL' on $(hostname): mode=$MODE site=$SITE, $MESSAGES messages at $RATE msg/s"
vmstat -n 1 > "$OUT/vmstat.txt" &
VMSTAT_PID=$!

docker compose --profile sim run --rm simulator --rate "$RATE" --max-messages "$MESSAGES" > /dev/null
sleep 3
kill "$VMSTAT_PID"

head -1 "$METRICS" > "$OUT/edge_metrics.csv"
tail -n +"$(( BEFORE > 0 ? BEFORE + 1 : 2 ))" "$METRICS" >> "$OUT/edge_metrics.csv"

{
  echo "=== $LABEL | $(hostname) | mode=$MODE | site=$SITE | $MESSAGES msgs @ $RATE msg/s | $(date '+%F %T')"
  # edge_metrics.csv columns: 7 = inference_ms, 5 = sent_at_ms, 8 = edge_sent_ms, 9 = payload_bytes
  awk -F, 'NR>1 { n++; inf+=$7; lat+=$8-$5; pay+=$9; print $7 > "/tmp/inf.txt" }
           END  { if (n==0) { print "No message measured"; exit }
                  printf "Messages measured  : %d\n", n
                  printf "Inference (mean)   : %.2f ms\n", inf/n
                  printf "Edge latency (mean): %.2f ms  (sensor -> sent by the Edge)\n", lat/n
                  printf "Payload (mean)     : %.0f bytes\n", pay/n }' "$OUT/edge_metrics.csv"
  sort -n /tmp/inf.txt | awk '{ a[NR]=$1 } END { i=int(NR*0.95); if (i<1) i=1; if (NR) printf "Inference (p95)    : %.2f ms\n", a[i] }'
  # vmstat columns: 13 us, 14 sy, 15 id, 17 st (first sample = average since boot, skipped)
  awk 'NR>3 && $1 ~ /^[0-9]+$/ { n++; us+=$13; sy+=$14; id+=$15; st+=$17 }
       END { if (n) printf "VM CPU (mean)      : us=%.1f%% sy=%.1f%% idle=%.1f%% steal=%.1f%%  (%d s)\n", us/n, sy/n, id/n, st/n, n }' "$OUT/vmstat.txt"
} | tee "$OUT/summary.txt"
echo "Saved in $OUT"
