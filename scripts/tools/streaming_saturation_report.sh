#!/usr/bin/env bash
# Streaming B580 saturation report: live decode BW monitoring.
#
# Reads [GPU profile @decode] lines from stdin (pipe from a live intfer run
# with INTFER_PROFILE_GPU=1) and reports achieved GB/s and % of 456 GB/s peak
# per token, with a rolling window average.
#
# Usage:
#   INTFER_PROFILE_GPU=1 intfer_cli --model ... --tp 2 ... 2>&1 \
#     | scripts/tools/streaming_saturation_report.sh [model.intifer] [tp] [window]
#
# Reports (per token, updated as each [GPU profile @decode] line arrives):
#   - kernel ms/token, achieved GB/s, % of 456 GB/s peak
#   - rolling average (window of N tokens)
#   - nk/nw/nr counters (load-insensitive decision metrics)
#
# Decide on nk/nw/nr, never on tok/s or wall time.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL="${1:-${INTFER_MODEL:-/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer}}"
TP="${2:-${INTFER_TP:-2}}"
WINDOW="${3:-${INTFER_SAT_WINDOW:-10}}"

echo "=== B580 Streaming Saturation Report (live) ==="
echo "model: $MODEL  tp: $TP  window: $WINDOW tok"
echo ""

# Extract roofline bytes (one-time, up front)
ROOFLINE_OUT="$(bash "$ROOT/scripts/model/model_byte_roofline.sh" "$MODEL" "$TP" 2>&1)"
if [ $? -ne 0 ]; then
  echo "WARN: roofline derivation failed; BW%% will be omitted"
  echo "$ROOFLINE_OUT" | head -5
  BYTES_PER_DEV=0
else
  echo "$ROOFLINE_OUT" | head -30
  BYTES_PER_DEV="$(echo "$ROOFLINE_OUT" | grep '^TOTAL' | awk '{print $(NF-1)}')"
  if [ -z "$BYTES_PER_DEV" ]; then
    BYTES_PER_DEV=0
  else
    BYTES_PER_DEV="$(python3 -c "print(float('$BYTES_PER_DEV') * 1e9)" 2>/dev/null || echo 0)"
  fi
fi

echo ""
echo "--- Live Decode Stream ---"
printf "%-8s %-12s %-14s %-12s %-14s %-16s %-10s %-10s %-10s\n" \
  "TOKEN" "KERNEL_MS" "MS_PER_TOK" "ACHIEV_GB/s" "%_PEAK_456" "ROLLING_AVG_GB/s" "NK" "NW" "NR"

# Rolling window state (stored as a newline-delimited string)
WIN_VALS=""
TOKEN_COUNT=0

while IFS= read -r line; do
  # Match [GPU profile @decode] lines
  if [[ "$line" != *"GPU profile @decode"* ]]; then
    continue
  fi

  TOKEN_COUNT=$((TOKEN_COUNT + 1))

  # Parse fields
  KERNEL_MS="$(echo "$line" | grep -aoE 'kernel=[0-9.]+' | head -1 | cut -d= -f2)"
  NK="$(echo "$line" | grep -aoE 'nk=[0-9]+' | head -1 | cut -d= -f2)"
  NW="$(echo "$line" | grep -aoE 'nw=[0-9]+' | head -1 | cut -d= -f2)"
  NR="$(echo "$line" | grep -aoE 'nr=[0-9]+' | head -1 | cut -d= -f2)"

  if [ -z "$KERNEL_MS" ]; then
    continue
  fi

  # Per-token kernel time (assumes 1 token per [GPU profile @decode] line)
  MS_PER_TOK="$KERNEL_MS"

  # Achieved GB/s = bytes_per_dev / (ms_per_tok / 1000) / 1e9
  ACHIEV_GB="0.00"
  PCT_PEAK="0.0"
  if [ "$BYTES_PER_DEV" != "0" ] && [ "$KERNEL_MS" != "0" ] 2>/dev/null; then
    read ACHIEV_GB PCT_PEAK <<< "$(python3 -c "
k=float('$KERNEL_MS'); b=float('$BYTES_PER_DEV'); peak=456.0
gbs = b/(k*1e-3)/1e9 if k>0 else 0.0
pct = 100.0*gbs/peak if peak>0 else 0.0
print(f'{gbs:.2f} {pct:.1f}')
" 2>/dev/null)"
  fi

  # Update rolling window (newline-delimited string of recent values)
  WIN_VALS="${WIN_VALS}${ACHIEV_GB}"$'\n'
  # Keep only the last WINDOW values
  WIN_VALS="$(echo "$WIN_VALS" | grep -v '^$' | tail -n "$WINDOW")"
  # Compute rolling average
  ROLLING_AVG="$(echo "$WIN_VALS" | grep -v '^$' | python3 -c "
import sys
vals = [float(l) for l in sys.stdin if l.strip()]
print(f'{sum(vals)/len(vals):.2f}' if vals else '0.00')
" 2>/dev/null)"

  printf "%-8d %-12s %-14s %-14s %-14s %-16s %-10s %-10s %-10s\n" \
    "$TOKEN_COUNT" "$KERNEL_MS" "$MS_PER_TOK" "$ACHIEV_GB" "$PCT_PEAK" \
    "$ROLLING_AVG" "${NK:-?}" "${NW:-?}" "${NR:-?}"

  # Alert if sustained below 10% of peak
  if [ "$BYTES_PER_DEV" != "0" ] 2>/dev/null; then
    BELOW="$(python3 -c "
print(1 if float('$PCT_PEAK') < 10.0 else 0)
" 2>/dev/null)"
    if [ "$BELOW" = "1" ]; then
      echo "  ^^ ALERT: token $TOKEN_COUNT at ${PCT_PEAK}% of peak (<10%)" >&2
    fi
  fi

done

echo ""
echo "--- Stream complete: $TOKEN_COUNT tokens profiled ---"
if [ -n "$WIN_VALS" ]; then
  FINAL_AVG="$(echo "$WIN_VALS" | grep -v '^$' | python3 -c "
import sys
vals = [float(l) for l in sys.stdin if l.strip()]
print(f'{sum(vals)/len(vals):.2f}' if vals else '0.00')
" 2>/dev/null)"
  echo "  final rolling-average achieved GB/s: $FINAL_AVG"
fi
