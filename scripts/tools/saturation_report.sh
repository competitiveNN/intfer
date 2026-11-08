#!/usr/bin/env bash
# B580 saturation report: parse [GPU profile] output and compute achieved BW%
# against the derived model roofline (scripts/model/model_byte_roofline.sh).
#
# Usage:
#   scripts/tools/saturation_report.sh <profile.log> [model.intifer] [tp]
#   scripts/tools/saturation_report.sh - <profile.log>   # read log from stdin
#   INTFER_PROFILE_GPU=1 <intfer run> 2>&1 | scripts/tools/saturation_report.sh -
#
# Reports:
#   - kernel ms/token, achieved GB/s, % of 456 GB/s peak (per device)
#   - nk/nw/nr counters (load-insensitive decision metrics)
#   - XMX attribution verdict
#   - draft-async stats if present
#
# The kernel_ms/token is derived from the decode profile's total_kernel_us
# and token count. Achieved BW = (per-device bytes/token) / (kernel_ms/1000).
# Decide on nk/nw/nr, never on tok/s or wall time.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

LOG="${1:--}"
MODEL="${2:-${INTFER_MODEL:-/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer}}"
TP="${3:-${INTFER_TP:-2}}"

if [ "$LOG" = "-" ]; then
  TMPLOG="$(mktemp --tmpdir="${TMPDIR:-/tmp}" sat_report.XXXX.log)"
  cat > "$TMPLOG"
  LOG="$TMPLOG"
  trap 'rm -f "$TMPLOG"' EXIT
fi

[ -f "$LOG" ] || { echo "FAIL: log not found: $LOG" >&2; exit 1; }

echo "=== B580 Saturation Report ==="
echo "log: $LOG"
echo "model: $MODEL  tp: $TP"
echo ""

# Extract roofline bytes
ROOFLINE_OUT="$(bash "$ROOT/scripts/model/model_byte_roofline.sh" "$MODEL" "$TP" 2>&1)"
if [ $? -ne 0 ]; then
  echo "WARN: roofline derivation failed; BW% will be omitted"
  echo "$ROOFLINE_OUT" | head -5
  BYTES_PER_DEV=0
else
  echo "$ROOFLINE_OUT" | head -30
  # Parse "TOTAL ... <GB/dev/tok>" from roofline output
  BYTES_PER_DEV="$(echo "$ROOFLINE_OUT" | grep '^TOTAL' | awk '{print $(NF-1)}')"
  if [ -z "$BYTES_PER_DEV" ]; then
    BYTES_PER_DEV=0
  else
    # Convert GB to bytes (float)
    BYTES_PER_DEV="$(python3 -c "print(float('$BYTES_PER_DEV') * 1e9)" 2>/dev/null || echo 0)"
  fi
fi

echo ""
echo "--- Decode Profile ---"

# Parse [GPU profile @decode] line: kernel=Xms ... nk=X nw=X nr=X
DECODE_LINE="$(grep -a 'GPU profile @decode' "$LOG" | tail -1)"
if [ -n "$DECODE_LINE" ]; then
  echo "$DECODE_LINE"
  KERNEL_MS="$(echo "$DECODE_LINE" | grep -aoE 'kernel=[0-9.]+' | head -1 | cut -d= -f2)"
  NK="$(echo "$DECODE_LINE" | grep -aoE 'nk=[0-9]+' | head -1 | cut -d= -f2)"
  NW="$(echo "$DECODE_LINE" | grep -aoE 'nw=[0-9]+' | head -1 | cut -d= -f2)"
  NR="$(echo "$DECODE_LINE" | grep -aoE 'nr=[0-9]+' | head -1 | cut -d= -f2)"
  echo "  counters (load-insensitive): nk=${NK:-?} nw=${NW:-?} nr=${NR:-?}"
else
  echo "(no [GPU profile @decode] line found; run with INTFER_PROFILE_GPU=1)"
  KERNEL_MS=""
fi

# Parse token count from decode line
DECODE_TOK_LINE="$(grep -a 'decode: .* tokens in' "$LOG" | tail -1)"
if [ -n "$DECODE_TOK_LINE" ]; then
  echo "$DECODE_TOK_LINE"
  TOKENS="$(echo "$DECODE_TOK_LINE" | grep -aoE '[0-9]+ tokens in' | head -1 | awk '{print $1}')"
fi

echo ""
echo "--- Saturation (derived) ---"
if [ -n "${KERNEL_MS:-}" ] && [ -n "${TOKENS:-}" ] && [ "$TOKENS" -gt 0 ] 2>/dev/null && [ "$BYTES_PER_DEV" != "0" ]; then
  KERNEL_MS_PER_TOK="$(python3 -c "print(float('$KERNEL_MS') / float('$TOKENS'))" 2>/dev/null)"
  ACHIEVED_GBS="$(python3 -c "
k=float('$KERNEL_MS_PER_TOK'); b=float('$BYTES_PER_DEV')
print(f'{b/(k*1e-3)/1e9:.2f}' if k>0 else 'NA')
" 2>/dev/null)"
  PCT_PEAK="$(python3 -c "
k=float('$KERNEL_MS_PER_TOK'); b=float('$BYTES_PER_DEV'); peak=456.0
if k>0:
  gbs=b/(k*1e-3)/1e9
  print(f'{100*gbs/peak:.1f}')
else:
  print('NA')
" 2>/dev/null)"
  echo "  kernel_ms/token  : ${KERNEL_MS_PER_TOK} ms"
  echo "  bytes/dev/token  : $(python3 -c "print(f'{float(\"$BYTES_PER_DEV\")/1e9:.3f}')" 2>/dev/null) GB"
  echo "  achieved BW      : ${ACHIEVED_GBS} GB/s"
  echo "  % of peak (456)  : ${PCT_PEAK}%"
  echo ""
  echo "  NOTE: Decide on nk/nw/nr (load-insensitive). tok/s and wall-time"
  echo "  figures are load-sensitive and must not be used as decision inputs."
else
  echo "  (insufficient data: need kernel_ms, token count, and roofline bytes)"
fi

echo ""
echo "--- XMX Attribution ---"
grep -a '\[xmx-attrib\]' "$LOG" | tail -1 || echo "(no [xmx-attrib] line)"

echo ""
echo "--- Draft Async Stats ---"
grep -a '\[draft-async-stats\]' "$LOG" | tail -1 || echo "(no draft-async stats; set INTFER_DRAFT_ASYNC=1 INTFER_DRAFT_ASYNC_DOUBLE_BUFFER=1)"

echo ""
echo "--- PP Staging ---"
grep -a '\[pp-staging\]\|\[pp-handoff\]' "$LOG" | head -5 || echo "(no PP staging/handoff lines; set INTFER_PIPELINE_PARALLEL=1)"
