#!/usr/bin/env bash
# One-shot operator acceptance pipeline for 2x B580 (TP=2).
# Runs the knob sweep, derives a saturation report from a representative profile
# log, and emits a machine-readable verdict (hardware_saturation_verdict.sh).
#
# Usage:
#   scripts/tools/run_operator_acceptance.sh [model.intifer] [rounds]
#
# Requires: quiet box (load1<2), 2 GPUs, built intfer_cli, INTFER_PROFILE_GPU=1.
# Output: build/operator_acceptance_<timestamp>/ with sweep dir, report, verdict.json.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODEL="${1:-}"
ROUNDS="${2:-2}"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$ROOT/build/operator_acceptance_$TS"
mkdir -p "$OUT"

echo "=== Operator Acceptance Pipeline ==="
echo "out: $OUT"
echo ""

# 1. Quiet-box check
LOAD1="$(awk '{print $1}' /proc/loadavg)"
echo "load1 (pre-run): $LOAD1"
if python3 -c "import sys; sys.exit(0 if float('$LOAD1') < 2.0 else 1)"; then
  echo "quiet box OK (load1<2)"
else
  echo "WARN: load1>=2; wall-time results will be SKIPPED-CONTENDED (counters still collected)"
fi
echo ""

# 2. Knob sweep
echo "=== Step 1: knob sweep ==="
if [ -n "$MODEL" ]; then
  "$ROOT/scripts/knob_sweep.sh" "$MODEL" "$ROUNDS" 2>&1 | tee "$OUT/knob_sweep_console.log"
else
  "$ROOT/scripts/knob_sweep.sh" 2>&1 | tee "$OUT/knob_sweep_console.log"
fi
SWEEP_DIR="$(ls -dt "$ROOT"/build/knob_sweep_* 2>/dev/null | head -1)"
echo "sweep dir: $SWEEP_DIR"
cp -r "$SWEEP_DIR" "$OUT/sweep" 2>/dev/null || true
echo ""

# 3. Saturation report from first usable profile log
echo "=== Step 2: saturation report ==="
REP_LOG="$(ls "$SWEEP_DIR"/*_r1.log 2>/dev/null | head -1)"
if [ -n "$REP_LOG" ] && [ -f "$REP_LOG" ]; then
  "$ROOT/scripts/tools/saturation_report.sh" "$REP_LOG" > "$OUT/saturation_report.txt" 2>&1
  cat "$OUT/saturation_report.txt"
else
  echo "(no representative profile log found)"
fi
echo ""

# 4. Verdict
echo "=== Step 3: hardware saturation verdict ==="
"$ROOT/scripts/tools/hardware_saturation_verdict.sh" \
  --sweep-dir "$SWEEP_DIR" \
  ${REP_LOG:+--log "$REP_LOG"} \
  --json "$OUT/verdict.json"
VC=$?
echo ""
echo "verdict exit code: $VC"
echo "artifacts: $OUT"
echo "verdict:   $OUT/verdict.json"
exit $VC
