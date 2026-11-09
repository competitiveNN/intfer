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
OUT="${INTFER_BUILD_DIR:-$ROOT/build}/operator_acceptance_$TS"
mkdir -p "$OUT"

echo "=== Operator Acceptance Pipeline ==="
echo "out: $OUT"
echo ""

# 0. Pre-flight validation (all prerequisites, including memory bounds)
echo "=== Step 0: Pre-flight hardware validation ==="
"$ROOT/scripts/tools/check_memory_bounds.sh" > "$OUT/preflight_memory_bounds.txt" 2>&1 || {
  echo "WARN: pre-flight memory bounds check produced non-zero exit (non-fatal, continuing)"
  cat "$OUT/preflight_memory_bounds.txt"
}
"$ROOT/scripts/tools/preflight_hardware_validation.sh" || {
  echo "PRE-FLIGHT FAILED — remediate before hardware validation" >&2
  exit 1
}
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

# 2. Stream-identity gates (MUST PASS before any perf claim)
echo "=== Step 2: Stream-identity gates ==="
GATE_RESULTS="$OUT/gate_results.txt"
: > "$GATE_RESULTS"
for gate in test_cpu_parity test_oracle_equiv test_gguf_roundtrip test_ga64_recip \
            test_rowpair_equiv test_ksplit_contract; do
  echo "--- Running $gate ---"
  bash "$ROOT/scripts/gates/$gate.sh" 2>&1 | tee -a "$GATE_RESULTS"
  echo ""
done
echo "--- Running gate_inventory.sh ---"
bash "$ROOT/scripts/gate_inventory.sh" 2>&1 | tee -a "$GATE_RESULTS"
echo ""

# 3. Diagnostic telemetry collection & parsing
echo "=== Step 3: Diagnostic telemetry collection ==="
"$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" > "$OUT/diagnostic_telemetry.txt" 2>&1
cat "$OUT/diagnostic_telemetry.txt"
echo ""

# 4. Knob sweep
echo "=== Step 4: knob sweep ==="
if [ -n "$MODEL" ]; then
  "$ROOT/scripts/knob_sweep.sh" "$MODEL" "$ROUNDS" 2>&1 | tee "$OUT/knob_sweep_console.log"
else
  "$ROOT/scripts/knob_sweep.sh" 2>&1 | tee "$OUT/knob_sweep_console.log"
fi
SWEEP_DIR="$(ls -dt "$ROOT"/build/knob_sweep_* 2>/dev/null | head -1)"
echo "sweep dir: $SWEEP_DIR"
cp -r "$SWEEP_DIR" "$OUT/sweep" 2>/dev/null || true
echo ""

# 5. Saturation report from first usable profile log
echo "=== Step 5: saturation report ==="
REP_LOG="$(ls "$SWEEP_DIR"/*_r1.log 2>/dev/null | head -1)"
if [ -n "$REP_LOG" ] && [ -f "$REP_LOG" ]; then
  "$ROOT/scripts/tools/saturation_report.sh" "$REP_LOG" > "$OUT/saturation_report.txt" 2>&1
  cat "$OUT/saturation_report.txt"
else
  echo "(no representative profile log found)"
fi
echo ""

# 6. Verdict
echo "=== Step 6: hardware saturation verdict ==="
"$ROOT/scripts/tools/hardware_saturation_verdict.sh" \
  --sweep-dir "$SWEEP_DIR" \
  ${REP_LOG:+--log "$REP_LOG"} \
  --gate-results "$GATE_RESULTS" \
  --json "$OUT/verdict.json"
VC=$?
echo ""
echo "verdict exit code: $VC"
echo "artifacts: $OUT"
echo "verdict:   $OUT/verdict.json"
exit $VC
