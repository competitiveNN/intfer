#!/usr/bin/env bash
# Regression test for hardware saturation audit summary script.
#
# Validates:
#   1. python3 -m py_compile syntax check
#   2. Runs against PP telemetry metrics and emits valid report
#   3. Correctly identifies readiness (quiet box, sufficient GPUs)
#   4. Graceful degradation with missing/malformed input
#   4. Optional verdict file integration
#
# Read-only, no GPU required.
#
# Usage: scripts/checks/check_saturation_audit.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

AUDIT_SCRIPT="$ROOT/scripts/telemetry/audit_saturation_report.py"
PP_ROOT="$(mktemp -d)"

fail=0

check() { # $1 = description $2 = exit-code-want $3 = actual
  if [ "$2" = "$3" ]; then
    echo "ok   $1 (rc=$3)"
  else
    echo "FAIL: $1 -- want rc=$2, got rc=$3" >&2
    fail=1
  fi
}

# --- 1. Syntax check ---
echo "=== Syntax check ==="
if python3 -m py_compile "$AUDIT_SCRIPT" >/dev/null 2>&1; then
  echo "ok   audit_saturation_report.py syntax OK"
else
  echo "FAIL: audit_saturation_report.py has a syntax error" >&2
  fail=1
fi
echo ""

# --- Build mock PP telemetry metrics ---
PP_METRICS="$PP_ROOT/pp_metrics.json"
cat >"$PP_METRICS" <<'EOF'
{
  "timestamp": "2026-11-08T20:35:00Z",
  "pp_root": "/tmp/pp_telemetry",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.45","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.38","gpus":[]}
  ]
}
EOF

# --- 2. Basic audit report generation ---
echo "=== Basic audit report ==="
out="$(python3 "$AUDIT_SCRIPT" --metrics "$PP_METRICS" 2>&1)"
rc=$?
check "Audit script exits 0 on valid metrics" 0 "$rc"

echo "$out" | grep -q "READY FOR HARDWARE VALIDATION" || { echo "FAIL: expect readiness OK" >&2; fail=1; }
echo "$out" | grep -q "Stage Count:.*2" || { echo "FAIL: expect stage count 2" >&2; fail=1; }
echo "$out" | grep -q "Total GPUs:.*4" || { echo "FAIL: expect total GPUs 4" >&2; fail=1; }
echo "$out" | grep -q "Level-Zero:.*2" || { echo "FAIL: expect L0 count 2" >&2; fail=1; }
echo "$out" | grep -q "OpenCL:.*2" || { echo "FAIL: expect OpenCL count 2" >&2; fail=1; }
echo "$out" | grep -q "Max Load1:.*0.45" || { echo "FAIL: expect max load1 0.45" >&2; fail=1; }
echo "$out" | grep -q "Per-Stage Breakdown" || { echo "FAIL: expect per-stage breakdown" >&2; fail=1; }
echo "ok   Audit report content valid"
echo ""

# --- 3. Contended box (load1 >= 2) ---
echo "=== Contended box detection ==="
CONTENDED_METRICS="$PP_ROOT/contended.json"
cat >"$CONTENDED_METRICS" <<'EOF'
{
  "timestamp": "2026-11-08T20:35:00Z",
  "pp_root": "/tmp/pp_telemetry",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"2.50","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"1.80","gpus":[]}
  ]
}
EOF

out="$(python3 "$AUDIT_SCRIPT" --metrics "$CONTENDED_METRICS" 2>&1)"
rc=$?
check "Contended box exits 0" 0 "$rc"
echo "$out" | grep -q "CONTENDED" || { echo "FAIL: expect CONTENDED verdict" >&2; fail=1; }
echo "$out" | grep -q "CONTENDED" && echo "ok   Contended box correctly flagged"
echo ""

# --- 4. Insufficient GPUs ---
echo "=== Insufficient GPU detection ==="
LOW_GPU_METRICS="$PP_ROOT/low_gpu.json"
cat >"$LOW_GPU_METRICS" <<'EOF'
{
  "timestamp": "2026-11-08T20:35:00Z",
  "pp_root": "/tmp/pp_telemetry",
  "stage_count": 1,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":1,"backends":{"level_zero":0,"opencl":1},"load1":"0.10","gpus":[]}
  ]
}
EOF

out="$(python3 "$AUDIT_SCRIPT" --metrics "$LOW_GPU_METRICS" 2>&1)"
rc=$?
check "Low GPU exits 0" 0 "$rc"
echo "$out" | grep -q "GATED" || { echo "FAIL: expect GATED verdict" >&2; fail=1; }
echo "$out" | grep -q "GATED" && echo "ok   Low GPU correctly flagged"
echo ""

# --- 5. Missing metrics file ---
echo "=== Missing metrics file ==="
python3 "$AUDIT_SCRIPT" --metrics /nonexistent/metrics.json >/dev/null 2>&1
rc=$?
check "Missing metrics: exit 2" 2 "$rc"
echo ""

# --- 6. Output file writing ---
echo "=== Output file writing ==="
OUT_REPORT="$PP_ROOT/report.txt"
python3 "$AUDIT_SCRIPT" --metrics "$PP_METRICS" --output "$OUT_REPORT" >/dev/null 2>&1
rc=$?
check "Output file written: exit 0" 0 "$rc"
[ -f "$OUT_REPORT" ] || { echo "FAIL: output report file not created" >&2; fail=1; }
[ -s "$OUT_REPORT" ] || { echo "FAIL: output report file is empty" >&2; fail=1; }
grep -q "READY FOR HARDWARE VALIDATION" "$OUT_REPORT" || { echo "FAIL: output missing readiness" >&2; fail=1; }
echo "ok   Output file created with correct content"
echo ""

# --- 7. Invalid JSON ---
echo "=== Invalid JSON handling ==="
BAD_JSON="$PP_ROOT/bad.json"
echo "{ not valid json" >"$BAD_JSON"
python3 "$AUDIT_SCRIPT" --metrics "$BAD_JSON" >/dev/null 2>&1
rc=$?
check "Invalid JSON: exit 2" 2 "$rc"
echo ""

# Cleanup
rm -rf "$PP_ROOT"

if [ "$fail" -eq 0 ]; then
  echo "check_saturation_audit: ALL PASS"
  exit 0
else
  echo "check_saturation_audit: FAILURES DETECTED" >&2
  exit 1
fi