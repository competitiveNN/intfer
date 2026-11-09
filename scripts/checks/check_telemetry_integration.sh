#!/usr/bin/env bash
# End-to-end integration test for the full pre-flight + telemetry chain.
#
# Validates that all pre-flight tooling components work together:
#   1. collect_box_telemetry.sh collects raw telemetry
#   2. analyze_telemetry_metrics.sh extracts structured metrics
#   3. parse_diagnostic_telemetry.sh parses diagnostic info
#   4. check_memory_bounds.sh validates hardware constraints
#   5. check_cross_environment.sh validates cross-environment contract
#
# Read-only, no GPU required, uses mock telemetry fixtures.
#
# Usage: scripts/checks/check_telemetry_integration.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

fail=0

check() { # $1 = description $2 = exit-code-want $3 = actual
  if [ "$2" = "$3" ]; then
    echo "ok   $1 (rc=$3)"
  else
    echo "FAIL: $1 -- want rc=$2, got rc=$3" >&2
    fail=1
  fi
}

# Build a mock telemetry directory from fixtures
echo "=== Building mock telemetry directory ==="
TELEM_ROOT="$(mktemp -d)"
TELEM_DIR="$TELEM_ROOT/telemetry_output"
mkdir -p "$TELEM_DIR"

# Copy a dual-GPU fixture as sycl_devices.txt
cp "$ROOT/scripts/telemetry/fixtures/dual_gpu_level_zero_opencl.txt" "$TELEM_DIR/sycl_devices.txt"

# Create a realistic system_load.txt
cat >"$TELEM_DIR/system_load.txt" <<'EOF'
 10:15:30 up 5 days,  3:22,  1 user,  load average: 0.45, 0.32, 0.28
              total        used        free      shared  buff/cache   available
Mem:       65432100    12345678    45678901       12345     7401234    50000000
Swap:      16777216           0    16777216
EOF

# Create a realistic gpu_topology.txt
cat >"$TELEM_DIR/gpu_topology.txt" <<'EOF'
0000:06:00.0 VGA compatible controller: Intel Corporation Arc Pro B580 [1]
0000:3b:00.0 VGA compatible controller: Intel Corporation Arc Pro B580 [2]
EOF

echo "ok   Mock telemetry directory created at $TELEM_DIR"
echo ""

# --- Step 1: Analyze metrics ---
echo "=== Step 1: Telemetry metrics analysis ==="
metrics_out="$("$ROOT/scripts/telemetry/analyze_telemetry_metrics.sh" "$TELEM_DIR" 2>&1)"
metrics_rc=$?
check "analyze_telemetry_metrics.sh exits 0" 0 "$metrics_rc"

# Validate key metrics from dual-GPU fixture
echo "$metrics_out" | grep -qF '"gpu_count": 4' || { echo "FAIL: expect gpu_count=4 in metrics" >&2; fail=1; }
echo "$metrics_out" | grep -qF '"level_zero": 2' || { echo "FAIL: expect 2 Level-Zero GPUs" >&2; fail=1; }
echo "$metrics_out" | grep -qF '"opencl": 2' || { echo "FAIL: expect 2 OpenCL GPUs" >&2; fail=1; }
echo "$metrics_out" | grep -qF '"load1": "0.45"' || { echo "FAIL: expect load1=0.45" >&2; fail=1; }
echo "$metrics_out" | grep -qF '"gpu_device_count": 2' || { echo "FAIL: expect 2 PCIe GPU devices" >&2; fail=1; }
echo "ok   Metrics: 4 GPUs (2 L0 + 2 OpenCL), load1=0.45, 2 PCIe devices"
echo ""

# --- Step 2: Parse diagnostic telemetry ---
echo "=== Step 2: Diagnostic telemetry parsing ==="
diag_out="$("$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" "$TELEM_DIR/sycl_devices.txt" 2>&1)"
diag_rc=$?
check "parse_diagnostic_telemetry.sh exits 0" 0 "$diag_rc"

echo "$diag_out" | grep -qF "Detected GPU Hardware Backends" || { echo "FAIL: expect GPU backends detected" >&2; fail=1; }
echo "$diag_out" | grep -qF "Level-Zero active" || { echo "FAIL: expect Level-Zero backend" >&2; fail=1; }
echo "$diag_out" | grep -qF "OpenCL active" || { echo "FAIL: expect OpenCL backend" >&2; fail=1; }
echo "$diag_out" | grep -qF "Execution Unit telemetry extracted" || { echo "FAIL: expect EU telemetry" >&2; fail=1; }
echo "ok   Diagnostic: GPU backends, Level-Zero + OpenCL, EU telemetry all detected"
echo ""

# --- Step 3: Pre-flight memory bounds (non-strict) ---
echo "=== Step 3: Pre-flight memory bounds check ==="
bounds_out="$("$ROOT/scripts/tools/check_memory_bounds.sh" 2>&1)"
bounds_rc=$?
check "check_memory_bounds.sh non-strict exits 0" 0 "$bounds_rc"
echo "$bounds_out" | grep -qF "Host RAM:" || { echo "FAIL: expect Host RAM check" >&2; fail=1; }
echo "ok   Memory bounds: non-strict mode completes"
echo ""

# --- Step 4: Cross-environment assertion ---
echo "=== Step 4: Cross-environment assertion ==="
xenv_out="$("$ROOT/scripts/checks/check_cross_environment.sh" auto 2>&1)"
xenv_rc=$?
check "check_cross_environment.sh exits 0 (container env)" 0 "$xenv_rc"
echo "$xenv_out" | grep -qF "ALL PASS" || { echo "FAIL: expect ALL PASS from cross-environment check" >&2; fail=1; }
echo "ok   Cross-environment: all contracts satisfied"
echo ""

# --- Step 5: All scripts are syntactically valid ---
echo "=== Step 5: Syntax validity ==="
for s in \
  "$ROOT/scripts/telemetry/collect_box_telemetry.sh" \
  "$ROOT/scripts/telemetry/analyze_telemetry_metrics.sh" \
  "$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" \
  "$ROOT/scripts/tools/check_memory_bounds.sh" \
  "$ROOT/scripts/tools/run_operator_acceptance.sh" \
  "$ROOT/scripts/checks/check_cross_environment.sh" \
  "$ROOT/scripts/checks/check_preflight_tooling.sh" \
  "$ROOT/scripts/checks/check_telemetry_metrics.sh"; do
  name="$(basename "$s")"
  if bash -n "$s" >/dev/null 2>&1; then
    echo "ok   $name syntax valid"
  else
    echo "FAIL: $name has syntax error" >&2
    fail=1
  fi
done
echo ""

# Cleanup
rm -rf "$TELEM_ROOT"

if [ "$fail" -eq 0 ]; then
  echo "check_telemetry_integration: ALL PASS"
  exit 0
else
  echo "check_telemetry_integration: FAILURES DETECTED" >&2
  exit 1
fi
