#!/usr/bin/env bash
# Regression test for baseline management script.
#
# Validates:
#   1. python3 -m py_compile syntax check
#   2. List empty baselines directory
#   3. Save baseline from metrics file
#   4. List shows saved baseline
#   5. Show baseline content
#   6. Compare two baselines
#   7. Delete baseline
#   7. Error handling for missing/invalid inputs
#
# Read-only, no GPU required.
#
# Usage: scripts/checks/check_baseline_management.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MANAGE="$ROOT/scripts/telemetry/manage_baselines.py"
TEST_BASELINES_DIR="$ROOT/scripts/telemetry/baselines_test"

fail=0

check() { # $1 = description $2 = exit-code-want $3 = actual
  if [ "$2" = "$3" ]; then
    echo "ok   $1 (rc=$3)"
  else
    echo "FAIL: $1 -- want rc=$2, got rc=$3" >&2
    fail=1
  fi
}

# Override baselines dir for testing
export BASELINES_DIR_OVERRIDE="$TEST_BASELINES_DIR"

# --- 1. Syntax check ---
echo "=== Syntax check ==="
if python3 -m py_compile "$MANAGE" >/dev/null 2>&1; then
  echo "ok   manage_baselines.py syntax OK"
else
  echo "FAIL: manage_baselines.py has a syntax error" >&2
  fail=1
fi
echo ""

# Clean test directory
rm -rf "$TEST_BASELINES_DIR"
mkdir -p "$TEST_BASELINES_DIR"

# --- 2. List empty baselines ---
echo "=== List empty baselines ==="
out="$(python3 "$MANAGE" list 2>&1)"
rc=$?
check "List empty dir exits 0" 0 "$rc"
echo "$out" | grep -q "No baselines stored" || { echo "FAIL: expect 'No baselines stored'" >&2; fail=1; }
echo "ok   Empty list output correct"
echo ""

# --- 3. Save baseline ---
echo "=== Save baseline ==="
METRICS_FILE="$TEST_BASELINES_DIR/test_metrics.json"
cat >"$METRICS_FILE" <<'EOF'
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

python3 "$MANAGE" save baseline_test "$METRICS_FILE" >/dev/null 2>&1
rc=$?
check "Save baseline exits 0" 0 "$rc"

# Verify file exists
if [ -f "$TEST_BASELINES_DIR/baseline_test.json" ]; then
  echo "ok   Baseline file created"
else
  echo "FAIL: Baseline file not created" >&2
  fail=1
fi
echo ""

# --- 4. List shows saved baseline ---
echo "=== List shows saved baseline ==="
out="$(python3 "$MANAGE" list 2>&1)"
rc=$?
check "List after save exits 0" 0 "$rc"
echo "$out" | grep -q "baseline_test" || { echo "FAIL: expect baseline_test in list" >&2; fail=1; }
echo "$out" | grep -q "2 stages" || { echo "FAIL: expect 2 stages in list" >&2; fail=1; }
echo "$out" | grep -q "4 GPUs" || { echo "FAIL: expect 4 GPUs in list" >&2; fail=1; }
echo "ok   List output correct"
echo ""

# --- 5. Show baseline content ---
echo "=== Show baseline content ==="
out="$(python3 "$MANAGE" show baseline_test 2>&1)"
rc=$?
check "Show baseline exits 0" 0 "$rc"
echo "$out" | grep -q '"stage_count": 2' || { echo "FAIL: expect stage_count 2" >&2; fail=1; }
echo "ok   Show baseline content correct"
echo ""

# --- 6. Save second baseline for comparison ---
echo "=== Save second baseline ==="
METRICS_FILE2="$TEST_BASELINES_DIR/test_metrics2.json"
cat >"$METRICS_FILE2" <<'EOF'
{
  "timestamp": "2026-11-08T21:00:00Z",
  "pp_root": "/tmp/pp_telemetry2",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":1,"backends":{"level_zero":1,"opencl":0},"load1":"0.80","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.50","gpus":[]}
  ]
}
EOF

python3 "$MANAGE" save baseline_test2 "$METRICS_FILE2" >/dev/null 2>&1
rc=$?
check "Save second baseline exits 0" 0 "$rc"
echo ""

# --- 7. Compare baselines ---
echo "=== Compare baselines ==="
out="$(python3 "$MANAGE" compare baseline_test baseline_test2 2>&1)"
rc=$?
check "Compare baselines exits 0" 0 "$rc"
echo "$out" | grep -q "GPU count changed" || { echo "FAIL: expect GPU count change detected" >&2; fail=1; }
echo "$out" | grep -q "OpenCL count changed" || { echo "FAIL: expect OpenCL change detected" >&2; fail=1; }
echo "ok   Comparison detected changes correctly"
echo ""

# --- 8. Error handling ---
echo "=== Error handling ==="
python3 "$MANAGE" show nonexistent >/dev/null 2>&1
rc=$?
check "Show nonexistent baseline exits non-zero" 1 "$rc"

python3 "$MANAGE" compare baseline_test nonexistent >/dev/null 2>&1
rc=$?
check "Compare with nonexistent exits non-zero" 1 "$rc"

python3 "$MANAGE" delete baseline_test >/dev/null 2>&1
rc=$?
check "Delete baseline exits 0" 0 "$rc"

# Verify deletion
if [ ! -f "$TEST_BASELINES_DIR/baseline_test.json" ]; then
  echo "ok   Baseline file deleted"
else
  echo "FAIL: Baseline file not deleted" >&2
  fail=1
fi
echo ""

# --- 9. Force overwrite ---
echo "=== Force overwrite ==="
python3 "$MANAGE" save baseline_test "$METRICS_FILE" >/dev/null 2>&1
rc=$?
check "Save new baseline exits 0" 0 "$rc"

# Try without force - should fail
python3 "$MANAGE" save baseline_test "$METRICS_FILE" >/dev/null 2>&1
rc=$?
check "Save without force on existing fails" 1 "$rc"

# With force - should succeed
python3 "$MANAGE" save baseline_test "$METRICS_FILE" --force >/dev/null 2>&1
rc=$?
check "Save with force succeeds" 0 "$rc"
echo ""

# Cleanup
rm -rf "$TEST_BASELINES_DIR"

if [ "$fail" -eq 0 ]; then
  echo "check_baseline_management: ALL PASS"
  exit 0
else
  echo "check_baseline_management: FAILURES DETECTED" >&2
  exit 1
fi