#!/usr/bin/env bash
# Regression test for historical trend analysis tool.
#
# Validates:
#   1. python3 -m py_compile syntax check
#   2. Trend computation with multiple CSV files
#   3. JSON output format
#   4. Trend detection (increasing/decreasing/stable)
#   5. Error handling for missing/invalid input
#
# Read-only, no GPU required.
#
# Usage: scripts/checks/check_trend_analysis.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TREND="$ROOT/scripts/telemetry/analyze_trends.py"
TEST_DIR="$(mktemp -d)"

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
if python3 -m py_compile "$TREND" >/dev/null 2>&1; then
  echo "ok   analyze_trends.py syntax OK"
else
  echo "FAIL: analyze_trends.py has a syntax error" >&2
  fail=1
fi
echo ""

# --- Create test CSV files with known trends ---
echo "=== Creating test data ==="

# File 1: baseline (low load1, high GPU)
cat >"$TEST_DIR/run1.csv" <<'EOF'
timestamp,stage,role,device_idx,gpu_count,load1,level_zero,opencl
2026-11-01T10:00:00Z,0,pp_stage_0,0,2,0.20,1,1
2026-11-01T10:00:00Z,1,pp_stage_1,1,2,0.20,1,1
EOF

# File 2: slightly higher load
cat >"$TEST_DIR/run2.csv" <<'EOF'
timestamp,stage,role,device_idx,gpu_count,load1,level_zero,opencl
2026-11-02T10:00:00Z,0,pp_stage_0,0,2,0.50,1,1
2026-11-02T10:00:00Z,1,pp_stage_1,1,2,0.50,1,1
EOF

# File 3: higher load (increasing trend)
cat >"$TEST_DIR/run3.csv" <<'EOF'
timestamp,stage,role,device_idx,gpu_count,load1,level_zero,opencl
2026-11-03T10:00:00Z,0,pp_stage_0,0,2,1.20,1,1
2026-11-03T10:00:00Z,1,pp_stage_1,1,2,1.20,1,1
EOF

# File 4: decreasing GPU count (decreasing trend)
cat >"$TEST_DIR/run4.csv" <<'EOF'
timestamp,stage,role,device_idx,gpu_count,load1,level_zero,opencl
2026-11-04T10:00:00Z,0,pp_stage_0,0,2,0.30,1,1
2026-11-04T10:00:00Z,1,pp_stage_1,1,1,0.30,1,1
EOF

echo "ok   Test data created"
echo ""

# --- 2. Basic trend analysis ---
echo "=== Trend analysis on CSV files ==="
out="$(python3 "$TREND" --data-dir "$TEST_DIR" --pattern "*.csv" 2>&1)"
rc=$?
check "Trend analysis exits 0" 0 "$rc"

echo "$out" | grep -q "Files analyzed: 4" || { echo "FAIL: expect 4 files analyzed" >&2; fail=1; }
echo "$out" | grep -q "Stage 0:" || { echo "FAIL: expect Stage 0 in output" >&2; fail=1; }
echo "$out" | grep -q "Stage 1:" || { echo "FAIL: expect Stage 1 in output" >&2; fail=1; }
echo "$out" | grep -q "load1" || { echo "FAIL: expect load1 in output" >&2; fail=1; }
echo "$out" | grep -q "gpu_count" || { echo "FAIL: expect gpu_count in output" >&2; fail=1; }
echo "ok   Basic trend analysis works"
echo ""

# --- 3. Verify load1 increasing trend detected ---
echo "=== Load1 increasing trend ==="
out="$(python3 "$TREND" --data-dir "$TEST_DIR" --pattern "*.csv" 2>&1)"
echo "$out" | grep -q "load1.*increasing" || { echo "FAIL: expect load1 increasing trend" >&2; fail=1; }
echo "ok   Load1 increasing trend detected"
echo ""

# --- 4. Verify GPU count decreasing trend detected ---
echo "=== GPU count decreasing trend ==="
out="$(python3 "$TREND" --data-dir "$TEST_DIR" --pattern "*.csv" 2>&1)"
echo "$out" | grep -q "gpu_count.*decreasing" || { echo "FAIL: expect gpu_count decreasing trend" >&2; fail=1; }
echo "ok   GPU count decreasing trend detected"
echo ""

# --- 5. JSON output ---
echo "=== JSON output ==="
out="$(python3 "$TREND" --data-dir "$TEST_DIR" --pattern "*.csv" --json 2>&1)"
rc=$?
check "JSON output exits 0" 0 "$rc"
echo "$out" | python3 -m json.tool >/dev/null 2>&1 || { echo "FAIL: invalid JSON output" >&2; fail=1; }
echo "$out" | grep -q '"trend": "increasing"' || { echo "FAIL: JSON missing increasing trend" >&2; fail=1; }
echo "ok   JSON output valid"
echo ""

# --- 6. Output file ---
echo "=== Output file ==="
OUT_FILE="$TEST_DIR/trend_report.txt"
python3 "$TREND" --data-dir "$TEST_DIR" --pattern "*.csv" --output "$OUT_FILE" >/dev/null 2>&1
rc=$?
check "Output file exits 0" 0 "$rc"
[ -f "$OUT_FILE" ] || { echo "FAIL: output file not created" >&2; fail=1; }
[ -s "$OUT_FILE" ] || { echo "FAIL: output file is empty" >&2; fail=1; }
grep -q "Files analyzed: 4" "$OUT_FILE" || { echo "FAIL: output file missing content" >&2; fail=1; }
echo "ok   Output file created with correct content"
echo ""

# --- 7. Empty directory ---
echo "=== Empty directory ==="
EMPTY_DIR="$(mktemp -d)"
out="$(python3 "$TREND" --data-dir "$EMPTY_DIR" --pattern "*.csv" 2>&1)"
rc=$?
check "Empty directory exits 0" 0 "$rc"
echo "$out" | grep -q "No files matching" || { echo "FAIL: expect 'No files matching' error" >&2; fail=1; }
rm -rf "$EMPTY_DIR"
echo ""

# --- 7. Missing directory ---
echo "=== Missing directory ==="
python3 "$TREND" --data-dir "/nonexistent/dir" --pattern "*.csv" >/dev/null 2>&1
rc=$?
check "Missing directory: exit 2" 2 "$rc"
echo ""

# --- 8. JSONL support ---
echo "=== JSONL support ==="
JSONL_DIR="$(mktemp -d)"
cat >"$JSONL_DIR/run1.jsonl" <<'EOF'
{"timestamp": "2026-11-01T10:00:00Z", "stage": 0, "role": "pp_stage_0", "device_idx": 0, "gpu_count": 2, "load1": "0.20", "level_zero": 1, "opencl": 1}
{"timestamp": "2026-11-01T10:00:00Z", "stage": 1, "role": "pp_stage_1", "device_idx": 1, "gpu_count": 2, "load1": "0.20", "level_zero": 1, "opencl": 1}
EOF
cat >"$JSONL_DIR/run2.jsonl" <<'EOF'
{"timestamp": "2026-11-02T10:00:00Z", "stage": 0, "role": "pp_stage_0", "device_idx": 0, "gpu_count": 2, "load1": "0.80", "level_zero": 1, "opencl": 1}
{"timestamp": "2026-11-02T10:00:00Z", "stage": 1, "role": "pp_stage_1", "device_idx": 1, "gpu_count": 2, "load1": "0.80", "level_zero": 1, "opencl": 1}
EOF

out="$(python3 "$TREND" --data-dir "$JSONL_DIR" --pattern "*.jsonl" 2>&1)"
rc=$?
check "JSONL support exits 0" 0 "$rc"
echo "$out" | grep -q "Files analyzed: 2" || { echo "FAIL: expect 2 JSONL files analyzed" >&2; fail=1; }
echo "ok   JSONL support works"
rm -rf "$JSONL_DIR"
echo ""

# Cleanup
rm -rf "$TEST_DIR"

if [ "$fail" -eq 0 ]; then
  echo "check_trend_analysis: ALL PASS"
  exit 0
else
  echo "check_trend_analysis: FAILURES DETECTED" >&2
  exit 1
fi