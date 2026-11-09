#!/usr/bin/env bash
# Regression test for telemetry export tool.
#
# Validates:
#   1. python3 -m py_compile syntax check
#   2. CSV export with metadata
#   3. JSONL export
#   4. Output file writing
#   5. Error handling for missing/malformed input
#
# Read-only, no GPU required.
#
# Usage: scripts/checks/check_telemetry_export.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

EXPORT="$ROOT/scripts/telemetry/export_telemetry.py"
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
if python3 -m py_compile "$EXPORT" >/dev/null 2>&1; then
  echo "ok   export_telemetry.py syntax OK"
else
  echo "FAIL: export_telemetry.py has a syntax error" >&2
  fail=1
fi
echo ""

# --- Build mock metrics ---
METRICS_FILE="$TEST_DIR/metrics.json"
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

# --- 2. CSV export ---
echo "=== CSV export ==="
CSV_OUT="$TEST_DIR/export.csv"
python3 "$EXPORT" --metrics "$METRICS_FILE" --format csv --output "$CSV_OUT" --include-meta >/dev/null 2>&1
rc=$?
check "CSV export exits 0" 0 "$rc"

# Validate CSV content
if [ -f "$CSV_OUT" ]; then
  echo "ok   CSV file created"
  # Check header
  head -1 "$CSV_OUT" | grep -q "timestamp" || { echo "FAIL: CSV missing timestamp column" >&2; fail=1; }
  head -1 "$CSV_OUT" | grep -q "stage" || { echo "FAIL: CSV missing stage column" >&2; fail=1; }
  head -1 "$CSV_OUT" | grep -q "gpu_count" || { echo "FAIL: CSV missing gpu_count column" >&2; fail=1; }
  head -1 "$CSV_OUT" | grep -q "load1" || { echo "FAIL: CSV missing load1 column" >&2; fail=1; }
  head -1 "$CSV_OUT" | grep -q "level_zero" || { echo "FAIL: CSV missing level_zero column" >&2; fail=1; }
  head -1 "$CSV_OUT" | grep -q "opencl" || { echo "FAIL: CSV missing opencl column" >&2; fail=1; }
  # Check data rows (header + 2 data rows = 3 lines)
  line_count="$(wc -l < "$CSV_OUT")"
  if [ "$line_count" = "3" ]; then
    echo "ok   CSV has header + 2 data rows"
  else
    echo "FAIL: CSV has $line_count lines, expected 3" >&2
    fail=1
  fi
else
  echo "FAIL: CSV file not created" >&2
  fail=1
fi
echo ""

# --- 3. JSONL export ---
echo "=== JSONL export ==="
JSONL_OUT="$TEST_DIR/export.jsonl"
python3 "$EXPORT" --metrics "$METRICS_FILE" --format jsonl --output "$JSONL_OUT" >/dev/null 2>&1
rc=$?
check "JSONL export exits 0" 0 "$rc"

if [ -f "$JSONL_OUT" ]; then
  echo "ok   JSONL file created"
  line_count="$(wc -l < "$JSONL_OUT")"
  if [ "$line_count" = "2" ]; then
    echo "ok   JSONL has 2 data lines"
  else
    echo "FAIL: JSONL has $line_count lines, expected 2" >&2
    fail=1
  fi
  # Validate each line is valid JSON
  python3 -c "import json; [json.loads(l) for l in open('$JSONL_OUT')]" 2>/dev/null || { echo "FAIL: JSONL lines not valid JSON" >&2; fail=1; }
  echo "ok   JSONL lines are valid JSON"
else
  echo "FAIL: JSONL file not created" >&2
  fail=1
fi
echo ""

# --- 4. Stdout output ---
echo "=== Stdout output ==="
out="$(python3 "$EXPORT" --metrics "$METRICS_FILE" --format csv --include-meta 2>/dev/null)"
rc=$?
check "Stdout CSV export exits 0" 0 "$rc"
first_line="$(echo "$out" | head -1)"
echo "$first_line" | grep -q "timestamp" || { echo "FAIL: stdout CSV missing header" >&2; fail=1; }
echo "ok   Stdout output works"
echo ""

# --- 5. Missing input ---
echo "=== Missing input ==="
python3 "$EXPORT" --metrics /nonexistent/metrics.json >/dev/null 2>&1
rc=$?
check "Missing input: exit 2" 2 "$rc"
echo ""

# --- 5. Malformed JSON ---
echo "=== Malformed JSON ==="
BAD_JSON="$TEST_DIR/bad.json"
echo "{ not valid json" >"$BAD_JSON"
python3 "$EXPORT" --metrics "$BAD_JSON" >/dev/null 2>&1
rc=$?
check "Malformed JSON: exit 2" 2 "$rc"
echo ""

# Cleanup
rm -rf "$TEST_DIR"

if [ "$fail" -eq 0 ]; then
  echo "check_telemetry_export: ALL PASS"
  exit 0
else
  echo "check_telemetry_export: FAILURES DETECTED" >&2
  exit 1
fi