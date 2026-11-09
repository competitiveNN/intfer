#!/usr/bin/env bash
# Regression test for telemetry regression detection.
#
# Validates:
#   1. bash -n syntax check
#   2. No regression when current matches baseline
#   3. Regression detected when stage count decreases
#   4. Regression detected when per-stage GPU count decreases
#   5. Regression detected when load1 increases beyond threshold
#   6. Regression detected when Level-Zero/OpenCL backends lost
#   7. Graceful degradation with missing/invalid input files
#
# Read-only, no GPU, no build, no model.
#
# Usage: scripts/checks/check_telemetry_regression.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DETECTOR="$ROOT/scripts/telemetry/detect_telemetry_regression.py"
BASELINE_DIR="$ROOT/scripts/telemetry/baselines"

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
if python3 -m py_compile "$DETECTOR" >/dev/null 2>&1; then
  echo "ok   detect_telemetry_regression.sh syntax OK"
else
  echo "FAIL: detect_telemetry_regression.sh has a syntax error" >&2
  fail=1
fi
echo ""

# --- 2. No regression when current matches baseline ---
echo "=== No regression (identical current & baseline) ==="
BASELINE="$BASELINE_DIR/pp_2stage_baseline.json"
CURRENT="$(mktemp)"
cp "$BASELINE" "$CURRENT"

"$DETECTOR" "$CURRENT" "$BASELINE" >/dev/null 2>&1
rc=$?
check "Identical metrics: no regression (rc=0)" 0 "$rc"
rm -f "$CURRENT"
echo ""

# --- 3. Regression: stage count decreases ---
echo "=== Regression: stage count decreases ==="
CURRENT="$(mktemp)"
cat >"$CURRENT" <<'EOF'
{
  "timestamp": "2026-11-08T20:01:00Z",
  "pp_root": "/tmp/regressed_pp",
  "stage_count": 1,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.45","gpus":[]}
  ]
}
EOF

"$DETECTOR" "$CURRENT" "$BASELINE" >/dev/null 2>&1
rc=$?
check "Stage count 2->1: regression detected (rc=1)" 1 "$rc"
rm -f "$CURRENT"
echo ""

# --- 4. Regression: per-stage GPU count decreases ---
echo "=== Regression: per-stage GPU count decreases ==="
CURRENT="$(mktemp)"
cat >"$CURRENT" <<'EOF'
{
  "timestamp": "2026-11-08T20:01:00Z",
  "pp_root": "/tmp/regressed_pp",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":1,"backends":{"level_zero":1,"opencl":0},"load1":"0.45","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.38","gpus":[]}
  ]
}
EOF

"$DETECTOR" "$CURRENT" "$BASELINE" >/dev/null 2>&1
rc=$?
check "Stage 0 GPU count 2->1: regression detected (rc=1)" 1 "$rc"
rm -f "$CURRENT"

# --- 5. Regression: load1 increases beyond threshold ---
echo "=== Regression: load1 increases beyond threshold ==="
CURRENT="$(mktemp)"
cat >"$CURRENT" <<'EOF'
{
  "timestamp": "2026-11-08T20:01:00Z",
  "pp_root": "/tmp/regressed_pp",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"1.50","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.38","gpus":[]}
  ]
}
EOF

"$DETECTOR" "$CURRENT" "$BASELINE" --threshold-load1 0.5 >/dev/null 2>&1
rc=$?
check "Stage 0 load1 0.45->1.50 (>0.5 threshold): regression detected (rc=1)" 1 "$rc"
rm -f "$CURRENT"

# --- 6. Regression: Level-Zero backend lost ---
echo "=== Regression: Level-Zero backend lost ==="
CURRENT="$(mktemp)"
cat >"$CURRENT" <<'EOF'
{
  "timestamp": "2026-11-08T20:01:00Z",
  "pp_root": "/tmp/regressed_pp",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":2,"backends":{"level_zero":0,"opencl":1},"load1":"0.45","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.38","gpus":[]}
  ]
}
EOF

"$DETECTOR" "$CURRENT" "$BASELINE" >/dev/null 2>&1
rc=$?
check "Stage 0 Level-Zero 1->0: regression detected (rc=1)" 1 "$rc"
rm -f "$CURRENT"
echo ""

# --- 7. No regression: load1 within threshold ---
echo "=== No regression: load1 within threshold ==="
CURRENT="$(mktemp)"
cat >"$CURRENT" <<'EOF'
{
  "timestamp": "2026-11-08T20:01:00Z",
  "pp_root": "/tmp/regressed_pp",
  "stage_count": 2,
  "stages": [
    {"stage":0,"role":"pp_stage_0","device_idx":0,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.90","gpus":[]},
    {"stage":1,"role":"pp_stage_1","device_idx":1,"gpu_count":2,"backends":{"level_zero":1,"opencl":1},"load1":"0.38","gpus":[]}
  ]
}
EOF

"$DETECTOR" "$CURRENT" "$BASELINE" --threshold-load1 0.5 >/dev/null 2>&1
rc=$?
check "Stage 0 load1 0.45->0.90 (<=0.5 threshold increase): no regression (rc=0)" 0 "$rc"
rm -f "$CURRENT"
echo ""

# --- 8. Missing input files ---
echo "=== Missing input files ==="
"$DETECTOR" /nonexistent/current.json "$BASELINE" >/dev/null 2>&1
rc=$?
check "Missing current file: exit 2" 2 "$rc"

"$DETECTOR" "$BASELINE" /nonexistent/baseline.json >/dev/null 2>&1
rc=$?
check "Missing baseline file: exit 2" 2 "$rc"
echo ""

# --- 9. No arguments ---
echo "=== No arguments ==="
"$DETECTOR" >/dev/null 2>&1
rc=$?
check "No arguments: exit 2" 2 "$rc"
echo ""

if [ "$fail" -eq 0 ]; then
  echo "check_telemetry_regression: ALL PASS"
  exit 0
else
  echo "check_telemetry_regression: FAILURES DETECTED" >&2
  exit 1
fi
