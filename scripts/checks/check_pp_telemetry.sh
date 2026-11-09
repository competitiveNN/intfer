#!/usr/bin/env bash
# Regression test for multi-device pipeline parallel telemetry.
#
# Validates:
#   1. bash -n syntax check on collect_pp_telemetry.sh and aggregate_pp_telemetry.sh
#   2. collect_pp_telemetry.sh creates per-stage directories with correct metadata
#   3. aggregate_pp_telemetry.sh emits valid JSON with correct stage counts and GPU counts
#   4. Graceful degradation when PP root directory is missing/empty
#
# Read-only, no GPU, no build, no model.
#
# Usage: scripts/checks/check_pp_telemetry.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

COLLECT_PP="$ROOT/scripts/telemetry/collect_pp_telemetry.sh"
AGGREGATE_PP="$ROOT/scripts/telemetry/aggregate_pp_telemetry.sh"
COLLECT="$ROOT/scripts/telemetry/collect_box_telemetry.sh"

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
for s in "$COLLECT_PP" "$AGGREGATE_PP" "$COLLECT"; do
  name="$(basename "$s")"
  if bash -n "$s" >/dev/null 2>&1; then
    echo "ok   $name syntax OK"
  else
    echo "FAIL: $name has a syntax error" >&2
    fail=1
  fi
done
echo ""

# --- 2. PP telemetry collection creates per-stage directories ---
echo "=== PP telemetry collection ==="
PP_ROOT="$(mktemp -d)"
"$COLLECT_PP" "$PP_ROOT" 2 >/dev/null 2>&1
collect_rc=$?
check "collect_pp_telemetry.sh exits 0" 0 "$collect_rc"

# Verify stage directories exist
for stage in 0 1; do
  stage_dir="$PP_ROOT/stage_$stage"
  if [ -d "$stage_dir" ]; then
    echo "ok   stage_$stage directory exists"
  else
    echo "FAIL: stage_$stage directory missing" >&2
    fail=1
  fi

  # Verify PP metadata in system_load.txt
  if [ -r "$stage_dir/system_load.txt" ]; then
    pp_stage="$(grep -E '^PP_STAGE=' "$stage_dir/system_load.txt" | cut -d= -f2 || true)"
    pp_role="$(grep -E '^PP_ROLE=' "$stage_dir/system_load.txt" | cut -d= -f2 || true)"
    device_idx="$(grep -E '^DEVICE_IDX=' "$stage_dir/system_load.txt" | cut -d= -f2 || true)"
    echo "     stage_$stage: PP_STAGE=$pp_stage PP_ROLE=$pp_role DEVICE_IDX=$device_idx"
    if [ "$pp_stage" != "$stage" ]; then
      echo "FAIL: stage_$stage: expect PP_STAGE=$stage, got $pp_stage" >&2
      fail=1
    fi
    if [ "$pp_role" != "pp_stage_$stage" ]; then
      echo "FAIL: stage_$stage: expect PP_ROLE=pp_stage_$stage, got $pp_role" >&2
      fail=1
    fi
    if [ "$device_idx" != "$stage" ]; then
      echo "FAIL: stage_$stage: expect DEVICE_IDX=$stage, got $device_idx" >&2
      fail=1
    fi
  else
    echo "FAIL: stage_$stage: system_load.txt missing" >&2
    fail=1
  fi
done
echo ""

# --- 3. PP telemetry aggregation ---
echo "=== PP telemetry aggregation ==="
agg_out="$("$AGGREGATE_PP" "$PP_ROOT" 2>&1)"
agg_rc=$?
check "aggregate_pp_telemetry.sh exits 0" 0 "$agg_rc"

# Validate JSON structure
echo "$agg_out" | grep -qF '"stage_count": 2' || { echo "FAIL: expect stage_count=2" >&2; fail=1; }
echo "$agg_out" | grep -qF '"stage":0' || { echo "FAIL: expect stage 0 entry" >&2; fail=1; }
echo "$agg_out" | grep -qF '"stage":1' || { echo "FAIL: expect stage 1 entry" >&2; fail=1; }
echo "$agg_out" | grep -qF '"role":"pp_stage_0"' || { echo "FAIL: expect pp_stage_0 role" >&2; fail=1; }
echo "$agg_out" | grep -qF '"role":"pp_stage_1"' || { echo "FAIL: expect pp_stage_1 role" >&2; fail=1; }
echo "$agg_out" | grep -qF '"device_idx":0' || { echo "FAIL: expect device_idx=0" >&2; fail=1; }
echo "$agg_out" | grep -qF '"device_idx":1' || { echo "FAIL: expect device_idx=1" >&2; fail=1; }
echo "ok   Aggregation: 2 stages, correct roles and device indices"
echo ""

# --- 4. Missing PP root graceful degradation ---
echo "=== Missing PP root ==="
agg_out="$("$AGGREGATE_PP" /nonexistent/pp/root 2>&1)"
agg_rc=$?
check "Missing PP root: exits 0" 0 "$agg_rc"
echo "$agg_out" | grep -qF '"stage_count": 0' || { echo "FAIL: expect stage_count=0" >&2; fail=1; }
echo "ok   Missing PP root: stage_count=0 (graceful degrade)"
echo ""

# --- 5. Empty PP root graceful degradation ---
echo "=== Empty PP root ==="
EMPTY_DIR="$(mktemp -d)"
agg_out="$("$AGGREGATE_PP" "$EMPTY_DIR" 2>&1)"
agg_rc=$?
check "Empty PP root: exits 0" 0 "$agg_rc"
echo "$agg_out" | grep -qF '"stage_count": 0' || { echo "FAIL: expect stage_count=0" >&2; fail=1; }
rm -rf "$EMPTY_DIR"
echo "ok   Empty PP root: stage_count=0 (graceful degrade)"
echo ""

# Cleanup
rm -rf "$PP_ROOT"

if [ "$fail" -eq 0 ]; then
  echo "check_pp_telemetry: ALL PASS"
  exit 0
else
  echo "check_pp_telemetry: FAILURES DETECTED" >&2
  exit 1
fi
