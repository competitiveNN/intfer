#!/usr/bin/env bash
# Regression test for telemetry metrics analyzer.
#
# Validates:
#   1. bash -n syntax check
#   2. Runs against all fixture files and emits valid JSON
#   3. Extracts correct GPU counts per fixture
#   4. Extracts correct backend distribution per fixture
#   5. Graceful degradation when telemetry dir is missing
#   6. JSON structure has all required top-level keys
#
# Read-only, no GPU, no build, no model.
#
# Usage: scripts/checks/check_telemetry_metrics.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

ANALYZER="$ROOT/scripts/telemetry/analyze_telemetry_metrics.sh"
FIXTURE_DIR="$ROOT/scripts/telemetry/fixtures"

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
if bash -n "$ANALYZER" >/dev/null 2>&1; then
  echo "ok   analyze_telemetry_metrics.sh syntax OK"
else
  echo "FAIL: analyze_telemetry_metrics.sh has a syntax error" >&2
  fail=1
fi
echo ""

# --- Required JSON keys ---
REQUIRED_KEYS='"timestamp" "environment" "sycl" "pci" "system"'

# --- 2-5. Run against all fixtures ---
echo "=== Fixture-based metric extraction ==="
for fix in "$FIXTURE_DIR"/*.txt; do
  name="$(basename "$fix")"
  # Copy fixture to a temp dir as sycl_devices.txt (analyzer expects that filename)
  TMP_FIX="$(mktemp -d)"
  cp "$fix" "$TMP_FIX/sycl_devices.txt"
  out="$("$ANALYZER" "$TMP_FIX" 2>&1)"
  rc=$?
  check "Fixture $name: exits 0" 0 "$rc"
  rm -rf "$TMP_FIX"

  # Valid JSON (quick check: must contain all required keys)
  all_keys=true
  for key in $REQUIRED_KEYS; do
    if ! echo "$out" | grep -qF "$key"; then
      echo "FAIL: Fixture $name: missing JSON key $key" >&2
      fail=1
      all_keys=false
    fi
  done
  if [ "$all_keys" = true ]; then
    echo "ok   Fixture $name: valid JSON structure"
  fi

  # Extract gpu_count and backend counts from JSON
  gpu_count="$(echo "$out" | grep -oE '"gpu_count": [0-9]+' | grep -oE '[0-9]+')"
  level_zero_count="$(echo "$out" | grep -oE '"level_zero": [0-9]+' | grep -oE '[0-9]+')"
  opencl_count="$(echo "$out" | grep -oE '"opencl": [0-9]+' | grep -oE '[0-9]+')"
  echo "     gpu_count=$gpu_count (L0=$level_zero_count, OpenCL=$opencl_count)"

  # Per-fixture GPU count expectations
  case "$name" in
    dual_gpu_level_zero_opencl.txt)
      [ "$gpu_count" = "4" ] || { echo "FAIL: $name: want gpu_count=4, got $gpu_count" >&2; fail=1; }
      [ "$level_zero_count" = "2" ] || { echo "FAIL: $name: want level_zero=2" >&2; fail=1; }
      [ "$opencl_count" = "2" ] || { echo "FAIL: $name: want opencl=2" >&2; fail=1; }
      ;;
    dual_gpu_opencl_only.txt)
      [ "$gpu_count" = "2" ] || { echo "FAIL: $name: want gpu_count=2, got $gpu_count" >&2; fail=1; }
      [ "$opencl_count" = "2" ] || { echo "FAIL: $name: want opencl=2" >&2; fail=1; }
      ;;
    mixed_backends.txt)
      [ "$gpu_count" = "2" ] || { echo "FAIL: $name: want gpu_count=2, got $gpu_count" >&2; fail=1; }
      [ "$level_zero_count" = "1" ] || { echo "FAIL: $name: want level_zero=1" >&2; fail=1; }
      [ "$opencl_count" = "1" ] || { echo "FAIL: $name: want opencl=1" >&2; fail=1; }
      ;;
    single_gpu_level_zero.txt)
      [ "$gpu_count" = "1" ] || { echo "FAIL: $name: want gpu_count=1, got $gpu_count" >&2; fail=1; }
      [ "$level_zero_count" = "1" ] || { echo "FAIL: $name: want level_zero=1" >&2; fail=1; }
      ;;
    cpu_only.txt|malformed.txt|empty.txt)
      [ "$gpu_count" = "0" ] || { echo "FAIL: $name: want gpu_count=0, got $gpu_count" >&2; fail=1; }
      ;;
  esac
done
echo ""

# --- 6. Missing directory graceful degradation ---
echo "=== Missing directory ==="
out="$("$ANALYZER" /nonexistent/telemetry/dir 2>&1)"
rc=$?
check "Missing telemetry dir: exits 0" 0 "$rc"
echo "$out" | grep -qF '"gpu_count": 0' || { echo "FAIL: Missing dir: expect gpu_count=0" >&2; fail=1; }
echo "ok   Missing telemetry dir: gpu_count=0 (graceful degrade)"
echo ""

# --- 7. Empty directory graceful degradation ---
echo "=== Empty directory ==="
EMPTY_DIR="$(mktemp -d)"
out="$("$ANALYZER" "$EMPTY_DIR" 2>&1)"
rc=$?
check "Empty telemetry dir: exits 0" 0 "$rc"
echo "$out" | grep -qF '"gpu_count": 0' || { echo "FAIL: Empty dir: expect gpu_count=0" >&2; fail=1; }
rm -rf "$EMPTY_DIR"
echo "ok   Empty telemetry dir: gpu_count=0 (graceful degrade)"
echo ""

if [ "$fail" -eq 0 ]; then
  echo "check_telemetry_metrics: ALL PASS"
  exit 0
else
  echo "check_telemetry_metrics: FAILURES DETECTED" >&2
  exit 1
fi
