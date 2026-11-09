#!/usr/bin/env bash
# B580-safe default regression gate.
#
# Verifies that the two dangerous defaults found on physical 2x B580 hardware
# are set to safe values in source code:
#   * INTFER_DPAS48_FOLD defaults to OFF (row-fold hoist failed value-identity
#     on B580: dpas_fold_probe E4 real-kernel readback R=1 vs R=2 differed at
#     rows 1+).
#   * INTFER_TILE_SCHED defaults to OFF (work-stealing SLM claim queue caused
#     E4 kernel mismatch on B580).
#   * INTFER_DPAS48_WG defaults to 32 (widened DPAS48 work-group for EU
#     saturation on 20 Xe cores / 160 CUs).
#
# No GPU required — source-level only. Runs on any box.
#
# Usage: scripts/gates/test_b580_defaults.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

. "$SCRIPT_DIR/../lib/_gate_build.sh"
gate_require_build intfer_cli || exit 1

MAIN_CPP="$ROOT/examples/intfer_cli/main.cpp"
QGEMM_CPP="$ROOT/src/gemm/quant_gemm.cpp"

fail=0

check() { # $1 = file $2 = pattern $3 = description
  if ! grep -qF "$2" "$1"; then
    echo "FAIL: $3 not found in $1" >&2
    fail=1
  else
    echo "ok   $3"
  fi
}

check_not() { # $1 = file $2 = pattern $3 = description
  if grep -qF "$2" "$1"; then
    echo "FAIL: $3 unexpectedly present in $1" >&2
    fail=1
  else
    echo "ok   $3"
  fi
}

echo "=== B580-safe default regression checks ==="

# INTFER_DPAS48_WG defaults to 32
check "$MAIN_CPP" 'setenv("INTFER_DPAS48_WG", "32", 0)' \
  "INTFER_DPAS48_WG defaults to 32 in main.cpp"

check_not "$MAIN_CPP" 'setenv("INTFER_DPAS48_FOLD", "1", 0)' \
  "INTFER_DPAS48_FOLD NOT default-on in main.cpp"

check "$QGEMM_CPP" 'getenv("INTFER_TILE_SCHED") != nullptr' \
  "INTFER_TILE_SCHED defaults to OFF in quant_gemm.cpp"

check "$ROOT/src/engine/engine.cpp" 'getenv("INTFER_DPAS48_FOLD")' \
  "INTFER_DPAS48_FOLD opt-in via getenv in engine.cpp"
check "$ROOT/src/engine/engine.cpp" "env[0] == '1'" \
  "INTFER_DPAS48_FOLD requires explicit '1' value in engine.cpp"

echo ""
if [ "$fail" = "0" ]; then
  echo "B580-DEFAULTS TEST: PASS"
  exit 0
else
  echo "B580-DEFAULTS TEST: FAIL — B580-safe defaults regressed" >&2
  exit 1
fi
