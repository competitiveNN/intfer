#!/usr/bin/env bash
# PP double-buffering verification test.
#
# Verifies that the async pipeline parallel double-buffering infrastructure
# is properly configured in the codebase:
#   - INTFER_DRAFT_ASYNC_DOUBLE_BUFFER default-on in main.cpp
#   - PP staging infrastructure present in engine
#   - Two-slot ring configuration is wired
#
# Read-only, no GPU required. Syntax and configuration verification only.
#
# Usage: scripts/gates/test_pp_double_buffer.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

. "$SCRIPT_DIR/../lib/_gate_build.sh"
gate_require_build intfer_cli || exit 1

MAIN_CPP="$ROOT/examples/intfer_cli/main.cpp"
ENGINE_CPP="$ROOT/src/engine/engine.cpp"

status=0

check() {
  local desc="$1" pattern="$2" file="$3"
  if grep -q "$pattern" "$file" 2>/dev/null; then
    echo "ok   $desc"
  else
    echo "FAIL $desc (pattern '$pattern' not found in $file)"
    status=1
  fi
}

echo "=== PP Double-Buffering Verification ==="

# 1. Double-buffer default-on in main.cpp
check "INTFER_DRAFT_ASYNC_DOUBLE_BUFFER default-on" \
  'INTFER_DRAFT_ASYNC_DOUBLE_BUFFER.*"1"' "$MAIN_CPP"

# 2. Double-buffer documentation in main.cpp
check "Double-buffer documentation in main.cpp" \
  'two-slot double buffering' "$MAIN_CPP"

# 3. PP staging ready check in engine
check "PP staging ready check in engine" \
  'pp_staging_ready' "$ENGINE_CPP"

# 4. PP staging setup present
check "PP setup_pp_staging in engine" \
  'setup_pp_staging' "$ENGINE_CPP"

# 5. PP handoff stage present
check "PP handoff stage in engine" \
  'pp_handoff_stage' "$ENGINE_CPP"

# 6. PP double-buffer slots (two-slot ring) present
check "PP double-buffer slots[0] in engine" \
  'slots\[0\]' "$ENGINE_CPP"
check "PP double-buffer slots[1] in engine" \
  'slots\[1\]' "$ENGINE_CPP"

# 7. PP active_chain toggle (double-buffer ping-pong) present
check "PP active_chain toggle in engine" \
  'active_chain' "$ENGINE_CPP"

echo ""
if [ "$status" -eq 0 ]; then
  echo "PP double-buffering verification: PASS"
else
  echo "PP double-buffering verification: FAIL"
fi
exit "$status"
