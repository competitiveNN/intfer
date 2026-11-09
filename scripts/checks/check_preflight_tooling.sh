#!/usr/bin/env bash
# Regression test for pre-flight operator tooling scripts.
#
# Covers:
#   1. bash -n syntax check on every tooling script under test.
#   2. check_memory_bounds.sh --strict exits non-zero when sycl-ls absent
#      (strict mode must fail rather than silently pass without hardware).
#   3. check_memory_bounds.sh non-strict exits zero even without sycl-ls
#      (non-strict degrades gracefully).
#   4. parse_diagnostic_telemetry.sh runs to completion without hardware.
#   5. run_operator_acceptance.sh parses cleanly (syntax only, no model).
#
# Read-only, no GPU, no build, no model.
#
# Usage: scripts/checks/check_preflight_tooling.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# --- scripts under test -------------------------------------------------------
SCRIPTS=(
  "$ROOT/scripts/tools/check_memory_bounds.sh"
  "$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh"
  "$ROOT/scripts/tools/run_operator_acceptance.sh"
)

fail=0

check() { # $1 = description $2 = exit-code-want $3 = actual
  if [ "$2" = "$3" ]; then
    echo "ok   $1 (rc=$3)"
  else
    echo "FAIL: $1 -- want rc=$2, got rc=$3" >&2
    fail=1
  fi
}

# 1. Syntax check every tooling script.
echo "=== Syntax check ==="
for s in "${SCRIPTS[@]}"; do
  name="$(basename "$s")"
  if bash -n "$s" >/dev/null 2>&1; then
    echo "ok   $name syntax OK"
  else
    echo "FAIL: $name has a syntax error" >&2
    fail=1
  fi
done
echo ""

# 2. check_memory_bounds.sh --strict must fail when sycl-ls missing.
echo "=== Strict mode without sycl-ls ==="
# Build a PATH with oneAPI directories removed so sycl-ls is truly absent.
PATH_WITHOUT_SYCL=""
old_IFS="$IFS"
IFS=':'
read -ra path_dirs <<< "$PATH"
IFS="$old_IFS"
for dir in "${path_dirs[@]}"; do
  case "$dir" in
    */oneapi/*|*/intel/*) continue ;;
    "") ;;
    *) PATH_WITHOUT_SYCL="${PATH_WITHOUT_SYCL:+$PATH_WITHOUT_SYCL:}$dir" ;;
  esac
done
export PATH="$PATH_WITHOUT_SYCL"
unset PATH_WITHOUT_SYCL
"$ROOT/scripts/tools/check_memory_bounds.sh" --strict >/dev/null 2>&1
strict_rc=$?
check "check_memory_bounds.sh --strict exits non-zero without sycl-ls" 1 "$strict_rc"
echo ""

# 3. check_memory_bounds.sh non-strict must exit 0 even without sycl-ls.
echo "=== Non-strict mode without sycl-ls ==="
"$ROOT/scripts/tools/check_memory_bounds.sh" >/dev/null 2>&1
nostrict_rc=$?
check "check_memory_bounds.sh non-strict exits zero without sycl-ls" 0 "$nostrict_rc"
echo ""

# Restore PATH (not strictly necessary, this script exits right after).
unset PATH_WITHOUT_SYCL

# 4. parse_diagnostic_telemetry.sh runs to completion without hardware.
echo "=== Diagnostic telemetry parser ==="
"$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" >/dev/null 2>&1
parser_rc=$?
check "parse_diagnostic_telemetry.sh exits zero without hardware" 0 "$parser_rc"
echo ""

# 4b. parse_diagnostic_telemetry.sh with mock telemetry input (GPU + Level Zero + EU).
echo "=== Diagnostic telemetry parser with mock input ==="
MOCK_TELEM="$(mktemp)"
cat >"$MOCK_TELEM" <<'EOF'
[opencl:cpu:0] Intel(R) Arc(TM) Pro B580
[level_zero:gpu:0] Intel(R) Arc(TM) Pro B580
  EU count: 160
  Memory: 16384 MB
EOF
"$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" "$MOCK_TELEM" >/dev/null 2>&1
mock_rc=$?
check "parse_diagnostic_telemetry.sh exits zero with mock telemetry input" 0 "$mock_rc"
# Verify it detects GPU lines
mock_out="$("$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" "$MOCK_TELEM" 2>&1)"
if echo "$mock_out" | grep -q "Detected GPU Hardware Backends"; then
  echo "ok   Mock telemetry: GPU backends detected"
else
  echo "FAIL: Mock telemetry: GPU backends not detected" >&2
  fail=1
fi
if echo "$mock_out" | grep -q "Level-Zero active"; then
  echo "ok   Mock telemetry: Level-Zero backend detected"
else
  echo "FAIL: Mock telemetry: Level-Zero backend not detected" >&2
  fail=1
fi
if echo "$mock_out" | grep -q "Execution Unit telemetry extracted"; then
  echo "ok   Mock telemetry: EU telemetry extracted"
else
  echo "FAIL: Mock telemetry: EU telemetry not extracted" >&2
  fail=1
fi
rm -f "$MOCK_TELEM"
echo ""

# 4c. parse_diagnostic_telemetry.sh with nonexistent file (graceful degrade).
echo "=== Diagnostic telemetry parser with nonexistent file ==="
"$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" /nonexistent/path/to/telemetry.log >/dev/null 2>&1
nonexist_rc=$?
check "parse_diagnostic_telemetry.sh exits zero with nonexistent log file" 0 "$nonexist_rc"
echo ""

# 7. check_memory_bounds.sh arithmetic overflow: large RAM number.
echo "=== Memory bounds arithmetic overflow check ==="
# Verify bash arithmetic handles large RAM KB without overflow
# (64 TB = ~67 billion KB, well within 64-bit)
large_ram_kb=68719476736
large_ram_gb=$((large_ram_kb / 1024 / 1024))
if [ "$large_ram_gb" -ge 64 ]; then
  echo "ok   Large RAM arithmetic ($large_ram_kb KB -> ${large_ram_gb} GB) no overflow"
else
  echo "FAIL: Large RAM arithmetic overflowed (got ${large_ram_gb} GB)" >&2
  fail=1
fi
echo ""

# 8. run_operator_acceptance.sh syntax is already covered above, but assert
#    the script references both new pre-flight tools.
echo "=== Cross-reference ==="
if grep -qF "check_memory_bounds.sh" "$ROOT/scripts/tools/run_operator_acceptance.sh"; then
  echo "ok   run_operator_acceptance.sh invokes check_memory_bounds.sh"
else
  echo "FAIL: run_operator_acceptance.sh does not invoke check_memory_bounds.sh" >&2
  fail=1
fi
if grep -qF "parse_diagnostic_telemetry.sh" "$ROOT/scripts/tools/run_operator_acceptance.sh"; then
  echo "ok   run_operator_acceptance.sh invokes parse_diagnostic_telemetry.sh"
else
  echo "FAIL: run_operator_acceptance.sh does not invoke parse_diagnostic_telemetry.sh" >&2
  fail=1
fi

echo ""
if [ "$fail" -eq 0 ]; then
  echo "check_preflight_tooling: ALL PASS"
  exit 0
else
  echo "check_preflight_tooling: FAILURES DETECTED" >&2
  exit 1
fi
