#!/usr/bin/env bash
# Cross-environment assertion check for pre-flight operator tooling.
#
# Validates that pre-flight tooling behaves consistently across container
# (no B580, no SYCL, no Level Zero) and hardware (2x B580) environments.
# The contract: non-strict mode must never fail due to missing hardware;
# strict mode must fail when required hardware tooling is absent.
#
# Read-only, no GPU, no build, no model.
#
# Usage: scripts/checks/check_cross_environment.sh [--assert-container|--assert-hardware]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODE="${1:-auto}"  # auto | container | hardware
fail=0

check() { # $1 = description $2 = exit-code-want $3 = actual
  if [ "$2" = "$3" ]; then
    echo "ok   $1 (rc=$3)"
  else
    echo "FAIL: $1 -- want rc=$2, got rc=$3" >&2
    fail=1
  fi
}

# Detect environment class
has_sycl_ls=false
if command -v sycl-ls >/dev/null 2>&1; then
  has_sycl_ls=true
fi

has_gpu=false
if [ "$has_sycl_ls" = true ]; then
  n_gpu="$(sycl-ls 2>/dev/null | grep -c "GPU" || true)"
  if [ "$n_gpu" -ge 1 ]; then
    has_gpu=true
  fi
fi

if [ "$MODE" = "auto" ]; then
  if [ "$has_gpu" = true ]; then
    MODE="hardware"
  else
    MODE="container"
  fi
fi

echo "=== Cross-Environment Assertion Check ==="
echo "Environment class: $MODE"
echo "sycl-ls available: $has_sycl_ls"
echo "GPU detected: $has_gpu"
echo ""

# --- Contract 1: Non-strict memory bounds never fails due to missing hardware ---
echo "--- Contract 1: Non-strict degrades gracefully ---"
"$ROOT/scripts/tools/check_memory_bounds.sh" >/dev/null 2>&1
rc=$?
check "check_memory_bounds.sh non-strict never fails" 0 "$rc"

# --- Contract 2: Strict mode fails without sycl-ls (container) ---
if [ "$MODE" = "container" ]; then
  echo "--- Contract 2: Strict mode fails without sycl-ls ---"
  "$ROOT/scripts/tools/check_memory_bounds.sh" --strict >/dev/null 2>&1
  rc=$?
  check "check_memory_bounds.sh --strict fails without sycl-ls" 1 "$rc"
else
  echo "--- Contract 2: Strict mode hardware check (skipped on hardware env) ---"
  echo "ok   Hardware environment detected; strict-mode-fails-without-sycl-ls N/A"
fi

# --- Contract 3: Diagnostic telemetry parser handles missing input ---
echo "--- Contract 3: Diagnostic telemetry graceful degrade ---"
"$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" /nonexistent/file.log >/dev/null 2>&1
rc=$?
check "parse_diagnostic_telemetry.sh handles nonexistent file" 0 "$rc"

"$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" >/dev/null 2>&1
rc=$?
check "parse_diagnostic_telemetry.sh handles no input" 0 "$rc"

# --- Contract 4: Diagnostic telemetry extracts metrics from mock hardware input ---
echo "--- Contract 4: Diagnostic telemetry extracts hardware metrics ---"
MOCK_TELEM="$(mktemp)"
cat >"$MOCK_TELEM" <<'EOF'
[level_zero:gpu:0] Intel(R) Arc(TM) Pro B580
  EU count: 160
  Memory: 16384 MB
[opencl:gpu:1] Intel(R) Arc(TM) Pro B580
  EU count: 160
  Memory: 16384 MB
EOF
mock_out="$("$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" "$MOCK_TELEM" 2>&1)"
rc=$?
check "parse_diagnostic_telemetry.sh exits 0 with mock hardware input" 0 "$rc"

if echo "$mock_out" | grep -q "Detected GPU Hardware Backends"; then
  echo "ok   Mock input: GPU backends detected"
else
  echo "FAIL: Mock input: GPU backends not detected" >&2
  fail=1
fi
if echo "$mock_out" | grep -q "Level-Zero active"; then
  echo "ok   Mock input: Level-Zero backend detected"
else
  echo "FAIL: Mock input: Level-Zero backend not detected" >&2
  fail=1
fi
if echo "$mock_out" | grep -q "Execution Unit telemetry extracted"; then
  echo "ok   Mock input: EU telemetry extracted"
else
  echo "FAIL: Mock input: EU telemetry not extracted" >&2
  fail=1
fi
rm -f "$MOCK_TELEM"

# --- Contract 4b: Diagnostic telemetry edge-case fixtures ---
echo "--- Contract 4b: Diagnostic telemetry edge-case fixtures ---"
FIXTURE_DIR="$ROOT/scripts/telemetry/fixtures"

declare -A FIXTURE_EXPECTATIONS=(
  ["dual_gpu_level_zero_opencl.txt"]="Detected GPU Hardware Backends|Level-Zero active|Execution Unit telemetry extracted"
  ["single_gpu_level_zero.txt"]="Detected GPU Hardware Backends|Level-Zero active|Execution Unit telemetry extracted"
  ["dual_gpu_opencl_only.txt"]="Detected GPU Hardware Backends|OpenCL active|Execution Unit telemetry extracted"
  ["malformed.txt"]="No GPU hardware identifiers found|Backend: Unspecified or host fallback|Execution Unit telemetry metric absent"
  ["empty.txt"]="No GPU hardware identifiers found|Backend: Unspecified or host fallback|Execution Unit telemetry metric absent"
  ["mixed_backends.txt"]="Detected GPU Hardware Backends|Level-Zero active|OpenCL active|Execution Unit telemetry extracted"
  ["cpu_only.txt"]="No GPU hardware identifiers found|Level-Zero active|OpenCL active|Execution Unit telemetry metric absent"
)

for fixture in "${!FIXTURE_EXPECTATIONS[@]}"; do
  fix_path="$FIXTURE_DIR/$fixture"
  fix_out="$("$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" "$fix_path" 2>&1)"
  fix_rc=$?
  check "Fixture $fixture: exits 0" 0 "$fix_rc"

  IFS='|' read -ra expectations <<< "${FIXTURE_EXPECTATIONS[$fixture]}"
  for expectation in "${expectations[@]}"; do
    if echo "$fix_out" | grep -qF "$expectation"; then
      echo "ok   Fixture $fixture: '$expectation'"
    else
      echo "FAIL: Fixture $fixture: expected '$expectation' not found in output" >&2
      fail=1
    fi
  done
done

# --- Contract 5: Exit code contract is consistent across environments ---
echo "--- Contract 5: Exit code consistency ---"
# All three tooling scripts must be syntactically valid
for s in \
  "$ROOT/scripts/tools/check_memory_bounds.sh" \
  "$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" \
  "$ROOT/scripts/tools/run_operator_acceptance.sh" \
  "$ROOT/scripts/checks/check_preflight_tooling.sh"; do
  name="$(basename "$s")"
  if bash -n "$s" >/dev/null 2>&1; then
    echo "ok   $name syntax valid"
  else
    echo "FAIL: $name has syntax error" >&2
    fail=1
  fi
done

# --- Contract 6: Environment-specific assertions ---
if [ "$MODE" = "container" ]; then
  echo "--- Container-specific assertions ---"
  # In container, no GPU hardware identifiers should be found by parser
  container_out="$("$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" 2>&1)"
  if echo "$container_out" | grep -q "No GPU hardware identifiers found"; then
    echo "ok   Container: no GPU identifiers (expected)"
  else
    echo "FAIL: Container: unexpected GPU identifiers detected" >&2
    fail=1
  fi
  # Box load check should still work
  if [ -r /proc/loadavg ]; then
    echo "ok   Container: /proc/loadavg readable"
  else
    echo "FAIL: Container: /proc/loadavg unreadable" >&2
    fail=1
  fi
else
  echo "--- Hardware-specific assertions ---"
  # On hardware, sycl-ls should detect GPUs
  if [ "$has_gpu" = true ]; then
    echo "ok   Hardware: $n_gpu GPU(s) detected via sycl-ls"
  else
    echo "FAIL: Hardware mode but no GPUs detected via sycl-ls" >&2
    fail=1
  fi
fi

echo ""
if [ "$fail" -eq 0 ]; then
  echo "check_cross_environment: ALL PASS ($MODE environment)"
  exit 0
else
  echo "check_cross_environment: FAILURES DETECTED ($MODE environment)" >&2
  exit 1
fi
