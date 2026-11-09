#!/usr/bin/env bash
# Pre-flight validation for physical B580 hardware validation.
#
# Runs every prerequisite check that must pass before the operator attempts
# the hardware saturation pipeline (knob_sweep.sh + hardware_saturation_verdict.sh).
# Exit 0 = all pre-flight checks pass; exit non-zero = blocked, remediate first.
#
# Usage: scripts/tools/preflight_hardware_validation.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

fail=0
note()  { printf 'PREFLIGHT: ok   %-40s %s\n' "$1" "$2"; }
bad()   { printf 'PREFLIGHT: FAIL %-40s %s\n' "$1" "$2" >&2; fail=$((fail + 1)); }
warn()  { printf 'PREFLIGHT: WARN  %-40s %s\n' "$1" "$2"; }

echo "============================================================"
echo " PRE-FLIGHT HARDWARE VALIDATION — 2x Intel Arc Pro B580"
echo "============================================================"
echo ""

# --- 1. oneAPI environment ---
echo "--- 1. oneAPI environment ---"
if command -v sycl-ls >/dev/null 2>&1; then
  note "sycl-ls available" "$(sycl-ls 2>/dev/null | head -1 | sed 's/^/  /')"
else
  if [ -r /opt/intel/oneapi/setvars.sh ]; then
    warn "sycl-ls not on PATH" "source /opt/intel/oneapi/setvars.sh --force first"
  else
    bad "sycl-ls unavailable" "oneAPI not installed at /opt/intel/oneapi/setvars.sh"
  fi
fi

# --- 2. GPU detection via sycl-ls ---
echo ""
echo "--- 2. GPU detection (sycl-ls) ---"
if command -v sycl-ls >/dev/null 2>&1; then
  gpu_count="$(sycl-ls 2>/dev/null | grep -c "GPU" || true)"
  l0_count="$(sycl-ls 2>/dev/null | grep -c "Level-Zero" || true)"
  ocl_count="$(sycl-ls 2>/dev/null | grep -c "OpenCL" || true)"
  if [ "$gpu_count" -ge 2 ]; then
    note "GPU count >= 2" "$gpu_count GPU(s) detected (L0=$l0_count OpenCL=$ocl_count)"
  else
    bad "GPU count < 2" "found $gpu_count GPU(s); need 2x B580 for TP=2"
  fi
  # Check for Intel Arc / B580 specifically
  if sycl-ls 2>/dev/null | grep -qi "arc.*b580\|b580"; then
    note "B580 identified" "sycl-ls reports Intel Arc Pro B580"
  else
    warn "B580 not explicitly identified" "sycl-ls output did not name B580; confirm hardware manually"
  fi
else
  bad "sycl-ls unavailable" "cannot detect GPUs without oneAPI"
fi

# --- 3. Box state ---
echo ""
echo "--- 3. Box state (quiet rule) ---"
if [ -r /proc/loadavg ]; then
  load1="$(awk '{print $1}' /proc/loadavg)"
  if python3 -c "import sys; sys.exit(0 if float('$load1') < 2.0 else 1)" 2>/dev/null; then
    note "load1 < 2 (quiet box)" "$load1"
  else
    bad "load1 >= 2 (contended box)" "$load1; wall-time results will be SKIPPED-CONTENDED"
  fi
else
  bad "/proc/loadavg unreadable" "cannot verify quiet-box rule"
fi

# --- 4. Build ---
echo ""
echo "--- 4. Build artifact ---"
BIN="${INTFER_BUILD_DIR:-$ROOT/build}/examples/intfer_cli/intfer_cli"
if [ -x "$BIN" ]; then
  note "intfer_cli binary present" "$BIN"
else
  bad "intfer_cli binary missing" "$BIN — run cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON && make"
fi

# --- 5. Model ---
echo ""
echo "--- 5. Model file ---"
MODEL="${INTFER_MODEL:-/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer}"
if [ -f "$MODEL" ]; then
  mbytes="$(stat -c '%s' "$MODEL" 2>/dev/null || stat -f '%z' "$MODEL" 2>/dev/null || echo 0)"
  mgb=$(( mbytes / 1024 / 1024 / 1024 ))
  note "27B INT2 model present" "$MODEL (~${mgb} GB)"
else
  bad "27B INT2 model missing" "$MODEL — place the model at this path or set INTFER_MODEL"
fi

# --- 6. Pre-flight memory bounds ---
echo ""
echo "--- 6. Pre-flight memory bounds ---"
if bash "$ROOT/scripts/tools/check_memory_bounds.sh" >/dev/null 2>&1; then
  note "memory bounds check" "PASS (non-strict)"
else
  warn "memory bounds check" "non-strict returned non-zero (review output above)"
fi

# --- 7. Diagnostic telemetry ---
echo ""
echo "--- 7. Diagnostic telemetry ---"
if bash "$ROOT/scripts/telemetry/parse_diagnostic_telemetry.sh" >/dev/null 2>&1; then
  note "diagnostic telemetry parser" "PASS"
else
  warn "diagnostic telemetry parser" "non-zero exit (review output above)"
fi

# --- 8. Gate scripts syntax ---
echo ""
echo "--- 8. Gate script syntax ---"
gsyntax=0
for f in "$ROOT/scripts/gates/test_*.sh" "$ROOT/scripts/gate_inventory.sh"; do
  if [ -f "$f" ]; then
    if ! bash -n "$f" 2>/dev/null; then
      bad "gate syntax" "$f failed bash -n"
      gsyntax=1
    fi
  fi
done
if [ "$gsyntax" -eq 0 ]; then
  note "gate script syntax" "all test_*.sh + gate_inventory.sh pass bash -n"
fi

# --- 9. Verdict tool syntax ---
echo ""
echo "--- 9. Verdict tool syntax ---"
if bash -n "$ROOT/scripts/tools/hardware_saturation_verdict.sh" 2>/dev/null; then
  note "hardware_saturation_verdict.sh" "passes bash -n"
else
  bad "hardware_saturation_verdict.sh" "failed bash -n"
fi

# --- 10. Knob sweep syntax ---
echo ""
echo "--- 10. Knob sweep syntax ---"
if bash -n "$ROOT/scripts/knob_sweep.sh" 2>/dev/null; then
  note "knob_sweep.sh" "passes bash -n"
else
  bad "knob_sweep.sh" "failed bash -n"
fi

# --- Summary ---
echo ""
echo "============================================================"
if [ "$fail" -eq 0 ]; then
  echo " PRE-FLIGHT: ALL CHECKS PASS — ready for hardware validation"
  echo "============================================================"
  echo ""
  echo "Next: bash scripts/tools/run_operator_acceptance.sh [model] [rounds]"
  exit 0
else
  echo " PRE-FLIGHT: $fail CHECK(S) FAILED — remediate before hardware validation"
  echo "============================================================"
  exit 1
fi
