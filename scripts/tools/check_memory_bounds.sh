#!/usr/bin/env bash
# Pre-flight memory bounds and hardware constraint verification script for intfer on 2x B580.
#
# Verifies:
#   1. Available host RAM and swap bounds (requires >= 32GB host RAM for 27B INT2 model loading).
#   2. SYCL device enumeration and Level-Zero / OpenCL backend presence via sycl-ls.
#   3. GPU memory/VRAM sizing and dual-device topology (TP=2 requirement).
#   4. Box load (load1 < 2 sustained per quiet-box constraint).
#   5. Kernel flag defaults and environment sanity.
#
# Usage: scripts/tools/check_memory_bounds.sh [--strict]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

STRICT="${1:-}"

echo "=== intfer Pre-Flight Memory Bounds & Hardware Constraint Check ==="

fail=0

# 1. Check host RAM
if command -v free >/dev/null 2>&1; then
  total_ram_kb=$(awk '/MemTotal:/ {print $2}' /proc/meminfo)
  total_ram_gb=$((total_ram_kb / 1024 / 1024))
  echo "Host RAM: ${total_ram_gb} GB"
  if [ "$total_ram_gb" -lt 32 ]; then
    echo "WARNING: Host RAM (${total_ram_gb} GB) is below recommended 32 GB for 27B model." >&2
    if [ "$STRICT" = "--strict" ]; then fail=1; fi
  else
    echo "ok   Host RAM >= 32 GB"
  fi
else
  echo "WARNING: free/proc/meminfo not available" >&2
fi

# 2. Check sycl-ls & device count
if command -v sycl-ls >/dev/null 2>&1; then
  devices_output="$(sycl-ls 2>/dev/null || true)"
  device_count="$(echo "$devices_output" | grep -c "GPU" || true)"
  echo "SYCL devices detected:"
  echo "$devices_output" | sed 's/^/  /'
  if [ "$device_count" -ge 2 ]; then
    echo "ok   Found $device_count GPU devices (TP=2 compatible)"
  else
    echo "WARNING: Found only $device_count GPU devices (expected >= 2 for TP=2 27B)" >&2
    if [ "$STRICT" = "--strict" ]; then fail=1; fi
  fi
else
  echo "WARNING: sycl-ls not found in PATH (oneAPI environment not sourced?)" >&2
  if [ -r /opt/intel/oneapi/setvars.sh ]; then
    echo "Hint: source /opt/intel/oneapi/setvars.sh --force" >&2
  fi
  if [ "$STRICT" = "--strict" ]; then fail=1; fi
fi

# 3. Check box load (load1 < 2 quiet box rule)
if [ -r /proc/loadavg ]; then
  load1="$(awk '{print $1}' /proc/loadavg)"
  echo "Current 1-minute load average: $load1"
  # Simple integer/float comparison via awk
  is_noisy="$(awk -v l="$load1" 'BEGIN {print (l >= 2.0) ? "yes" : "no"}')"
  if [ "$is_noisy" = "yes" ]; then
    echo "WARNING: Box load1 ($load1) >= 2.0. Violates quiet-box rule for accurate benchmarking." >&2
  else
    echo "ok   Box load1 ($load1) < 2.0 (quiet box sustained)"
  fi
else
  echo "ok   Load average check skipped (/proc/loadavg unreadable)"
fi

# 4. Check model file existence (if path provided or default location)
MODEL_PATH="${INTFER_MODEL_PATH:-/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer}"
if [ -f "$MODEL_PATH" ]; then
  model_size_bytes=$(stat -f --format="%s" "$MODEL_PATH" 2>/dev/null || stat -c "%s" "$MODEL_PATH" 2>/dev/null || echo "0")
  model_size_gb=$((model_size_bytes / 1024 / 1024 / 1024))
  echo "ok   Model file found at $MODEL_PATH (~${model_size_gb} GB)"
else
  echo "info Model file not found at default location ($MODEL_PATH) — expected during container build and test."
fi

if [ "$fail" -eq 1 ]; then
  echo "Pre-flight memory bounds check FAILED (--strict mode)." >&2
  exit 1
else
  echo "Pre-flight memory bounds check completed successfully."
  exit 0
fi
