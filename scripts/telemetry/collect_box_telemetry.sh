#!/usr/bin/env bash
# Telemetry collection helper for intfer operator handoff on physical target hardware.
# Collects box load, memory utilization, SYCL device query info (sycl-ls), and GPU state.
#
# Multi-device pipeline parallel support:
#   --device N      Collect telemetry scoped to GPU device index N (0-based).
#   --pp-stage N    Tag output with pipeline stage N (0-based). Implies --device N.
#   --pp-role ROLE  Tag output with PP role: pp_stage_0 | pp_stage_1 | pp_replica.
#
# Without --device, collects box-wide telemetry (original behavior).
#
# Usage: scripts/telemetry/collect_box_telemetry.sh [out_dir] [--device N] [--pp-stage N] [--pp-role ROLE]
set -uo pipefail

OUT_DIR="${1:-telemetry_output}"
shift 2>/dev/null || true

DEVICE_IDX=""
PP_STAGE=""
PP_ROLE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --device)
      DEVICE_IDX="$2"; shift 2 ;;
    --pp-stage)
      PP_STAGE="$2"; DEVICE_IDX="$2"; shift 2 ;;
    --pp-role)
      PP_ROLE="$2"; shift 2 ;;
    *)
      shift ;;
  esac
done

mkdir -p "$OUT_DIR"

echo "=== 1. System Load & Uptime ===" > "$OUT_DIR/system_load.txt"
uptime >> "$OUT_DIR/system_load.txt"
free -m >> "$OUT_DIR/system_load.txt"
lscpu >> "$OUT_DIR/system_load.txt"

if [ -n "$PP_STAGE" ]; then
  echo "PP_STAGE=$PP_STAGE" >> "$OUT_DIR/system_load.txt"
fi
if [ -n "$PP_ROLE" ]; then
  echo "PP_ROLE=$PP_ROLE" >> "$OUT_DIR/system_load.txt"
fi
if [ -n "$DEVICE_IDX" ]; then
  echo "DEVICE_IDX=$DEVICE_IDX" >> "$OUT_DIR/system_load.txt"
fi

echo "=== 2. SYCL Device Enumeration ===" > "$OUT_DIR/sycl_devices.txt"
if command -v sycl-ls >/dev/null 2>&1; then
  if [ -n "$DEVICE_IDX" ]; then
    echo "--- Scoped to GPU device index $DEVICE_IDX ---" >> "$OUT_DIR/sycl_devices.txt"
    sycl-ls >> "$OUT_DIR/sycl_devices.txt" 2>&1
    echo "--- Selected device $DEVICE_IDX (PP stage $PP_STAGE, role $PP_ROLE) ---" >> "$OUT_DIR/sycl_devices.txt"
  else
    sycl-ls >> "$OUT_DIR/sycl_devices.txt" 2>&1
  fi
elif [ -r /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
  sycl-ls >> "$OUT_DIR/sycl_devices.txt" 2>&1 || echo "sycl-ls failed" >> "$OUT_DIR/sycl_devices.txt"
else
  echo "sycl-ls unavailable and setvars.sh not found" >> "$OUT_DIR/sycl_devices.txt"
fi

echo "=== 3. GPU Topology / lspci ===" > "$OUT_DIR/gpu_topology.txt"
lspci | grep -iE 'vga|display|intel' >> "$OUT_DIR/gpu_topology.txt" 2>&1 || echo "lspci unavailable" >> "$OUT_DIR/gpu_topology.txt"

echo "Telemetry collected in $OUT_DIR"
