#!/usr/bin/env bash
# Telemetry collection helper for intfer operator handoff on physical target hardware.
# Collects box load, memory utilization, SYCL device query info (sycl-ls), and GPU state.
set -o pipefail
OUT_DIR="${1:-telemetry_output}"
mkdir -p "$OUT_DIR"

echo "=== 1. System Load & Uptime ===" > "$OUT_DIR/system_load.txt"
uptime >> "$OUT_DIR/system_load.txt"
free -m >> "$OUT_DIR/system_load.txt"
lscpu >> "$OUT_DIR/system_load.txt"

echo "=== 2. SYCL Device Enumeration ===" > "$OUT_DIR/sycl_devices.txt"
if command -v sycl-ls >/dev/null 2>&1; then
  sycl-ls >> "$OUT_DIR/sycl_devices.txt"
elif [ -r /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
  sycl-ls >> "$OUT_DIR/sycl_devices.txt" 2>&1 || echo "sycl-ls failed" >> "$OUT_DIR/sycl_devices.txt"
else
  echo "sycl-ls unavailable and setvars.sh not found" >> "$OUT_DIR/sycl_devices.txt"
fi

echo "=== 3. GPU Topology / lspci ===" > "$OUT_DIR/gpu_topology.txt"
lspci | grep -iE 'vga|display|intel' >> "$OUT_DIR/gpu_topology.txt" 2>&1 || echo "lspci unavailable" >> "$OUT_DIR/gpu_topology.txt"

echo "Telemetry collected in $OUT_DIR"
