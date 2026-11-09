#!/usr/bin/env bash
# Automated telemetry metrics analyzer for intfer operator handoff.
#
# Extracts quantitative hardware metrics from telemetry dumps produced by
# collect_box_telemetry.sh and emits structured JSON suitable for trending,
# hardware saturation monitoring, and cross-run comparison.
#
# Metrics extracted:
#   - sycl_devices.txt: GPU count, per-device backend/type/EU/memory, backend distribution
#   - system_load.txt: 1-minute load average, total/available memory
#   - gpu_topology.txt: PCIe device presence
#
# Usage: scripts/telemetry/analyze_telemetry_metrics.sh [telemetry_dir]
#   telemetry_dir  Directory containing sycl_devices.txt, system_load.txt, gpu_topology.txt
#                  (default: telemetry_output)
#
# Read-only, no GPU required, no build required.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TELEM_DIR="${1:-telemetry_output}"

SYCL_DEVICES="$TELEM_DIR/sycl_devices.txt"
SYSTEM_LOAD="$TELEM_DIR/system_load.txt"
GPU_TOPOLOGY="$TELEM_DIR/gpu_topology.txt"

# --- helpers ---
json_escape() { # $1 = string to escape for JSON
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

# Detect environment class
has_sycl_ls=false
if command -v sycl-ls >/dev/null 2>&1; then
  has_sycl_ls=true
fi

is_container=true
if [ -f /.dockerenv ] || [ -f /.containerenv ] || [ -f /run/.containerenv ]; then
  is_container=true
elif [ "$has_sycl_ls" = true ]; then
  is_container=false
fi

# --- parse sycl_devices.txt ---
gpu_count=0
level_zero_count=0
opencl_count=0
gpus_json="["
first_gpu=true

if [ -r "$SYCL_DEVICES" ]; then
  # Split into device blocks. Each device block starts with a line like:
  #   [backend:type:index] Name
  # followed by indented detail lines.
  current_backend=""
  current_type=""
  current_index=""
  current_name=""
  current_eu=""
  current_mem=""

  flush_device() {
    # Only emit a device entry if we have a GPU
    if [ "$current_type" = "gpu" ] || grep -qi "B580\|Arc" <<< "$current_name"; then
      gpu_count=$((gpu_count + 1))
      if [ "$current_backend" = "level_zero" ]; then
        level_zero_count=$((level_zero_count + 1))
      elif [ "$current_backend" = "opencl" ]; then
        opencl_count=$((opencl_count + 1))
      fi

      if [ "$first_gpu" = true ]; then
        first_gpu=false
      else
        gpus_json+=","
      fi
      gpus_json+="{\"index\":$(json_escape "$current_index"),\"backend\":\"$(json_escape "$current_backend")\",\"type\":\"$(json_escape "$current_type")\",\"name\":\"$(json_escape "$current_name")\","
      gpus_json+="\"eu_count\":$(json_escape "$current_eu"),\"memory_mb\":$(json_escape "$current_mem")}"
    fi
    # Reset
    current_backend=""
    current_type=""
    current_index=""
    current_name=""
    current_eu=""
    current_mem=""
  }

  while IFS= read -r line || [ -n "$line" ]; do
    # Detect device header line: [backend:type:index] Name
    if grep -qE '^\[[a-z_]+:[a-z]+:[0-9]+\]' <<< "$line"; then
      flush_device
      header="$(echo "$line" | sed 's/^\[//; s/\].*//')"
      current_backend="$(echo "$header" | cut -d: -f1)"
      current_type="$(echo "$header" | cut -d: -f2)"
      current_index="$(echo "$header" | cut -d: -f3)"
      current_name="$(echo "$line" | sed 's/^\[[^]]*\] *//')"
    elif grep -qiE 'EU count' <<< "$line"; then
      current_eu="$(echo "$line" | grep -oE '[0-9]+' | head -1)"
    elif grep -qiE 'Memory' <<< "$line"; then
      current_mem="$(echo "$line" | grep -oE '[0-9]+' | head -1)"
    fi
  done < "$SYCL_DEVICES"
  flush_device
fi
gpus_json+="]"

# --- parse system_load.txt ---
load1=""
mem_total_mb=""
mem_available_mb=""

if [ -r "$SYSTEM_LOAD" ]; then
  load1="$(awk '/load average:/ {gsub(/.*load average: /, ""); gsub(/,.*/, ""); print; exit}' "$SYSTEM_LOAD" 2>/dev/null || true)"
  # fall back to /proc/loadavg if uptime format differs
  if [ -z "$load1" ] && [ -r /proc/loadavg ]; then
    load1="$(awk '{print $1}' /proc/loadavg)"
  fi
  mem_total_mb="$(awk '/MemTotal:/ {print $2}' "$SYSTEM_LOAD" 2>/dev/null || true)"
  mem_available_mb="$(awk '/MemAvailable:/ {print $2}' "$SYSTEM_LOAD" 2>/dev/null || true)"
fi

# --- parse gpu_topology.txt ---
pci_gpu_count=0
if [ -r "$GPU_TOPOLOGY" ]; then
  pci_gpu_count="$(grep -ciE 'vga|display|intel' "$GPU_TOPOLOGY" 2>/dev/null || echo 0)"
fi

# --- timestamp ---
ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# --- emit JSON ---
cat <<EOF
{
  "timestamp": "$ts",
  "environment": {
    "container": $is_container,
    "has_sycl_ls": $has_sycl_ls
  },
  "sycl": {
    "gpu_count": $gpu_count,
    "backends": {
      "level_zero": $level_zero_count,
      "opencl": $opencl_count
    },
    "gpus": $gpus_json
  },
  "pci": {
    "gpu_device_count": $pci_gpu_count
  },
  "system": {
    "load1": "$(json_escape "$load1")",
    "mem_total_mb": "$(json_escape "$mem_total_mb")",
    "mem_available_mb": "$(json_escape "$mem_available_mb")"
  }
}
EOF
