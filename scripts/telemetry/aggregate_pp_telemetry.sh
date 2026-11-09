#!/usr/bin/env bash
# Multi-device pipeline parallel telemetry aggregator.
#
# Correlates per-stage telemetry directories produced by collect_pp_telemetry.sh
# into a single structured JSON report suitable for PP stage handoff analysis,
# inter-device timing comparison, and hardware saturation monitoring.
#
# Metrics extracted per stage:
#   - GPU count, backend distribution, device names
#   - Box load average
#   - PP stage assignment and role
#
# Usage: scripts/telemetry/aggregate_pp_telemetry.sh <pp_telemetry_root>
#   pp_telemetry_root  Root directory containing stage_*/ subdirectories
#
# Read-only, no GPU required.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PP_ROOT="${1:-pp_telemetry_output}"

# --- helpers ---
json_escape() { # $1 = string to escape for JSON
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

json_str() { # $1 = string value
  printf '"%s"' "$(json_escape "$1")"
}

json_num() { # $1 = numeric value
  printf '%s' "$1"
}

# --- discover stages ---
STAGES_JSON="["
first_stage=true
stage_count=0

if [ -d "$PP_ROOT" ]; then
  for stage_dir in "$PP_ROOT"/stage_*/; do
    [ -d "$stage_dir" ] || continue
    stage_count=$((stage_count + 1))

    stage_name="$(basename "$stage_dir")"
    stage_idx="${stage_name#stage_}"

    # Read PP metadata from system_load.txt
    pp_stage=""
    pp_role=""
    device_idx=""
    load1=""
    if [ -r "$stage_dir/system_load.txt" ]; then
      pp_stage="$(grep -E '^PP_STAGE=' "$stage_dir/system_load.txt" | cut -d= -f2 || true)"
      pp_role="$(grep -E '^PP_ROLE=' "$stage_dir/system_load.txt" | cut -d= -f2 || true)"
      device_idx="$(grep -E '^DEVICE_IDX=' "$stage_dir/system_load.txt" | cut -d= -f2 || true)"
      load1="$(awk '/load average:/ {gsub(/.*load average: /, ""); gsub(/,.*/, ""); print; exit}' "$stage_dir/system_load.txt" 2>/dev/null || true)"
    fi

    # Parse sycl_devices.txt for GPU/backends
    gpu_count=0
    level_zero_count=0
    opencl_count=0
    gpus_json="["
    first_gpu=true

    if [ -r "$stage_dir/sycl_devices.txt" ]; then
      current_backend=""
      current_type=""
      current_index=""
      current_name=""
      current_eu=""
      current_mem=""

      flush_device() {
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
        current_backend=""; current_type=""; current_index=""; current_name=""
        current_eu=""; current_mem=""
      }

      while IFS= read -r line || [ -n "$line" ]; do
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
      done < "$stage_dir/sycl_devices.txt"
      flush_device
    fi
    gpus_json+="]"

    if [ "$first_stage" = true ]; then
      first_stage=false
    else
      STAGES_JSON+=","
    fi
STAGES_JSON+="{\"stage\":$(json_num "$stage_idx"),\"role\":$(json_str "$pp_role"),\"device_idx\":$(json_num "$device_idx"),"
STAGES_JSON+="\"gpu_count\":$(json_num "$gpu_count"),\"backends\":{\"level_zero\":$(json_num "$level_zero_count"),\"opencl\":$(json_num "$opencl_count")},"
STAGES_JSON+="\"load1\":$(json_str "$load1"),\"gpus\":$gpus_json}"
  done
fi
STAGES_JSON+="]"

# --- timestamp ---
ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# --- emit JSON ---
# Write stages JSON to a temp file to avoid nested-quote parsing issues
# in shellcheck when expanding a variable that contains JSON quotes.
stages_tmp="/tmp/intfer_pp_stages_$$.txt"
printf '%s\n' "$STAGES_JSON" > "$stages_tmp"

{
  printf '{\n'
  printf '  "timestamp": %s,\n' "$(json_str "$ts")"
  printf '  "pp_root": %s,\n' "$(json_str "$PP_ROOT")"
  printf '  "stage_count": %s,\n' "$stage_count"
  printf '  "stages": '
  cat "$stages_tmp"
  printf '}\n'
}
rm -f "$stages_tmp"
