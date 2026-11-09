#!/usr/bin/env bash
# Multi-device pipeline parallel telemetry collection orchestrator.
#
# Runs collect_box_telemetry.sh once per PP stage device, producing per-stage
# telemetry directories that can be correlated by aggregate_pp_telemetry.sh.
#
# For a 2-stage PP on 2x B580:
#   Stage 0 -> device 0, Stage 1 -> device 1
#
# Usage: scripts/telemetry/collect_pp_telemetry.sh <out_dir> <num_stages>
#   out_dir      Root output directory (default: pp_telemetry_output)
#   num_stages   Number of pipeline stages (default: 2)
#
# Read-only, no GPU required.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

OUT_DIR="${1:-pp_telemetry_output}"
NUM_STAGES="${2:-2}"
COLLECT="$ROOT/scripts/telemetry/collect_box_telemetry.sh"

mkdir -p "$OUT_DIR"

echo "=== Multi-Device PP Telemetry Collection ==="
echo "out_dir: $OUT_DIR"
echo "num_stages: $NUM_STAGES"
echo ""

for ((stage=0; stage<NUM_STAGES; stage++)); do
  stage_dir="$OUT_DIR/stage_$stage"
  echo "--- Collecting PP stage $stage (device $stage) ---"
  "$COLLECT" "$stage_dir" --pp-stage "$stage" --pp-role "pp_stage_$stage" >/dev/null 2>&1
  stage_rc=$?
  if [ "$stage_rc" -eq 0 ]; then
    echo "ok   Stage $stage telemetry collected in $stage_dir"
  else
    echo "WARN: Stage $stage collection returned rc=$stage_rc"
  fi
done

echo ""
echo "PP telemetry collection complete. Output root: $OUT_DIR"
