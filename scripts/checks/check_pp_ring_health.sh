#!/usr/bin/env bash
# PP ring health check — validates multi-device pipeline parallel ring health
# across B580 stages, monitoring slot utilization, backpressure, and handoff
# latency.
#
# Runs the PP ring health monitor against embedded mock PP telemetry
# directories representing a healthy 2-stage ring. Exits non-zero on degraded
# ring health.
#
# Read-only, no GPU required.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MONITOR="$ROOT/scripts/telemetry/monitor_pp_ring_health.py"
TMPROOT="${TMPDIR:-/tmp}/pp_ring_test_$$"
JSON_OUT="$(mktemp --tmpdir="${TMPDIR:-/tmp}" pp_ring_result.XXXX.json)"
trap 'rm -rf "$TMPROOT" "$JSON_OUT"' EXIT
trap 'rm -rf "$TMPROOT" "$JSON_OUT"; exit 130' INT
trap 'rm -rf "$TMPROOT" "$JSON_OUT"; exit 143' TERM

mkdir -p "$TMPROOT/stage_0" "$TMPROOT/stage_1"

# Stage 0 telemetry
cat > "$TMPROOT/stage_0/system_load.txt" <<'EOF'
PP_STAGE=0
PP_ROLE=pp_stage_0
DEVICE_IDX=0
load average: 0.45, 0.30, 0.25
EOF
cat > "$TMPROOT/stage_0/sycl_devices.txt" <<'EOF'
GPU: Intel Arc Pro B580 [0]
Backend: level_zero
EU: 256
Memory: 12 GB
EOF
cat > "$TMPROOT/stage_0/pp_ring_health.txt" <<'EOF'
slot_utilization = 85.0
backpressure_events = 0
handoff_latency_us = 120.5
ring_stall_detected = false
EOF

# Stage 1 telemetry
cat > "$TMPROOT/stage_1/system_load.txt" <<'EOF'
PP_STAGE=1
PP_ROLE=pp_stage_1
DEVICE_IDX=1
load average: 0.52, 0.38, 0.31
EOF
cat > "$TMPROOT/stage_1/sycl_devices.txt" <<'EOF'
GPU: Intel Arc Pro B580 [1]
Backend: level_zero
EU: 256
Memory: 12 GB
EOF
cat > "$TMPROOT/stage_1/pp_ring_health.txt" <<'EOF'
slot_utilization = 82.0
backpressure_events = 0
handoff_latency_us = 145.2
ring_stall_detected = false
EOF

echo "=== PP Ring Health Check ==="
python3 "$MONITOR" "$TMPROOT" --json "$JSON_OUT"
rc=$?

if [ "$rc" -eq 0 ]; then
  echo "ok   PP Ring Health PASSED"
else
  echo "FAIL PP Ring Health FAILED (rc=$rc)"
fi

exit "$rc"
