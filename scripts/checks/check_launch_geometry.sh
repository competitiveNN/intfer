#!/usr/bin/env bash
# Launch geometry regression check — validates that launch-geometry knob
# changes (INTFER_DECODE1_WG, INTFER_LA_CONV_PREP_WG, INTFER_XMX_WG) do not
# regress load-insensitive nk/nw/nr counters beyond acceptable thresholds.
#
# Runs the Python regression checker against embedded mock profile logs
# representing a baseline and an optimized run. Exits non-zero on regression.
#
# Read-only, no GPU required.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECKER="$ROOT/scripts/tools/check_launch_geometry_regression.py"
TMPDIR="${TMPDIR:-/tmp}"

BASELINE_LOG="$(mktemp --tmpdir="$TMPDIR" lg_baseline.XXXX.log)"
CURRENT_LOG="$(mktemp --tmpdir="$TMPDIR" lg_current.XXXX.log)"
JSON_OUT="$(mktemp --tmpdir="$TMPDIR" lg_result.XXXX.json)"
trap 'rm -f "$BASELINE_LOG" "$CURRENT_LOG" "$JSON_OUT"' EXIT
trap 'rm -f "$BASELINE_LOG" "$CURRENT_LOG" "$JSON_OUT"; exit 130' INT
trap 'rm -f "$BASELINE_LOG" "$CURRENT_LOG" "$JSON_OUT"; exit 143' TERM

# Baseline: unoptimized launch geometry (default WG=16)
cat > "$BASELINE_LOG" <<'EOF'
[GPU profile @decode] kernel=253.0ms submit=93.0ms waitblock=128.0ms nk=977 nw=977 nr=252 usm_write=0.0ms readback=0.0ms
[xmx-attrib] matrix_engines=active
GPU device: Intel Arc Pro B580 [0]
EOF

# Current: optimized launch geometry (WG=64, 10-30% counter reduction target)
cat > "$CURRENT_LOG" <<'EOF'
[GPU profile @decode] kernel=228.0ms submit=84.0ms waitblock=115.0ms nk=879 nw=879 nr=227 usm_write=0.0ms readback=0.0ms
[xmx-attrib] matrix_engines=active
GPU device: Intel Arc Pro B580 [0]
EOF

echo "=== Launch Geometry Regression Check ==="
python3 "$CHECKER" --current "$CURRENT_LOG" --baseline "$BASELINE_LOG" --json "$JSON_OUT"
rc=$?

if [ "$rc" -eq 0 ]; then
  echo "ok   Launch Geometry Regression PASSED"
else
  echo "FAIL Launch Geometry Regression FAILED (rc=$rc)"
fi

exit "$rc"
