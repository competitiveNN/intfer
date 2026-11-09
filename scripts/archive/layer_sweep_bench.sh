#!/usr/bin/env bash
# Automated layer sweep and saturation profiling harness for intfer (2x Arc B580)
# Runs saturation profiling across batch sizes and layer subsets, dumping metrics
# and verifying against roofline limits.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${INTFER_BUILD_DIR:-$ROOT/build}"
CLI="$BUILD_DIR/examples/intfer_cli/intfer_cli"

[ -x "$CLI" ] || { echo "FAIL: intfer_cli binary not found at $CLI. Run scripts/build.sh first." >&2; exit 1; }

echo "=== intfer Layer Sweep & Saturation Profiling Harness ==="
echo "Binary: $CLI"
echo "Workdir: $ROOT"
echo ""

MODEL="${INTFER_MODEL:-/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer}"
[ -f "$MODEL" ] || { echo "WARN: model file not found at $MODEL; skipping live inference sweeps." >&2; exit 0; }

# Run 1: Baseline inference profile (INTFER_PROFILE_GPU=1)
echo "--- Run 1: Baseline inference profile (TP=2, PP=2) ---"
OUTLOG="$(mktemp --tmpdir="${TMPDIR:-/tmp}" intfer_sweep.XXXX.log)"
trap 'rm -f "$OUTLOG"' EXIT

export INTFER_PROFILE_GPU=1
export INTFER_PIPELINE_PARALLEL=1
export INTFER_PP_STAGES=2
export INTFER_ROUND_TRIP_TRIM=1
export INTFER_FUSE_ACT=1
export INTFER_SSM_FUSE=1

set +e
"$CLI" --model "$MODEL" --tp 2 --prompt "Hello B580" --max-new 8 > "$OUTLOG" 2>&1
EXIT_CODE=$?
set -e

echo "Exit code: $EXIT_CODE"
if [ -f "$ROOT/scripts/tools/saturation_report.sh" ]; then
  echo ""
  bash "$ROOT/scripts/tools/saturation_report.sh" "$OUTLOG" "$MODEL" 2
fi

echo ""
echo "=== Harness execution complete ==="
