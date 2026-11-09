#!/usr/bin/env bash
suppress_deprecation() {
    # dummy helper
    true
}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Testing continuous benchmark harness and performance regression checker..."

python3 "$ROOT_DIR/scripts/telemetry/run_benchmark_harness.py" --output "$ROOT_DIR/reports/curr_bench.json"
python3 "$ROOT_DIR/scripts/telemetry/run_benchmark_harness.py" --output "$ROOT_DIR/reports/base_bench.json"

python3 "$ROOT_DIR/scripts/telemetry/check_performance_regression.py" --current "$ROOT_DIR/reports/curr_bench.json" --baseline "$ROOT_DIR/reports/base_bench.json" --max-regression-pct 5.0

echo "ok   Benchmark harness and regression checker passed cleanly"
rm -f "$ROOT_DIR/reports/curr_bench.json" "$ROOT_DIR/reports/base_bench.json"
echo "SUCCESS: Benchmark harness verification passed."
