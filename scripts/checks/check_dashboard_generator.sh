#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Testing HTML telemetry dashboard generator..."

python3 "$ROOT_DIR/scripts/telemetry/generate_dashboard.py" --metrics "$ROOT_DIR/scripts/telemetry/baselines/baseline_test.json" --output "$ROOT_DIR/reports/test_dashboard.html"

if [ -f "$ROOT_DIR/reports/test_dashboard.html" ]; then
    echo "ok   HTML dashboard file created successfully"
    grep -q "intfer Pipeline-Parallel Telemetry Dashboard" "$ROOT_DIR/reports/test_dashboard.html"
    echo "ok   HTML dashboard content valid"
    rm -f "$ROOT_DIR/reports/test_dashboard.html"
    echo "SUCCESS: Dashboard generator check passed."
else
    echo "FAIL: HTML dashboard file not found."
    exit 1
fi
