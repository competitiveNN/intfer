#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Running telemetry enhancement test suite..."

python3 "$ROOT_DIR/scripts/telemetry/telemetry_db.py" --db "$ROOT_DIR/scripts/telemetry/test_telemetry.db" init
python3 "$ROOT_DIR/scripts/telemetry/telemetry_db.py" --db "$ROOT_DIR/scripts/telemetry/test_telemetry.db" store --metrics "$ROOT_DIR/scripts/telemetry/baselines/baseline_test.json"
python3 "$ROOT_DIR/scripts/telemetry/telemetry_db.py" --db "$ROOT_DIR/scripts/telemetry/test_telemetry.db" summary

python3 "$ROOT_DIR/scripts/telemetry/score_roofline.py" --metrics "$ROOT_DIR/scripts/telemetry/baselines/baseline_test.json" --min-efficiency 0.0

"$ROOT_DIR/scripts/telemetry/collect_thermal_power.sh"

rm -f "$ROOT_DIR/scripts/telemetry/test_telemetry.db"
echo "SUCCESS: Telemetry enhancements test suite passed cleanly."
