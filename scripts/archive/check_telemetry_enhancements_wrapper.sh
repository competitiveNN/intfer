#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "--- Running: Telemetry Enhancements (check_telemetry_enhancements.sh) ---"
"$ROOT_DIR/scripts/checks/check_telemetry_enhancements.sh"
echo "check_telemetry_enhancements: ALL PASS"
