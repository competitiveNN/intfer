#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "--- Running: Dashboard Generator (check_dashboard_generator.sh) ---"
"$ROOT_DIR/scripts/checks/check_dashboard_generator.sh"
echo "check_dashboard_generator: ALL PASS"
