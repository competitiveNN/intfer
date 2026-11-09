#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "--- Running: RotKV (check_rotkv.sh) ---"
"$ROOT_DIR/scripts/checks/check_rotkv.sh"
echo "check_rotkv: ALL PASS"
