#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Testing rotkv Hadamard rotation kernel..."

python3 "$ROOT_DIR/scripts/telemetry/test_rotkv.py" --output "$ROOT_DIR/reports/test_rotkv.json"

if [ -f "$ROOT_DIR/reports/test_rotkv.json" ]; then
    echo "ok   RotKV test report created successfully"
    grep -q "rotkv_fwht_to_int8" "$ROOT_DIR/reports/test_rotkv.json"
    echo "ok   RotKV content valid"
    rm -f "$ROOT_DIR/reports/test_rotkv.json"
    echo "SUCCESS: RotKV verification passed."
else
    echo "FAIL: RotKV report not found."
    exit 1
fi
