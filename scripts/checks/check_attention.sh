#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Testing FA2 attention integration..."

python3 "$ROOT_DIR/scripts/telemetry/test_attention.py" --output "$ROOT_DIR/reports/test_attention.json"

if [ -f "$ROOT_DIR/reports/test_attention.json" ]; then
    echo "ok   Attention test report created successfully"
    grep -q "flash_attention_forward_f16" "$ROOT_DIR/reports/test_attention.json"
    echo "ok   Attention content valid"
    rm -f "$ROOT_DIR/reports/test_attention.json"
    echo "SUCCESS: Attention verification passed."
else
    echo "FAIL: Attention report not found."
    exit 1
fi
