#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "Testing advanced memory pinning configuration..."

python3 "$ROOT_DIR/scripts/telemetry/configure_memory_pinning.py" --output "$ROOT_DIR/reports/test_memory_pinning.json"

if [ -f "$ROOT_DIR/reports/test_memory_pinning.json" ]; then
    echo "ok   Memory pinning config created successfully"
    grep -q "usm_host_allocation" "$ROOT_DIR/reports/test_memory_pinning.json"
    echo "ok   Memory pinning config content valid"
    rm -f "$ROOT_DIR/reports/test_memory_pinning.json"
    echo "SUCCESS: Memory pinning verification passed."
else
    echo "FAIL: Memory pinning config not found."
    exit 1
fi
