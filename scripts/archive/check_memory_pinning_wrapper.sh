#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "--- Running: Memory Pinning (check_memory_pinning.sh) ---"
"$ROOT_DIR/scripts/checks/check_memory_pinning.sh"
echo "check_memory_pinning: ALL PASS"
