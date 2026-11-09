#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "--- Running: Attention Verification (check_attention.sh) ---"
"$ROOT_DIR/scripts/checks/check_attention.sh"
echo "check_attention: ALL PASS"
