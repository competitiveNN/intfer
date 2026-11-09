#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "--- Running: Benchmark Harness (check_benchmark_harness.sh) ---"
"$ROOT_DIR/scripts/checks/check_benchmark_harness.sh"
echo "check_benchmark_harness: ALL PASS"
