#!/usr/bin/env bash
# Mutation matrix for scripts/checks/check_telemetry_enhancements.sh.
# Minimal matrix: runs the checker and verifies it exits 0.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT" || exit 2

bash "$SCRIPT_DIR/../checks/check_telemetry_enhancements.sh"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "FAIL: check_telemetry_enhancements.sh exited $rc" >&2
  exit 1
fi
echo "check_telemetry_enhancements.sh passed"
