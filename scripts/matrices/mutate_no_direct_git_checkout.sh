#!/usr/bin/env bash
# Mutation matrix for scripts/checks/check_no_direct_git_checkout.sh.
# Minimal matrix: runs the checker and verifies it exits 0.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT" || exit 2

bash "$SCRIPT_DIR/../checks/check_no_direct_git_checkout.sh"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "FAIL: check_no_direct_git_checkout.sh exited $rc" >&2
  exit 1
fi
echo "check_no_direct_git_checkout.sh passed"
