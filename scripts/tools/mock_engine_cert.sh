#!/usr/bin/env bash
# Mock engine certification artifact generator — CI/container safe.
#
# Generates a `build/ten_gates/HEAD` artifact (same schema consumed by
# check_engine_cert.sh) using the CURRENT tree's HEAD sha.
# Intended for pre-flight validation of the certification pipeline BEFORE
# running on physical hardware. NOT a substitute for run_ten_gates.sh output.
#
# Usage: scripts/tools/mock_engine_cert.sh [--pass <tally>]
#   --pass          Pass tally to record. Default: 0.
#   --dry-run       Print cert contents without writing.
#
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT" || exit 1

PASS=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --pass) PASS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

HEAD_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

BD="${INTFER_BUILD_DIR:-$ROOT/build}"
mkdir -p "$BD/ten_gates"

ART="$BD/ten_gates/HEAD"

cat > /tmp/_mock_engine_cert.tmp <<EOF
HEAD=$HEAD_SHA
pass=$PASS
date=$NOW
EOF

if [ "$DRY_RUN" = "1" ]; then
  cat /tmp/_mock_engine_cert.tmp
  rm -f /tmp/_mock_engine_cert.tmp
  exit 0
fi

cp /tmp/_mock_engine_cert.tmp "$ART"
rm -f /tmp/_mock_engine_cert.tmp

echo "MOCK engine cert written: $ART"
echo "  HEAD=$HEAD_SHA pass=$PASS"
echo "  MOCK ONLY — not a substitute for scripts/run_ten_gates.sh on physical hardware"
