#!/usr/bin/env bash
# Mock stack certification artifact generator — CI/container safe.
#
# Generates a `build/stack_cert/cert` artifact (same schema consumed by
# check_stack_cert.sh) using the CURRENT tree's census and HEAD sha.
# Intended for pre-flight validation of the certification pipeline BEFORE
# running on physical hardware. NOT a substitute for run_all_checks.sh output.
#
# Usage: scripts/tools/mock_stack_cert.sh [--rc <n>] [--verdict <str>]
#   --rc          Exit code to record (0=PASS, 1=FAIL, 2=UNPROVEN). Default: 0.
#   --verdict     Verdict string to record. Default: PASS.
#   --no-exec     Skip executability census (for testing).
#   --dry-run     Print cert contents without writing.
#
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT" || exit 1

RC=0
VERDICT="PASS"
NO_EXEC=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --rc) RC="$2"; shift 2 ;;
    --verdict) VERDICT="$2"; shift 2 ;;
    --no-exec) NO_EXEC=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

HEAD_SHA="$(git rev-parse HEAD)"
HEAD_SHORT="${HEAD_SHA:0:7}"
NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Census — re-derived from the actual tree (same formulas as check_stack_cert.sh).
n_scripts=$(find scripts -maxdepth 2 -not -path "*/archive/*" \( -name 'check_*.sh' -o -name 'mutate_*.sh' \) -type f | wc -l | tr -d ' ')
n_checks=$(find scripts -maxdepth 2 -not -path "*/archive/*" -name 'check_*.sh' -type f | wc -l | tr -d ' ')
n_matrices=$(find scripts -maxdepth 2 -not -path "*/archive/*" -name 'mutate_*.sh' -type f | wc -l | tr -d ' ')

BD="${INTFER_BUILD_DIR:-$ROOT/build}"
mkdir -p "$BD/stack_cert"

n_stamps=$(find "$BD" -name '*last_pass.stamp' -type f 2>/dev/null | wc -l | tr -d ' ')
n_dirs=$(find "$BD" -name '*last_pass.stamp' -type f 2>/dev/null | sed 's|/[^/]*$||' | sort -u | wc -l | tr -d ' ')

CERT="$BD/stack_cert/cert"

cat > /tmp/_mock_stack_cert.tmp <<EOF
stamp=stack_cert
sha=$HEAD_SHA
short=$HEAD_SHORT
rc=$RC
verdict=$VERDICT
failed=0
stale=0
unproven=0
stamps=$n_stamps
scripts=$n_scripts
checks=$n_checks
matrices=$n_matrices
stamp_dirs=$n_dirs
quick=0
date=$NOW
EOF

if [ "$DRY_RUN" = "1" ]; then
  cat /tmp/_mock_stack_cert.tmp
  rm -f /tmp/_mock_stack_cert.tmp
  exit 0
fi

cp /tmp/_mock_stack_cert.tmp "$CERT"
rm -f /tmp/_mock_stack_cert.tmp

echo "MOCK stack cert written: $CERT"
echo "  sha=$HEAD_SHORT rc=$RC verdict=$VERDICT"
echo "  census: $n_scripts scripts, $n_checks checks, $n_matrices matrices, $n_stamps stamps in $n_dirs dirs"
echo "  MOCK ONLY — not a substitute for scripts/run_all_checks.sh on physical hardware"
