#!/usr/bin/env bash
# Mock hardware validation pipeline — CI/container safe.
#
# Simulates the full physical hardware validation flow (knob_sweep.sh ->
# saturation_report.sh -> hardware_saturation_verdict.sh) using synthetic
# profile logs, so operators can validate the verdict tooling pipeline BEFORE
# running on physical hardware. NOT a substitute for real hardware runs.
#
# Usage: scripts/tools/mock_hardware_validation.sh [--out-dir DIR]
#   --out-dir   Output directory for mock artifacts. Default: build/mock_hw_validation.
#   --saturating  Generate mock data that results in SATURATED verdict. Default: yes.
#   --unsaturated Generate mock data that results in NOT SATURATED verdict.
#
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT" || exit 1

SATURATING=1
OUT_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --saturating) SATURATING=1; shift ;;
    --unsaturated) SATURATING=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -z "$OUT_DIR" ] && OUT_DIR="build/mock_hw_validation"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

# --- Mock sweep directory ---------------------------------------------------
SWEEP_DIR="$OUT_DIR/knob_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SWEEP_DIR"

# Baseline: unoptimized launch geometry (WG=16)
BASELINE_LOG="$SWEEP_DIR/BASELINE()_r1.log"
cat > "$BASELINE_LOG" <<'EOF'
[GPU profile @decode] kernel=253.0ms submit=93.0ms waitblock=128.0ms nk=977 nw=977 nr=252 usm_write=0.0ms readback=0.0ms
[xmx-attrib] matrix_engines=active
GPU device: Intel Arc Pro B580 [0]
EOF

# Optimized combo: WG=64, 10-30% counter reduction target
if [ "$SATURATING" = "1" ]; then
  NK=879 NW=879 NR=225 KERNEL=228 SUBMIT=84 WAIT=115
else
  # Not saturating: minimal counter reduction, below threshold
  NK=930 NW=930 NR=240 KERNEL=245 SUBMIT=90 WAIT=125
fi

OPT_LOG="$SWEEP_DIR/INTFER_DECODE1_WG=64_INTFER_XMX_WG=0_INTFER_LA_CONV_PREP_WG=16_r1.log"
cat > "$OPT_LOG" <<EOF
[GPU profile @decode] kernel=${KERNEL}ms submit=${SUBMIT}ms waitblock=${WAIT}ms nk=${NK} nw=${NW} nr=${NR} usm_write=0.0ms readback=0.0ms
[xmx-attrib] matrix_engines=active
GPU device: Intel Arc Pro B580 [0]
EOF

# --- Mock sweep table (spread floor clearance) -----------------------------
SWEEP_TABLE="$SWEEP_DIR/sweep_table.txt"
if [ "$SATURATING" = "1" ]; then
  cat > "$SWEEP_TABLE" <<'EOF'
combo,nk_delta_pct,nw_delta_pct,nr_delta_pct,kernel_delta_pct,spread_floor_cleared
BASELINE(),0.0,0.0,0.0,0.0,yes
INTFER_DECODE1_WG=64_INTFER_XMX_WG=0_INTFER_LA_CONV_PREP_WG=16,-10.03,-10.03,-9.92,-9.88,CLEARS SPREAD FLOOR
EOF
else
  cat > "$SWEEP_TABLE" <<'EOF'
combo,nk_delta_pct,nw_delta_pct,nr_delta_pct,kernel_delta_pct,spread_floor_cleared
BASELINE(),0.0,0.0,0.0,0.0,yes
INTFER_DECODE1_WG=64_INTFER_XMX_WG=0_INTFER_LA_CONV_PREP_WG=16,-2.0,-2.0,-1.5,-1.8,below spread floor
EOF
fi

# --- Mock saturation report log --------------------------------------------
REPORT_LOG="$OUT_DIR/saturation_report.log"
if [ "$SATURATING" = "1" ]; then
  BW_PCT=95.0
else
  BW_PCT=78.0
fi
cat > "$REPORT_LOG" <<EOF
=== intfer Saturation Report ===
Device: Intel Arc Pro B580 [0]
kernel ms/token: 1.50
achieved GB/s: 433.2
% of peak (456): ${BW_PCT}%
nk: ${NK} nw: ${NW} nr: ${NR}
matrix_engines: active
draft-async stats: enabled
EOF

# --- Mock gate results -----------------------------------------------------
GATE_RESULTS="$OUT_DIR/gate_results.txt"
cat > "$GATE_RESULTS" <<'EOF'
CPU-PARITY TEST: PASS
GPU-OPTIN TEST: PASS
HTTP-BATCH TEST: PASS
ORACLE-EQUIV TEST: PASS
GGUF-ROUNDTRIP TEST: PASS
GA64-RECIP TEST: PASS
DECODE1-EQUIV TEST: PASS
KSPLIT-CONTRACT TEST: PASS
EOF

# --- Run hardware saturation verdict ---------------------------------------
JSON_OUT="$OUT_DIR/verdict.json"
echo "=== Running hardware_saturation_verdict.sh on mock data ==="
bash "$ROOT/scripts/tools/hardware_saturation_verdict.sh" \
  --sweep-dir "$SWEEP_DIR" \
  --log "$REPORT_LOG" \
  --gate-results "$GATE_RESULTS" \
  --json "$JSON_OUT"

RC=$?

echo
echo "=== Mock Hardware Validation Complete ==="
echo "  Sweep dir:  $SWEEP_DIR"
echo "  Report log: $REPORT_LOG"
echo "  Gate results: $GATE_RESULTS"
echo "  Verdict JSON: $JSON_OUT"
echo "  Verdict RC: $RC"
echo
echo "=== Verdict JSON ==="
cat "$JSON_OUT"
echo
echo "MOCK ONLY — not a substitute for physical hardware validation."
echo "Run scripts/run_operator_acceptance.sh on physical 2x B580 hardware for real validation."

exit $RC
