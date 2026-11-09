#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "=== Telemetry & Pre-Flight Tooling Master Test Suite (16/16) ==="
echo ""

"$ROOT_DIR/scripts/checks/check_preflight_tooling.sh"
echo "ok   Pre-flight Tooling PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_cross_environment.sh"
echo "ok   Cross-Environment PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_telemetry_metrics.sh"
echo "ok   Telemetry Metrics PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_telemetry_integration.sh"
echo "ok   Telemetry Integration PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_pp_telemetry.sh"
echo "ok   PP Telemetry PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_telemetry_regression.sh"
echo "ok   Telemetry Regression PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_saturation_audit.sh"
echo "ok   Saturation Audit Summary PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_baseline_management.sh"
echo "ok   Baseline Management PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_telemetry_export.sh"
echo "ok   Telemetry Export PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_trend_analysis.sh"
echo "ok   Trend Analysis PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_telemetry_enhancements.sh"
echo "ok   Telemetry Enhancements PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_dashboard_generator.sh"
echo "ok   Dashboard Grounding PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_benchmark_harness.sh"
echo "ok   Benchmark Harness PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_memory_pinning.sh"
echo "ok   Memory Pinning PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_attention.sh"
echo "ok   Attention Verification PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_rotkv.sh"
echo "ok   RotKV Verification PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_launch_geometry.sh"
echo "ok   Launch Geometry Regression PASSED"
echo ""

"$ROOT_DIR/scripts/checks/check_pp_ring_health.sh"
echo "ok   PP Ring Health PASSED"
echo ""

echo "========================================================"
echo "Master Test Suite Summary: 18/18 passed."
echo "RESULT: ALL TELEMETRY & PRE-FLIGHT CHECKS PASS"
