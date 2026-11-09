#!/usr/bin/env python3
# Multi-device PP ring health monitor.
#
# Proactively instruments the pipeline parallel ring across B580 devices,
# tracking slot utilization, backpressure, and inter-stage handoff latency.
# Reads per-stage PP telemetry directories (produced by collect_pp_telemetry.sh)
# and emits a structured JSON report suitable for regression detection and
# operator A/B decisions.
#
# Metrics per stage:
#   - slot_utilization: % of double-buffer slots in use (0-100)
#   - backpressure_events: count of backpressure stalls detected
#   - handoff_latency_us: average activation handoff latency between stages
#   - ring_stall_detected: boolean, ring stalled on any stage
#   - device_idx, pp_stage, pp_role
#
# Usage:
#   scripts/telemetry/monitor_pp_ring_health.py <pp_telemetry_root> [--json OUT.json]
#
import sys, json, argparse, re, glob
from pathlib import Path


def parse_stage_dir(stage_dir: Path) -> dict:
    """Extract PP ring health metrics from a single stage directory."""
    result = {
        "stage_dir": str(stage_dir),
        "pp_stage": None,
        "pp_role": None,
        "device_idx": None,
        "load1": None,
        "gpu_count": 0,
        "backends": {"level_zero": 0, "opencl": 0},
        # PP ring health metrics
        "slot_utilization": None,
        "backpressure_events": 0,
        "handoff_latency_us": None,
        "ring_stall_detected": False,
    }

    system_load = stage_dir / "system_load.txt"
    if system_load.exists():
        text = system_load.read_text(errors="replace")
        for line in text.splitlines():
            if line.startswith("PP_STAGE="):
                result["pp_stage"] = line.split("=", 1)[1].strip()
            elif line.startswith("PP_ROLE="):
                result["pp_role"] = line.split("=", 1)[1].strip()
            elif line.startswith("DEVICE_IDX="):
                result["device_idx"] = line.split("=", 1)[1].strip()
            elif "load average:" in line:
                m = re.search(r"load average:\s*([\d.]+)", line)
                if m:
                    result["load1"] = float(m.group(1))

    # Scan sycl_devices.txt for GPU/backend counts
    sycl_dev = stage_dir / "sycl_devices.txt"
    if sycl_dev.exists():
        text = sycl_dev.read_text(errors="replace")
        result["gpu_count"] = len(re.findall(r"(?i)B580|Arc Pro|Intel.*GPU", text))
        result["backends"]["level_zero"] = len(re.findall(r"(?i)level.?zero|L0", text))
        result["backends"]["opencl"] = len(re.findall(r"(?i)opencl", text))

    # Try to read PP ring health metrics if present (from instrumented runs)
    ring_metrics = stage_dir / "pp_ring_health.txt"
    if ring_metrics.exists():
        text = ring_metrics.read_text(errors="replace")
        m = re.search(r"slot_utilization\s*=\s*([\d.]+)", text)
        if m:
            result["slot_utilization"] = float(m.group(1))
        m = re.search(r"backpressure_events\s*=\s*(\d+)", text)
        if m:
            result["backpressure_events"] = int(m.group(1))
        m = re.search(r"handoff_latency_us\s*=\s*([\d.]+)", text)
        if m:
            result["handoff_latency_us"] = float(m.group(1))
        m = re.search(r"ring_stall_detected\s*=\s*(true|false)", text, re.IGNORECASE)
        if m:
            result["ring_stall_detected"] = m.group(1).lower() == "true"

    return result


def evaluate_ring_health(stages: list[dict]) -> dict:
    """Evaluate overall PP ring health across all stages."""
    total_stages = len(stages)
    stages_with_stall = [s for s in stages if s.get("ring_stall_detected")]
    total_backpressure = sum(s.get("backpressure_events", 0) or 0 for s in stages)
    utilizations = [s.get("slot_utilization") for s in stages if s.get("slot_utilization") is not None]
    latencies = [s.get("handoff_latency_us") for s in stages if s.get("handoff_latency_us") is not None]

    avg_util = sum(utilizations) / len(utilizations) if utilizations else None
    avg_latency = sum(latencies) / len(latencies) if latencies else None

    # Health verdict
    healthy = True
    reasons = []

    if stages_with_stall:
        healthy = False
        reasons.append(f"ring stall detected on {len(stages_with_stall)} stage(s)")

    if total_backpressure > 0:
        reasons.append(f"{total_backpressure} backpressure event(s) across ring")

    if avg_util is not None and avg_util < 50.0:
        reasons.append(f"low average slot utilization: {avg_util:.1f}%")

    if avg_latency is not None and avg_latency > 5000.0:
        reasons.append(f"high average handoff latency: {avg_latency:.1f} us")

    verdict = "HEALTHY" if healthy and not reasons else ("DEGRADED" if reasons else "UNKNOWN")

    return {
        "total_stages": total_stages,
        "stages_with_stall": len(stages_with_stall),
        "total_backpressure_events": total_backpressure,
        "average_slot_utilization_pct": round(avg_util, 2) if avg_util is not None else None,
        "average_handoff_latency_us": round(avg_latency, 2) if avg_latency is not None else None,
        "verdict": verdict,
        "reasons": reasons,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Monitor multi-device PP ring health across B580 stages.")
    parser.add_argument("pp_telemetry_root", help="Root directory containing stage_*/ subdirectories")
    parser.add_argument("--json", help="Write verdict JSON to this path")
    args = parser.parse_args()

    root = Path(args.pp_telemetry_root)
    if not root.exists():
        print(f"FAIL: PP telemetry root not found: {root}", file=sys.stderr)
        sys.exit(2)

    stages = []
    for stage_dir in sorted(root.glob("stage_*")):
        if stage_dir.is_dir():
            stages.append(parse_stage_dir(stage_dir))

    if not stages:
        print(f"FAIL: No stage_* directories found in {root}", file=sys.stderr)
        sys.exit(2)

    health = evaluate_ring_health(stages)

    print("=== PP Ring Health Monitor ===")
    print(f"Root: {root}")
    print(f"Stages: {len(stages)}")
    print(f"Ring Verdict: {health['verdict']}")
    if health["reasons"]:
        for r in health["reasons"]:
            print(f"  - {r}")
    print(f"  Stages with stall: {health['stages_with_stall']}")
    print(f"  Total backpressure events: {health['total_backpressure_events']}")
    if health["average_slot_utilization_pct"] is not None:
        print(f"  Average slot utilization: {health['average_slot_utilization_pct']}%")
    if health["average_handoff_latency_us"] is not None:
        print(f"  Average handoff latency: {health['average_handoff_latency_us']} us")

    report = {
        "pp_root": str(root),
        "stage_count": len(stages),
        "stages": stages,
        "ring_health": health,
    }

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON report written to {args.json}")

    sys.exit(0 if health["verdict"] == "HEALTHY" else 1)


if __name__ == "__main__":
    main()
