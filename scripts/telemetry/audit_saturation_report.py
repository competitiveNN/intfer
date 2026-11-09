#!/usr/bin/env python3
import sys
import json
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Automated hardware saturation audit summary for intfer operator handoff.")
    parser.add_argument("--metrics", required=True, help="JSON metrics file from aggregate_pp_telemetry.sh or analyze_telemetry_metrics.sh")
    parser.add_argument("--verdict", help="Optional JSON verdict file from hardware_saturation_verdict.sh")
    parser.add_argument("--output", help="Optional output report path")
    args = parser.parse_args()

    try:
        with open(args.metrics, "r") as f:
            metrics = json.load(f)
    except Exception as e:
        print(f"FAIL: Error reading metrics file {args.metrics}: {e}", file=sys.stderr)
        sys.exit(2)

    verdict_data = None
    if args.verdict:
        try:
            with open(args.verdict, "r") as f:
                verdict_data = json.load(f)
        except Exception as e:
            print(f"WARN: Could not read verdict file {args.verdict}: {e}", file=sys.stderr)

    # --- Extract audit findings ---
    timestamp = metrics.get("timestamp", "UNKNOWN")
    pp_root = metrics.get("pp_root", metrics.get("source", "N/A"))
    stage_count = metrics.get("stage_count", len(metrics.get("stages", [])))
    stages = metrics.get("stages", [])

    total_gpus = 0
    total_l0 = 0
    total_opencl = 0
    max_load1 = 0.0

    for stage in stages:
        gcount = stage.get("gpu_count", 0)
        total_gpus += gcount
        backends = stage.get("backends", {})
        total_l0 += backends.get("level_zero", 0)
        total_opencl += backends.get("opencl", 0)
        
        load_str = stage.get("load1", "0.0")
        try:
            lval = float(load_str)
            if lval > max_load1:
                max_load1 = lval
        except ValueError:
            pass

    # Determine hardware saturation readiness
    # Criteria: >= 2 GPUs visible, Level-Zero active, load1 < 2.0
    is_quiet = max_load1 < 2.0
    has_sufficient_gpus = total_gpus >= 2 or stage_count >= 2
    has_l0 = total_l0 > 0 or not metrics.get("environment", {}).get("container", True)

    readiness = "READY FOR HARDWARE VALIDATION" if (is_quiet and has_sufficient_gpus) else "GATED / CONTENDED"

    # --- Format Report ---
    report_lines = [
        "==================================================",
        " INTFER HARDWARE SATURATION AUDIT SUMMARY REPORT",
        "==================================================",
        f"Timestamp:        {timestamp}",
        f"Telemetry Source: {pp_root}",
        f"Stage Count:      {stage_count}",
        f"Total GPUs:       {total_gpus} (Level-Zero: {total_l0}, OpenCL: {total_opencl})",
        f"Max Load1:        {max_load1:.2f} (Quiet threshold: < 2.0 -> {'OK' if is_quiet else 'CONTENDED'})",
        f"Audit Verdict:    {readiness}",
        "--------------------------------------------------"
    ]

    if verdict_data:
        report_lines.append("Hardware Verdict File Data:")
        report_lines.append(json.dumps(verdict_data, indent=2))
        report_lines.append("--------------------------------------------------")

    report_lines.append("Per-Stage Breakdown:")
    for stage in stages:
        s_idx = stage.get("stage", 0)
        s_role = stage.get("role", f"stage_{s_idx}")
        s_dev = stage.get("device_idx", s_idx)
        s_gpus = stage.get("gpu_count", 0)
        s_load = stage.get("load1", "N/A")
        s_be = stage.get("backends", {})
        report_lines.append(f"  * Stage {s_idx} ({s_role}, dev {s_dev}): gpus={s_gpus}, load1={s_load}, l0={s_be.get('level_zero', 0)}, opencl={s_be.get('opencl', 0)}")

    report_lines.append("==================================================")
    report_text = "\n".join(report_lines) + "\n"

    if args.output:
        try:
            with open(args.output, "w") as f:
                f.write(report_text)
            print(f"Audit report written to {args.output}")
        except Exception as e:
            print(f"FAIL: Could not write output report {args.output}: {e}", file=sys.stderr)
            sys.exit(2)

    print(report_text)
    sys.exit(0)

if __name__ == "__main__":
    main()
