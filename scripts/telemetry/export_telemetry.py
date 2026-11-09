#!/usr/bin/env python3
import sys
import json
import argparse
import csv
from pathlib import Path
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description="Export telemetry metrics to CSV/JSONL for cross-run analysis.")
    parser.add_argument("--metrics", required=True, help="Input metrics JSON file")
    parser.add_argument("--format", choices=["csv", "jsonl"], default="csv", help="Output format")
    parser.add_argument("--output", help="Output file (default: stdout)")
    parser.add_argument("--include-meta", action="store_true", help="Include metadata columns (timestamp, pp_root)")
    args = parser.parse_args()

    try:
        with open(args.metrics, "r") as f:
            metrics = json.load(f)
    except Exception as e:
        print(f"FAIL: Error reading metrics file {args.metrics}: {e}", file=sys.stderr)
        sys.exit(2)

    stages = metrics.get("stages", [])
    if not stages:
        print("FAIL: No stages found in metrics", file=sys.stderr)
        sys.exit(2)

    # Prepare rows
    rows = []
    timestamp = metrics.get("timestamp", "")
    pp_root = metrics.get("pp_root", "")
    stage_count = metrics.get("stage_count", len(stages))

    for stage in stages:
        row = {}
        if args.include_meta:
            row["timestamp"] = timestamp
            row["pp_root"] = pp_root
            row["stage_count"] = stage_count
        row["stage"] = stage.get("stage", 0)
        row["role"] = stage.get("role", f"stage_{stage.get('stage', 0)}")
        row["device_idx"] = stage.get("device_idx", stage.get("stage", 0))
        row["gpu_count"] = stage.get("gpu_count", 0)
        row["load1"] = stage.get("load1", "0.0")
        backends = stage.get("backends", {})
        row["level_zero"] = backends.get("level_zero", 0)
        row["opencl"] = backends.get("opencl", 0)
        rows.append(row)

    # Write output
    out_file = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        if args.format == "csv":
            if rows:
                fieldnames = list(rows[0].keys())
                writer = csv.DictWriter(out_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        else:  # jsonl
            for row in rows:
                out_file.write(json.dumps(row) + "\n")
    finally:
        if args.output:
            out_file.close()

    sys.exit(0)

if __name__ == "__main__":
    main()