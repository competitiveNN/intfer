#!/usr/bin/env python3
import sys
import json
import argparse
import os
import shutil
from pathlib import Path
from datetime import datetime

BASELINES_DIR = Path(os.environ.get("BASELINES_DIR_OVERRIDE", Path(__file__).parent / "baselines"))

def ensure_baselines_dir():
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)

def list_baselines():
    baselines = []
    for f in BASELINES_DIR.glob("*.json"):
        try:
            with open(f, "r") as fp:
                data = json.load(fp)
            name = f.stem
            timestamp = data.get("timestamp", "unknown")
            stages = data.get("stage_count", 0)
            gpus = sum(s.get("gpu_count", 0) for s in data.get("stages", []))
            baselines.append({
                "name": name,
                "file": str(f),
                "timestamp": timestamp,
                "stages": stages,
                "gpus": gpus
            })
        except Exception as e:
            print(f"WARN: Could not read baseline {f}: {e}", file=sys.stderr)
    return baselines

def save_baseline(name, metrics_file, force=False):
    ensure_baselines_dir()
    target = BASELINES_DIR / f"{name}.json"
    if target.exists() and not force:
        print(f"FAIL: Baseline '{name}' already exists. Use --force to overwrite.", file=sys.stderr)
        return False
    try:
        # Read source file content and write to target (handles pipes/fifos)
        with open(metrics_file, "r") as src, open(target, "w") as dst:
            dst.write(src.read())
        print(f"ok   Saved baseline '{name}' -> {target}")
        return True
    except Exception as e:
        print(f"FAIL: Could not save baseline: {e}", file=sys.stderr)
        return False

def delete_baseline(name):
    target = BASELINES_DIR / f"{name}.json"
    if not target.exists():
        print(f"FAIL: Baseline '{name}' not found.", file=sys.stderr)
        return False
    try:
        target.unlink()
        print(f"ok   Deleted baseline '{name}'")
        return True
    except Exception as e:
        print(f"FAIL: Could not delete baseline: {e}", file=sys.stderr)
        return False

def show_baseline(name):
    target = BASELINES_DIR / f"{name}.json"
    if not target.exists():
        print(f"FAIL: Baseline '{name}' not found.", file=sys.stderr)
        return False
    try:
        with open(target, "r") as f:
            data = json.load(f)
        print(json.dumps(data, indent=2))
        return True
    except Exception as e:
        print(f"FAIL: Could not read baseline: {e}", file=sys.stderr)
        return False

def compare_baselines(base1, base2):
    target1 = BASELINES_DIR / f"{base1}.json"
    target2 = BASELINES_DIR / f"{base2}.json"
    if not target1.exists() or not target2.exists():
        print(f"FAIL: One or both baselines not found.", file=sys.stderr)
        return False
    try:
        with open(target1, "r") as f:
            d1 = json.load(f)
        with open(target2, "r") as f:
            d2 = json.load(f)
        
        print(f"=== Baseline Comparison: {base1} vs {base2} ===")
        print(f"Timestamp 1: {d1.get('timestamp', 'N/A')}")
        print(f"Timestamp 2: {d2.get('timestamp', 'N/A')}")
        print(f"Stage count 1: {d1.get('stage_count', 0)}, Stage count 2: {d2.get('stage_count', 0)}")
        
        gpus1 = sum(s.get("gpu_count", 0) for s in d1.get("stages", []))
        gpus2 = sum(s.get("gpu_count", 0) for s in d2.get("stages", []))
        print(f"Total GPUs 1: {gpus1}, Total GPUs 2: {gpus2}")
        
        l0_1 = sum(s.get("backends", {}).get("level_zero", 0) for s in d1.get("stages", []))
        l0_2 = sum(s.get("backends", {}).get("level_zero", 0) for s in d2.get("stages", []))
        opencl_1 = sum(s.get("backends", {}).get("opencl", 0) for s in d1.get("stages", []))
        opencl_2 = sum(s.get("backends", {}).get("opencl", 0) for s in d2.get("stages", []))
        print(f"Level-Zero 1: {l0_1}, Level-Zero 2: {l0_2}")
        print(f"OpenCL 1: {opencl_1}, OpenCL 2: {opencl_2}")
        
        load1_1 = max(float(s.get("load1", "0.0") or "0.0") for s in d1.get("stages", []))
        load1_2 = max(float(s.get("load1", "0.0") or "0.0") for s in d2.get("stages", []))
        print(f"Max load1 1: {load1_1:.2f}, Max load1 2: {load1_2:.2f}")
        
        if gpus1 != gpus2:
            print(f"CHANGE: GPU count changed ({gpus1} -> {gpus2})")
        if l0_1 != l0_2:
            print(f"CHANGE: Level-Zero count changed ({l0_1} -> {l0_2})")
        if opencl_1 != opencl_2:
            print(f"CHANGE: OpenCL count changed ({opencl_1} -> {opencl_2})")
        if abs(load1_1 - load1_2) > 0.5:
            print(f"CHANGE: Max load1 shifted significantly ({load1_1:.2f} -> {load1_2:.2f})")
        
        return True
    except Exception as e:
        print(f"FAIL: Could not compare baselines: {e}", file=sys.stderr)
        return False

def main():
    parser = argparse.ArgumentParser(description="Manage telemetry baselines for intfer regression detection.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    parser_list = subparsers.add_parser("list", help="List all stored baselines")
    parser_list.add_argument("--json", action="store_true", help="Output as JSON")

    parser_save = subparsers.add_parser("save", help="Save a metrics file as a new baseline")
    parser_save.add_argument("name", help="Baseline name")
    parser_save.add_argument("metrics_file", help="Path to metrics JSON file (from aggregate_pp_telemetry.sh or analyze_telemetry_metrics.sh)")
    parser_save.add_argument("--force", action="store_true", help="Overwrite existing baseline")

    parser_delete = subparsers.add_parser("delete", help="Delete a stored baseline")
    parser_delete.add_argument("name", help="Baseline name")

    parser_show = subparsers.add_parser("show", help="Display a baseline's contents")
    parser_show.add_argument("name", help="Baseline name")

    parser_compare = subparsers.add_parser("compare", help="Compare two baselines")
    parser_compare.add_argument("base1", help="First baseline name")
    parser_compare.add_argument("base2", help="Second baseline name")

    args = parser.parse_args()

    if args.cmd == "list":
        baselines = list_baselines()
        if args.json:
            print(json.dumps(baselines, indent=2))
        else:
            if not baselines:
                print("No baselines stored.")
            else:
                print("Stored baselines:")
                for b in baselines:
                    print(f"  {b['name']}: {b['timestamp']} ({b['stages']} stages, {b['gpus']} GPUs)")
    elif args.cmd == "save":
        if not save_baseline(args.name, args.metrics_file, args.force):
            sys.exit(1)
    elif args.cmd == "delete":
        if not delete_baseline(args.name):
            sys.exit(1)
    elif args.cmd == "show":
        if not show_baseline(args.name):
            sys.exit(1)
    elif args.cmd == "compare":
        if not compare_baselines(args.base1, args.base2):
            sys.exit(1)

if __name__ == "__main__":
    main()