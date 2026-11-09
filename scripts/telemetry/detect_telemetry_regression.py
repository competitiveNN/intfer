#!/usr/bin/env python3
import sys
import json
import argparse

def main():
    parser = argparse.ArgumentParser(description="Telemetry regression detection for intfer.")
    parser.add_argument("current", help="Current metrics JSON file")
    parser.add_argument("baseline", help="Baseline metrics JSON file")
    parser.add_argument("--threshold-load1", type=float, default=0.5, help="Max allowed load1 increase")
    args = parser.parse_args()

    try:
        with open(args.current, "r") as f:
            cur = json.load(f)
        with open(args.baseline, "r") as f:
            base = json.load(f)
    except Exception as e:
        print(f"FAIL: Error reading JSON files: {e}", file=sys.stderr)
        sys.exit(2)

    fail = 0
    regressions = []

    def check(desc, cur_val, base_val, condition_fn):
        nonlocal fail
        if not condition_fn(cur_val, base_val):
            regressions.append(f"  - {desc}: current={cur_val} baseline={base_val}")
            fail = 1

    # 1. Stage count
    cur_stages_count = cur.get("stage_count", len(cur.get("stages", [])))
    base_stages_count = base.get("stage_count", len(base.get("stages", [])))
    check("stage count", cur_stages_count, base_stages_count, lambda c, b: c >= b)

    # 2. Per-stage metrics
    cur_stages = cur.get("stages", [])
    base_stages = base.get("stages", [])

    for i, cur_stage in enumerate(cur_stages):
        # Find matching baseline stage by stage index or position
        base_stage = None
        for b_stage in base_stages:
            if b_stage.get("stage") == cur_stage.get("stage", i):
                base_stage = b_stage
                break
        if not base_stage and i < len(base_stages):
            base_stage = base_stages[i]

        if not base_stage:
            regressions.append(f"  - stage {i}: missing in baseline")
            fail = 1
            continue

        stage_id = cur_stage.get("stage", i)

        # GPU count
        check(f"stage {stage_id} GPU count", cur_stage.get("gpu_count", 0), base_stage.get("gpu_count", 0), lambda c, b: c >= b)

        # Load1 (current <= baseline + threshold)
        cur_load1 = float(cur_stage.get("load1", 0.0) or 0.0)
        base_load1 = float(base_stage.get("load1", 0.0) or 0.0)
        check(f"stage {stage_id} load1 (threshold +{args.threshold_load1})", cur_load1, base_load1 + args.threshold_load1, lambda c, b: c <= b)

        # Backends
        cur_backends = cur_stage.get("backends", {})
        base_backends = base_stage.get("backends", {})
        check(f"stage {stage_id} Level-Zero count", cur_backends.get("level_zero", 0), base_backends.get("level_zero", 0), lambda c, b: c >= b)
        check(f"stage {stage_id} OpenCL count", cur_backends.get("opencl", 0), base_backends.get("opencl", 0), lambda c, b: c >= b)

    print("=== Telemetry Regression Detection ===")
    print(f"current: {args.current}")
    print(f"baseline: {args.baseline}")
    print(f"load1 threshold: +{args.threshold_load1}")
    print()

    if fail == 0:
        print("RESULT: No regression detected")
        sys.exit(0)
    else:
        print("RESULT: Regression detected")
        print()
        print("Regressions:")
        for reg in regressions:
            print(reg)
        sys.exit(1)

if __name__ == "__main__":
    main()
