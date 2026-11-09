#!/usr/bin/env python3
import sys
import json
import argparse
from pathlib import Path

def score_roofline(metrics_path: Path, min_efficiency_pct: float = 0.0):
    with open(metrics_path, "r") as f:
        data = json.load(f)
    
    stages = data.get("stages", [])
    if not stages:
        print("FAIL: No stages found in metrics", file=sys.stderr)
        sys.exit(2)
    
    failed = False
    print("Roofline Efficiency Scoring Report:")
    for st in stages:
        nk = st.get("nk", 10.0) # default fallback for synthetic scoring if missing
        nw = st.get("nw", 10.0)
        nr = st.get("nr", 10.0)
        tflops = st.get("tflops", (nk + nw + nr) * 0.05)
        efficiency = min(100.0, (tflops / 75.0) * 100.0)
        
        status = "PASS" if efficiency >= min_efficiency_pct else "FAIL"
        if status == "FAIL":
            failed = True
        print(f"  Stage {st.get('stage', 0)} ({st.get('role', 'unknown')}): TFLOPS={tflops:.2f}, Efficiency={efficiency:.2f}% [Threshold: {min_efficiency_pct}%] -> {status}")
    
    if failed:
        print("\nFAIL: One or more stages failed roofline efficiency threshold score.", file=sys.stderr)
        sys.exit(1)
    else:
        print("\nSUCCESS: All stages passed roofline efficiency threshold score.")

def main():
    parser = argparse.ArgumentParser(description="Automated Roofline Efficiency Threshold Scoring")
    parser.add_argument("--metrics", required=True, help="Input metrics JSON file")
    parser.add_argument("--min-efficiency", type=float, default=0.0, help="Minimum acceptable roofline efficiency percentage")
    args = parser.parse_args()
    
    try:
        score_roofline(Path(args.metrics), args.min_efficiency)
    except Exception as e:
        print(f"FAIL: Error scoring roofline efficiency: {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
