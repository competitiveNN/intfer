#!/usr/bin/env python3
import sys
import json
import argparse
from pathlib import Path

def check_perf_regression(current_path: Path, baseline_path: Path, max_regression_pct: float = 10.0):
    with open(current_path, "r") as f:
        curr = json.load(f)
    with open(baseline_path, "r") as f:
        base = json.load(f)
    
    curr_eff = curr.get("performance", {}).get("roofline_efficiency_pct", 0.0)
    base_eff = base.get("performance", {}).get("roofline_efficiency_pct", 0.0)
    
    if base_eff == 0:
        print("WARNING: Baseline roofline efficiency is 0, skipping regression check.")
        sys.exit(0)
    
    drop_pct = ((base_eff - curr_eff) / base_eff) * 100.0
    print(f"Performance Regression Check:")
    print(f"  Baseline Efficiency: {base_eff:.2f}%")
    print(f"  Current Efficiency:  {curr_eff:.2f}%")
    print(f"  Efficiency Drop:     {drop_pct:.2f}% [Threshold: {max_regression_pct}%]")
    
    if drop_pct > max_regression_pct:
        print(f"\nFAIL: Performance regression detected! Drop of {drop_pct:.2f}% exceeds threshold {max_regression_pct}%", file=sys.stderr)
        sys.exit(1)
    else:
        print("\nSUCCESS: No performance regression detected.")

def main():
    parser = argparse.ArgumentParser(description="Performance Regression Threshold Checker")
    parser.add_argument("--current", required=True, help="Current benchmark JSON")
    parser.add_argument("--baseline", required=True, help="Baseline benchmark JSON")
    parser.add_argument("--max-regression-pct", type=float, default=10.0, help="Maximum allowed efficiency drop percentage")
    args = parser.parse_args()
    
    try:
        check_perf_regression(Path(args.current), Path(args.baseline), args.max_regression_pct)
    except Exception as e:
        print(f"FAIL: Error checking performance regression: {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
