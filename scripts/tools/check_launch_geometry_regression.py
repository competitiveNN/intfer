#!/usr/bin/env python3
# Kernel launch geometry regression checker.
#
# Validates that changes to launch-geometry knobs (INTFER_DECODE1_WG,
# INTFER_LA_CONV_PREP_WG, INTFER_XMX_WG) do not regress load-insensitive
# counters (nk/nw/nr) beyond acceptable thresholds.
#
# Acceptance criteria (from docs/operator_handoff.md §4.Criterion B):
#   nk/nw/nr delta: -10% to -30% vs baseline (reduction target)
#   Regressions (> +10% increase) are FAIL.
#
# Usage:
#   scripts/tools/check_launch_geometry_regression.py \
#       --current <profile.log> --baseline <profile.log> \
#       [--max-regression-pct 10.0] [--min-reduction-pct 10.0] [--max-reduction-pct 30.0]
#
import sys, re, argparse, json
from pathlib import Path


def parse_profile(path: Path) -> dict:
    """Extract nk/nw/nr/kernel_ms/matrix_engines from a profile log."""
    text = path.read_text(errors="replace")

    result = {"nk": None, "nw": None, "nr": None, "kernel_ms": None,
              "matrix_engines": None, "submit_ms": None, "waitblock_ms": None}

    m = re.search(r"\[GPU profile @decode\][^\n]*", text)
    if m:
        line = m.group(0)
        for name, pat in (("nk", r"nk=(\d+)"), ("nw", r"nw=(\d+)"),
                          ("nr", r"nr=(\d+)"), ("kernel_ms", r"kernel=([0-9.]+)ms"),
                          ("submit_ms", r"submit=([0-9.]+)ms"),
                          ("waitblock_ms", r"waitblock=([0-9.]+)ms")):
            mm = re.search(pat, line)
            if mm:
                result[name] = int(mm.group(1)) if name in ("nk", "nw", "nr") else float(mm.group(1))

    m = re.search(r"\[xmx-attrib\][^\n]*", text)
    if m:
        mm = re.search(r"matrix_engines=([a-z-]+)", m.group(0))
        if mm:
            result["matrix_engines"] = mm.group(1)

    return result


def delta_pct(curr, base):
    if base is None or base == 0 or curr is None:
        return None
    return 100.0 * (curr - base) / base


def main():
    parser = argparse.ArgumentParser(
        description="Check kernel launch geometry regressions on nk/nw/nr counters.")
    parser.add_argument("--current", required=True, help="Current run profile log")
    parser.add_argument("--baseline", required=True, help="Baseline run profile log")
    parser.add_argument("--max-regression-pct", type=float, default=10.0,
                        help="Maximum allowed counter increase (default: 10.0%%)")
    parser.add_argument("--min-reduction-pct", type=float, default=10.0,
                        help="Minimum expected counter reduction (default: 10.0%%)")
    parser.add_argument("--max-reduction-pct", type=float, default=30.0,
                        help="Maximum expected counter reduction (default: 30.0%%)")
    parser.add_argument("--json", help="Write verdict JSON to this path")
    args = parser.parse_args()

    curr = parse_profile(Path(args.current))
    base = parse_profile(Path(args.baseline))

    counters = ["nk", "nw", "nr"]
    results = {}
    fail = False
    detail = []

    for c in counters:
        cv, bv = curr.get(c), base.get(c)
        d = delta_pct(cv, bv)
        results[c] = {"current": cv, "baseline": bv, "delta_pct": round(d, 2) if d is not None else None}

        if d is None:
            detail.append(f"  {c}: current={cv} baseline={bv} (cannot compute delta)")
            continue

        # Regression: counter increased beyond threshold
        if d > args.max_regression_pct:
            fail = True
            detail.append(f"  REGRESS {c}: +{d:.1f}% (>{args.max_regression_pct}% threshold) "
                          f"current={cv} baseline={bv}")
        # Reduction target check (informational, not fail)
        elif d < -args.max_reduction_pct:
            detail.append(f"  OVER-REDUCE {c}: {d:.1f}% (<-{args.max_reduction_pct}% target)")
        elif -args.max_reduction_pct <= d <= -args.min_reduction_pct:
            detail.append(f"  OK {c}: {d:.1f}% (within target -{args.min_reduction_pct}% to -{args.max_reduction_pct}%)")
        else:
            detail.append(f"  NOTE {c}: {d:.1f}% (outside target range, not a regression)")

    # Matrix engines check
    mx_curr = curr.get("matrix_engines")
    mx_base = base.get("matrix_engines")
    results["matrix_engines"] = {"current": mx_curr, "baseline": mx_base}
    if mx_curr != "active":
        fail = True
        detail.append(f"  FAIL matrix_engines: {mx_curr} (expected 'active')")
    else:
        detail.append(f"  OK matrix_engines: active")

    verdict = "PASS" if not fail else "FAIL"

    print("=== Launch Geometry Regression Check ===")
    print(f"Verdict: {verdict}")
    for line in detail:
        print(line)

    verdict_obj = {
        "verdict": verdict,
        "fail": fail,
        "counters": results,
        "thresholds": {
            "max_regression_pct": args.max_regression_pct,
            "min_reduction_pct": args.min_reduction_pct,
            "max_reduction_pct": args.max_reduction_pct,
        },
    }

    if args.json:
        Path(args.json).write_text(json.dumps(verdict_obj, indent=2) + "\n")

    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
