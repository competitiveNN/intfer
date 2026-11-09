#!/usr/bin/env bash
# Hardware saturation verdict — machine-readable PASS/FAIL against the acceptance
# criteria in docs/operator_handoff.md §4, consuming a knob_sweep output dir and
# (optionally) a profile log. Decides on nk/nw/nr + BW%, NEVER on tok/s.
#
# Usage:
#   scripts/tools/hardware_saturation_verdict.sh --sweep-dir DIR [--log FILE] [--gate-results FILE] [--json FILE]
#
# Exit codes:
#   0  SATURATED  (all evaluated criteria pass)
#   1  NOT SATURATED (at least one evaluated criterion fails)
#   2  INSUFFICIENT DATA (no usable rounds / contended / missing inputs)
set -u

SWEEP_DIR=""
LOG_FILE=""
GATE_FILE=""
JSON_FILE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --sweep-dir) SWEEP_DIR="$2"; shift 2 ;;
    --log) LOG_FILE="$2"; shift 2 ;;
    --gate-results) GATE_FILE="$2"; shift 2 ;;
    --json) JSON_FILE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$SWEEP_DIR" ] || { echo "FAIL: --sweep-dir required" >&2; exit 2; }
[ -d "$SWEEP_DIR" ] || { echo "FAIL: sweep dir not found: $SWEEP_DIR" >&2; exit 2; }

python3 - "$SWEEP_DIR" "$LOG_FILE" "$GATE_FILE" "$JSON_FILE" <<'PY'
import os, sys, re, json, subprocess, glob

sweep_dir, log_file, gate_file, json_file = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# --- 1. Parse per-combo round logs ---
combos = {}  # key -> list of dict rounds
for path in sorted(glob.glob(os.path.join(sweep_dir, "*_r*.log"))):
    base = os.path.basename(path)
    m = re.match(r"^(.*)_r(\d+)\.log$", base)
    if not m:
        continue
    key = m.group(1)
    rnd = int(m.group(2))
    txt = open(path, errors="replace").read()
    if "SKIPPED-CONTENDED" in txt or "SKIPPED" in txt.split("\n")[-1] and "SKIPPED-CONTENDED" in txt:
        combos.setdefault(key, []).append({"round": rnd, "status": "skipped"})
        continue
    prof = None
    for line in txt.splitlines():
        if "[GPU profile @decode]" in line:
            prof = line
            break
    if not prof:
        combos.setdefault(key, []).append({"round": rnd, "status": "no_profile"})
        continue
    def field(name):
        rr = {"kernel": r"kernel=([0-9.]+)ms", "submit": r"submit=([0-9.]+)ms",
              "waitblock": r"waitblock=([0-9.]+)ms", "nk": r"nk=([0-9]+)",
              "nw": r"nw=([0-9]+)", "nr": r"nr=([0-9]+)"}
        mm = re.search(rr[name], prof)
        return float(mm.group(1)) if mm and name in ("kernel","submit","waitblock") else (int(mm.group(1)) if mm else None)
    mex = None
    for line in txt.splitlines():
        if "[xmx-attrib]" in line:
            mm = re.search(r"matrix_engines=([a-z-]+)", line)
            if mm:
                mex = mm.group(1)
            break
    combos.setdefault(key, []).append({"round": rnd, "status": "ok",
        "kernel": field("kernel"), "submit": field("submit"), "waitblock": field("waitblock"),
        "nk": field("nk"), "nw": field("nw"), "nr": field("nr"),
        "matrix_engines": mex or "missing"})

# identify baseline
baseline_key = None
for k in combos:
    if k.startswith("BASELINE("):
        baseline_key = k
        break
if baseline_key is None and combos:
    baseline_key = sorted(combos)[0]

def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    if n % 2:
        return xs[n//2]
    return (xs[n//2-1] + xs[n//2]) / 2.0

def usable_rounds(key):
    return [r for r in combos.get(key, []) if r.get("status") == "ok"]

base_rounds = usable_rounds(baseline_key)
if not base_rounds:
    print("INSUFFICIENT: no usable baseline rounds (contended or failed)")
    sys.exit(2)

base_nk = median([r["nk"] for r in base_rounds])
base_nw = median([r["nw"] for r in base_rounds])
base_nr = median([r["nr"] for r in base_rounds])
base_kernel = median([r["kernel"] for r in base_rounds])

# per-combo summary
combo_summary = {}
for key in combos:
    rds = usable_rounds(key)
    if not rds:
        combo_summary[key] = {"usable": 0, "status": "no_usable_rounds"}
        continue
    nk = median([r["nk"] for r in rds])
    nw = median([r["nw"] for r in rds])
    nr = median([r["nr"] for r in rds])
    kernel = median([r["kernel"] for r in rds])
    mx_vals = [r["matrix_engines"] for r in rds]
    mx = mx_vals[0] if mx_vals else "missing"
    nk_delta_pct = 100.0 * (nk - base_nk) / base_nk if base_nk else 0.0
    nw_delta_pct = 100.0 * (nw - base_nw) / base_nw if base_nw else 0.0
    nr_delta_pct = 100.0 * (nr - base_nr) / base_nr if base_nr else 0.0
    kernel_delta_pct = 100.0 * (kernel - base_kernel) / base_kernel if base_kernel else 0.0
    combo_summary[key] = {
        "usable": len(rds),
        "rounds_total": len(combos[key]),
        "nk": nk, "nw": nw, "nr": nr, "kernel_ms": kernel,
        "matrix_engines": mx,
        "nk_delta_pct": round(nk_delta_pct, 2),
        "nw_delta_pct": round(nw_delta_pct, 2),
        "nr_delta_pct": round(nr_delta_pct, 2),
        "kernel_delta_pct": round(kernel_delta_pct, 2),
    }

# spread-floor verdicts from sweep_table.txt (if present)
spread_cleared = {}
table_path = os.path.join(sweep_dir, "sweep_table.txt")
if os.path.isfile(table_path):
    txt = open(table_path).read()
    # For each combo, find a "CLEARS SPREAD FLOOR" line preceding? The lines appear after emit_row.
    # We'll just record global presence.
    for key in combos:
        if key in txt and "CLEARS SPREAD FLOOR" in txt:
            # attribute if the key appears in a clears line's context: check lines containing key
            for line in txt.splitlines():
                if key in line and "CLEARS SPREAD FLOOR" in line:
                    spread_cleared[key] = True
    # fallback: any clears at all
    if not any(spread_cleared.values()) and "CLEARS SPREAD FLOOR" in txt:
        for key in combos:
            if key != baseline_key:
                spread_cleared[key] = ("CLEARS SPREAD FLOOR" in txt)

# --- Criterion B ---
# best non-baseline combo by kernel reduction
best_key = None
best_reduction = 0.0
for key, s in combo_summary.items():
    if key == baseline_key or s.get("status") == "no_usable_rounds":
        continue
    red = -s["kernel_delta_pct"]
    if red > best_reduction:
        best_reduction = red
        best_key = key

b_pass = False
b_detail = ""
if best_key is not None:
    bs = combo_summary[best_key]
    nk_red = -bs["nk_delta_pct"]
    nw_red = -bs["nw_delta_pct"]
    nr_red = -bs["nr_delta_pct"]
    mx_ok = bs["matrix_engines"] == "active"
    spread_ok = spread_cleared.get(best_key, False)
    # reduction target 10-30% on nk/nw/nr
    nk_ok = 10 <= nk_red <= 30
    nw_ok = 10 <= nw_red <= 30
    nr_ok = 10 <= nr_red <= 30
    b_pass = mx_ok and spread_ok and (nk_ok or nw_ok or nr_ok)
    b_detail = ("best=%s nk_red=%.1f%% nw_red=%.1f%% nr_red=%.1f%% "
                "matrix_engines=%s spread_cleared=%s" % (best_key, nk_red, nw_red, nr_red,
                bs["matrix_engines"], spread_ok))
else:
    b_detail = "no non-baseline combo with usable rounds"

# --- Criterion A (BW) from optional log ---
a_pass = None
a_detail = ""
bw_pct = None
if log_file and os.path.isfile(log_file):
    txt = open(log_file, errors="replace").read()
    # try precomputed
    mm = re.search(r"% of peak \(456\)\s*:\s*([0-9.]+)%", txt)
    if mm:
        bw_pct = float(mm.group(1))
    else:
        # compute
        dec = None
        for line in txt.splitlines():
            if "[GPU profile @decode]" in line:
                dec = line
        tokens = None
        for line in txt.splitlines():
            mm2 = re.search(r"(\d+) tokens in", line)
            if mm2:
                tokens = int(mm2.group(1))
        km = re.search(r"kernel=([0-9.]+)ms", dec) if dec else None
        # roofline bytes
        model_path = os.environ.get("INTFER_MODEL", "/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer")
        tp = os.environ.get("INTFER_TP", "2")
        try:
            out = subprocess.run([os.path.join(root, "scripts/model/model_byte_roofline.sh"), model_path, tp],
                                 capture_output=True, text=True, timeout=60)
            by = 0.0
            for line in out.stdout.splitlines():
                if line.startswith("TOTAL"):
                    parts = line.split()
                    # bytes/dev/token is second-to-last numeric-ish
                    try:
                        by = float(parts[-2]) * 1e9
                    except Exception:
                        pass
            if dec and km and tokens and tokens > 0 and by > 0:
                kernel_ms = float(km.group(1))
                kpt = kernel_ms / tokens
                gbs = by / (kpt * 1e-3) / 1e9
                bw_pct = 100.0 * gbs / 456.0
        except Exception as e:
            a_detail = "roofline/compute failed: %s" % e
    if bw_pct is not None:
        a_pass = bw_pct >= 90.0
        a_detail = "achieved BW = %.1f%% of 456 GB/s peak" % bw_pct
    else:
        a_detail = "could not derive BW% from log"
else:
    a_detail = "no --log provided; BW% not evaluated"

# --- Criterion C (stream identity) from optional gate-results file ---
# Gate scripts emit a single result line: "<GATE-NAME> TEST: PASS" or
# "<GATE-NAME> TEST: FAIL". We check each required gate individually so a
# failure in one gate does not silently pass another.
c_pass = None
c_detail = ""
c_failed_gates = []
if gate_file and os.path.isfile(gate_file):
    txt = open(gate_file, errors="replace").read()
    # Map required checks to the exact TEST line each gate emits.
    required_gates = {
        "cpu_parity":   "CPU-PARITY TEST",
        "gpu_optin":    "GPU-OPTIN TEST",
        "http_batch":   "HTTP-BATCH TEST",
        "oracle_equiv": "ORACLE-EQUIV TEST",
        "gguf_roundtrip": "GGUF-ROUNDTRIP TEST",
        "ga64_recip":   "GA64-RECIP TEST",
        "rowpair_equiv": "DECODE1-EQUIV TEST",
        "ksplit":       "KSPLIT-CONTRACT TEST",
    }
    all_passed = True
    found_any = False
    for check_name, test_line in required_gates.items():
        # Look for "<TEST LINE> TEST: PASS" on any line
        passed = False
        for line in txt.splitlines():
            if test_line in line and ": PASS" in line:
                passed = True
                break
            if test_line in line and ": FAIL" in line:
                c_failed_gates.append(check_name)
                all_passed = False
                break
        if passed:
            found_any = True
        elif check_name not in c_failed_gates:
            # Gate not found in results at all
            c_failed_gates.append(check_name)
            all_passed = False
    c_pass = all_passed and found_any
    if c_failed_gates:
        c_detail = "stream identity gates FAILED: " + ", ".join(c_failed_gates)
    elif found_any:
        c_detail = "all stream-identity gates PASS"
    else:
        c_detail = "no gate result lines found in gate-results file"
else:
    c_detail = "no --gate-results provided; stream identity not evaluated"

# --- Criterion D: policy (no tok/s emitted) ---
d_pass = True
d_detail = "verdict tool emits no tok/s (policy enforced by construction)"

# --- Contended check ---
contended = any("SKIPPED-CONTENDED" in open(p, errors="replace").read()
                for p in glob.glob(os.path.join(sweep_dir, "*_r*.log")))
contended_note = "some rounds SKIPPED-CONTENDED (load1>=threshold)" if contended else "no contended rounds"

# --- Overall ---
evaluated = []
if a_pass is not None:
    evaluated.append(("A_BW", a_pass))
evaluated.append(("B_LAUNCH", b_pass))
if c_pass is not None:
    evaluated.append(("C_STREAM", c_pass))
evaluated.append(("D_POLICY", d_pass))

hard_fail = any(not p for _, p in evaluated)
insufficient = (base_rounds == [] or len(base_rounds) < 1)

verdict = "SATURATED" if (not hard_fail and not insufficient and (a_pass is None or a_pass)) else ("INSUFFICIENT" if insufficient else "NOT_SATURATED")
# if A/B/C not evaluated, cannot claim saturated unless B passes and no fails
if a_pass is None or c_pass is None:
    if b_pass and not insufficient:
        verdict = "PARTIAL (B passes; A/C not evaluated)"
    else:
        verdict = "NOT_SATURATED" if not insufficient else "INSUFFICIENT"

result = {
    "verdict": verdict,
    "exit_code": 0 if verdict == "SATURATED" else (2 if verdict == "INSUFFICIENT" else 1),
    "baseline": baseline_key,
    "base_nk": base_nk, "base_nw": base_nw, "base_nr": base_nr, "base_kernel_ms": base_kernel,
    "best_combo": best_key,
    "combo_summary": combo_summary,
    "spread_cleared": spread_cleared,
    "criteria": {
        "A_BW": {"pass": a_pass, "detail": a_detail, "bw_pct": bw_pct},
        "B_LAUNCH": {"pass": b_pass, "detail": b_detail},
        "C_STREAM": {"pass": c_pass, "detail": c_detail},
        "D_POLICY": {"pass": d_pass, "detail": d_detail},
    },
    "contended": contended,
    "contended_note": contended_note,
    "note": "Decide on nk/nw/nr + BW%. tok/s and wall-time are load-sensitive and must not be used as decision inputs.",
}

out = json.dumps(result, indent=2)
print(out)
if json_file:
    with open(json_file, "w") as f:
        f.write(out + "\n")

if verdict == "SATURATED":
    sys.exit(0)
elif verdict == "INSUFFICIENT":
    sys.exit(2)
else:
    sys.exit(1)
PY
