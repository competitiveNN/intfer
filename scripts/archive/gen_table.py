#!/usr/bin/env python3
import os, re, glob, statistics

LOGDIR = "/var/home/fra/dev/intfer/build/knob_sweep_20261102T100556Z"
OUTFILE = os.path.join(LOGDIR, "sweep_table.txt")

# Collect unique combo labels
combos = set()
for f in os.listdir(LOGDIR):
    if f.endswith(".log"):
        name = f
        for r in ["_r1.log", "_r2.log", "_r3.log"]:
            name = name.replace(r, "")
        combos.add(name)

sorted_combos = ["BASELINE()"] + sorted(c for c in combos if c != "BASELINE()")

def extract_field(line, field):
    patterns = {
        "kernel": r'kernel=([0-9.]+)ms',
        "submit": r'submit=([0-9.]+)ms',
        "waitblock": r'waitblock=([0-9.]+)ms',
        "rebuild": r'rebuild=([0-9.]+)ms',
        "usm_write": r'usm_write=([0-9.]+)ms',
        "readback": r'readback=([0-9.]+)ms',
        "copy": r'copy=([0-9.]+)ms',
        "nk": r'nk=([0-9]+)',
        "nw": r'nw=([0-9]+)',
        "nr": r'nr=([0-9]+)',
    }
    m = re.search(patterns[field], line)
    return m.group(1) if m else ""

def get_mex(logfile):
    with open(logfile) as f:
        for line in f:
            if "[xmx-attrib]" in line:
                m = re.search(r'matrix_engines=([a-z-]+)', line)
                return m.group(1) if m else "missing"
    return "missing"

def median(vals):
    if not vals:
        return "-"
    nums = [float(v) for v in vals]
    return statistics.median(nums)

lines = []
lines.append("knob_sweep: model=/var/home/fra/data/models/intfer/Qwen3.8-27B-int2-v2.intifer rounds=3 build=/var/home/fra/dev/intfer/build")
lines.append("knobs: INTFER_WAVE_LAUNCH_FUSE:-,1|INTFER_DECODE1_WG:-,16|INTFER_XMX_WG:-,16|INTFER_LA_CONV_PREP_WG:-,64")
lines.append("baseline: ")
lines.append("")
lines.append(f"{'combo':<34s} {'kernel':>8s} {'submit':>8s} {'waitblock':>8s} {'rebuild':>8s} {'usm_write':>8s} {'readback':>8s} {'copy':>8s} {'nk':>8s} {'nw':>8s} {'nr':>8s} {'matrix_engines':>14s}")
lines.append(f"{'----------':<34s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------':>8s} {'--------------':>14s}")

# Store baseline values for delta computation
baseline_values = {}

for combo in sorted_combos:
    k_vals, s_vals, wb_vals, rb_vals, uw_vals, rbc_vals, cp_vals = [], [], [], [], [], [], []
    nk_vals, nw_vals, nr_vals, mex_vals = [], [], [], []
    usable = 0

    for round in [1, 2, 3]:
        logfile = os.path.join(LOGDIR, f"{combo}_r{round}.log")
        if not os.path.exists(logfile):
            continue
        with open(logfile) as f:
            prof_line = None
            for line in f:
                if "[GPU profile @decode]" in line:
                    prof_line = line.strip()
                    break
        if not prof_line:
            continue

        k_vals.append(extract_field(prof_line, "kernel"))
        s_vals.append(extract_field(prof_line, "submit"))
        wb_vals.append(extract_field(prof_line, "waitblock"))
        rb_vals.append(extract_field(prof_line, "rebuild"))
        uw_vals.append(extract_field(prof_line, "usm_write"))
        rbc_vals.append(extract_field(prof_line, "readback"))
        cp_vals.append(extract_field(prof_line, "copy"))
        nk_vals.append(extract_field(prof_line, "nk"))
        nw_vals.append(extract_field(prof_line, "nw"))
        nr_vals.append(extract_field(prof_line, "nr"))
        mex_vals.append(get_mex(logfile))
        usable += 1

    if usable == 0:
        lines.append(f"{combo:<34s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>14s}")
        continue

    k_med = median(k_vals)
    s_med = median(s_vals)
    wb_med = median(wb_vals)
    rb_med = median(rb_vals)
    uw_med = median(uw_vals)
    rbc_med = median(rbc_vals)
    cp_med = median(cp_vals)
    nk_first = nk_vals[0]
    nw_first = nw_vals[0]
    nr_first = nr_vals[0]
    mex_first = mex_vals[0]

    lines.append(f"{combo:<34s} {k_med:>8.1f} {s_med:>8.1f} {wb_med:>8.1f} {rb_med:>8.1f} {uw_med:>8.1f} {rbc_med:>8.1f} {cp_med:>8.1f} {nk_first:>8s} {nw_first:>8s} {nr_first:>8s} {mex_first:>14s}")

    if combo == "BASELINE()":
        baseline_values["kernel"] = k_med
        baseline_values["submit"] = s_med

    # Spread-floor deltas
    if combo != "BASELINE()" and usable >= 2:
        bk_vals, bs_vals = [], []
        bused = 0
        for r in [1, 2, 3]:
            blog = os.path.join(LOGDIR, f"BASELINE()_r{r}.log")
            if not os.path.exists(blog):
                continue
            with open(blog) as f:
                bprof = None
                for line in f:
                    if "[GPU profile @decode]" in line:
                        bprof = line.strip()
                        break
            if not bprof:
                continue
            bk_vals.append(extract_field(bprof, "kernel"))
            bs_vals.append(extract_field(bprof, "submit"))
            bused += 1

        if bused >= 2:
            bk_med = median(bk_vals)
            bs_med = median(bs_vals)
            kdelta = k_med - bk_med
            sdelta = s_med - bs_med
            lines.append(f"  vs BASELINE: kernel={kdelta:+.2f}ms submit={sdelta:+.2f}ms (usable rounds={usable})")

with open(OUTFILE, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"Table written to {OUTFILE}")
print(f"Total lines: {len(lines)}")
