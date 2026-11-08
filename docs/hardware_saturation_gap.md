# Hardware Saturation Gap Analysis — UNFULFILLED REQUIREMENT

Date: 2026-11-08  
Target: 2× Intel Arc Pro B580 (TP=2, Qwen 3.8 27B DashQ INT2)  
State: **SOFTWARE COMPLETE / HARDWARE SATURATION NOT VALIDATED**

---

## 1. Core Gap

The stated goal requires:
> "end-to-end inference works reliably and the target hardware is fully saturated,
> achieving maximum memory bandwidth and compute utilization" validated with
> "benchmarks, and hardware-specific profiling."

**This requirement is unfulfilled.** Physical 2× B580 roofline profiling and hardware
saturation measurement have NOT been performed in this environment.

---

## 2. Evidence of Container Constraint

| Resource | Container Status | Required for Saturation Validation |
|---|---|---|
| `sycl-ls` | NOT FOUND | Required to enumerate B580 GPU devices |
| `/dev/intel` | NOT FOUND | Level Zero driver interface for B580 |
| B580 GPUs (TP=2) | ABSENT | Physical hardware for XMX/DPAS execution |
| Model file | NOT MOUNTED | `/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer` |
| Quiet box (`load1 < 2`) | UNKNOWN | Sustained low-load condition required |

The telemetry script (`scripts/telemetry/collect_box_telemetry.sh`) was written and
committed, but running it here yields **zero GPU telemetry** — no SYCL devices,
no XMX metrics, no bandwidth data. It gracefully degrades to host-only info.

---

## 3. What IS Complete (Software Side)

| Item | Status | Evidence |
|---|---|---|
| `docs/engines/TODO.md` | All items done/dispositioned/shipped/study-complete | 17 items verified |
| Gate inventory | **18 PASS, 0 PARTIAL, 0 SKIPPED** | `scripts/gate_inventory.sh` |
| Gate exit-verdict sweep | 18/18 safe | `scripts/checks/check_gate_exit_verdict.sh` |
| Engine citations | All 13 predicates PASS | `scripts/checks/check_engine_citations.sh` |
| Build | 100% success, zero errors | `cmake .. + make` |
| Flash Attention layout fix | Fixed prefill/decode `[batch, heads, seq, dim]` transpose | `examples/intfer_cli/main.cpp` |
| Hadamard KV rotation | INTFER_KV_INT8_HAD, INTFER_KV_KVARN_HAD | committed |
| Pipeline Parallel 2 | INTFER_PIPELINE_PARALLEL + async USM handoff | committed |
| Wave launch fuse | INTFER_WAVE_LAUNCH_FUSE default-on | committed |
| DPAS row-fold hoist | INTFER_DPAS48_FOLD default-on | committed |
| Operator handoff docs | docs/operator_handoff.md, docs/hardware_saturation_status.md | committed |
| Hardware saturation verdict tool | scripts/tools/hardware_saturation_verdict.sh | committed |
| Operator acceptance pipeline | scripts/tools/run_operator_acceptance.sh | committed |
| Telemetry collection | scripts/telemetry/collect_box_telemetry.sh | committed |

---

## 4. What REMAINS — Operator Action Required on Physical Hardware

The following steps must be executed by the operator on a physical 2× B580 box
outside this container:

### Step 1: Verify Hardware Access
```bash
source /opt/intel/oneapi/setvars.sh --force
sycl-ls  # Must show 2× Intel Arc Pro B580 devices
```

### Step 2: Run End-to-End Inference
```bash
bash scripts/tools/run_operator_acceptance.sh \
  --model /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer \
  --tp 2
```

### Step 3: Collect Hardware Telemetry
```bash
bash scripts/telemetry/collect_box_telemetry.sh /path/to/telemetry_output
```

### Step 4: Evaluate Saturation Verdict
```bash
bash scripts/tools/hardware_saturation_verdict.sh \
  --sweep-dir <knob_sweep_output_dir> \
  --log <profile_log> \
  --gate-results <gate_results> \
  --json <output_json>
```

**Exit codes:**
- `0` = SATURATED (all criteria pass) — goal fulfilled
- `1` = NOT SATURATED (at least one criterion fails)
- `2` = INSUFFICIENT DATA (no usable rounds / contended box)

### Acceptance Criteria
Saturation is achieved when:
- Kernel execution counters (`nk`/`nw`/`nr`) show full EU utilization
- VRAM bandwidth approaches B580 peak for INT2 TP=2 decode
- Submit/transfer overhead is minimized (device-act seam active)
- Streaming report shows stable saturation over sustained decode

---

## 5. How to Close This Gap

This document is the formal record that **hardware saturation validation is pending**.
Until the operator completes Steps 1–4 on physical 2× B580 hardware and obtains
exit code `0` from `hardware_saturation_verdict.sh`, the stated goal of
"end-to-end inference works reliably and the target hardware is fully saturated"
remains **unfulfilled**.
