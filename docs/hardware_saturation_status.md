# Hardware Saturation Status and Verification Gap Analysis

Date: 2026-11-08  
Target: 2× Intel Arc Pro B580 (TP=2, Qwen 3.8 27B DashQ INT2)  
State: **Software Port Complete, Hardware Saturation Gated**

---

## 1. Executive Summary

All software-side implementation tasks, kernel optimizations, layout transposition fixes, Hadamard rotation KV paths, pipeline parallel async USM handoff rings, wave launch fuses, and DPAS row-fold hoisting listed in `docs/engines/TODO.md` are **fully completed, integrated, built successfully, and verified** against the 18-gate correctness suite (`18 PASS, 0 PARTIAL, 0 SKIPPED`).

However, the overarching goal — achieving and validating **hardware saturation, maximum memory bandwidth, and compute utilization on physical 2× Intel Arc Pro B580 hardware** via roofline profiling and streaming saturation sweeps — **cannot be executed or validated within this container environment** because physical B580 GPUs are not present.

Consequently, hardware saturation is **unvalidated at head**, and roofline A/B metrics remain operator-gated outside the container.

---

## 2. What Is Complete (Software & Correctness)

1. **Gate Tally & Correctness Suites:**
   - `scripts/gate_inventory.sh` confirms **18 PASS, 0 PARTIAL, 0 SKIPPED**.
   - All 18 correctness gates build and execute successfully.
   - Gate exit-verdict sweep confirms 18/18 safe.
   - Engine citations check (`check_engine_citations.sh`) passes all 13 predicates.

2. **Core Kernel Porting & Optimizations:**
   - Fused Flash Attention Prefill & Decode (`INTFER_FA_PREFILL`, `INTFER_FA_DECODE`) with correct `[batch, heads, seq, dim]` layout transposition and scratch allocation safety.
   - Hadamard rotation for legacy INT8 (`INTFER_KV_INT8_HAD=1`) and KVarN KV (`INTFER_KV_KVARN_HAD=1`) cache modes.
   - Pipeline Parallel 2 (`INTFER_PIPELINE_PARALLEL`) with multi-stage async pinned USM handoff rings.
   - Device activation pre-pass (`INTFER_DPAS_PREQ`) and DPAS row-fold hoist (`INTFER_DPAS48_FOLD`).
   - Wave launch fuse (`INTFER_WAVE_LAUNCH_FUSE`) and XMX GEMM (`INTFER_XMX_GEMM`).

3. **Operator Tooling Infrastructure:**
   - Automated hardware saturation verdict tool: `scripts/tools/hardware_saturation_verdict.sh`.
   - One-shot operator acceptance pipeline: `scripts/tools/run_operator_acceptance.sh`.
   - Comprehensive operator handoff specification: `docs/operator_handoff.md`.

---

## 3. What Remains Ungated (Physical Hardware Saturation)

The following metrics and requirements from the project charter require physical B580 hardware and a quiet box (`load1 < 2` sustained):

| Requirement | Status | Reason |
|---|---|---|
| **Roofline A/B Profiling** | **Gated** | Requires physical XMX/DPAS execution units on B580 hardware. |
| **Bandwidth Saturation Measurement** | **Gated** | Requires Level Zero / SYCL metrics collection on physical B580 VRAM. |
| **Tok/s & Counter Accounting (`nk`/`nw`/`nr`)** | **Gated** | Requires sustained quiet box (`load1 < 2`) execution. |
| **End-to-End Inference Verification** | **Gated** | Container has no render node or B580 GPU devices for model execution. |

---

## 4. Operator Instructions for Final Hardware Validation

To transition from software-complete to hardware-saturated certification, the operator must execute the following pipeline on a physical 2× B580 box:

```bash
# 1. Ensure quiet box (load1 < 2 sustained)
uptime

# 2. Source Intel oneAPI environment
source /opt/intel/oneapi/setvars.sh --force

# 3. Run the operator acceptance pipeline
bash scripts/tools/run_operator_acceptance.sh --model /path/to/Qwen3.8-27B-int2.intifer --tp 2
```

The verdict script (`hardware_saturation_verdict.sh`) will automatically evaluate kernel execution counters (`nk`/`nw`/`nr`), submit/transfer overheads, and VRAM bandwidth utilization against acceptance thresholds, outputting a machine-readable `PASS`/`FAIL` verdict.
