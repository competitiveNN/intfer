# Operator Runbook: 2× Intel Arc Pro B580 Hardware Validation

Target: Qwen 3.8 27B INT2 at TP=2 on 2× Intel Arc Pro B580
State: Software complete, hardware validation pending
Date: 2026-11-08

---

## Pre-Flight Checklist

Complete all items before running the acceptance pipeline.

- [ ] **Hardware**: 2× Intel Arc Pro B580 GPUs confirmed via `sycl-ls`
- [ ] **Box state**: `load1 < 2` sustained (check with `uptime`)
- [ ] **Build**: `cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON && make`
- [ ] **Model**: `/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer` present
- [ ] **Environment**: `source /opt/intel/oneapi/setvars.sh --force`

---

## Step 1: Build

```bash
cd /var/home/fra/dev/intfer/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON
make -j$(nproc) examples/intfer_cli/intfer_cli
```

Verify: `build/examples/intfer_cli/intfer_cli` exists and runs.

---

## Step 2: Quiet-box Verification (MANDATORY)

```bash
uptime
```

- `load1` must be `< 2` sustained for the entire run.
- If `load1 >= 2` at any point during wall-time measurement: **SKIPPED-CONTENDED**. No figure published.
- Counters (nk/nw/nr) are load-immune and can still be collected.

---

## Step 3: Run Telemetry Collection

```bash
bash scripts/telemetry/collect_box_telemetry.sh /path/to/telemetry_output
```

Verify: `telemetry_output/sycl_devices.txt` lists both B580 GPUs.

---

## Step 4: Run Knob-Sweep A/B

```bash
scripts/knob_sweep.sh /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer 2
```

This sweeps three geometry knobs (INTFER_DECODE1_WG, INTFER_XMX_WG, INTFER_LA_CONV_PREP_WG).
Output: `build/knob_sweep_<timestamp>/sweep_table.txt`

Env overrides:
- `INTFER_BUILD_DIR` — build tree (default `build`)
- `INTFER_QUIET_LOAD` — quiet threshold, default 2.0
- `INTFER_SWEEP_KNOBS` — override knob spec

---

## Step 5: Stream-Identity Gates

Run these BEFORE any perf claim:

```bash
bash scripts/gates/test_cpu_parity.sh       # PASS required
bash scripts/gates/test_oracle_equiv.sh     # PASS required
bash scripts/gates/test_gguf_roundtrip.sh   # PASS required
bash scripts/gates/test_ga64_recip.sh       # PASS required
bash scripts/gates/test_rowpair_equiv.sh    # PASS required
bash scripts/gates/test_ksplit_contract.sh  # PASS required
bash scripts/gate_inventory.sh              # 18 PASS, 0 PARTIAL, 0 SKIPPED
```

---

## Step 6: Operator Acceptance Pipeline

```bash
bash scripts/tools/run_operator_acceptance.sh \
  --model /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer \
  --tp 2
```

This runs end-to-end inference on the 27B INT2 model at TP=2.

---

## Step 7: Saturation Verdict

```bash
bash scripts/tools/hardware_saturation_verdict.sh \
  --sweep-dir build/knob_sweep_<timestamp> \
  --log <profile_log> \
  --gate-results <gate_results> \
  --json /path/to/verdict.json
```

Exit codes:
- `0` = SATURATED (all criteria pass) — **GOAL FULFILLED**
- `1` = NOT SATURATED (continue knob sweep)
- `2` = INSUFFICIENT DATA (contended box, missing inputs)

---

## Acceptance Criteria (ALL required)

| Criterion | Threshold | Measured by |
|-----------|-----------|-------------|
| BW usage | >= 410 GB/s per device (>= 90% of 456 GB/s peak) | `saturation_report.sh` |
| XMX matrix engines | `matrix_engines=active` | `[xmx-attrib]` line |
| nk delta | -10% to -30% vs baseline | `knob_sweep.sh` |
| nw delta | -10% to -30% vs baseline | same |
| nr delta | -10% to -30% vs baseline | same |
| Stream identity | bit-identical baseline vs flag-on | `test_oracle_equiv.sh` |
| No tok/s unless quiet | load1<2 sustained | Standing rule |

---

## Fail Conditions

| Condition | Result |
|-----------|--------|
| Any gate returns rc != 0 | FAIL |
| Stream differs between baseline and flag-on | FAIL |
| load1 >= 2 during wall-time | SKIPPED-CONTENDED |
| BW% < 90% on quiet box | NOT SATURATED |
| matrix_engines != active | XMX NOT USED |

---

## If Saturation Is Achieved

1. Record the knob combination that achieved it
2. Record nk/nw/nr at saturation
3. Record achieved GB/s per device
4. Update PLAN.md and docs/next_plan.md with measured ceiling
5. Commit atomically (one task = one commit)

**Do not claim saturation without hardware-verified counter data.**

---

## Known Defaults (post-fix, after d770d7f)

| Flag | Default on B580 | Opt-in |
|------|----------------|--------|
| INTFER_DPAS48_FOLD | OFF | INTFER_DPAS48_FOLD=1 |
| INTFER_TILE_SCHED | OFF (INTFER_NO_TILE_SCHED=1) | unset INTFER_NO_TILE_SCHED |
| INTFER_DPAS48_WG | 32 | INTFER_DPAS48_WG=<n> |
| INTFER_WAVE_LAUNCH_FUSE | ON | INTFER_NO_WAVE_LAUNCH_FUSE=1 |
| INTFER_XMX_GEMM | ON | INTFER_NO_XMX_GEMM=1 |
| INTFER_DPAS_PREQ | ON | INTFER_NO_DPAS_PREQ=1 |

---

## Baselines (load-insensitive counters, from seam_audit_c.md)

| Metric | Per-token per-device | Source |
|--------|---------------------|--------|
| nk | 977 | next_plan.md §2 |
| nw | 977 | next_plan.md §2 |
| nr | 252 | next_plan.md §2 |
| kernel ms | 253 | next_plan.md §2 |
| submit ms | 93 | next_plan.md §2 |
| waitblock ms | 128 | next_plan.md §2 |

---
