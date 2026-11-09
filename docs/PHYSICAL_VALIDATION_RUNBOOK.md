# Physical Validation Runbook — 2× Intel Arc Pro B580 Hardware Saturation

**Target:** Qwen 3.8 27B INT2 at TP=2 on 2× Intel Arc Pro B580  
**State:** Software complete (all container audits pass), hardware validation pending  
**Operator action required:** Execute Steps 0–8 on physical B580 hardware  
**Container execution:** NOT possible — no GPU, no `sycl-ls`, no physical B580 hardware

---

## 0. Hardware Target Reconciliation (Read First)

`intfer` is exclusively engineered for **2× Intel Arc Pro B580** GPUs via Intel oneAPI
SYCL / Level-Zero / XMX `joint_matrix` / DPAS intrinsics.

**AMD Radeon RX 580 is NOT a supported target.** The RX 580 (GCN/Polaris
architecture, ROCm/HIP stack) shares zero code paths with this codebase.
Bridging them requires a greenfield AMD ROCm/HIP port — not a continuation
of `intfer`.

If your standing goal references AMD RX 580, it must be formally updated to
**2× Intel Arc Pro B580** before physical validation can proceed.

---

## 1. Pre-Flight (Run This First — Single Command)

```bash
bash scripts/tools/preflight_hardware_validation.sh
```

This single script checks all prerequisites and exits 0 only when everything is
ready. It verifies:

| Check | What it validates |
|-------|------------------|
| oneAPI environment | `sycl-ls` on PATH, or `/opt/intel/oneapi/setvars.sh` exists |
| GPU detection | >= 2 GPUs via `sycl-ls`, B580 identified |
| Box state | `load1 < 2` (quiet box) |
| Build artifact | `build/examples/intfer_cli/intfer_cli` exists and is executable |
| Model file | 27B INT2 model at `INTFER_MODEL` path |
| Memory bounds | `check_memory_bounds.sh` passes |
| Diagnostic telemetry | `parse_diagnostic_telemetry.sh` passes |
| Gate syntax | All `test_*.sh` + `gate_inventory.sh` pass `bash -n` |
| Tool syntax | `hardware_saturation_verdict.sh`, `knob_sweep.sh` pass `bash -n` |

If any check fails, remediate before proceeding. On a contended box
(`load1 >= 2`), wall-time results will be `SKIPPED-CONTENDED` — counters
(nk/nw/nr) are still load-immune and collectable.

---

## 2. Prerequisites Checklist (Manual Verification)

Complete all items before running the acceptance pipeline:

- [ ] **Hardware**: 2× Intel Arc Pro B580 GPUs confirmed via `sycl-ls`
- [ ] **Box state**: `load1 < 2` sustained (check with `uptime`)
- [ ] **oneAPI**: `source /opt/intel/oneapi/setvars.sh --force`
- [ ] **Build**: `cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON && make`
- [ ] **Model**: `/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer` present (~18 GB)
- [ ] **Profile flag**: `INTFER_PROFILE_GPU=1` on every run

---

## 3. Baseline Reference Values (Load-Insensitive Counters)

These counter baselines are measured on TP=2 decode at 27B. Operator A/B
results must be compared against these counters, **never against tok/s**.

| Metric | Per-token per-device | Source |
|--------|---------------------|--------|
| nk | 977 | `docs/next_plan.md` §2, 65-token measurement |
| nw | 977 | same |
| nr | 252 | same |
| kernel ms | 253 | `docs/next_plan.md` §2 |
| submit ms | 93 | `docs/next_plan.md` §2 |
| waitblock ms | 128 | `docs/next_plan.md` §2 |
| transfers ms | ~92 | `docs/next_plan.md` §2 |
| Quiet-box ceiling | ~2.8 tok/s | `docs/next_plan.md` §1 |

---

## 4. Step-by-Step Execution

### Step 0: Pre-Flight

```bash
bash scripts/tools/preflight_hardware_validation.sh
```

Exit code 0 required before proceeding.

### Step 1: Build

```bash
cd /var/home/fra/dev/intfer/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON
make -j$(nproc) examples/intfer_cli/intfer_cli
```

Verify: `build/examples/intfer_cli/intfer_cli` exists and runs.

### Step 2: Quiet-Box Verification (MANDATORY)

```bash
uptime
```

- `load1` must be `< 2` sustained for the entire run.
- If `load1 >= 2` at any point during wall-time measurement: **SKIPPED-CONTENDED**. No figure published.
- Counters (nk/nw/nr) are load-immune and can still be collected.

### Step 3: Diagnostic Telemetry

```bash
bash scripts/telemetry/parse_diagnostic_telemetry.sh > diagnostic_telemetry.txt
cat diagnostic_telemetry.txt
```

Verify: both B580 GPUs listed with Level-Zero/OpenCL backends.

### Step 4: Stream-Identity Gates (BEFORE any perf claim)

```bash
bash scripts/gates/test_cpu_parity.sh       # PASS required
bash scripts/gates/test_oracle_equiv.sh     # PASS required
bash scripts/gates/test_gguf_roundtrip.sh   # PASS required
bash scripts/gates/test_ga64_recip.sh       # PASS required
bash scripts/gates/test_rowpair_equiv.sh    # PASS required
bash scripts/gates/test_ksplit_contract.sh  # PASS required
bash scripts/gate_inventory.sh              # 20 PASS, 0 PARTIAL, 0 SKIPPED
```

All must PASS. Stream identity must be bit-identical between baseline and flag-on runs.

### Step 5: Knob-Sweep A/B (Three Geometry Knobs)

```bash
scripts/knob_sweep.sh /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer 2
```

This sweeps a Cartesian product over:

| Knob | Shipped default | Test values |
|------|----------------|-------------|
| `INTFER_DECODE1_WG` | kThr_val (device subgroup width) | -, 16, 64, 256 |
| `INTFER_XMX_WG` | n_tiles (one WG per tile) | -, 16 |
| `INTFER_LA_CONV_PREP_WG` | shipped value | -, 64 |

Output: `build/knob_sweep_<timestamp>/sweep_table.txt`

The script:
1. Runs baseline (all knobs unset) first
2. Runs each combo for N paired rounds
3. Parses `[GPU profile @decode]` line for nk/nw/nr (load-insensitive)
4. Applies spread-floor rule: a delta must CLEAR max spread of both arms across >= 2 paired rounds
5. Records `matrix_engines` verdict per round
6. Never prints or quotes tok/s

Env overrides:
- `INTFER_BUILD_DIR` — build tree (default `build`)
- `INTFER_QUIET_LOAD` — quiet threshold, default 2.0
- `INTFER_SWEEP_KNOBS` — override knob spec

### Step 6: Saturation Report

```bash
REP_LOG="build/knob_sweep_<timestamp>/BASELINE()_r1.log"
bash scripts/tools/saturation_report.sh "$REP_LOG"
```

Reports: Achieved GB/s, % of 456 GB/s peak, nk/nw/nr, XMX attribution. CITATION(docs/Intel Arc B580 Specs _ TechPowerUp GPU Database.html -- B580 memory bandwidth = 456 GB/s)

### Step 7: Hardware Saturation Verdict

```bash
bash scripts/tools/hardware_saturation_verdict.sh \
  --sweep-dir build/knob_sweep_<timestamp> \
  --log <profile_log> \
  --gate-results <gate_results_file> \
  --json reports/saturation_verdict.json
```

Exit codes:
- `0` = SATURATED (all criteria pass) — **GOAL FULFILLED**
- `1` = NOT SATURATED (continue knob sweep)
- `2` = INSUFFICIENT DATA (contended box, missing inputs)

### Step 8: One-Shot Acceptance Pipeline (Alternative to Steps 0–7)

```bash
bash scripts/tools/run_operator_acceptance.sh \
  --model /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer \
  --tp 2
```

This runs the full pipeline end-to-end: pre-flight, telemetry, knob sweep,
saturation report, and verdict — outputting to
`build/operator_acceptance_<timestamp>/`.

---

## 5. Acceptance Criteria (ALL Required)

Hardware saturation is CLAIMED only when ALL of the following hold on a quiet
box (load1<2 sustained):

| Criterion | Threshold | Measured by |
|-----------|-----------|-------------|
| **A: BW usage** | >= 410 GB/s per device (>= 90% of 456 GB/s peak) CITATION(docs/Intel Arc B580 Specs _ TechPowerUp GPU Database.html -- B580 memory bandwidth = 456 GB/s; 90% threshold = 410 GB/s derived) | `saturation_report.sh` / `hardware_saturation_verdict.sh --log` |
| **A: XMX matrix engines** | `matrix_engines=active` | `[xmx-attrib]` line in profile log |
| **B: nk delta** | -10% to -30% vs baseline nk | `knob_sweep.sh` sweep_table.txt |
| **B: nw delta** | -10% to -30% vs baseline nw | same |
| **B: nr delta** | -10% to -30% vs baseline nr | same |
| **C: Stream identity** | bit-identical baseline vs flag-on | `test_oracle_equiv.sh`, `test_cpu_parity.sh`, `test_http_batch.sh` |
| **D: Policy** | No tok/s emitted by verdict tool | `hardware_saturation_verdict.sh` (enforced by construction) |

### Evaluation Logic in `hardware_saturation_verdict.sh`

- Criterion A: Evaluated only if `--log` provided (BW% from roofline + profile)
- Criterion B: Always evaluated (nk/nw/nr from sweep_table.txt)
- Criterion C: Evaluated only if `--gate-results` provided (parses `<GATE> TEST: PASS` lines)
- Criterion D: Always pass (verdict tool emits no tok/s by construction)
- Overall: SATURATED if no evaluated criterion fails and baseline has usable rounds

---

## 6. Fail Conditions

| Condition | Result |
|-----------|--------|
| Any gate returns rc != 0 | FAIL |
| Stream differs between baseline and flag-on | FAIL |
| load1 >= 2 during wall-time measurement | SKIPPED-CONTENDED (no figure published) |
| BW% < 90% on quiet box | NOT SATURATED (continue knob sweep) |
| `matrix_engines != active` | XMX NOT USED (investigate) |
| No usable baseline rounds | INSUFFICIENT DATA |

---

## 7. If Saturation Is Achieved

1. Record the knob combination that achieved it
2. Record nk/nw/nr at saturation
3. Record achieved GB/s per device
4. Update `PLAN.md` and `docs/next_plan.md` with measured ceiling
5. Commit the findings atomically (one task = one commit)

**Do not claim saturation without hardware-verified counter data.**

---

## 7b. If Saturation Is NOT Achieved

1. Review the sweep_table.txt for which knob combos reduced nk/nw/nr
2. Try additional knob values via `INTFER_SWEEP_KNOBS` override
3. Re-run on a quieter box if load1 crossed the threshold
4. Record partial results and next steps

---

## 8. Multi-Device Pipeline Parallel Telemetry (Optional)

For PP deployments across multiple GPUs:

```bash
# Collect per-stage telemetry (2 stages = 2 GPUs for TP=2 PP=2)
bash scripts/telemetry/collect_pp_telemetry.sh /path/to/pp_telemetry_output 2

# Aggregate per-stage metrics into unified JSON
bash scripts/telemetry/aggregate_pp_telemetry.sh /path/to/pp_telemetry_output

# Generate hardware saturation audit summary report
python3 scripts/telemetry/audit_saturation_report.py \
  --metrics /path/to/pp_telemetry_output/pp_metrics.json \
  --output /path/to/saturation_audit_report.txt
```

---

## 9. Standing Constraints (Must Be Honored)

- Decide on `nk`/`nw`/`nr` + host buckets, **never tok/s**
- Retire wall-time benchmark queue on contended box; counters immune to load1
- No 27B loads in agent sessions; operator runs A/B
- Stream-identity gates before any perf claim
- Quiet rule: no tok/s quotes unless box load1<2 sustained
- Bisectable commits; no /tmp litter

---

## 10. Related Documents

| Document | Purpose |
|----------|---------|
| `AGENTS.md:12-28` | Hardware target specification (B580 only) |
| `PLAN.md` | Optimization backlog, standing constraints, next steps |
| `docs/HARDWARE_TARGET_RECONCILIATION.md` | Formal AMD vs B580 incompatibility record |
| `docs/operator_handoff.md` | Code-complete, hardware-gated handoff summary |
| `docs/operator_runbook.md` | Original operator runbook (superseded by this document) |
| `scripts/gate_inventory.sh` | Gate inventory (20 PASS target) |
| `scripts/checks/run_telemetry_test_suite.sh` | Master telemetry suite (18 tests) |

---

**End of runbook. Operator execution required on physical 2× Intel Arc Pro B580 hardware.**
