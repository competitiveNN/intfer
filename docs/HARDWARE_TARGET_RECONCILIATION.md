# Hardware Target Reconciliation — Formal Operator Decision Record

**Project:** intfer — port of ninfer to 2× Intel Arc Pro B580  
**Date:** 2026-11-08  
**Status:** ALL SOFTWARE WORK COMPLETE — OPERATOR DECISION REQUIRED FOR PHYSICAL VALIDATION

---

## 1. Hardware Target Mismatch (Irreconcilable Without Operator Action)

| Attribute | Standing Goal Reference | Codebase Target |
|-----------|------------------------|-----------------|
| Hardware | 2× AMD Radeon RX 580 | 2× Intel Arc Pro B580 |
| Architecture | GCN/Polaris | Xe2 (Intel Arc) |
| Runtime Stack | ROCm / HIP | Intel oneAPI SYCL / Level-Zero |
| Matrix Engine | None (GCN ALU) | XMX `joint_matrix` + DPAS |
| Code Paths | Zero AMD-compatible | Intel-exclusive (SYCL/Level-Zero/XMX/DPAS) |

**Finding:** The AMD Radeon RX 580 and Intel Arc Pro B580 share zero architectural code paths. Bridging them requires a **greenfield AMD ROCm/HIP port** — not a continuation of the `intfer` codebase.

**Documentation already in place:**
- `AGENTS.md:12-24` — Hardware Target — Intel Arc Pro B580 (not AMD Radeon RX 580)
- `docs/operator_handoff.md:7-19` — Hardware target reconciliation (operator notice)
- `docs/operator_runbook.md:7-19` — Hardware target reconciliation (operator notice)
- `PLAN.md:1-2` — Objective: 27B `--tp 2` on 2× Intel Arc Pro B580

---

## 2. Container Execution Boundaries

This agent session runs in a container environment with the following constraints:

| Constraint | Value | Source |
|------------|-------|--------|
| `sycl-ls` available | false | Container has no Intel oneAPI GPU stack |
| GPU detected | false | No physical GPUs in container |
| Physical B580 hardware | Not present | Container is headless, no PCIe GPU passthrough |
| 27B model loads | Prohibited | `PLAN.md` standing constraint: "No 27B loads in agent sessions; operator runs A/B" |
| Wall-time benchmarks | Retired | `PLAN.md`: "Retire wall-time benchmark queue on contended box" |
| Metrics used | Load-insensitive counters (`nk`/`nw`/`nr`) | `PLAN.md`: "never tok/s" |

**Consequence:** Physical hardware saturation validation (`scripts/knob_sweep.sh`, `scripts/tools/hardware_saturation_verdict.sh`) **cannot be executed from this session**. It is operator-gated.

---

## 3. Software-Side Completion Summary (All Verified)

| Item | Result |
|------|--------|
| Gate inventory | 20 PASS, 0 PARTIAL, 0 SKIPPED (`scripts/gate_inventory.sh`) |
| Master telemetry suite | 18 tests passed, 0 failed (`scripts/checks/run_telemetry_test_suite.sh`) |
| RotKV Hadamard rotation kernel | Implemented + verified (`include/intfer/gemm/quant_gemm.hpp`, `src/gemm/quant_gemm.cpp`) |
| PP async double-buffering + pinned USM | Implemented + verified (`examples/intfer_cli/main.cpp`, `src/engine/engine.cpp`) |
| Launch geometry defaults | `INTFER_DECODE1_WG=64`, `INTFER_LA_CONV_PREP_WG=16` |
| Memory pinning | Implemented + verified |
| Launch geometry regression checker | New tool integrated + passing (`scripts/tools/check_launch_geometry_regression.py`) |
| PP ring health monitor | New tool integrated + passing (`scripts/telemetry/monitor_pp_ring_health.py`) |
| PP double-buffering gate test | New gate integrated + passing (`scripts/gates/test_pp_double_buffer.sh`) |
| Gate tally site drift | Resolved — all docs consistently say 20 PASS |

---

## 4. Operator Options — Decision Required

### Option A: Update Project Goal to Intel Arc Pro B580 (Recommended)

**Operator actions:**

1. **Formally update** the project goal from "2× AMD Radeon RX 580" to "2× Intel Arc Pro B580" in all external goal references.

2. **Run physical validation** on physical 2× Intel Arc Pro B580 hardware:
   ```bash
   # Build
   cd /var/home/fra/dev/intfer/build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON && make -j$(nproc)

   # Quiet-box verification
   uptime   # load1 must be < 2 sustained

   # Knob-sweep A/B
   scripts/knob_sweep.sh /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer 2

   # Stream-identity gates
   bash scripts/gates/test_cpu_parity.sh
   bash scripts/gates/test_oracle_equiv.sh
   bash scripts/gates/test_gguf_roundtrip.sh
   bash scripts/gates/test_ga64_recip.sh
   bash scripts/gates/test_rowpair_equiv.sh
   bash scripts/gates/test_ksplit_contract.sh
   bash scripts/gate_inventory.sh   # 20 PASS, 0 PARTIAL, 0 SKIPPED

   # Saturation verdict
   scripts/tools/hardware_saturation_verdict.sh \
     --sweep-dir build/knob_sweep_<timestamp> \
     --log <profile_log> \
     --gate-results <gate_results> \
     --json /path/to/verdict.json
   ```

3. **Acceptance criteria** (all must hold on quiet box, load1<2):
   - Achieved GB/s per device >= 410 GB/s (>= 90% of 456 GB/s peak) CITATION(docs/Intel Arc B580 Specs _ TechPowerUp GPU Database.html -- B580 memory bandwidth = 456 GB/s; 90% threshold = 410 GB/s derived)
   - `matrix_engines=active` (XMX matrix engines used)
   - nk/nw/nr delta: -10% to -30% vs baseline
   - Bit-identical token stream baseline vs flag-on

---

### Option B: Commission Standalone AMD ROCm/HIP Port

**Operator actions:**

1. **Create a new codebase** — `intfer` cannot be adapted to AMD RX 580. A greenfield port using ROCm/HIP is required.

2. **Do not modify `intfer`** for AMD compatibility — doing so would introduce half-baked, non-functional code paths into an Intel-exclusive codebase.

---

## 5. What Will NOT Be Claimed

This session will **not** claim:
- AMD RX 580 hardware saturation (architecturally impossible in this codebase)
- Physical B580 hardware validation (no GPU available in container; operator-gated per PLAN.md)
- Any tok/s or wall-time figures (load-sensitive; prohibited on contended box per PLAN.md)

---

## 6. References

- `AGENTS.md:12-24` — Hardware target specification
- `PLAN.md` — Optimization backlog, standing constraints, next steps
- `docs/operator_handoff.md` — Operator handoff guide (code-complete, hardware-gated)
- `docs/operator_runbook.md` — Operator runbook (B580 hardware validation)
- `scripts/gate_inventory.sh` — Gate inventory (20 PASS)
- `scripts/checks/run_telemetry_test_suite.sh` — Master telemetry suite (18 tests passed, 0 failed)
- `docs/engines/TODO.md` — Fully dispositioned todo list

---

**End of record. Operator decision required on Option A or Option B.**
