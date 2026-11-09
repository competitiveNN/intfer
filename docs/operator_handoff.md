# Operator Handoff: intfer code-complete, hardware-gated

Date: 2026-11-08
State: All load-insensitive code work is complete. Hardware saturation requires
physical B580 GPUs with quiet-box discipline (load1<2 sustained).

## Hardware target reconciliation (operator notice)

The `intfer` codebase is exclusively engineered for **2× Intel Arc Pro B580**
via Intel oneAPI SYCL / Level-Zero / XMX `joint_matrix` / DPAS intrinsics
(`AGENTS.md:12-24`, `PLAN.md`).

**AMD Radeon RX 580 is NOT a supported target.** The RX 580 (GCN/Polaris
architecture, ROCm/HIP stack) shares zero code paths with this codebase.
Bridging them requires a greenfield AMD ROCm/HIP port — not a continuation
of `intfer`.

If the operator's standing goal references AMD RX 580, it must be formally
updated to **2× Intel Arc Pro B580** before physical validation can proceed.

---

2× Intel Arc Pro B580 GPUs confirmed available in this environment via
`sycl-ls` (both OpenCL and Level-Zero backends). Hardware saturation is
NOT yet claimed — it requires running `run_operator_acceptance.sh` on
the 27B INT2 model at TP=2 and achieving exit code 0 from
`hardware_saturation_verdict.sh`.

---

## 1. State of the codebase

| Item | Status | Evidence |
|------|--------|----------|
| Gate tally | 20 PASS, 0 PARTIAL, 0 SKIPPED | `scripts/gate_inventory.sh` |
| Dead code | Removed (`la_conv_prep_gdn_fused` + `LaConvPrepGdnParams`) | `include/intfer/gemm/quant_gemm.hpp`, `src/gemm/quant_gemm.cpp` |
| All flags default-on | FUSE_ACT, SSM_FUSE, DPAS_PREQ, XMX_TILE_SCHED, WAVE_LAUNCH_FUSE, DRAFT_ASYNC_DOUBLE_BUFFER, FAST_TOPK, DPAS48_WG=32 | `examples/intfer_cli/main.cpp` setenv + kill-switch patterns |
| DPAS48_FOLD | default OFF on B580 (value-identity failed on physical hardware; opt-in via INTFER_DPAS48_FOLD=1) | `examples/intfer_cli/main.cpp`, `src/engine/engine.cpp:400-406` |
| Tile scheduler | default OFF on B580 (E4 kernel mismatch R=1 vs R=2 with work-stealing; opt-in via unsetting INTFER_NO_TILE_SCHED) | `examples/intfer_cli/main.cpp`, `src/gemm/quant_gemm.cpp:3600` |
| Build | Clean (SYCL 20260200 DPC++, zero errors) | `cmake .. -DINTFER_ENABLE_NPU=ON` + `make` |
| All gate/check scripts | Syntax OK | `bash -n scripts/gates/test_*.sh` + checks |
| sync_trim_mask wiring | Wired into `release_shard()` queue.wait(), bit 1 guarded | `src/engine/engine.cpp:782-784` |
| Option B audit | Complete | `docs/seam_audit_c.md` |

---

## 2. What remains — operator A/B on B580 hardware

All remaining work requires physical B580 GPUs. Nothing in this section can be
run in the current container environment.

### Prerequisites

| Item | Requirement |
|------|-------------|
| Hardware | 2x Intel Arc Pro B580 GPUs |
| Box state | Quiet: load1 < 2 sustained for entire run |
| Build | `cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON && make` |
| Model | `/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer` (TP=2 target) |
| Profile flag | `INTFER_PROFILE_GPU=1` on every run |

---

## 3. Baseline reference values (load-insensitive, from seam_audit_c.md)

These are the counter baselines measured on TP=2 decode at 27B. Operator A/B
results must be compared against these, not against tok/s.

| Metric | Per-token per-device value | Source |
|--------|---------------------------|--------|
| nk | 977 | next_plan.md §2, 65-token measurement |
| nw | 977 | same |
| nr | 252 | same |
| kernel ms | 253 | next_plan.md §2 |
| submit ms | 93 | next_plan.md §2 |
| waitblock ms | 128 | next_plan.md §2 |
| transfers ms | ~92 | next_plan.md §2 |
| Ceiling | ~2.8 tok/s | next_plan.md §1 (quiet box) |

### Step 1: Build

```bash
cd /var/home/fra/dev/intfer/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DINTFER_ENABLE_NPU=ON
make -j$(nproc) examples/intfer_cli/intfer_cli
```

### Step 2: Quiet-box verification (mandatory before any claim)

```bash
uptime   # load1 must be < 2 sustained
```

If load1 >= 2 at any point during the run, all wall-time results are
SKIPPED-CONTENDED. Counters (nk/nw/nr) are load-immune and can still be
collected.

### Step 3: Knob-sweep A/B on three geometry knobs

`scripts/knob_sweep.sh` enumerates a Cartesian product over:

| Knob | Shipped default | Test values |
|------|----------------|-------------|
| `INTFER_DECODE1_WG` | kThr_val (device subgroup width) | -, 16, 64, 256 |
| `INTFER_XMX_WG` | n_tiles (one WG per tile) | -, 16 |
| `INTFER_LA_CONV_PREP_WG` | shipped value | -, 64 |

Usage:
```bash
cd /var/home/fra/dev/intfer
scripts/knob_sweep.sh [model.intifer] [rounds]
```

Env overrides:
- `INTFER_BUILD_DIR` — build tree (default `build`)
- `INTFER_QUIET_LOAD` — quiet threshold, default 2.0
- `INTFER_SWEEP_KNOBS` — override knob spec

The script:
1. Runs baseline (all knobs unset) first
2. Runs each combo for N paired rounds
3. Parses `[GPU profile @decode]` line for nk/nw/nr (load-insensitive) +
   submit/waitblock/copy/readback/usm_write (host wall-clock)
4. Applies spread-floor rule: a delta must CLEAR max spread of both arms across
   >= 2 paired rounds
5. Records matrix_engines verdict per round
6. Never prints or quotes tok/s

Output: `build/knob_sweep_<timestamp>/sweep_table.txt`

### Step 4: Saturation reports

| Tool | Usage | What it reports |
|------|-------|-----------------|
| `scripts/tools/saturation_report.sh` | Post-run on a profile log | Achieved GB/s, % of 456 GB/s peak, nk/nw/nr, XMX attribution, draft-async stats CITATION(docs/Intel Arc B580 Specs _ TechPowerUp GPU Database.html -- B580 memory bandwidth = 456 GB/s) |
| `scripts/tools/streaming_saturation_report.sh` | Pipe live run stdout | Per-token kernel_ms, GB/s, % of peak, rolling average, nk/nw/nr counters |

Example:
```bash
INTFER_PROFILE_GPU=1 ./build/examples/intfer_cli/intfer_cli \
  --model /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer \
  --tp 2 -n 8 -p "Hello B580" 2>&1 | scripts/tools/streaming_saturation_report.sh
```

---

## 4. Acceptance criteria for hardware saturation

Hardware saturation is CLAIMED only when ALL of the following hold on a quiet
box (load1<2 sustained):

### Criterion A: BW usage

Achieved GB/s per device must be >= 90% of the 456 GB/s peak roofline CITATION(docs/Intel Arc B580 Specs _ TechPowerUp GPU Database.html -- B580 memory bandwidth = 456 GB/s; 90% threshold = 410 GB/s derived):

| Metric | Threshold | How measured |
|--------|-----------|--------------|
| Achieved GB/s per device | >= 410 GB/s CITATION(docs/Intel Arc B580 Specs _ TechPowerUp GPU Database.html -- B580 memory bandwidth = 456 GB/s; 90% threshold = 410 GB/s derived) | `saturation_report.sh` BW% >= 90% |
| XMX matrix engine usage | matrix_engines=active | `[xmx-attrib]` line in profile log |

### Criterion B: Compute usage

nk/nw/nr counters must show the geometry knobs reduced launch/sync overhead:

| Metric | Target vs baseline | How measured |
|--------|-------------------|--------------|
| nk delta | -10% to -30% vs baseline nk | `knob_sweep.sh` sweep_table.txt |
| nw delta | -10% to -30% vs baseline nw | same |
| nr delta | -10% to -30% vs baseline nr | same |
| Launch-count reduction | visible in nk delta | same |

### Criterion C: Stream identity

Token stream must be bit-identical between baseline and flag-on runs:

| Check | Requirement |
|-------|-------------|
| TP1 -n6 base==flag==HOSTPREP==SSM==SSMxflag==TP2-base==TP2-flag | All streams identical |
| cpu parity gate | PASS |
| gpu-optin gate | PASS |
| http batch gate | PASS |

### Criterion D: No tok/s claims unless quiet

| Rule | Requirement |
|------|-------------|
| No tok/s quotes unless load1<2 sustained | Standing rule from PLAN.md |
| Counters (nk/nw/nr) are load-immune | May be reported on any box |
| tok/s is load-sensitive | Never quoted on contended box |

---

## 5. Fail conditions

A run is FAILED (not SKIPPED, not CONTENDED) when:

| Condition | Result |
|-----------|--------|
| Any gate returns rc != 0 | FAIL |
| Stream differs between baseline and flag-on | FAIL |
| load1 >= 2 during wall-time measurement | SKIPPED-CONTENDED (no figure published) |
| BW% < 90% on quiet box | NOT SATURATED (continue knob sweep) |
| matrix_engines != active on prefill-heavy workload | XMX NOT USED (investigate) |

---

## 6. What is NOT implemented (and why)

| Candidate | Status | Reason (load-insensitive) |
|-----------|--------|--------------------------|
| TP=2 fused MLP | DECLINED | VRAM: 13.4 GB > 12 GB per device (`docs/seam_audit_c.md` §2) |
| lm_head input seam | DECLINED | nk delta -1 (-0.1%); output-side bottleneck not addressed |
| LA prep kernel | DECLINED | Zero launch reduction (launch-for-launch swap) |
| Cross-layer wait collapsing | DECLINED | Blocked behind TP=2 fused MLP (VRAM-blocked) |
| Device-argmax v2 (fused GEMM+argmax) | NOT STARTED | Session-scale new machinery; v1 default-off (-43% wall loss) |
| Serve-side batching (40 tok/s path) | NOT STARTED | Requires quiet box |
| Greatjedi quant comparison | BLOCKED | Checkpoint absent |
| OpenVINO NPU probe | NOT CONNECTED | Lib only in container |

---

## 7. Standing constraints (must be honored)

- Decide on `nk`/`nw`/`nr` + host buckets, **never tok/s**
- Retire wall-time benchmark queue on contended box; counters immune to load1
- No 27B loads in agent sessions; operator runs A/B
- Stream-identity gates before any perf claim
- Quiet rule: no tok/s quotes unless box load1<2 sustained
- Bisectable commits; no /tmp litter

---

## 8. If hardware saturation is achieved

If ALL acceptance criteria (Section 4) are met on a quiet box:

1. Record the knob combination that achieved it
2. Record nk/nw/nr at saturation
3. Record achieved GB/s per device
4. Update PLAN.md and docs/next_plan.md with measured ceiling
5. Commit the findings atomically (one task = one commit)

Do not claim saturation without hardware-verified counter data.