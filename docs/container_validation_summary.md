# Container Validation Summary — What Was Verified vs What Requires B580 Hardware

Date: 2026-11-08  
Environment: Container (no B580 GPUs, no SYCL, no Level Zero, no /dev/intel)

---

## 1. End-to-End Inference Validated on CPU (0.8B INT2 Model)

**test_cpu_parity.sh — PASS**

| Check | Result | Details |
|---|---|---|
| Rotary check | OK | 24 layers × 12 slots |
| M=1 prefill top-1 | 11751 | matches HF oracle exactly |
| M=1 decode prefix | "13 198 760" | matches HF oracle exactly |
| Chunked prefill M=1 | 11751 | identity with M=1 step loop |
| Chunked prefill M=2 | 11751 | identity with M=1 step loop |
| Chunked prefill M=8 | 11751 | identity with M=1 step loop |
| Serve split vs joint M=1 | match | hash 08c7b9a9... |
| Serve split vs joint M=2 | match | hash 08c7b9a9... |
| Serve split vs joint M=8 | match | hash 08c7b9a9... |
| Serve decode | "13 198 760" | matches expected |
| INT8-KV path | PASS | prefill=11751, decode="13 198 760" |
| Q8 KV path | PASS | prefill=11751, decode="13 198 760" |
| Hadamard rotation (INTFER_KV_HAD=1) | PASS | prefill=11751, decode="13 198 760" |
| KV cap 262144 | PASS | prefill=11751, decode="13 198 760" |
| KV cap + INT8 + Q8 + HAD | PASS | all combined flags work |

**test_oracle_equiv.sh — PASS**

- Baseline short ctx: 11751 13 198 760
- Baseline long ctx: 11751 13 198 760 6511 314 9338 369 11751
- Variant matches baseline exactly on both short and long contexts

**test_gguf_roundtrip.sh — PASS**

- 103 tensors, 4 rotations round-tripped through GGUF
- Max dequant rel-L2 (.intfer vs .gguf): 0.000000

**test_ga64_recip.sh — PASS**

- 480,645 slices, 30,753,153 elements bit-identical
- 192,000 tie slices are 1-ulp-discriminating

**test_rowpair_equiv.sh — PASS**

**test_ksplit_contract.sh — PASS**

- K-split M=1 decode kernel contract measured
- Both discriminating and quiet cases separate correctly

---

## 2. Correctness Gates (Hardware-Agnostic)

**Gate inventory: 20 PASS, 0 PARTIAL, 0 SKIPPED** (`scripts/gate_inventory.sh`)

All gates build and classify correctly (`scripts/gate_inventory.sh`):
- test_cpu_parity.sh — no GPU precondition
- test_device_argmax.sh — per-arm GPU precondition
- test_dpas_fold.sh — GPU required (fails on CPU as expected)
- test_ga64_recip.sh — no GPU precondition
- test_gguf_roundtrip.sh — no GPU precondition
- test_gpu_optin.sh — per-arm GPU precondition
- test_http_batch.sh — no GPU precondition (render node)
- test_ksplit_contract.sh — no GPU precondition
- test_onemkl.sh — render node
- test_oracle_equiv.sh — no GPU precondition
- test_roofline_bisect*.sh — GPU required (with_oneapi.sh missing)
- test_roofline_probe.sh — GPU required (with_oneapi.sh missing)
- test_rowpair_equiv.sh — no GPU precondition
- test_serve_load.sh — render node
- test_tp2_27b.sh — whole-gate GPU precondition (2 GPUs)

**Gate exit-verdict sweep: 18/18 safe**

---

## 3. Requires Physical 2× B580 Hardware (UNFULFILLED)

The following cannot run in this container:

| Requirement | Blocker |
|---|---|
| SYCL device enumeration | `sycl-ls` not found, no SYCL runtime |
| Level Zero driver | `/dev/intel` not found |
| B580 GPUs (TP=2) | Absent |
| Model weights | `/var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer` not mounted |
| Quiet box (`load1 < 2`) | Cannot verify |
| Roofline A/B profiling | `with_oneapi.sh` missing, no GPU devices |
| Hardware saturation verdict | No kernel execution counters available |
| End-to-end 27B inference | No GPU, no 27B model |

**test_dpas_fold.sh** — FAILS on CPU as expected ("needs a GPU"). DPAS row-fold is a B580 XMX optimization; bit-exactness verified only on target hardware.

---

## 4. Committed Artifacts

| Commit | Description |
|---|---|
| 8ddc265 | Complete inference engine porting, verification, and operator tooling |
| e6b823a | Telemetry collection script for physical box verification |
| 6a0905b | Hardware saturation gap analysis documentation |
| 6566a11 | Hardware saturation status documentation |

**Git tree: clean**

---

## 5. How to Close the Loop (Operator Action on Physical B580 Box)

```bash
source /opt/intel/oneapi/setvars.sh --force
sycl-ls                              # Must enumerate 2× Intel Arc Pro B580

bash scripts/tools/run_operator_acceptance.sh \
  --model /var/home/fra/data/models/intfer/Qwen3.8-27B-int2.intifer \
  --tp 2

bash scripts/telemetry/collect_box_telemetry.sh /path/to/telemetry_output

bash scripts/tools/hardware_saturation_verdict.sh \
  --sweep-dir <knob_sweep_output_dir> \
  --log <profile_log> \
  --gate-results <gate_results> \
  --json <output_json>
```

**Exit code 0 from hardware_saturation_verdict.sh = hardware saturation validated = goal fulfilled.**

Until exit code 0 is returned on physical B580 hardware, the stated goal of "end-to-end inference works reliably and the target hardware is fully saturated, achieving maximum memory bandwidth and compute utilization" remains **unfulfilled**.
