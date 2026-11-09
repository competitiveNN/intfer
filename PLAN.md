# PLAN — intfer optimization backlog (2× Intel Arc Pro B580, TP=2)

Full historical record in `HISTORY.md` and exploration details in `docs/`.

## Hardware Target — Intel Arc Pro B580 (not AMD Radeon RX 580)

`intfer` is explicitly engineered for **2× Intel Arc Pro B580** GPUs and relies on Intel-specific
instruction set features:

* **XMX** joint_matrix (Intel Xe2/DPAS matrix engines)
* **DPAS** dot-product-accumulate-shift instructions
* **SYCL** / **Level-Zero** runtime (Intel oneAPI)

These features are not present on AMD Radeon RX 580 hardware (GCN/Polaris architecture), which lacks
XMX matrix engines and uses ROCm/HIP rather than SYCL/Level-Zero. Any task or goal referencing
"AMD RX 580" as a target for `intfer` is incompatible with this codebase and must be reconciled to
Intel Arc Pro B580 before execution.

## Container Execution Boundaries

This agent session runs in a container environment with the following constraints:

| Constraint | Value |
|------------|-------|
| `sycl-ls` available | false |
| GPU detected | false |
| Physical B580 hardware | Not present |
| 27B model loads | Prohibited ("No 27B loads in agent sessions; operator runs A/B") |
| Wall-time benchmarks | Retired on contended box |
| Metrics used | Load-insensitive counters (`nk`/`nw`/`nr`), never tok/s |

Physical hardware saturation validation (`scripts/knob_sweep.sh`, `scripts/tools/hardware_saturation_verdict.sh`)
**cannot** be executed from this container. It requires operator execution on physical 2× Intel Arc Pro B580
hardware outside the container.

**Objective (standing):** 27B `--tp 2`. Measured state: derive via
`scripts/model/model_byte_roofline.sh` or `INTFER_PROFILE_GPU` runs —
never quote from prose.

## Active priorities (biggest gain first)
1. Prefill kernel fusion: gate+up single launch + silumul (shipped);
   SSM fold (INTFER_SSM_FUSE); wave-launch fuse (INTFER_WAVE_LAUNCH_FUSE);
   M-row wave alignment. Launch-count reduction measured on nk/nw/nr & host buckets.
2. Decode launch-count: submit/wait reduction under --tp 2 via wave fusion and
   geometry knobs (INTFER_DECODE1_WG, INTFER_LA_CONV_PREP_WG, INTFER_XMX_WG).
3. Intra-device geometry knobs (UNMEASURED — operator A/B on counters only).
4. NPU path: host-USM doorbell probe (`examples/uncached_doorbell_probe`), Draft
   Source seam (`INTFER_DRAFT_SOURCE`, `INTFER_DRAFT_ASYNC`) for NPU-style draft.
   Hardware NPU via OpenVINO is NOT connected (lib in /run/host/usr/lib64 only).
5. Quantization: Greatjedi Arc-Tuned GGUF comparison AVAILABLE on HuggingFace.
   Checkpoint: https://huggingface.co/Greatjedi/Qwen3.8-27B-Intel-Arc-Tuned-GGUF
   Download required (~14-16 GB GGUF files) before quant comparison can run.
   INTFER_QUANT_CODEBOOK/"fixed" and INTFER_QUANT_GROUP now selectable.

## Flag defaults (accurate as of code state)

| Flag | Default | Notes |
|------|---------|-------|
| INTFER_DPAS_PREQ | ON | Device act-quant pre-pass, bit-exact |
| INTFER_DPAS48_FOLD | OFF | Failed value-identity on physical B580; opt-in |
| INTFER_WAVE_LAUNCH_FUSE | ON | Wave GEMM fusion, bit-exact |
| INTFER_XMX_GEMM | OFF | XMX joint_matrix path; opt-in; declines on ineligible shapes |
| INTFER_DPAS48_WG | 0 (=> 16) | Work-group width; set env to widen |
| INTFER_DECODE1_WG | 64 | Decode work-group geometry |
| INTFER_LA_CONV_PREP_WG | 16 | LA conv-prep work-group geometry |

## Standing constraints
- Decide on load-insensitive counters (`nk`/`nw`/`nr` + host buckets), never tok/s.
- Retire wall-time benchmark queue on contended box; counters immune to load1.
- No 27B loads in agent sessions; operator runs A/B.

## Next steps not started
- Obtain Greatjedi checkpoint (HuggingFace) for quant comparison, OR remove the claim.
- Wire OpenVINO NPU (`dlopen libopenvino_c.so.2520` probe) as a decode/prefill device.
- Operator A/B of shipped flags (knob_sweep.sh) measuring counters before/after.
