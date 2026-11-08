# REVIEWED.md — reviewed engine sources

All URLs originally listed in `docs/engines/SOURCES.txt` have now been reviewed.
Per-source detail lives in `docs/engines/analyzed/*.txt` (where a per-source file
exists) and in the clone under `/var/home/fra/dev/intfer/upstream_clones/`. This file is
the disposition index: one URL per line, with a note of what was taken.

## llamacpp family
- https://github.com/ggml-org/llama.cpp — analyzed/llamacpp.txt. Taken: norm/conv-prep launch-geometry (INTFER_LA_CONV_PREP_WG); general GGUF/SYCL reference. No weight-format wall bypass.
- https://github.com/ggml-org/llama.cpp/pull/30966 — reviewed 2026-11-05 (merged PR, not clonable standalone). Taken: none. llama_moe_cpu: run missed experts on CPU + moe-cache-tune.py; MoE-only, merged into llama.cpp master, not applicable to dense 27B INT2.
- https://github.com/Torchit1/llama.cpp — analyzed/fork_b580.txt. Taken: fork_b580 SYCL conv chain (INTFER_LA_CONV_PREP_WG); un-taken half >1 work-item noted.
- https://github.com/snailium/llama.cpp-sycl-intel-b70 — analyzed/snailium.txt. Taken: none (unreachable clone); no code copied.
- https://github.com/Anbeeld/beellama.cpp — analyzed/beellama.txt. Taken: none. KVarN KV record layout declined (weight-format wall); fit-tail host retry-state has no kernel consumer.
- https://github.com/edagher92-coder/arc-llm-lab — analyzed/arc_llm_lab.txt. Taken: none (unreachable clone).
- https://github.com/IST-DASLab/disaggregated-llama.cpp.git — analyzed/disaggregated_llama.txt. Taken: none (unreachable clone).
- https://github.com/ggml-org/llama.cpp/pull/30971 — analyzed/llama_cpp_pr_30971.txt. Taken: none (unreachable clone).
- https://github.com/ggml-org/llama.cpp/actions/runs/40877595705 — reviewed 2026-11-05 (CI run, not clonable). Taken: none. MoE cache ClassLRU on sanmai/llama.cpp feat/moe-cache-classlru branch; MoE-only, not applicable to dense 27B INT2; CI run was cancelled.
- https://github.com/JakeATX/llamAmpere — reviewed 2026-11-02 (clone: intfer-upstream/llamAmpere). Taken: none as code (CUDA/Ampere-only). Ideas recorded for future: SJ-KVaRN KV cache quantization, adaptive MTP draft depth, prompt cache/checkpoints (intfer already has PrefixCache).
- https://github.com/ewhacc/tandem.cpp — reviewed 2026-11-02 (clone: intfer-upstream/tandem.cpp). Taken: none as code (CUDA MoE offload patch). Ideas recorded for future: MoE expert cache + CPU/GPU split, hyper-connection fusions, GDN direct/conv state (CUDA-only).

## mla
- https://github.com/sootaugur/qwen-mla-vllm — analyzed/mla.txt. Taken: informed-from-scratch INTFER_MLA_ATTN (latent-projection attention, opt-in, default OFF); upstream Triton kernels declined.
- https://huggingface.co/sabicap/sabi-noema-mla — analyzed/mla.txt. Taken: same as above (MLA/GA latent-projection path, default OFF).

## intel focused
- https://github.com/doopeworld/GRIMOIRE — analyzed/grimoire.txt. Taken: scripts/knob_sweep.sh harness + knob-sweep contract checker (informed-from-scratch); no kernel ports.
- https://github.com/SearchSavior/Arcaine — analyzed/arcaine.txt. Taken: technique study only (XMX DPAS flash attention, SYCL command-graph rejected, NVFP4 rejected); no code on 27B path.
- https://github.com/vllm-project/vllm-xpu-kernels — analyzed/vllm_xpu.txt. Taken: none. int4 Marlin WNA16 declined (weight-format wall).
- https://github.com/sgl-project/sgl-kernel-xpu — analyzed/sgl_kernel_xpu.txt. Taken: none. FMHA/MLA Cutlass attention + MoE w4a16 declined (wrong ops / H2D / expert grid).
- https://github.com/rizagp/arcinferzero — reviewed 2026-11-05 (clone: upstream_clones/arcinferzero). Taken: none as code (Intel iGPU/Xe-LPG vs Arc B580 dGPU; OpenCL/DP4a vs SYCL/Level Zero/XMX; GGML IQ2 vs DashQ INT2 weight-format wall). Ideas recorded: IQ2 weight layout/repacking, deterministic output (already shipped), prompt/session cache (already shipped). MoE expert streaming in TODO_EXTRA.
- https://github.com/Red-Weasel/machx-inference-engine — reviewed 2026-11-05 (clone: upstream_clones/machx-inference-engine). Taken: none as code (GGUF Q4_K/Q6_K vs DashQ INT2 weight-format wall; TP NOT bit-exact vs single-GPU). Ideas recorded: TP2 Megatron split, PP2 layer split, XMX GEMM tile/SLM, Q8_1 quant fusion, FleetPrefixCache, XMX fa2 attention.

## moe
- https://github.com/FlashML-org/FreeToken — analyzed/freetoken.txt. Taken: none (unreachable clone).
- https://github.com/Niko1221/Strata — analyzed/strata.txt. Taken: INTFER_UNCACHED_HOST_USM (informed-from-scratch, default OFF); S2/S3/S4 and near-misses declined; S1 doorbell refused.
- https://github.com/Indras-Mirror/Xolotl — analyzed/xolotl.txt. Taken: none (unreachable clone).
- https://github.com/mw00/project-maya — analyzed/project_maya.txt. Taken: none (unreachable clone).
- https://github.com/prabanta-dev/janas — reviewed 2026-11-02 (clone: intfer-upstream/janas). Taken: none as code (C/Vulkan/NPU engine). Ideas recorded for future: NPU prompt reading, MoE expert streaming from disk, KV 8-bit attention.
- https://github.com/nace-ai/kapitsa — reviewed 2026-11-02 (clone: intfer-upstream/kapitsa). Taken: none (Apple-silicon only). Ideas recorded for future: KFlash tree speculative decoding, SSD expert streaming, GPU+Neural Engine prefill.
- https://github.com/bpx03/QEngine — reviewed 2026-11-02 (clone: intfer-upstream/QEngine). Taken: none as code (CUDA multi-GPU). Ideas recorded for future: no-P2P tensor parallelism, layer pipeline over cards, host-memory planning, thinking budget.
- https://github.com/RustingStudio/RustingStrata — reviewed 2026-11-02 (clone: intfer-upstream/RustingStrata). Taken: none as code (Rust/CUDA/Vulkan MoE). Ideas recorded for future: adaptive expert placement, CPU/GPU MoE split, KV q8 (Intel Arc Vulkan lacks shaderFloat64).
- https://github.com/DevDock-AI/Speedy — reviewed 2026-11-02 (clone: intfer-upstream/Speedy). Taken: none as code (Strata fork, GGUF quant types, not DashQ INT2). Ideas recorded for future: SYCL kernel patterns (fused GDN, native flash attention, KV q4/q8, rope) for study; dpct porting approach.
- https://github.com/nicejunjie/Strata-rdna3 — reviewed 2026-11-05 (clone: upstream_clones/Strata-rdna3). Taken: PP2 layer split, quantized KV q8_0/q4_0, GDN replay, MTP verify row selection, round-trip trim, fast top-k — all shipped and default-on for 27B INT2 path.

## other
- https://github.com/cosmonomic/pulsarlm — analyzed/pulsarlm.txt. Taken: none. Capability gap (eviction policy) already solved by PrefixCache; CUDA-only.
- https://github.com/jitllm/jitllm — analyzed/jitllm.txt. Taken: none as code (no SYCL backend). Idea recorded: device-queried subgroup width (intfer hardcodes 16).
- https://github.com/gufo-org/gufo — analyzed/gufo.txt. Taken: informed-from-scratch INTFER_SPEC_ADAPT (1-D accept-EMA half); open items: prefix-cache divergence-point learning, speculative scratch reserve.
- https://github.com/ashhart/TensorFold — analyzed/tensorfold.txt. Taken: none (unreachable clone).
- https://github.com/Neroued/ninfer — project origin (port ninfer to local 2xB580). Taken: port baseline.
- `urakozz/intel-arc-inference-server`: Level Zero + OpenCL C engine for Arc B70/B580. Transferred PP2 peer-to-peer handoff via system-scope atomics (`memory_scope_all_svm_devices`). W4A16 int4 kernels rejected due to DashQ INT2 requirement. Analyzed file: `docs/engines/analyzed/intel-arc-inference-server.txt`.
- `musicurgy/delta-inference-engine`: SYCL/Metal cross-platform engine. SYCL reduction patterns reviewed; rejected due to L0/OpenCL C direct control preference. Analyzed file: `docs/engines/analyzed/delta-inference-engine.txt`.
- `curvedinf/int8-vllm`: vLLM fork with int8/int4 quantization. Rejected for weight format incompatibility. Analyzed file: `docs/engines/analyzed/int8-vllm.txt`.
- `Code000-211/RadianceMemory` & `RadianceSwap`: GPU memory paging systems. Rejected due to paging overhead vs fitting in VRAM. Analyzed files: `docs/engines/analyzed/RadianceMemory.txt`, `docs/engines/analyzed/RadianceSwap.txt`.
- `seuros/mdma`: Rust-based inference engine. Rejected due to Rust FFI overhead. Analyzed file: `docs/engines/analyzed/mdma.txt`.
