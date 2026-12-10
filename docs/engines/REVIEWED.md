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

## Intel Arc wrappers (reviewed 2026-12-10)
- https://github.com/SergiioB/xe-serve - analyzed/xe-serve.txt. Taken: INFORMED-FROM-SCRATCH candidates (L0 BCS copy/compute overlap, chunk-exact paged KV admission, spin-then-block sync, UNCOMPRESSED peer alloc, recorded step command-list replay); format/MoE items in TODO_EXTRA.
- https://github.com/newjordan/NexN2-B70-Turbo - analyzed/NexN2-B70-Turbo.txt. Taken: INFORMED-FROM-SCRATCH (kernel release-gate decision script, cross-device run manifest, CPU-contention probe); MoE/IQ3 items rejected for 27B DashQ INT2.
- https://github.com/supernovae/intel-arc-inference-lab - analyzed/intel-arc-inference-lab.txt. Taken: INFORMED-FROM-SCRATCH (Xe2 occupancy estimator, per-rank critical roofline, benchmark receipt schema); quantization/engine variants in TODO_EXTRA.
- https://github.com/joshdev-de/qwen38-arc-pro-b70 - analyzed/qwen38-arc-pro-b70.txt. Taken: INFORMED-FROM-SCRATCH operational/benchmark candidates (power-cap sweep, compile-cache reuse, forcewake telemetry, speedbench, prefix check, MTP depth data).
- https://github.com/CAMonett/qwengine-b70 - analyzed/qwengine-b70.txt. Taken: INFORMED-FROM-SCRATCH (command-graph replay + eager fallback policy, 2-row SG16 GEMV, per-shape split-K table, fused down+inject); MoE/NVFP4/P2P items in TODO_EXTRA (P2P blocked: no P2P on this box).
- https://github.com/nxtlvlyt/b-line - analyzed/b-line.txt. Taken: INFORMED-FROM-SCRATCH (device TP2 combine via host-staged mailbox, PCIe-topology host-staged transport, GDN pair-reduce/norm fusion, ESIMD cache hints); MoE/W4A8/QSA/DFlash2 rejected for 27B DashQ INT2.
- https://github.com/offbyonebit/arc-llama - analyzed/arc-llama.txt. Taken: INFORMED-FROM-SCRATCH (driver-stack-keyed tuned-state invalidation, confirmation-gated MTP tuning, per-PID VRAM accounting, draft ranking); runtime/catalog plumbing in TODO_EXTRA.
- https://github.com/riceharvest/awesome-b70 - analyzed/awesome-b70.txt. Taken: INFORMED-FROM-SCRATCH (drafter-head quantization k+1 payoff, fusion hit-count attribution, Mesa driver version in perf matrix); MoE/engine baselines in TODO_EXTRA.
- https://arxiv.org/abs/2603.14591 - analyzed/arxiv-2603.14591-flashhead.txt (FlashHead). Taken: head-cost fraction probe + retrieval-style output head candidate; selective head quantization in TODO_EXTRA. No Arc/SYCL evidence; bit-exactness must be verified.

## Additional 2026-12-10 deep reviews
- https://github.com/dingyiyuan/poorseek — analyzed/poorseek.txt. Taken: INFORMED-FROM-SCRATCH (stochastic speculative verify residual, Xe subgroup GDN prefill recurrence shape, dedicated L0 copy-engine queue probe); GGUF/IQ/MoE/XMX-grouped-expert items rejected (weight-format/model wall) for 27B DashQ INT2.
- https://github.com/NeusoftYNeoHuai/llama.cpp-arc-a770-sycl — analyzed/llama.cpp-arc-a770-sycl.txt. Taken: none for TODO.md (all weight-consuming kernels GGUF K-quant / MoE / Qwen4-specific; gate-up+graph already shipped). Reference only.
- https://github.com/BFvX/Lumine2-XPU — analyzed/Lumine2-XPU.txt. Taken: INFORMED-FROM-SCRATCH idea only (fused GDN preprocess, activations-only); FP8/INT8/BF16/QuaRot and TP2 P2P paths rejected (weight-format wall / no-P2P / Triton stack).
- https://github.com/lygsam75-buddy/intel-arc-local-ai — analyzed/intel-arc-local-ai.txt. Taken: INFORMED-FROM-SCRATCH measurement/discipline (dev2dev handoff A/B harness, commit-ceiling/job-memory guard, page-cache warmup discipline); no engine kernels.
- https://github.com/Jumbomuffin777/Strata-Void — analyzed/Strata-Void.txt. Taken: none (IQ4_XS/IQ4_NL weight-format wall; ckpt/slot features already shipped or not applicable; peer-device stub on SYCL).
- https://github.com/fdkevin0/XeDeek — analyzed/XeDeek.txt. Taken: INFORMED-FROM-SCRATCH (M=2..8 XMX verify split-k, LSC cache-hint properties, device top-k logits extract, getenv hoist, bounded-spin event wait); MXFP4/NVFP4/W4A16/MoE/MLA/QSA paths in TODO_EXTRA.
- https://github.com/techdeveloper-org/intel-arc-models-runner — analyzed/intel-arc-models-runner.txt. Taken: none (OpenVINO GenAI Python runner / GGUF flash-stream demonstrator; no DashQ INT2 kernel/runtime).
- https://github.com/eleiton/ollama-intel-arc — analyzed/ollama-intel-arc.txt. Taken: ops probes only (ZES_ENABLE_SYSMAN preflight, configurable VRAM headroom margin, SYCL/UR immediate-command-list env A/B); no engine kernels.
- https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook — analyzed/SergiioB-intel-arc-pro-b70-inference-cookbook.txt. Taken: INFORMED-FROM-SCRATCH discipline (dual-card power/clock equalization record, benchmark shape manifest+compiler, spec-vs-serial greedy parity gate, prefix-cache+speculative correctness probe, decode/prefill cap-sensitivity A/B harness).
- https://github.com/rizagp/inferzero — analyzed/inferzero.txt (2026-12-10 re-review; sibling arcinferzero reviewed earlier). Taken: INFORMED-FROM-SCRATCH (pipelined host-memory TP reduce-scatter no-P2P path, TP watchdog/io_beat progress, chunked GDN prompt kernel XMX-capable); P2P/devsync/quant formats rejected.
- https://github.com/Blackwood416/Aila — analyzed/Aila.txt. Taken: INFORMED-FROM-SCRATCH (native L0 command-list replay concept, device argmax+top2 margin, margin-gated verify chunk width, async copy-engine checkpoint capture, host-resident embed gather, split-K decode attention); NF4/W8A16/MoE/QSA/PLE runtime bodies rejected.
- https://github.com/Jumbomuffin777/XeMaya — analyzed/XeMaya.txt. Taken: INFORMED-FROM-SCRATCH (PP2 async stage overlap, auto PP split/capacity planner, XMX large-GRF/kernel-build gate); MoE/remote-PP/indexer/PLE/VMM model-specific items in TODO_EXTRA.
- https://github.com/Hal9000AIML/arc-pro-b70-ubuntu-gpu-speedup-bugfixes — analyzed/arc-pro-b70-ubuntu-gpu-speedup-bugfixes.txt. Taken: INFORMED-FROM-SCRATCH (VRAM-full degradation instead of abort, clear optimization flag on skip, relaxed L0 >4GB alloc handling, size-thresholded BLAS routing); MoE/Vulkan/K-quant/BF16-GET_ROWS patches rejected.
- https://github.com/duncanmcqueen/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-27/QWEN38-VLLM-XPU.md — analyzed/duncanmcqueen-intel-arc-pro-b70-inference-cookbook.txt. Taken: INFORMED-FROM-SCRATCH ops (power-cap knob+ceiling record, KV-cache dtype long-context enabler record, CUDAGraph memory not accounted lesson, no-P2P TP2/PP2 collective guidance reference); GPTQ/FP8/EXL3/TensorFold routes rejected.
- https://github.com/YamsSE/Arc-Power — analyzed/Arc-Power.txt. Taken: none (empty clone / unreachable; re-survey if real contents land).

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
- `urakozz/intel-arc-inference-server`: Level Zero + OpenCL C engine for Arc B70/B580 (same model: Qwen3.8-27B). Comprehensive re-review. Transferable: PP2 peer handoff via system-scope atomics, decode attention v2 at depth (ppw stride), int8 KV cache with Hadamard rotation (rotkv), fused flash attention prefill, GDN step tiling (16x16x16), prefix cache to pinned host RAM, captured decode list, memory planning. W4A16 int4 kernels rejected (weight-format wall) but Hadamard-rotated int8 prefill idea noted. Analyzed file: `docs/engines/analyzed/intel-arc-inference-server.txt`.
- `musicurgy/delta-inference-engine`: CUDA/HIP engine for DeepSeek MoE (Windows). Comprehensive re-review. Transferable: GDN conv + Q/K L2 norm fusion, QSA top-k threshold search. MoE-specific (expert streaming, MTP coupled draft) recorded in TODO_EXTRA. Analyzed file: `docs/engines/analyzed/delta-inference-engine.txt`.
- `curvedinf/int8-vllm`: vLLM fork for AMD MI100. Comprehensive re-review. Transferable: Hadamard transform for int8 KV cache, fused GDN decode, cooperative/persistent top-k, selective scan (Mamba/SSM), cache management patterns. Weight-format items (Marlin, NVFP4) in TODO_EXTRA. Analyzed file: `docs/engines/analyzed/int8-vllm.txt`.
- `Code000-211/RadianceMemory`: sparse-attention KV cache management (QSA). Comprehensive re-review. Transferable: KV autoquant (per-layer noise floor), GDN kernels (conv+norm+recurrence), Hadamard reference. Window residency is QSA-specific (TODO_EXTRA). Analyzed file: `docs/engines/analyzed/RadianceMemory.txt`.
- `Code000-211/RadianceSwap`: multi-model serving for Radiance. Comprehensive re-review. Transferable: process-wide all-reduce sequencer. Multi-model lifecycle in TODO_EXTRA. Analyzed file: `docs/engines/analyzed/RadianceSwap.txt`.
- `seuros/mdma`: Rust-based inference engine with Level Zero backend for Intel iGPUs. Comprehensive re-review. Transferable: memory allocator with pre-reservation (reserve before allocate, alias sharing, unified memory counted once), Level Zero backend reference (basic OpenCL C kernels, inline dequant). Multi-backend abstraction in TODO_EXTRA. Analyzed file: `docs/engines/analyzed/mdma.txt`.
