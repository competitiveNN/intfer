# TODO_EXTRA.md — worthwhile features NOT directly targeted at the 27B INT2 impl

Items recorded for future work (MoE models, other hardware, or non-DashQ formats).

- MoE expert cache + CPU/GPU split for missed experts (tandem.cpp, QEngine, RustingStrata,
  Speedy) — for MoE models that do not fit in VRAM; not applicable to dense 27B.
- NPU prompt reading / offload (janas, kapitsa) — future hardware path; this box has no NPU.
- Apple-silicon engine techniques (kapitsa) — KFlash tree speculative decoding, SSD expert
  streaming, GPU+Neural Engine prefill. Not applicable to Intel Arc.
- Eviction policy for bounded context (pulsarlm) — capability gap already solved here by
  PrefixCache snapshot/resume.
- SPIR-V single-IR lowering (jitllm) — build-time technique; intfer has one GPU runtime.
- NVFP4 weights (arcaine) — weight-format wall vs DashQ INT2; re-quantization required.
- SJ-KVaRN KV compression adoption (llamAmpere) — future models beyond DashQ INT2.
- Adaptive expert placement (RustingStrata) — MoE only.
- No-P2P tensor parallelism / layer pipeline (QEngine) — could inform TP scheduling on
  boxes without P2P (this box has no P2P), but MoE-focused today.
- Vulkan workgroup ceilings / subgroup query (jitllm) — portability rule, not perf.
- MoE expert streaming from SSD (arcinferzero) — experts streamed from SSD into GPU cache while computing; Qwen3.8 Flash Next (52 GB experts) on 32 GB laptop. MoE-only; not applicable to dense 27B. Effort L. Seam: none in intfer (dense model).
- XMX/DPAS MoE kernels (machx-inference-engine) — gemm_q4k_dpas.cpp (W4A8 grouped expert MoE via int8 DPAS), moe.cpp, moe_fused.cpp, moe_q8.cpp, moe_qwen3.cpp. MoE-only; not applicable to dense 27B. Effort L.

- W4A16 INT4 Quantization Kernels (intel-arc-inference-server) — custom int4 quant/dequant. Hadamard-rotated int8 prefill (spec 5): rebuilds per-channel int8 from g64 checkpoint on-the-fly. Weight-format wall for DashQ INT2, but Hadamard-rotated int8 prefill idea could inform future quantization. Effort M. Seam: src/gemm/quant_gemm.cpp.
- MTP Verify Row Selection (intel-arc-inference-server) — MTP head with K picked per request. Draft vocab subset (32k/64k/128k). Row selection for verify. Transferable for MTP optimization. Effort M. Seam: src/engine/engine.cpp.
- Top-k Sampling with Draft Vocab (intel-arc-inference-server) — fast top-k with draft vocab subset. ~4-5% faster MTP steps. Transferable. Effort M. Seam: src/sampling/ (verify).
- GDN Conv causal_conv1d_update (intel-arc-inference-server) — causal conv1d update for GDN layers. 48 of 64 layers. Transferable. Effort M. Seam: src/ssm/ (verify).
- Expert Streaming from SSD (delta-inference-engine) — FileExpertSource with pinned host memory, staging buffers, complement arenas. LRU expert cache. SSD-to-GPU loading. MoE-specific but pinned host streaming pattern transferable. Effort L. Seam: none (dense model).
- MTP Coupled Draft (delta-inference-engine) — MTP speculative decoding with coupled draft, verify, acceptance tracking. Transferable for MTP optimization. Effort M. Seam: src/engine/engine.cpp.
- Memory Planning with Pinned Host (delta-inference-engine) — weights that don't fit go to pinned host. Memory plan printed at startup. Admission control. Transferable. Effort M. Seam: src/engine/engine.cpp.
- Marlin Quantization (int8-vllm) — Marlin W4A16 quantization kernels. Fast int4 GEMM. Weight-format wall but tiling strategy transferable. Effort M. Seam: src/gemm/quant_gemm.cpp.
- NVFP4 KV Cache (int8-vllm) — NVFP4 quantized KV cache. Format not applicable but quantization-on-the-fly pattern transferable. Effort M. Seam: src/attention/flash_attention.cpp.
- Cache Management Block Tables (int8-vllm) — KV cache block management, block tables, copy-on-write, prefix caching. Transferable for prefix cache. Effort M. Seam: src/engine/engine.cpp.
- Window Residency (RadianceMemory) — sparse-attention KV paging. QSA-specific. Not applicable to dense 27B. General selective residency idea transferable. Effort L. Seam: none (dense model).
- Multi-Model Serving Lifecycle (RadianceSwap) — cold/prepared/active/deactivating lifecycle. VRAM sharing. Host RAM LRU. Could inform model loading. Effort M. Seam: src/engine/engine.cpp.
- Dynamic VRAM Sharing (RadianceSwap) — models hand VRAM while running. Not applicable to single-model. Transferable mechanism. Effort M. Seam: src/engine/engine.cpp.
- Multi-Backend Abstraction (mdma) — one Backend trait, seven implementations. Adds overhead for intfer's single-backend focus. Trait pattern could inform interface design. Effort L. Seam: src/ (reference).
- GGUF Format Support (mdma) — GGUF loader with F16/Q4_K/Q6_K. Weight-format wall but loading patterns transferable. Effort M. Seam: src/ (reference).
- gRPC Service with mTLS (mdma) — secure serving protocol. Different from OpenAI HTTP. mTLS pattern could inform security. Effort M. Seam: src/ (reference).

- W8A16 INT8 tier GEMM/LM-head kernels + loader contract (xe-serve) — `int8_g128`/`int8_had128` tier formats and W8A16 kernel dispatch. Weight-format wall for DashQ INT2. Effort M. Seam: src/gemm/quant_gemm.cpp. upstream/src/qwen4_i8_tiers.hpp:20-120.
- Packed INT4 KV cache store/attention path (xe-serve) — symmetric INT4 KV + FP16 scales, head_dim-256 attention kernels. KV-format/attention-kernel wall for the current 27B DashQ INT2 path. Effort M. Seam: src/attention/flash_attention.cpp. upstream/src/qwen4_kv_int4.cl:8-120.
- 3-tier MoE expert streaming cache, VRAM+RAM+NVMe O_DIRECT (xe-serve) — tiered routed-expert residency with LRU pinned host slots. MoE-only; 27B DashQ INT2 target is dense. Effort L. Seam: none. upstream/src/qwen4_moe_tiers.hpp:20-120.
- Multi-slot pointer-table batched decode kernels (xe-serve) — one launch covers M decode slots via per-row pointer tables. No weight-format wall but requires intfer concurrent-decode slots. Effort M. Seam: src/engine/engine.cpp. upstream/src/qwen4_multislot.cl:9-100.
- PP auto topology/capacity planner (xe-serve) — chooses PP split by usable VRAM; tuned for MoE-cache modes, limited immediate value for TP2-first 2xB580. Effort M. Seam: include/intfer/engine.hpp:238-241. upstream/src/qwen4_pp_split.hpp:20-175.
- MoE expert reorder + IQ3_A770 block format + mixed-down quant mix (NexN2-B70-Turbo) — llama.cpp/SYCL MoE deployment kernels. Weight-format wall (IQ3) and MoE-only (no MoE op in intfer; verified by grep over intfer/src, intfer/include). upstream/docs/iq3-a770-block-layout.md:1.
- Expert residency / REAP expert pruning (NexN2-B70-Turbo) — MoE-specific expert placement and pruning. intfer is dense/hybrid non-MoE. upstream/docs/reap-expert-pruning-plan.md:1.
- Selective head quantization for low-bit head compute (FlashHead, arxiv 2603.14591) — a head quant scheme competing with DashQ INT2; would need reconciling with the DashQ weight format. Effort M. Seam: src/quant/output.cpp.
- MoE gate-up / gate-residual-rms fusion matchers (awesome-b70) — MoE-specific fusions (moe_gate_up, moe_gate_residual_rms); intfer has no MoE op. upstream/results/testq-006-sycl-qwen35moe-fusions.md:8-16.
- vLLM B70 cookbook 64-user throughput (awesome-b70) — 1420-1511 generation tok/s at 64 users; engine-specific baseline. upstream/results/vllm-64-users.md:1.
- Portable llama.cpp runtime install/rollback (arc-llama) — per-backend runtime install, update and rollback. Engine-specific. upstream/src/arc_llama/runtime_update.py:1.
- Model catalog / HF search / GGUF registration (arc-llama) — discovery, registration, download. GGUF-specific. upstream/src/arc_llama/models.py:1.
- PCIe Push-then-Signal TP2 all-reduce (qwengine-b70) — posted-write push of partials into peer VRAM + system-scope flag handshake + local-only readback, fused GR residual write. Blocked: this box has no P2P between the two cards. Effort L. Seam: src/engine/engine.cpp. upstream/src/kernels/comm/sycl/p2p_comm_sycl.cpp:78-220.
- Peer logits gather / rank0 broadcast (qwengine-b70) — cross-device logits exchange replaces host readback. Blocked: peer VRAM access, no P2P on this box. Effort M. Seam: include/intfer/engine.hpp:273-313. upstream/src/kernels/comm/sycl/p2p_comm_sycl.cpp:387-494.
- NVFP4 MoE decode kernels (qwengine-b70) — SG16 NVFP4 gate/up/down with O(1) expert-slot dedup and shared-expert fusion. Weight-format wall + MoE architecture. Effort L. Seam: none. upstream/src/kernels/moe/sycl/moe_sycl.cpp:623-1110.
- Fused router + 32-bit route_decode (qwengine-b70) — router GEMV and top-8 routing in one launch. MoE-only. Effort M. Seam: none. upstream/src/kernels/moe/sycl/moe_sycl.cpp:130-231.
- Head-fused GDN gating+recurrence+out_norm (qwengine-b70) — one WG per value head does gating, recurrence and gated RMS out-norm in one launch; intfer gates on the host with a separate norm kernel. Weight-format wall for the 27B DashQ SSM layout. Effort L. Seam: src/gemm/quant_gemm.cpp:4206-4340. upstream/src/kernels/gdn/sycl/gdn_sycl.cpp:420-529.
