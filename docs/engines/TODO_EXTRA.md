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
