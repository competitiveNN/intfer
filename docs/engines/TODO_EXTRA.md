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
