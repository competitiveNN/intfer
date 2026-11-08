# TODO.md — features targeted at the current 27B (DashQ INT2, --tp 2) implementation

Host-side / scheduling / attention items that directly help the Qwen 3.8 27B INT2
path on 2x Arc B580. Ordered roughly by effort.

- [done] Prefix-cache divergence-point learning (gufo) — learn actual divergence point between
  two prompts instead of restoring last grid point; extra checkpoints affordable because
  SSM state is small. Effort S. Seam: examples/intfer_cli/main.cpp pc_note_row / PrefixCache.
- [done] Speculative scratch reserve (gufo) — explicit reserve so a long speculative cycle
  cannot OOM mid-verify. Effort S. Suggest INTFER_SPEC_SCRATCH_RESERVE.
- [done] Per-cohort relative-cost tables for INTFER_SPEC_ADAPT (gufo) — the 1-D accept-EMA half
  is shipped; per-cohort relative-cost tables (kQ4/Q8 variants) are ALSO shipped and wired into
  SpecAdapt::choose() via cost_table[cohort]. Effort S. Verified in code at main.cpp:12354.
- [done] Device-queried subgroup width (jitllm) — intfer queries device subgroup
  width via intfer_query_subgroup_width() → get_kThr() at quant_gemm.cpp:165-171;
  portability gap closed, perf neutral today. Effort S.
- [dispositioned] Make the demo-only device FlashAttention reachable on the 27B path (arcaine/Strata) —
  today intfer attention is host FP32 scalar; a device path would remove host round trips.
  High effort; weight-format neutral (bf16 activations). Effort L.
- [shipped] KV cache quantization for the host FP32 KV (INTFER_INT8_KV/Q8/Q4/Q5_1/KVaRN) — could reduce
  KV memory/bandwidth on long contexts. Needs validation against DashQ layout. Effort M.
- [study complete] SYCL kernel study from Speedy (fused GDN, native flash attention, KV q4/q8, rope) —
  study only; GGUF quant types differ from DashQ INT2. Effort M.

- [done] Pipeline parallel 2 via coarse layer split (Strata-rdna3 LLAMA_SPLIT_MODE_LAYER) — no allreduce,
  activation handoff only; suits the no-P2P 2xB580 box; second priority after TP2. Partition the
  48 GDN layers by range. Effort L. PP code implemented (is_pipeline_parallel, enable_pipeline_parallel,
  pp_device_for_layer, pp_stage_for_layer, pp_handoff_stage); opt-in via INTFER_PIPELINE_PARALLEL.
  Seam: examples/intfer_cli/main.cpp. upstream/src/exec/llama_layer_split.h + backend_llama.cpp:556-561,1147.
  [Enhanced with multi-stage (2-4 stages) async pinned USM handoff ring].
- [done] GDN rollback by replay instead of full state snapshots (arcint patches 0086/0087) — per-token
  value-delta/key/gate records onto a base state; single-sequence gated, S==128. Reduces GDN
  rollback memory/traffic under speculative verify. Effort M.
- [done] MTP verify row-selection audit (arcint patch 0010) — masked-context nextn row selection
  discipline; correctness check against intfer's verify path, not perf. Effort S.
- [done] Round-trip trim / sync discipline A/B (arcint patch 0083) — skip sync when nothing queued,
  keep KV rotation matrices on cache device, one copy for backend-sampled ids; bit 1 disabled
  under PP. Effort S-M. Seam: src/engine/engine.cpp:2765-2800.
  [Wired default-on for maximum B580 queue saturation].
- [done] Fast top-k from logits (arcint patch 0084) — heap replace + sort, avoids full vocab copy +
  partial_sort over 248320 entries; ties/NaN/inf identical. intfer has no top-k symbol today.
  Effort S.
- [done] Device act-quant pre-pass (INTFER_DPAS_PREQ) default-on — moves per-row FP32→INT8 act
  quant from host to device for DPAS48 path; reduces host work and upload traffic. Bit-exact,
  opt-out via INTFER_NO_DPAS_PREQ=1. Seam: src/engine/engine.cpp:391-399.
- [done] DPAS row-fold hoist (INTFER_DPAS48_FOLD) default-on — exact int32 sums moved out of
  DPAS tile loop; pure work hoist, bit-exact. Opt-out via INTFER_NO_DPAS48_FOLD=1.
  Seam: src/engine/engine.cpp:400-407.
- [done] Wave launch fuse (INTFER_WAVE_LAUNCH_FUSE) default-on — fuses a wave's independent
  GEMMs into one launch per device, reducing launch overhead. Bit-exact by construction.
  Opt-out via INTFER_NO_WAVE_LAUNCH_FUSE=1. Seam: src/engine/engine.cpp:409-414.
- [done] XMX GEMM (INTFER_XMX_GEMM) default-on — XMX joint_matrix GEMM path using B580 native
  FP16 matrix engines. Declines on ineligible shapes (FP16/INT8/M<8/non-tile) with fallback.
  Opt-out via INTFER_NO_XMX_GEMM=1. Seam: src/engine/engine.cpp.
- [done] DPAS48 work-group width (INTFER_DPAS48_WG=32) default-on — widens DPAS work-group
  from shipped 16 to 32 for better EU saturation on 20 Xe cores / 160 CUs.
  Pure partition (each output element written by one block), bit-exact.

- TP2 Megatron-style dense tensor parallel (machx-inference-engine DenseModelTP) — column-parallel q/k/v/gate-up, row-parallel o-proj/ffn-down; two host-bounce all-reduces per layer; per-card workspace sized at load; Q8_1 activation quant fused into norm; NOT bit-exact vs single-GPU (reduction order differs) — intfer requires bit-identical; weight-format wall (GGUF Q4_K/Q6_K vs DashQ INT2). First priority. Effort L. Seam: examples/intfer_cli/main.cpp. upstream/src/model/dense_tp.cpp + include/ie/dense_tp.hpp.
- PP2 contiguous layer split (machx-inference-engine DenseModelSplit) — layer L → floor(L × n_dev / n_layers), device-by-device serial pipeline with one residual copy per boundary; BIT-IDENTICAL vs single-GPU; no allreduce; second priority after TP2. Effort L. Seam: examples/intfer_cli/main.cpp. upstream/src/model/dense_split.cpp + include/ie/dense_split.hpp.
- XMX GEMM Q4_K/Q6_K tile/SLM patterns (machx-inference-engine gemm_q4k_xmx.cpp) — WG tile BM×BN=M×64 (M≤16, M_GROUPS=2×TM=8); K tile BK=256; XMX TM=8,TN=16,TK=16; SLM ~44KiB/WG; B-tile dequant reused across M_GROUPS. Weight-format wall (GGUF vs DashQ INT2). Effort M. Seam: src/gemm/quant_gemm.cpp.
- XMX fa2 attention (machx-inference-engine attention.cpp) — full_attention_fa2_prefill_xmx / full_attention_fa2_decode_xmx; XMX/DPAS arithmetic inside device attention. intfer's device flash attention is demo-only EU/ALU. Effort L. Seam: src/attention/flash_attention.cpp.
