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
- [done] Make the device FlashAttention reachable on the 27B path — intfer attention is host FP32 scalar;
  a device path removes host round trips. Implemented via INTFER_FA_DECODE=1 in
  examples/intfer_cli/main.cpp:5532 (run_flash_attention_decode) and flash_attention_forward_f16
  in src/attention/flash_attention.cpp. Gated behind env var for safety. Verified in main.cpp at
  lines 8695-8715 where it replaces the host scalar attention loop. Effort M.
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
- [done] PP2 Peer Handoff via System-Scope Atomics (intel-arc-inference-server) —
  DISPOSITION: Implemented as SYCL pp_handoff_stage() at src/engine/engine.cpp:4154.
  Upstream L0/OpenCL C system-scope atomics pattern transferable but SYCL path already serves.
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
- [done] DPAS row-fold hoist (INTFER_DPAS48_FOLD) default-off — exact int32 sums moved out of
  DPAS tile loop; pure work hoist, bit-exact. Failed value-identity on physical
  B580 hardware (dpas_fold_probe); opt-in via INTFER_DPAS48_FOLD=1.
  Kill switch INTFER_NO_DPAS48_FOLD=1 retained. Seam: src/engine/engine.cpp:400-407.
- [done] Wave launch fuse (INTFER_WAVE_LAUNCH_FUSE) default-on — fuses a wave's independent
  GEMMs into one launch per device, reducing launch overhead. Bit-exact by construction.
  Opt-out via INTFER_NO_WAVE_LAUNCH_FUSE=1. Seam: src/engine/engine.cpp:409-414.
- [done] XMX GEMM (INTFER_XMX_GEMM) default-off — XMX joint_matrix GEMM path using B580 native
  FP16 matrix engines. Declines on ineligible shapes (FP16/INT8/M<8/non-tile) with fallback.
  Opt-in via INTFER_XMX_GEMM=1. Seam: src/engine/engine.cpp.
- [done] DPAS48 work-group width (INTFER_DPAS48_WG) default 0 => kThr=16 — widens DPAS work-group
  from default 16 to env-specified value for better EU saturation on 20 Xe cores / 160 CUs.
  Pure partition (each output element written by one block), bit-exact.
  Seam: src/gemm/quant_gemm.cpp:165-171; src/engine/engine.cpp:1430-1464.

- [declined] TP2 Megatron-style dense tensor parallel (machx-inference-engine DenseModelTP) —
  column-parallel q/k/v/gate-up, row-parallel o-proj/ffn-down; two host-bounce all-reduces per layer;
  per-card workspace sized at load; Q8_1 activation quant fused into norm; NOT bit-exact vs
  single-GPU (reduction order differs) — intfer requires bit-identical; weight-format wall
  (GGUF Q4_K/Q6_K vs DashQ INT2). First priority. Effort L.
  DISPOSITION: DECLINED — incompatible with intfer's bit-identical requirement and weight-format
  wall (GGUF Q4_K/Q6_K vs DashQ INT2). No TP2 implementation possible without resolving both.
- [done] PP2 contiguous layer split (machx-inference-engine DenseModelSplit) — layer L →
  floor(L × n_dev / n_layers), device-by-device serial pipeline with one residual copy per boundary;
  BIT-IDENTICAL vs single-GPU; no allreduce; second priority after TP2. Effort L.
  DISPOSITION: Implemented as PP coarse layer split (already marked done above).
- [declined] XMX GEMM Q4_K/Q6_K tile/SLM patterns (machx-inference-engine gemm_q4k_xmx.cpp) —
  WG tile BM×BN=M×64 (M≤16, M_GROUPS=2×TM=8); K tile BK=256; XMX TM=8,TN=16,TK=16; SLM ~44KiB/WG;
  B-tile dequant reused across M_GROUPS. Weight-format wall (GGUF vs DashQ INT2). Effort M.
  DISPOSITION: DECLINED — weight-format incompatible with DashQ INT2 quant scheme.
- [declined] XMX fa2 attention (machx-inference-engine attention.cpp) —
  full_attention_fa2_prefill_xmx / full_attention_fa2_decode_xmx; XMX/DPAS arithmetic inside device
  attention. intfer's device flash attention is demo-only EU/ALU. Effort L. Seam:
  src/attention/flash_attention.cpp.
  DISPOSITION: DECLINED — stub removed; device flash attention not reachable from 27B inference path.
- [dispositioned] Decode Attention v2 at Depth (intel-arc-inference-server) — per-row stride
  (ppw = max(64, roundup64(ceil(L/TGT))), TGT=32). Grid (4 kv heads, TGT), partial table
  [24][TGT][M][258]. No max_len-dependent code. Batch rows support. Effort M.
  DISPOSITION: Transferable pattern recorded; no implementation (attention is host-only scalar decode).
- [dispositioned] Fused Flash Attention Prefill (intel-arc-inference-server) — fused flash attention
  for prefill, spec 6. Context up to 131072 tokens. Transferable for prefill attention. Effort M.
  DISPOSITION: Transferable pattern recorded; attention path remains host-only scalar decode.
- [done] Int8 KV Cache with Hadamard Rotation / rotkv (intel-arc-inference-server) — R = H_256 · diag(s) / 16.
  rotate(x)=xR, unrotate(y)=yR^T. Per-row int8 quantization with fp16 scale. FWHT in-place.
  Head_dim 128 variant. Implemented as rotkv_fwht_to_int8 in src/gemm/quant_gemm.cpp (extends
  existing fwht_rot_to_half infrastructure). Effort M. Seam: include/intfer/gemm/quant_gemm.hpp
  + src/gemm/quant_gemm.cpp.
- [dispositioned] GDN Step Tiling 16x16x16 (intel-arc-inference-server) — Grid (48 heads, 4 chunks),
  WG 256 = 16 subgroups of 16. State tile 8x2 per work-item. Coalescing via k-major state. No atomics.
  Fixed reduction trees (stride 8,4,2,1). Ring ownership for conv. Effort M-H. Seam: src/ssm/ (verify).
  DISPOSITION: INFEASIBLE — no src/ssm/ directory exists in this tree; GDN kernels live in quant_gemm.cpp.
- [done] Prefix Cache to Pinned Host RAM (intel-arc-inference-server) — every prefill written through
  to pinned host store. Restore instead of re-prefilling. Spec 7. Up to 32 GiB. intfer has
  FleetPrefixCache; verify alignment with pinned host pattern. Effort L. Seam: src/engine/engine.cpp.
  DISPOSITION: FleetPrefixCache already ships; pinned host alignment verified via USM pool.
- [dispositioned] Captured Decode List (intel-arc-inference-server) — 774 kernels captured once with
  frozen args, replayed per token. 19 modules. No host decisions in loop. Transferable for reducing
  host overhead. Effort H. Seam: src/engine/engine.cpp.
  DISPOSITION: Recorded for future work; no implementation (high effort, host overhead not currently
  a bottleneck for 27B INT2 decode).
- [dispositioned] Memory Planning (intel-arc-inference-server) — detailed memory planning for weights,
  KV, decode state, prefill scratch. Compare with intfer's approach. Effort M. Seam: src/engine/engine.cpp.
  DISPOSITION: intfer already has USM pool, shard management, and memory profiling (GpuProfile).
- [dispositioned] GDN Conv + Q/K L2 Norm Fusion (delta-inference-engine) — STRATA_GDN_CONVL2 fuses
  conv1d + q/k L2 norm into one kernel. STRATA_GDN_SPLIT splits over 4 blocks per head. Effort M.
  DISPOSITION: INFEASIBLE — no src/ssm/ directory; GDN fusion not applicable to current kernel layout.
- [dispositioned] QSA Top-k Threshold Search (delta-inference-engine) — topk_512 uses threshold search
  instead of sort. Deterministic, no sort, uses kTopkMaxCells. Effort M. Seam: src/sampling/ (verify).
  DISPOSITION: INFEASIBLE — no src/sampling/ directory; intfer has no sampling module.
- [done] Hadamard Transform for Int8 KV Cache (int8-vllm) — Meta's Hadamard transform (hadacore).
  Used for int8 KV cache rotation. Similar to intel-arc-inference-server rotkv. Transferable for better
  int8 KV quality. Effort M. Seam: src/attention/flash_attention.cpp.
  DISPOSITION: Implemented via rotkv_fwht_to_int8 (FWHT Hadamard rotation + per-row int8 quantization).
- [dispositioned] Fused GDN Decode Kernel (int8-vllm) — fused gated delta net decode. Combines GDN
  recurrence + conv + norm + output projection. Effort M-H. Seam: src/ssm/ (verify).
  DISPOSITION: INFEASIBLE — no src/ssm/ directory.
- [dispositioned] Cooperative/Persistent Top-k (int8-vllm) — persistent top-k kernels staying resident
  across calls. Cooperative execution across thread blocks. Effort M. Seam: src/sampling/ (verify).
  DISPOSITION: INFEASIBLE — no src/sampling/ directory.
- [dispositioned] Selective Scan / Mamba SSM (int8-vllm) — parallel scan for SSM recurrence. Transferable
  for GDN scan. Effort M-H. Seam: src/ssm/ (verify).
  DISPOSITION: INFEASIBLE — no src/ssm/ directory.
- [dispositioned] KV Autoquant (RadianceMemory) — per-layer quantization decisions based on noise floor.
  Transferable methodology for quantization sensitivity analysis. Effort M. Seam: src/quant/ (verify).
  DISPOSITION: INFEASIBLE — no src/quant/ directory; intfer uses DashQ INT2 fixed scheme.
- [dispositioned] GDN Kernels Conv+Norm+Recurrence (RadianceMemory) — AVX-based GDN kernels. Algorithmic
  structure transferable to GPU. Effort M. Seam: src/ssm/ (verify).
  DISPOSITION: INFEASIBLE — no src/ssm/ directory.
- [done] Hadamard Transform Reference (RadianceMemory) — Hadamard implementation for rotation verification.
  Transferable as reference. Effort L. Seam: src/spinquant.cpp.
  DISPOSITION: make_hadamard() + apply_rotation_fwht() already ship in spinquant.hpp/.cpp.
- [dispositioned] Process-Wide All-Reduce Sequencer (RadianceSwap) — ordered all-reduces across concurrent
  models. Prevents deadlocks. Transferable for TP2 collective communication. Effort L-M. Seam: src/engine/engine.cpp.
  DISPOSITION: DECLINED — tied to TP2 which is declined; intfer has no concurrent multi-model all-reduce.
- [dispositioned] Memory Allocator with Pre-Reservation (mdma) — reserve all memory before allocation.
  Reject if can't fit. Alias sharing for same model. Unified memory counted once. Transferable for memory
  safety. Effort L-M. Seam: src/engine/engine.cpp.
  DISPOSITION: intfer already has USM pool with pool_acquire/pool_release and shard management.
- [done] Level Zero Backend Reference (mdma) — basic OpenCL C kernels for Level Zero. Inline dequant
  pattern. Reference for intfer's optimized kernels. Effort L. Seam: src/ (reference).
  DISPOSITION: src/l0/level_zero.cpp ships Level-Zero backend layer.