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
- L0 BCS copy/compute overlap (xe-serve) — dedicated copy-engine (BCS) immediate list + host-visible events (`h2d_bcs/ccs_wait/ccs_barrier_signal`) to overlap H2D/D2H and snapshot transfers with compute. intfer uses one SYCL queue for both; no copy-engine abstraction. Effort M. Seam: src/engine/engine.cpp:1-90. upstream/src/l0_runtime.cpp:640-760.
- Chunk-exact paged KV admission (xe-serve) — per-range chunk commit (`kv_slot_commit_chunks/kv_admit`) so admission matches 2MiB-page rounding / all-or-nothing mapping; avoids over-admitting long requests and OOM retries. Effort M. Seam: src/engine/engine.cpp:1-90. upstream/src/kv_pool_admission.hpp:70-136.
- Spin-then-block host sync (xe-serve) — polls L0 completion briefly (`_mm_pause`/yield window) then blocks; lowers host sync latency for short decode steps. Effort S. Seam: src/l0/level_zero.cpp. upstream/src/spin_wait.hpp:16-34.
- Peer-buffer UNCOMPRESSED alloc policy (xe-serve) — selects UNCOMPRESSED device allocations for peer-written buffers (`XE_UNCOMPRESSED=peer/all/none`) to avoid peer-read corruption on Xe2 stacks; affects TP/PP transport safety. Effort M. Seam: src/l0/level_zero.cpp. upstream/src/l0_runtime.cpp:96-175,500-560.
- Recorded L0 step command-list replay (xe-serve) — records per-shape decode/verify step bodies into reusable command lists (`begin_record/end_record/execute_recorded`). intfer's engine.hpp mentions SYCL command-graph capture but has no recorded-CL replay. Effort L. Seam: include/intfer/engine.hpp:12-49. upstream/src/qwen4_model.cpp:7921-7940.
- Kernel release-gate decision script (NexN2-B70-Turbo) — promotion bar (+2%) + guardrails (Q4/long-ctx/PPL/MUL_MAT_ID) as executable code, not prose. intfer has no equivalent: scripts/gates only report t/s targets. Effort S. Seam: scripts/gates/test_tp2_27b.sh:7. upstream/summarize_kernel_release_gate.py:31.
- Cross-device run manifest (NexN2-B70-Turbo) — per-run MANIFEST/device.txt/SUMMARY.md so B580 results are attributable (driver, device, commit). intfer has telemetry but no per-run manifest. Effort S. Seam: scripts/telemetry/run_benchmark_harness.py. upstream/run_sycl_pr_cross_device.sh:39.
- CPU-contention decode probe (NexN2-B70-Turbo) — fixed-workload decode t/s under CPU load with a <=10% gate. intfer has no contention probe. Effort S. Seam: scripts/telemetry/run_benchmark_harness.py. upstream/contention_probe.py:34.
- Retrieval-style output head (FlashHead, arxiv 2603.14591) — replaces the dense full-vocabulary lm_head with balanced vocabulary clustering + multiprobe retrieval + full-vocab sampling + selective head quantization; paper reports up to 1.75x model-level speedup (CUDA-class hardware, no Arc/SYCL measurement). Head structure, NOT a weight-format change, so it can in principle sit on DashQ INT2. Bit-exactness vs the dense head must be verified (intfer requires bit-identical greedy). Effort L. Seam: src/engine/engine.cpp:1077 (run_lm_head_f16), docs/seam_audit_b.md:31.
- Head-cost fraction probe (FlashHead motivation) — measure what fraction of 27B per-token time is the lm_head before porting anything: intfer docs already show EMBED+LM_HEAD 0.64 ms (docs/next_plan.md:111) and head kernel ~700us / wall 1.4-4.7ms (docs/seam_audit_b.md:36). Effort S. Seam: docs/next_plan.md:111.
- Drafter's own LM head quantized, k+1 payoff (awesome-b70) — the MTP drafter runs the lm_head every draft step, so quantizing the drafter's head pays k+1 times: +16.8% decode (157.3 -> 183.7) vs +3.2% for the target's head. Target head is already DPAS INT8 (docs/seam_audit_b.md:31); verify the draft producer's head path. Effort S-M. Seam: src/engine/engine.cpp:1077. upstream/results/testq-005-lmhead-retest.md:11-22.
- Fusion matcher hit-count attribution (awesome-b70) — count each fusion matcher's hits to attribute a +15.5% gain and find matchers that never fire (moe_shared_residual_rms, concat_state_direct, gdn_state_io = 0). intfer has fusions but no per-matcher counter. Effort S. Seam: src/engine/engine.cpp. upstream/results/testq-006-sycl-qwen35moe-fusions.md:8-16.
- Mesa driver version in the perf matrix (awesome-b70) — same binary, Mesa 25.3.6 -> 26.2.5 moved 27B decode 13.2 -> 22.9 tok/s; the driver version dominates engine choice, so benchmark records must name it. intfer records do not. Effort S. Seam: scripts/telemetry/run_benchmark_harness.py. upstream/performance.md.
- Driver-stack-keyed tuned-state invalidation (arc-llama) — fingerprints the driver/engine stack + model and resets tuned values when the stack changes (autotune.py:76-198 driver_stack_key/compute_fingerprint/fingerprint_matches/reset_tuned_state_if_stale). Complements the Mesa-version finding: a tuned result is only valid for the stack it was measured on. intfer has no fingerprinting of this kind. Effort S. Seam: scripts/telemetry/manage_baselines.py. upstream/src/arc_llama/autotune.py:76-198.
- Confirmation-gated MTP tuning (arc-llama) — stages MTP knobs (spec_type, spec_draft_n_max, spec_draft_p_min...), restores originals on every exit unless a winner passes fresh confirmation measurements. intfer sets draft knobs by env with no staged tuner. Effort M. Seam: src/engine/engine.cpp. upstream/src/arc_llama/mtp_tuning.py:9-35.
- Per-process VRAM accounting (arc-llama) — per-card VRAM from sysfs by PCI slot and per-PID VRAM from /proc. intfer telemetry is card-level only. Effort S. Seam: scripts/telemetry/collect_box_telemetry.sh. upstream/src/arc_llama/benchmark.py:83-198.
- Draft-candidate discovery/ranking (arc-llama) — enumerates and ranks draft models by family and weight size, resolves the confidence flag. intfer's draft path is a single configured source. Effort M. Seam: src/engine/engine.cpp. upstream/src/arc_llama/speculation.py:25-130.
- SYCL command-graph replay with eager fallback (qwengine-b70) — captures the per-step body into `sycl_exp::command_graph` and replays via `ext_oneapi_graph`, falling back to eager body replay when capture fails/disabled. engine.hpp documents command-graph capture but no graph object exists in intfer source. Effort M. Seam: include/intfer/engine.hpp:28. upstream/src/core/sycl/decode_graph_sycl.cpp:47-150.
- Eager-vs-graph policy by TP degree (qwengine-b70) — eager in-order dispatch is ~750 us/step faster at TP1 on BMG, graphs win at TP2; intfer has no TP-degree policy. Effort S. Seam: include/intfer/engine.hpp:12-13. upstream/src/model/step_graph.cpp:86-95.
- Two-row-per-SG16 GEMV at T=1 (qwengine-b70) — one SG16 serves 2 output rows sharing one activation load when N is large; intfer's M=1 INT2 split-K has no 2-rows-per-subgroup variant. Effort M. Seam: src/gemm/quant_gemm.cpp:1934-1961. upstream/src/kernels/linear/sycl/linear_sycl.cpp:929-1006.
- Per-shape Split-K / XMX crossover table (qwengine-b70) — sweep-derived rule picks the kernel per exact (N,K,T) shape instead of one default; intfer has a single opt-in split-K gate and one S heuristic. Effort M. Seam: src/gemm/quant_gemm.cpp:785-815. upstream/src/kernels/linear/sycl/linear_sycl.cpp:1328-1386.
- Fused down-projection with inject helper WGs (qwengine-b70) — one launch does RMSNorm(4-stream) + down GEMM in registers + helper WGs that write each Xn stream and inject row, removing an Xn global round trip (~240 launches/token on Qwen4 GR). Effort M. Seam: src/gemm/quant_gemm.cpp:4462-4481. upstream/src/kernels/gr/sycl/gr_sycl.cpp:83-308.

- Stochastic speculative verify (Leviathan residual) for sampled draft (poorseek) — upstream carries sampled-draft + `min(1,p/q)`/residual verify; intfer spec is greedy exact-match only. Effort M. Seam: examples/intfer_cli/main.cpp:12629-12712. upstream/sycl/include/strata/dsv41/sampler.hpp:52-98.
- Xe subgroup GDN prefill recurrence shape (poorseek, informed-from-scratch) — 1-barrier/token subgroup-shuffle recurrence vs intfer scalar per-WI kd loops; FP32-state/kernel-shape only (no weight-format wall). Effort M. Seam: src/gemm/quant_gemm.cpp:4206-4360. upstream/sycl/include/strata/prefill/gdn_xe.hpp:19-104.
- Dedicated L0 copy-engine queue for async H2D copies (poorseek) — overlap-only copy path vs single in-order compute queue per device. Effort S. Seam: src/device/device_manager.cpp:52, src/engine/engine.cpp:4171-4240. upstream/sycl/src/core/copy_queue.cpp:73-139.
- Fused GDN preprocess (Lumine2-XPU, informed-from-scratch) — fuse l2norm(q/k)+repeat_interleave+sigmoid+softplus into one pass (activations only). Effort M. Seam: src/gemm/quant_gemm.cpp. upstream/server/sash/kernels/kernels.py:1510-1600.
- Dev2dev handoff path A/B harness (intel-arc-local-ai) — measure peer/L0-direct/host-staged; upstream shows decode within noise so avoid wasted copy-path work on no-P2P B580. Effort S. Seam: src/engine/engine.cpp:4171, include/intfer/engine.hpp:255. upstream/bench/harness/dual_split_bench.py:72.
- Commit-ceiling / job-memory guard for large-ctx probes (intel-arc-local-ai) — refuse over-commit and cap process commit to avoid machine hangs. Effort S. Seam: scripts/telemetry/run_benchmark_harness.py:8. upstream/bench/harness/dual_ctx_probe.py:35.
- Page-cache warmup / cross-run contamination discipline (intel-arc-local-ai) — warmup discard + cross-run cache contamination rule for dual-device benches. Effort S. Seam: scripts/gates/test_tp2_27b.sh:7, scripts/telemetry/run_benchmark_harness.py:8. upstream/bench/notes/dual-b65-prep.md:153.
- XMX M=2..8 verify split-k GEMM (XeDeek) — extend XMX path below M>=8 with in-kernel SLM split-k for verify micro-batches. Effort M. Seam: src/gemm/quant_gemm.cpp:2438-2660, src/engine/engine.cpp:2668-2725. upstream/src/kernels/esimd_w4a16_gemv.cpp:15-220.
- LSC cache-hint properties for ESIMD loads/stores (XeDeek) — canonical streaming-weight / cached-activation / streaming-store props. Effort S. Seam: src/gemm/quant_gemm.cpp:31. upstream/src/kernels/esimd_lsc_props.hpp:16-116.
- Device top-k logits extract for sampled decode (XeDeek) — GPU register/SLM top-k to avoid full-vocab logits D2H+host heap on sampled path. Effort M. Seam: examples/intfer_cli/main.cpp:9813-9860, src/sampling/topk.cpp:10-69. upstream/src/kernels/esimd_dflash2.cpp:72-275.
- Hoist getenv/shape selection out of hot decode path (XeDeek) — pre-resolve kernel/shape choices once. Effort S. Seam: src/gemm/quant_gemm.cpp:656-790. upstream/crates/xedeek-l0/src/hot_kernels.rs:1-60.
- Bounded-spin event wait before blocking synchronize (XeDeek) — short spin then block to cut wake jitter on microsecond kernels. Effort S. Seam: src/l0/level_zero.cpp:1-74. upstream/crates/xedeek-l0/src/event.rs:22-25.
- ZES_ENABLE_SYSMAN runtime preflight/export (ollama-intel-arc) — ensure sysman visible for VRAM split; currently silent fallback to even split. Effort S. Seam: src/engine/engine.cpp:658, examples/intfer_cli/main.cpp:1828-1832. upstream/docker-compose.ollama-sycl.yml:20.
- Configurable VRAM headroom margin (ollama-intel-arc) — replace hardcoded 128MiB margin with a knob (like OLLAMA_GPU_OVERHEAD). Effort S. Seam: examples/intfer_cli/main.cpp:2132-2144. upstream/.env.example:46.
- SYCL/UR immediate-command-list env A/B probe (ollama-intel-arc) — measure host-submit latency effect of immediate command lists. Effort S. Seam: src/device/device_manager.cpp:52. upstream/docker-compose.ollama-sycl.yml:22-23.
- Dual-card power/clock equalization record (SergiioB cookbook) — capture/align power1_cap and max_freq across both cards; TP/PP paced by slower card. Effort S. Seam: scripts/telemetry/collect_thermal_power.sh:1, scripts/telemetry/collect_box_telemetry.sh:1. upstream/docs/qwen38-27b/RECIPES-B70.md:28-75.
- Benchmark shape manifest + compiler (SergiioB cookbook) — required run-shape fields and raw-to-summary compilation to prevent mixed/unspecified claims. Effort S. Seam: scripts/bench/bench_chat.sh:105, scripts/telemetry/run_benchmark_harness.py:1. upstream/docs/BENCHMARK-FORMAT.md:6-21.
- Spec-vs-serial greedy parity gate (SergiioB cookbook) — record drafted-vs-serial greedy identity on fixed items. Effort S. Seam: scripts/gates/test_oracle_equiv.sh:1, examples/intfer_cli/main.cpp:12637. upstream/docs/BENCHMARK-FORMAT.md:91-100.
- Prefix-cache + speculative correctness probe (SergiioB cookbook) — fresh cache-hit correctness evidence for cache-on speculative configs. Effort S. Seam: examples/intfer_cli/main.cpp:12637, src/engine/engine.cpp. upstream/docs/qwen38-27b/QWEN38-VLLM-XPU.md:129-136.
- Decode/prefill cap-sensitivity A/B harness (SergiioB cookbook) — controlled 150W vs 230W A/B with measured draw per cell. Effort S. Seam: scripts/telemetry/collect_thermal_power.sh:1, scripts/bench/bench_chat.sh:105. upstream/docs/qwen38-27b/QUANT-FORMAT-SHOWDOWN-B70.md:97-109.
- Pipelined host-memory TP reduce-scatter (inferzero, no-P2P path) — overlap PCIe directions for prompt-chunk TP sums; f16 pipeline with f32 overflow failsafe; P2P/devsync excluded. Effort L. Seam: src/engine/engine.cpp:4020-4044. upstream/zero/mgpu/engine_tp.h:435.
- TP watchdog/io_beat progress signal (inferzero) — count SSD/kernel-build progress to avoid false multi-GPU hang timeouts (reliability). Effort S. Seam: src/engine/engine.cpp:4091. upstream/zero/mgpu/engine_tp.h:97.
- Chunked GatedDeltaNet prompt prefill kernel (inferzero, informed-from-scratch) — chunked GDN prompt recurrence (XMX-capable shape) instead of per-token path. Effort L. Seam: include/intfer/gemm/quant_gemm.hpp:819, src/gemm/quant_gemm.cpp:4206-4360. upstream/zero/kernels/ops_gdn.cl:5.
- Native L0 command-list decode/verify replay (Aila, non-SYCL) — persistent L0 CL replay for decode+verify; A/B against known SYCL-graph loss on B580. Effort L. Seam: include/intfer/l0/level_zero.hpp:20, include/intfer/engine.hpp:12-13. upstream/src/models/Qwen4ExpL0Decode.cpp:1354.
- Device argmax + Top2 margin tail output (Aila) — extend argmax to return winner + top-2 margin for confidence gating. Effort S. Seam: include/intfer/gemm/quant_gemm.hpp:1031-1041, examples/intfer_cli/main.cpp:2875. upstream/src/models/Qwen4ExpL0Decode.cpp:1013.
- Margin-gated adaptive verify chunk width (Aila) — shrink uncertain speculative verify width using draft top1/top2 margin. Effort S. Seam: examples/intfer_cli/main.cpp:12637,12629-12712. upstream/src/models/DFlash2Runtime.cpp:1074-1087.
- Async copy-engine rollback checkpoint capture (Aila) — overlap GDN/PLE checkpoint capture with drafter compute on copy queue. Effort M. Seam: examples/intfer_cli/main.cpp:5708-5714. upstream/src/models/DFlash2Runtime.cpp:571-942.
- Host-resident embedding table + pinned-row H2D gather (Aila) — keep embed on host/mmap, gather selected rows into pinned buffer. Effort M. Seam: examples/intfer_cli/main.cpp:11945-11947. upstream/src/models/Qwen4ExpL0Decode.cpp:487.
- Split-K decode attention score partition (Aila) — partition one query head KV walk across splits to reduce long-context decode tail latency. Effort M. Seam: src/attention/flash_attention.cpp:28-183. upstream/src/ops/DFlash2L0Ops.cpp:704-730.
- PP2 async stage overlap / drop per-handoff wait (XeMaya) — overlap copy+compute across PP stages instead of host-wait per boundary. Effort M. Seam: examples/intfer_cli/main.cpp:1114-1287, src/engine/engine.cpp:4171-4225. upstream/include/strata/core/verify.hpp:244-279.
- Auto PP split/capacity planner for 2x GPUs (XeMaya) — choose split by predicted stage time/headroom instead of static mapping. Effort M. Seam: examples/intfer_cli/main.cpp:1061-1080, include/intfer/engine.hpp:238-272. upstream/include/strata/program/split_rules.hpp:102-139.
- XMX large-GRF/kernel-build capability gate (XeMaya) — probe XMX/large-GRF support once before selecting path to avoid fallback/retry. Effort S. Seam: src/gemm/quant_gemm.cpp:2431-2590. upstream/src/kernels/xe/xmx_gemm.cpp:195-247.
- VRAM-full degradation instead of abort on shard/KV allocation (B70 bugfix bundle) — fall back to host-visible/shared USM or fail gracefully instead of std::abort on OOM. Effort M. Seam: src/engine/engine.cpp:245-272, examples/intfer_cli/main.cpp:5438-5452. upstream/patches/0001-SYCL-fix-reorder-crash-when-device-memory-is-full.patch:41-52.
- Clear optimization flag only after successful optimization (B70 bugfix bundle) — defensive invariant to avoid stale reordered/optimized state on partial failure. Effort S. Seam: src/engine/engine.cpp:3744-3766. upstream/patches/0001-SYCL-fix-reorder-crash-when-device-memory-is-full.patch:192-196.
- Relaxed Level-Zero allocation limit / chunked KV slabs for >4GB (B70 bugfix bundle) — handle UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS / chunking for very large KV. Effort S. Seam: examples/intfer_cli/main.cpp:4986-5452. upstream/docs/tuning.md:10.
- Size-thresholded oneMKL-vs-own-kernel routing (B70 bugfix bundle) — route by FLOP/size threshold rather than coarse M>=8 gate only. Effort S. Seam: src/gemm/quant_gemm.cpp:3275-3291. upstream/patches/0001-sycl-route-small-f32-matmuls-to-oneMKL-bypass-oneDNN.patch:19-20.
- Power-cap knob + measured ceiling record (duncanmcqueen cookbook) — set/capture power1_cap (note 230W ceiling on B70-class, B580 limit differs) and restore after bench. Effort S. Seam: scripts/telemetry/collect_thermal_power.sh:20. upstream/docs/qwen38-27/QWEN38-VLLM-XPU.md:122-128.
- CUDAGraph memory not utilization-accounted lesson (duncanmcqueen cookbook) — treat graph capture memory as unaccounted; keep capture off or reserve deterministic margin. Effort S. Seam: include/intfer/engine.hpp:12-16. upstream/docs/qwen38-27/QWEN38-VLLM-XPU.md:578-635.
