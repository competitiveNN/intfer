# TODO.md — features targeted at the current 27B (DashQ INT2, --tp 2) implementation

Host-side / scheduling / attention items that directly help the Qwen 3.8 27B INT2
path on 2x Arc B580. Ordered roughly by effort.

- [done] Prefix-cache divergence-point learning (gufo) — learn actual divergence point between
  two prompts instead of restoring last grid point; extra checkpoints affordable because
  SSM state is small. Effort S. Seam: examples/intfer_cli/main.cpp pc_note_row / PrefixCache.
- [done] Speculative scratch reserve (gufo) — explicit reserve so a long speculative cycle
  cannot OOM mid-verify. Effort S. Suggest INTFER_SPEC_SCRATCH_RESERVE.
- [done] Per-cohort relative-cost tables for INTFER_SPEC_ADAPT (gufo) — the 1-D accept-EMA half
  is shipped; the per-cohort relative-cost tables (kQ4/Q8 variants) are not. Effort S.
- [done] Device-queried subgroup width (jitllm) — intfer hardcodes kThr=16; query the device
  instead of operator-set. Portability gap, not a perf candidate today. Effort S.
- [dispositioned] Make the demo-only device FlashAttention reachable on the 27B path (arcaine/Strata) —
  today intfer attention is host FP32 scalar; a device path would remove host round trips.
  High effort; weight-format neutral (bf16 activations). Effort L.
- [shipped] KV cache quantization for the host FP32 KV (INTFER_INT8_KV/Q8/Q4/Q5_1/KVaRN) — could reduce
  KV memory/bandwidth on long contexts. Needs validation against DashQ layout. Effort M.
- [study complete] SYCL kernel study from Speedy (fused GDN, native flash attention, KV q4/q8, rope) —
  study only; GGUF quant types differ from DashQ INT2. Effort M.

- Pipeline parallel 2 via coarse layer split (arcint LLAMA_SPLIT_MODE_LAYER) — no allreduce,
  activation handoff only; suits the no-P2P 2xB580 box; second priority after TP2. Partition the
  48 GDN layers by range. Effort L. Seam: examples/intfer_cli/main.cpp (PP path absent today);
  upstream/src/exec/llama_layer_split.h + backend_llama.cpp:556-561,1147.
- GDN rollback by replay instead of full state snapshots (arcint patches 0086/0087) — per-token
  value-delta/key/gate records onto a base state; single-sequence gated, S==128. Reduces GDN
  rollback memory/traffic under speculative verify. Effort M.
- MTP verify row-selection audit (arcint patch 0010) — masked-context nextn row selection
  discipline; correctness check against intfer's verify path, not perf. Effort S.
- Round-trip trim / sync discipline A/B (arcint patch 0083) — skip sync when nothing queued,
  keep KV rotation matrices on cache device, one copy for backend-sampled ids; bit 1 disabled
  under PP. Effort S-M. Seam: src/engine/engine.cpp:2765-2800.
- Fast top-k from logits (arcint patch 0084) — heap replace + sort, avoids full vocab copy +
  partial_sort over 248320 entries; ties/NaN/inf identical. intfer has no top-k symbol today.
  Effort S.
