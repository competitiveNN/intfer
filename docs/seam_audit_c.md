# Audit C: 27B TP=2 decode — device-act seam extensions (Option B audit)

Date: 2026-11-08. Load-insensitive (nk/nw/nr counters only; no tok/s claims).
Reference: PLAN.md §4 Step 1, PLAN.md §5 Option B, next_plan.md §4 Step 1.

**Objective**: Rank the four Step 1 candidates from next_plan.md with nk/nw/nr deltas
and state why each is declined on 27B TP=2. All analysis is load-insensitive
(counters, VRAM arithmetic, launch counts) — no wall-time quotes.

---

## 1. Baseline: 27B TP=2 decode GEMM inventory (per next_plan.md §2)

Per-token GEMM inventory at 27B TP=2 decode (TAB-on ceiling 2.82 tok/s):

| Layer type | Count | Per-layer wave items | Launches per device (wave) | Launches per device (fused where applicable) |
|------------|-------|---------------------|----------------------------|---------------------------------------------|
| Full-attn (qkv-wave-3 + k/v + q seq + o) | 16 | 3 (q/k/v) + 3 seq = 6 | 6 per device | — |
| LA (qkv/z/b/a wave-4 + la_out) | 48 | 4 (qkv/z/b/a) + 1 = 5 | 5 per device | la_out_tp2 saves 1 D2H (eligible only on FP16-act) |
| MLP (gate/up wave + down) | 64 | 2 (gate/up) + 1 = 3 | 3 per device | run_mlp_gateup saves 2 (4→2 nk) on INT2 only |
| lm_head | 1 | 1 (batched) | 1 per device | — |

Total per-token launches (wave fallback, TP=2):
- 16 × 6 = 96 (full-attn)
- 48 × 5 = 240 (LA)
- 64 × 3 = 192 (MLP)
- 1 = 1 (lm_head)
- **529 launches per device per token**

Measured counters (from next_plan.md, 65 tokens):
- nk = 63,488 / 65 = **977 per token per device**
- nw = 63,488 / 65 = **977 per token per device**
- nr = 16,384 / 65 = **252 per token per device**

These are the load-insensitive baselines. Every candidate below must be
evaluated against **nk/nw/nr deltas**, not tok/s.

---

## 2. Candidate #1: TP=2 fused MLP (gate/up wave + down on-device)

**What it would change**: Current TP=2 MLP path uses `run_linear_wave` for
gate/up (2 items × 2 devices = 4 launches → nk=4) + separate `run_linear_tp`
for down (2 launches → nk=2). Total nk=6 per MLP layer. Fused MLP on TP=2 would
chain gate/up → silu-mul → down on-device, reducing to 2 launches per device
(gate/up fused = 2, down = 0 additional wait). **nk delta: -4 per MLP layer**.
Across 64 MLP layers: **nk reduction of 256 per token per device**.

**Why declined (load-insensitive VRAM arithmetic):**
- Qwen3.8-27B weights (INT2/INT4 group-quantized):
  - gate: N=17408, K=5120, INT2 g16 → 22.28 MB full, 11.14 MB per device N/2
  - up: N=17408, K=5120, INT4 g64 → 44.56 MB full, 22.28 MB per device N/2
  - down: N=5120, K=17408, INT2 g16 → 22.28 MB full, 11.14 MB per device N/2
- Current TP=2 steady-state VRAM (from next_plan.md): 11.27/10.94 GB of 12 GB
  (94% occupancy before workspaces/KV/transients)
- Fused MLP needs full-N gate/up weights resident on each device to avoid
  cross-device reads: extra gate half (11.14 MB) + up half (22.28 MB) =
  **33.42 MB per layer × 64 = 2.14 GB per device**
- Total would be 11.27 + 2.14 = **13.41 GB** on a 12 GB device → **OOM**

**Variants considered:**
- On-demand peer staging: ~33 MB H2D × 64 layers = 2.1 GB/token transfers
  (vs ~92 ms transfer budget measured) → exceeds budget
- Down K-split: needs P2P partial-sum machinery (new invention, not a seam)
- Down row-split N/2: no cross-talk needed, but gate/up weights to feed it
  still don't fit

**Verdict**: **DECLINED — VRAM arithmetic violation, not a knob.**

nk/nw/nr delta if it *could* work (hypothetical):
- nk: -256 per token (-26% of baseline 977)
- nw: -256 per token (-26%)
- nr: unchanged (readback still needed for down output)

---

## 3. Candidate #2: lm_head input seam (final-norm output → head GEMM)

**What it would change**: Current path does FP32→FP16 convert + H2D of final-norm
output (M×5120 = 1×5120 = 10 KB FP16) before lm_head GEMM. A devact seam would
keep the convert+H2D on-device. **Launches saved: 1 per device per token**.
nk delta: -1 per token (0.1% of baseline).

**Why declined:**
- Measured nk contribution of lm_head: 1 launch per device per token
- The *output* side (lm_head FP16 logits → host vocab convert + argmax) is
  0.5 MB D2H + 248K element convert — this is where the time is, and an
  *input* seam doesn't touch it
- Next_plan.md §4.1: "1 convert+H2D saved of 977 launches — negligible alone"

**Verdict**: **DECLINED — negligible nk delta (0.1%), wrong side of the GEMM.**

nk/nw/nr delta:
- nk: -1 (-0.1%)
- nw: -1 (-0.1%)
- nr: unchanged (still need D2H for logits)

---

## 4. Candidate #3: LA wave-4 → conv FIR (device prep kernel)

**What it would change**: LA layers (48) each run qkv/z/b/a as a 4-item wave.
Current: 4 launches per device (wave) + host conv FIR on qkv output (10240×4 taps).
A device prep kernel (`la_conv_prep` already exists) would save 1 D2H of 48
(qkv only; z/b/a stay host). **Launches saved: 1 D2H per LA layer = 48 per token**.
But adds 1 `la_conv_prep` kernel launch per device per LA layer = 48 new launches.

**Net launch count**: 0 change (swap D2H for kernel launch).
nk delta: 0 (kernel launch replaces D2H in counter terms).

**Why declined:**
- Conv stays host scalar (10240×4 taps); device kernel only saves the D2H
- z/b/a outputs (SSM prep + norm) remain host-consumed — no chain fusion
- Next_plan.md: "weak, skip"

**Verdict**: **DECLINED — zero nk delta, no chain fusion.**

nk/nw/nr delta:
- nk: 0 (launch-for-launch swap)
- nw: 0
- nr: -48 (one fewer D2H per token) — but nr is already 252, so -19%

---

## 5. Candidate #4: Cross-layer wait collapsing

**What it would change**: If multiple device-resident GEMM chains could run
without host waits between them, wait_count (nw) could drop. Requires
device-resident chains first — i.e., Candidate #1 (fused MLP) as prerequisite.

**Why declined:**
- Blocked behind #1 (needs device-resident chains)
- #1 is VRAM-blocked
- Without #1, every GEMM round-trip pays host wait (nw baseline = 977)

**Verdict**: **DECLINED — blocked behind #1, which is VRAM-blocked.**

nk/nw/nr delta (hypothetical, if #1 worked):
- nk: unchanged (same launches, just grouped waits)
- nw: could approach nk if all chains device-resident (max -977 = -100%)
- nr: unchanged

---

## 6. Summary table (load-insensitive nk/nw/nr deltas)

| Candidate | nk delta | nw delta | nr delta | Status | Blocker type |
|-----------|----------|----------|----------|--------|--------------|
| #1 TP=2 fused MLP | -256 (-26%) | -256 (-26%) | 0 | DECLINED | VRAM (13.4 GB > 12 GB) |
| #2 lm_head input | -1 (-0.1%) | -1 (-0.1%) | 0 | DECLINED | Wrong side (output is bottleneck) |
| #3 LA prep kernel | 0 | 0 | -48 (-19%) | DECLINED | Zero launch reduction |
| #4 Cross-layer wait | 0 | up to -977 (-100%) | 0 | DECLINED | Blocked by #1 |

**Conclusion**: Step 1 has **NO implementable seam on 27B TP=2**. All four
candidates are declined by load-insensitive measurement (VRAM arithmetic,
launch count, dependency chain). The device-act seam family is **EXHAUSTED**
on this hardware for the 27B TP=2 decode path.

---

## 7. What IS actionable (load-insensitive, no hardware)

Per PLAN.md §5 Option B and §6 "Next steps not started":

| Item | Type | Hardware needed? | Status |
|------|------|------------------|--------|
| Knob sweep A/B of `INTFER_DECODE1_WG` / `INTFER_XMX_WG` / `INTFER_LA_CONV_PREP_WG` via `scripts/knob_sweep.sh` | Operator A/B on counters | **Yes** — B580 + quiet box (load1<2) | Script ready, operator-gated |
| Document operator handoff for `knob_sweep.sh` (3 geometry knobs, product enumeration, paired rounds, spread-floor rule) | Doc | No | **This audit** |
| Greatjedi checkpoint acquisition for quant comparison | External | No | AVAILABLE ON HF — requires download |
| OpenVINO NPU probe (`dlopen libopenvino_c.so.2520`) | Code | **Yes** — NPU hardware | NOT connected (lib only in container) |

**Remaining code work (load-insensitive, no hardware):**
- None — all flags default-ON, dead code removed, gate tally 20 PASS

---

## 8. Standing constraints reaffirmed

- Decide on `nk`/`nw`/`nr` + host buckets, never tok/s
- Retire wall-time benchmark queue on contended box; counters immune to load1
- No 27B loads in agent sessions; operator runs A/B
- Stream-identity gates before any perf claim
- Quiet rule: no tok/s quotes unless box load1<2 sustained

---

*This audit is the Option B deliverable per PLAN.md §5. No code changes proposed;
all remaining work is operator-gated on B580 hardware with quiet-box discipline.*