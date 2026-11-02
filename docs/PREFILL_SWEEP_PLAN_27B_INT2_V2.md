# 27B int2 v2 Prefill Perf Sweep Plan — 9pm–5am Window

## Goal
Improve prefill speed (TTFT) and token generation (tg) counters for 27B int2 v2 on 2× B580 @ --tp 2.
Decide on load-insensitive counters (nk/nw/nr + host buckets: submit/waitblock/copy/readback/usm_write), never tok/s.

## Prerequisites (operator)
- 2 GPUs enumerating: `scripts/gpu_recover.sh verify` -> 0 = 2 devices
- Model artifact present: `/var/home/fra/data/models/intfer/Qwen3.8-27B-int2-v2.intifer`
- Build current: `cmake --build build --target intfer_cli` (rc=0, verified this session)
- This note: run from /var/home/fra/dev/intfer

## Sweep 1 — WAVE_LAUNCH_FUSE prefill fusion lever (highest expected gain)

INTFER_WAVE_LAUNCH_FUSE fuses a wave's independent GEMMs (q/k/v wave-3, z/b/a wave-4, gate/up wave-2) into ONE parallel_for per device per wave: one submit + one wait + one readback per device per wave instead of N. Bit-exact by construction; correctness proven by the gate arm at test_tp2_27b.sh:2432. Pre-read [wave-launch-fuse] announcement in every round.

Config:
```
INTFER_SWEEP_KNOBS='INTFER_WAVE_LAUNCH_FUSE:-,1|INTFER_DECODE1_WG:-,16|INTFER_XMX_WG:-,16|INTFER_LA_CONV_PREP_WG:-,64'
```

This enumerates 2×2×2×2 = 16 arms, each run twice (paired rounds). Baseline = all knobs unset (shipped default).

Expected impact:
- `submit` and `waitblock` host wall-clock should drop roughly 1/N per wave (N = items per wave).
- `usm_write` and `readback` host buckets unchanged (same D2H transfers).
- `nk`/`nw`/`nr` unchanged (launch-count reduction only, not kernel arithmetic).
- Bit-exact vs baseline — stream-identity gate passes by construction.

## Sweep 2 — Decode work-group width (INTFER_DECODE1_WG)

Config:
```
INTFER_SWEEP_KNOBS='INTFER_DECODE1_WG:-,16,64,256'
```

4 arms × 2 rounds. Measures `kernel` ms, `nk`, `nw`, `nr` for decode M=1 GEMMs. HISTORY.md:4173 records `INTFER_DECODE1_MR` measured LOSS (2.3x slower, do not use) — this sweep checks WG width separately, not MR.

## Sweep 3 — Combined prefill fusion + decode width

Config:
```
INTFER_SWEEP_KNOBS='INTFER_WAVE_LAUNCH_FUSE:-,1|INTFER_DECODE1_WG:-,16,64,256|INTFER_XMX_WG:-,16|INTFER_LA_CONV_PREP_WG:-,64'
```

2×3×2×2 = 24 arms × 2 rounds. Full factorial for the prefill fusion × decode width interaction.

## Command template (run in 9pm–5am window)

```
cd /var/home/fra/dev/intfer
export INTFER_MODEL=/var/home/fra/data/models/intfer/Qwen3.8-27B-int2-v2.intifer
export INTFER_QUIET_LOAD=2.0

# Sweep 1 (prefill fusion):
scripts/knob_sweep.sh 3

# Sweep 2 (decode WG):
INTFER_SWEEP_KNOBS='INTFER_DECODE1_WG:-,16,64,256' scripts/knob_sweep.sh 3

# Sweep 3 (combined):
INTFER_SWEEP_KNOBS='INTFER_WAVE_LAUNCH_FUSE:-,1|INTFER_DECODE1_WG:-,16,64,256|INTFER_XMX_WG:-,16|INTFER_LA_CONV_PREP_WG:-,64' scripts/knob_sweep.sh 3
```

Each run writes to `build/knob_sweep_<timestamp>/sweep_table.txt`.

## Success criteria (counters only)

| Counter | Direction | Threshold |
|---------|-----------|-----------|
| submit/waitblock (per wave) | decrease | delta clears max spread across ≥2 paired rounds |
| usm_write / readback | unchanged | delta does NOT clear spread floor |
| kernel ms | decrease | delta clears max spread (kernel efficiency) |
| nk / nw / nr | unchanged | launch-count reduction does not alter counters |
| matrix_engines | active/used | reachability proof for XMX arms |

Spread-floor rule: a delta must CLEAR the max spread of the two arms compared, across ≥2 paired rounds. A round whose load1 crosses INTFER_QUIET_LOAD (default 2.0) is SKIPPED-CONTENDED and publishes NO figure.

## If WAVE_LAUNCH_FUSE loses

If `INTFER_WAVE_LAUNCH_FUSE=1` shows no counter delta clearing the spread floor, report it as measured-no-effect and fall back to Sweep 2/3 results. Do not interpret tok/s — wall-time benchmarking is retired by the PARAMOUNT DIRECTIVE.

## If a round is SKIPPED-CONTENDED

That round publishes nothing. Re-run with higher ROUNDS (4–6) to get ≥2 usable paired rounds per arm, or run at a quieter box time. Withholding is recorded, never silent.

## Previous artifacts for comparison

- `INTFER_DECODE1_MR` (4 outputs per WI at M=1 INT2 decode): MEASURED LOSS, kernel 2055.1→4698.7 ms (+2.3x). Do not use.
- `INTFER_DECODE1_SPLITK`: MEASURED LOSS, kernel 267→384 ms (+43.8%). Do not promote.
- `INTFER_DECODE1_WVEC`: bit-exact, performance UNKNOWN (kernel bucket only).
- All three geometry knobs (INTFER_DECODE1_WG, INTFER_XMX_WG, INTFER_LA_CONV_PREP_WG): UNMEASURED by rule — operator A/B only.

## Checkers that must stay green

After any sweep-related edit (none expected — this plan is operator-only): check_engine_citations, check_engines_sources_paths, check_durable_claims, check_ladder_sync, check_knob_sweep_contract. All currently PASS.

## Notes

- The v2 artifact (~12.59 GB, ~92% INT4) is preferred over the v1 INT2 artifact (19 GB) — see knob_sweep.sh fallback chain.
- No GPU model load from agent sessions; this is operator-only.
- All edits made this session are tracked-modified, not committed (standing rule: no commit without explicit instruction).