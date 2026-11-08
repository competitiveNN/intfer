---
name: review-engine-sources
description: >
  Review the upstream repos listed in docs/engines/SOURCES.txt one at a time and
  record transferable optimizations for intfer (27B Qwen 3.8 INT2 on 2x Intel
  Arc Pro B580; priority tensor parallel 2, then pipeline parallel 2). Clone
  each repo, analyze it, append candidates to docs/engines/TODO.md (directly
  helps the 27B path) or docs/engines/TODO_EXTRA.md (future models/other
  features), write a per-source analyzed file, update survey_dispositions.txt
  and REVIEWED.md, and remove the URL from SOURCES.txt. Use when the operator
  asks to review engine sources or process SOURCES.txt.
---

# Review engine sources (SOURCES.txt)

Work through `docs/engines/SOURCES.txt` **one repo at a time**. Never clone
all at once; finish and record one repo before starting the next.

## Target (fixed)

- Model: Qwen 3.8 27B, DashQ INT2.
- Hardware: 2x Intel Arc Pro B580 (no P2P between cards).
- Priority 1: tensor parallel 2 (TP2).
- Priority 2: pipeline parallel 2 (PP2).
- Weight-format wall: DashQ INT2. Anything requiring re-quantisation or a
  different weight format is REJECTED for the 27B path (record in TODO_EXTRA
  only if interesting for future models).

## Per-repo procedure

1. **Pick next URL** from `docs/engines/SOURCES.txt` (skip blank/comment lines).
   If none remain, report done.

2. **Clone** into `upstream_clones/<repo-name>` if not already present:
   `git clone <url> upstream_clones/<name>` (read-only; do not modify).

3. **Survey** the clone. Read README/docs first, then **read the actual source code**
   deeply — kernels, runtime, memory management, attention, GEMM, KV cache, SSM/GDN,
   scheduling, multi-device. Do NOT dismiss based on language, hardware class, or
   superficial structure. Find transferable algorithmic patterns even if the code
   is in a different language or targets different hardware. Focus on dense 27B path:
   GEMM, attention, KV, SSM/GDN, scheduling, multi-device. Ignore image/voice/MoE
   unless it informs a future item.

4. **Classify each candidate**:
   - `TODO.md` — directly helps the 27B INT2 path on 2xB580 (TP2/PP2).
   - `TODO_EXTRA.md` — future models, other hardware, MoE, or non-DashQ
     formats.
   - Rejected — record reason (weight-format wall, no-P2P, wrong op, etc.).

5. **Write** `docs/engines/analyzed/<name>.txt` with a header, a
   pipe-delimited record per candidate (NAME | upstream file:line | what it
   does | intfer seam | round trips/launches removed | weight-format wall?
   no-P2P? | effort | already shipped?), and a conclusion. Cite paths as
   `upstream/<clone-relative>` or `intfer/<repo-relative>`, never absolute.

6. **Update** `docs/engines/survey_dispositions.txt` with the per-repo
   dispositions (one of COPIED-AS-IS / INFORMED-FROM-SCRATCH / REJECTED WITH
   REASON / ALREADY SHIPPED).

7. **Update** `docs/engines/REVIEWED.md` (add the URL + one-line note) and
   remove the URL from `docs/engines/SOURCES.txt`.

8. **Append** candidate lines to `docs/engines/TODO.md` / `TODO_EXTRA.md`
   (do not duplicate; mark `[done]` only if already shipped).

9. **Do not commit** unless the operator asks. Report a summary.

## Deep code inspection rule

Every review MUST include reading actual source files (kernels, runtime, memory management),
not just READMEs or summaries. Dismissing a project based on language, hardware class,
or superficial structure is NOT acceptable. Even if FFI would be needed, the algorithmic
idea may be transferable. Record concrete technical reasons verified by code inspection.

## Absence-claim rule

Any "not present in intfer" claim must be verified by a fresh case-insensitive
grep of `intfer/src` and `intfer/include` (multiple spellings: snake_case,
kebab-case, CamelCase). Single-spelling greps are a known defect (audit-log
failure mode #35).

## Citation rule

Every candidate cites `upstream/<clone-relative path>:line` and, where
relevant, the intfer seam `intfer/<repo-relative path>:line`. Bare basenames
are refused by the checkers.
