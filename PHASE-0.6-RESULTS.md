# Phase 0.6 — Intervention smoke test: RESULTS

Status: **PASS** (criteria 1–7). Evidence: `outputs/phase06_transcript.txt` (residual core
1–4), `outputs/phase06_attn_transcript.txt` (attention suppression + determinism, 5–6), and
`outputs/phase06_ablate_transcript.txt` (ablation-vs-importance sanity, 7).

## What Phase 0.6 establishes
The write-side counterpart to Phase 0: nnsight can **intervene** on the 1.5B residual
stream (not just read it), the write path is **faithful**, and interventions produce
**interpretable, measurable** downstream effects. This de-risks the main study's
residual-stream causal validation (patch/ablate/steer the φ concept direction) before any
φ/probe machinery is built. It **also** verifies Thought Anchors' own causal intervention —
*attention suppression* (criterion 5) — a different knob from residual patching, confirming
both the extension's and the reproduction's white-box primitives work on this model.

## How to reproduce
```bash
CUDA_VISIBLE_DEVICES=1 python scripts/phase06_intervene.py   # cotrep env; single GPU
```
Single visible GPU so cross-trace patching is device-trivial. Write idiom: all tensor
slicing done **outside** the trace; a whole `[1, seq, hidden]` tensor is assigned back to
`model.model.layers[L].output` inside it (robust against nnsight 0.7 API drift).

## Verification evidence (verbatim)
Clean: A `"The capital of France is the city of"` → `' Paris'`;
B `"The capital of Japan is the city of"` → `' Kyoto'` (the 1.5B's pre-1869 answer — a
factual quirk, but a clean content token for the demo).

- **[1] Null intervention is a no-op (the canary).** Writing the captured clean L14
  activation back yields logits with `max|Δ| = 0.000e+00`, **bit-identical**. The write
  path substitutes values faithfully and the harness perturbs nothing by itself — so
  everything below is trustworthy.
- **[2] Zero-ablation propagates.** Zeroing the last-position residual at L14 changes the
  last-token logits by `max|Δ| = 14.97` (logit scale ~13.6) and flips the argmax
  `' Paris' → '_'`. Writes reach the output.
- **[3] Directional steering is interpretable.** Adding `α·unit(lm_head.weight[' Kyoto'])`
  to the final-layer last-position residual (`||resid|| = 432.7`) raises `logit[' Kyoto']`
  monotonically and lifts it from **rank 9665 → rank 0**:

  | α | 0 | 108 | 216 | 325 |
  |---|---|---|---|---|
  | logit[' Kyoto'] | −1.17 | 24.75 | 46.75 | 63.00 |
  | rank | 9665 | 0 | 0 | 0 |

  Exactly the behavior the pinned `lm_head ∘ norm` decode predicts.
- **[4] Activation patching A←B carries semantic content, with the expected
  layer-dependence.** Injecting B's last-position residual into A's run at layer L:

  | patch layer | logit[' Kyoto'] in A | A argmax |
  |---|---|---|
  | (clean) | −1.17 | ' Paris' |
  | L7 | −1.20 | ' Paris' |
  | L14 | −1.75 | ' Paris' |
  | L21 | **+5.25** | ' Paris' |

  Late layers carry the answer-relevant content (L21: +6.4 toward B); a single late-position
  patch moves A toward B without fully overriding the strong "Paris" prediction. This is the
  exact causal-tracing primitive the φ validation needs.

- **[5] Attention suppression (Thought Anchors' intervention) works and is interpretable.**
  Masking all attention (every layer/head) toward sentence 1's span — implemented by writing
  `-inf` into the additive mask's suppressed key columns via a `self_attn` forward pre-hook
  (eager attention; mask shape `(1,1,8,8)`; GQA needs no special handling since the mask is
  per-key-position, head-agnostic) — **breaks an in-context copy**: for
  `"The winner is Marcus. The winner is"`, P(`' Marcus'`) collapses **0.46 → 0.00**, the
  argmax flips `' Marcus' → ' the'`, KL(supp‖clean) = 2.18, `max|Δlogit| = 11.45`. Position
  0 is kept un-suppressed so no query row is fully masked (which would NaN the softmax).
- **[6] Intervention determinism.** Both the attention suppression and a residual
  zero-ablation are **bit-identical across two runs** — interventions are reproducible, the
  write analogue of Phase 0's read determinism.

- **[7] Sentence-span ablation tracks black-box importance (sanity).** Zeroing each scored
  sentence's residual span at L4 (forward hook) and measuring the mean next-token KL over
  the post-`</think>` answer region (teacher-forced on prompt+trace), over 16 measurable
  sentences (8 lowest + 8 highest importance): the white-box ablation effect **correlates
  with black-box importance, Spearman ρ = 0.68 (p = 0.004)**, and high-importance sentences
  perturb the answer **~6× more** than low (mean KL 0.002 vs 0.000). The two notions of
  importance agree **directionally**. *Caveat:* absolute effects are tiny — a single-sentence
  residual ablation barely moves a *teacher-forced* answer region (the trace has ~90 other
  sentences + the answer setup), consistent with the black-box finding that most sentences
  are low-importance. A fully faithful analog would re-generate from the ablated state (as
  the black-box metric does); not needed for a sanity check.

## Key findings
- The nnsight 0.7 write idiom `model.model.layers[L].output = <whole tensor>` works and is
  bit-exact for a null edit — confirmed by criterion 1 (`max|Δ|=0`). No trace-scope
  surprises with whole-tensor assignment + outside-the-trace slicing.
- Patching effect is **layer-dependent** (nil at L7, clear at L21), consistent with
  answer-relevant content concentrating in later layers — evidence the patch is doing
  something semantically real, not trivial.

## What is intentionally NOT done
- No φ estimator, probes, or capture-to-disk — Phase 1+ machinery, still deferred.
- Attention suppression (5) and span ablation (7) used forward hooks on the HF model (the
  robust mechanism), **not** nnsight's intervention API; the main study may keep the hooks or
  port them. Criterion 7 teacher-forces the answer region (a cheap proxy) rather than
  re-generating from the ablated state.

## Engineering notes for the main study
- **nnsight `trace` retains the whole computation graph** and OOM'd on ~2k-token sequences
  (Phase 0 only traced ~14-token prompts). For long sequences, use a plain `no_grad` forward
  with a forward hook, and save only the slice you need (not the full `[seq, 152k]` logits).
- Keep position 0 un-suppressed in attention masking (criterion 5) to avoid an all-masked
  softmax row (NaN).

## Files
- `PHASE-0.6-PLAN.md` — the plan (criteria, non-goals, blockers).
- `scripts/phase06_intervene.py` — criteria 1–4 (residual stream, nnsight).
- `scripts/phase06_attn.py` — criteria 5–6 (attention suppression + determinism, eager + hooks).
- `scripts/phase06_ablate_vs_importance.py` — criterion 7 (ablation vs black-box importance).
- `outputs/phase06_transcript.txt`, `outputs/phase06_attn_transcript.txt`,
  `outputs/phase06_ablate_transcript.txt` — verbatim evidence.
