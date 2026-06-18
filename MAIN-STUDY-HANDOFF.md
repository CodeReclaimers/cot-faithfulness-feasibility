# Preliminary feasibility result — handoff to the main-study planning session

*Self-contained summary of what the preliminary study (Phase 0, Phase 0.5, Phase 0.6)
established, for the Claude session planning the wider experiment. Updated after Phase 0.6
(all intervention primitives verified). All results regenerate from committed code.*

## Verdict: GO
The main study's primary test — a *within-category* association between counterfactual
importance and φ (read-off vs computed-locally) — is **estimable** on the 1.5B (GSM8K).
"GO" = go build the φ/capture machinery; it does **not** mean the effect is present (φ is
unmeasured here). Confirmed on segmentation-corrected units.

## What was established (feasibility)
- **Decisive per-category-spread gate passes:** 5 taxonomy categories contain BOTH clearly-
  high and clearly-low counterfactual importance (≥2 each), incl. the expected anchors
  **Plan Generation** and **Uncertainty Management**. (4 on the 20-problem run; 5 on the
  41-problem corrected-units rebuild.)
- **Usable upper tail:** ~25% of measurable sentences are clearly high-importance (≥10% target).
- **Power:** within-category test powered (≥0.8) at ~10–15 problems for a moderate effect
  (smallest #problems = 15/10/5 for β = 0.2/0.3/0.4), GIVEN assumed φ effect size/noise (φ
  unmeasured). Binding constraint is measurable-sentence YIELD per category, not problem count.

## Counterfactual importance metric (what we reproduced)
Purely **black-box** (sampling + final answers, no internals): resample sentence i from its
prefix many times (Thought Anchors: 100 rollouts; prelim: 64), filter resamples by embedding
cosine to the original (the "different" threshold = dataset-median pairwise cosine), and take
KL[ p(answer | replaced-with-different) ‖ p(answer | kept-similar) ]. High KL = causally
load-bearing ("anchor"). Reproduced + gated on the 1.5B.

## Thought Anchors has THREE methods — status of each here
1. **Black-box resampling importance** — reproduced + gated (GO).
2. **Attention receiver-head analysis** (observational) — not done (optional add).
3. **Attention suppression** (their causal intervention; masks attention weights) — *primitive
   verified* in Phase 0.6; full per-sentence reproduction not run.
The φ read-off/computed-locally measure + residual-stream causal validation is the
**extension beyond Thought Anchors**; its intervention primitives are verified, the φ
measurement machinery is not built.

## Intervention capabilities — VERIFIED (Phase 0.6, criteria 1–7 all PASS)
Every white-box knob the main study relies on works on this model, is interpretable, and is
deterministic (bit-identical across runs):
- **Residual-stream intervention** (the φ causal primitive, via nnsight): write path faithful
  (writing the clean activation back is bit-identical, `max|Δ|=0`); zero-ablation propagates;
  directional steering matches the decode (adding `lm_head.weight[t]` lifts `logit[t]` from
  **rank 9665 → 0**, consistent with `lm_head ∘ norm`); **activation patching A←B** works with
  sensible layer-dependence (nil at L7, +6.4 at L21).
- **Attention suppression** (Thought Anchors' intervention, via a forward pre-hook on the
  **eager** model — flash/sdpa expose no editable mask): masking all attention to a sentence
  **breaks an in-context copy** (P(' Marcus') 0.46 → 0.00, KL 2.18). GQA needs no special
  handling (mask is per-key-position). *Implementation note:* keep position 0 un-suppressed or
  a fully-masked query row NaNs the softmax.
- **Sanity bridge (criterion 7):** the white-box residual-ablation effect **correlates with
  the black-box importance scores** (Spearman ρ = 0.68, p = 0.004; high-importance sentences
  perturb the answer ~6× more than low) — the two notions of importance agree directionally.
  Absolute effects are small under teacher-forcing; a faithful analog re-generates from the
  ablated state.
- *Engineering note:* nnsight `trace` retains the full graph and **OOMs on ~2k-token
  sequences** — use a plain `no_grad` forward + forward hook for long sequences, and save only
  the slice you need (not the full `[seq, 152k]` logits).

## Three measurement improvements the main study MUST scope (binding constraints)
1. **Raise measurable yield / cut importance noise.** At 64 rollouts only **18%** of sentences
   are measurable; **68% have n_replace=0** (at temp 0.6 the resample lands on a *similar*
   sentence, so under the dataset-median threshold there's nothing to contrast except at
   genuine branch points); tau ≈ 0.64. Fix: more rollouts/sentence and/or revisit the
   "different" threshold. This — not problem count — gates per-category yield.
2. **Stronger / human-validated taxonomy labeler.** A 3B labeler needed cue-word + few-shot
   prompt engineering just to capture Uncertainty Management (8→98). The within-category
   claim is only as good as the labels.
3. **Trace length / termination.** The 1.5B over-thinks (median ~94 sentences/trace, ~47%
   truncate at 2048 tokens). Both the φ measurement and the importance continuations degrade
   on long non-terminating traces — budget more tokens or filter to finishing traces.

## Decisions baked in (revisit)
- **Dataset = GSM8K, pivoted from MATH** (MATH in-band 1.5B traces too long/non-terminating
  for the metric: ~30% reach `</think>`+boxed vs 53% on GSM8K; ~75% vs 50% hit the 2048 cap).
  Erodes Thought-Anchors comparability (accepted). The "GSM8K is shorter" sub-claim was a
  segmentation artifact (82→94 sentences once fixed, ≈ MATH 95); the decisive
  termination/truncation evidence is segmentation-independent, so the pivot stands.
- **Model:** DeepSeek-R1-Distill-Qwen-1.5B (Qwen2, 28 layers, d_model 1536, GQA 2 KV heads,
  bf16). Sampling temp 0.6 / top-p 0.95.

## Methodological lesson to inherit
- **Segmentation is corpus-specific and was a silent failure source** (`$` = math on MATH but
  currency on GSM8K → ~8–13% of units merged; thousands-comma; etc.). Corrupted importance
  AND labels (merged blobs got one score/label, inflating Uncertainty Management). Fixed with
  a dataset-keyed segmenter; measured residual split-error 1.3% (GSM8K) / 0% (MATH).
- **Gate each pipeline stage on a hand-audit of its output** — these bugs were invisible in
  aggregate and reproduced bit-identically while being wrong. A rebuild on corrected units
  CONFIRMED GO (UM still decisive: 43 measurable, 13-high/11-low); measurability (18%) and
  n_replace=0 (68%) were unchanged → metric properties, not segmentation artifacts.

## What the prelim did NOT establish (open for the main study)
- **φ is unmeasured.** No probes, lens-based concept readout, or capture-to-disk built — and
  the φ estimator design (onset-anchored change-point of the concept's residual projection,
  with an onset gap against the self-reading artifact) is a main-study decision. *The
  intervention primitives to causally validate φ are now verified — only the measurement
  machinery is unbuilt.*
- **Whether the importance↔φ association exists** — only its estimability is established.
- Final dataset choice (GSM8K vs MATH); labeler reliability at scale.

## Phase 0 + 0.6 foundation (verified)
- **Read (Phase 0):** residual-stream access at every layer + embedding; decode is
  `lm_head ∘ norm` on the raw residual, bit-exact; logit lens; determinism; sentence→token
  spans. Access convention: `model.model.layers[ℓ].output` is the bare hidden-state tensor
  (NOT `.output[0]`). Stack: nnsight 0.7 / transformers 5.12 / torch 2.12, RTX 4080 SUPER 16 GB.
- **Write/intervene (Phase 0.6):** residual patch/ablate/steer (nnsight), attention suppression
  (forward hook, eager), and the white-box↔black-box importance sanity bridge — all verified,
  interpretable, deterministic.
