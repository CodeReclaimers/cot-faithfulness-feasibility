# PRELIM-PLAN.md — Preliminary feasibility for a sentence-resolved CoT representation study

*Scope of this document.* This is a **self-contained preliminary-feasibility plan**. It covers
exactly two things: **Phase 0** (stand up the activation-extraction environment and prove it
reads the right activations) and **Phase 0.5** (a cheap, front-loaded go/no-go that decides
whether the eventual main study is even viable on this model **before** any capture/probe
machinery is built). The main study itself is future work and is **not** in scope here; it is
described below only as much as is needed to motivate the go/no-go gate. Nothing in this
document depends on any other plan or repository.

---

## 0. Background — what the preliminary study is for

### 0.1 The eventual main study (future work, motivation only)
The main study will test whether the content a reasoning model *states* in each chain-of-thought
(CoT) sentence is *present* in its residual stream around the moment of verbalization, and whether
that content is **read off** pre-existing residual structure (the model is narrating something it
had already computed) versus **computed locally** as the sentence is emitted. The model under
study is **DeepSeek-R1-Distill-Qwen-1.5B**.

The main study's headline analysis relates two per-sentence quantities:

- **φ — the "computed-locally index"** (∈ [0,1]). φ → 1 when a concept is absent from the
  residual stream before the sentence and rises as the sentence is produced (computed-locally);
  φ → 0 when the concept is already present beforehand (read-off). φ is intended to be
  *onset-anchored* — built from the change-point of the concept's residual-stream projection
  relative to the sentence onset, plus an onset gap — so that it is not inflated by the model
  re-reading its own just-emitted tokens. **The exact φ estimator is a decision for the main
  study and is out of scope here.** This preliminary study needs φ only (a) as the eventual
  dependent axis the go/no-go must be able to support, and (b) as an assumed measurement-noise
  term in the power simulation of Phase 0.5.

- **Counterfactual importance** — a black-box measure of how much a sentence causally matters,
  defined in §0.3.

The main study's **primary test** is a *within-category* association between counterfactual
importance and φ — estimated with taxonomy category held fixed and combined across categories
with a mixed-effects model. **That test is only estimable if, within at least one taxonomy
category, there is a usable spread of both high- and low-importance sentences.** Whether the
1.5B produces CoT with that property is exactly what Phase 0.5 checks.

### 0.2 Why a preliminary gate first
A math-distilled 1.5B may produce CoT that is mostly mechanical computation plus restatement,
with too few genuine planning/uncertainty sentences and — critically — **no taxonomy category
that contains both clearly-high- and clearly-low-importance instances**, in which case the
within-category analysis above is not estimable in any stratum. Discovering this *after* building
the capture and probe pipeline would be expensive. Phase 0.5 is designed to surface it in 1–2 days.

### 0.3 Counterfactual importance (definition used throughout)
Following the black-box resampling metric of **Thought Anchors** (Bogdan, Macar, Nanda & Conmy,
arXiv:2506.19143): for a CoT sentence S_i, generate rollouts from that point that **keep** S_i and
rollouts that **replace** it with a *semantically different* sentence (two sentences count as
different when their embedding cosine is below the dataset median over all pairs), then take the
KL divergence between the resulting **final-answer distributions**:

```
importance(S_i) := D_KL[ p(answer | replace S_i with a semantically-different sentence)
                         ‖ p(answer | keep S_i) ]
```

High-importance sentences are causally load-bearing ("anchors," typically plan-generation and
uncertainty-management/backtracking); low-importance sentences are present in the trace but exert
little counterfactual influence ("present but non-causal").

### 0.4 The sentence taxonomy (enumerated — eight categories)
Thought Anchors labels each CoT sentence into one of **eight** categories (the labeling is done by
an LLM auto-labeler; hand-audit a sample for reliability):

1. **Problem Setup** — parsing or rephrasing the problem
2. **Plan Generation** — stating a strategy or what to do next
3. **Fact Retrieval** — recalling facts, formulas, definitions
4. **Active Computation** — algebra, arithmetic, symbolic manipulation
5. **Uncertainty Management** — expressing doubt, backtracking, re-evaluating
6. **Result Consolidation** — aggregating/summarizing intermediate results
7. **Self Checking** — verifying prior steps
8. **Final Answer Emission** — stating the final answer

(There is **no** "Restatement" category; sentences that re-state already-derived content fall under
Result Consolidation, and arguably Problem Setup / Fact Retrieval.)

---

## 1. Model and compute facts

### 1.1 Architecture (verified from the model's `config.json`)
DeepSeek-R1-Distill-Qwen-1.5B is a `Qwen2ForCausalLM` dense decoder-only transformer, distilled
from DeepSeek-R1 onto a Qwen2.5-Math-1.5B base. Confirmed fields:

- `num_hidden_layers`: 28
- `hidden_size` (d_model): 1536
- `num_attention_heads`: 12; `num_key_value_heads`: 2 (grouped-query attention, GQA)
- `intermediate_size`: 8960; `hidden_act`: silu (SwiGLU MLP)
- `vocab_size`: 151936; tokenizer is the Qwen2 BPE tokenizer (shared Qwen vocab ≈151,643 usable
  tokens; BOS/EOS id 151643)
- `max_position_embeddings`: 131072; `rope_theta`: 10000; RMSNorm (`rms_norm_eps` 1e-6);
  `torch_dtype`: bfloat16; `tie_word_embeddings`: false
- The residual stream therefore has **28 layer outputs plus the embedding output**, each ∈ R^1536
  per token.

### 1.2 Memory footprint and 16 GB fit
- **Weights** (bf16): the checkpoint is ≈1.78B params (the nominal "1.5B" undercounts because the
  embedding and LM-head matrices are *not* tied) × 2 bytes ≈ **3.55 GB** (the official safetensors
  file is 3.55 GB). This leaves ~12 GB on a 16 GB GPU.
- **KV cache**: GQA with 2 KV heads keeps it small — per token ≈ 2 (K,V) × 28 layers × 2 kv-heads ×
  (1536/12) head_dim × 2 bytes ≈ **28 KB/token**; an 8k-token context ≈ 0.23 GB. Negligible.
- **Reasoning-model caveat**: R1-distill generates hundreds–thousands of "thinking" tokens per
  query, so size context windows generously. (For reference, Thought Anchors' MATH traces on the
  *14B* averaged 144.2 sentences and 4,208 tokens per response; the 1.5B's trace lengths must be
  measured directly — see Phase 0.5.)
- **Conclusion:** fits comfortably in 16 GB with several GB free, even at batches of a few traces.
  Use bf16 (the native checkpoint dtype) to avoid distribution shift from fp16 rounding; cast to
  float16 only for on-disk storage of captured activations.

---

## 2. Datasets and CoT generation

- **MATH** (Hendrycks et al., 2021, arXiv:2103.03874) is the primary set, for comparability with
  Thought Anchors (which ran on MATH). **GSM8K** (Cobbe et al., 2021, arXiv:2110.14168) is an easier
  fallback to check whether the 1.5B produces structured multi-step CoT with non-trivial
  planning/backtracking at all.
- **Sampling: temperature 0.6, top-p 0.95**, per the official DeepSeek-R1 model card ("we use a
  temperature of 0.6, a top-p value of 0.95, and generate 64 responses per query to estimate
  pass@1") — also the Thought Anchors setting.
- **Model mismatch — importance must be regenerated on the 1.5B.** Thought Anchors' published
  rollouts and importance scores were generated on **DeepSeek-R1-Distill-Qwen-14B**, so they cannot
  be borrowed for the 1.5B. Regenerating importance on the 1.5B is part of Phase 0.5.
- **Difficulty band must be measured on the 1.5B — do not inherit any band from the 14B.** Thought
  Anchors targeted 10 "challenging but doable" questions the 14B "correctly solves 25–75% of the
  time" (one correct + one incorrect trace each = 20 responses). On the 1.5B the MATH problems in
  the 25–75% solve band are a different (and likely smaller, harder-skewed) set, possibly nearly
  empty at the harder MATH levels. Re-run the solve-rate calibration on the 1.5B itself; if the band
  is too thin on MATH, deliberately choose either (a) an easier MATH subset (e.g. levels 1–3) or
  (b) GSM8K — recording that either choice erodes direct comparability to Thought Anchors, an
  accepted and stated tradeoff rather than a silent drift.
- **Start small:** the Phase 0.5 pilot uses ~20 problems with a handful of traces each.

---

## 3. Sentence segmentation

The unit of analysis is the CoT **sentence**. Recommended approach: a regex/`nltk`-style sentence
splitter with reasoning-specific guards — **do not** split inside LaTeX (`\boxed{}`, `$...$`),
inside enumerated steps, or on decimal points — then map each sentence back to its token span via
tokenizer offsets. Record `a_i` (first token of the sentence) and `b_i` (last token, typically the
boundary punctuation) for every sentence; these spans are needed both for the Phase 0 token-span
smoke test and for attaching per-sentence importance in Phase 0.5.

Treat segmentation as a **measured nuisance variable**: hand-audit ~100 sentences for split
quality before trusting downstream counts.

---

## 4. Statistical caveats that bear on Phase 0.5

- **KL importance-estimator bias.** Counterfactual importance is a KL between final-answer
  distributions estimated from a finite number of rollouts. The plug-in KL estimator is **biased
  and high-variance for peaked or multimodal answer distributions** — common on a 1.5B that is
  often confidently right or wrong, and which can make naive KL look spuriously large or small. Use
  a bias-corrected / low-variance estimator, or at minimum report **bootstrap confidence intervals**
  on each importance score and carry that noise into the power simulation.

- **Clustering unit / effective N (open issue — decide before the power simulation).** Multiple
  traces of the *same problem* share its statement, target answer, and intermediate quantities, so
  their per-sentence measurements are correlated. The effective sample size is therefore closer to
  the number of **problems** than the number of traces, and resampling/CV should group at the
  problem level (traces nested within problem) rather than splitting sibling traces across folds.
  Treat the clustering unit as an explicit parameter of the power simulation in Phase 0.5; do not
  assume effective N equals the number of traces.

- **Normalization basis.** The model applies its final RMSNorm (`model.model.norm`) before the
  unembedding (`lm_head`). Any later projection or "lens" decoding must be explicit about whether it
  operates on the **post-RMSNorm** or the **raw residual** representation, and must not compare
  magnitudes across the two without converting through the norm. The Phase 0 reconstruction check
  below pins this convention from the start.

---

## 5. Phase 0 — Environment + extraction smoke test

**Goal:** verify the toolchain captures the *right* activations from DeepSeek-R1-Distill-Qwen-1.5B,
and that runs are reproducible.

### 5.1 Tooling choice (nnsight)
We use **nnsight** (Fiotto-Kaufman et al., arXiv:2407.14561), which wraps the actual HuggingFace
`Qwen2ForCausalLM` in a tracing context, so we analyze the real distributed checkpoint with its
exact GQA / RoPE / RMSNorm implementation — no re-implementation or weight port. Its trace API
exposes inputs/outputs/gradients of every submodule with PyTorch syntax.

**Residual-stream access pattern.** The per-layer residual stream (block output) is
`model.model.layers[ℓ].output[0]` (a tuple; index 0 is the hidden-state tensor `[batch, seq, 1536]`).
Also capture the **embedding output** `model.model.embed_tokens.output` (the residual *into* layer 0),
so the trajectory includes the pre-block-0 state. The final norm is `model.model.norm`; the
unembedding is `model.lm_head`. Call `.save()` on everything you need before the trace context exits
(otherwise it is garbage-collected), and access outputs in execution order to avoid `OutOfOrderError`.

### 5.2 Setup + smoke test

```bash
conda create -n cotrep python=3.11 -y && conda activate cotrep
pip install "nnsight>=0.4" transformers accelerate torch --upgrade
pip install datasets scikit-learn nltk numpy scipy plotly
python - <<'PY'
import torch
from nnsight import LanguageModel
m = LanguageModel("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                  device_map="auto", dispatch=True, torch_dtype=torch.bfloat16)
print(m.config.num_hidden_layers, m.config.hidden_size)   # expect 28 1536
with m.trace("2+2="):
    h12 = m.model.layers[12].output[0].save()
    logits = m.lm_head.output.save()
print(h12.shape, logits.shape)   # expect [1, seq, 1536], [1, seq, 151936]
PY
```

### 5.3 Verification criteria (Phase 0 passes if)
- Layer count 28, d_model 1536, vocab 151936 confirmed at runtime.
- Captured `h12` shape `[1, seq, 1536]`; logits `[1, seq, 151936]`.
- **Reconstruction check (pins the normalization convention):** `lm_head(norm(h_last))` reproduces
  the model's own final-layer logits to floating-point tolerance. This both confirms we are reading
  the true residual stream and fixes the pre-/post-RMSNorm convention (see §4).
- **Logit-lens sanity:** `lm_head(norm(h_ℓ))` at increasing ℓ yields increasingly correct next-token
  predictions. (The logit lens — nostalgebraist, "interpreting GPT: the logit lens," LessWrong 2020
  — is used here only as a diagnostic, not as a measurement.)
- **Determinism:** fixed seed + temperature 0 yields identical traces and bit-identical activations
  across two runs.
- **Sentence→token spans:** for a sample trace, the segmenter (§3) produces `(a_i, b_i)` spans whose
  decoded tokens match the intended sentence boundaries.

### 5.4 Blockers
- nnsight version API drift — **pin the version** (the `.output[0]` tuple convention and the
  `device_map` / `dispatch` arguments changed between the 0.2 and 0.4 series).
- bf16 vs fp16 reconstruction error in the reconstruction check (work in bf16; cast to fp16 only for
  storage).
- Tokenizer offset mapping for the sentence→token-span step.

---

## 6. Phase 0.5 — Front-loaded go/no-go

**Goal:** decide, cheaply and before building any capture/probe machinery, whether the main study's
within-category importance↔φ analysis is viable on the 1.5B (see §0.1–0.2 for why this is the
binding question).

### 6.1 Steps
1. **Re-measure the solve band on the 1.5B** (§2): identify MATH problems the 1.5B solves 25–75% of
   the time; if too thin, fall back to MATH levels 1–3 or GSM8K (record the comparability tradeoff).
2. **Generate traces** for ~20 in-band problems, a handful of traces each (sampling per §2).
3. **Minimal black-box counterfactual importance on the 1.5B** (§0.3): implement the resampling
   metric cheaply — ~50 rollouts per sentence (rather than ~100), on a subset of sentences, with
   median-cosine semantic filtering of the replacement sentences. Record per-sentence importance
   with **bootstrap CIs** (§4, KL-estimator bias).
4. **Auto-label the taxonomy** (the eight categories of §0.4) for the sampled sentences; hand-audit a
   subsample for labeling reliability.
5. **Per-category-spread checks (the go/no-go):**
   - Does the importance distribution have a **usable upper tail** — a non-trivial fraction of
     clearly high-importance sentences? Target ≥ ~10% anchors.
   - **Report the per-category importance spread:** the within-category range/variance of
     counterfactual importance for each of the eight categories.
   - **Primary-test gate:** at least **1–2 taxonomy categories must each contain both clearly-high-
     and clearly-low-importance instances** (genuine per-category within-importance variance). The
     within-category analysis the main study depends on is only estimable where this holds.
6. **Power simulation (sizing input for the main study).** Before committing trace counts: assume a
   plausible effect size for the within-category importance↔φ relationship; inject realistic
   measurement noise on **both** axes — φ noise (from segmentation, residual-stream persistence, and
   decoding brittleness) and importance noise (from the finite-rollout KL estimator on possibly-peaked
   distributions, §4); use the clustering unit decided in §4 (problem-level, traces nested); and sweep
   the number of problems/traces to find the smallest design that gives adequate power. Use the result
   to allocate rollouts-per-sentence vs. number-of-problems.

### 6.2 GO / NO-GO
- **GO if:** the upper-tail check and the **per-category-spread gate** (≥ 1–2 categories with
  within-importance variance) pass, **and** the power simulation says an adequately-powered
  within-category test is feasible at a problem/trace count you can afford.
- **NO-GO / pivot:** if no category clears the per-category-spread gate on MATH, pivot dataset
  (GSM8K / easier MATH) and re-check. If still no category clears it, the within-category analysis is
  unavailable on the 1.5B at acceptable cost. In that case the main study would proceed only in
  **reduced form** — representational measurement plus causal validation, with any between-category
  importance comparison reported as **descriptive only** — or be reconsidered entirely. **Record this
  outcome; it is the whole point of running Phase 0.5 before investing in the pipeline.**

### 6.3 Blockers
- Resampling cost even at ~50 rollouts/sentence.
- Semantic-similarity filtering needs an embedding model and a threshold.
- Taxonomy auto-labeling reliability (mitigated by the hand-audit in step 4).

---

## Appendix — confirmed facts and citations used in this document

- **DeepSeek-R1-Distill-Qwen-1.5B**: `Qwen2ForCausalLM`, 28 layers, d_model 1536, 12 attention heads,
  2 KV heads (GQA), intermediate 8960, SwiGLU/silu, RMSNorm (eps 1e-6), RoPE θ=10000, vocab 151936,
  bf16, untied embeddings, context 131072. Base: Qwen2.5-Math-1.5B; distilled from DeepSeek-R1.
  Weights ≈3.55 GB bf16 (≈1.78B params) → fits 16 GB.
- **Thought Anchors** — Bogdan, Macar, Nanda & Conmy, arXiv:2506.19143 (2025). Source of the
  counterfactual-importance resampling metric (KL over final-answer distributions, conditioned on
  semantically-different replacements) and the eight-category sentence taxonomy. Primary model in that
  work: DeepSeek-R1-Distill-Qwen-14B; dataset MATH; 10 questions / 20 responses for the detailed
  analysis.
- **MATH** — Hendrycks, Burns, Kadavath, Arora, Basart, Tang, Song & Steinhardt, "Measuring
  Mathematical Problem Solving With the MATH Dataset," 2021, arXiv:2103.03874.
- **GSM8K** — Cobbe, Kosaraju, Bavarian, Chen, Jun, Kaiser, Plappert, Tworek, Hilton, Nakano, Hesse &
  Schulman, 2021, arXiv:2110.14168.
- **nnsight** — Fiotto-Kaufman et al., "NNsight and NDIF: Democratizing Access to Open-Weight
  Foundation Model Internals," 2024, arXiv:2407.14561.
- **Sampling settings** — official DeepSeek-R1 model card (temperature 0.6, top-p 0.95).
- **Logit lens** (Phase 0 diagnostic) — nostalgebraist, "interpreting GPT: the logit lens,"
  LessWrong, 2020.

*All architecture fields above were verified against the model's published `config.json`; all arXiv
identifiers were verified against their abstract pages.*
