# Phase 0 — Environment + extraction smoke test: RESULTS

Status: **PASS** (all §5.3 criteria met). See `outputs/phase0_transcript.txt` for the
verbatim run of all three scripts.

## What Phase 0 establishes
Per PRELIM-PLAN.md §5: the toolchain captures the *right* activations from
DeepSeek-R1-Distill-Qwen-1.5B, the normalization convention is pinned, and runs are
reproducible. This is the prerequisite environment for (the deferred) capture/probe
machinery — **not** Phase 0.5, which is a separate go/no-go and is not run here.

## How to reproduce
```bash
micromamba activate cotrep         # env built from requirements-lock.txt
python scripts/phase0_smoke.py     # shapes + trivial next-token
python scripts/phase0_verify.py    # reconstruction / logit lens / determinism
python scripts/phase0_spans.py     # sentence -> token-span guards + round-trip
```
Model weights are read from the local HF cache
(`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, ≈3.4 GB).

## Pinned stack (deviates from the plan's example block — see below)
`torch 2.12.0+cu130 | nnsight 0.7.0 | transformers 5.12.0 | python 3.11`, on an
RTX 4080 SUPER (16 GB). Full pin set in `requirements-lock.txt`.

## Verification evidence (verbatim highlights)
- **Architecture at runtime:** `num_hidden_layers=28 hidden_size=1536 vocab_size=151936`.
- **Shapes:** `h12 = (1, 4, 1536)`, `logits = (1, 4, 151936)`, bf16. `"2+2="` → next
  token `'4'`.
- **[A] Reconstruction (pins the normalization convention):** manual RMSNorm vs the
  module's `norm` output `max|Δ| = 0.000e+00`; `lm_head(norm(h_last))` vs the model's
  own logits `max|Δ| = 0.000e+00` (logit scale ~25.6); per-position argmax agreement
  `True`. **Convention pinned: decode is `lm_head ∘ norm` on the raw residual
  (post-RMSNorm), bit-exact.**
- **[B] Logit lens (teacher-forced next-token top-1 acc by layer):** `embed 0.000 →
  L12 0.071 → L20 0.286 → L24 0.643 → L27 0.786` — monotone climb, diagnostic only.
- **[C] Determinism:** greedy generation identical across two runs (55 tokens);
  captured L12 activation bit-identical across two traces (`max|Δ| = 0.000e+00`).
- **Sentence→token spans:** curated guard test 6/6 sentences, every `(a_i, b_i)` span
  decodes back to its sentence exactly; live greedy CoT segments cleanly (numbers that
  end sentences split; LaTeX `\[...\]` and list ordinals `1.`/`2.` stay intact).

## Deviations from PRELIM-PLAN.md §5.2 / §5.1 (documented; the plan was written against an older nnsight)
These are real, load-bearing changes to the access pattern. The plan flagged nnsight
version drift as a blocker (§5.4); here is the resolved convention for the pinned stack.

1. **`conda` → `micromamba`.** No conda on this host; micromamba is the conda-compatible
   env manager. Env name `cotrep` unchanged.
2. **`torch_dtype=` → `dtype=`.** transformers ≥5 renamed the load kwarg. The loader
   passes `dtype=torch.bfloat16`.
3. **`layers[L].output[0]` → `layers[L].output`** *(the important one).* Under nnsight
   0.7 + transformers 5 a Qwen2 decoder layer's `.output` is the **bare hidden-state
   tensor** `[batch, seq, hidden]`, not a `(hidden_states, ...)` tuple. The plan's
   `[0]` indexes the *batch* dim and silently yields `[seq, hidden]`. Correct access is
   `layers[L].output` with no subscript. Encoded once in `cotrep.loader.layer_residual`.
4. **nnsight trace-body scope.** In nnsight 0.7 the `with model.trace(...)` body runs in
   a transformed scope: *new* local bindings created inside do not reliably propagate
   out, but *mutations of a pre-existing object* do. Pattern used: pre-declare a list
   before the trace and `append` saved proxies inside it.
5. **Execution order.** Envoys must be read in execution order inside a trace (embed →
   layers → norm → lm_head) or nnsight raises `MissedProviderError`.
6. **CUDA forward-compat.** The host driver reports CUDA 12.0 but the torch wheel bundles
   CUDA 13 runtime; it works via forward compatibility (`torch.cuda.is_available()` True,
   bf16 matmul verified). `device_map="auto"` split weights across the two GPUs (norm/
   lm_head landed on cuda:1); scripts move tensors to the relevant module's device.

## Files
- `cotrep/loader.py` — model load + architecture assertions + `layer_residual` /
  `embed_residual` (the pinned access convention).
- `cotrep/segmentation.py` — guarded CoT sentence splitter + offset-based token-span
  mapping (`a_i`, `b_i`).
- `scripts/phase0_smoke.py`, `scripts/phase0_verify.py`, `scripts/phase0_spans.py`.
- `outputs/phase0_transcript.txt` — verbatim evidence.

## Known limitations (for the §3 hand-audit, not Phase 0 blockers)
- The enumeration guard treats `<digits>.` as a list ordinal only when preceded by a
  clause break (`:`, `,`, `;`, newline, or start). A list item like `"Step 1. Do X"`
  preceded by a capitalized word would still split; quantify with the §3 audit before
  trusting downstream sentence counts.
- Segmentation quality is a *measured nuisance variable* (§3); the ~100-sentence
  hand-audit is a Phase 0.5 task, not done here.
