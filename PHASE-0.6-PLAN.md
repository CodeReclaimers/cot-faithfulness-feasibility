# PHASE-0.6-PLAN.md — Intervention smoke test (write-side verification)

*Scope.* A small, self-contained capability check: verify the toolchain can **intervene**
on DeepSeek-R1-Distill-Qwen-1.5B — patch/ablate/steer the residual stream, and (later)
suppress attention — and that the interventions produce **interpretable, measurable**
downstream effects. This is the write-side counterpart to Phase 0, which verified only
*reading*. It de-risks every causal step in the main study before any φ/probe machinery is
built. Cheap to run (a few short prompts, no large GPU job).

## 0. Motivation — two distinct white-box interventions, neither yet verified

- **Thought Anchors' causal intervention is attention suppression** — it masks *attention
  weights* (all layers/heads) directed toward a sentence and measures the KL effect on
  later sentences (verified against arXiv:2506.19143: *"We suppress all attention (all
  layers and heads) toward a given sentence…"*). It does **not** touch hidden states.
- **The main study's causal validation is residual-stream intervention** — patching /
  ablating / steering *hidden states* (a concept direction in the residual stream) to test
  whether the internal structure φ identifies actually *causes* the behavior. This is the
  "beyond Thought Anchors" extension.

Phase 0 verified we can **read** the residual stream and pinned the `lm_head ∘ norm`
decode. Both interventions above go through the **same nnsight trace API as writes**, which
is **untested**. "Same API, untested" is exactly what a smoke test exists to settle.

## 1. Verification criteria (escalating; each falsifiable)

Residual-stream core (implemented first):

1. **Null intervention is a no-op (control).** Capture the clean activation at a layer,
   write the *same values* back, and confirm the final logits are **bit-identical** to no
   intervention. Proves the write path is faithful and the harness perturbs nothing by
   itself. *If this fails, every later result is suspect.* (Also exercises the cross-trace
   patch plumbing that criterion 4 needs.)
2. **Zero-ablation has an effect.** Zero the residual at a (layer, position) → the
   downstream logits change measurably and degrade sensibly. Confirms writes propagate.
3. **Directional steering is interpretable.** Add a scaled token-unembedding direction
   (`lm_head.weight[t]`) to the last-token residual at the final layer → `logit[t]` rises
   monotonically with the scale. Ties intervention to the Phase 0 `lm_head ∘ norm`
   convention (the effect must match the decode path).
4. **Activation patching A←B (the causal-tracing primitive).** Run a clean prompt A and a
   contrasting prompt B; capture B's activation at (layer, position); patch it into A's run
   at the same site → A's output **moves toward B's**. This is the exact primitive the φ
   causal validation needs.

Deferred to a later pass (not in this implementation):

5. **Attention suppression (reproduces Thought Anchors' third method).** Mask all attention
   toward a sentence's span (`a_i…b_i`) across layers/heads → measurable KL on later tokens.
   Needs the attention module internals and correct masking under GQA (2 KV heads).
6. **Determinism.** Interventions bit-identical across two runs (like Phase 0's read
   determinism).
7. *(Optional sanity)* **Sentence-span ablation vs importance.** Ablate a known
   high-importance sentence's residual span vs a low-importance one; the high one should
   perturb the answer more — a bridge between the white-box knob and the black-box scores.

## 2. Non-goals (scope discipline)

This is a **capability** smoke test, not the causal study. Do **not** build the φ
estimator, probes, or capture-to-disk; do **not** re-measure importance via patching. Just
prove the primitives work and are interpretable.

## 3. Known blockers

- **nnsight 0.7 write/assignment semantics** — likely the same trace-scope gotchas Phase 0
  hit (new local bindings don't propagate; read envoys in execution order, else
  `MissedProviderError`). Mitigation: do all tensor slicing **outside** the trace and assign
  whole tensors back inside it; let criterion 1 be the canary for the write API.
- **GQA attention masking** (for criterion 5) — suppressing attention with 2 KV heads must
  mask the right tensor; more fragile than residual patching. Residual *block-output*
  patching is the clean, robust case — lead with it.
- **Device placement** — run on a single visible GPU (`CUDA_VISIBLE_DEVICES=1`) so all
  weights/activations share one device and cross-trace patching is device-trivial.

## 4. Deliverables

- `scripts/phase06_intervene.py` — criteria 1–4 (residual-stream core), Phase-0-style
  per-check diagnostics + PASS/FAIL, non-zero exit on failure.
- `outputs/phase06_transcript.txt` — verbatim evidence.
- `PHASE-0.6-RESULTS.md` — written once criteria 1–4 are green.
