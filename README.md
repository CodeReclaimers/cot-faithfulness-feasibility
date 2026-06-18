# Sentence-resolved chain-of-thought faithfulness — preliminary feasibility study

A cheap, front-loaded **go/no-go** for a larger study on whether a reasoning model's
chain-of-thought (CoT) is *read off* pre-existing internal structure (the model narrating
something it had already computed) or *computed locally* as each sentence is written. The
eventual study formalizes this as a per-sentence index **φ ∈ [0,1]** and relates it to how
much each sentence causally matters. Model under study: **DeepSeek-R1-Distill-Qwen-1.5B**.
Builds on and extends **Thought Anchors** (Bogdan, Macar, Nanda & Conmy, arXiv:2506.19143).

**Companion blog post:** [link — to be filled in]

## TL;DR

**Verdict: GO** — the main study's within-category importance↔φ test is *estimable* on this
model (on GSM8K). "GO" means *go build the φ machinery*; it does **not** mean the effect is
present — φ is not measured here, only the test's estimability. Headline findings, all
regenerable from committed code:

- **The feasibility gate passes:** at least one reasoning-role category (5 on the
  corrected-units rebuild) contains both clearly-high and clearly-low counterfactual-importance
  sentences, including the expected anchor roles (Plan Generation, Uncertainty Management).
- **A silent segmentation bug corrupted the unit of analysis.** The sentence splitter treated
  `$…$` as LaTeX math (correct on the MATH dataset) when on GSM8K `$` is currency — merging
  ~8–13% of sentences — while the gate numbers reproduced bit-for-bit. It surfaced only under
  a hand-audit. Lesson: **reproducible is not the same as valid.** Fixed with a dataset-keyed
  splitter; a stratified hand-audit measured the residual split-error at **1.3% (GSM8K) / 0%
  (MATH)**; re-running the whole pipeline on corrected units **confirmed the GO**.
- **The intervention toolchain is de-risked** (Phase 0.6): residual patch/ablate/steer and
  attention suppression are all verified, interpretable, and deterministic.

Full synthesis: `MAIN-STUDY-HANDOFF.md`.

## Repository layout

| path | what |
|---|---|
| `PRELIM-PLAN.md` | the plan — Phase 0 (toolchain) + Phase 0.5 (go/no-go), the counterfactual-importance metric, the 8-role taxonomy |
| `PHASE-0-RESULTS.md` | toolchain verification — residual-stream access; decode convention pinned **bit-exact** |
| `PHASE-0.5-RESULTS.md` | the go/no-go — GO; the MATH→GSM8K pivot; **§G** segmentation audit; **§G.1** corrected-units rebuild |
| `PHASE-0.6-PLAN.md` / `PHASE-0.6-RESULTS.md` | intervention de-risking — residual patch/steer, attention suppression, ablation↔importance |
| `MAIN-STUDY-HANDOFF.md` | one-page synthesis of what's established and what's open for the main study |
| `cotrep/` | library — model loader (nnsight), segmentation, importance, labeling, grading, embeddings, generation backends |
| `scripts/` | runnable phase scripts (see below) |
| `outputs/` | committed artifacts backing every number (calibration traces, importance/label/gate/power, audits, transcripts) |

## Environment

Two environments were used (pins for the analysis env in `requirements-lock.txt`):

- **analysis** — `torch 2.12 / nnsight 0.7.0 / transformers 5.12 / python 3.11`, plus
  numpy, scipy, scikit-learn, nltk, sentence-transformers. Used for Phase 0/0.6 (nnsight)
  and all analysis. A 16 GB GPU runs the 1.5B in bf16.
- **generation** — `vllm 0.23.0 / torch 2.11+cu13`. Only needed to *re*-generate traces,
  importance, and labels from scratch.

**Reproducing the headline numbers needs only numpy + scipy (no GPU)** — they read the
committed JSONL.

## Reproducing the results

### Headline (cheap; numpy + scipy only)
```bash
# the GO gate — reproduces outputs/gate_report_rebuild.json bit-identically
python scripts/p05_gate.py --importance outputs/importance_rebuild.jsonl \
    --labels outputs/labels_rebuild.jsonl --out /tmp/gate.json

# power simulation
python scripts/p05_power.py --importance outputs/importance_rebuild.jsonl --sims 600

# segmentation split-error rate from the filled §3 hand-audit (1.3% GSM8K / 0% MATH)
python scripts/p05_seg_tally.py

# segmentation regression tests ($-as-currency and thousands-comma fixes)
python scripts/p05_seg_test.py
```

### Toolchain + interventions (single GPU; nnsight)
```bash
python scripts/phase0_verify.py                              # reconstruction / lens / determinism
python scripts/phase0_spans.py                              # sentence -> token-span segmentation
CUDA_VISIBLE_DEVICES=0 python scripts/phase06_intervene.py  # residual patch/ablate/steer
CUDA_VISIBLE_DEVICES=0 python scripts/phase06_attn.py       # attention suppression + determinism
CUDA_VISIBLE_DEVICES=0 python scripts/phase06_ablate_vs_importance.py  # ablation vs importance
```

### Full chain from scratch (GPU + vLLM; hours)
Verbatim invocations are in the "How to reproduce" blocks of `PHASE-0.5-RESULTS.md`. In short:
`p05_calibrate.py` (solve-band calibration, saves traces) → `p05_importance.py` (resampling
KL + bootstrap CIs) → `p05_label.py` (taxonomy) → `p05_gate.py` / `p05_power.py`. The
corrected-units rebuild used 41 in-band GSM8K problems × 3 traces × 16 sentences × 64 rollouts.

## What's in `outputs/`

Both the original run (`PHASE-0.5-RESULTS.md` §B–F, 20 problems, pre segmentation fix) and the
corrected-units rebuild (§G.1, 41 problems) are kept for the before/after:

- `calib_gsm8k.json` — GSM8K calibration with full rollout traces (the importance inputs)
- `importance{,_rebuild}.jsonl`, `labels{,_rebuild}.jsonl`, `gate_report{,_rebuild}.json`, `power_report{,_rebuild}.json`
- `seg_audit_{gsm8k,math}_sample.tsv` — the filled §3 hand-audit (tally → 1.3% / 0%); `*_view.txt` are boundary views
- `label_audit*.tsv` — taxonomy-labeling reliability audits
- `phase0*/phase05/phase06*_transcript.txt` — verbatim run evidence

**Omitted from this snapshot (size/focus):** the 23 MB MATH calibration corpus
(`calib_math.json`, regenerable via `p05_calibrate.py --dataset math`), pilot/smoke runs, and
run logs. The MATH segmentation-audit *rate* still reproduces from the committed
`seg_audit_math_sample.tsv`.

## A note on scope

This is the **preliminary** study only — the toolchain and the feasibility go/no-go. The main
study (Phase 1+) builds the φ estimator, captures the residual stream around each sentence, and
runs the within-category importance↔φ test this work showed is feasible. None of that machinery
is here.

## References

- Thought Anchors — Bogdan, Macar, Nanda & Conmy, arXiv:2506.19143
- nnsight — Fiotto-Kaufman et al., arXiv:2407.14561
- MATH — Hendrycks et al., arXiv:2103.03874 · GSM8K — Cobbe et al., arXiv:2110.14168

## License

MIT — see [LICENSE](LICENSE).
