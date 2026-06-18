# Phase 0.5 — Front-loaded go/no-go: RESULTS

**Verdict: GO (on the formal §6.2 criteria), with three load-bearing measurement
caveats** that the main study must address. Run on **GSM8K** (pivoted from MATH — see
§A). Evidence transcript: `outputs/phase05_transcript.txt`; machine-readable reports:
`outputs/gate_report.json`, `outputs/power_report.json`.

All numbers below are regenerable from committed scripts (`scripts/p05_*.py`) against the
committed artifacts in `outputs/`. Stack: `cotrep-vllm` (vllm 0.23.0, torch 2.11.0+cu13)
for generation/labeling; `cotrep` (torch 2.12.0) for analysis.

---

## Pipeline and how to reproduce
```bash
# 1. solve-band calibration (GSM8K) — vLLM
CUDA_VISIBLE_DEVICES=1 python scripts/p05_calibrate.py --dataset gsm8k \
    --n-problems 150 --rollouts 8 --backend vllm --out outputs/calib_gsm8k.json
# 3. counterfactual importance (resampling KL + bootstrap CIs) — vLLM, ~83 min
CUDA_VISIBLE_DEVICES=1 python scripts/p05_importance.py --in outputs/calib_gsm8k.json \
    --out outputs/importance.jsonl --backend vllm --max-problems 20 \
    --traces-per-problem 3 --sentences-per-trace 16 --rollouts 64 --max-new-tokens 2048
# 4. taxonomy labeling (Qwen2.5-3B-Instruct) — vLLM
CUDA_VISIBLE_DEVICES=1 python scripts/p05_label.py --importance outputs/importance.jsonl \
    --calib outputs/calib_gsm8k.json --out outputs/labels.jsonl
# 5 + 6. gate and power simulation — analysis env
python scripts/p05_gate.py  --importance outputs/importance.jsonl --labels outputs/labels.jsonl
python scripts/p05_power.py --importance outputs/importance.jsonl --sims 600
```

## A. Step 1 — solve band, and the MATH→GSM8K pivot (§6.1.1, §2)
- **MATH solve band exists** on the 1.5B: **23/80** screened problems in the 25–75%
  band (levels 2–5). Target ≥20 met. BUT in-band MATH traces are pathological for the
  importance metric: **median 95 think-sentences/trace, 75% hit the 2048-token cap,
  only 30% finish** (reach `</think>`+boxed). Counterfactual importance needs each
  rollout to reach a final answer; from a sentence early in a 95-sentence trace a
  continuation almost never terminates, so the answer distribution collapses to
  `<none>` and the KL is undefined. **This long, non-terminating-trace property is a
  genuine Phase 0.5 finding** and the reason for the pivot.
- **Pivoted to GSM8K** (plan-sanctioned, §2/§6.2; erodes direct Thought-Anchors
  comparability — accepted, stated). GSM8K solve band: **41/150 in-band**; traces are
  shorter (median 82 sentences) and **53% finish** — workable for the metric.

## B. Step 3 — counterfactual importance (§6.1.3)
- 20 in-band GSM8K problems × 3 finished traces × ≤16 sentences = **462 sentences
  scored**, 64 resamples each, median-cosine "different" threshold = 0.160, bootstrap
  CIs. vLLM made this tractable (~83 min; **~9.4× faster than HF**: 8151 vs 871 tok/s).
- **Measurable yield is low: 83/462 = 18%.** 67% of sentences have **zero "replace"
  resamples** (n_replace=0): resampling the same position at temp 0.6 reproduces a
  semantically-similar sentence, so under the §0.3 dataset-median threshold (a resample
  counts as "different" only if it is as dissimilar as two *random* sentences) very few
  qualify, except at genuine branch points. Constrained (computation) sentences are thus
  unmeasurable by this metric — itself a finding.
- Among measurable: importance ∈ [0.000, 0.546], median 0.031, SD 0.097; **78/83 have a
  bootstrap CI strictly above 0.**
- **Importance measurement noise is high: tau ≈ 0.71** in standardized units (median
  bootstrap SE 0.069 ≈ 0.7× the across-sentence SD 0.098). Individual importance values
  are uncertain (e.g. top anchor CI [0.206, 1.475]). 64 rollouts is not enough to pin
  per-sentence importance precisely (§4's KL-bias/variance warning, realized).

## C. Step 5 — the gate (§6.1.5–6.2)   →  **GO**
Measurable sentences (n_keep≥5, n_replace≥5, n_answered≥20): 83.
1. **Usable upper tail:** clearly-high (importance ≥ q0.75 = 0.104 AND CI_lo > 0) =
   **21/83 = 25%** (target ≥ ~10%). **PASS.**
2. **Per-category spread** (corrected labels): reported for all 8 in `gate_report.json`.
3. **DECISIVE within-category gate:** **4 categories contain BOTH clearly-high and
   clearly-low importance** (≥2 each): **Plan Generation, Active Computation,
   Uncertainty Management (n=29, 9 high/5 low), Final Answer Emission** (target ≥1–2).
   **PASS.** The variance lands in the theoretically-expected anchor categories —
   the highest-importance sentences are uncertainty/re-evaluation and planning content
   ("*But hold on, let me think again*", "*could it be that…*", "*let me denote the cost
   as x*"), matching Thought Anchors.

## D. Step 4 — taxonomy labeling reliability (§6.1.4)
A **hand-audit of the labels is load-bearing here** because the decisive test is
*within-category*. The first Qwen2.5-3B pass was unreliable: it dumped backtracking/doubt
sentences into Final Answer Emission / Self Checking, capturing only **8** Uncertainty
Management sentences. Adding explicit per-category cues + few-shot examples to the prompt
moved this to **98** (and Self Checking 112→16). The gate above uses the corrected
labels and is robust to the fix (still GO; the decisive variance now correctly includes
Uncertainty Management). **The 3B labeler is adequate only after prompt engineering; the
main study needs a stronger/human-validated labeler.** Audit sample:
`outputs/label_audit.tsv`; measurable-sentence audit: `outputs/label_audit_measurable.tsv`.

## E. Step 6 — power simulation (§6.1.6)
Monte-Carlo power for the within-category importance↔φ slope, problem-level clustering
(random intercept, ICC=0.3), within-problem fixed-effects estimator with CR1
cluster-robust SE and few-cluster t(G−1) correction. **Importance-axis noise is the
MEASURED tau=0.71** (from the bootstrap CIs); **the φ effect size and φ-axis noise are
explicit assumptions** (φ is not measured in Phase 0.5). With 4 traces/problem and 6
measurable sentences per category per problem:

| effect β (φ-SD per importance-SD) | smallest #problems for power ≥ 0.8 |
|---|---|
| 0.20 | ~15 |
| 0.30 | ~10 |
| 0.40 | ~5  |

So a within-category test is **adequately powerable at an affordable problem count
(~10–15 problems)** for a moderate effect. **The true binding constraint is not problem
count but measurable-sentence yield per category**: at 18% measurability and skewed
category coverage, obtaining "6 measurable sentences per category per problem" requires
either many more rollouts per sentence (to raise measurability and cut tau) or many more
sentences scored.

## F. GO / NO-GO and recommendation
**GO** — the formal §6.2 criteria pass: usable upper tail (25%) **and** the decisive
per-category-spread gate (4 categories with within-importance variance, including the
anchor categories) **and** a powerable design at an affordable problem count. The
within-category importance↔φ study the main plan depends on is **feasible on a 1.5B**,
on GSM8K.

**Three measurement improvements the main study must scope in** (each surfaced here,
cheaply, exactly as Phase 0.5 intended):
1. **Raise measurable yield / cut importance noise.** 64 rollouts gives 18%
   measurability and tau≈0.7. Use more rollouts per sentence and/or revisit the
   "different" threshold (the dataset-median makes "replace" rare); otherwise per-sentence
   importance is too noisy and most sentences are unmeasurable.
2. **Stronger taxonomy labeler.** The within-category claim is only as good as the
   category labels; a 3B model needed prompt engineering to capture Uncertainty
   Management at all. Use a larger/validated labeler with a human-audited subset.
3. **Trace length / termination.** Even on GSM8K the 1.5B over-thinks (median 82
   sentences, 47% truncate at 2048). The eventual φ measurement and the importance
   continuations both degrade on long non-terminating traces; budget for it or filter to
   finishing traces.

**Dataset caveat (standing decision to revisit):** results are on **GSM8K**, not MATH.
Comparability to Thought Anchors is eroded (accepted, §2/§6.2). MATH was set aside
because in-band 1.5B traces are too long/non-terminating for the metric at acceptable
cost. The main study should explicitly choose GSM8K (cleaner) vs MATH (comparable, but
needs the long-trace handling of improvement #3).

## G. Sentence-segmentation audit (§3) — performed 2026-06-17

The §3 ~100-sentence split-quality hand-audit, deferred from Phase 0 and the original
Phase 0.5 run, was finally performed on 2026-06-17. It found **two segmentation bugs that
had corrupted the unit of analysis on GSM8K**, both since fixed (commit `9a20b1a`,
regression-tested in `scripts/p05_seg_test.py`):

1. **Corpus-mismatched `$` policy.** `$...$` was masked as inline math (correct for MATH),
   but on GSM8K `$` is currency, so prose between two amounts (`$12` … `$2`) was masked and
   the sentences merged — trace-parity dependent (a stray `$` opens a span to the next `$`).
   Affected ~8–13% of stored GSM8K units. Fixed with a dataset-keyed `$` policy
   (`dollar_for_dataset`: GSM8K→currency, MATH→math); `$12 > x$` stays intact on MATH.
2. **Thousands-separator comma.** `7,344.` was read as a list ordinal by the enumeration
   guard and merged with the next sentence (~1.1% of units). Fixed.

**Audit method (stratified — `scripts/p05_seg_audit.py` + `p05_seg_tally.py`):** on the
*fixed* segmenter, a random 150-sentence sample per corpus; a CENSUS of all
heuristic-flagged suspects plus a random 40-sentence "bulk" sample of the unflagged
majority (the bulk sample bounds the flags' blind spot — e.g. over-splits the flags cannot
see); human verdicts (`ok | over_split | under_split | other`); stratified rate.

**Result — measured nuisance level:**

| corpus | bulk stratum (representative 97–99%) | combined split-error rate |
|---|---|---|
| GSM8K | 0/40 errors (Wilson 95% ≤ 8.8%) | **1.3%** (95% ~[1.3, 9.8%]) |
| MATH  | 0/40 errors (≤ 8.6%) | **0.0%** (≤ 8.6%) |

The two fixes cleared the representative population (0 errors in 80 random non-flagged
sentences across both corpora). MATH is clean in-sample (the `\begin{}` / `\\` constructs
the masker does not guard produced no real errors). **Two residual GSM8K under-split modes
are documented and ACCEPTED as the §3 nuisance level (deliberately NOT fixed):**
(a) `"no."` misread as the abbreviation `"No."` (`"…actually, no. Let me try:"`);
(b) `"label: <number>."` misread as a list ordinal (`"Wednesday: 78. Correct."`). Both are
rare under-splits; accepting them — rather than another fix round — is the §3 outcome.

**Bearing on sections B–F (important).** The importance / label / gate artifacts above were
produced with the **pre-fix** segmenter (the ~8–13% `$`-merge rate, not the 1.3% measured
here). This audit establishes that the *fixed* segmenter is clean; it does **not** restate
the headline numbers, which would shift on a rebuild (e.g. the within-category Uncertainty
Management 9-high/5-low counts, the 18% measurable yield). **That rebuild was performed on
2026-06-17 — see §G.1 below; it confirms GO.** The **GO direction is robust**: the decisive
evidence (within-category variance in the anchor categories; the upper tail) does not depend
on the merged units, and the merges, if anything, *inflated* Uncertainty Management by
bundling discourse markers ("Hmm"/"Wait") with arithmetic.

**Pivot footnote.** The "GSM8K traces are shorter" leg of the MATH→GSM8K pivot (§A) was a
segmentation artifact: GSM8K median is 82 sentences/trace on the buggy segmenter, **94**
once fixed (≈ MATH's 95). The pivot's *decisive* evidence — termination 30% vs 53%,
truncation 75% vs 50% — is token/string-based and segmentation-independent, so the pivot
**conclusion stands**.

Reproduce: `python scripts/p05_seg_tally.py` (reads the committed, filled
`outputs/seg_audit_{gsm8k,math}_sample.tsv`).

### G.1 Rebuild on corrected units (2026-06-17) — confirms GO

The importance → label → gate → power pipeline was re-run on the **fixed** segmenter
(41 in-band GSM8K problems × 3 traces × 16 sentences × 64 rollouts; the corrected
prompt-engineered 3B labeler; outputs in `outputs/*_rebuild.*`, importance ~2.7 h). The §B–F
artifacts (original 20-problem run, pre-fix segmenter) are kept as the historical record;
the rebuild is the current best gate (`gate_report_rebuild.json`).

| metric | §B–F (pre-fix, 20 prob) | rebuild (fixed, 41 prob) |
|---|---|---|
| sentences scored | 462 | 944 |
| de-merged sentence pool | 1611 | 3590 |
| measurable | 83 (18%) | 167 (18%) |
| n_replace==0 | 67% | 68% |
| upper tail (clearly-high) | 25.3% | 25.1% |
| tau_z (importance noise) | 0.707 | 0.635 |
| **verdict** | **GO** | **GO** |
| decisive categories | 4 | 5 (adds Problem Setup) |
| Uncertainty Management (n, hi/lo) | 29, 9/5 | 43, 13/11 |
| power: smallest #problems @0.8 (β .2/.3/.4) | 15/10/5 | 15/10/5 |

**GO is robust to the segmentation fix, and the within-category structure is real, not an
artifact of merged units.** Uncertainty Management — the category most at risk, since the
`$`/comma merges bundled arithmetic with "Hmm"/"Wait" discourse markers and inflated it —
still clears the decisive bar on clean units (43 measurable, 13 high / 11 low). The
predicted correction is visible in the labels: de-merged, **Active Computation grew 2.4×**
(89→213) while **UM grew only 1.6×** (98→158) — arithmetic previously hidden inside UM blobs
is now its own category, and UM is still decisive.

**Unchanged (segmentation-independent; still binding for the main study):** measurability
stays 18% and `n_replace==0` stays 68% — properties of the resampling metric (temp 0.6 +
dataset-median "different" threshold), not the splitter. Importance median fell
(0.031→0.019) as expected (single sentences carry less counterfactual weight than the 2–3
-sentence blobs they were merged into).

**Caveat:** the rebuild used 41 in-band problems vs the original 20, so "5 vs 4 decisive
categories" is partly the larger sample, not purely the fix; the qualitative conclusions do
not depend on it. Reproduce: `python scripts/p05_gate.py --importance
outputs/importance_rebuild.jsonl --labels outputs/labels_rebuild.jsonl` and `p05_power.py
--importance outputs/importance_rebuild.jsonl`.

## Files
- `cotrep/{data,generate,vllm_backend,grading,embedding,importance,labeling,traces}.py`,
  `cotrep/segmentation.py` (dataset-keyed `$` + thousands-comma fixes)
- `scripts/p05_{calibrate,importance,label,gate,power}.py`,
  `scripts/p05_seg_{test,audit,tally}.py` (segmentation regression + §3 audit harness/tally)
- `outputs/calib_gsm8k.json`, `outputs/importance.jsonl`, `outputs/labels.jsonl`,
  `outputs/gate_report.json`, `outputs/power_report.json`, `outputs/phase05_transcript.txt`,
  `outputs/label_audit*.tsv`
- `outputs/seg_audit_{gsm8k,math}_sample.tsv` (filled §3 audit), `…_view.txt` (boundary views)
