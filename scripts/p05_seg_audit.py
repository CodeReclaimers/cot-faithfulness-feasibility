"""Phase 0.5 §3 segmentation hand-audit harness (the audit that was deferred from
Phase 0 and Phase 0.5 and never run).

Segments the in-band traces of a calibration file with the DATASET-KEYED '$' policy
(the fixed segmenter), then emits two artifacts for a human pass:

  * <out>_sample.tsv  -- a seeded random sample of N sentences, each with its preceding
    tail and following head for context, and an empty `verdict`/`notes` column to fill
    (ok | over_split | under_split | other). This is the scoring sheet; the split-error
    rate is computed from the filled-in verdicts.
  * <out>_view.txt    -- the full per-sentence segmentation of a few sample traces, one
    sentence per line, so boundaries are visible in context (eyeball pass).

Runs identically on GSM8K (dataset=gsm8k -> currency '$') and MATH (dataset=math ->
math '$'); pass the matching --dataset so the corpus '$' convention is applied. CPU only.

Usage:
  python scripts/p05_seg_audit.py --calib outputs/calib_gsm8k.json --dataset gsm8k \
      --n-sentences 150 --view-traces 6 --out outputs/seg_audit_gsm8k
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys

sys.path.insert(0, ".")
from cotrep.segmentation import dollar_for_dataset, segment_sentences  # noqa: E402

THINK_CLOSE = "</think>"


def log(m): print(m, flush=True)


def segmenter_stamp() -> str:
    """HEAD short-SHA + a dirty flag if cotrep/segmentation.py differs from HEAD.

    Stamped into every audit artifact so a file produced by a SUPERSEDED segmenter is
    detectable on sight (this audit's output is downstream of the splitter and must be
    regenerated after every segmentation change)."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--",
                                 "cotrep/segmentation.py"]) != 0
        return sha + ("+dirty(segmentation.py)" if dirty else "")
    except Exception:
        return "unknown"


_INTERNAL_BOUNDARY = re.compile(r"[.?!]\s+[A-Z]")


def suspect_reasons(s: str) -> list[str]:
    """Heuristic flags for a likely segmentation error in one unit.

    Catches UNDER-splits (a sentence boundary left inside the unit) and LaTeX constructs
    the masker does not guard. It is BLIND to OVER-splits (a sentence chopped into a
    fragment) and to failure modes not yet enumerated -- which is exactly why a random
    sample of the UN-flagged bulk is audited too, so the flags cannot re-ship their own
    blind spot."""
    r = []
    if _INTERNAL_BOUNDARY.search(s):
        r.append("internal_boundary")
    if "\\begin{" in s:
        r.append("begin_env")
    if "\\\\" in s:
        r.append("rowbreak")
    if "..." in s or "…" in s:
        r.append("ellipsis")
    if len(s) > 240:
        r.append("very_long")
    return r


def think_block(text: str) -> str:
    cut = text.find(THINK_CLOSE)
    return text[:cut] if cut != -1 else text


def clean(s) -> str:
    return " ".join(str(s).split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--dataset", choices=["gsm8k", "math"], required=True)
    ap.add_argument("--n-sentences", type=int, default=150,
                    help="random sample drawn (the stratum sizes come from this)")
    ap.add_argument("--bulk-audit", type=int, default=40,
                    help="how many UN-flagged 'bulk' sentences to mark for audit "
                         "(all flagged suspects are always marked)")
    ap.add_argument("--view-traces", type=int, default=6)
    ap.add_argument("--min-chars", type=int, default=12,
                    help="ignore trivially short fragments when sampling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output path prefix")
    args = ap.parse_args()

    dollar = dollar_for_dataset(args.dataset)
    stamp = segmenter_stamp()
    calib = json.load(open(args.calib))
    assert calib["config"]["dataset"] == args.dataset, \
        f"--dataset {args.dataset} != calib dataset {calib['config']['dataset']}"
    in_band = [r for r in calib["records"] if 0.25 <= r["solve_rate"] <= 0.75]
    log(f"[audit] {args.dataset}: {len(in_band)} in-band problems; "
        f"'$' policy = {dollar}; segmenter = {stamp}")

    # Flatten every segmented sentence of every in-band rollout's think block.
    units = []   # (uid, trace_idx, sent_index, n_sents_in_trace, prev, sent, nxt)
    traces = []  # (uid, trace_idx, [sentences]) for the boundary view
    n_traces = 0
    for rec in in_band:
        for ti, roll in enumerate(rec["rollouts"]):
            tb = think_block(roll["text"])
            segs = segment_sentences(tb, dollar=dollar)
            if not segs:
                continue
            n_traces += 1
            texts = [s.text for s in segs]
            traces.append((rec["uid"], ti, texts))
            for k, s in enumerate(segs):
                prev = texts[k - 1] if k > 0 else ""
                nxt = texts[k + 1] if k + 1 < len(texts) else ""
                units.append((rec["uid"], ti, k, len(segs), prev, s.text, nxt))

    n_sent = len(units)
    sents_per_trace = n_sent / max(1, n_traces)
    log(f"[audit] {n_traces} traces, {n_sent} sentences "
        f"(mean {sents_per_trace:.1f} sentences/trace)")

    # ---- scoring sheet: seeded random sample, stratified for audit -----------
    # The N-sentence sample is a random draw from the corpus. Within it we CENSUS the
    # (rare) suspect stratum and take a random subset of the clean bulk; the tally
    # combines the two with their sample-stratum weights (see scripts/p05_seg_tally.py).
    rng = random.Random(args.seed)
    pool = [u for u in units if len(u[5]) >= args.min_chars]
    sample = rng.sample(pool, min(args.n_sentences, len(pool)))
    enriched = [(u, suspect_reasons(u[5])) for u in sample]      # u[5] is the sentence
    suspects = [(u, r) for u, r in enriched if r]
    bulk = [(u, r) for u, r in enriched if not r]
    rng_bulk = random.Random(args.seed + 2)
    n_bulk = min(args.bulk_audit, len(bulk))
    bulk_pick = set(rng_bulk.sample(range(len(bulk)), n_bulk)) if bulk else set()
    # ordering: suspects first, then the marked bulk, then the unmarked remainder
    ordered = ([(u, r, "suspect") for u, r in suspects]
               + [(u, r, "bulk") for i, (u, r) in enumerate(bulk) if i in bulk_pick]
               + [(u, r, "") for i, (u, r) in enumerate(bulk) if i not in bulk_pick])
    n_audit = len(suspects) + n_bulk

    tsv = f"{args.out}_sample.tsv"
    with open(tsv, "w") as f:
        f.write(f"# segmenter={stamp}  dataset={args.dataset}  dollar={dollar}  "
                f"n={len(sample)}  suspects={len(suspects)}  bulk_marked={n_bulk}  "
                f"to_audit={n_audit}\n")
        f.write("# FILL 'verdict' for every row where audit != '' (rows are sorted: "
                "suspects, then bulk, then ignore the rest). "
                "verdict vocab: ok | over_split | under_split | other. "
                "Tally (p05_seg_tally.py) skips '#' lines.\n")
        f.write("audit\tauto\tverdict\tuid\ttrace\tsent_idx\t"
                "prev_tail\tsentence\tnext_head\tnotes\n")
        for (uid, ti, k, _, prev, sent, nxt), reasons, mark in ordered:
            f.write(f"{mark}\t{','.join(reasons)}\t\t{clean(uid)}\t{ti}\t{k}\t"
                    f"{clean(prev)[-70:]}\t{clean(sent)}\t{clean(nxt)[:70]}\t\n")
    log(f"[audit] wrote {tsv}: AUDIT {n_audit} rows "
        f"({len(suspects)} suspect + {n_bulk} bulk) of {len(sample)} sampled "
        f"-> fill 'verdict' where audit != ''")

    # ---- boundary view: full segmentation of a few traces --------------------
    view = f"{args.out}_view.txt"
    rng2 = random.Random(args.seed + 1)
    chosen = rng2.sample(traces, min(args.view_traces, len(traces)))
    with open(view, "w") as f:
        f.write(f"# {args.dataset} segmentation boundary view ('$' policy = {dollar})\n")
        f.write(f"# segmenter commit = {stamp}  (regenerate after any segmentation change)\n")
        f.write("# one segmented sentence per line; inspect for over/under-splits\n")
        for uid, ti, texts in chosen:
            f.write(f"\n=== {uid}  trace {ti}  ({len(texts)} sentences) ===\n")
            for k, t in enumerate(texts):
                f.write(f"  [{k:3d}] {clean(t)}\n")
    log(f"[audit] wrote {view} ({len(chosen)} traces, one sentence per line)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
