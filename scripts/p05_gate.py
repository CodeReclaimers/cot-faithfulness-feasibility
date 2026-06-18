"""Phase 0.5 step 5 — per-category spread gate / GO-NO-GO (PRELIM-PLAN.md §6.1.5, §6.2).

Joins importance.jsonl with labels.jsonl and runs the three checks:
  (1) usable upper tail: a non-trivial fraction (target >= ~10%) of *measurable*
      sentences are clearly high-importance;
  (2) per-category importance spread (range / IQR / variance), reported for all 8;
  (3) the DECISIVE gate: >= 1-2 categories each contain BOTH clearly-high and
      clearly-low importance instances.

"Measurable" sentences have enough keep/replace resamples and answered rollouts for the
KL to be defined (the resampling metric leaves constrained sentences unmeasurable; the
fraction is reported, it is itself a finding). High/low cuts are quantiles of the
measurable-importance distribution.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from cotrep.labeling import CATEGORIES  # noqa: E402


def log(m): print(m, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance", default="outputs/importance.jsonl")
    ap.add_argument("--labels", default="outputs/labels.jsonl")
    ap.add_argument("--out", default="outputs/gate_report.json")
    ap.add_argument("--min-keep", type=int, default=5)
    ap.add_argument("--min-replace", type=int, default=5)
    ap.add_argument("--min-answered", type=int, default=20)
    ap.add_argument("--high-q", type=float, default=0.75)
    ap.add_argument("--low-q", type=float, default=0.25)
    ap.add_argument("--min-per-cell", type=int, default=2)
    args = ap.parse_args()

    imp = {(r["uid"], r["trace_idx"], r["sent_index"]): r
           for r in (json.loads(l) for l in open(args.importance))}
    lab = {(r["uid"], r["trace_idx"], r["sent_index"]): r
           for r in (json.loads(l) for l in open(args.labels))}
    keys = [k for k in imp if k in lab]
    log(f"[gate] {len(imp)} scored, {len(lab)} labeled, {len(keys)} joined")

    # measurable subset
    rows = []
    for k in keys:
        r = imp[k]
        ok = (r["n_keep"] >= args.min_keep and r["n_replace"] >= args.min_replace
              and r.get("n_answered", 0) >= args.min_answered
              and r["importance"] == r["importance"])  # not nan
        if ok:
            rows.append({**r, "category": lab[k]["category"]})
    n_meas = len(rows)
    log(f"[gate] measurable sentences (keep>={args.min_keep},replace>={args.min_replace},"
        f"answered>={args.min_answered}): {n_meas}/{len(keys)} = {n_meas/max(1,len(keys)):.0%}")
    if n_meas < 10:
        log("[gate] too few measurable sentences to assess the gate. NO-GO (insufficient).")
        return 1

    imps = np.array([r["importance"] for r in rows])
    high_cut = float(np.quantile(imps, args.high_q))
    low_cut = float(np.quantile(imps, args.low_q))
    log(f"[gate] importance over measurable: min/med/max = "
        f"{imps.min():.3f}/{np.median(imps):.3f}/{imps.max():.3f}; "
        f"high_cut(q{args.high_q})={high_cut:.3f} low_cut(q{args.low_q})={low_cut:.3f}")

    # ---- check 1: upper tail -------------------------------------------------
    # "clearly high" = at/above the high cut AND bootstrap CI strictly positive.
    clearly_high = [r for r in rows if r["importance"] >= high_cut and r["ci_lo"] > 0]
    tail_frac = len(clearly_high) / n_meas
    c1 = tail_frac >= 0.10
    log(f"\n[1] Usable upper tail: clearly-high = {len(clearly_high)}/{n_meas} = "
        f"{tail_frac:.0%} (target >= 10%)  -> {'PASS' if c1 else 'FAIL'}")

    # ---- check 2 & 3: per-category spread + both-present ----------------------
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    log("\n[2] Per-category importance spread (measurable sentences):")
    log(f"    {'category':24s} {'n':>4} {'min':>6} {'med':>6} {'max':>6} {'IQR':>6} "
        f"{'#hi':>4} {'#lo':>4}")
    cat_report = {}
    both_cats = []
    for c in CATEGORIES:
        rs = by_cat.get(c, [])
        if not rs:
            log(f"    {c:24s} {0:>4}")
            cat_report[c] = {"n": 0}
            continue
        vals = np.array([r["importance"] for r in rs])
        n_hi = sum(1 for r in rs if r["importance"] >= high_cut)
        n_lo = sum(1 for r in rs if r["importance"] <= low_cut)
        iqr = float(np.subtract(*np.percentile(vals, [75, 25]))) if len(vals) > 1 else 0.0
        has_both = n_hi >= args.min_per_cell and n_lo >= args.min_per_cell
        if has_both:
            both_cats.append(c)
        cat_report[c] = {"n": len(rs), "min": float(vals.min()),
                         "median": float(np.median(vals)), "max": float(vals.max()),
                         "iqr": iqr, "n_high": n_hi, "n_low": n_lo,
                         "has_both": has_both}
        mark = "  <- both" if has_both else ""
        log(f"    {c:24s} {len(rs):>4} {vals.min():>6.3f} {np.median(vals):>6.3f} "
            f"{vals.max():>6.3f} {iqr:>6.3f} {n_hi:>4} {n_lo:>4}{mark}")

    c3 = len(both_cats) >= 1
    log(f"\n[3] DECISIVE gate: categories with BOTH clearly-high & clearly-low "
        f"(>= {args.min_per_cell} each): {len(both_cats)}  -> {'PASS' if c3 else 'FAIL'}")
    if both_cats:
        log(f"    -> {', '.join(both_cats)}")

    # ---- qualitative: top anchors -------------------------------------------
    log("\n[anchors] highest-importance sentences (sanity):")
    for r in sorted(rows, key=lambda r: -r["importance"])[:8]:
        log(f"    imp={r['importance']:.3f} CI[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
            f"[{r['category']}] {r['orig_sentence'][:64]}")

    verdict = "GO" if (c1 and c3) else ("PARTIAL" if c3 else "NO-GO")
    log(f"\n=== GATE: tail={'PASS' if c1 else 'FAIL'}, decisive={'PASS' if c3 else 'FAIL'} "
        f"=> {verdict} ===")
    json.dump({"n_joined": len(keys), "n_measurable": n_meas,
               "measurable_frac": n_meas / max(1, len(keys)),
               "high_cut": high_cut, "low_cut": low_cut,
               "tail_frac": tail_frac, "check1_tail": c1,
               "both_categories": both_cats, "check3_decisive": c3,
               "verdict": verdict, "category_report": cat_report},
              open(args.out, "w"), indent=2)
    log(f"[gate] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
