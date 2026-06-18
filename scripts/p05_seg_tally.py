"""Tally the §3 segmentation hand-audit (PRELIM-PLAN.md §3).

Reads one or more filled ``*_sample.tsv`` files (produced by p05_seg_audit.py, with the
``verdict`` column completed for the marked rows: ALL flagged suspects + a random BULK
sample of the un-flagged majority) and reports the split-error RATE per corpus,
stratified so the rare flagged stratum does not bias the estimate.

  verdict vocab: ok | over_split | under_split | other   (blank = not audited)
  An "error" is any non-blank verdict that is not ``ok``.

The two strata are combined with their sample-stratum weights:
  rate ~= (N_suspect/N) * rate_suspect + (N_bulk/N) * rate_bulk
Suspects are censused within the sample, so the reported CI comes from the bulk
sub-sample (the dominant, ~95% stratum); the outer "150 is itself a sample" variance is
a second-order term and is not added (stated, not hidden).

Usage:
  python scripts/p05_seg_tally.py            # defaults to both corpora
  python scripts/p05_seg_tally.py outputs/seg_audit_gsm8k_sample.tsv
"""
from __future__ import annotations

import argparse
import math
from collections import Counter


def wilson(k: int, n: int, z: float = 1.96):
    """(point, lo, hi) Wilson score interval for k successes in n."""
    if n == 0:
        return (float("nan"), 0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def load(path: str):
    stamp = "?"
    rows, hdr = [], None
    for line in open(path):
        if line.startswith("#"):
            if "segmenter=" in line:
                stamp = line.split("segmenter=", 1)[1].split()[0]
            continue
        parts = line.rstrip("\n").split("\t")
        if hdr is None:
            hdr = parts
            continue
        rows.append(dict(zip(hdr, parts)))
    return rows, stamp


def is_err(v: str) -> bool:
    return v.strip() not in ("", "ok")


def tally(path: str) -> dict:
    rows, stamp = load(path)
    N = len(rows)
    Ns = sum(1 for r in rows if r.get("auto", "").strip())     # suspect-flagged in sample
    Nb = N - Ns

    def audited(kind):
        return [r for r in rows if r.get("audit") == kind and r["verdict"].strip()]
    sus, blk = audited("suspect"), audited("bulk")
    marked = [r for r in rows if r.get("audit") in ("suspect", "bulk")]
    unfinished = [r for r in marked if not r["verdict"].strip()]

    es = sum(1 for r in sus if is_err(r["verdict"]))
    eb = sum(1 for r in blk if is_err(r["verdict"]))
    ps, _, _ = wilson(es, len(sus))
    pb, lb, ub = wilson(eb, len(blk))
    ws, wb = (Ns / N, Nb / N) if N else (0.0, 0.0)
    # combined point + CI (suspects censused -> their sample rate is exact)
    comb = ws * (ps if ps == ps else 0) + wb * (pb if pb == pb else 0)
    comb_lo = ws * (ps if ps == ps else 0) + wb * lb
    comb_hi = ws * (ps if ps == ps else 0) + wb * ub

    print(f"\n{'='*70}\n{path}   [segmenter {stamp}]\n{'='*70}")
    print(f"  sample N={N}  (suspect stratum Ns={Ns} [{ws:.0%}], "
          f"bulk stratum Nb={Nb} [{wb:.0%}])")
    if unfinished:
        print(f"  !! {len(unfinished)} marked rows have NO verdict yet — finish them "
              f"before trusting the rate")

    print(f"\n  suspect stratum: audited {len(sus)}/{Ns}, errors {es}  "
          f"-> rate {ps if ps==ps else float('nan'):.1%}")
    print(f"  bulk stratum:    audited {len(blk)}/{Nb}, errors {eb}  "
          f"-> rate {pb if pb==pb else float('nan'):.1%}  "
          f"(Wilson 95% [{lb:.1%}, {ub:.1%}])")

    # error breakdown
    vt = Counter(r["verdict"].strip() for r in (sus + blk) if is_err(r["verdict"]))
    rs = Counter(rr for r in (sus + blk) if is_err(r["verdict"])
                 for rr in (r.get("auto", "").split(",") if r.get("auto", "") else ["(none)"]))
    if vt:
        print(f"  errors by type:   {dict(vt)}")
        print(f"  errors by flag:   {dict(rs)}")
    else:
        print("  errors by type:   none found in audited rows")

    print(f"\n  >> COMBINED corpus split-error rate: {comb:.1%}  "
          f"(95% ~[{comb_lo:.1%}, {comb_hi:.1%}])")
    return {"path": path, "N": N, "Ns": Ns, "Nb": Nb,
            "rate_suspect": ps, "rate_bulk": pb, "combined": comb,
            "ci": [comb_lo, comb_hi], "unfinished": len(unfinished)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv", nargs="*",
                    default=["outputs/seg_audit_gsm8k_sample.tsv",
                             "outputs/seg_audit_math_sample.tsv"])
    args = ap.parse_args()
    for path in args.tsv:
        try:
            tally(path)
        except FileNotFoundError:
            print(f"\n[skip] {path} not found")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
