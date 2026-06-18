"""Regression tests for the dataset-keyed '$' segmentation policy (PRELIM-PLAN.md §3).

Locks in the GSM8K currency fix and proves the MATH delimiter behavior it must NOT
break. Standalone (no pytest dependency): prints per-case diagnostics and exits non-zero
on any failure so it can gate a commit.

Background: the segmenter's '$' guard was written for MATH ('$...$' = inline math). On
GSM8K, where '$' is currency, pairing dollar signs masked whole prose spans between two
amounts as "math" and refused to split there -- merging 2-6 real sentences into one
labeled/scored unit. The fix keys the '$' policy to the dataset:
  * currency : '$' is a literal, never a delimiter  -> GSM8K splits normally
  * math     : '$...$' is a math span, interior protected -> '$12 > x$' stays intact
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")
from cotrep.segmentation import (dollar_for_dataset, segment_sentences,  # noqa: E402
                                 segment_for_dataset)

FAILS: list[str] = []


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: got {got!r}, want {want!r}")
    if not ok:
        FAILS.append(name)


def seg_texts(text: str, dollar: str) -> list[str]:
    return [s.text for s in segment_sentences(text, dollar=dollar)]


def main() -> int:
    # ---- 1. dataset -> '$' policy mapping ------------------------------------
    print("[1] dataset -> dollar policy")
    check("gsm8k->currency", dollar_for_dataset("gsm8k"), "currency")
    check("math->math", dollar_for_dataset("math"), "math")
    check("unknown->math (conservative default)", dollar_for_dataset("zzz"), "math")

    # ---- 2. GSM8K currency mode: the three real merged segments must split ----
    # These are verbatim from outputs/{labels,importance}.jsonl, where the OLD segmenter
    # stored each as ONE unit. Counts are the true sentence counts.
    print("\n[2] GSM8K (currency): real merged units must split correctly")
    ex_a = ("Hmm, that means she has $12 left, right? Because 16 minus 4 is 12. "
            "But wait, the problem says she has $2 left in her budget.")
    ex_b = ("I think that's correct. But let me see if there's another way to interpret "
            "the problem. Is there a chance that she didn't have $2 left after buying "
            "the books?")
    ex_c = ("Wait a second, let me double-check my calculations to make sure I didn't "
            "make a mistake. 30% of 1000 is definitely 300. Then, the amount over 1000 "
            "is 1500, and 10% of that is 150. Adding them together is 300 + 150, which "
            "is 450. That seems right.")
    for name, text, want_n in [("ex_a (two $, parity-merged)", ex_a, 3),
                               ("ex_b (one trailing $)", ex_b, 3),
                               ("ex_c (no $, parity-merged in trace)", ex_c, 5)]:
        parts = seg_texts(text, "currency")
        check(f"{name}: n_sentences", len(parts), want_n)
        # Witness the bug where it manifests *in isolation*: a segment with paired '$'
        # under-segments in math mode. (ex_b merged only via trace-level '$' parity, so in
        # isolation it already splits -- its merge isn't reproducible from the unit alone.)
        old = seg_texts(text, "math")
        flag = " <- math-mode UNDER-segments (the bug)" if len(old) < want_n else ""
        print(f"        (math-mode gives {len(old)} segment(s){flag})")

    # ---- 3. MATH math mode: real inline math must stay intact -----------------
    print("\n[3] MATH (math): inline '$...$' must NOT be split, incl. your $12 > x$")
    # internal sentence punctuation INSIDE math is protected; a real boundary OUTSIDE
    # math still splits.
    m1 = "Suppose $12 > x$ holds. Then we are done."
    check("'$12 > x$' kept whole; boundary after 'holds.' splits",
          seg_texts(m1, "math"), ["Suppose $12 > x$ holds.", "Then we are done."])
    # a period that lives INSIDE the math span must not create a split in math mode...
    m2 = "Let $a = 1. b = 2$ stand. Next line."
    parts_math = seg_texts(m2, "math")
    check("period inside $...$ does not split (math mode)", len(parts_math), 2)
    # ...but the SAME string in currency mode would over-split on that interior '.'
    parts_curr = seg_texts(m2, "currency")
    check("same string splits more in currency mode (mode actually differs)",
          len(parts_curr) > len(parts_math), True)
    check("'\\boxed{7.25}.' stays one sentence (math)",
          seg_texts(r"The answer is $\boxed{7.25}$.", "math"),
          [r"The answer is $\boxed{7.25}$."])

    # ---- 4. segment_for_dataset wires the policy from the dataset name --------
    print("\n[4] segment_for_dataset keys policy off dataset")
    check("segment_for_dataset('gsm8k') splits ex_a",
          len([s.text for s in segment_for_dataset(ex_a, "gsm8k")]), 3)
    check("segment_for_dataset('math') keeps $12 > x$ whole",
          [s.text for s in segment_for_dataset(m1, "math")],
          ["Suppose $12 > x$ holds.", "Then we are done."])

    # ---- 5. thousands-separator comma must not suppress the sentence period ---
    # Bug #2 (found by the §3 hand-audit): '7,344.' was read as a list ordinal
    # ('...,344.') by the enumeration guard and merged with the next sentence. Applies
    # in BOTH '$' modes (the enumeration guard is independent of the '$' policy).
    print("\n[5] thousands-separator comma ('7,344.') ends a sentence, not an ordinal")
    t1 = "So installation is 7,344. That's the same as before."
    check("'7,344.' splits (currency)", len(seg_texts(t1, "currency")), 2)
    check("'7,344.' splits (math)", len(seg_texts(t1, "math")), 2)
    t2 = "I had 864 + 7,344 = 8,208. Therefore, the total cost is 8,208."
    check("'8,208.' splits", len(seg_texts(t2, "currency")), 2)
    check("multi-group '1,234,567.' splits",
          len(seg_texts("The population is 1,234,567. Next, we add.", "currency")), 2)
    # the guard must NOT over-fire: real list ordinals stay protected
    check("list ordinal '1. ... 2.' still one sentence",
          len(seg_texts("So we have the steps: 1. square x, 2. add one.", "currency")), 1)
    check("clause-break ordinal '..., 2.' still protected",
          len(seg_texts("First do A, 2. then do B next.", "currency")), 1)

    print("\n" + ("ALL PASS" if not FAILS else f"FAILURES: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
