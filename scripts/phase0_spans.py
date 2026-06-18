"""Phase 0 sentence->token-span verification (PRELIM-PLAN.md §5.3, last criterion).

Two parts:

  1. CURATED: a hand-built sample that exercises every guard (LaTeX ``$...$`` /
     ``\\boxed{}``, decimals, enumerations, abbreviations). We assert the segmenter
     produces the intended sentence boundaries AND that each token span (a_i, b_i),
     decoded back, reproduces the sentence text -- i.e. the spans round-trip.

  2. LIVE: segment a short real greedy-generated CoT from the 1.5B and print each
     sentence with its (a_i, b_i) span and the decoded tokens, as a demonstration on
     genuine model output. (Printed, not asserted -- content is the model's.)
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")
from cotrep.loader import load_model  # noqa: E402
from cotrep.segmentation import segment_sentences, map_to_token_spans  # noqa: E402

# Curated sample. The intended sentences are enumerated below in EXPECTED.
CURATED = (
    "First, we set up the problem. "
    "We want to compute the value of $x^2 + 1$ when x = 2.5. "
    "Recall that $x^2$ means x times x, e.g. $2^2 = 4$. "
    "So we have the steps: 1. square x, 2. add one. "
    "Plugging in gives 6.25 + 1 = 7.25. "
    r"Therefore the answer is $\boxed{7.25}$."
)

# Intended sentence boundaries for CURATED (what a careful human would split).
EXPECTED = [
    "First, we set up the problem.",
    "We want to compute the value of $x^2 + 1$ when x = 2.5.",
    "Recall that $x^2$ means x times x, e.g. $2^2 = 4$.",
    "So we have the steps: 1. square x, 2. add one.",
    "Plugging in gives 6.25 + 1 = 7.25.",
    r"Therefore the answer is $\boxed{7.25}$.",
]


def check_curated(tokenizer) -> bool:
    sents = segment_sentences(CURATED)
    got = [s.text for s in sents]

    print("[1] Curated guard test")
    print(f"    intended sentences: {len(EXPECTED)}, segmenter produced: {len(got)}")
    ok_split = got == EXPECTED
    if not ok_split:
        print("    SPLIT MISMATCH:")
        for k in range(max(len(got), len(EXPECTED))):
            g = got[k] if k < len(got) else "<none>"
            e = EXPECTED[k] if k < len(EXPECTED) else "<none>"
            mark = " " if g == e else ">"
            print(f"     {mark} got:      {g!r}")
            print(f"     {mark} expected: {e!r}")

    # Span round-trip: decode each (a_i, b_i) and compare to the sentence text.
    spanned = map_to_token_spans(CURATED, tokenizer)
    ok_roundtrip = True
    print("    span round-trip (decoded a_i..b_i vs sentence):")
    for s in spanned:
        assert s.a_i is not None and s.b_i is not None, s
        ids = tokenizer(CURATED, add_special_tokens=False)["input_ids"][s.a_i:s.b_i + 1]
        decoded = tokenizer.decode(ids).strip()
        match = decoded == s.text
        ok_roundtrip &= match
        mark = "ok" if match else "XX"
        print(f"     [{mark}] tok[{s.a_i:>3}:{s.b_i:>3}] -> {decoded!r}")
        if not match:
            print(f"          expected sentence: {s.text!r}")

    ok = ok_split and ok_roundtrip
    print(f"    [1] {'PASS' if ok else 'FAIL'}")
    return ok


def demo_live(m) -> None:
    raw = m._model
    prompt = ("Solve step by step. What is 12 times 13? "
              "Show your reasoning, then give the final answer.")
    enc = m.tokenizer(prompt, return_tensors="pt").to(raw.device)
    print(enc)
    out = raw.generate(**enc, max_new_tokens=200, do_sample=False,
                       temperature=None, top_p=None, top_k=None,
                       pad_token_id=m.tokenizer.eos_token_id)
    print(out.shape)                       
    gen_ids = out[0, enc["input_ids"].shape[1]:]
    cot = m.tokenizer.decode(gen_ids, skip_special_tokens=True)

    print("\n[2] Live CoT demonstration (greedy, 200 new tokens)")
    print(f"    generated chars: {len(cot)}")
    spanned = map_to_token_spans(cot, m.tokenizer)
    print(f"    segmented into {len(spanned)} sentences:")
    for s in spanned[:20]:
        ids = m.tokenizer(cot, add_special_tokens=False)["input_ids"]
        if s.a_i is None:
            continue
        decoded = m.tokenizer.decode(ids[s.a_i:s.b_i + 1]).strip()
        snippet = (decoded[:80] + "…") if len(decoded) > 80 else decoded
        print(f"     S{s.index:<2} tok[{s.a_i:>3}:{s.b_i:>3}] {snippet!r}")


def main() -> int:
    m = load_model()
    ok = check_curated(m.tokenizer)
    demo_live(m)
    print("\n=== Phase 0 span verification ===")
    print(f"  curated guard+roundtrip: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
