"""Deterministic trace + sentence selection shared by importance and labeling.

Both the importance scorer (which sentences to resample) and the labeler (reconstruct a
sentence's context) must agree on exactly which traces and sentences were used. Keeping
the selection here guarantees that.
"""
from __future__ import annotations

from cotrep.grading import extract_last_boxed
from cotrep.importance import normalize_answer
from cotrep.segmentation import map_to_token_spans, segment_sentences

THINK_CLOSE = "</think>"


def select_traces(record: dict, k: int) -> list[dict]:
    """Up to k traces that produced a boxed answer (prefer answer/correctness diversity)."""
    cands = [r for r in record["rollouts"]
             if extract_last_boxed(r["text"]) is not None and THINK_CLOSE in r["text"]]
    seen, picked = set(), []
    for r in sorted(cands, key=lambda r: (not r["correct"], r["n_tokens"])):
        key = (r["correct"], normalize_answer(extract_last_boxed(r["text"])))
        if key in seen and len(cands) > k:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= k:
            break
    return picked[:k]


def select_sentences(trace_text: str, tokenizer, n: int, min_tokens: int = 4,
                     dollar: str = "math") -> list:
    """Sentences inside the <think> block, long enough, with continuation room.

    ``dollar`` is the corpus '$' policy ('math' | 'currency'); pass
    ``cotrep.segmentation.dollar_for_dataset(dataset)``.
    """
    cut = trace_text.find(THINK_CLOSE)
    cut = cut if cut != -1 else len(trace_text)
    sents = map_to_token_spans(trace_text, tokenizer, dollar=dollar)
    elig = [s for s in sents
            if s.char_end <= cut and s.a_i is not None
            and (s.b_i - s.a_i + 1) >= min_tokens]
    elig = elig[:-2] if len(elig) > 2 else elig
    if len(elig) <= n:
        return elig
    step = len(elig) / n
    return [elig[int(i * step)] for i in range(n)]


def context_for_sentence(trace_text: str, sent_index: int, window: int = 3,
                         dollar: str = "math") -> list[str]:
    """The up-to-`window` think-block sentences immediately preceding sent_index.

    ``dollar`` is the corpus '$' policy; must match what produced ``sent_index`` so the
    context windows align with the scored sentences.
    """
    cut = trace_text.find(THINK_CLOSE)
    cut = cut if cut != -1 else len(trace_text)
    segs = segment_sentences(trace_text[:cut], dollar=dollar)
    return [s.text for s in segs if s.index < sent_index][-window:]
