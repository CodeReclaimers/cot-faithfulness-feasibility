"""CoT sentence segmentation with reasoning-specific guards (PRELIM-PLAN.md §3).

The unit of analysis is the CoT *sentence*. We split on sentence-ending punctuation
but guard against the failure modes that a naive splitter hits on math reasoning text:

  * do NOT split inside LaTeX: ``$...$``, ``$$...$$``, ``\\[...\\]``, ``\\(...\\)``,
    and ``\\boxed{...}`` (brace-matched);
  * do NOT split on a decimal point (digit ``.`` digit);
  * do NOT split on a handful of common abbreviations (e.g., i.e., etc., vs.);
  * a boundary punctuation only counts when followed by whitespace / end-of-text;
  * a blank line (paragraph break) is also a boundary.

Each sentence is then mapped back to its token span ``(a_i, b_i)`` -- the first and
last token indices -- via the fast tokenizer's offset mapping. ``a_i`` / ``b_i`` are
exactly the spans Phase 0.5 needs to attach per-sentence importance.

Segmentation is a *measured nuisance variable* (§3): hand-audit split quality before
trusting downstream counts. This module is the mechanism; the audit is a later step.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Abbreviations whose trailing '.' must not end a sentence. Lowercased, '.'-stripped.
_ABBREV = {
    "e.g", "i.e", "etc", "vs", "cf", "al", "fig", "eq", "eqs", "no", "approx",
    "mr", "mrs", "ms", "dr", "prof", "st", "resp",
}

# Sentence-ending punctuation we consider as boundary candidates.
_END_PUNCT = set(".!?")

# '$' disambiguation is corpus-specific (PRELIM-PLAN.md §3). In MATH, '$...$' is inline
# math -- paired delimiters whose interior must not be split (e.g. '$12 > x$' is a real
# expression). In GSM8K, '$' is a currency symbol and is NEVER a delimiter ('$12' ...
# '$2' are two amounts, not a span). '$12' (currency) and '$12 > x$' (math) are locally
# indistinguishable, so the policy is keyed to the dataset -- never guessed from the
# character after '$'. A single trace never mixes the two conventions.
DOLLAR_BY_DATASET = {"math": "math", "gsm8k": "currency"}


def dollar_for_dataset(dataset: str) -> str:
    """The '$' segmentation policy ('math' | 'currency') for a dataset name.

    Unknown datasets default to 'math' (the conservative, MATH-primary convention);
    GSM8K and any currency-bearing plain-text corpus must map to 'currency'.
    """
    return DOLLAR_BY_DATASET.get(dataset, "math")


@dataclass(frozen=True)
class Sentence:
    """A segmented CoT sentence and its spans."""
    index: int
    char_start: int      # inclusive char offset into the source text
    char_end: int        # exclusive char offset
    text: str            # source[char_start:char_end] with outer whitespace stripped
    a_i: int | None = None   # first token index (inclusive); None until span-mapped
    b_i: int | None = None   # last token index (inclusive); None until span-mapped


def _protected_mask(text: str, dollar: str = "math") -> list[bool]:
    """Mark characters inside LaTeX math / \\boxed{} so punctuation there can't split.

    Handles ``\\boxed{...}`` (nested-brace matched), ``\\[...\\]``, and ``\\(...\\)`` in
    BOTH modes. The ``dollar`` policy controls ``$`` (see ``dollar_for_dataset``):

      * ``"math"`` (MATH): ``$...$`` / ``$$...$$`` are math delimiters and their interior
        is protected -- correct where ``$12 > x$`` is a real expression;
      * ``"currency"`` (GSM8K): ``$`` is a literal currency symbol, never a delimiter, so
        prose between two dollar amounts is NOT masked and can split normally.

    Robust to unterminated delimiters: an unmatched opener protects to end-of-text
    rather than raising.
    """
    if dollar not in ("math", "currency"):
        raise ValueError(f"dollar policy must be 'math' or 'currency', got {dollar!r}")
    n = len(text)
    masked = [False] * n
    i = 0
    while i < n:
        # \boxed{...} with brace matching
        if text.startswith(r"\boxed{", i):
            j = i + len(r"\boxed{") - 1  # index of the '{'
            depth = 0
            k = j
            while k < n:
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            for p in range(i, min(k + 1, n)):
                masked[p] = True
            i = k + 1
            continue
        # \[ ... \]  and  \( ... \)
        if text.startswith(r"\[", i) or text.startswith(r"\(", i):
            closer = r"\]" if text[i + 1] == "[" else r"\)"
            end = text.find(closer, i + 2)
            end = (end + 2) if end != -1 else n
            for p in range(i, end):
                masked[p] = True
            i = end
            continue
        # $$ ... $$  and  $ ... $  -- math mode only; in currency mode '$' is a literal.
        if dollar == "math" and text[i] == "$":
            delim = "$$" if text.startswith("$$", i) else "$"
            start = i + len(delim)
            end = text.find(delim, start)
            end = (end + len(delim)) if end != -1 else n
            for p in range(i, end):
                masked[p] = True
            i = end
            continue
        i += 1
    return masked


def _is_decimal_point(text: str, i: int) -> bool:
    return (text[i] == "." and 0 < i < len(text) - 1
            and text[i - 1].isdigit() and text[i + 1].isdigit())


def _is_enumeration_marker(text: str, i: int) -> bool:
    """True if the '.' at ``i`` closes a list ordinal like ``1.`` / ``2.`` (§3).

    An ordinal is a run of 1-3 digits preceded (after optional spaces/tabs) by a
    *clause break* -- start-of-text, a newline, or one of ``: , ;`` -- as in
    "the steps: 1. ..." or "..., 2. ...". This deliberately does NOT fire on a number
    that merely ends a sentence ("...which gives 120. Then..."), where the digit run
    is preceded by a word; that is the common case in math CoT and must still split.
    Decimals are excluded upstream by ``_is_decimal_point``.
    """
    j = i - 1
    if j < 0 or not text[j].isdigit():
        return False
    while j >= 0 and text[j].isdigit():
        j -= 1
    run_len = i - (j + 1)
    if run_len > 3:
        return False
    k = j
    while k >= 0 and text[k] in " \t":
        k -= 1
    if k < 0:
        return True                 # start of text -> line/list start
    # A comma sitting DIRECTLY between digits ("7,344") is a thousands separator, not a
    # clause break: the run is the tail of one number ending the sentence, so the '.'
    # is a real sentence end, not a list ordinal. (A clause-break comma before an
    # ordinal -- "..., 2." -- has a space after it, so k != j there.)
    if text[k] == "," and k == j and k - 1 >= 0 and text[k - 1].isdigit():
        return False
    return text[k] in ":,;\n"


def _ends_with_abbrev(text: str, end: int) -> bool:
    """True if the '.' at ``end`` closes a known abbreviation token."""
    j = end - 1
    while j >= 0 and (text[j].isalpha() or text[j] == "."):
        j -= 1
    word = text[j + 1:end].lower().rstrip(".")
    return word in _ABBREV


def segment_sentences(text: str, dollar: str = "math") -> list[Sentence]:
    """Split ``text`` into guarded CoT sentences (char spans only; no tokens yet).

    ``dollar`` selects the ``$`` policy ('math' | 'currency'); see ``_protected_mask``
    and ``dollar_for_dataset``. Use ``segment_for_dataset`` to key it off the dataset.
    """
    masked = _protected_mask(text, dollar=dollar)
    n = len(text)
    sentences: list[Sentence] = []
    start = 0
    idx = 0

    def emit(s: int, e: int) -> int:
        nonlocal idx
        seg = text[s:e]
        lstrip = len(seg) - len(seg.lstrip())
        rstrip = len(seg) - len(seg.rstrip())
        cs, ce = s + lstrip, e - rstrip
        if ce > cs:
            sentences.append(Sentence(idx, cs, ce, text[cs:ce]))
            idx += 1
        return e

    i = 0
    while i < n:
        # Paragraph break (blank line) is a hard boundary.
        if text[i] == "\n":
            m = re.match(r"\n[ \t]*\n", text[i:])
            if m:
                end = i + m.end()
                start = emit(start, i + 1)  # include the first newline with the sent.
                start = end                  # skip the blank-line whitespace
                i = end
                continue
        if (text[i] in _END_PUNCT and not masked[i]):
            # must be followed by whitespace or end-of-text
            j = i + 1
            # allow trailing quotes/brackets/closers to ride with the punctuation
            while j < n and text[j] in "\"')]}":
                j += 1
            at_end = j >= n
            followed_by_ws = j < n and text[j].isspace()
            if (at_end or followed_by_ws):
                if text[i] == "." and (_is_decimal_point(text, i)
                                       or _ends_with_abbrev(text, i)
                                       or _is_enumeration_marker(text, i)):
                    i += 1
                    continue
                start = emit(start, j)
                i = j
                continue
        i += 1
    if start < n:
        emit(start, n)
    return sentences


def map_to_token_spans(text: str, tokenizer,
                       add_special_tokens: bool = False,
                       dollar: str = "math") -> list[Sentence]:
    """Segment ``text`` and attach token spans ``(a_i, b_i)`` to each sentence.

    Uses the fast tokenizer's offset mapping. A token belongs to sentence i if its
    character interval overlaps ``[char_start, char_end)``. ``a_i`` is the first such
    token index and ``b_i`` the last (both inclusive). Special tokens (offset (0,0)
    with zero length) are skipped when assigning. ``dollar`` selects the ``$`` policy.
    """
    sents = segment_sentences(text, dollar=dollar)
    enc = tokenizer(text, return_offsets_mapping=True,
                    add_special_tokens=add_special_tokens)
    offsets = enc["offset_mapping"]

    out: list[Sentence] = []
    for s in sents:
        a_i = b_i = None
        for t, (o0, o1) in enumerate(offsets):
            if o1 <= o0:           # zero-length / special token
                continue
            # overlap between token [o0,o1) and sentence [char_start,char_end)
            if o0 < s.char_end and o1 > s.char_start:
                if a_i is None:
                    a_i = t
                b_i = t
        out.append(Sentence(s.index, s.char_start, s.char_end, s.text, a_i, b_i))
    return out


def segment_for_dataset(text: str, dataset: str) -> list[Sentence]:
    """``segment_sentences`` with the ``$`` policy keyed to ``dataset`` (mechanical, so a
    caller can't silently re-merge GSM8K currency runs by forgetting the flag)."""
    return segment_sentences(text, dollar=dollar_for_dataset(dataset))


def map_spans_for_dataset(text: str, tokenizer, dataset: str,
                          add_special_tokens: bool = False) -> list[Sentence]:
    """``map_to_token_spans`` with the ``$`` policy keyed to ``dataset``."""
    return map_to_token_spans(text, tokenizer, add_special_tokens=add_special_tokens,
                              dollar=dollar_for_dataset(dataset))
