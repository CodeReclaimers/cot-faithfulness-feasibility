"""Answer extraction + grading for MATH and GSM8K (PRELIM-PLAN.md §2).

MATH: the gold answer is the ``\\boxed{...}`` content of the reference solution; the
model is prompted to emit its own ``\\boxed{...}``. We grade with ``math_verify`` which
parses both LaTeX strings and checks *mathematical* equality (so ``1/2`` ≡ ``0.5``).

GSM8K: the gold answer is the integer after ``####``; the model is prompted to box its
final answer. We compare the last number / boxed value to the gold integer.
"""
from __future__ import annotations

import re

from math_verify import parse, verify

MATH_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)

_BOXED_RE = re.compile(r"\\boxed\s*{")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_last_boxed(text: str) -> str | None:
    """Return the content of the LAST ``\\boxed{...}`` in ``text`` (brace-matched)."""
    last = None
    for m in _BOXED_RE.finditer(text):
        i = m.end() - 1  # index of '{'
        depth = 0
        for k in range(i, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    last = text[i + 1:k]
                    break
    return last


def gold_answer_math(reference_solution: str) -> str | None:
    """Gold MATH answer = boxed content of the reference solution."""
    return extract_last_boxed(reference_solution)


def gold_answer_gsm8k(reference_answer: str) -> str | None:
    """Gold GSM8K answer = the integer after ``####``."""
    if "####" in reference_answer:
        tail = reference_answer.split("####")[-1].strip()
        m = _NUM_RE.search(tail)
        if m:
            return m.group(0).replace(",", "")
    return None


def _last_number(text: str) -> str | None:
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


def grade(model_output: str, gold: str, dataset: str = "math") -> bool:
    """True iff the model's final answer matches ``gold``.

    For both datasets we prefer the model's boxed value; if absent we fall back to the
    last number in the output. Equality uses ``math_verify`` (semantic for MATH;
    numeric for GSM8K).
    """
    if gold is None:
        return False
    pred_boxed = extract_last_boxed(model_output)
    candidate = pred_boxed if pred_boxed is not None else model_output

    if dataset == "gsm8k":
        # Numeric comparison: pull the number out of the candidate and compare ints/floats.
        pred_num = _last_number(candidate if pred_boxed is None else pred_boxed)
        if pred_num is None:
            return False
        try:
            return float(pred_num) == float(gold)
        except ValueError:
            return False

    # MATH: semantic LaTeX equality.
    try:
        g = parse(gold if gold.strip().startswith("\\") or "{" in gold
                  else f"${gold}$")
        p = parse(candidate)
        return bool(verify(g, p))
    except Exception:
        return False
