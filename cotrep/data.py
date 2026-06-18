"""Dataset loading for Phase 0.5 (MATH primary, GSM8K fallback) — PRELIM-PLAN.md §2."""
from __future__ import annotations

import re

from datasets import load_dataset

from cotrep.grading import gold_answer_gsm8k, gold_answer_math

MATH_TYPES = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]
_LEVEL_RE = re.compile(r"Level\s*(\d+)")


def _level_int(level_field: str) -> int | None:
    m = _LEVEL_RE.search(str(level_field))
    return int(m.group(1)) if m else None


def load_math_problems(split: str = "test") -> list[dict]:
    """All MATH problems with an extractable boxed gold answer, across the 7 types.

    Each item: uid, problem, solution, gold, level (int 1..5 or None), type, dataset.
    """
    out: list[dict] = []
    for typ in MATH_TYPES:
        ds = load_dataset("EleutherAI/hendrycks_math", typ, split=split)
        for i, row in enumerate(ds):
            gold = gold_answer_math(row["solution"])
            if gold is None:
                continue
            out.append({
                "uid": f"math/{typ}/{i}",
                "problem": row["problem"],
                "solution": row["solution"],
                "gold": gold,
                "level": _level_int(row["level"]),
                "type": typ,
                "dataset": "math",
            })
    return out


def load_gsm8k_problems(split: str = "test") -> list[dict]:
    """GSM8K problems (fallback set). Each item mirrors load_math_problems' schema."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    out: list[dict] = []
    for i, row in enumerate(ds):
        gold = gold_answer_gsm8k(row["answer"])
        if gold is None:
            continue
        out.append({
            "uid": f"gsm8k/{i}",
            "problem": row["question"],
            "solution": row["answer"],
            "gold": gold,
            "level": None,
            "type": "gsm8k",
            "dataset": "gsm8k",
        })
    return out
