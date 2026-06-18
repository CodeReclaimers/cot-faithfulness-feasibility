"""Taxonomy auto-labeling into the 8 Thought Anchors categories (PRELIM-PLAN.md §0.4).

An instruct model (Qwen2.5-7B-Instruct, local) labels each CoT sentence given the
problem and a short window of preceding sentences. Greedy decoding; the reply is a
single category number 1-8. Hand-audit a subsample for reliability (§6.1.4).
"""
from __future__ import annotations

import os
import re

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

# Qwen2.5-3B-Instruct (cached): fits comfortably in vLLM on a 16 GB GPU; the 7B's bf16
# weights (~15 GB) exceed the KV budget there. 3B is adequate for 8-way role labeling
# given definitions + context; the §6.1.4 hand-audit checks reliability.
LABELER_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Order matters: index i (1-based) is category i in PRELIM-PLAN.md §0.4.
CATEGORIES = [
    "Problem Setup",            # 1 parsing/rephrasing the problem
    "Plan Generation",          # 2 stating a strategy / what to do next
    "Fact Retrieval",           # 3 recalling facts, formulas, definitions
    "Active Computation",       # 4 algebra, arithmetic, symbolic manipulation
    "Uncertainty Management",   # 5 doubt, backtracking, re-evaluating
    "Result Consolidation",     # 6 aggregating/summarizing intermediate results
    "Self Checking",            # 7 verifying prior steps
    "Final Answer Emission",    # 8 stating the final answer
]

_DEFS = """1. Problem Setup - parsing or rephrasing the problem; reading off given quantities.
2. Plan Generation - stating a strategy or what to do next; introducing a variable/approach.
3. Fact Retrieval - recalling an external fact, formula, definition, or rate ("he earns $10/hour").
4. Active Computation - actually doing algebra/arithmetic ("5 x 6 = 30", "16 - 2x = 2").
5. Uncertainty Management - DOUBT or BACKTRACKING: "wait", "hold on", "but actually",
   "let me reconsider", "is that right?", "let me think again", second-guessing or
   re-evaluating the approach/interpretation. Cue words wait/hold on/but/hmm/reconsider
   almost always mean THIS, not 7 or 8.
6. Result Consolidation - aggregating/summarizing intermediate results into a running total.
7. Self Checking - VERIFYING a specific already-done step or computation ("so that checks out",
   "5x6 is indeed 30"). Confirmation of a concrete prior step, without new doubt.
8. Final Answer Emission - stating THE final numeric answer to the whole problem."""

_FEWSHOT = """Examples:
Sentence: "But hold on, let me think again." -> 5
Sentence: "So, 5 x 6 = 30." -> 4
Sentence: "He earns $10 per hour." -> 3
Sentence: "So that checks out." -> 7
Sentence: "Let me denote the cost as x." -> 2
Sentence: "The bedroom is 18 feet by 12 feet." -> 1"""

_SYS = (
    "You label one sentence from a math reasoning chain into exactly one of eight "
    "categories. Reply with ONLY the category number (1-8), nothing else.\n\n"
    + _DEFS + "\n\n" + _FEWSHOT
)
_NUM_RE = re.compile(r"[1-8]")


def build_messages(problem: str, context: list[str], target: str) -> list[dict]:
    ctx = "\n".join(f"... {c}" for c in context[-3:]) if context else "(start of reasoning)"
    user = (f"Problem:\n{problem}\n\n"
            f"Preceding reasoning sentences:\n{ctx}\n\n"
            f"Sentence to classify:\n>>> {target}\n\n"
            "Category number (1-8):")
    return [{"role": "system", "content": _SYS},
            {"role": "user", "content": user}]


def parse_label(reply: str) -> int | None:
    m = _NUM_RE.search(reply)
    return int(m.group(0)) if m else None


class TaxonomyLabeler:
    def __init__(self, model: str = LABELER_MODEL, max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.85):
        from vllm import LLM
        self.llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization)

    def label_batch(self, items: list[dict]) -> list[dict]:
        """items: list of {problem, context (list[str]), target}. Returns per-item
        {category_index (1-8 or None), category, raw}."""
        from vllm import SamplingParams
        convs = [build_messages(it["problem"], it.get("context", []), it["target"])
                 for it in items]
        sp = SamplingParams(temperature=0.0, max_tokens=4, skip_special_tokens=True)
        outs = self.llm.chat(convs, sp, use_tqdm=False)
        res = []
        for o in outs:
            raw = o.outputs[0].text.strip()
            idx = parse_label(raw)
            res.append({"category_index": idx,
                        "category": CATEGORIES[idx - 1] if idx else None,
                        "raw": raw})
        return res
