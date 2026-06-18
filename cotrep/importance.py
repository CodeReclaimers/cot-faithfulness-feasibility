"""Counterfactual importance via black-box resampling (PRELIM-PLAN.md §0.3, §4).

Operationalizes the Thought Anchors metric. For CoT sentence S_i we resample the
sentence at position i (and the continuation) many times from the prefix S_0..S_{i-1},
then partition the resamples by whether the *resampled* first sentence is semantically
similar to the original S_i (cosine >= median threshold -> "keep") or different
(cosine < threshold -> "replace"). Importance is the KL between the resulting
final-answer distributions:

    importance(S_i) = D_KL[ p(answer | replace) || p(answer | keep) ]

Per §4 the plug-in KL is biased/high-variance for peaked answer distributions, so we
(a) Laplace-smooth the categorical answer distributions and (b) report bootstrap CIs.
The exact value is secondary here; the feasibility gate needs the *spread* of
importance across sentences and categories, which this ranking supports.
"""
from __future__ import annotations

import random
import re

import numpy as np

_WS = re.compile(r"\s+")


def normalize_answer(boxed: str | None) -> str:
    """Canonicalize a boxed answer string for categorical grouping.

    Light normalization only (whitespace, \\left/\\right, \\!, $, \\text wrappers).
    Equivalent-but-differently-written answers (1/2 vs 0.5) may land in distinct
    buckets -- accepted measurement noise for the feasibility screen (§4).
    """
    if boxed is None:
        return "<none>"
    s = boxed.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("$", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = _WS.sub("", s)
    return s if s else "<none>"


def _dist(answers: list[str], support: list[str], alpha: float) -> np.ndarray:
    idx = {a: k for k, a in enumerate(support)}
    counts = np.full(len(support), alpha, dtype=np.float64)
    for a in answers:
        counts[idx[a]] += 1.0
    return counts / counts.sum()


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """D_KL[p || q] in nats (both must be strictly positive, same support)."""
    return float(np.sum(p * np.log(p / q)))


def importance_from_answers(keep_answers: list[str], replace_answers: list[str],
                            alpha: float = 0.5, n_boot: int = 1000,
                            seed: int = 0) -> dict:
    """KL[replace || keep] over the pooled answer support, with a bootstrap CI.

    ``alpha`` is the Laplace pseudo-count per answer bucket. Returns the point estimate,
    the 2.5/97.5 bootstrap percentiles, and the keep/replace counts.
    """
    support = sorted(set(keep_answers) | set(replace_answers))
    if not support or not keep_answers or not replace_answers:
        return {"importance": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "n_keep": len(keep_answers),
                "n_replace": len(replace_answers), "support": len(support)}
    p_keep = _dist(keep_answers, support, alpha)
    p_replace = _dist(replace_answers, support, alpha)
    point = kl(p_replace, p_keep)

    rng = np.random.default_rng(seed)
    ka = np.array(keep_answers, dtype=object)
    ra = np.array(replace_answers, dtype=object)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        kb = list(rng.choice(ka, size=len(ka), replace=True))
        rb = list(rng.choice(ra, size=len(ra), replace=True))
        boots[b] = kl(_dist(rb, support, alpha), _dist(kb, support, alpha))
    return {"importance": point,
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)),
            "n_keep": len(keep_answers), "n_replace": len(replace_answers),
            "support": len(support)}


def partition_by_similarity(cosines: list[float], threshold: float):
    """Indices of 'keep' (cos >= thr, similar) and 'replace' (cos < thr) resamples."""
    keep = [i for i, c in enumerate(cosines) if c >= threshold]
    replace = [i for i, c in enumerate(cosines) if c < threshold]
    return keep, replace
