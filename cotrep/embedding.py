"""Sentence embeddings + the median-cosine "semantically different" threshold (§0.3).

Two CoT sentences count as *different* when their embedding cosine is below the dataset
median over all sentence pairs (Thought Anchors, §0.3). This module loads a local
sentence-transformer (cached: all-MiniLM-L6-v2) and provides that threshold.
"""
from __future__ import annotations

import random

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cuda:0"):
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalized embeddings, shape [n, d]; cosine == dot product."""
        return self.model.encode(texts, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Row-wise cosine for already-normalized a,b (or matrix vs vector)."""
        return a @ b.T

    def median_pairwise_cosine(self, sentences: list[str], max_pairs: int = 200_000,
                               seed: int = 0) -> float:
        """Median cosine over (a sample of) all unordered sentence pairs (§0.3).

        For n sentences there are n(n-1)/2 pairs; we subsample to ``max_pairs`` for
        tractability and report the median similarity, the "different" threshold.
        """
        emb = self.encode(sentences)
        n = len(sentences)
        rng = random.Random(seed)
        if n * (n - 1) // 2 <= max_pairs:
            sims = (emb @ emb.T)[np.triu_indices(n, k=1)]
        else:
            sims = np.empty(max_pairs, dtype=np.float32)
            for k in range(max_pairs):
                i = rng.randrange(n)
                j = rng.randrange(n)
                while j == i:
                    j = rng.randrange(n)
                sims[k] = float(emb[i] @ emb[j])
        return float(np.median(sims))
