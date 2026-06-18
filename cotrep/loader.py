"""Shared model loader for DeepSeek-R1-Distill-Qwen-1.5B via nnsight.

Phase 0 pins the residual-stream access convention used throughout:

- per-layer residual stream (block output): ``model.model.layers[L].output``
  -> hidden-state tensor ``[batch, seq, hidden]``
- residual *into* layer 0 (embedding output): ``model.model.embed_tokens.output``
- final RMSNorm: ``model.model.norm``
- unembedding: ``model.lm_head``

VERSION-DRIFT NOTE (deviation from PRELIM-PLAN.md §5.1, which was written against
nnsight 0.4): under the pinned stack here (nnsight 0.7.0 + transformers 5.12.0) a
Qwen2 decoder layer's ``.output`` is the **bare hidden-state tensor** ``[batch, seq,
hidden]``, NOT a ``(hidden_states, ...)`` tuple. So ``layers[L].output[0]`` (the
plan's pattern) indexes the *batch* dimension and yields ``[seq, hidden]`` — wrong.
The correct access is ``layers[L].output`` with no subscript. Use ``layer_residual``
below so this convention lives in exactly one place. nnsight envoys must also be read
in execution order inside a trace (embed -> layers -> norm -> lm_head), else nnsight
raises ``MissedProviderError``.

All architecture facts are asserted at load time against PRELIM-PLAN.md §1.1 so a
silent checkpoint swap cannot pass unnoticed.
"""
from __future__ import annotations

import torch
from nnsight import LanguageModel

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

# Verified architecture facts (PRELIM-PLAN.md §1.1 / config.json).
EXPECTED = {
    "num_hidden_layers": 28,
    "hidden_size": 1536,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "intermediate_size": 8960,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
}


def load_model(dtype: torch.dtype = torch.bfloat16,
               device_map: str = "auto",
               check_config: bool = True,
               attn_implementation: str | None = None) -> LanguageModel:
    """Load the 1.5B as an nnsight ``LanguageModel`` with weights dispatched.

    Uses bf16 (the native checkpoint dtype) to avoid fp16 rounding distribution
    shift (PRELIM-PLAN.md §1.2). ``dispatch=True`` materializes weights now so the
    very first ``trace`` does not pay a lazy-load cost mid-measurement.

    ``attn_implementation`` (e.g. ``"eager"``) is forwarded to the HF loader. Eager is
    required to edit the additive attention mask (Phase 0.6 attention suppression);
    flash/sdpa do not expose an editable per-position mask.
    """
    extra = {}
    if attn_implementation is not None:
        extra["attn_implementation"] = attn_implementation
    model = LanguageModel(
        MODEL_ID,
        device_map=device_map,
        dispatch=True,
        dtype=dtype,  # transformers>=5 renamed torch_dtype -> dtype
        **extra,
    )
    if check_config:
        cfg = model.config
        mismatches = []
        for key, want in EXPECTED.items():
            got = getattr(cfg, key, None)
            if got != want:
                mismatches.append(f"  {key}: expected {want!r}, got {got!r}")
        if mismatches:
            raise AssertionError(
                "Model config does not match the verified 1.5B architecture:\n"
                + "\n".join(mismatches)
            )
    return model


def layer_residual(model: LanguageModel, layer: int):
    """Residual stream at the *output* of block ``layer`` -> ``[batch, seq, hidden]``.

    Must be called inside a ``model.trace(...)`` context. Returns an nnsight proxy;
    call ``.save()`` on it to retain the value past the trace. See the VERSION-DRIFT
    NOTE in the module docstring for why there is no ``[0]`` here.
    """
    return model.model.layers[layer].output


def embed_residual(model: LanguageModel):
    """Residual stream *into* layer 0 (embedding output) -> ``[batch, seq, hidden]``."""
    return model.model.embed_tokens.output

