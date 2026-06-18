"""Phase 0 smoke test (PRELIM-PLAN.md §5.2).

Loads the 1.5B, prints layer/d_model/vocab, captures a mid-layer residual and the
logits for a trivial prompt, and checks their shapes. This is the minimal "does the
trace API read tensors at all" gate before the full verification in phase0_verify.py.
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, ".")
from cotrep.loader import load_model, layer_residual  # noqa: E402


def main() -> int:
    m = load_model()
    print(f"num_hidden_layers={m.config.num_hidden_layers} "
          f"hidden_size={m.config.hidden_size} "
          f"vocab_size={m.config.vocab_size}")
    assert m.config.num_hidden_layers == 28
    assert m.config.hidden_size == 1536
    assert m.config.vocab_size == 151936

    with m.trace("2+2="):
        h12 = layer_residual(m, 12).save()
        logits = m.lm_head.output.save()

    print(f"h12.shape={tuple(h12.shape)} dtype={h12.dtype}")
    print(f"logits.shape={tuple(logits.shape)} dtype={logits.dtype}")

    seq = h12.shape[1]
    assert tuple(h12.shape) == (1, seq, 1536), h12.shape
    assert tuple(logits.shape) == (1, seq, 151936), logits.shape

    # Show the model's next-token prediction for the trivial prompt as a sanity read.
    next_id = int(logits[0, -1].argmax())
    print(f"argmax next-token id={next_id} -> {m.tokenizer.decode([next_id])!r}")

    print("SMOKE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
