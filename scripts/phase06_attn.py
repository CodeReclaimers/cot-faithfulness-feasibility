"""Phase 0.6 criteria 5-6 (PHASE-0.6-PLAN.md): attention suppression + determinism.

5. Attention suppression (reproduces Thought Anchors' actual causal intervention):
   mask ALL attention (every layer/head) toward a target sentence's token span and
   measure the KL effect on a later token. Implemented by adding -inf to the additive
   attention mask at the suppressed KEY columns via a forward pre-hook on each
   ``self_attn`` (requires eager attention; flash/sdpa expose no editable mask). Masking
   key columns is head-agnostic, so GQA (12 query heads / 2 KV heads) needs no special
   handling. Position 0 is kept un-suppressed so no query ends up with an all-masked row
   (which would NaN the softmax).

6. Determinism: the attention suppression and a residual zero-ablation are each
   bit-identical across two runs (the intervention analogue of Phase 0's read determinism).

Probe: an in-context COPY task -- the continuation must copy a code stated in sentence 1,
so suppressing attention to sentence 1 should sharply break the copy (isolates the
in-context dependence from parametric knowledge).

  CUDA_VISIBLE_DEVICES=1 python scripts/phase06_attn.py
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, ".")
from cotrep.loader import load_model, layer_residual  # noqa: E402

# In-context word copy: the continuation should copy "Marcus" from sentence 1 (a clean
# space-led single token, unlike bare digits which the model fronts with a whitespace
# token). Suppressing attention to sentence 1 should break the copy.
PROMPT = "The winner is Marcus. The winner is"


def kl(p_logits, q_logits) -> float:
    p = p_logits.float().softmax(-1)
    q = q_logits.float().softmax(-1)
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum().item()


def main() -> int:
    m = load_model(attn_implementation="eager")
    raw = m._model
    dev = raw.lm_head.weight.device
    tokr = m.tokenizer

    enc = tokr(PROMPT, return_tensors="pt").to(dev)
    ids = enc["input_ids"][0]
    toks = [tokr.decode([t]) for t in ids]
    dot = next(i for i, t in enumerate(toks) if t.strip() == ".")
    a, b = 1, dot          # keep position 0 un-masked -> no all-masked softmax row
    print(f"[env] eager attn; {len(ids)} tokens; suppress key span [{a},{b}] = "
          f"{''.join(toks[a:b + 1])!r}")

    MIN = torch.finfo(raw.dtype).min
    seen = {"shape": None}

    def hook(module, args, kwargs):
        am = kwargs.get("attention_mask", None)
        if torch.is_tensor(am) and am.dim() == 4:
            am = am.clone(); am[..., a:b + 1] = MIN
            seen["shape"] = tuple(am.shape)
            return args, {**kwargs, "attention_mask": am}
        new = list(args)
        for i, x in enumerate(new):
            if torch.is_tensor(x) and x.dim() == 4 and x.is_floating_point():
                x = x.clone(); x[..., a:b + 1] = MIN; new[i] = x
                seen["shape"] = tuple(x.shape)
                return tuple(new), kwargs
        return args, kwargs

    def last_logits(suppress: bool):
        handles = []
        if suppress:
            handles = [l.self_attn.register_forward_pre_hook(hook, with_kwargs=True)
                       for l in raw.model.layers]
        try:
            with torch.no_grad():
                return raw(**enc).logits[0, -1].clone()
        finally:
            for h in handles:
                h.remove()

    clean = last_logits(False)
    supp = last_logits(True)
    klv = kl(supp, clean)
    maxd = (clean.float() - supp.float()).abs().max().item()
    tc, ts = int(clean.argmax()), int(supp.argmax())
    p_clean = clean.float().softmax(-1)[tc].item()       # P(copied token), clean
    p_supp = supp.float().softmax(-1)[tc].item()         # ... under suppression
    print(f"\n[5] Attention suppression of sentence 1 (in-context copy task)")
    print(f"    hook saw additive mask shape: {seen['shape']}")
    print(f"    last-token KL(supp||clean) = {klv:.3f};  max|Δlogit| = {maxd:.2f}")
    print(f"    copied token {tokr.decode([tc])!r}: P = {p_clean:.2f} (clean) -> "
          f"{p_supp:.2f} (suppressed)   [copy {'BROKEN' if p_supp < p_clean/2 else 'kept'}]")
    print(f"    next-token argmax: clean {tokr.decode([tc])!r} -> "
          f"suppressed {tokr.decode([ts])!r}  (changed = {tc != ts})")
    c5 = seen["shape"] is not None and klv > 0.05
    print(f"    [5] {'PASS' if c5 else 'FAIL'}  (attention suppression propagates)")

    # ---- 6. determinism ------------------------------------------------------
    s1, s2 = last_logits(True), last_logits(True)
    det_attn = bool(torch.equal(s1, s2))

    def resid_ablate():
        with m.trace(PROMPT):
            h = layer_residual(m, 14).save()
        hz = h.clone(); hz[:, -1, :] = 0.0
        with m.trace(PROMPT):
            m.model.layers[14].output = hz.to(dev)
            lg = m.lm_head.output.save()
        return lg

    r1, r2 = resid_ablate(), resid_ablate()
    det_resid = bool(torch.equal(r1, r2))
    print(f"\n[6] Intervention determinism (bit-identical across 2 runs)")
    print(f"    attention suppression: {det_attn}")
    print(f"    residual zero-ablation: {det_resid}")
    c6 = det_attn and det_resid
    print(f"    [6] {'PASS' if c6 else 'FAIL'}")

    print("\n=== Phase 0.6 criteria 5-6 summary ===")
    print(f"  attention_suppression: {'PASS' if c5 else 'FAIL'}")
    print(f"  {'determinism':<21}: {'PASS' if c6 else 'FAIL'}")
    ok = c5 and c6
    print(f"  {'OVERALL':<21}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
