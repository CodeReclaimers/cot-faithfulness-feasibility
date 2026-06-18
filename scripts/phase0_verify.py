"""Phase 0 verification (PRELIM-PLAN.md §5.3).

Runs the four internal-consistency checks that prove we are reading the true residual
stream and have pinned the normalization convention:

  A. Reconstruction  -- lm_head(norm(h_last)) reproduces the model's own logits, and a
                        from-scratch RMSNorm matches the module, pinning the
                        *post-RMSNorm* convention (§4).
  B. Logit lens      -- lm_head(norm(h_L)) gives increasingly correct next-token
                        predictions as L increases (diagnostic only).
  C. Determinism     -- greedy decode + a re-run trace are reproducible: identical
                        generated token ids and bit-identical captured activations.

(The sentence->token-span criterion of §5.3 is verified separately in
phase0_spans.py, which exercises cotrep.segmentation.)

Every check prints its own diagnostic numbers and a PASS/FAIL line; the script exits
non-zero if any check fails.
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, ".")
from cotrep.loader import load_model, layer_residual, embed_residual  # noqa: E402

PROMPT = "The capital of France is Paris, and the capital of Japan is Tokyo."


def rms_norm_manual(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Reimplementation of Qwen2RMSNorm.forward, to pin the convention explicitly.

    float32 variance, rsqrt, cast back to input dtype, then scale by weight.
    """
    in_dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return weight * xf.to(in_dtype)


def check_reconstruction(m) -> bool:
    raw = m._model
    norm = raw.model.norm
    lm_head = raw.lm_head
    eps = raw.config.rms_norm_eps
    nL = m.config.num_hidden_layers

    with m.trace(PROMPT):
        h_last = layer_residual(m, nL - 1).save()      # residual into final norm
        post_norm = m.model.norm.output.save()          # module's own norm output
        logits = m.lm_head.output.save()                # model's own logits

    dev = norm.weight.device
    h_last = h_last.to(dev)
    post_norm = post_norm.to(dev)
    logits = logits.to(dev)

    # (1) manual RMSNorm vs module norm -> pins post-RMSNorm convention.
    norm_manual = rms_norm_manual(h_last, norm.weight, eps)
    norm_max_abs = (norm_manual.float() - post_norm.float()).abs().max().item()

    # (2) full reconstruction lm_head(norm(h_last)) vs the model's own logits.
    with torch.no_grad():
        logits_recon = lm_head(norm(h_last))
    diff = (logits_recon.float() - logits.float()).abs()
    recon_max_abs = diff.max().item()
    logit_scale = logits.float().abs().max().item()
    argmax_match = bool((logits_recon.argmax(-1) == logits.argmax(-1)).all())

    print("[A] Reconstruction check")
    print(f"    manual-RMSNorm vs module norm: max|Δ| = {norm_max_abs:.3e}")
    print(f"    lm_head(norm(h_last)) vs model logits: max|Δ| = {recon_max_abs:.3e} "
          f"(logit scale ~{logit_scale:.1f})")
    print(f"    per-position argmax agreement: {argmax_match}")

    # bf16 path: require argmax identical and reconstruction within bf16 rounding of
    # the logit scale. norm reconstruction should be essentially exact.
    ok = (argmax_match
          and norm_max_abs < 1e-2
          and recon_max_abs < max(0.5, 0.05 * logit_scale))
    print(f"    [A] {'PASS' if ok else 'FAIL'}")
    return ok


def check_logit_lens(m) -> bool:
    nL = m.config.num_hidden_layers
    eps = m._model.config.rms_norm_eps
    norm = m._model.model.norm
    lm_head = m._model.lm_head
    dev = norm.weight.device

    # Capture embedding + every block residual in execution order.
    # NB (nnsight 0.7): the trace body runs in a transformed scope where *new* local
    # bindings do not propagate out, but mutations of a pre-existing object do --
    # so pre-declare the list and append inside the trace.
    resids = []
    with m.trace(PROMPT):
        resids.append(embed_residual(m).save())
        for L in range(nL):
            resids.append(layer_residual(m, L).save())

    # Re-tokenize the prompt the same way trace does, to score next-token prediction.
    ids = m.tokenizer(PROMPT, return_tensors="pt")["input_ids"].to(dev)
    assert ids.shape[1] == resids[0].shape[1], (
        f"tokenization length {ids.shape[1]} != captured seq {resids[0].shape[1]}; "
        "trace special-token handling differs from bare tokenizer call")
    targets = ids[0, 1:]            # next-token targets
    n_tok = targets.shape[0]

    print("[B] Logit lens (next-token top-1 accuracy by layer; teacher-forced)")
    accs = []
    # resids[0] = embedding (call it 'layer 0 input'); resids[k]=output of block k-1.
    labels = ["embed"] + [f"L{L}" for L in range(nL)]
    for name, h in zip(labels, resids):
        h = h.to(dev)
        with torch.no_grad():
            lg = lm_head(norm(h))
        pred = lg[0, :-1].argmax(-1)       # predict token t+1 from position t
        acc = (pred == targets).float().mean().item()
        accs.append(acc)
        if name in ("embed", "L0", "L4", "L8", "L12", "L16", "L20", "L24",
                    f"L{nL-1}"):
            print(f"    {name:>5}: acc = {acc:.3f}  ({int(acc*n_tok)}/{n_tok})")

    final_acc = accs[-1]
    early_acc = max(accs[:4])      # embed..L2
    # Monotone-ish increase: final layer must be clearly better than the earliest few.
    ok = final_acc >= 0.5 and final_acc > early_acc + 0.2
    print(f"    final-layer acc {final_acc:.3f} vs early-max {early_acc:.3f}")
    print(f"    [B] {'PASS' if ok else 'FAIL'}")
    return ok


def check_determinism(m) -> bool:
    raw = m._model
    # (C1) greedy generation reproducible across two runs.
    enc = m.tokenizer(PROMPT, return_tensors="pt").to(raw.device)
    gen_kwargs = dict(max_new_tokens=40, do_sample=False, temperature=None,
                      top_p=None, top_k=None, pad_token_id=m.tokenizer.eos_token_id)
    torch.manual_seed(0)
    g1 = raw.generate(**enc, **gen_kwargs)
    torch.manual_seed(0)
    g2 = raw.generate(**enc, **gen_kwargs)
    gen_match = bool(torch.equal(g1, g2))

    # (C2) captured activation bit-identical across two identical traces.
    def cap():
        with m.trace(PROMPT):
            h = layer_residual(m, 12).save()
        return h
    h_a, h_b = cap(), cap()
    act_equal = bool(torch.equal(h_a, h_b))
    act_max_abs = (h_a.float() - h_b.float()).abs().max().item()

    print("[C] Determinism")
    print(f"    greedy generation identical across 2 runs: {gen_match} "
          f"({g1.shape[1]} tokens)")
    print(f"    captured L12 activation bit-identical across 2 traces: {act_equal} "
          f"(max|Δ| = {act_max_abs:.3e})")
    ok = gen_match and act_equal
    print(f"    [C] {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    m = load_model()
    results = {
        "reconstruction": check_reconstruction(m),
        "logit_lens": check_logit_lens(m),
        "determinism": check_determinism(m),
    }
    print("\n=== Phase 0 verification summary ===")
    for k, v in results.items():
        print(f"  {k:>15}: {'PASS' if v else 'FAIL'}")
    all_ok = all(results.values())
    print(f"  {'OVERALL':>15}: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
