"""Phase 0.6 intervention smoke test — residual-stream core (PHASE-0.6-PLAN.md, criteria 1-4).

Write-side counterpart to Phase 0: verifies nnsight can INTERVENE on the 1.5B residual
stream (not just read it) and that interventions produce interpretable, measurable effects.

  1. Null intervention is a no-op   -- write the clean activation back -> bit-identical logits
  2. Zero-ablation has an effect     -- zero a position's residual -> logits change
  3. Directional steering            -- add a token's unembedding direction -> its logit rises
  4. Activation patching A<-B        -- inject B's activation into A -> A moves toward B

Write idiom (robust against nnsight 0.7 API drift): do ALL tensor slicing OUTSIDE the trace
and assign a whole [1, seq, hidden] tensor back to ``layers[L].output`` inside it. Criterion 1
is the canary -- if writing the clean values back is not bit-identical, the write path is
unfaithful and everything after it is suspect.

Run on a single GPU so cross-trace patching is device-trivial:
  CUDA_VISIBLE_DEVICES=1 python scripts/phase06_intervene.py
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, ".")
from cotrep.loader import load_model, layer_residual  # noqa: E402

# End mid-fact ("…the city of") so the greedy next token is the content word itself
# (one BPE token, leading space) rather than a formatting/whitespace token — makes the
# steering and patching targets semantically meaningful.
PROMPT_A = "The capital of France is the city of"
PROMPT_B = "The capital of Japan is the city of"


def capture(m, prompt, layer):
    """Clean run: return (layer-`layer` residual [1,seq,hidden], logits [1,seq,vocab])."""
    with m.trace(prompt):
        h = layer_residual(m, layer).save()
        lg = m.lm_head.output.save()
    return h, lg


def patched_logits(m, prompt, layer, new_output):
    """Run `prompt`, overwrite layer `layer`'s output with `new_output`, return logits."""
    with m.trace(prompt):
        m.model.layers[layer].output = new_output
        lg = m.lm_head.output.save()
    return lg


def tok(m, t):
    return repr(m.tokenizer.decode([int(t)]))


def main() -> int:
    m = load_model()
    raw = m._model
    dev = raw.lm_head.weight.device
    nL = m.config.num_hidden_layers
    print(f"[env] layers={nL} device={dev} dtype={raw.lm_head.weight.dtype}")

    # Clean references for A and B (last-position next-token predictions).
    hA14, lgA = capture(m, PROMPT_A, 14)
    _, lgB = capture(m, PROMPT_B, 14)
    tokA = int(lgA[0, -1].argmax()); tokB = int(lgB[0, -1].argmax())
    print(f"[clean] A {PROMPT_A!r} -> {tok(m, tokA)}   B {PROMPT_B!r} -> {tok(m, tokB)}")

    results = {}

    # ---- 1. Null intervention is a no-op -------------------------------------
    lg_null = patched_logits(m, PROMPT_A, 14, hA14.to(dev))
    maxd = (lgA.float() - lg_null.float()).abs().max().item()
    c1 = bool(torch.equal(lgA, lg_null))
    print("\n[1] Null intervention (write clean activation back at L14)")
    print(f"    logits vs clean: max|Δ| = {maxd:.3e}; bit-identical = {c1}")
    print(f"    [1] {'PASS' if c1 else 'FAIL'}  (write path is faithful)")
    results["null_noop"] = c1

    # ---- 2. Zero-ablation has an effect --------------------------------------
    h_zero = hA14.clone(); h_zero[:, -1, :] = 0.0
    lg_zero = patched_logits(m, PROMPT_A, 14, h_zero.to(dev))
    last_c, last_z = lgA[0, -1], lg_zero[0, -1]
    maxd2 = (last_c.float() - last_z.float()).abs().max().item()
    tokz = int(last_z.argmax())
    scale = last_c.float().abs().max().item()
    c2 = maxd2 > 1.0
    print("\n[2] Zero-ablate the last-position residual at L14")
    print(f"    last-token logits max|Δ| = {maxd2:.2f} (logit scale ~{scale:.1f})")
    print(f"    argmax: clean {tok(m, tokA)} -> ablated {tok(m, tokz)} "
          f"(changed = {tokA != tokz})")
    print(f"    [2] {'PASS' if c2 else 'FAIL'}  (writes propagate downstream)")
    results["ablation_effect"] = c2

    # ---- 3. Directional steering is interpretable ----------------------------
    hF, lgF = capture(m, PROMPT_A, nL - 1)               # final block output -> norm input
    direction = raw.lm_head.weight[tokB].float()
    direction = (direction / direction.norm()).to(hF.dtype).to(dev)
    base = hF[0, -1].float().norm().item()
    print(f"\n[3] Steer last-position residual at final layer toward {tok(m, tokB)} "
          f"(||resid||={base:.1f})")
    logits_t, ranks = [], []
    for k in range(4):
        alpha = k * base / 4.0
        h_s = hF.clone(); h_s[:, -1, :] = h_s[:, -1, :] + alpha * direction
        lg_s = patched_logits(m, PROMPT_A, nL - 1, h_s.to(dev))
        lt = lg_s[0, -1, tokB].item()
        rank = int((lg_s[0, -1] > lg_s[0, -1, tokB]).sum())     # 0 = top-1
        logits_t.append(lt); ranks.append(rank)
        print(f"    alpha={alpha:6.1f}:  logit[{tok(m, tokB)}] = {lt:7.2f}   rank = {rank}")
    c3 = all(logits_t[i + 1] > logits_t[i] for i in range(3)) and ranks[-1] < ranks[0]
    print(f"    [3] {'PASS' if c3 else 'FAIL'}  (monotone rise + rank improves; "
          f"consistent with lm_head∘norm decode)")
    results["steering"] = c3

    # ---- 4. Activation patching A<-B -----------------------------------------
    print(f"\n[4] Patch B's last-position residual into A; does A move toward "
          f"{tok(m, tokB)}?")
    base_logit_B_in_A = lgA[0, -1, tokB].item()
    print(f"    A clean: logit[{tok(m, tokB)}] = {base_logit_B_in_A:.2f}, "
          f"argmax {tok(m, tokA)}")
    rose = False
    for L in (7, 14, 21):
        hB_L, _ = capture(m, PROMPT_B, L)
        hA_L, _ = capture(m, PROMPT_A, L)
        hA_patched = hA_L.clone()
        hA_patched[:, -1, :] = hB_L[:, -1, :]
        lg_p = patched_logits(m, PROMPT_A, L, hA_patched.to(dev))
        lt = lg_p[0, -1, tokB].item()
        amp = int(lg_p[0, -1].argmax())
        flipped = (amp == tokB)
        rose = rose or (lt > base_logit_B_in_A + 2.0) or flipped
        print(f"    patch@L{L:>2}: logit[{tok(m, tokB)}] {base_logit_B_in_A:6.2f} -> "
              f"{lt:6.2f}   A argmax -> {tok(m, amp)}{'  [flipped to B]' if flipped else ''}")
    c4 = rose
    print(f"    [4] {'PASS' if c4 else 'FAIL'}  (A's distribution moves toward B's)")
    results["activation_patching"] = c4

    print("\n=== Phase 0.6 intervention summary ===")
    for k, v in results.items():
        print(f"  {k:>22}: {'PASS' if v else 'FAIL'}")
    all_ok = all(results.values())
    print(f"  {'OVERALL':>22}: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
