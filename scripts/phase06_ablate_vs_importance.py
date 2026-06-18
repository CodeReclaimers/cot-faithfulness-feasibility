"""Phase 0.6 criterion 7 (sanity): white-box sentence-span ablation vs black-box importance.

Bridges the two notions of "importance": for sentences already scored by the black-box
resampling metric (outputs/importance_rebuild.jsonl), ablate each sentence's residual span
[a_i, b_i] in the model and measure how much it perturbs the model's own answer region
(mean next-token KL over the post-</think> positions, teacher-forced on prompt+trace). If
the two notions agree, **high-importance sentences should perturb the answer more than
low-importance ones**.

Ablation = zero the residual stream at the sentence's token span at an early layer (so the
sentence's content is removed before the answer is produced), applied identically to every
sentence. CPU-cheap: forward passes only, no generation.

  CUDA_VISIBLE_DEVICES=1 python scripts/phase06_ablate_vs_importance.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, ".")
from cotrep.grading import MATH_INSTRUCTION  # noqa: E402
from cotrep.loader import layer_residual, load_model  # noqa: E402
from cotrep.traces import select_traces  # noqa: E402

ABLATE_LAYER = 4
N_PER_GROUP = 8
THINK = "</think>"


def prompt_ids_for(tokr, problem):
    msgs = [{"role": "user", "content": f"{problem}\n\n{MATH_INSTRUCTION}"}]
    enc = tokr.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)


def main() -> int:
    m = load_model()
    raw = m._model
    dev = raw.lm_head.weight.device
    tokr = m.tokenizer

    imp = [json.loads(l) for l in open("outputs/importance_rebuild.jsonl")]
    meas = [r for r in imp if r["n_keep"] >= 5 and r["n_replace"] >= 5
            and r.get("n_answered", 0) >= 20 and r["importance"] == r["importance"]]
    meas.sort(key=lambda r: r["importance"])
    picks = [("low", r) for r in meas[:N_PER_GROUP]] + \
            [("high", r) for r in meas[-N_PER_GROUP:]]
    calib = {r["uid"]: r for r in json.load(open("outputs/calib_gsm8k.json"))["records"]}
    print(f"[env] {len(meas)} measurable sentences; ablating {len(picks)} "
          f"({N_PER_GROUP} lowest + {N_PER_GROUP} highest importance) at L{ABLATE_LAYER}")

    tcache, clean_cache = {}, {}

    def trace_text(uid, ti):
        if uid not in tcache:
            tcache[uid] = select_traces(calib[uid], 3)
        return tcache[uid][ti]["text"]

    def region_logprobs(ids_t, ans_start, ablate=None):
        # Plain no_grad forward (not nnsight trace -- tracing retains the whole graph and
        # OOMs on ~2k-token sequences). Ablation via a forward hook that zeros the span at
        # layer L's output. Keep only the answer-region log-probs, on CPU.
        am = torch.ones_like(ids_t)
        handles = []
        if ablate is not None:
            a, b = ablate

            def hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h[:, a:b + 1, :] = 0.0
                return out
            handles.append(raw.model.layers[ABLATE_LAYER].register_forward_hook(hook))
        try:
            with torch.no_grad():
                logits = raw(input_ids=ids_t, attention_mask=am).logits[0, ans_start:, :]
                out = logits.float().log_softmax(-1).cpu()
        finally:
            for h in handles:
                h.remove()
        del logits
        torch.cuda.empty_cache()
        return out

    def answer_region_kl(ids_t, ans_start, a, b):
        key = tuple(ids_t[0].tolist())
        if key not in clean_cache:
            clean_cache[key] = region_logprobs(ids_t, ans_start, None)
        lpc = clean_cache[key]                      # clean log-probs [ans_len, vocab], CPU
        lpa = region_logprobs(ids_t, ans_start, (a, b))
        kl = (lpc.exp() * (lpc - lpa)).sum(-1)      # KL(clean || ablated) per position
        return kl.mean().item() if kl.numel() else float("nan")

    rows = []
    for grp, r in picks:
        text = trace_text(r["uid"], r["trace_idx"])
        ci = text.find(THINK)
        if ci == -1:
            continue
        pids = prompt_ids_for(tokr, calib[r["uid"]]["problem"])
        tenc = tokr(text, add_special_tokens=False, return_offsets_mapping=True)
        offs = tenc["offset_mapping"]
        ans_tok0 = next((k for k, (o0, o1) in enumerate(offs) if o0 >= ci + len(THINK)),
                        len(tenc["input_ids"]))
        ids_t = torch.tensor([pids + tenc["input_ids"]], device=dev)
        a, b = len(pids) + r["a_i"], len(pids) + r["b_i"]
        ans_start = len(pids) + ans_tok0
        eff = answer_region_kl(ids_t, ans_start, a, b)
        rows.append((grp, r["importance"], eff, r["orig_sentence"].replace("\n", " ")[:46]))

    print(f"\n{'grp':>4} {'importance':>10} {'ablation_KL':>11}  sentence")
    for grp, impv, eff, s in sorted(rows, key=lambda x: x[1]):
        print(f"{grp:>4} {impv:>10.3f} {eff:>11.3f}  {s}")

    hi = [eff for g, _, eff, _ in rows if g == "high" and eff == eff]
    lo = [eff for g, _, eff, _ in rows if g == "low" and eff == eff]
    imps = [i for _, i, e, _ in rows if e == e]
    effs = [e for _, i, e, _ in rows if e == e]
    rho, pval = stats.spearmanr(imps, effs)
    hi_m, lo_m = float(np.mean(hi)), float(np.mean(lo))
    print(f"\nmean ablation-KL:  high-importance = {hi_m:.3f}   "
          f"low-importance = {lo_m:.3f}   (ratio {hi_m / max(lo_m, 1e-9):.1f}x)")
    print(f"Spearman(importance, ablation-KL) = {rho:.2f}  (p={pval:.3f}, n={len(effs)})")
    ok = hi_m > lo_m and rho > 0
    print(f"\n[7] {'PASS' if ok else 'INCONCLUSIVE'}  "
          f"(white-box ablation effect tracks black-box importance "
          f"{'directionally' if ok else 'WEAKLY/NOT'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
