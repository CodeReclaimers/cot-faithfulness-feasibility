"""Phase 0.5 step 3 — counterfactual importance on the 1.5B (PRELIM-PLAN.md §6.1.3).

For a subset of CoT sentences from the in-band traces, run the resampling metric:
resample sentence i (and continuation) N times from the prefix S_0..S_{i-1}, partition
the resamples by cosine similarity of the resampled first sentence to the original
(median-cosine threshold), and take KL[replace || keep] over the final-answer
distributions, with bootstrap CIs (§0.3, §4).

Checkpointed: writes each sentence's result to the output JSONL as it completes, and
skips sentences already present on restart. Flushed logging for background runs.

Usage:
  python scripts/p05_importance.py --in outputs/calib.json --out outputs/importance.jsonl \
      --max-problems 20 --traces-per-problem 2 --sentences-per-trace 8 --rollouts 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, ".")
from cotrep.embedding import Embedder  # noqa: E402
from cotrep.grading import extract_last_boxed  # noqa: E402
from cotrep.importance import (importance_from_answers, normalize_answer,  # noqa: E402
                               partition_by_similarity)
from cotrep.segmentation import (dollar_for_dataset, map_to_token_spans,  # noqa: E402
                                 segment_sentences)

THINK_CLOSE = "</think>"


def log(msg: str) -> None:
    print(msg, flush=True)


def select_traces(record: dict, k: int) -> list[dict]:
    """Pick up to k traces that produced a boxed answer (prefer answer diversity)."""
    cands = [r for r in record["rollouts"] if extract_last_boxed(r["text"]) is not None
             and THINK_CLOSE in r["text"]]
    # diversify by (correct, boxed-answer) so the set isn't all identical traces
    seen, picked = set(), []
    for r in sorted(cands, key=lambda r: (not r["correct"], r["n_tokens"])):
        key = (r["correct"], normalize_answer(extract_last_boxed(r["text"])))
        if key in seen and len(cands) > k:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= k:
            break
    return picked[:k]


def select_sentences(trace_text: str, tokenizer, n: int, min_tokens: int = 4,
                     dollar: str = "math") -> list:
    """Sentences inside the <think> block, long enough, with continuation room."""
    cut = trace_text.find(THINK_CLOSE)
    cut = cut if cut != -1 else len(trace_text)
    sents = map_to_token_spans(trace_text, tokenizer, dollar=dollar)
    elig = [s for s in sents
            if s.char_end <= cut and s.a_i is not None
            and (s.b_i - s.a_i + 1) >= min_tokens]
    # drop the last two pre-</think> sentences (too close to the answer to be interesting)
    elig = elig[:-2] if len(elig) > 2 else elig
    if len(elig) <= n:
        return elig
    # evenly spaced across the trace
    step = len(elig) / n
    return [elig[int(i * step)] for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="outputs/calib.json")
    ap.add_argument("--out", default="outputs/importance.jsonl")
    ap.add_argument("--max-problems", type=int, default=20)
    ap.add_argument("--traces-per-problem", type=int, default=2)
    ap.add_argument("--sentences-per-trace", type=int, default=8)
    ap.add_argument("--rollouts", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=32,
                    help="sentences resampled per generate call (checkpoint granularity)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="vllm")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    calib = json.load(open(args.inp))
    in_band = [r for r in calib["records"] if 0.25 <= r["solve_rate"] <= 0.75]
    in_band = in_band[:args.max_problems]
    log(f"[imp] {len(in_band)} in-band problems from {args.inp} (backend={args.backend})")

    if args.backend == "vllm":
        from cotrep.vllm_backend import VLLMGenerator
        gen = VLLMGenerator(max_model_len=args.max_new_tokens + 3072)
    else:
        from cotrep.generate import Generator
        gen = Generator(device=args.device)
    emb = Embedder(device=args.device)

    # ---- build the unit list: (problem, trace, sentence) ---------------------
    units = []          # each: dict with prefix_ids, orig_sentence, meta
    pool_sentences = [] # for the median-cosine threshold
    for rec in in_band:
        dmode = dollar_for_dataset(rec["dataset"])  # '$' policy for this corpus (§3)
        traces = select_traces(rec, args.traces_per_problem)
        for ti, tr in enumerate(traces):
            text = tr["text"]
            prompt_ids = gen.prompt_ids_for_problem(rec["problem"])
            sents_all = segment_sentences(
                text[:text.find(THINK_CLOSE) if THINK_CLOSE in text else len(text)],
                dollar=dmode)
            pool_sentences.extend(s.text for s in sents_all)
            for s in select_sentences(text, gen.tokenizer, args.sentences_per_trace,
                                      dollar=dmode):
                prefix_text = text[:s.char_start]
                prefix_ids = prompt_ids + gen.tokenizer(
                    prefix_text, add_special_tokens=False)["input_ids"]
                units.append({
                    "uid": rec["uid"], "level": rec["level"], "type": rec["type"],
                    "dataset": rec["dataset"], "gold": rec["gold"],
                    "trace_idx": ti, "trace_correct": tr["correct"],
                    "sent_index": s.index, "a_i": s.a_i, "b_i": s.b_i,
                    "char_start": s.char_start, "char_end": s.char_end,
                    "orig_sentence": s.text, "prefix_ids": prefix_ids,
                })
    log(f"[imp] {len(units)} sentences to score; pool={len(pool_sentences)} sentences")

    threshold = emb.median_pairwise_cosine(pool_sentences, seed=args.seed)
    log(f"[imp] median-cosine 'different' threshold = {threshold:.4f}")

    # ---- resume: skip already-scored (uid,trace_idx,sent_index) --------------
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                d = json.loads(line)
                done.add((d["uid"], d["trace_idx"], d["sent_index"]))
            except Exception:
                pass
    log(f"[imp] {len(done)} sentences already scored; resuming")

    todo = [u for u in units if (u["uid"], u["trace_idx"], u["sent_index"]) not in done]
    log(f"[imp] {len(todo)} sentences remaining to score")

    fout = open(args.out, "a")
    t0 = time.time()
    scored = 0
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0:c0 + args.chunk]
        groups = gen.generate_samples([u["prefix_ids"] for u in chunk],
                                      n=args.rollouts,
                                      max_new_tokens=args.max_new_tokens,
                                      seed=args.seed)
        for u, comps in zip(chunk, groups):
            u_dollar = dollar_for_dataset(u["dataset"])
            first_sents, answers = [], []
            for c in comps:
                segs = segment_sentences(c.text, dollar=u_dollar)
                first_sents.append(segs[0].text if segs else c.text[:200])
                answers.append(normalize_answer(extract_last_boxed(c.text)))
            orig_emb = emb.encode([u["orig_sentence"]])
            cos = list(emb.cosine(emb.encode(first_sents), orig_emb)[:, 0].astype(float))
            keep_idx, repl_idx = partition_by_similarity(cos, threshold)
            res = importance_from_answers([answers[i] for i in keep_idx],
                                          [answers[i] for i in repl_idx],
                                          seed=args.seed)
            out = {k: u[k] for k in ("uid", "level", "type", "dataset", "trace_idx",
                                     "trace_correct", "sent_index", "a_i", "b_i",
                                     "orig_sentence")}
            out.update(res)
            out["n_rollouts"] = args.rollouts
            out["n_answered"] = sum(1 for a in answers if a != "<none>")
            out["answers"] = answers
            fout.write(json.dumps(out) + "\n")
            scored += 1
        fout.flush()
        dt = time.time() - t0
        last = res
        log(f"[imp] {scored}/{len(todo)} scored ({dt/scored:.1f}s/sent); last: "
            f"imp={last['importance']:.3f} keep/replace={last['n_keep']}/{last['n_replace']} "
            f"answered={out['n_answered']}/{args.rollouts}")
    fout.close()
    log(f"[imp] DONE: scored {scored} sentences in {time.time()-t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
