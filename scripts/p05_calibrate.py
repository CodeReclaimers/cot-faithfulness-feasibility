"""Phase 0.5 step 1 — solve-band calibration on the 1.5B (PRELIM-PLAN.md §6.1.1).

Screen MATH problems, draw K rollouts each at temperature 0.6 / top-p 0.95, grade,
and estimate per-problem solve rate. Select the 25-75% in-band set. The rollouts are
saved verbatim so the in-band ones double as the traces for step 2 (no regeneration).

The published 25-75% band was measured on the 14B and does NOT transfer; this measures
it directly on the 1.5B (§2). If the band is too thin on full MATH, rerun restricted to
levels 1-3 (``--levels 1 2 3``) or against GSM8K (``--dataset gsm8k``), recording the
comparability tradeoff.

Usage:
  python scripts/p05_calibrate.py --n-problems 160 --rollouts 8 --out outputs/calib.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from cotrep.data import load_gsm8k_problems, load_math_problems  # noqa: E402
from cotrep.grading import extract_last_boxed, grade  # noqa: E402

# Screening weights toward harder levels — the math-distilled 1.5B is strong, so the
# in-band problems concentrate at levels 4-5.
LEVEL_WEIGHTS = {1: 0.5, 2: 0.75, 3: 1.0, 4: 1.5, 5: 1.5, None: 1.0}


def log(msg: str) -> None:
    print(msg, flush=True)


def stratified_sample(problems: list[dict], n: int, levels: list[int] | None,
                      seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = [p for p in problems if levels is None or p["level"] in levels]
    by_level: dict = defaultdict(list)
    for p in pool:
        by_level[p["level"]].append(p)
    for v in by_level.values():
        rng.shuffle(v)
    # allocate n across levels proportional to weights
    keys = sorted(by_level, key=lambda x: (x is None, x))
    w = {k: LEVEL_WEIGHTS.get(k, 1.0) for k in keys}
    tot = sum(w.values())
    chosen: list[dict] = []
    for k in keys:
        take = min(len(by_level[k]), round(n * w[k] / tot))
        chosen.extend(by_level[k][:take])
    rng.shuffle(chosen)
    return chosen[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["math", "gsm8k"], default="math")
    ap.add_argument("--n-problems", type=int, default=160)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--levels", type=int, nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/calib.json")
    args = ap.parse_args()

    log(f"[calib] loading {args.dataset} problems...")
    problems = (load_math_problems() if args.dataset == "math"
                else load_gsm8k_problems())
    log(f"[calib] {len(problems)} problems with gold answers")
    sample = stratified_sample(problems, args.n_problems, args.levels, args.seed)
    log(f"[calib] sampled {len(sample)} problems; level dist = "
        f"{dict(sorted(Counter(p['level'] for p in sample).items(), key=lambda x:(x[0] is None,x[0])))}")

    if args.backend == "vllm":
        from cotrep.vllm_backend import VLLMGenerator
        gen = VLLMGenerator(max_model_len=args.max_new_tokens + 1024)
    else:
        from cotrep.generate import Generator
        gen = Generator()

    prefixes = [gen.prompt_ids_for_problem(p["problem"]) for p in sample]
    log(f"[calib] generating {len(prefixes)}x{args.rollouts} rollouts "
        f"(<= {args.max_new_tokens} new tok, backend {args.backend})...")
    t0 = time.time()
    if args.backend == "vllm":
        groups = gen.generate_samples(prefixes, n=args.rollouts,
                                      max_new_tokens=args.max_new_tokens, seed=args.seed)
    else:
        groups = gen.generate_samples(prefixes, n=args.rollouts,
                                      max_new_tokens=args.max_new_tokens,
                                      batch_size=args.batch_size, seed=args.seed)
    dt = time.time() - t0
    ntok = sum(len(c.new_ids) for grp in groups for c in grp)
    log(f"[calib] done in {dt:.1f}s ({ntok} new tok, {ntok/dt:.0f} tok/s)")

    # Grade and assemble per-problem records.
    records = []
    for pi, p in enumerate(sample):
        rolls = []
        for c in groups[pi]:
            ok = grade(c.text, p["gold"], args.dataset)
            rolls.append({"text": c.text, "n_tokens": len(c.new_ids),
                          "boxed": extract_last_boxed(c.text), "correct": ok})
        n_ok = sum(r["correct"] for r in rolls)
        records.append({**{k: p[k] for k in
                           ("uid", "level", "type", "dataset", "problem", "gold")},
                        "n_rollouts": len(rolls), "n_correct": n_ok,
                        "solve_rate": n_ok / len(rolls), "rollouts": rolls})

    in_band = [r for r in records if 0.25 <= r["solve_rate"] <= 0.75]
    out = {"config": vars(args), "n_problems": len(records),
           "n_in_band": len(in_band), "records": records}
    with open(args.out, "w") as f:
        json.dump(out, f)
    log(f"[calib] wrote {args.out}")

    # ---- summary -------------------------------------------------------------
    log("\n=== Solve-rate distribution (fraction of K correct) ===")
    hist = Counter(r["n_correct"] for r in records)
    K = args.rollouts
    for c in range(K + 1):
        bar = "#" * hist.get(c, 0)
        tag = " <- in-band" if 0.25 <= c / K <= 0.75 else ""
        log(f"  {c}/{K}: {hist.get(c,0):3d} {bar}{tag}")
    log(f"\n=== In-band (25-75%): {len(in_band)} / {len(records)} problems ===")
    by_lvl = defaultdict(lambda: [0, 0])
    for r in records:
        by_lvl[r["level"]][0] += 1
        by_lvl[r["level"]][1] += int(0.25 <= r["solve_rate"] <= 0.75)
    for lvl in sorted(by_lvl, key=lambda x: (x is None, x)):
        tot, ib = by_lvl[lvl]
        log(f"  level {lvl}: {ib}/{tot} in-band")
    log(f"\nTARGET >= 20 in-band. {'OK' if len(in_band) >= 20 else 'THIN — consider --levels 1 2 3 or --dataset gsm8k'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
