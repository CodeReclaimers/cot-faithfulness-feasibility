"""Phase 0.5 step 4 — taxonomy auto-labeling (PRELIM-PLAN.md §6.1.4).

Labels every scored sentence in importance.jsonl into one of the 8 categories (§0.4)
with a local instruct model, reconstructing each sentence's context from its trace.
Also exports a random subsample to outputs/label_audit.tsv for the hand-audit.

Usage:
  python scripts/p05_label.py --importance outputs/importance.jsonl \
      --calib outputs/calib_gsm8k.json --out outputs/labels.jsonl --audit-n 40
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

sys.path.insert(0, ".")
from cotrep.labeling import CATEGORIES, TaxonomyLabeler  # noqa: E402
from cotrep.segmentation import dollar_for_dataset  # noqa: E402
from cotrep.traces import context_for_sentence, select_traces  # noqa: E402


def log(m): print(m, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance", default="outputs/importance.jsonl")
    ap.add_argument("--calib", default="outputs/calib_gsm8k.json")
    ap.add_argument("--traces-per-problem", type=int, default=3)
    ap.add_argument("--out", default="outputs/labels.jsonl")
    ap.add_argument("--audit-n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.importance)]
    calib = {r["uid"]: r for r in json.load(open(args.calib))["records"]}
    log(f"[label] {len(rows)} scored sentences to label")

    # Reconstruct context per sentence from its trace (deterministic selection).
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    trace_cache: dict = {}
    items = []
    for r in rows:
        rec = calib[r["uid"]]
        key = r["uid"]
        if key not in trace_cache:
            trace_cache[key] = select_traces(rec, args.traces_per_problem)
        traces = trace_cache[key]
        text = traces[r["trace_idx"]]["text"]
        ctx = context_for_sentence(text, r["sent_index"],
                                   dollar=dollar_for_dataset(rec["dataset"]))
        items.append({"problem": rec["problem"], "context": ctx,
                      "target": r["orig_sentence"]})

    labeler = TaxonomyLabeler()
    log("[label] labeling...")
    labels = labeler.label_batch(items)

    with open(args.out, "w") as f:
        for r, lab in zip(rows, labels):
            f.write(json.dumps({
                "uid": r["uid"], "trace_idx": r["trace_idx"],
                "sent_index": r["sent_index"], "orig_sentence": r["orig_sentence"],
                "category_index": lab["category_index"], "category": lab["category"],
                "raw": lab["raw"]}) + "\n")
    log(f"[label] wrote {args.out}")

    dist = Counter(lab["category"] for lab in labels)
    log("\n=== Category distribution ===")
    for c in CATEGORIES:
        log(f"  {c:24s}: {dist.get(c,0)}")
    log(f"  {'(unparsed)':24s}: {dist.get(None,0)}")

    # Hand-audit export
    rng = random.Random(args.seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    def clean(s):  # strip internal newlines/tabs so each audit row stays one line
        return " ".join(str(s).split())
    audit_path = args.out.rsplit(".", 1)[0] + "_audit.tsv"   # derive; don't clobber
    with open(audit_path, "w") as f:
        f.write("uid\tcategory\tsentence\tcontext_last\n")
        for i in idx[:args.audit_n]:
            ctx = items[i]["context"][-1] if items[i]["context"] else ""
            f.write(f"{clean(rows[i]['uid'])}\t{clean(labels[i]['category'])}\t"
                    f"{clean(rows[i]['orig_sentence'])}\t{clean(ctx)}\n")
    log(f"[label] wrote {audit_path} ({args.audit_n} rows for hand-audit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
