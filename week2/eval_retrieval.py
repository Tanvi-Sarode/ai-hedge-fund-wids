"""Week 2, step 4: measure retrieval instead of trusting vibes.

You write ~10 questions about the report, and for each one the page number(s)
where the answer actually is. This script checks how often each retriever
finds a correct page in its top k results.

Usage:
    cp week2/eval_template.json data/TCS/eval.json     (then edit it)
    python week2/eval_retrieval.py TCS
    python week2/eval_retrieval.py TCS --kinds bm25 dense hybrid --k 5

Metrics:
  hit@k : % of questions where at least one correct page is in the top k
  MRR   : average of 1/rank of the first correct page (1.0 = always first)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from ingest import DATA_DIR  # noqa: E402
from retriever import get_retriever  # noqa: E402


def load_eval(ticker: str) -> list[dict]:
    path = DATA_DIR / ticker.upper() / "eval.json"
    if not path.exists():
        sys.exit(f"No eval file at {path}. Copy week2/eval_template.json there and fill in your questions.")
    items = json.loads(path.read_text(encoding="utf-8"))
    items = [q for q in items if not q["question"].startswith("EXAMPLE")]
    if not items:
        sys.exit("Your eval.json still only has the EXAMPLE rows. Write your own questions.")
    for q in items:
        if not q.get("pages"):
            sys.exit(f"Question has no pages: {q['question']}")
    return items


def evaluate(retriever, items: list[dict], k: int) -> dict:
    hits, rr, misses = 0, 0.0, []
    for q in items:
        pages = [r["page"] for r in retriever.search(q["question"], k=k)]
        gold = set(q["pages"])
        rank = next((i + 1 for i, p in enumerate(pages) if p in gold), None)
        if rank:
            hits += 1
            rr += 1 / rank
        else:
            misses.append({"question": q["question"], "wanted": sorted(gold), "got": pages})
    n = len(items)
    return {"hit@k": round(100 * hits / n, 1), "MRR": round(rr / n, 3), "misses": misses}


if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from common.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--kinds", nargs="+", default=["bm25", "dense"])
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    items = load_eval(args.ticker)
    print(f"{len(items)} questions, k={args.k}\n")
    for kind in args.kinds:
        try:
            res = evaluate(get_retriever(args.ticker, kind), items, args.k)
        except NotImplementedError as e:
            print(f"{kind:7s} -> skipped ({e})")
            continue
        print(f"{kind:7s} -> hit@{args.k}: {res['hit@k']}%   MRR: {res['MRR']}")
        for m in res["misses"]:
            print(f"          missed: {m['question'][:60]!r} wanted {m['wanted']} got {m['got']}")
