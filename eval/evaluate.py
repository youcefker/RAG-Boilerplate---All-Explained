"""Measure retrieval quality on a small "golden set" of questions with known answers.

For each question we know which chunk is relevant (right source + a phrase it must contain).
Metrics:
- Recall@k : share of questions whose relevant chunk appears in the top k results.
- MRR      : Mean Reciprocal Rank. 1/rank of the first relevant chunk (0 if absent), averaged.
             MRR rewards putting the right chunk FIRST, which matters because the LLM
             pays most attention to the first sources.

Always evaluate retrieval separately from generation: if the right chunk is not retrieved,
no prompt engineering can fix the answer.

Usage:  python -m eval.evaluate            (compares vector, keyword and hybrid)
        python -m eval.evaluate --k 3 --verbose
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rag.retrieve import STRATEGIES

GOLDEN = Path(__file__).with_name("golden.jsonl")


def is_relevant(hit, item) -> bool:
    return hit.source == item["source"] and item["must_contain"].lower() in hit.content.lower()


def evaluate(strategy: str, k: int, verbose: bool = False) -> dict:
    items = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    hits_at_k, rr, t0 = 0, 0.0, time.time()
    for item in items:
        results = STRATEGIES[strategy](item["question"], k=k)
        rank = next((i for i, h in enumerate(results, start=1) if is_relevant(h, item)), None)
        if rank:
            hits_at_k += 1
            rr += 1 / rank
        if verbose:
            print(f"  [{strategy:7}] {'rank ' + str(rank) if rank else 'MISS  '} | {item['question']}")
    n = len(items)
    return {"strategy": strategy, f"recall@{k}": hits_at_k / n, "mrr": rr / n,
            "ms_per_query": 1000 * (time.time() - t0) / n}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    print(f"{'strategy':10} {'recall@' + str(a.k):>10} {'MRR':>8} {'ms/query':>10}")
    for name in STRATEGIES:
        r = evaluate(name, a.k, a.verbose)
        print(f"{name:10} {r[f'recall@{a.k}']:>10.2f} {r['mrr']:>8.2f} {r['ms_per_query']:>10.1f}")
