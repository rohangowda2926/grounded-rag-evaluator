"""Offline retrieval ranking and no-evidence metrics on synthetic cases."""

import json
from pathlib import Path

from rag.core import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def evaluate() -> dict:
    retriever = Retriever(load_corpus(ROOT / "data" / "sample_docs.json"))
    cases = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    results = []
    top1_hits = top3_hits = no_evidence_hits = 0
    reciprocal_sum = 0.0
    answerable = unanswerable = 0
    for case in cases:
        passages = retriever.search(case["question"], top_k=3)
        expected = case["expected_document_id"]
        ranks = [p.document_id for p in passages]
        if expected:
            answerable += 1
            rank = ranks.index(expected) + 1 if expected in ranks else None
            top1_hits += rank == 1
            top3_hits += rank is not None
            reciprocal_sum += 1 / rank if rank else 0
            passed_case = rank is not None
        else:
            unanswerable += 1
            passed_case = not passages
            no_evidence_hits += passed_case
            rank = None
        results.append({"id": case["id"], "expected": expected,
                        "retrieved": ranks, "rank": rank, "passed": passed_case})
    return {
        "passed": sum(r["passed"] for r in results), "total": len(results),
        "answerable": answerable, "unanswerable": unanswerable,
        "recall_at_1": round(top1_hits / answerable, 4) if answerable else None,
        "recall_at_3": round(top3_hits / answerable, 4) if answerable else None,
        "mrr_at_3": round(reciprocal_sum / answerable, 4) if answerable else None,
        "no_evidence_abstention_rate": round(no_evidence_hits / unanswerable, 4)
        if unanswerable else None,
        "cases": results,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
