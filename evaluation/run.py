"""Offline retrieval recall and no-evidence abstention on synthetic cases."""

import json
from pathlib import Path

from rag.core import Retriever, load_documents

ROOT = Path(__file__).resolve().parents[1]


def evaluate() -> dict:
    retriever = Retriever(load_documents(ROOT / "data" / "sample_docs.json"))
    cases = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        passages = retriever.search(case["question"], top_k=3)
        expected = case["expected_document_id"]
        passed_case = (any(p.document_id == expected for p in passages)
                       if expected else not passages)
        results.append({"id": case["id"], "expected": expected,
                        "retrieved": [p.document_id for p in passages],
                        "passed": passed_case})
    return {"passed": sum(r["passed"] for r in results),
            "total": len(results), "cases": results}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
