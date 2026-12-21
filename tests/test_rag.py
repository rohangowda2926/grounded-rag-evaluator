import json
from pathlib import Path

import pytest

from evaluation.run import evaluate
from rag.answer import answer
from rag.core import Retriever, chunk_documents, load_documents

DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs.json"


def test_retrieval_benchmark():
    result = evaluate()
    assert result["total"] == 8
    assert result["passed"] == result["total"], result["cases"]
    assert result["recall_at_1"] == 1.0
    assert result["mrr_at_3"] == 1.0
    assert result["no_evidence_abstention_rate"] == 1.0


def test_chunk_overlap_and_deterministic_ids():
    documents = [{"id": "d", "title": "Sample", "text": "a b c d e f g h"}]
    passages = chunk_documents(documents, size=5, overlap=2)
    assert [p.citation_id for p in passages] == ["d#1", "d#2"]
    assert passages[0].text == "a b c d e"
    assert passages[1].text == "d e f g h"


def test_citation_validation_and_no_evidence():
    retriever = Retriever(load_documents(DOCS))
    question = "When are North depot vehicle inspections logged?"
    def valid(prompt):
        assert "North depot" in prompt
        return json.dumps({"answer": "Before 07:00 in the Shift Ledger.",
                           "citations": ["north_inspection#1"],
                           "evidence_quotes": [{"citation_id": "north_inspection#1",
                               "quote": "logged in the Shift Ledger before 07:00"}]})
    result = answer(retriever, question, valid)
    assert result["status"] == "answered"
    assert result["evidence"][0]["document_id"] == "north_inspection"
    assert result["evidence_quotes"][0]["quote"] == "logged in the Shift Ledger before 07:00"
    bad = answer(retriever, question, lambda _: json.dumps({
        "answer": "A made-up fact", "citations": ["invented#1"]}))
    assert bad["status"] == "abstained"
    false_quote = answer(retriever, question, lambda _: json.dumps({
        "answer": "A made-up fact", "citations": ["north_inspection#1"],
        "evidence_quotes": [{"citation_id": "north_inspection#1",
                             "quote": "The depot closes at 18:00"}]}))
    assert false_quote["status"] == "abstained"
    missing_quote = answer(retriever, question, lambda _: json.dumps({
        "answer": "Before 07:00", "citations": ["north_inspection#1"]}))
    assert missing_quote["status"] == "abstained"
    assert answer(retriever, question, lambda _: "not JSON")["status"] == "abstained"
    unrelated = answer(retriever, "What is the chief executive salary?",
                       lambda _: pytest.fail("Generator should not be called"))
    assert unrelated["status"] == "abstained"


def test_document_validation_and_question_boundaries(tmp_path):
    path = tmp_path / "docs.json"
    path.write_text(json.dumps([{"id": "x", "title": "A", "text": "one"},
                                {"id": "x", "title": "B", "text": "two"}]))
    with pytest.raises(ValueError):
        load_documents(path)
    retriever = Retriever(load_documents(DOCS))
    with pytest.raises(ValueError):
        retriever.search("")
    with pytest.raises(ValueError):
        answer(retriever, " ", lambda _: "")
