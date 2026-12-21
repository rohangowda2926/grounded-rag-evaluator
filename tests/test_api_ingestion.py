import json

from fastapi.testclient import TestClient
import pytest

from rag import api
from rag.core import Retriever, load_corpus
from rag.ingest import load_text_folder


def test_markdown_folder_ingestion(tmp_path):
    (tmp_path / "north.md").write_text("# Depot notice\nNorth depot logs inspections at dawn.", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "north.txt").write_text("South depot checks batteries on Tuesday.", encoding="utf-8")
    docs = load_text_folder(tmp_path)
    assert len(docs) == 2
    assert len({doc["id"] for doc in docs}) == 2
    assert any(doc["title"] == "Depot notice" for doc in docs)
    assert Retriever(load_corpus(tmp_path)).search("South depot batteries")


def test_empty_and_oversized_folder_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_text_folder(tmp_path)
    (tmp_path / "large.md").write_text("x" * 1_000_001, encoding="utf-8")
    with pytest.raises(ValueError):
        load_text_folder(tmp_path)


def test_api_retrieve_and_generation_controls(monkeypatch):
    client = TestClient(api.app)
    monkeypatch.delenv("SERVICE_API_KEY", raising=False)
    assert client.get("/health").json()["passages"] > 0
    response = client.post("/retrieve", json={"question": "North depot inspections"})
    assert response.status_code == 200
    assert response.json()["matches"][0]["document_id"] == "north_inspection"
    assert client.post("/answer", json={"question": "North depot inspections"}).status_code == 503
    assert client.post("/retrieve", json={"question": ""}).status_code == 422

    monkeypatch.setenv("SERVICE_API_KEY", "local-test-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    assert client.post("/retrieve", json={"question": "North depot"}).status_code == 401
    assert client.post("/answer", json={"question": "North depot"}).status_code == 401
    monkeypatch.setattr(api, "openai_generator", lambda _: json.dumps({
        "answer": "Before 07:00 in the Shift Ledger.",
        "citations": ["north_inspection#1"],
        "evidence_quotes": [{"citation_id": "north_inspection#1",
                             "quote": "logged in the Shift Ledger before 07:00"}],
    }))
    result = client.post("/answer", json={"question": "North depot inspections"},
                         headers={"X-API-Key": "local-test-secret"})
    assert result.status_code == 200
    assert result.json()["status"] == "answered"
    assert result.json()["citations"] == ["north_inspection#1"]
    assert result.json()["evidence_quotes"][0]["citation_id"] == "north_inspection#1"


def test_api_rejects_unverified_model_citation(monkeypatch):
    client = TestClient(api.app)
    monkeypatch.setenv("SERVICE_API_KEY", "secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(api, "openai_generator", lambda _: json.dumps({
        "answer": "Invented", "citations": ["fake#1"],
    }))
    result = client.post("/answer", json={"question": "North depot inspections"},
                         headers={"X-API-Key": "secret"})
    assert result.status_code == 200
    assert result.json()["status"] == "abstained"
