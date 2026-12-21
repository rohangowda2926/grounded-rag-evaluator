"""Local API for retrieval and optionally protected model generation."""

import hmac
import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rag.answer import answer
from rag.cli import DEFAULT_DOCS, openai_generator
from rag.core import Retriever, load_corpus

app = FastAPI(title="Grounded RAG Evaluator", version="0.2.0")
corpus_path = os.environ.get("RAG_DOCS_PATH", str(DEFAULT_DOCS))
retriever = Retriever(load_corpus(corpus_path))


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


def authorize(token: str) -> None:
    secret = os.environ.get("SERVICE_API_KEY", "")
    if secret and not hmac.compare_digest(token.encode(), secret.encode()):
        raise HTTPException(401, "Valid X-API-Key required")


@app.get("/health")
def health():
    return {"status": "ok", "passages": len(retriever.passages)}


@app.post("/retrieve")
def retrieve(query: Query, x_api_key: str = Header(default="")):
    authorize(x_api_key)
    return {"question": query.question, "matches": [
        {"citation_id": p.citation_id, "document_id": p.document_id,
         "title": p.title, "text": p.text, "score": round(p.score, 4)}
        for p in retriever.search(query.question, top_k=query.top_k)
    ]}


@app.post("/answer")
async def generate_answer(query: Query, x_api_key: str = Header(default="")):
    if not os.environ.get("SERVICE_API_KEY"):
        raise HTTPException(503, "Configure SERVICE_API_KEY before enabling generation")
    authorize(x_api_key)
    if not os.environ.get("OPENAI_API_KEY") or not os.environ.get("OPENAI_MODEL"):
        raise HTTPException(503, "Configure OPENAI_API_KEY and OPENAI_MODEL")
    try:
        return await run_in_threadpool(answer, retriever, query.question,
                                       openai_generator, query.top_k)
    except Exception:
        # Keep provider errors and credentials out of HTTP responses.
        raise HTTPException(502, "Generation provider failed") from None
