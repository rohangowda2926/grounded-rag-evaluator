"""Command-line retrieval and optional LLM answer generation."""

import argparse
import json
import os
from pathlib import Path

from rag.answer import answer
from rag.core import Retriever, load_documents

DEFAULT_DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs.json"


def openai_generator(prompt: str) -> str:
    from openai import OpenAI

    model = os.environ.get("OPENAI_MODEL")
    if not os.environ.get("OPENAI_API_KEY") or not model:
        raise RuntimeError("Set OPENAI_API_KEY and OPENAI_MODEL before --generate")
    client = OpenAI()
    response = client.responses.create(
        model=model,
        input=prompt,
        max_output_tokens=500,
    )
    return response.output_text


def main():
    parser = argparse.ArgumentParser(description="Grounded RAG demonstration")
    parser.add_argument("--question", required=True)
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--generate", action="store_true", help="Call the configured OpenAI model")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    retriever = Retriever(load_documents(args.documents))
    if args.generate:
        output = answer(retriever, args.question, openai_generator, top_k=args.top_k)
    else:
        matches = retriever.search(args.question, top_k=args.top_k)
        output = {"question": args.question, "retrieved": [
            {"citation_id": p.citation_id, "document_id": p.document_id,
             "title": p.title, "text": p.text, "score": round(p.score, 4)}
            for p in matches]}
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
