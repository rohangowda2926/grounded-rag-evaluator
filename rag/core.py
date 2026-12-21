"""Deterministic chunking and lexical retrieval for a small document collection."""

from dataclasses import dataclass
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class Passage:
    citation_id: str
    document_id: str
    title: str
    text: str
    score: float = 0.0


def load_documents(path: str | Path) -> list[dict]:
    documents = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents:
        raise ValueError("Document file must be a nonempty JSON list")
    ids = set()
    for doc in documents:
        if not isinstance(doc, dict) or not all(
            isinstance(doc.get(key), str) and doc[key].strip()
            for key in ("id", "title", "text")
        ):
            raise ValueError("Each document needs nonempty id, title and text")
        if doc["id"] in ids or "#" in doc["id"]:
            raise ValueError("Document IDs must be unique and cannot contain #")
        ids.add(doc["id"])
    return documents


def load_corpus(path: str | Path) -> list[dict]:
    """Accept the sample JSON format or a bounded local text folder."""
    selected = Path(path)
    if selected.is_dir():
        from rag.ingest import load_text_folder
        return load_text_folder(selected)
    if selected.suffix.lower() == ".json":
        return load_documents(selected)
    raise ValueError("Corpus must be a JSON document list or Markdown/text folder")


def chunk_documents(documents: list[dict], size: int = 100, overlap: int = 20) -> list[Passage]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than positive chunk size")
    chunks = []
    for doc in documents:
        words = doc["text"].split()
        for number, start in enumerate(range(0, len(words), size - overlap), 1):
            segment = words[start:start + size]
            if not segment:
                break
            chunks.append(Passage(f"{doc['id']}#{number}", doc["id"],
                                  doc["title"], " ".join(segment)))
            if start + size >= len(words):
                break
    return chunks


class Retriever:
    def __init__(self, documents: list[dict], size: int = 100, overlap: int = 20):
        self.passages = chunk_documents(documents, size, overlap)
        if not self.passages:
            raise ValueError("Documents contain no text")
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [f"{p.title} {p.text}" for p in self.passages]
        )

    def search(self, question: str, top_k: int = 3, min_score: float = 0.08) -> list[Passage]:
        if not question.strip() or not 1 <= top_k <= 20 or not 0 <= min_score <= 1:
            raise ValueError("Question, top_k or min_score is invalid")
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix)[0]
        ranked = sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))
        return [Passage(p.citation_id, p.document_id, p.title, p.text, float(score))
                for i, score in ranked[:top_k] if score >= min_score
                for p in [self.passages[i]]]
