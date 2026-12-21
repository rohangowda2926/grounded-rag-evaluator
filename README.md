# Grounded RAG Evaluator

A small, original retrieval-augmented question answering prototype for
operations documents. It has lexical TF-IDF retrieval, optional OpenAI Responses
generation, citation and verbatim evidence quote validation, a local HTTP
API, and an offline evaluation. Included documents and policies are **fictional**. No API key is
needed for retrieval, evaluation, or tests.

## Try it locally

Use Python 3.11 or newer from the repository root:

```sh
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
python -m rag.cli --question "When are North depot inspections logged?"
python -m evaluation.run
python -m pytest -q
```

The default CLI command prints ranked passages. Supply a local folder of
`.md` or `.txt` documents with `--documents path/to/folder`, or a JSON
list in the format of `data/sample_docs.json`. Folder ingestion is bounded
to 100 files, 1 MB per file and 5 MB total; empty files are ignored. IDs are
stable hashes of relative paths. Rebuild the retriever after editing files.

For a generated answer, set `OPENAI_API_KEY` and an available
`OPENAI_MODEL` in your environment, then run:

```sh
python -m rag.cli --question "When are North depot inspections logged?" --generate
```

No API key or model name is committed. A live model run has not been verified
for this repository; the offline tests use a stub generator.

## Local HTTP API

```sh
uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API documentation.
`GET /health` reports the number of indexed passages. `POST /retrieve`
accepts `{"question":"North depot inspections","top_k":3}` and returns
ranked passages with scores. Set `RAG_DOCS_PATH` before startup to use your
local text folder or JSON document list.

`POST /answer` calls the configured model only when `SERVICE_API_KEY`,
`OPENAI_API_KEY` and `OPENAI_MODEL` are set. Send `X-API-Key` with the
service key. When `SERVICE_API_KEY` is set, it also protects `/retrieve`.
Without it, retrieval is accessible locally and generation is disabled.
This API is intended for local use; review authentication and rate limits
before any public deployment.

## Evaluation and limits

`evaluation/questions.json` contains six answerable and two unrelated
synthetic questions. `python -m evaluation.run` reports recall at 1 and 3,
mean reciprocal rank at 3, and no-evidence abstention rate. These values
measure only this small authored set and are **not** real-world accuracy.

The model prompt requests JSON with an answer, cited passage IDs, and one
short verbatim evidence quote per citation. `rag.answer` rejects missing or
invented IDs, missing or fabricated quotes, and abstains when no passage meets
the score threshold. The quote check verifies that a span occurs in the cited
retrieved passage; it does **not** establish that the answer follows from it.
The project does not score generated answer faithfulness, perform semantic
embedding retrieval,
or establish resistance to prompt injection. Do not upload confidential
documents or deploy a private corpus without access controls.

## Main files

- `rag/core.py`: chunking and TF-IDF ranking.
- `rag/ingest.py`: bounded Markdown and text ingestion.
- `rag/answer.py`: prompt assembly and citation checks.
- `rag/cli.py`, `rag/api.py`: local interfaces and optional model call.
- `evaluation/`: authored questions and retrieval metrics.
- `tests/`: behavior checks that need no API key.

## Deploy a public sample API on Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/rohangowda2926/grounded-rag-evaluator)

The `render.yaml` Blueprint creates a free Python web service with `/health` as its
health check. Once the deploy is live, open `/docs` on its Render URL and try
`POST /retrieve` with the fictional sample corpus. Retrieval is public in this
sample configuration. `POST /answer` stays disabled until you configure
`SERVICE_API_KEY`, `OPENAI_API_KEY`, and `OPENAI_MODEL` as Render environment
variables; with a service key configured, `/retrieve` also requires the
`X-API-Key` header. Keep API keys out of Git and avoid confidential documents.

