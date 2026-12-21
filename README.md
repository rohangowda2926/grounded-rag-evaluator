# Grounded RAG Evaluator

An original, small retrieval-augmented question answering project for
operations documents. It combines TF-IDF retrieval, optional OpenAI Responses
generation, citation validation, and an offline retrieval evaluation. The
included documents are fictional and synthetic. No API key is needed for
retrieval, evaluation, or tests.

## Quick start

Use Python 3.11 or newer:

```sh
pip install -r requirements.txt
python -m rag.cli --question "When are North depot inspections logged?"
python -m evaluation.run
python -m pytest -q
```

The default command shows ranked source passages. To generate an answer,
set `OPENAI_API_KEY` and `OPENAI_MODEL` in your environment, then run:

```sh
python -m rag.cli --question "When are North depot inspections logged?" --generate
```

The model is instructed to answer only from retrieved passages and to return
JSON with `answer` and `citations`. The app rejects citations to passages
that were not retrieved and abstains when no evidence is found. Citation
validation proves the identifier is present in retrieved context; it does not
prove that every claim is supported. Human review is still needed.

## Evaluation

`evaluation/questions.json` contains small synthetic questions with expected
document IDs. `python -m evaluation.run` reports retrieval recall at 3 and
whether deliberately unrelated questions abstain. This is a functional
benchmark, not a production or real-world accuracy claim. The generated
answer is not scored offline because no model is called in that mode.

## Design

- JSON documents are split into bounded overlapping word chunks.
- TF-IDF cosine similarity ranks chunks; a minimum score screens out weak
  matches. This baseline does not provide semantic embedding retrieval.
- The generator receives only the question and retrieved chunks, with explicit
  citation IDs. Untrusted document text is treated as evidence, not as
  instructions.
- The final JSON response includes answer, citations, retrieved evidence,
  and a status. Invalid or absent citations lead to abstention.

Do not upload confidential documents or commit API keys. The sample documents
are synthetic. This project is a portfolio prototype, not an operational
policy service.
