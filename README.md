# Clinical Multi-Agent RAG System

A production-oriented reference implementation for a fully auditable clinical retrieval-augmented generation system. It ingests unstructured clinical documents, chunks them with section awareness, combines dense vector retrieval with BM25 keyword matching, routes questions through a small agent graph, and logs every answer with source lineage.

This repository uses synthetic sample documents only. It is designed as a portfolio-safe implementation of the architecture, not as a medical device or clinical decision support system.

## Highlights

- Structure-aware document ingestion for `.txt`, `.md`, `.pdf`, and `.docx`
- Domain-aware text normalization for common clinical abbreviations
- Hybrid retrieval using BM25 plus vector search
- Agentic query orchestration for document retrieval, protocol lookup, and ontology expansion
- FastAPI inference service with cited answers and confidence scores
- SQLite audit logging locally, with a BigQuery-compatible sink abstraction
- Evaluation harness for retrieval recall, answer accuracy, and citation correctness
- Lightweight monitoring endpoint for latency, confidence, and error health

## Architecture

```text
Documents -> Parser -> Section-aware chunks -> Hybrid index
                                             |
Question -> Query router -> Retrieval agent -> Answer composer -> Audit log
                     |          |                  |
                     |          +-> Ontology tool  +-> Citations
                     +-> Protocol tool
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/ingest.py --input data/raw --output data/processed/index
uvicorn clinical_rag.api.main:app --reload
```

Then ask a question:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What monitoring is required for Trial BRCA-221?"}'
```

## Evaluation

```bash
python scripts/evaluate.py --dataset data/evaluation_set.json --index data/processed/index
```

## Operational Notes

- Every query writes an audit record containing the question, selected route, retrieved chunk IDs, citations, confidence, latency, and generated answer.
- Confidence is derived from normalized retrieval strength and citation coverage.
- The API returns source IDs rather than raw protected health information. Use synthetic or de-identified data only.
- Replace `clinical_rag/llm.py` with your managed LLM provider in production.

## Repository Layout

```text
clinical_rag/
  agents/        Query routing and orchestration
  api/           FastAPI application
  evaluation/    Offline evaluation metrics
  ingestion/     Parsers, cleaning, chunking
  logging/       Audit sink implementations
  retrieval/     BM25/vector hybrid retrieval
  tools/         Protocol and ontology tools
data/
  raw/           Synthetic source documents
  evaluation_set.json
scripts/
  ingest.py
  evaluate.py
tests/
```

## Safety

This project is for engineering demonstration and education. It should not be used to diagnose, treat, or manage patients without formal validation, governance, and clinician review.
