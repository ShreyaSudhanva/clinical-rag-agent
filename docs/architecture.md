# Architecture

## Ingestion

The ingestion layer loads supported document types, normalizes clinically meaningful abbreviations, and chunks text by detected headings before applying word-window chunking with overlap. This preserves section context better than fixed character slicing.

## Retrieval

The retrieval layer combines BM25 sparse retrieval with TF-IDF cosine similarity. In a production deployment the dense side can be replaced with FAISS plus embedding vectors while preserving the same `HybridRetriever.search()` contract.

## Orchestration

The orchestrator routes each question into one of four paths:

- `retrieval`: document-only question
- `protocol`: protocol or trial-code question
- `ontology`: clinical terminology expansion
- `combined`: protocol and terminology expansion

The final answer is generated only from retrieved evidence plus structured tool notes.

## Auditability

Audit records capture question text, answer text, route, confidence, latency, citation metadata, and retrieved chunk IDs. The default sink is SQLite for local use. The schema maps directly to a BigQuery table for managed production logging.
