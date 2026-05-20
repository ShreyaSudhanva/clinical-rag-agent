from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from clinical_rag.ingestion.normalization import tokenize
from clinical_rag.models import Chunk, RetrievalResult


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], dense_weight: float = 0.58) -> None:
        if not chunks:
            raise ValueError("HybridRetriever requires at least one chunk")
        self.chunks = chunks
        self.dense_weight = dense_weight
        self.sparse_weight = 1 - dense_weight
        self._corpus = [f"{chunk.title} {chunk.section} {chunk.text}" for chunk in chunks]
        self._tokenized = [tokenize(text) for text in self._corpus]
        self._doc_freq = _document_frequency(self._tokenized)
        self._avg_doc_len = sum(len(doc) for doc in self._tokenized) / len(self._tokenized)
        self._tfidf_vectors = [_tfidf_vector(tokens, self._doc_freq, len(chunks)) for tokens in self._tokenized]

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        query_tokens = tokenize(query)
        query_vector = _tfidf_vector(query_tokens, self._doc_freq, len(self.chunks))
        dense = [_cosine(query_vector, vector) for vector in self._tfidf_vectors]
        sparse = [
            _bm25_score(query_tokens, doc_tokens, self._doc_freq, len(self.chunks), self._avg_doc_len)
            for doc_tokens in self._tokenized
        ]
        dense_norm = _normalize(dense)
        sparse_norm = _normalize(sparse)
        combined = [
            self.dense_weight * dense_score + self.sparse_weight * sparse_score
            for dense_score, sparse_score in zip(dense_norm, sparse_norm)
        ]
        order = sorted(range(len(combined)), key=lambda i: combined[i], reverse=True)[:top_k]
        return [
            RetrievalResult(
                chunk=self.chunks[i],
                score=combined[i],
                dense_score=dense_norm[i],
                sparse_score=sparse_norm[i],
            )
            for i in order
            if combined[i] > 0
        ]

    def save(self, output_dir: str | Path) -> None:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": c.title,
                "section": c.section,
                "text": c.text,
                "metadata": c.metadata,
            }
            for c in self.chunks
        ]
        (root / "chunks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str | Path) -> "HybridRetriever":
        data = json.loads((Path(index_dir) / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in data]
        return cls(chunks)


def build_retriever(chunks: list[Chunk]) -> HybridRetriever:
    return HybridRetriever(chunks)


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return values
    lower = min(values)
    upper = max(values)
    if upper == lower:
        return [0.0 for _ in values]
    return [(value - lower) / (upper - lower) for value in values]


def _document_frequency(tokenized_documents: list[list[str]]) -> dict[str, int]:
    frequencies: dict[str, int] = {}
    for tokens in tokenized_documents:
        for token in set(tokens):
            frequencies[token] = frequencies.get(token, 0) + 1
    return frequencies


def _tfidf_vector(tokens: list[str], doc_freq: dict[str, int], document_count: int) -> dict[str, float]:
    counts = Counter(tokens)
    vector: dict[str, float] = {}
    for token, count in counts.items():
        idf = math.log((document_count + 1) / (doc_freq.get(token, 0) + 1)) + 1
        vector[token] = (count / max(1, len(tokens))) * idf
    return vector


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _bm25_score(
    query_tokens: list[str],
    document_tokens: list[str],
    doc_freq: dict[str, int],
    document_count: int,
    avg_doc_len: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    counts = Counter(document_tokens)
    score = 0.0
    doc_len = len(document_tokens)
    for token in query_tokens:
        if token not in counts:
            continue
        df = doc_freq.get(token, 0)
        idf = math.log(1 + (document_count - df + 0.5) / (df + 0.5))
        tf = counts[token]
        denominator = tf + k1 * (1 - b + b * doc_len / max(avg_doc_len, 1))
        score += idf * (tf * (k1 + 1)) / denominator
    return score
