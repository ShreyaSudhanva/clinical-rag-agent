from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    score: float
    dense_score: float
    sparse_score: float


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    confidence: float
    route: str
    citations: list[dict[str, Any]]
    retrieved_chunk_ids: list[str]
    latency_ms: float
