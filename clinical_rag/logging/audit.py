from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from clinical_rag.models import Answer


class AuditLogger:
    def __init__(self, database_path: str | Path = "audit.db") -> None:
        self.database_path = Path(database_path)
        self._init()

    def log(self, answer: Answer) -> None:
        with sqlite3.connect(self.database_path) as conn:
            conn.execute(
                """
                INSERT INTO audit_events
                (created_at, question, answer, route, confidence, latency_ms, citations, retrieved_chunk_ids)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    answer.question,
                    answer.answer,
                    answer.route,
                    answer.confidence,
                    answer.latency_ms,
                    json.dumps(answer.citations),
                    json.dumps(answer.retrieved_chunk_ids),
                ),
            )

    def stats(self) -> dict[str, float | int]:
        with sqlite3.connect(self.database_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*), AVG(confidence), AVG(latency_ms) FROM audit_events"
            ).fetchone()
        return {
            "query_count": row[0] or 0,
            "average_confidence": round(row[1] or 0, 3),
            "average_latency_ms": round(row[2] or 0, 2),
        }

    def _init(self) -> None:
        with sqlite3.connect(self.database_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    route TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    citations TEXT NOT NULL,
                    retrieved_chunk_ids TEXT NOT NULL
                )
                """
            )
