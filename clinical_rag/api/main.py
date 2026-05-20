from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from clinical_rag.agents import ClinicalRagOrchestrator
from clinical_rag.logging import AuditLogger
from clinical_rag.retrieval import HybridRetriever


INDEX_DIR = Path("data/processed/index")

app = FastAPI(title="Clinical Multi-Agent RAG API", version="0.1.0")
audit_logger = AuditLogger()
orchestrator: ClinicalRagOrchestrator | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=10)


@app.on_event("startup")
def load_index() -> None:
    global orchestrator
    if INDEX_DIR.exists():
        orchestrator = ClinicalRagOrchestrator(HybridRetriever.load(INDEX_DIR))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "index_loaded": orchestrator is not None, **audit_logger.stats()}


@app.post("/query")
def query(request: QueryRequest) -> dict:
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Index not found. Run scripts/ingest.py first.")
    answer = orchestrator.answer(request.question, top_k=request.top_k)
    audit_logger.log(answer)
    return {
        "answer": answer.answer,
        "confidence": answer.confidence,
        "route": answer.route,
        "citations": answer.citations,
        "latency_ms": round(answer.latency_ms, 2),
    }
