from __future__ import annotations

import time

from clinical_rag.llm import GroundedAnswerComposer
from clinical_rag.models import Answer
from clinical_rag.retrieval import HybridRetriever
from clinical_rag.tools import OntologyTool, ProtocolLookupTool


class ClinicalRagOrchestrator:
    def __init__(
        self,
        retriever: HybridRetriever,
        composer: GroundedAnswerComposer | None = None,
        ontology_tool: OntologyTool | None = None,
        protocol_tool: ProtocolLookupTool | None = None,
    ) -> None:
        self.retriever = retriever
        self.composer = composer or GroundedAnswerComposer()
        self.ontology_tool = ontology_tool or OntologyTool()
        self.protocol_tool = protocol_tool or ProtocolLookupTool()

    def answer(self, question: str, top_k: int = 5) -> Answer:
        start = time.perf_counter()
        route = self._route(question)
        tool_notes: list[str] = []
        if route in {"protocol", "combined"}:
            tool_notes.extend(self.protocol_tool.lookup(question))
        if route in {"ontology", "combined"}:
            tool_notes.extend(self.ontology_tool.lookup(question))

        results = self.retriever.search(question, top_k=top_k)
        answer_text = self.composer.compose(question, results, tool_notes)
        confidence = _confidence(results, bool(tool_notes))
        latency_ms = (time.perf_counter() - start) * 1000
        citations = [
            {
                "chunk_id": result.chunk.chunk_id,
                "doc_id": result.chunk.doc_id,
                "title": result.chunk.title,
                "section": result.chunk.section,
                "score": round(result.score, 4),
            }
            for result in results
        ]
        return Answer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            route=route,
            citations=citations,
            retrieved_chunk_ids=[r.chunk.chunk_id for r in results],
            latency_ms=latency_ms,
        )

    def _route(self, question: str) -> str:
        lower = question.lower()
        has_protocol = any(token in lower for token in ["protocol", "trial", "study"]) or "-" in question
        has_ontology = any(token in lower for token in ["drug", "gene", "brca", "qtc", "neutropenia", "olaparib"])
        if has_protocol and has_ontology:
            return "combined"
        if has_protocol:
            return "protocol"
        if has_ontology:
            return "ontology"
        return "retrieval"


def _confidence(results: list, has_tool_context: bool) -> float:
    if not results:
        return 0.0
    retrieval_strength = sum(r.score for r in results[:3]) / min(len(results), 3)
    citation_bonus = 0.08 if len(results) >= 2 else 0.0
    tool_bonus = 0.05 if has_tool_context else 0.0
    return round(min(0.98, retrieval_strength + citation_bonus + tool_bonus), 3)
