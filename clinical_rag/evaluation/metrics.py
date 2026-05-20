from __future__ import annotations

from clinical_rag.agents import ClinicalRagOrchestrator


def evaluate(orchestrator: ClinicalRagOrchestrator, examples: list[dict]) -> dict[str, float]:
    if not examples:
        return {"retrieval_recall": 0.0, "citation_correctness": 0.0, "answer_accuracy": 0.0}

    retrieval_hits = 0
    citation_hits = 0
    answer_hits = 0
    for example in examples:
        result = orchestrator.answer(example["question"])
        expected_ids = set(example.get("expected_chunk_ids", []))
        expected_terms = [term.lower() for term in example.get("expected_terms", [])]
        retrieved = set(result.retrieved_chunk_ids)
        if not expected_ids or expected_ids & retrieved:
            retrieval_hits += 1
        if result.citations and (not expected_ids or expected_ids & {c["chunk_id"] for c in result.citations}):
            citation_hits += 1
        lower_answer = result.answer.lower()
        if all(term in lower_answer for term in expected_terms):
            answer_hits += 1

    total = len(examples)
    return {
        "retrieval_recall": round(retrieval_hits / total, 3),
        "citation_correctness": round(citation_hits / total, 3),
        "answer_accuracy": round(answer_hits / total, 3),
    }
