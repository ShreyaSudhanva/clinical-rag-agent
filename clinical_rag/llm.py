from __future__ import annotations

from clinical_rag.models import RetrievalResult


class GroundedAnswerComposer:
    """Deterministic answer composer for local demos and tests.

    Swap this class with a managed LLM provider in production. The interface
    intentionally receives only retrieved context to keep answers auditable.
    """

    def compose(self, question: str, results: list[RetrievalResult], tool_notes: list[str]) -> str:
        if not results:
            return "I could not find enough grounded evidence in the indexed knowledge base."

        evidence = results[:3]
        source_summary = " ".join(_first_sentence(result.chunk.text) for result in evidence)
        notes = f" Additional structured context: {' '.join(tool_notes)}" if tool_notes else ""
        return (
            f"Based on the indexed clinical knowledge base, {source_summary}{notes} "
            "Verify against the cited source sections before using this in a clinical workflow."
        )


def _first_sentence(text: str) -> str:
    sentence = text.split(".")[0].strip()
    return sentence + "." if sentence else text[:220]
