from clinical_rag.agents import ClinicalRagOrchestrator
from clinical_rag.ingestion import chunk_document, load_documents
from clinical_rag.retrieval import build_retriever


def test_orchestrator_returns_cited_answer():
    chunks = [chunk for doc in load_documents("data/raw") for chunk in chunk_document(doc)]
    orchestrator = ClinicalRagOrchestrator(build_retriever(chunks))

    answer = orchestrator.answer("What monitoring is required for BRCA-221?")

    assert answer.citations
    assert answer.confidence > 0
    assert answer.route in {"protocol", "combined"}
