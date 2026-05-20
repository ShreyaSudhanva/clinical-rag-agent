from clinical_rag.ingestion import chunk_document, load_documents
from clinical_rag.retrieval import build_retriever


def test_hybrid_retrieval_finds_protocol_code():
    chunks = [chunk for doc in load_documents("data/raw") for chunk in chunk_document(doc)]
    retriever = build_retriever(chunks)

    results = retriever.search("BRCA-221 CBC monitoring", top_k=3)

    assert results
    assert results[0].chunk.title == "Brca 221 Protocol"
    assert results[0].score > 0
