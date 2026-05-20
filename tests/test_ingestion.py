from clinical_rag.ingestion import chunk_document, load_documents


def test_loads_and_chunks_sample_documents():
    documents = load_documents("data/raw")
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, max_words=60)]

    assert documents
    assert chunks
    assert any(chunk.section == "Monitoring" for chunk in chunks)
