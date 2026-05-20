from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clinical_rag.ingestion import chunk_document, load_documents
from clinical_rag.retrieval import build_retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the clinical RAG retrieval index.")
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/processed/index")
    args = parser.parse_args()

    documents = load_documents(args.input)
    chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
    retriever = build_retriever(chunks)
    retriever.save(args.output)
    print(f"Indexed {len(chunks)} chunks from {len(documents)} documents into {args.output}")


if __name__ == "__main__":
    main()
