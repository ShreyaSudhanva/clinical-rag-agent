from __future__ import annotations

import hashlib
from pathlib import Path

from clinical_rag.ingestion.normalization import normalize_clinical_text
from clinical_rag.models import Document


def load_documents(input_dir: str | Path) -> list[Document]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_dir() or path.name.startswith("."):
            continue
        text = _read_file(path)
        if not text.strip():
            continue
        normalized = normalize_clinical_text(text)
        doc_id = hashlib.sha1(str(path.relative_to(root)).encode()).hexdigest()[:12]
        documents.append(
            Document(
                doc_id=doc_id,
                title=path.stem.replace("_", " ").title(),
                text=normalized,
                metadata={"source_path": str(path), "file_type": path.suffix.lower()},
            )
        )
    return documents


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    return ""
