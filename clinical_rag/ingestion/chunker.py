from __future__ import annotations

import hashlib
import re

from clinical_rag.models import Chunk, Document


SECTION_PATTERN = re.compile(r"^(#{1,3}\s+)?([A-Z][A-Za-z0-9 /,()\-]{2,80})[:\n]?$")


def chunk_document(document: Document, max_words: int = 180, overlap: int = 35) -> list[Chunk]:
    sections = _split_sections(document.text)
    chunks: list[Chunk] = []
    for section_name, section_text in sections:
        words = section_text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            window = words[start : start + max_words]
            text = " ".join(window)
            chunk_hash = hashlib.sha1(
                f"{document.doc_id}:{section_name}:{start}:{text}".encode()
            ).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=chunk_hash,
                    doc_id=document.doc_id,
                    title=document.title,
                    section=section_name,
                    text=text,
                    metadata=document.metadata,
                )
            )
            if start + max_words >= len(words):
                break
            start += max_words - overlap
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    current = "Overview"
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if _looks_like_heading(line):
            if buffer:
                sections.append((current, "\n".join(buffer).strip()))
            current = line.strip("#: ").strip()
            buffer = []
        else:
            buffer.append(raw_line)
    if buffer:
        sections.append((current, "\n".join(buffer).strip()))
    return sections or [("Overview", text)]


def _looks_like_heading(line: str) -> bool:
    if not line or len(line.split()) > 10:
        return False
    if line.startswith("#"):
        return True
    return bool(SECTION_PATTERN.match(line)) and not line.endswith(".")
