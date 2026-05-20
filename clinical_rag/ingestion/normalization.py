from __future__ import annotations

import re


ABBREVIATIONS = {
    "AE": "adverse event",
    "ALT": "alanine aminotransferase",
    "AST": "aspartate aminotransferase",
    "CBC": "complete blood count",
    "CrCl": "creatinine clearance",
    "ECG": "electrocardiogram",
    "ECOG": "Eastern Cooperative Oncology Group",
    "LFT": "liver function test",
    "SAE": "serious adverse event",
}


def normalize_clinical_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    for abbr, expansion in ABBREVIATIONS.items():
        text = re.sub(rf"\b{re.escape(abbr)}\b", f"{abbr} ({expansion})", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-_/]*", text.lower())
