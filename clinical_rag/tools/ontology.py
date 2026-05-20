from __future__ import annotations


class OntologyTool:
    TERMS = {
        "olaparib": "PARP inhibitor used in selected BRCA-mutated cancers",
        "neutropenia": "low neutrophil count; monitor complete blood count trends",
        "qtc": "corrected QT interval; review electrocardiogram and interacting drugs",
        "brca": "gene family associated with homologous recombination repair",
    }

    def lookup(self, query: str) -> list[str]:
        lower = query.lower()
        return [f"{term}: {definition}" for term, definition in self.TERMS.items() if term in lower]
