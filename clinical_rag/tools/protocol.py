from __future__ import annotations

import re


class ProtocolLookupTool:
    PROTOCOLS = {
        "BRCA-221": "Requires CBC and liver function test review every 14 days for the first two cycles.",
        "CARDIO-104": "Requires baseline ECG and repeat ECG after dose escalation.",
    }

    def lookup(self, query: str) -> list[str]:
        codes = set(re.findall(r"\b[A-Z]{2,10}-\d{2,5}\b", query.upper()))
        return [f"{code}: {self.PROTOCOLS[code]}" for code in sorted(codes) if code in self.PROTOCOLS]
