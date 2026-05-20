from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clinical_rag.agents import ClinicalRagOrchestrator
from clinical_rag.evaluation import evaluate
from clinical_rag.retrieval import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate clinical RAG retrieval and answer quality.")
    parser.add_argument("--dataset", default="data/evaluation_set.json")
    parser.add_argument("--index", default="data/processed/index")
    args = parser.parse_args()

    examples = json.loads(open(args.dataset, encoding="utf-8").read())
    orchestrator = ClinicalRagOrchestrator(HybridRetriever.load(args.index))
    print(json.dumps(evaluate(orchestrator, examples), indent=2))


if __name__ == "__main__":
    main()
