"""Measure retrieval quality: vector search vs hybrid search.

Usage:  python scripts/evaluate.py
Indexes data/sample_documents into a throw-away ChromaDB folder, then reports
Recall@5, MRR and retrieval latency for each mode. Numbers come only from the run.
A retrieved chunk counts as a hit when it comes from the expected file AND contains
the expected phrase (answer_contains).
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_tmp = tempfile.mkdtemp()
os.environ["KNOWFLOW_DATA_DIR"] = _tmp
os.environ["KNOWFLOW_CHROMA_DIR"] = os.path.join(_tmp, "chroma")

from backend import config, ingest, rag  # noqa: E402  (env vars must be set first)


def main():
    docs = sorted((ROOT / "data" / "sample_documents").glob("*"))
    for i, path in enumerate(docs):
        rag.add_chunks(f"doc{i}", path.name, ingest.build_chunks(path))
    print(f"Indexed {len(docs)} documents, {rag.count()} chunks\n")

    questions = json.loads((ROOT / "data" / "evaluation" / "questions.json").read_text())
    print(f"{'mode':<10}{'Recall@5':>10}{'MRR':>8}{'avg ms':>9}")
    for mode in ("vector", "hybrid"):
        hits, rr, times = 0, 0.0, []
        for q in questions:
            t0 = time.time()
            results = rag.retrieve(q["question"], mode=mode, top_k=config.TOP_K, min_score=0.0)
            times.append((time.time() - t0) * 1000)
            for rank, c in enumerate(results, 1):
                if c["filename"] == q["file"] and q["answer_contains"].lower() in c["text"].lower():
                    hits += 1
                    rr += 1 / rank
                    break
        n = len(questions)
        print(f"{mode:<10}{hits / n:>10.2f}{rr / n:>8.2f}{sum(times) / n:>9.0f}")
    print(f"\n{len(questions)} questions. Add more to data/evaluation/questions.json for a stronger benchmark.")


if __name__ == "__main__":
    main()
