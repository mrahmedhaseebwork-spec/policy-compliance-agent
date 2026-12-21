"""Build the retrieval index from the rule corpus."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pca.config import settings  # noqa: E402
from pca.ingest.chunker import chunk_rules  # noqa: E402
from pca.ingest.loader import load_rules  # noqa: E402
from pca.retrieval import dense  # noqa: E402
from pca.retrieval.index import HybridIndex  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the rule index.")
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Also compute dense embeddings (needs requirements-dense.txt).",
    )
    args = parser.parse_args()

    rules = load_rules(settings.rules_path)
    chunks = chunk_rules(rules, settings.chunk_words, settings.chunk_overlap)

    if args.dense and not dense.available():
        print("sentence-transformers is not installed; building BM25 only.")

    index = HybridIndex.build(chunks, use_dense=args.dense)
    index.save(settings.index_dir)

    print(f"rules:     {len(rules)}")
    print(f"chunks:    {len(chunks)}")
    print(f"mode:      {index.retrieval_mode}")
    print(f"written:   {settings.index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
