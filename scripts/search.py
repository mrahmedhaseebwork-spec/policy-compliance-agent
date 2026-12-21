"""Query the index from the command line."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pca.config import settings  # noqa: E402
from pca.retrieval.index import HybridIndex  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print('usage: python scripts/search.py "your question"')
        return 2
    query = " ".join(sys.argv[1:])
    index = HybridIndex.load(settings.index_dir)
    results = index.search(query, top_k=5)
    if not results:
        print("No matching rules.")
        return 0
    print(f"mode: {index.retrieval_mode}\n")
    for item in results:
        print(f"{item.rank}. {item.chunk.citation()}  [score {item.score:.4f}]")
        print(f"   {item.chunk.text[:180]}...\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
