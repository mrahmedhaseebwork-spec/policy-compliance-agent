"""Hybrid index: BM25 always, dense vectors when available, fused with RRF."""
from __future__ import annotations

import json
from pathlib import Path

from pca.config import settings
from pca.models import Chunk, RetrievedChunk
from pca.retrieval import dense
from pca.retrieval.bm25 import BM25

RRF_K = 60


def _reciprocal_rank_fusion(
    rankings: list[list[int]], top_k: int
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_index in enumerate(ranking, start=1):
            scores[doc_index] = scores.get(doc_index, 0.0) + 1.0 / (RRF_K + rank)
    fused = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return fused[:top_k]


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embeddings=None) -> None:
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks")
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.embeddings = embeddings

    @classmethod
    def build(cls, chunks: list[Chunk], use_dense: bool = False) -> "HybridIndex":
        embeddings = None
        if use_dense and dense.available():
            embeddings = dense.embed([c.text for c in chunks], settings.embedding_model)
        return cls(chunks, embeddings)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        if self.embeddings is not None:
            import numpy as np

            np.save(index_dir / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, index_dir: Path) -> "HybridIndex":
        chunks_path = index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"No index at {index_dir}. Run: python scripts/build_index.py"
            )
        chunks = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    chunks.append(Chunk.from_dict(json.loads(line)))
        embeddings = None
        emb_path = index_dir / "embeddings.npy"
        if emb_path.exists() and dense.available():
            import numpy as np

            loaded = np.load(emb_path)
            if loaded.shape[0] == len(chunks):
                embeddings = loaded
        return cls(chunks, embeddings)

    def _dense_ranking(self, query: str, top_k: int) -> list[int]:
        if self.embeddings is None:
            return []
        import numpy as np

        q = dense.embed([query], settings.embedding_model)[0]
        sims = self.embeddings @ q
        order = np.argsort(-sims)[:top_k]
        return [int(i) for i in order if float(sims[int(i)]) > 0.0]

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        pool = max(top_k * 3, 10)
        bm25_ranking = [i for i, _ in self.bm25.search(query, top_k=pool)]
        rankings = [bm25_ranking]
        dense_ranking = self._dense_ranking(query, pool)
        if dense_ranking:
            rankings.append(dense_ranking)
        fused = _reciprocal_rank_fusion(rankings, top_k)
        return [
            RetrievedChunk(chunk=self.chunks[idx], score=score, rank=rank)
            for rank, (idx, score) in enumerate(fused, start=1)
        ]

    @property
    def retrieval_mode(self) -> str:
        return "hybrid (bm25 + dense)" if self.embeddings is not None else "bm25"
