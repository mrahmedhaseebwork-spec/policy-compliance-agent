"""Optional dense retrieval. Absent sentence-transformers, the system is BM25-only."""
from __future__ import annotations

from typing import Any

_MODEL: Any = None


def available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    return True


def _get_model(name: str) -> Any:
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(name)
    return _MODEL


def embed(texts: list[str], model_name: str):
    import numpy as np

    model = _get_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")
