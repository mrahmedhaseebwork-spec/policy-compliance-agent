"""Split rules into retrievable chunks, preserving citation metadata."""
from __future__ import annotations

from pca.models import Chunk, Rule


def chunk_text(text: str, chunk_words: int, overlap: int) -> list[str]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap < 0 or overlap >= chunk_words:
        raise ValueError("overlap must be >= 0 and < chunk_words")
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = chunk_words - overlap
    out: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if not window:
            break
        out.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return out


def chunk_rules(rules: list[Rule], chunk_words: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for rule in rules:
        parts = chunk_text(rule.text, chunk_words, overlap)
        for i, part in enumerate(parts):
            chunks.append(
                Chunk(
                    chunk_id=f"{rule.rule_id}::{i}",
                    rule_id=rule.rule_id,
                    framework=rule.framework,
                    article=rule.article,
                    title=rule.title,
                    text=part,
                )
            )
    return chunks
