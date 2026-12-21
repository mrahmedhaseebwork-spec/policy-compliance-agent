"""Core data structures. Plain dataclasses so everything serialises to JSON."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class Rule:
    rule_id: str
    framework: str
    article: str
    title: str
    text: str
    tags: list[str]

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Rule":
        return Rule(
            rule_id=d["rule_id"],
            framework=d["framework"],
            article=d["article"],
            title=d["title"],
            text=d["text"],
            tags=list(d.get("tags", [])),
        )


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    rule_id: str
    framework: str
    article: str
    title: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Chunk":
        return Chunk(**d)

    def citation(self) -> str:
        return f"{self.framework} {self.article} ({self.title})"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int
