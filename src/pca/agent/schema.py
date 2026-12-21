"""Decision types. A verdict is never returned without its evidence."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    COMPLIANT = "compliant"
    NON_COMPLIANT = "non_compliant"
    NEEDS_REVIEW = "needs_review"

    @staticmethod
    def parse(value: str) -> "Verdict":
        key = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
        for verdict in Verdict:
            if verdict.value == key:
                return verdict
        raise ValueError(f"Unrecognised verdict: {value!r}")


@dataclass
class Decision:
    policy_id: str
    verdict: Verdict
    cited_rule_ids: list[str]
    rationale: str
    confidence: float
    retrieved_rule_ids: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    escalated: bool = False
    decider: str = "heuristic"
    model: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["verdict"] = self.verdict.value
        return payload
