"""Load the labelled policy corpus."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pca.agent.schema import Verdict


@dataclass(frozen=True)
class Policy:
    policy_id: str
    title: str
    text: str
    expected_verdict: Verdict
    expected_rule_ids: list[str]

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Policy":
        return Policy(
            policy_id=d["policy_id"],
            title=d["title"],
            text=d["text"],
            expected_verdict=Verdict.parse(d["expected_verdict"]),
            expected_rule_ids=list(d.get("expected_rule_ids", [])),
        )


def load_policies(path: Path) -> list[Policy]:
    if not path.exists():
        raise FileNotFoundError(f"Policy corpus not found: {path}")
    out: list[Policy] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} is not valid JSON") from exc
            policy = Policy.from_dict(payload)
            if policy.policy_id in seen:
                raise ValueError(f"{path}:{lineno} duplicate policy_id")
            seen.add(policy.policy_id)
            out.append(policy)
    if not out:
        raise ValueError(f"Policy corpus is empty: {path}")
    return out
