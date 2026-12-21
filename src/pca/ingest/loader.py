"""Load the rule corpus from JSONL."""
from __future__ import annotations

import json
from pathlib import Path

from pca.models import Rule


def load_rules(path: Path) -> list[Rule]:
    if not path.exists():
        raise FileNotFoundError(f"Rule corpus not found: {path}")
    rules: list[Rule] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} is not valid JSON") from exc
            rule = Rule.from_dict(payload)
            if rule.rule_id in seen:
                raise ValueError(f"{path}:{lineno} duplicate rule_id {rule.rule_id}")
            seen.add(rule.rule_id)
            rules.append(rule)
    if not rules:
        raise ValueError(f"Rule corpus is empty: {path}")
    return rules
