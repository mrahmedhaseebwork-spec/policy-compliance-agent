"""Run the agent over a labelled set and score it."""
from __future__ import annotations

import json
from pathlib import Path

from pca.agent.loop import review
from pca.agent.schema import Verdict
from pca.eval.metrics import CaseResult, EvalReport
from pca.retrieval.index import HybridIndex


def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Eval set not found: {path}")
    cases: list[dict] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} invalid JSON") from exc
            if case["case_id"] in seen:
                raise ValueError(f"{path}:{lineno} duplicate case_id")
            seen.add(case["case_id"])
            cases.append(case)
    if not cases:
        raise ValueError(f"Eval set is empty: {path}")
    return cases


def run(cases: list[dict], index: HybridIndex, use_llm: bool = False) -> EvalReport:
    report = EvalReport()
    for case in cases:
        decision = review(case["case_id"], case["text"], index, use_llm=use_llm)
        report.results.append(
            CaseResult(
                case_id=case["case_id"],
                category=case.get("category", "uncategorised"),
                expected_verdict=Verdict.parse(case["expected_verdict"]),
                actual_verdict=decision.verdict,
                expected_rule_ids=list(case.get("expected_rule_ids", [])),
                actual_rule_ids=list(decision.cited_rule_ids),
                escalated=decision.escalated,
                flags=list(decision.flags),
                confidence=decision.confidence,
            )
        )
    return report
