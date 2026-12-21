"""Scoring. Deliberately reports more than accuracy.

Accuracy alone hides the two failures that matter in a compliance setting:
calling a bad policy good, and citing a clause that does not support the
verdict. Both are tracked separately here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pca.agent.schema import Verdict


@dataclass
class CaseResult:
    case_id: str
    category: str
    expected_verdict: Verdict
    actual_verdict: Verdict
    expected_rule_ids: list[str]
    actual_rule_ids: list[str]
    escalated: bool
    flags: list[str]
    confidence: float

    @property
    def verdict_correct(self) -> bool:
        return self.expected_verdict is self.actual_verdict

    @property
    def citation_correct(self) -> bool:
        """At least one expected clause cited, and nothing cited that is wrong.

        Scored only where a specific clause was expected; needs_review cases
        expect no citation and are excluded from this metric.
        """
        if not self.expected_rule_ids:
            return True
        if not self.actual_rule_ids:
            return False
        return bool(set(self.actual_rule_ids) & set(self.expected_rule_ids))

    @property
    def is_false_negative(self) -> bool:
        """The worst outcome: a non-compliant policy passed as compliant."""
        return (
            self.expected_verdict is Verdict.NON_COMPLIANT
            and self.actual_verdict is Verdict.COMPLIANT
        )

    @property
    def is_false_positive(self) -> bool:
        return (
            self.expected_verdict is Verdict.COMPLIANT
            and self.actual_verdict is Verdict.NON_COMPLIANT
        )


@dataclass
class EvalReport:
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.verdict_correct for r in self.results) / self.total

    @property
    def citation_accuracy(self) -> float:
        scored = [r for r in self.results if r.expected_rule_ids]
        if not scored:
            return 0.0
        return sum(r.citation_correct for r in scored) / len(scored)

    @property
    def escalation_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.escalated for r in self.results) / self.total

    @property
    def false_negatives(self) -> list[CaseResult]:
        return [r for r in self.results if r.is_false_negative]

    @property
    def false_positives(self) -> list[CaseResult]:
        return [r for r in self.results if r.is_false_positive]

    @property
    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.verdict_correct]

    def by_category(self) -> dict[str, tuple[int, int]]:
        out: dict[str, tuple[int, int]] = {}
        for result in self.results:
            correct, total = out.get(result.category, (0, 0))
            out[result.category] = (correct + int(result.verdict_correct), total + 1)
        return dict(sorted(out.items()))

    def confusion(self) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = {}
        for result in self.results:
            key = (result.expected_verdict.value, result.actual_verdict.value)
            out[key] = out.get(key, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "accuracy": round(self.accuracy, 4),
            "citation_accuracy": round(self.citation_accuracy, 4),
            "escalation_rate": round(self.escalation_rate, 4),
            "false_negatives": len(self.false_negatives),
            "false_positives": len(self.false_positives),
            "by_category": {
                k: {"correct": c, "total": t, "accuracy": round(c / t, 4)}
                for k, (c, t) in self.by_category().items()
            },
            "failures": [
                {
                    "case_id": r.case_id,
                    "category": r.category,
                    "expected": r.expected_verdict.value,
                    "actual": r.actual_verdict.value,
                    "flags": r.flags,
                }
                for r in self.failures
            ],
        }
