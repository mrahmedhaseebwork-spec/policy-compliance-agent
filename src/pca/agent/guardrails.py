"""Checks applied to every decision before it is allowed to stand.

The important one is citation grounding. A compliance answer is worthless if the
clause it names was never retrieved - that is the failure mode that makes these
systems unusable in a regulated setting, and it is silent unless something looks
for it. Here a fabricated citation does not merely get logged: it downgrades the
verdict to needs_review, so an unverifiable answer can never leave the system as
a confident one.
"""
from __future__ import annotations

from pca.agent.schema import Decision, Verdict

FABRICATED_CITATION = "fabricated_citation"
NO_CITATION = "no_citation_for_verdict"
LOW_CONFIDENCE = "low_confidence"
LOW_RETRIEVAL = "weak_retrieval"


def apply(decision: Decision, *, min_confidence: float = 0.35,
          retrieval_score: float | None = None,
          min_retrieval_score: float = 1.0) -> Decision:
    retrieved = set(decision.retrieved_rule_ids)
    flags: list[str] = []

    fabricated = [rid for rid in decision.cited_rule_ids if rid not in retrieved]
    if fabricated:
        flags.append(FABRICATED_CITATION)
        decision.cited_rule_ids = [
            rid for rid in decision.cited_rule_ids if rid in retrieved
        ]
        decision.rationale = (
            decision.rationale
            + f" [guardrail: dropped citations not present in retrieved context: "
            + ", ".join(fabricated) + "]"
        )

    decisive = decision.verdict in (Verdict.COMPLIANT, Verdict.NON_COMPLIANT)
    if decisive and not decision.cited_rule_ids:
        flags.append(NO_CITATION)

    if decision.confidence < min_confidence:
        flags.append(LOW_CONFIDENCE)

    if retrieval_score is not None and retrieval_score < min_retrieval_score:
        flags.append(LOW_RETRIEVAL)

    decision.flags = flags
    if flags:
        decision.escalated = True
        decision.verdict = Verdict.NEEDS_REVIEW
    return decision
