from pca.agent.guardrails import (
    FABRICATED_CITATION,
    LOW_CONFIDENCE,
    NO_CITATION,
    apply,
)
from pca.agent.schema import Decision, Verdict


def make(**kwargs) -> Decision:
    base = dict(
        policy_id="POL-X",
        verdict=Verdict.NON_COMPLIANT,
        cited_rule_ids=["GDPR-ART32"],
        rationale="because",
        confidence=0.8,
        retrieved_rule_ids=["GDPR-ART32", "GDPR-ART5-1E"],
    )
    base.update(kwargs)
    return Decision(**base)


def test_clean_decision_passes_untouched():
    decision = apply(make(), retrieval_score=5.0)
    assert decision.flags == []
    assert decision.escalated is False
    assert decision.verdict is Verdict.NON_COMPLIANT


def test_fabricated_citation_is_dropped_and_escalated():
    decision = apply(
        make(cited_rule_ids=["GDPR-ART32", "GDPR-ART99"]), retrieval_score=5.0
    )
    assert FABRICATED_CITATION in decision.flags
    assert "GDPR-ART99" not in decision.cited_rule_ids
    assert "GDPR-ART32" in decision.cited_rule_ids
    assert decision.verdict is Verdict.NEEDS_REVIEW
    assert decision.escalated is True


def test_decisive_verdict_without_citation_is_escalated():
    decision = apply(make(cited_rule_ids=[]), retrieval_score=5.0)
    assert NO_CITATION in decision.flags
    assert decision.verdict is Verdict.NEEDS_REVIEW


def test_low_confidence_is_escalated():
    decision = apply(make(confidence=0.1), retrieval_score=5.0)
    assert LOW_CONFIDENCE in decision.flags
    assert decision.verdict is Verdict.NEEDS_REVIEW


def test_every_citation_fabricated_yields_both_flags():
    decision = apply(make(cited_rule_ids=["GDPR-ART99"]), retrieval_score=5.0)
    assert FABRICATED_CITATION in decision.flags
    assert NO_CITATION in decision.flags
    assert decision.cited_rule_ids == []
