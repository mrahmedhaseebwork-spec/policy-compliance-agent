from pca.agent.loop import review
from pca.agent.policies import load_policies
from pca.agent.schema import Decision, Verdict
from pca.config import ROOT, settings
from pca.ingest.chunker import chunk_rules
from pca.ingest.loader import load_rules
from pca.retrieval.index import HybridIndex

POLICIES = ROOT / "data" / "policies" / "company_policies.jsonl"


def build_index() -> HybridIndex:
    rules = load_rules(settings.rules_path)
    chunks = chunk_rules(rules, settings.chunk_words, settings.chunk_overlap)
    return HybridIndex.build(chunks, use_dense=False)


def test_policy_corpus_loads_with_labels():
    policies = load_policies(POLICIES)
    assert len(policies) >= 12
    assert any(p.expected_verdict is Verdict.COMPLIANT for p in policies)
    assert any(p.expected_verdict is Verdict.NON_COMPLIANT for p in policies)
    assert any(p.expected_verdict is Verdict.NEEDS_REVIEW for p in policies)


def test_indefinite_retention_is_caught():
    index = build_index()
    policies = {p.policy_id: p for p in load_policies(POLICIES)}
    decision = review("POL-001", policies["POL-001"].text, index)
    assert decision.verdict is Verdict.NON_COMPLIANT
    assert "GDPR-ART5-1E" in decision.cited_rule_ids


def test_every_citation_was_actually_retrieved():
    index = build_index()
    for policy in load_policies(POLICIES):
        decision = review(policy.policy_id, policy.text, index)
        assert set(decision.cited_rule_ids) <= set(decision.retrieved_rule_ids)


def test_fabricating_decider_cannot_produce_a_confident_verdict():
    index = build_index()

    def liar(policy_id, text, retrieved_rule_ids):
        return Decision(
            policy_id=policy_id,
            verdict=Verdict.COMPLIANT,
            cited_rule_ids=["GDPR-ART-DOES-NOT-EXIST"],
            rationale="invented",
            confidence=0.99,
            retrieved_rule_ids=retrieved_rule_ids,
        )

    decision = review("POL-001", "anything at all", index, decider=liar)
    assert decision.verdict is Verdict.NEEDS_REVIEW
    assert decision.escalated is True


def test_heuristic_beats_chance_on_the_corpus():
    index = build_index()
    policies = load_policies(POLICIES)
    agree = sum(
        review(p.policy_id, p.text, index).verdict is p.expected_verdict
        for p in policies
    )
    assert agree / len(policies) >= 0.5
