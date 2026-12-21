from pca.config import ROOT, settings
from pca.eval.runner import load_cases, run
from pca.ingest.chunker import chunk_rules
from pca.ingest.loader import load_rules
from pca.retrieval.index import HybridIndex

EVAL_SET = ROOT / "data" / "policies" / "heldout_eval.jsonl"


def build_index() -> HybridIndex:
    rules = load_rules(settings.rules_path)
    chunks = chunk_rules(rules, settings.chunk_words, settings.chunk_overlap)
    return HybridIndex.build(chunks, use_dense=False)


def test_eval_set_loads_and_is_balanced():
    cases = load_cases(EVAL_SET)
    assert len(cases) >= 30
    verdicts = {c["expected_verdict"] for c in cases}
    assert {"compliant", "non_compliant", "needs_review"} <= verdicts


def test_eval_set_is_disjoint_from_the_part2_corpus():
    """The held-out set must share no text with the fixtures the patterns were
    written against, or the score measures nothing."""
    from pca.agent.policies import load_policies

    fixtures = {
        p.text.strip().lower()
        for p in load_policies(ROOT / "data" / "policies" / "company_policies.jsonl")
    }
    cases = {c["text"].strip().lower() for c in load_cases(EVAL_SET)}
    assert not (fixtures & cases)


def test_eval_runs_end_to_end_and_reports_every_case():
    index = build_index()
    cases = load_cases(EVAL_SET)
    report = run(cases, index)
    assert report.total == len(cases)
    assert 0.0 <= report.accuracy <= 1.0
    assert 0.0 <= report.citation_accuracy <= 1.0


def test_no_citation_survives_that_was_not_retrieved():
    """Every surviving citation must be traceable to retrieved context.

    Asserted against the Decision rather than the CaseResult, because the
    CaseResult carries only what was cited, not what was retrieved - and the
    whole point of this check is the relationship between the two.
    """
    from pca.agent.loop import review

    index = build_index()
    checked = 0
    for case in load_cases(EVAL_SET):
        decision = review(case["case_id"], case["text"], index)
        retrieved = set(decision.retrieved_rule_ids)
        assert set(decision.cited_rule_ids) <= retrieved, (
            f"{case['case_id']} cited "
            f"{sorted(set(decision.cited_rule_ids) - retrieved)} "
            f"which was never retrieved"
        )
        checked += 1
    assert checked == len(load_cases(EVAL_SET))


def test_report_serialises_to_json():
    import json

    index = build_index()
    report = run(load_cases(EVAL_SET), index)
    payload = report.to_dict()
    json.dumps(payload)
    assert "by_category" in payload and "failures" in payload
