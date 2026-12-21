from pca.agent.schema import Verdict
from pca.eval.metrics import CaseResult, EvalReport


def case(expected, actual, expected_rules=None, actual_rules=None, category="x"):
    return CaseResult(
        case_id="EV-TEST",
        category=category,
        expected_verdict=Verdict.parse(expected),
        actual_verdict=Verdict.parse(actual),
        expected_rule_ids=expected_rules or [],
        actual_rule_ids=actual_rules or [],
        escalated=False,
        flags=[],
        confidence=0.5,
    )


def test_accuracy_counts_exact_verdict_matches():
    report = EvalReport([
        case("compliant", "compliant"),
        case("non_compliant", "non_compliant"),
        case("compliant", "needs_review"),
        case("needs_review", "needs_review"),
    ])
    assert report.accuracy == 0.75


def test_false_negative_is_the_dangerous_direction():
    bad = case("non_compliant", "compliant")
    good = case("compliant", "non_compliant")
    assert bad.is_false_negative and not bad.is_false_positive
    assert good.is_false_positive and not good.is_false_negative


def test_escalation_is_not_counted_as_a_false_negative():
    escalated = case("non_compliant", "needs_review")
    assert not escalated.is_false_negative


def test_citation_correct_requires_an_expected_clause():
    hit = case("non_compliant", "non_compliant", ["A"], ["A", "B"])
    miss = case("non_compliant", "non_compliant", ["A"], ["C"])
    none = case("non_compliant", "non_compliant", ["A"], [])
    assert hit.citation_correct
    assert not miss.citation_correct
    assert not none.citation_correct


def test_cases_with_no_expected_clause_are_excluded_from_citation_score():
    report = EvalReport([
        case("needs_review", "needs_review"),
        case("non_compliant", "non_compliant", ["A"], ["A"]),
    ])
    assert report.citation_accuracy == 1.0


def test_by_category_groups_correctly():
    report = EvalReport([
        case("compliant", "compliant", category="security"),
        case("compliant", "needs_review", category="security"),
        case("compliant", "compliant", category="consent"),
    ])
    assert report.by_category() == {"consent": (1, 1), "security": (1, 2)}


def test_empty_report_does_not_divide_by_zero():
    report = EvalReport([])
    assert report.accuracy == 0.0
    assert report.citation_accuracy == 0.0
    assert report.escalation_rate == 0.0
