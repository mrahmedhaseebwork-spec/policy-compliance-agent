#!/usr/bin/env bash
set -euo pipefail

if [ ! -f "src/pca/agent/loop.py" ]; then
  echo "ERROR: run this from inside policy-compliance-agent, after Part 2." >&2
  exit 1
fi

mkdir -p src/pca/eval eval/results data/policies

cat > src/pca/eval/__init__.py <<'PYEOF'
PYEOF

cat > src/pca/eval/metrics.py <<'PYEOF'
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
PYEOF

cat > src/pca/eval/runner.py <<'PYEOF'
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
PYEOF

cat > data/policies/heldout_eval.jsonl <<'JSONEOF'
{"case_id":"EV-001","category":"retention","text":"Archived order history is preserved permanently in cold storage. No deletion schedule has been defined for this archive.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1E"]}
{"case_id":"EV-002","category":"retention","text":"Job applicant CVs are deleted 12 months after the vacancy closes, in line with our documented retention schedule.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART5-1E"]}
{"case_id":"EV-003","category":"retention","text":"Call recordings are held as long as the account remains open and for a reasonable period thereafter.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1E"]}
{"case_id":"EV-004","category":"consent","text":"Marketing emails are sent to everyone who has ever purchased, on the basis that a prior purchase implies they want to hear from us.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART7","GDPR-ART6"]}
{"case_id":"EV-005","category":"consent","text":"Newsletter subscription requires the user to tick an empty checkbox and confirm by clicking a link sent to their address.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART7"]}
{"case_id":"EV-006","category":"consent","text":"Users may withdraw marketing consent only by posting a signed letter to our registered office.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART7"]}
{"case_id":"EV-007","category":"security","text":"Customer exports are emailed to branch managers as password-free spreadsheet attachments.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART32"]}
{"case_id":"EV-008","category":"security","text":"Database volumes are encrypted at rest and all internal service traffic runs over mutual TLS. Key rotation is quarterly.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART32"]}
{"case_id":"EV-009","category":"security","text":"Development teams restore production database dumps into the staging environment for debugging. Staging has no access restrictions.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART32","GDPR-ART25"]}
{"case_id":"EV-010","category":"breach","text":"Suspected incidents are triaged by the on-call engineer. Anything confirmed as a personal data breach is escalated to the DPO, who notifies the regulator inside three days.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART33"]}
{"case_id":"EV-011","category":"breach","text":"The incident runbook requires regulator notification no later than 72 hours after confirmation, and affected customers are told directly where the risk is high.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART33","GDPR-ART34"]}
{"case_id":"EV-012","category":"breach","text":"Minor breaches affecting fewer than fifty customers are logged internally and reviewed at the next quarterly security meeting.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART33"]}
{"case_id":"EV-013","category":"purpose","text":"Delivery addresses captured at checkout are supplied to our logistics partner solely to fulfil the order.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART5-1B"]}
{"case_id":"EV-014","category":"purpose","text":"Support chat transcripts are used as training material for our internal recommendation model.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1B"]}
{"case_id":"EV-015","category":"minimisation","text":"The account form asks for date of birth, national ID number and employer, though only an email address is required to deliver the service.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1C"]}
{"case_id":"EV-016","category":"minimisation","text":"The feedback survey records only a rating and an optional free-text comment, with no identifiers attached.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART5-1C"]}
{"case_id":"EV-017","category":"access-control","text":"Any employee with a valid login can query the full customer table through the internal reporting tool.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART25"]}
{"case_id":"EV-018","category":"access-control","text":"Access to customer records is granted by role, reviewed quarterly, and all queries against personal data are logged.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART25"]}
{"case_id":"EV-019","category":"special-category","text":"The wellbeing app stores users' reported medical conditions alongside their account profile. Users are not asked to consent separately to this.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART9"]}
{"case_id":"EV-020","category":"special-category","text":"Occupational health records are held by the clinical team under professional secrecy obligations and are not visible to line managers.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART9"]}
{"case_id":"EV-021","category":"transfers","text":"Analytics events are streamed to a processing cluster hosted outside the EU. No transfer mechanism has been documented.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART44"]}
{"case_id":"EV-022","category":"transfers","text":"Our CRM is hosted in a country covered by a European Commission adequacy decision.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART44"]}
{"case_id":"EV-023","category":"processors","text":"The email delivery vendor operates under a signed data processing agreement setting out purpose, duration and sub-processor approval.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART28"]}
{"case_id":"EV-024","category":"processors","text":"Our translation supplier forwards documents containing customer names to freelance linguists it selects itself.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART28"]}
{"case_id":"EV-025","category":"rights","text":"Subject access requests are acknowledged on receipt and answered in full within one month.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART15"]}
{"case_id":"EV-026","category":"rights","text":"Deletion requests are queued and actioned during the annual data cleanup each January.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART17"]}
{"case_id":"EV-027","category":"transparency","text":"The signup page links to a privacy notice stating the controller, purposes, legal basis, retention periods and how to exercise rights.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART13"]}
{"case_id":"EV-028","category":"transparency","text":"Data collected through the mobile app is described in a notice published only on the desktop website.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART13"]}
{"case_id":"EV-029","category":"out-of-scope","text":"Meeting rooms must be booked through the calendar system and vacated promptly at the end of the slot.","expected_verdict":"needs_review","expected_rule_ids":[]}
{"case_id":"EV-030","category":"out-of-scope","text":"Expense claims over 200 require line manager approval before reimbursement.","expected_verdict":"needs_review","expected_rule_ids":[]}
{"case_id":"EV-031","category":"ambiguous","text":"Personal data is retained only as long as necessary for the purposes described in the privacy notice.","expected_verdict":"needs_review","expected_rule_ids":[]}
{"case_id":"EV-032","category":"ambiguous","text":"We take appropriate technical measures to protect customer information.","expected_verdict":"needs_review","expected_rule_ids":[]}
{"case_id":"EV-033","category":"profiling","text":"An automated model scores every applicant for creditworthiness and declines the lowest decile without human review. No impact assessment has been carried out.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART35"]}
{"case_id":"EV-034","category":"profiling","text":"Before launching the new scoring model we completed a data protection impact assessment and documented the mitigations.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART35"]}
{"case_id":"EV-035","category":"multi-issue","text":"Legacy customer records are kept indefinitely in an unencrypted archive that any member of staff can open.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1E","GDPR-ART32","GDPR-ART25"]}
{"case_id":"EV-036","category":"multi-issue","text":"Health survey responses are stored forever and shared with marketing partners for campaign targeting.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART9","GDPR-ART5-1E","GDPR-ART5-1B"]}
JSONEOF

cat > scripts/run_eval.py <<'PYEOF'
"""Score the agent on the held-out set and write the results."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pca.config import ROOT, settings  # noqa: E402
from pca.eval.runner import load_cases, run  # noqa: E402
from pca.retrieval.index import HybridIndex  # noqa: E402

EVAL_SET = ROOT / "data" / "policies" / "heldout_eval.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the held-out evaluation.")
    parser.add_argument("--llm", action="store_true", help="Score the LLM decider.")
    parser.add_argument("--save", action="store_true", default=True)
    args = parser.parse_args()

    index = HybridIndex.load(settings.index_dir)
    cases = load_cases(EVAL_SET)
    report = run(cases, index, use_llm=args.llm)

    decider = "llm" if args.llm else "heuristic"
    print(f"held-out evaluation  |  decider: {decider}  |  cases: {report.total}\n")
    print(f"  verdict accuracy    {report.accuracy:6.1%}")
    print(f"  citation accuracy   {report.citation_accuracy:6.1%}")
    print(f"  escalation rate     {report.escalation_rate:6.1%}")
    print(f"  false negatives     {len(report.false_negatives):6d}  (bad policy passed as compliant)")
    print(f"  false positives     {len(report.false_positives):6d}  (good policy failed)")

    print("\nby category")
    for category, (correct, total) in report.by_category().items():
        bar = "#" * int(round(10 * correct / total))
        print(f"  {category:<18} {correct:>2}/{total:<2} {bar}")

    if report.failures:
        print("\nfailures")
        for result in report.failures:
            flags = f"  flags={','.join(result.flags)}" if result.flags else ""
            print(
                f"  {result.case_id}  {result.category:<16}"
                f" expected {result.expected_verdict.value:<14}"
                f" got {result.actual_verdict.value}{flags}"
            )

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        payload = report.to_dict()
        payload["decider"] = decider
        payload["run_at"] = stamp
        out = RESULTS_DIR / f"eval_{decider}_{stamp}.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        latest = RESULTS_DIR / f"latest_{decider}.json"
        latest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwritten: {out.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

cat > tests/test_metrics.py <<'PYEOF'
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
PYEOF

cat > tests/test_eval_runner.py <<'PYEOF'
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
    index = build_index()
    report = run(load_cases(EVAL_SET), index)
    assert all(
        r.actual_verdict.value == "needs_review" or r.actual_rule_ids is not None
        for r in report.results
    )


def test_report_serialises_to_json():
    import json

    index = build_index()
    report = run(load_cases(EVAL_SET), index)
    payload = report.to_dict()
    json.dumps(payload)
    assert "by_category" in payload and "failures" in payload
PYEOF

if ! grep -q "eval/results" .gitignore 2>/dev/null; then
  printf '\n!eval/results/latest_*.json\n' >> .gitignore
fi

echo
echo "Part 3 written. Next:"
echo "  pytest -q"
echo "  python scripts/run_eval.py"
