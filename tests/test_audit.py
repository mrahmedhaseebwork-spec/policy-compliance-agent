from pca.agent.schema import Decision, Verdict
from pca.audit.store import AuditLog


def sample(policy_id="POL-001") -> Decision:
    return Decision(
        policy_id=policy_id,
        verdict=Verdict.NON_COMPLIANT,
        cited_rule_ids=["GDPR-ART5-1E"],
        rationale="retains data with no limit",
        confidence=0.7,
        retrieved_rule_ids=["GDPR-ART5-1E", "GDPR-ART17"],
    )


def test_record_and_read_back(tmp_path):
    log = AuditLog(tmp_path / "audit.db")
    row_id = log.record(sample())
    assert row_id == 1
    rows = log.all()
    assert len(rows) == 1
    assert rows[0]["policy_id"] == "POL-001"
    assert rows[0]["verdict"] == "non_compliant"
    log.close()


def test_retrieved_context_is_preserved(tmp_path):
    log = AuditLog(tmp_path / "audit.db")
    log.record(sample())
    row = log.all()[0]
    assert "GDPR-ART17" in row["retrieved_rule_ids"]
    log.close()


def test_summary_counts(tmp_path):
    log = AuditLog(tmp_path / "audit.db")
    log.record(sample("POL-001"))
    escalated = sample("POL-002")
    escalated.verdict = Verdict.NEEDS_REVIEW
    escalated.escalated = True
    log.record(escalated)
    summary = log.summary()
    assert summary["total"] == 2
    assert summary["escalated"] == 1
    assert summary["needs_review"] == 1
    log.close()


def test_filter_by_policy(tmp_path):
    log = AuditLog(tmp_path / "audit.db")
    log.record(sample("POL-001"))
    log.record(sample("POL-002"))
    assert len(log.for_policy("POL-002")) == 1
    log.close()
