#!/usr/bin/env bash
set -euo pipefail

if [ ! -f "src/pca/config.py" ]; then
  echo "ERROR: run this from inside the policy-compliance-agent folder." >&2
  exit 1
fi

mkdir -p src/pca/agent src/pca/audit data/policies

cat > src/pca/agent/__init__.py <<'PYEOF'
PYEOF

cat > src/pca/audit/__init__.py <<'PYEOF'
PYEOF

cat > src/pca/agent/schema.py <<'PYEOF'
"""Decision types. A verdict is never returned without its evidence."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    COMPLIANT = "compliant"
    NON_COMPLIANT = "non_compliant"
    NEEDS_REVIEW = "needs_review"

    @staticmethod
    def parse(value: str) -> "Verdict":
        key = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
        for verdict in Verdict:
            if verdict.value == key:
                return verdict
        raise ValueError(f"Unrecognised verdict: {value!r}")


@dataclass
class Decision:
    policy_id: str
    verdict: Verdict
    cited_rule_ids: list[str]
    rationale: str
    confidence: float
    retrieved_rule_ids: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    escalated: bool = False
    decider: str = "heuristic"
    model: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["verdict"] = self.verdict.value
        return payload
PYEOF

cat > src/pca/agent/policies.py <<'PYEOF'
"""Load the labelled policy corpus."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pca.agent.schema import Verdict


@dataclass(frozen=True)
class Policy:
    policy_id: str
    title: str
    text: str
    expected_verdict: Verdict
    expected_rule_ids: list[str]

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Policy":
        return Policy(
            policy_id=d["policy_id"],
            title=d["title"],
            text=d["text"],
            expected_verdict=Verdict.parse(d["expected_verdict"]),
            expected_rule_ids=list(d.get("expected_rule_ids", [])),
        )


def load_policies(path: Path) -> list[Policy]:
    if not path.exists():
        raise FileNotFoundError(f"Policy corpus not found: {path}")
    out: list[Policy] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} is not valid JSON") from exc
            policy = Policy.from_dict(payload)
            if policy.policy_id in seen:
                raise ValueError(f"{path}:{lineno} duplicate policy_id")
            seen.add(policy.policy_id)
            out.append(policy)
    if not out:
        raise ValueError(f"Policy corpus is empty: {path}")
    return out
PYEOF

cat > src/pca/agent/heuristic.py <<'PYEOF'
"""A deterministic decider.

Why this exists: an agent that can only run against a paid API is an agent
nobody can reproduce. This decider needs no network, no key and no model, so
every test and every eval number in this repo is reproducible by a reviewer in
seconds. It is also the baseline the LLM decider has to beat - a measured
starting point rather than an assumed one.
"""
from __future__ import annotations

import re

from pca.agent.schema import Decision, Verdict

# (pattern, rule_id, short reason)
VIOLATION_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bindefinitel|\bnever (?:be )?delet|\bno retention (?:period|limit)|\bretained forever",
     "GDPR-ART5-1E", "retains personal data with no stated limit"),
    (r"\bpre-?tick|\bopt[- ]out by default|\bconsent is assumed|\bsilence (?:is|as) consent",
     "GDPR-ART7", "treats inaction as consent"),
    (r"\bplain ?text\b|\bunencrypted|\bwithout encryption|\bno encryption",
     "GDPR-ART32", "stores or sends personal data without encryption"),
    (r"\bwithin (?:30|14|10|7) days of (?:a|the|any) breach|\bbreach.{0,40}\bmonthly\b|\bquarterly breach",
     "GDPR-ART33", "breach notification window exceeds 72 hours"),
    (r"\bshared with (?:any|all) (?:staff|employees)|\baccessible to all staff|\bno access controls",
     "GDPR-ART25", "no restriction on who can access personal data"),
    (r"\breuse(?:d)? for marketing|\bfor any other purpose|\brepurpos",
     "GDPR-ART5-1B", "reuses data for a purpose it was not collected for"),
    (r"\bcollect(?:s|ed)? (?:all|as much)|\bwhether or not (?:it is )?needed|\bmay be useful later",
     "GDPR-ART5-1C", "collects more data than the purpose requires"),
    (r"\bhealth (?:data|records).{0,60}\bwithout (?:explicit )?consent|\bno explicit consent",
     "GDPR-ART9", "handles special category data without an explicit basis"),
    (r"\btransferr?ed? (?:to|outside).{0,40}\bwithout (?:any )?safeguard|\bno standard contractual",
     "GDPR-ART44", "transfers data abroad without safeguards"),
    (r"\bsub-?processor.{0,40}\bwithout (?:prior )?(?:written )?(?:authorisation|approval)|\bno written contract",
     "GDPR-ART28", "engages processors without the required contract"),
    (r"\bignore(?:d)? (?:access )?requests|\bwithin (?:three|3|six|6) months of a request",
     "GDPR-ART15", "misses the one month deadline for access requests"),
]

COMPLIANT_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bretained for \d+ (?:month|year)|\bretention period of \d+",
     "GDPR-ART5-1E", "states a definite retention period"),
    (r"\bencrypted (?:at rest|in transit|using)|\baes-?256|\btls 1\.[23]",
     "GDPR-ART32", "encrypts personal data"),
    (r"\bwithin 72 hours|\bno later than 72 hours",
     "GDPR-ART33", "meets the 72 hour breach deadline"),
    (r"\bexplicit (?:opt[- ]in|consent)|\bunticked|\baffirmative action",
     "GDPR-ART7", "collects consent by affirmative action"),
    (r"\bstandard contractual clause|\badequacy decision",
     "GDPR-ART44", "uses an approved transfer mechanism"),
]

_COMPILED_VIOLATIONS = [(re.compile(p, re.I), rid, why) for p, rid, why in VIOLATION_PATTERNS]
_COMPILED_COMPLIANT = [(re.compile(p, re.I), rid, why) for p, rid, why in COMPLIANT_PATTERNS]


def decide(policy_id: str, policy_text: str, retrieved_rule_ids: list[str]) -> Decision:
    hits: list[tuple[str, str]] = []
    for pattern, rule_id, why in _COMPILED_VIOLATIONS:
        if pattern.search(policy_text):
            hits.append((rule_id, why))

    if hits:
        cited = list(dict.fromkeys(rid for rid, _ in hits))
        reasons = "; ".join(dict.fromkeys(why for _, why in hits))
        return Decision(
            policy_id=policy_id,
            verdict=Verdict.NON_COMPLIANT,
            cited_rule_ids=cited,
            rationale=f"The policy {reasons}.",
            confidence=min(0.6 + 0.1 * len(hits), 0.95),
            retrieved_rule_ids=retrieved_rule_ids,
            decider="heuristic",
        )

    good: list[tuple[str, str]] = []
    for pattern, rule_id, why in _COMPILED_COMPLIANT:
        if pattern.search(policy_text):
            good.append((rule_id, why))

    if good:
        cited = list(dict.fromkeys(rid for rid, _ in good))
        reasons = "; ".join(dict.fromkeys(why for _, why in good))
        return Decision(
            policy_id=policy_id,
            verdict=Verdict.COMPLIANT,
            cited_rule_ids=cited,
            rationale=f"The policy {reasons}.",
            confidence=min(0.55 + 0.1 * len(good), 0.9),
            retrieved_rule_ids=retrieved_rule_ids,
            decider="heuristic",
        )

    return Decision(
        policy_id=policy_id,
        verdict=Verdict.NEEDS_REVIEW,
        cited_rule_ids=[],
        rationale="No decisive signal found in the policy text.",
        confidence=0.2,
        retrieved_rule_ids=retrieved_rule_ids,
        decider="heuristic",
    )
PYEOF

cat > src/pca/agent/llm.py <<'PYEOF'
"""Optional LLM decider over any OpenAI-compatible endpoint.

Uses urllib so the project keeps a two-package dependency list. Never imported
by the tests: if no key is configured the agent runs the heuristic decider.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from pca.agent.schema import Decision, Verdict
from pca.config import settings

SYSTEM_PROMPT = """You are a compliance reviewer. You are given a company policy and \
numbered extracts from a regulation. Decide whether the policy is compliant, \
non_compliant, or needs_review.

Rules you must follow:
- Cite only rule_ids that appear in the extracts provided. Never invent one.
- If the extracts do not settle the question, answer needs_review.
- Reply with JSON only, no prose, in this exact shape:
  {"verdict": "...", "cited_rule_ids": ["..."], "rationale": "...", "confidence": 0.0}
"""


def _extract_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("No JSON object in model output")
    return json.loads(match.group(0))


def decide(policy_id: str, policy_text: str, retrieved) -> Decision:
    if not (settings.llm_api_key and settings.llm_base_url and settings.llm_model):
        raise RuntimeError("LLM is not configured; set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL")

    extracts = "\n\n".join(
        f"[{i}] rule_id={r.chunk.rule_id} | {r.chunk.citation()}\n{r.chunk.text}"
        for i, r in enumerate(retrieved, start=1)
    )
    body = json.dumps({
        "model": settings.llm_model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"POLICY:\n{policy_text}\n\nEXTRACTS:\n{extracts}"},
        ],
    }).encode("utf-8")

    request = urllib.request.Request(
        settings.llm_base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {settings.llm_api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    content = payload["choices"][0]["message"]["content"]
    parsed = _extract_json(content)

    return Decision(
        policy_id=policy_id,
        verdict=Verdict.parse(parsed.get("verdict", "needs_review")),
        cited_rule_ids=list(parsed.get("cited_rule_ids", [])),
        rationale=str(parsed.get("rationale", "")).strip(),
        confidence=float(parsed.get("confidence", 0.0)),
        retrieved_rule_ids=[r.chunk.rule_id for r in retrieved],
        decider="llm",
        model=settings.llm_model,
    )
PYEOF

cat > src/pca/agent/guardrails.py <<'PYEOF'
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
PYEOF

cat > src/pca/agent/loop.py <<'PYEOF'
"""retrieve -> decide -> verify -> log."""
from __future__ import annotations

from typing import Callable

from pca.agent import heuristic
from pca.agent.guardrails import apply as apply_guardrails
from pca.agent.schema import Decision
from pca.retrieval.index import HybridIndex

TOP_K = 8


def _raw_retrieval_score(index: HybridIndex, query: str) -> float:
    """Raw BM25 score, deliberately not the RRF score.

    docs/architecture.md records why: with a single ranker, RRF collapses to
    1/(60+rank) and carries no magnitude, so a confidence threshold built on it
    would be measuring rank position and nothing else.
    """
    hits = index.bm25.search(query, top_k=1)
    return float(hits[0][1]) if hits else 0.0


def review(
    policy_id: str,
    policy_text: str,
    index: HybridIndex,
    decider: Callable[..., Decision] | None = None,
    use_llm: bool = False,
) -> Decision:
    retrieved = index.search(policy_text, top_k=TOP_K)
    retrieved_rule_ids = list(dict.fromkeys(r.chunk.rule_id for r in retrieved))

    if decider is not None:
        decision = decider(policy_id, policy_text, retrieved_rule_ids)
    elif use_llm:
        from pca.agent import llm

        decision = llm.decide(policy_id, policy_text, retrieved)
    else:
        decision = heuristic.decide(policy_id, policy_text, retrieved_rule_ids)

    decision.retrieved_rule_ids = retrieved_rule_ids
    return apply_guardrails(
        decision, retrieval_score=_raw_retrieval_score(index, policy_text)
    )
PYEOF

cat > src/pca/audit/store.py <<'PYEOF'
"""Every decision is written down, with what it saw when it made it."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from pca.agent.schema import Decision

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    cited_rule_ids TEXT NOT NULL,
    retrieved_rule_ids TEXT NOT NULL,
    rationale TEXT NOT NULL,
    confidence REAL NOT NULL,
    flags TEXT NOT NULL,
    escalated INTEGER NOT NULL,
    decider TEXT NOT NULL,
    model TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_policy ON decisions(policy_id);
"""


class AuditLog:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def record(self, decision: Decision) -> int:
        cursor = self.conn.execute(
            """INSERT INTO decisions (policy_id, verdict, cited_rule_ids,
               retrieved_rule_ids, rationale, confidence, flags, escalated,
               decider, model, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                decision.policy_id,
                decision.verdict.value,
                json.dumps(decision.cited_rule_ids),
                json.dumps(decision.retrieved_rule_ids),
                decision.rationale,
                decision.confidence,
                json.dumps(decision.flags),
                int(decision.escalated),
                decision.decider,
                decision.model,
                decision.created_at,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def all(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM decisions ORDER BY id"))

    def for_policy(self, policy_id: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT * FROM decisions WHERE policy_id = ? ORDER BY id", (policy_id,)
            )
        )

    def summary(self) -> dict[str, int]:
        rows = self.all()
        out = {"total": len(rows), "escalated": 0}
        for row in rows:
            out[row["verdict"]] = out.get(row["verdict"], 0) + 1
            out["escalated"] += int(row["escalated"])
        return out

    def close(self) -> None:
        self.conn.close()
PYEOF

cat > data/policies/company_policies.jsonl <<'JSONEOF'
{"policy_id":"POL-001","title":"Customer records retention","text":"Customer account records, including name, address and transaction history, are stored in the CRM indefinitely so that the support team can look up any historical interaction. There is no scheduled deletion.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1E"]}
{"policy_id":"POL-002","title":"Marketing consent capture","text":"The newsletter signup form includes a pre-ticked subscription box. Users who do not untick it are added to the marketing list.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART7"]}
{"policy_id":"POL-003","title":"Backup storage","text":"Nightly database backups containing customer personal data are written to object storage in plain text to keep restore times short.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART32"]}
{"policy_id":"POL-004","title":"Security incident process","text":"Confirmed personal data breaches are reported to the supervisory authority within 72 hours of the security team confirming the incident, and the DPO is notified immediately.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART33"]}
{"policy_id":"POL-005","title":"Support ticket retention","text":"Support tickets are retained for 24 months from closure, after which they are automatically purged. The retention period of 24 months is set to cover the statutory warranty window.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART5-1E"]}
{"policy_id":"POL-006","title":"Analytics data reuse","text":"Email addresses collected during checkout may be repurposed for marketing campaigns and partner promotions without a further notice to the customer.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1B"]}
{"policy_id":"POL-007","title":"Employee directory access","text":"The internal HR directory, which includes home addresses and emergency contacts, is accessible to all staff with a company login.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART25"]}
{"policy_id":"POL-008","title":"Payment data in transit","text":"All personal and payment data is encrypted in transit using TLS 1.3 and encrypted at rest using AES-256 managed keys.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART32"]}
{"policy_id":"POL-009","title":"Vendor onboarding","text":"Marketing vendors may engage a sub-processor without prior written authorisation provided the vendor informs us afterwards.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART28"]}
{"policy_id":"POL-010","title":"Signup form fields","text":"The registration form collects as much profile information as possible, including occupation and household size, whether or not it is needed today, because it may be useful later for segmentation.","expected_verdict":"non_compliant","expected_rule_ids":["GDPR-ART5-1C"]}
{"policy_id":"POL-011","title":"International hosting","text":"Customer data is replicated to our analytics cluster in a third country under standard contractual clauses approved by the European Commission.","expected_verdict":"compliant","expected_rule_ids":["GDPR-ART44"]}
{"policy_id":"POL-012","title":"Office printer usage","text":"Staff should collect printed documents promptly and use the secure print release feature where available.","expected_verdict":"needs_review","expected_rule_ids":[]}
JSONEOF

cat > scripts/review_policy.py <<'PYEOF'
"""Review one policy, or the whole labelled corpus."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pca.agent.loop import review  # noqa: E402
from pca.agent.policies import load_policies  # noqa: E402
from pca.audit.store import AuditLog  # noqa: E402
from pca.config import ROOT, settings  # noqa: E402
from pca.retrieval.index import HybridIndex  # noqa: E402

POLICIES = ROOT / "data" / "policies" / "company_policies.jsonl"
DB = ROOT / "data" / "audit.db"


def main() -> int:
    parser = argparse.ArgumentParser(description="Review policies for compliance.")
    parser.add_argument("--all", action="store_true", help="Review the whole corpus.")
    parser.add_argument("--policy-id", help="Review a single policy by id.")
    parser.add_argument("--text", help="Review ad-hoc policy text.")
    parser.add_argument("--llm", action="store_true", help="Use the LLM decider.")
    args = parser.parse_args()

    index = HybridIndex.load(settings.index_dir)
    log = AuditLog(DB)

    if args.text:
        decision = review("ADHOC", args.text, index, use_llm=args.llm)
        log.record(decision)
        print_decision(decision, expected=None)
        log.close()
        return 0

    policies = load_policies(POLICIES)
    if args.policy_id:
        policies = [p for p in policies if p.policy_id == args.policy_id]
        if not policies:
            print(f"No policy with id {args.policy_id}")
            return 2
    elif not args.all:
        parser.print_help()
        return 2

    agree = 0
    for policy in policies:
        decision = review(policy.policy_id, policy.text, index, use_llm=args.llm)
        log.record(decision)
        matched = decision.verdict == policy.expected_verdict
        agree += int(matched)
        print_decision(decision, expected=policy.expected_verdict.value, title=policy.title)

    print(f"\nverdict agreement with labels: {agree}/{len(policies)}")
    print("(this is a sanity readout, not the eval - that is Part 3)")
    print(f"audit log: {DB}")
    log.close()
    return 0


def print_decision(decision, expected, title: str = "") -> None:
    mark = ""
    if expected is not None:
        mark = "  OK" if decision.verdict.value == expected else f"  <-- expected {expected}"
    header = f"{decision.policy_id}" + (f" - {title}" if title else "")
    print(f"\n{header}")
    print(f"  verdict:    {decision.verdict.value}{mark}")
    print(f"  cites:      {', '.join(decision.cited_rule_ids) or '-'}")
    print(f"  confidence: {decision.confidence:.2f}")
    if decision.flags:
        print(f"  flags:      {', '.join(decision.flags)}")
    print(f"  rationale:  {decision.rationale[:160]}")


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

cat > scripts/audit_report.py <<'PYEOF'
"""Read back the audit log."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pca.audit.store import AuditLog  # noqa: E402
from pca.config import ROOT  # noqa: E402

DB = ROOT / "data" / "audit.db"


def main() -> int:
    if not DB.exists():
        print("No audit log yet. Run: python scripts/review_policy.py --all")
        return 1
    log = AuditLog(DB)
    rows = log.all()
    summary = log.summary()

    print(f"audit log: {DB}")
    print(f"decisions recorded: {summary['total']}")
    for key in ("compliant", "non_compliant", "needs_review"):
        print(f"  {key:<16} {summary.get(key, 0)}")
    print(f"  escalated        {summary['escalated']}")

    print("\nmost recent 10 decisions")
    for row in rows[-10:]:
        flags = json.loads(row["flags"])
        print(
            f"  #{row['id']:<4} {row['policy_id']:<10} {row['verdict']:<14}"
            f" conf={row['confidence']:.2f} decider={row['decider']}"
            + (f" flags={','.join(flags)}" if flags else "")
        )
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

cat > tests/test_guardrails.py <<'PYEOF'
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
PYEOF

cat > tests/test_agent_loop.py <<'PYEOF'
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
PYEOF

cat > tests/test_audit.py <<'PYEOF'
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
PYEOF

if ! grep -q "audit.db" .gitignore 2>/dev/null; then
  printf '\n*.db\ndata/audit.db\n' >> .gitignore
fi

echo
echo "Part 2 written. Next:"
echo "  python scripts/build_index.py"
echo "  pytest -q"
echo "  python scripts/review_policy.py --all"
echo "  python scripts/audit_report.py"
