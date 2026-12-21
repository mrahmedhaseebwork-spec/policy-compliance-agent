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
