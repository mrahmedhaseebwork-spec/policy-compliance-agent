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
