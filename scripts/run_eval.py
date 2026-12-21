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
