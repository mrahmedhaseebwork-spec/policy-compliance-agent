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
