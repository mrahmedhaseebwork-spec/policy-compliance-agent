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
