"""Case memory and audit log in one SQLite table: every finished case, its findings, the
final decision and who made it. Read back as the history of an applicant or a transaction."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
from pathlib import Path

DB = Path(os.getenv("RISK_AGENT_DB", Path(__file__).resolve().parents[2] / "data" / "cases.db"))

SCHEMA = """CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY,
    at_utc TEXT NOT NULL,
    case_id TEXT,
    subjects TEXT NOT NULL,        -- JSON list: "txn:<id>", "app:<sha>"
    route TEXT NOT NULL,           -- JSON: agents routed, agents run
    findings TEXT NOT NULL,        -- JSON: agent -> suggestion and reasons
    errors TEXT NOT NULL,          -- JSON: tool -> error
    recommendation TEXT NOT NULL,  -- the agent's
    decision TEXT NOT NULL,        -- final: the agent's (auto) or the reviewer's
    reviewer TEXT NOT NULL,        -- "auto" when no human was needed
    reason TEXT NOT NULL
)"""


def subjects(case: dict) -> list[str]:
    """Who a case is about: the transaction, and the applicant (by a hash of the application,
    so no feature values are stored as keys)."""
    out = []
    if case.get("transaction_id"):
        out.append(f"txn:{case['transaction_id']}")
    if case.get("application"):
        blob = json.dumps(case["application"], sort_keys=True, default=str).encode()
        out.append(f"app:{hashlib.sha256(blob).hexdigest()[:16]}")
    return out


def _db() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute(SCHEMA)
    return con


def record(state: dict, decision: str, reviewer: str, reason: str) -> dict:
    entry = {
        "at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "case_id": state.get("case_id"),
        "subjects": subjects(state),
        "route": {"route": state.get("route", []), "ran": state.get("ran", [])},
        "findings": state.get("findings", {}),
        "errors": state.get("errors", {}),
        "recommendation": state["recommendation"],
        "decision": decision, "reviewer": reviewer, "reason": reason,
    }
    row = {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in entry.items()}
    with _db() as con:
        con.execute(f"INSERT INTO cases ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                    list(row.values()))
    return entry


def history(case: dict, limit: int = 5) -> list[dict]:
    """Past decisions on the same transaction or applicant, newest first."""
    keys = subjects(case)
    if not keys or not DB.exists():
        return []
    where = " OR ".join("subjects LIKE ?" for _ in keys)
    with _db() as con:
        rows = con.execute(
            f"SELECT at_utc, case_id, recommendation, decision, reviewer, reason FROM cases "
            f"WHERE {where} ORDER BY id DESC LIMIT ?", [f'%"{k}"%' for k in keys] + [limit])
        cols = ("at_utc", "case_id", "recommendation", "decision", "reviewer", "reason")
        return [dict(zip(cols, r)) for r in rows]
