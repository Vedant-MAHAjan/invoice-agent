"""Local posting ledger: one row per invoice fingerprint, so retries and restarts know what's done."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

# pending -> draft -> submitted; or review / duplicate (terminal); failed rows are retried.
STATES = ("pending", "draft", "submitted", "review", "duplicate", "failed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS postings (
    fingerprint TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL,
    state       TEXT NOT NULL,
    erp_name    TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    reason      TEXT,
    updated_at  REAL NOT NULL
)
"""


@dataclass
class Row:
    fingerprint: str
    doc_id: str
    state: str
    erp_name: str | None
    attempts: int
    last_error: str | None
    reason: str | None


class Outbox:
    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(str(path), isolation_level=None)  # autocommit: each write is durable
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(SCHEMA)

    def get(self, fingerprint: str) -> Row | None:
        r = self.conn.execute(
            "SELECT fingerprint, doc_id, state, erp_name, attempts, last_error, reason FROM postings WHERE fingerprint=?",
            (fingerprint,),
        ).fetchone()
        return Row(*r) if r else None

    def upsert(self, fingerprint: str, doc_id: str, state: str, erp_name: str | None = None,
               error: str | None = None, reason: str | None = None, attempt: bool = False) -> None:
        assert state in STATES, state
        self.conn.execute(
            """INSERT INTO postings (fingerprint, doc_id, state, erp_name, attempts, last_error, reason, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(fingerprint) DO UPDATE SET
                 state=excluded.state,
                 erp_name=COALESCE(excluded.erp_name, postings.erp_name),
                 attempts=postings.attempts + ?,
                 last_error=excluded.last_error,
                 reason=COALESCE(excluded.reason, postings.reason),
                 updated_at=excluded.updated_at""",
            (fingerprint, doc_id, state, erp_name, int(attempt), error, reason, time.time(), int(attempt)),
        )

    def counts(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT state, COUNT(*) FROM postings GROUP BY state").fetchall())

    def rows(self) -> list[Row]:
        return [Row(*r) for r in self.conn.execute(
            "SELECT fingerprint, doc_id, state, erp_name, attempts, last_error, reason FROM postings ORDER BY doc_id"
        )]
