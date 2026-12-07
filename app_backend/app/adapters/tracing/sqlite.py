"""TraceSink adapter: one row per run in a `runs` table of app_state.db."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from app.core.ports import RunRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    question        TEXT NOT NULL,
    model           TEXT NOT NULL,
    status          TEXT NOT NULL,
    answer          TEXT,
    latency_ms      INTEGER NOT NULL,
    turns           INTEGER NOT NULL,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    cached_tokens   INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    events_json     TEXT NOT NULL,
    ttft_ms         INTEGER,
    metrics_json    TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS runs_by_conversation ON runs(conversation_id, created_at);
"""

# Columns added after the first version; older databases get them on startup.
_ADDED_COLUMNS = {
    "cached_tokens": "INTEGER NOT NULL DEFAULT 0",
    "reasoning_tokens": "INTEGER NOT NULL DEFAULT 0",
    "ttft_ms": "INTEGER",
    "metrics_json": "TEXT NOT NULL DEFAULT '{}'",
}


class SQLiteTraceSink:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            existing = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
            for name, decl in _ADDED_COLUMNS.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {decl}")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, timeout=10)

    def record(self, run: RunRecord) -> None:
        events = [{"type": e.type, **e.to_dict()} for e in run.events]
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, conversation_id, question, model, status,"
                " answer, latency_ms, turns, input_tokens, output_tokens, cached_tokens,"
                " reasoning_tokens, events_json, ttft_ms, metrics_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run.run_id,
                    run.conversation_id,
                    run.question,
                    run.model,
                    run.status,
                    run.answer,
                    run.latency_ms,
                    run.turns,
                    run.input_tokens,
                    run.output_tokens,
                    run.cached_tokens,
                    run.reasoning_tokens,
                    json.dumps(events, default=str),
                    run.ttft_ms,
                    json.dumps(run.metrics, default=str),
                ),
            )
