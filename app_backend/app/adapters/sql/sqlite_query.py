"""Run model-written SQL against financials.db, strictly read-only (DESIGN §9.1).

Three independent locks, so a bypass of one is still caught by another:
1. the file is opened with mode=ro (fixed at open; SQL can't undo it),
2. PRAGMA query_only = ON,
3. an authorizer that allows only reads (denies writes, PRAGMA and ATTACH).
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from app.adapters.sql.sqlite_schema import connect_read_only

# Everything a SELECT / WITH query needs; any other action is denied.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_PROGRESS_EVERY_N_OPS = 10_000

READ_ONLY_MESSAGE = "Only a single read-only SELECT or WITH query is allowed."
NO_ROWS_NOTE = "The query returned no rows. The data may not contain what you asked for; check the filters against the schema."


def _authorize(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


class SQLiteQueryEngine:
    def __init__(self, db_path: Path, *, max_rows: int = 200, timeout_s: float = 5.0) -> None:
        self._db_path = db_path
        self._max_rows = max_rows
        self._timeout_s = timeout_s

    def run(self, sql: str) -> dict[str, Any]:
        """Return {columns, rows, row_count, truncated[, note]} or {error}.
        Errors are returned, not raised, so the agent can fix its query."""
        sql = sql.strip()
        if not sql:
            return {"error": "Empty query."}
        # A fresh connection per call keeps this safe to use from worker threads.
        conn = connect_read_only(self._db_path)
        try:
            conn.set_authorizer(_authorize)
            deadline = time.monotonic() + self._timeout_s
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), _PROGRESS_EVERY_N_OPS)
            try:
                cursor = conn.execute(sql)
                if cursor.description is None:
                    return {"error": READ_ONLY_MESSAGE}
                columns = [d[0] for d in cursor.description]
                fetched = cursor.fetchmany(self._max_rows + 1)
            except sqlite3.ProgrammingError as exc:  # e.g. more than one statement
                return {"error": f"{str(exc).rstrip('.')}. {READ_ONLY_MESSAGE}"}
            except sqlite3.DatabaseError as exc:
                message = str(exc)
                if "not authorized" in message or "readonly" in message:
                    return {"error": READ_ONLY_MESSAGE}
                if message == "interrupted":
                    return {"error": f"Query took longer than {self._timeout_s:g}s and was stopped."}
                return {"error": message}
        finally:
            conn.close()

        truncated = len(fetched) > self._max_rows
        rows = [list(r) for r in fetched[: self._max_rows]]
        result: dict[str, Any] = {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
        if truncated:
            result["note"] = f"Only the first {self._max_rows} rows are shown. Aggregate or filter to see the rest."
        elif not rows:
            result["note"] = NO_ROWS_NOTE
        return result
