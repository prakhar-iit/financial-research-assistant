"""Describe financials.db for the system prompt, read-only.

Lists each table's columns, row count, and the distinct values of short
text columns (tickers, segment and region names) so the model can write
correct filters without guessing. Kept compact because it is part of the
system prompt: surrogate `id` keys are omitted, single-value columns show
that value, and date columns are described rather than enumerated.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_MAX_DISTINCT = 25
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def describe_sqlite_schema(db_path: Path) -> str:
    if not db_path.exists():
        return f"(database not found at {db_path})"
    lines: list[str] = []
    with connect_read_only(db_path) as conn:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        for table in tables:
            (count,) = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
            lines.append(f"### {table} ({count} rows)")
            for _, name, col_type, notnull, _, pk in conn.execute(f'PRAGMA table_info("{table}")'):
                if pk and name.lower() == "id":
                    continue  # surrogate key: never needed to answer a question
                flags = " PK" if pk else (" NOT NULL" if notnull else "")
                desc = f"- {name} {col_type}{flags}"
                if col_type.upper() == "TEXT" and not pk:
                    values = [
                        r[0]
                        for r in conn.execute(
                            f'SELECT DISTINCT "{name}" FROM "{table}" '
                            f'WHERE "{name}" IS NOT NULL ORDER BY 1 LIMIT {_MAX_DISTINCT + 1}'
                        )
                    ]
                    if len(values) == 1:
                        desc += f"  always: {values[0]}"
                    elif values and all(_DATE.match(str(v)) for v in values):
                        desc += "  dates (YYYY-MM-DD)"
                    elif 0 < len(values) <= _MAX_DISTINCT:
                        desc += f"  values: {', '.join(map(str, values))}"
                lines.append(desc)
            lines.append("")
    return "\n".join(lines).strip()
