"""query_sql: the agent writes SQLite, this tool checks and runs it (DESIGN §9.1, design A)."""

from __future__ import annotations

import asyncio
import json

from agents import FunctionTool, function_tool

from app.core.ports import SQLEngine

QUERY_SQL_DESCRIPTION = """Run one read-only SQLite query against the financial database and return the rows.

Write a single SELECT or WITH query using the tables and columns in the database schema. \
Filter with company_ticker and fiscal_year. Do arithmetic (differences, ratios, growth, sums) \
in SQL rather than by hand. Money columns are raw USD.

Returns JSON {columns, rows, row_count, truncated}, plus a note when no rows matched or rows \
were cut. On a bad query it returns {error}: fix the query and call again."""


def query_sql(engine: SQLEngine) -> FunctionTool:
    """Build the `query_sql` tool around a read-only SQL engine."""
    @function_tool(name_override="query_sql", description_override=QUERY_SQL_DESCRIPTION)
    async def run_query(sql: str) -> str:
        """
        Args:
            sql: One SQLite SELECT or WITH statement.
        """
        # sqlite3 is blocking; keep the event loop free for other requests.
        result = await asyncio.to_thread(engine.run, sql)
        return json.dumps(result, default=str)

    return run_query
