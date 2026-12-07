"""Tool registry. Each tool lives in its own module under app/tools and is
listed here; the agent only sees the list."""

from __future__ import annotations

from agents import Tool

from app.core.ports import SQLEngine
from app.tools.filings import FilingTools
from app.tools.sql import query_sql


def get_tools(*, sql_engine: SQLEngine, filing_tools: FilingTools | None = None) -> list[Tool]:
    tools: list[Tool] = [query_sql(sql_engine)]
    if filing_tools is not None:
        tools += filing_tools.as_tools()  # search_filings, read_section
    return tools
