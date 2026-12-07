"""Small text helpers shared by ingestion steps."""

from __future__ import annotations

import re

_MARKUP = re.compile(r"<[^>]{1,20}>|[*_#`]")  # HTML-ish tags (<u>, <mark>, <br>) and emphasis
_SPACES = re.compile(r"\s+")
TABLE_SEPARATOR = re.compile(r"^\|(\s*:?-{2,}:?\s*\|)+\s*$")


def plain(text: str) -> str:
    """Markdown line -> plain text (no emphasis, underline or heading marks)."""
    text = text.replace("\xa0", " ").replace("<br>", " ")
    return _SPACES.sub(" ", _MARKUP.sub("", text)).strip()


def estimate_tokens(text: str) -> int:
    """Rough token count (~1.3 tokens per word for English filings)."""
    return int(len(text.split()) * 1.3) + 1


def table_rows(table: str) -> list[list[str]]:
    """Markdown table -> rows of plain cell text (separator lines skipped)."""
    rows = []
    for line in table.splitlines():
        line = line.strip()
        if not line.startswith("|") or TABLE_SEPARATOR.match(line):
            continue
        inner = line[1:-1] if line.endswith("|") else line[1:]  # keep an empty first cell: "||2025|2024|"
        rows.append([plain(c) for c in inner.split("|")])
    return rows


def column_count(table: str) -> int:
    rows = table_rows(table)
    return len(rows[0]) if rows else 0


_NUMERIC = re.compile(r"^[\s$()%,.\-–—\d]+$")


def is_header_row(cells: list[str]) -> bool:
    """A header row has an empty label cell, or no numeric values in its other cells."""
    if not cells:
        return False
    if not cells[0]:
        return True
    others = [c for c in cells[1:] if c]
    return bool(others) and not any(_NUMERIC.match(c) for c in others)
