"""Data passed between retrieval steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalRequest:
    query: str
    companies: list[str] | None = None  # tickers, e.g. ["AAPL"]
    fiscal_years: list[int] | None = None
    items: list[str] | None = None  # 10-K Items, e.g. ["1A", "7"]
    k: int = 8


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    company: str
    fiscal_year: int
    item: str
    section_id: str
    section_path: list[str]
    page_start: int
    page_end: int
    type: str
    units: str
    caption: str
    text: str
    score: float
    summary: str = ""  # tables: LLM description used for reranking; not shown to the agent

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Hit:
        return cls(**{f: row.get(f) for f in cls.__dataclass_fields__})


@dataclass
class RetrievalContext:
    request: RetrievalRequest
    query_vector: list[float] | None = None
    candidates: list[Hit] = field(default_factory=list)
    results: list[Hit] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, float] = field(default_factory=dict)  # e.g. rerank documents and estimated tokens
