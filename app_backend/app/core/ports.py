"""Ports: the interfaces the application core depends on.

Concrete adapters live in app/adapters and are wired in app/bootstrap.py.
The SDK's own Model and Session types are used on purpose: the Agents SDK is
our framework, not a boundary we expect to swap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from agents import Model, Session

from .events import AgentEvent


class ModelProvider(Protocol):
    def get_model(self, name: str) -> Model: ...


class SessionFactory(Protocol):
    def get_session(self, conversation_id: str) -> Session: ...


@dataclass
class RunRecord:
    """One row per question, written after every run."""

    run_id: str
    conversation_id: str
    question: str
    model: str
    status: str  # ok | max_turns | error
    answer: str | None
    latency_ms: int
    turns: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    events: list[AgentEvent] = field(default_factory=list)
    ttft_ms: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)  # see app/agent/metrics.py


class TraceSink(Protocol):
    def record(self, run: RunRecord) -> None: ...


class Embedder(Protocol):
    model: str
    dims: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class TableSummarizer(Protocol):
    version: str  # model + prompt version, part of the cache key

    def summarize(self, context: str, table: str) -> str:
        """A short description of a table in words, without numbers."""
        ...


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, in the documents' order."""
        ...


class ChunkStore(Protocol):
    """Where indexed chunks live (DESIGN §9.2). Rows are plain dicts so the store
    doesn't depend on ingestion types."""

    def write(self, chunks: list[dict[str, Any]], sections: list[dict[str, Any]], manifest: dict[str, Any]) -> None: ...

    def hybrid_search(self, text: str, vector: list[float], where: str | None, limit: int) -> list[dict[str, Any]]: ...

    def manifest(self) -> dict[str, Any]: ...

    def filings(self) -> list[dict[str, Any]]: ...

    def section(self, section_id: str) -> dict[str, Any] | None: ...

    def child_sections(self, section_id: str) -> list[dict[str, Any]]: ...

    def section_chunks(self, doc_id: str, first: int, last: int) -> list[dict[str, Any]]: ...


class SQLEngine(Protocol):
    """Runs one read-only query. Returns {columns, rows, row_count, truncated[, note]}
    or {error}; never raises for a bad query."""

    def run(self, sql: str) -> dict[str, Any]: ...
