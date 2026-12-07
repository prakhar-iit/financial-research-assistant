"""Retrieval steps: embed query -> hybrid search -> [rerank] -> section cap -> top-k.
The reranker is optional (build_retrieval_pipeline(..., reranker=...))."""

from __future__ import annotations

import re

from app.core.ports import ChunkStore, Embedder, Reranker
from app.retrieval.models import Hit, RetrievalContext

_TICKER = re.compile(r"^[A-Z.]{1,10}$")
_ITEM = re.compile(r"^(\d{1,2}[A-C]?|front)$")


def build_where(companies: list[str] | None, fiscal_years: list[int] | None, items: list[str] | None) -> str | None:
    """Filter values are validated before they reach the query string."""
    clauses = []
    if companies:
        tickers = [c.upper() for c in companies]
        if not all(_TICKER.match(t) for t in tickers):
            raise ValueError(f"invalid company filter: {companies}")
        clauses.append("company IN (" + ", ".join(f"'{t}'" for t in tickers) + ")")
    if fiscal_years:
        clauses.append("fiscal_year IN (" + ", ".join(str(int(y)) for y in fiscal_years) + ")")
    if items:
        codes = [i.upper() if i.lower() != "front" else "front" for i in items]
        if not all(_ITEM.match(c) for c in codes):
            raise ValueError(f"invalid item filter: {items}")
        clauses.append("item IN (" + ", ".join(f"'{c}'" for c in codes) + ")")
    return " AND ".join(clauses) or None


class EmbedQuery:
    name = "embed_query"

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def run(self, ctx: RetrievalContext) -> RetrievalContext:
        # A caller searching several filings embeds the query once and passes the vector in.
        if ctx.query_vector is None:
            ctx.query_vector = self.embedder.embed_query(ctx.request.query)
        return ctx


class HybridSearch:
    """One LanceDB query: BM25 on search_text + vector search, merged by rank fusion,
    with filters applied before ranking."""

    name = "hybrid_search"

    def __init__(self, store: ChunkStore, candidates: int = 40) -> None:
        self.store = store
        self.candidates = candidates

    def run(self, ctx: RetrievalContext) -> RetrievalContext:
        r = ctx.request
        where = build_where(r.companies, r.fiscal_years, r.items)
        rows = self.store.hybrid_search(r.query, ctx.query_vector, where, self.candidates)
        ctx.candidates = [Hit.from_row(row) for row in rows]
        return ctx


class Rerank:
    """Re-score the hybrid-search candidates with a cross-encoder and sort by that score.
    Runs before the section cap, so the cap keeps each section's best hits."""

    name = "rerank"

    def __init__(self, reranker: Reranker) -> None:
        self.reranker = reranker

    def run(self, ctx: RetrievalContext) -> RetrievalContext:
        if not ctx.candidates:
            return ctx
        # Tables carry their LLM summary, so the reranker can tell what the grid of numbers is about.
        docs = [" › ".join(h.section_path) + "\n" + (f"{h.summary}\n" if h.summary else "") + h.text
                for h in ctx.candidates]
        scores = self.reranker.rerank(ctx.request.query, docs)
        ctx.usage["rerank_docs"] = len(docs)
        ctx.usage["rerank_tokens_est"] = (sum(map(len, docs)) + len(ctx.request.query) * len(docs)) // 4
        for hit, score in zip(ctx.candidates, scores):
            hit.score = score
        ctx.candidates = sorted(ctx.candidates, key=lambda h: h.score, reverse=True)
        return ctx


class SectionCap:
    """At most `max_per_section` hits per section, so one long section can't fill the list."""

    name = "section_cap"

    def __init__(self, max_per_section: int = 2) -> None:
        self.max_per_section = max_per_section

    def run(self, ctx: RetrievalContext) -> RetrievalContext:
        seen: dict[str, int] = {}
        kept = []
        for hit in ctx.candidates:
            seen[hit.section_id] = seen.get(hit.section_id, 0) + 1
            if seen[hit.section_id] <= self.max_per_section:
                kept.append(hit)
        ctx.candidates = kept
        return ctx


class TopK:
    name = "top_k"

    def run(self, ctx: RetrievalContext) -> RetrievalContext:
        ctx.results = ctx.candidates[: ctx.request.k]
        return ctx
