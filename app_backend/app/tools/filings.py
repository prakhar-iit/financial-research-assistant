"""search_filings and read_section: the agent's tools for the 10-K filings (DESIGN §9.1).

- search_filings runs the retrieval pipeline once per matching filing, so every
  requested company gets results (one combined search let one company crowd out
  the others). Both filters are optional; leaving one out searches all values.
- read_section returns a section's full text. When it is longer than the token
  budget it returns the section's sub-sections instead, so the agent reads the
  parts it needs.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agents import FunctionTool, function_tool

from app.agent.metrics import RUN_TOOL_STATE, add_run_usage
from app.core.ports import ChunkStore, Embedder
from app.ingest.text import estimate_tokens, plain
from app.pipeline.core import Pipeline
from app.retrieval.models import Hit, RetrievalContext, RetrievalRequest

SEARCH_FILINGS_DESCRIPTION = """Search the 10-K filings (Apple AAPL, Microsoft MSFT, Alphabet GOOGL; fiscal years 2024 and 2025) \
and return the most relevant passages (the top 3 per filing, after reranking).

Write a short, focused query for one information need, using the filing's own wording where you can \
(for example "purchases of property and equipment" rather than "capex"). Filter with companies (tickers) \
and fiscal_years; leaving a filter out searches all of its values. Each filing is searched separately, \
so asking for several companies returns results for each one. Optionally narrow to 10-K Items, e.g. \
["1A"] for risk factors, ["7"] for MD&A, ["8"] for financial statements and notes.

Returns JSON {results: [{filing, hits: [{section_id, section, pages, type, units, text}]}]}. \
Cite the filing and pages of what you use. To read a whole section (for example every risk in a \
category), pass a hit's section_id to read_section."""

READ_SECTION_DESCRIPTION = """Read one section of a 10-K in full, by the section_id from a search_filings hit \
(or from a sub-section list returned by this tool).

Returns JSON {filing, section_id, section, pages, text}. If the section is too long to return at once, \
it returns {too_long: true, subsections: [{section_id, title, pages, tokens, contains}]} instead, \
where `contains` lists the headings inside each sub-section. Those headings may already answer a \
"list all ..." question; read only the sub-sections whose detail you need."""

_SECTION_ID = re.compile(r"^[A-Z.]{1,10}-FY\d{4}-s\d{3,}$")
_ITEM_PREFIX = re.compile(r"^\s*item\s+", re.I)


def filing_label(doc_id: str) -> str:
    ticker, year = doc_id.split("-FY")
    return f"{ticker} FY{year} 10-K"


def page_label(start: int, end: int) -> str:
    return f"p.{start}" if start == end else f"p.{start}-{end}"


class FilingTools:
    def __init__(self, pipeline: Pipeline, embedder: Embedder, store: ChunkStore,
                 *, k: int = 3, section_max_tokens: int = 4000, max_searches: int = 10) -> None:
        self.pipeline, self.embedder, self.store = pipeline, embedder, store
        self.k, self.section_max_tokens, self.max_searches = k, section_max_tokens, max_searches
        self._pool = ThreadPoolExecutor(max_workers=6)  # one search (and rerank call) per filing

    # --- search_filings -------------------------------------------------
    def search(self, query: str, companies: list[str] | None = None, fiscal_years: list[int] | None = None,
               items: list[str] | None = None) -> dict[str, Any]:
        return self._search(query, companies, fiscal_years, items)[0]

    def _search(self, query: str, companies: list[str] | None, fiscal_years: list[int] | None,
                items: list[str] | None) -> tuple[dict[str, Any], dict[str, float]]:
        """The tool result, plus retrieval usage for the run's metrics."""
        usage: dict[str, float] = {"searches": 1}
        query = (query or "").strip()
        if not query:
            return {"error": "query is empty: describe what to look for."}, usage
        filings = self.store.filings()
        known = sorted({f["company"] for f in filings})
        wanted = {c.strip().upper() for c in companies or [] if c and c.strip()}
        unknown = wanted - set(known)
        if unknown:
            return {"error": f"Unknown company ticker(s) {sorted(unknown)}. Use one of {known}."}, usage
        years = {int(y) for y in fiscal_years or []}
        targets = [f for f in filings if (not wanted or f["company"] in wanted) and (not years or f["fiscal_year"] in years)]
        if not targets:
            available = ", ".join(filing_label(f["doc_id"]) for f in filings)
            return {"error": f"No filing matches companies={sorted(wanted)} fiscal_years={sorted(years)}. Available: {available}."}, usage
        item_codes = [_ITEM_PREFIX.sub("", i).strip() for i in items or [] if i and i.strip()] or None

        # Split the hit budget between filings, but give each at least 3.
        per_filing = max(3, self.k // len(targets))
        started = time.perf_counter()
        vector = self.embedder.embed_query(query)
        usage["embed_ms"] = 1000 * (time.perf_counter() - started)
        usage["embed_tokens_est"] = len(query) // 4 + 25  # query plus the embedding instruction

        def one(f: dict[str, Any]) -> RetrievalContext:
            request = RetrievalRequest(query, [f["company"]], [f["fiscal_year"]], item_codes, k=per_filing)
            return self.pipeline.run(RetrievalContext(request=request, query_vector=vector))

        try:  # filings are searched (and reranked) in parallel
            contexts = list(self._pool.map(one, targets))
        except ValueError as exc:  # invalid item filter
            return {"error": str(exc)}, usage
        usage["filings_searched"] = len(targets)
        usage["hits_returned"] = sum(len(c.results) for c in contexts)
        for c in contexts:  # summed over filings; filings run in parallel, so wall time is lower
            for step, seconds in c.timings.items():
                if step != "embed_query":
                    usage[f"{step}_ms"] = usage.get(f"{step}_ms", 0) + 1000 * seconds
            for key, value in c.usage.items():
                usage[key] = usage.get(key, 0) + value
        results = [{"filing": filing_label(f["doc_id"]), "hits": [self._hit(h) for h in c.results]}
                   for f, c in zip(targets, contexts)]
        out: dict[str, Any] = {"results": results}
        if all(not r["hits"] for r in results):
            out["note"] = "No passages matched. Try other wording or remove the items filter."
        return out, usage

    @staticmethod
    def _hit(h: Hit) -> dict[str, Any]:
        hit = {"section_id": h.section_id, "section": " › ".join(h.section_path),
               "pages": page_label(h.page_start, h.page_end), "type": h.type, "text": h.text}
        if h.units:
            hit["units"] = h.units
        return hit

    # --- read_section ---------------------------------------------------
    def read_section(self, section_id: str) -> dict[str, Any]:
        section_id = (section_id or "").strip()
        sec = self.store.section(section_id) if _SECTION_ID.match(section_id) else None
        if sec is None:
            return {"error": f"Unknown section_id {section_id!r}. Use a section_id from search_filings or from a sub-section list."}
        base = {"filing": filing_label(sec["doc_id"]), "section_id": section_id,
                "section": " › ".join(self._path(sec)), "pages": page_label(sec["page_start"], sec["page_end"])}
        chunks = self.store.section_chunks(sec["doc_id"], sec["first_chunk"], sec["last_chunk"])
        children = self.store.child_sections(section_id)
        fallback_note = ""
        if not chunks:
            # A heading with no text of its own and no children: the heading tree probably
            # missed its sub-headings (they came out as siblings). Read the siblings that
            # follow it, up to the next heading of the same kind ("Note 9" -> "Note 10").
            followers = self._following_siblings(sec)
            if followers:
                chunks = self.store.section_chunks(sec["doc_id"], followers[0]["first_chunk"],
                                                   max(f["last_chunk"] for f in followers))
                children = followers
                base["pages"] = page_label(min(f["page_start"] for f in followers), max(f["page_end"] for f in followers))
                fallback_note = (f"No text directly under this heading; showing the {len(followers)} section(s) that follow it: "
                                 + "; ".join(f["title"] for f in followers) + ".")
        text = self._join(chunks, section_id)
        tokens = estimate_tokens(text)
        if tokens <= self.section_max_tokens:
            if not text:
                return base | {"text": "", "note": "This section has no text of its own."}
            return base | {"text": text} | ({"note": fallback_note} if fallback_note else {})

        if children:
            def child_tokens(c: dict[str, Any]) -> int:
                return sum(estimate_tokens(ch["text"]) for ch in chunks if c["first_chunk"] <= ch["chunk_index"] <= c["last_chunk"])

            return base | {
                "too_long": True, "tokens": tokens,
                "note": f"About {tokens} tokens, more than the {self.section_max_tokens} limit. Read the sub-sections you need.",
                "subsections": [self._outline_entry(c, child_tokens(c)) for c in children if c["first_chunk"] >= 0],
            }
        # A single long section without sub-sections: return the first part.
        words = text.split(" ")
        cut = " ".join(words[: int(self.section_max_tokens / 1.3)])
        return base | {"text": cut, "truncated": True,
                       "note": f"Only the first ~{self.section_max_tokens} of ~{tokens} tokens are shown; use search_filings for the rest."}

    def _following_siblings(self, sec: dict[str, Any], max_gap_pages: int = 3) -> list[dict[str, Any]]:
        """Sections after `sec` under the same parent, until the next heading that starts
        with the same word (e.g. the next "Note ..."), skipping ones without text."""
        if not sec["parent_id"]:
            return []
        siblings = self.store.child_sections(sec["parent_id"])
        ids = [s["section_id"] for s in siblings]
        if sec["section_id"] not in ids:
            return []
        kind = (sec["title"].split() or [""])[0].lower()
        out: list[dict[str, Any]] = []
        for s in siblings[ids.index(sec["section_id"]) + 1:]:
            if kind and (s["title"].split() or [""])[0].lower() == kind:
                break  # the next heading of the same kind starts a new unit
            if s["page_start"] > sec["page_end"] + max_gap_pages:
                break
            if s["first_chunk"] >= 0:
                out.append(s)
        return out

    def _outline_entry(self, sec: dict[str, Any], tokens: int) -> dict[str, Any]:
        """A sub-section plus the titles one level below it, so a list of headings (for
        example every risk factor in a category) needs no further reads."""
        entry = {"section_id": sec["section_id"], "title": sec["title"],
                 "pages": page_label(sec["page_start"], sec["page_end"]), "tokens": tokens}
        inner = [c["title"] for c in self.store.child_sections(sec["section_id"]) if c["first_chunk"] >= 0]
        if inner:
            entry["contains"] = inner
        return entry

    def _path(self, sec: dict[str, Any]) -> list[str]:
        path = []
        while sec is not None and sec["level"] > 0:
            path.append(sec["title"])
            sec = self.store.section(sec["parent_id"]) if sec["parent_id"] else None
        return path[::-1]

    def _join(self, chunks: list[dict[str, Any]], section_id: str) -> str:
        """Chunks in order, without the paragraph each text chunk repeats from the previous
        one, and with a heading line where a sub-section starts."""
        parts: list[str] = []
        prev_paragraphs: list[str] = []
        current = section_id
        for ch in chunks:
            paragraphs = [p for p in ch["text"].split("\n\n") if p.strip()]
            if prev_paragraphs and paragraphs and ch["type"] == "text" and paragraphs[0] == prev_paragraphs[-1]:
                paragraphs = paragraphs[1:]  # chunk overlap
            if ch["section_id"] != current:
                current = ch["section_id"]
                sub = self.store.section(current)
                if sub and paragraphs and not plain(paragraphs[0]).startswith(plain(sub["title"])[:40]):
                    parts.append(f"## {sub['title']}")
            parts.extend(paragraphs)
            prev_paragraphs = paragraphs or prev_paragraphs
        return "\n\n".join(parts)

    def _search_guard(self, query: str, companies: list[str] | None, fiscal_years: list[int] | None,
                      items: list[str] | None) -> dict[str, Any] | None:
        """Within one agent run: an exact repeat of a search, or a search past the budget,
        returns a note instead of results (no-op outside a run)."""
        state = RUN_TOOL_STATE.get()
        if state is None:
            return None
        key = json.dumps([(query or "").strip().lower(), sorted(c.upper() for c in companies or []),
                          sorted(int(y) for y in fiscal_years or []), sorted(items or [])])
        done = state.setdefault("searches", set())
        if key in done:
            add_run_usage(repeat_searches_skipped=1)
            return {"note": "This exact search already ran for this question; its results are above. "
                            "Try different wording or use what you have."}
        if len(done) >= self.max_searches:
            add_run_usage(search_limit_hits=1)
            return {"note": f"Search limit for this question reached ({self.max_searches}). "
                            "Answer from the evidence gathered so far, and say what is missing."}
        done.add(key)
        return None

    # --- SDK tools --------------------------------------------------------
    def as_tools(self) -> list[FunctionTool]:
        @function_tool(name_override="search_filings", description_override=SEARCH_FILINGS_DESCRIPTION)
        async def search_filings(query: str, companies: list[str] | None = None,
                                 fiscal_years: list[int] | None = None, items: list[str] | None = None) -> str:
            """
            Args:
                query: What to look for, short and specific.
                companies: Tickers to search (AAPL, MSFT, GOOGL); null searches all three.
                fiscal_years: Fiscal years to search (2024, 2025); null searches both.
                items: Optional 10-K Items to restrict to, e.g. ["1A"] or ["7", "8"].
            """
            guard = self._search_guard(query, companies, fiscal_years, items)
            if guard:
                return json.dumps(guard)
            out, usage = await asyncio.to_thread(self._search, query, companies, fiscal_years, items)
            add_run_usage(**usage)
            return json.dumps(out)

        @function_tool(name_override="read_section", description_override=READ_SECTION_DESCRIPTION)
        async def read_section(section_id: str) -> str:
            """
            Args:
                section_id: A section_id from search_filings or from a sub-section list.
            """
            state = RUN_TOOL_STATE.get()
            if state is not None:
                read = state.setdefault("sections_read", set())
                if section_id.strip() in read:
                    add_run_usage(repeat_reads_skipped=1)
                    return json.dumps({"section_id": section_id, "note": "Already read earlier for this question; use that text."})
                read.add(section_id.strip())
            out = await asyncio.to_thread(self.read_section, section_id)
            add_run_usage(sections_read=1, section_outlines=int(bool(out.get("too_long"))))
            return json.dumps(out)

        return [search_filings, read_section]
