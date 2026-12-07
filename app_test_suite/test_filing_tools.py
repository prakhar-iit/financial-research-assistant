"""search_filings and read_section on a small LanceDB index with a fake embedder."""

from __future__ import annotations

import json

import pytest

from app.adapters.filings.lancedb_store import LanceDBStore
from app.core.config import load_settings
from app.retrieval.pipeline import build_retrieval_pipeline
from app.tools.filings import FilingTools


class CountingEmbedder:
    model, dims = "fake", 3

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.calls += 1
        return self._vec(text)

    @staticmethod
    def _vec(text):
        t = text.lower()
        return [float("supplier" in t), float("competition" in t), 1.0]


def chunk(doc, i, section, text, page, kind="text"):
    company, year = doc.split("-FY")
    return {
        "chunk_id": f"{doc}-c{i:04d}", "doc_id": doc, "company": company, "fiscal_year": int(year),
        "chunk_index": i, "item": "1A", "section_id": section, "section_path": ["Item 1A. Risk Factors", section],
        "page_start": page, "page_end": page, "type": kind, "units": "", "caption": "", "text": text,
        "search_text": text, "embed_text": text, "vector": CountingEmbedder._vec(text),
    }


def section(doc, sid, parent, level, title, first, last, p1, p2):
    return {"section_id": f"{doc}-s{sid:03d}", "doc_id": doc, "parent_id": f"{doc}-s{parent:03d}" if parent is not None else "",
            "level": level, "title": title, "item": "1A" if level else "", "page_start": p1, "page_end": p2,
            "first_chunk": first, "last_chunk": last}


@pytest.fixture
def tools(tmp_path):
    store = LanceDBStore(tmp_path)
    chunks, sections = [], []
    for doc in ("AAPL-FY2025", "MSFT-FY2025", "AAPL-FY2024"):
        s = lambda n: f"{doc}-s{n:03d}"  # noqa: E731
        chunks += [
            chunk(doc, 0, s(2), "**We depend on suppliers.**\n\nSupplier text one.\n\nShared paragraph.", 10),
            chunk(doc, 1, s(2), "Shared paragraph.\n\nSupplier text two.", 10),  # repeats the previous last paragraph
            chunk(doc, 2, s(3), "**We face competition.**\n\nCompetition text.", 11),
        ]
        sections += [
            section(doc, 0, None, 0, f"{doc} 10-K", 0, 2, 1, 20),
            section(doc, 1, 0, 1, "Item 1A. Risk Factors", 0, 2, 10, 11),
            section(doc, 2, 1, 2, "We depend on suppliers.", 0, 1, 10, 10),
            section(doc, 3, 1, 2, "We face competition.", 2, 2, 11, 11),
        ]
    store.write(chunks, sections, {"chunking_strategy": "test"})
    embedder = CountingEmbedder()
    settings = load_settings()
    return FilingTools(build_retrieval_pipeline(settings, embedder, store), embedder, store, k=8, section_max_tokens=4000), embedder


def test_search_runs_once_per_filing_and_embeds_once(tools):
    ft, embedder = tools
    out = ft.search("supplier risk", ["aapl", "MSFT"], [2025])
    assert [r["filing"] for r in out["results"]] == ["AAPL FY2025 10-K", "MSFT FY2025 10-K"]
    assert all(r["hits"] for r in out["results"])
    assert embedder.calls == 1
    hit = out["results"][0]["hits"][0]
    assert set(hit) >= {"section_id", "section", "pages", "type", "text"} and hit["pages"] == "p.10"


def test_search_filters_are_optional_and_validated(tools):
    ft, _ = tools
    assert len(ft.search("competition")["results"]) == 3  # no filters: every filing
    assert [r["filing"] for r in ft.search("competition", ["AAPL"])["results"]] == ["AAPL FY2024 10-K", "AAPL FY2025 10-K"]
    assert "Unknown company" in ft.search("x", ["IBM"])["error"]
    assert "No filing matches" in ft.search("x", ["AAPL"], [2023])["error"]
    assert "error" in ft.search("   ")
    assert "invalid item" in ft.search("x", ["AAPL"], None, ["1A'; --"])["error"]
    assert ft.search("x", ["AAPL"], [2025], ["Item 1A"])["results"]  # "Item 1A" is accepted as "1A"


def test_read_section_joins_chunks_without_overlap(tools):
    ft, _ = tools
    out = ft.read_section("AAPL-FY2025-s001")
    assert out["section"] == "Item 1A. Risk Factors" and out["pages"] == "p.10-11"
    assert out["text"].count("Shared paragraph.") == 1
    assert out["text"].index("Supplier text two.") < out["text"].index("Competition text.")
    assert "error" in ft.read_section("AAPL-FY2025-s999") and "error" in ft.read_section("nonsense")


def test_read_section_returns_subsections_when_too_long(tools):
    ft, _ = tools
    ft.section_max_tokens = 5
    out = ft.read_section("AAPL-FY2025-s001")
    assert out["too_long"] and "text" not in out
    assert [s["title"] for s in out["subsections"]] == ["We depend on suppliers.", "We face competition."]
    root = ft.read_section("AAPL-FY2025-s000")  # the outline also lists the headings one level down
    assert root["subsections"][0]["contains"] == ["We depend on suppliers.", "We face competition."]
    leaf = ft.read_section("AAPL-FY2025-s002")  # no sub-sections: first part, marked truncated
    assert leaf["truncated"] and leaf["text"]


def test_tools_return_json_strings(tools):
    ft, _ = tools
    search_tool, read_tool = ft.as_tools()
    assert (search_tool.name, read_tool.name) == ("search_filings", "read_section")
    assert set(search_tool.params_json_schema["properties"]) == {"query", "companies", "fiscal_years", "items"}
    assert json.loads(json.dumps(ft.search("supplier", ["AAPL"], [2025])))


@pytest.mark.asyncio
async def test_search_tool_reports_retrieval_usage_to_the_run(tools):
    from agents.tool_context import ToolContext

    from app.agent.metrics import RUN_USAGE

    ft, _ = tools
    search_tool, read_tool = ft.as_tools()
    usage: dict = {}
    token = RUN_USAGE.set(usage)
    try:
        ctx = ToolContext(context=None, tool_name="search_filings", tool_call_id="c1", tool_arguments="{}")
        await search_tool.on_invoke_tool(ctx, json.dumps({"query": "supplier", "companies": ["AAPL", "MSFT"], "fiscal_years": [2025], "items": None}))
        ctx = ToolContext(context=None, tool_name="read_section", tool_call_id="c2", tool_arguments="{}")
        await read_tool.on_invoke_tool(ctx, json.dumps({"section_id": "AAPL-FY2025-s001"}))
    finally:
        RUN_USAGE.reset(token)
    assert usage["searches"] == 1 and usage["filings_searched"] == 2 and usage["hits_returned"] >= 2
    assert usage["sections_read"] == 1 and "hybrid_search_ms" in usage


@pytest.mark.asyncio
async def test_repeat_and_budget_guards_apply_within_one_run(tools):
    from agents.tool_context import ToolContext

    from app.agent.metrics import RUN_TOOL_STATE, RUN_USAGE

    ft, _ = tools
    ft.max_searches = 2
    search_tool, read_tool = ft.as_tools()
    ctx = ToolContext(context=None, tool_name="t", tool_call_id="c", tool_arguments="{}")
    args = lambda q: json.dumps({"query": q, "companies": ["AAPL"], "fiscal_years": [2025], "items": None})  # noqa: E731
    usage: dict = {}
    tokens = (RUN_USAGE.set(usage), RUN_TOOL_STATE.set({}))
    try:
        first = json.loads(await search_tool.on_invoke_tool(ctx, args("supplier")))
        repeat = json.loads(await search_tool.on_invoke_tool(ctx, args("Supplier ")))  # same search, normalised
        second = json.loads(await search_tool.on_invoke_tool(ctx, args("competition")))
        over = json.loads(await search_tool.on_invoke_tool(ctx, args("revenue")))
        read1 = json.loads(await read_tool.on_invoke_tool(ctx, json.dumps({"section_id": "AAPL-FY2025-s001"})))
        read2 = json.loads(await read_tool.on_invoke_tool(ctx, json.dumps({"section_id": "AAPL-FY2025-s001"})))
    finally:
        RUN_USAGE.reset(tokens[0])
        RUN_TOOL_STATE.reset(tokens[1])
    assert "results" in first and "results" in second
    assert "already ran" in repeat["note"] and "limit" in over["note"]
    assert "text" in read1 and "Already read" in read2["note"]
    assert usage["repeat_searches_skipped"] == 1 and usage["search_limit_hits"] == 1 and usage["repeat_reads_skipped"] == 1
    # Outside a run there are no guards.
    assert "results" in json.loads(await search_tool.on_invoke_tool(ctx, args("supplier")))


def test_heading_without_text_falls_back_to_following_siblings(tmp_path):
    store = LanceDBStore(tmp_path)
    doc = "AAPL-FY2025"
    chunks = [chunk(doc, 0, f"{doc}-s002", "Commercial paper text.", 44),
              chunk(doc, 1, f"{doc}-s003", "Term debt text.", 45),
              chunk(doc, 2, f"{doc}-s004", "Equity text.", 46)]
    sections = [section(doc, 0, None, 0, "Doc", 0, 2, 1, 50),
                section(doc, 1, 0, 2, "Note 9 – Debt", -1, -1, 44, 44),
                section(doc, 2, 0, 2, "Commercial Paper", 0, 0, 44, 44),
                section(doc, 3, 0, 2, "Term Debt", 1, 1, 44, 45),
                section(doc, 4, 0, 2, "Note 10 – Equity", 2, 2, 46, 46)]
    store.write(chunks, sections, {})
    ft = FilingTools(None, None, store)
    out = ft.read_section(f"{doc}-s001")
    assert "Commercial paper text." in out["text"] and "Term debt text." in out["text"]
    assert "Equity text." not in out["text"]  # stops at the next "Note" heading
    assert out["pages"] == "p.44-45" and "Commercial Paper; Term Debt" in out["note"]
