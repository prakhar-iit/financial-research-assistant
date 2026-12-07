"""Retrieval pipeline: filters, section cap, top-k, and a real LanceDB round trip."""

from __future__ import annotations

import pytest

from app.adapters.filings.lancedb_store import LanceDBStore
from app.core.config import load_settings
from app.pipeline.core import Pipeline
from app.retrieval.models import RetrievalContext, RetrievalRequest
from app.retrieval.pipeline import build_retrieval_pipeline, retrieve
from app.retrieval.steps import SectionCap, TopK, build_where


class FakeEmbedder:
    model, dims = "fake", 4

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        words = text.lower()
        return [float("supply" in words), float("revenue" in words), float("risk" in words), 1.0]


def row(i, company, year, section, text, item="1A"):
    return {
        "chunk_id": f"{company}-c{i}", "doc_id": f"{company}-FY{year}", "company": company, "fiscal_year": year,
        "chunk_index": i, "item": item, "section_id": section, "section_path": ["Item 1A. Risk Factors", section],
        "page_start": i, "page_end": i, "type": "text", "units": "", "caption": "", "text": text,
        "search_text": text, "embed_text": text, "vector": FakeEmbedder().embed_query(text),
    }


@pytest.fixture
def store(tmp_path):
    s = LanceDBStore(tmp_path)
    s.write(
        [
            row(1, "AAPL", 2025, "s1", "supply chain risk single source components"),
            row(2, "AAPL", 2025, "s1", "supply chain risk outsourcing partners"),
            row(3, "AAPL", 2025, "s1", "supply chain risk logistics disruptions"),
            row(4, "AAPL", 2024, "s1", "supply chain risk last year"),
            row(5, "GOOGL", 2025, "s2", "advertising revenue risk", item="7"),
        ],
        [{"section_id": "s1", "doc_id": "AAPL-FY2025", "parent_id": "", "level": 2, "title": "Business Risks",
          "item": "1A", "page_start": 1, "page_end": 3, "first_chunk": 1, "last_chunk": 3}],
        {"chunking_strategy": "test"},
    )
    return s


def test_build_where_validates_values():
    assert build_where(["aapl"], [2025], ["1a"]) == "company IN ('AAPL') AND fiscal_year IN (2025) AND item IN ('1A')"
    assert build_where(None, None, None) is None
    with pytest.raises(ValueError):
        build_where(["AAPL'); DROP"], None, None)


def test_hybrid_search_respects_filters_and_section_cap(store):
    settings = load_settings()
    pipeline = build_retrieval_pipeline(settings, FakeEmbedder(), store)
    hits, timings = retrieve(pipeline, RetrievalRequest("supply chain risk", ["AAPL"], [2025], k=8))
    assert {h.company for h in hits} == {"AAPL"} and {h.fiscal_year for h in hits} == {2025}
    assert len(hits) == 2  # three matching chunks in one section, capped at two
    assert list(timings) == ["embed_query", "hybrid_search", "section_cap", "top_k"]


def test_steps_can_be_inserted_between_cap_and_top_k(store):
    class Reverse:
        name = "reverse"

        def run(self, ctx):
            ctx.candidates = ctx.candidates[::-1]
            return ctx

    settings = load_settings()
    base = build_retrieval_pipeline(settings, FakeEmbedder(), store)
    custom = base.insert_after("section_cap", Reverse())
    assert custom.step_names == ["embed_query", "hybrid_search", "section_cap", "reverse", "top_k"]
    a, _ = retrieve(base, RetrievalRequest("supply chain risk", ["AAPL"], [2025]))
    b, _ = retrieve(custom, RetrievalRequest("supply chain risk", ["AAPL"], [2025]))
    assert [h.chunk_id for h in a] == [h.chunk_id for h in b][::-1]


def test_section_cap_and_top_k_alone():
    from app.retrieval.models import Hit

    hits = [Hit(f"c{i}", "d", "A", 2025, "1A", sec, [], 1, 1, "text", "", "", "", 1.0) for i, sec in enumerate("aaabbc")]
    ctx = Pipeline([SectionCap(2), TopK()]).run(RetrievalContext(RetrievalRequest("q", k=3), candidates=hits))
    assert [h.section_id for h in ctx.results] == ["a", "a", "b"]


def test_rerank_step_reorders_candidates_before_the_section_cap(store):
    class KeywordReranker:
        model = "fake"

        def rerank(self, query, documents):
            return [float("logistics" in d) for d in documents]

    settings = load_settings()
    pipeline = build_retrieval_pipeline(settings, FakeEmbedder(), store, KeywordReranker())
    assert pipeline.step_names == ["embed_query", "hybrid_search", "rerank", "section_cap", "top_k"]
    hits, _ = retrieve(pipeline, RetrievalRequest("supply chain risk", ["AAPL"], [2025], k=8))
    assert "logistics" in hits[0].text and hits[0].score == 1.0
    assert len(hits) == 2  # the section cap still applies after reranking


def test_rerank_sees_table_summaries():
    from app.retrieval.models import Hit
    from app.retrieval.steps import Rerank

    seen = []

    class Recorder:
        model = "fake"

        def rerank(self, query, documents):
            seen.extend(documents)
            return [0.0] * len(documents)

    hit = Hit("c1", "d", "A", 2025, "8", "s", ["Item 8", "Cash flows"], 1, 1, "table", "millions", "", "|a|1|", 0.0,
              summary="Cash flow statement; capital expenditures.")
    Rerank(Recorder()).run(RetrievalContext(RetrievalRequest("capex"), candidates=[hit]))
    assert seen == ["Item 8 › Cash flows\nCash flow statement; capital expenditures.\n|a|1|"]
