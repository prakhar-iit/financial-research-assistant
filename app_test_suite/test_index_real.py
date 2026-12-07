"""Checks on the real index built by `python -m app.ingest` (skipped if it isn't built)."""

from __future__ import annotations

import pytest

from app.core.config import load_settings

settings = load_settings()
lancedb = pytest.importorskip("lancedb")
pytestmark = pytest.mark.skipif(
    not (settings.index_dir / "manifest.json").exists(), reason="index not built (run python -m app.ingest)"
)


@pytest.fixture(scope="module")
def tables():
    db = lancedb.connect(str(settings.index_dir / "lancedb"))
    chunks = db.open_table("chunks").to_arrow().select(
        ["chunk_id", "doc_id", "item", "section_id", "page_start", "page_end", "type", "text"]
    ).to_pylist()
    sections = db.open_table("sections").to_arrow().to_pylist()
    return chunks, sections


@pytest.mark.parametrize("doc_id, categories", [
    ("AAPL-FY2024", 5), ("AAPL-FY2025", 5), ("GOOGL-FY2024", 5), ("GOOGL-FY2025", 5), ("MSFT-FY2024", 7), ("MSFT-FY2025", 7),
])
def test_risk_factor_categories(tables, doc_id, categories):
    _, sections = tables
    item_1a = next(s for s in sections if s["doc_id"] == doc_id and s["level"] == 1 and s["item"] == "1A")
    assert sum(s["parent_id"] == item_1a["section_id"] for s in sections) == categories


def test_apple_business_risks_section_exists(tables):
    _, sections = tables
    assert any(s["doc_id"] == "AAPL-FY2025" and s["title"] == "Business Risks" and s["level"] == 2 for s in sections)


def test_every_chunk_has_an_item_and_no_page_furniture(tables):
    chunks, _ = tables
    assert all(c["item"] for c in chunks)
    leaked = [c["chunk_id"] for c in chunks if "Form 10-K |" in c["text"] or "Table of Contents" in c["text"]]
    assert not leaked, leaked[:5]


def test_msft_table_split_across_pages_63_64_is_one_chunk(tables):
    chunks, _ = tables
    assert any(c["doc_id"] == "MSFT-FY2025" and c["type"] == "table" and (c["page_start"], c["page_end"]) == (63, 64) for c in chunks)
