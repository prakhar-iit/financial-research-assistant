"""Unit tests for the generic ingestion rules, on small hand-made Markdown pages."""

from __future__ import annotations

from pathlib import Path

from app.ingest.chunking.section_aware import SectionAwareChunker
from app.ingest.models import DocumentState, IngestContext
from app.ingest.steps.blocks import ParseBlocks
from app.ingest.steps.chunk import Chunk
from app.ingest.steps.contextualize import ContextualizeWithSectionPath
from app.ingest.steps.furniture import RemoveFurniture
from app.ingest.steps.merge import MergeAcrossPages
from app.ingest.steps.tree import BuildSectionTreeByStyle
from app.pipeline.core import Pipeline


def make_doc(pages: list[str]) -> DocumentState:
    return DocumentState(Path("X_FY2025_10-K.pdf"), "X-FY2025", "X", "X Corp.", 2025, pages=pages)


def run(doc: DocumentState, *steps) -> DocumentState:
    Pipeline(steps).run(IngestContext(documents=[doc]))
    return doc


def body(n: int) -> str:
    # Real body lines are unique, also once digits are masked.
    letters = "abcdefghijklmnopqrstuvwxyz"
    return "\n".join(f"Body line {letters[n % 26]}{letters[i]} about operations." for i in range(8))


def test_running_header_and_page_numbers_are_removed_but_real_headings_kept():
    pages = [f"Example Corp. | 2025 Form 10-K | {n}\n\n{body(n)}\n\n{n}" for n in range(1, 21)]
    # "Google Cloud"-style heading: starts several pages but also appears mid-page elsewhere.
    for n in (1, 3):
        pages[n] = f"Example Corp. | 2025 Form 10-K | {n + 1}\n\n# **Cloud**\n\n{body(90 + n)}\n\n{n + 1}"
    pages[2] = f"Example Corp. | 2025 Form 10-K | 3\n\n{body(98)}\n\n# **Cloud**\n\n{body(97)}\n\n3"
    pages[4] = f"Example Corp. | 2025 Form 10-K | 5\n\n# **Cloud**\n\n{body(96)}\n\n5"
    doc = run(make_doc(pages), RemoveFurniture(min_edge_pages=3))
    text = "\n".join(doc.pages)
    assert "Form 10-K" not in text
    assert not any(line.strip().isdigit() for line in text.splitlines())
    assert text.count("# **Cloud**") == 4


def test_paragraph_split_across_pages_is_joined():
    doc = run(make_doc(["Our policies may harm our", "business and results."]), ParseBlocks(), MergeAcrossPages())
    assert [b.text for b in doc.blocks] == ["Our policies may harm our business and results."]
    assert (doc.blocks[0].page, doc.blocks[0].page_end) == (1, 2)


def test_table_continuation_merges_but_new_table_with_header_does_not():
    t1 = "|Contracts|2025|2024|\n|---|---|---|\n|FX purchased|1,492|1,492|"
    cont = "|FX sold|43,307|31,793|\n|---|---|---|\n|Equity|5,434|4,016|"
    new = "||**2025**|**2024**|\n|---|---|---|\n|Leases|7.8|7.6|"
    doc = run(make_doc([t1, cont, new]), ParseBlocks(), MergeAcrossPages())
    tables = [b for b in doc.blocks if b.kind == "table"]
    assert len(tables) == 2
    assert "FX sold" in tables[0].text and (tables[0].page, tables[0].page_end) == (1, 2)
    separators = [l for l in tables[0].text.splitlines() if set(l) <= set("|-")]
    assert len(separators) == 1  # the bogus separator of the continuation is dropped


def test_section_tree_from_styles_items_and_bold_leads():
    page = "\n\n".join([
        "## **Item 1. Business**", "We sell things.",
        "# **ITEM 1A. RISK FACTORS**",
        "# **Business Risks**", "# **_We depend on suppliers._**", "Supplier text.",
        "### <u>PART I</u> Item 1A",  # running header the extractor put mid-page
        "# **_We face competition._**", "Competition text.",
        "# **Financial Risks**",
        "**Our stock price may be volatile.** Prices move a lot.",
    ])
    doc = run(make_doc([page]), ParseBlocks(), MergeAcrossPages(), BuildSectionTreeByStyle())
    by_title = {s.title: s for s in doc.sections}
    ids = {s.section_id: s for s in doc.sections}
    assert [s.item for s in doc.sections if s.level == 1] == ["1", "1A"]
    assert by_title["Business Risks"].level == 2 and by_title["Financial Risks"].level == 2
    assert by_title["We depend on suppliers."].level == 3
    assert ids[by_title["We face competition."].parent_id].title == "Business Risks"
    lead = by_title["Our stock price may be volatile."]
    assert ids[lead.parent_id].title == "Financial Risks"
    assert "PART I" not in " ".join(s.title for s in doc.sections)


def test_chunks_stay_in_sections_and_tables_take_their_lead_in():
    page = "\n\n".join([
        "# **ITEM 7. MD&A**",
        "# **Revenues**",
        "The following table presents revenues (in millions):",
        "||**2024**|**2025**|\n|---|---|---|\n|Search|$ 198,084|$ 224,532|\n|YouTube ads|36,147|40,367|",
        "# **Costs**", "Costs grew because of depreciation.",
    ])
    doc = run(make_doc([page]), ParseBlocks(), MergeAcrossPages(), BuildSectionTreeByStyle(),
              Chunk(SectionAwareChunker()), ContextualizeWithSectionPath())
    tables = [c for c in doc.chunks if c.type == "table"]
    assert len(tables) == 1 and tables[0].units == "millions"
    assert tables[0].text.startswith("**Revenues**")  # heading + lead-in folded into the table chunk
    assert "Columns: 2024; 2025" in tables[0].embed_text and "YouTube ads" in tables[0].embed_text
    texts = [c for c in doc.chunks if c.type == "text"]
    assert [c.section_path[-1] for c in texts] == ["Costs"]
    assert texts[0].search_text.startswith("X Corp. (X) FY2025 10-K › ITEM 7. MD&A › Costs")
    revenues = next(s for s in doc.sections if s.title == "Revenues")
    assert (revenues.first_chunk, revenues.last_chunk) == (tables[0].chunk_index, tables[0].chunk_index)


def test_long_table_is_split_with_header_repeated():
    rows = "\n".join(f"|Row {i}|{i},000|{i},500|" for i in range(400))
    page = "# **ITEM 8. STATEMENTS**\n\n# **Balance**\n\n||**2025**|**2024**|\n|---|---|---|\n" + rows
    doc = run(make_doc([page]), ParseBlocks(), MergeAcrossPages(), BuildSectionTreeByStyle(),
              Chunk(SectionAwareChunker(table_max_tokens=300)))
    parts = [c for c in doc.chunks if c.type == "table"]
    assert len(parts) > 1 and all("|**2025**|**2024**|" in p.text for p in parts)


class FakeSummarizer:
    version = "fake-v1"

    def __init__(self) -> None:
        self.calls = 0

    def summarize(self, context, table):
        self.calls += 1
        return f"Revenue by product. Analysts call this capex. Context: {context.split(' › ')[-1]}"


def test_table_summaries_feed_search_and_embedding_and_are_cached(tmp_path):
    from app.ingest.steps.summarize import SummarizeTables

    page = "\n\n".join([
        "# **ITEM 7. MD&A**", "# **Revenues**",
        "||**2024**|**2025**|\n|---|---|---|\n|Search|$ 198,084|$ 224,532|",
        "# **Costs**", "Costs grew because of depreciation.",
    ])
    summarizer = FakeSummarizer()
    steps = lambda: (ParseBlocks(), MergeAcrossPages(), BuildSectionTreeByStyle(), Chunk(SectionAwareChunker()),  # noqa: E731
                     SummarizeTables(summarizer, tmp_path), ContextualizeWithSectionPath())
    doc = run(make_doc([page]), *steps())
    table = next(c for c in doc.chunks if c.type == "table")
    text = next(c for c in doc.chunks if c.type == "text")
    assert table.summary.startswith("Revenue by product") and text.summary == ""
    assert "capex" in table.search_text and "capex" in table.embed_text and "Columns:" in table.embed_text
    assert summarizer.calls == 1
    run(make_doc([page]), *steps())  # same tables again: served from the cache
    assert summarizer.calls == 1


def test_strip_numbers_keeps_item_and_note_references():
    from app.adapters.llm.table_summarizer import strip_numbers

    out = strip_numbers("Net sales for 2025 were $416,161 or 48 %, see Note 13 and Item 1A.")
    assert "416" not in out and "2025" not in out and "48" not in out
    assert "Note 13" in out and "Item 1A" in out
