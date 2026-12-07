"""Data passed between ingestion steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Block:
    """One heading, paragraph or table, in reading order."""

    kind: str  # heading | text | table
    text: str  # Markdown as extracted
    page: int  # 1-based PDF page where it starts
    page_end: int
    title: str = ""  # headings: plain text without Markdown
    style: str = ""  # headings: style signature, e.g. "h1 bold-italic"
    lead_title: str = ""  # text: a bold opening sentence that acts as a headline
    section_id: str = ""  # set by the section-tree step


@dataclass
class Section:
    section_id: str
    doc_id: str
    parent_id: str | None
    level: int  # 0 document, 1 Item, 2+ headings inside an Item
    title: str
    item: str  # "1A", "7", ... or "front" before the first Item
    page_start: int
    page_end: int
    first_chunk: int = -1
    last_chunk: int = -1


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    fiscal_year: int
    chunk_index: int
    item: str
    section_id: str
    section_path: list[str]
    page_start: int
    page_end: int
    type: str  # text | table
    text: str
    units: str = ""  # tables: "millions", "billions", ...
    caption: str = ""  # tables: the line that introduces the table
    summary: str = ""  # tables: LLM description without numbers (search, embedding, rerank only)
    search_text: str = ""  # indexed by keyword search
    embed_text: str = ""  # sent to the embedding model
    vector: list[float] | None = None


@dataclass
class DocumentState:
    path: Path
    doc_id: str  # e.g. AAPL-FY2025
    company: str  # ticker
    company_name: str
    fiscal_year: int
    pages: list[str] = field(default_factory=list)  # Markdown per page
    blocks: list[Block] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)  # per-step counts for the report


@dataclass
class IngestContext:
    documents: list[DocumentState] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)  # pipeline-wide facts for the manifest
