"""The one place that assembles the ingestion pipeline. To change a step, swap
its entry here (or use Pipeline.replace / insert_after on the result)."""

from __future__ import annotations

from app.adapters.sql.sqlite_schema import connect_read_only
from app.core.config import Settings
from app.core.ports import ChunkStore, Embedder, TableSummarizer
from app.ingest.chunking.base import ChunkingStrategy
from app.ingest.chunking.section_aware import SectionAwareChunker
from app.ingest.steps.blocks import ParseBlocks
from app.ingest.steps.chunk import Chunk
from app.ingest.steps.contextualize import ContextualizeWithSectionPath
from app.ingest.steps.extract import ExtractPagesPyMuPDF4LLM
from app.ingest.steps.furniture import RemoveFurniture
from app.ingest.steps.index import Embed, WriteIndex
from app.ingest.steps.load import LoadDocuments
from app.ingest.steps.merge import MergeAcrossPages
from app.ingest.steps.report import WriteReport
from app.ingest.steps.summarize import SummarizeTables
from app.ingest.steps.tree import BuildSectionTreeByStyle
from app.pipeline.core import Pipeline


def company_names(settings: Settings):
    """Company names come from the data (financials.db), not from code."""

    def load() -> dict[str, str]:
        if not settings.financials_db.exists():
            return {}
        with connect_read_only(settings.financials_db) as conn:
            return dict(conn.execute("SELECT ticker, name FROM companies"))

    return load


def build_structure_pipeline(settings: Settings, chunking: ChunkingStrategy | None = None,
                             table_summarizer: TableSummarizer | None = None) -> Pipeline:
    """Everything up to and including contextualize. No writes; the only API calls are
    the optional table summaries (cached)."""
    pipeline = Pipeline(
        [
            LoadDocuments(settings.pdf_dir, company_names(settings)),
            ExtractPagesPyMuPDF4LLM(settings.cache_dir),
            RemoveFurniture(),
            ParseBlocks(),
            MergeAcrossPages(),
            BuildSectionTreeByStyle(),
            Chunk(chunking or SectionAwareChunker()),
            ContextualizeWithSectionPath(),
        ]
    )
    if table_summarizer is not None:
        pipeline = pipeline.insert_after("chunk", SummarizeTables(table_summarizer, settings.cache_dir))
    return pipeline


def build_ingest_pipeline(
    settings: Settings, embedder: Embedder, store: ChunkStore, chunking: ChunkingStrategy | None = None,
    table_summarizer: TableSummarizer | None = None,
) -> Pipeline:
    structure = build_structure_pipeline(settings, chunking, table_summarizer)
    names = structure.step_names + ["embed", "write_index", "report"]
    return Pipeline(
        [
            *structure.steps,
            Embed(embedder),
            WriteIndex(store, pipeline_steps=names),
            WriteReport(settings.index_dir / "ingest_report.md"),
        ]
    )
