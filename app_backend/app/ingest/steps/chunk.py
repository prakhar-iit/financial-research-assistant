"""Step: chunk each document with a pluggable ChunkingStrategy, then number the
chunks and record each section's contiguous chunk range."""

from __future__ import annotations

from app.ingest.chunking.base import ChunkingStrategy
from app.ingest.models import DocumentState, IngestContext
from app.ingest.text import estimate_tokens
from app.pipeline.core import PerDocumentStep


class Chunk(PerDocumentStep):
    name = "chunk"

    def __init__(self, strategy: ChunkingStrategy) -> None:
        self.strategy = strategy

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        doc.chunks = self.strategy.chunk(doc)
        for i, chunk in enumerate(doc.chunks):
            chunk.chunk_index = i
            chunk.chunk_id = f"{doc.doc_id}-c{i:04d}"
        self._set_section_ranges(doc)
        sizes = sorted(estimate_tokens(c.text) for c in doc.chunks)
        doc.stats["chunks"] = len(doc.chunks)
        doc.stats["table_chunks"] = sum(c.type == "table" for c in doc.chunks)
        doc.stats["chunk_tokens"] = {
            "min": sizes[0], "median": sizes[len(sizes) // 2], "p95": sizes[int(0.95 * (len(sizes) - 1))], "max": sizes[-1]
        } if sizes else {}
        ctx.info["chunking_strategy"] = self.strategy.name

    @staticmethod
    def _set_section_ranges(doc: DocumentState) -> None:
        """A section's chunks are its own plus all descendants', which are contiguous."""
        by_id = {s.section_id: s for s in doc.sections}
        for chunk in doc.chunks:
            sec = by_id.get(chunk.section_id)
            while sec is not None:
                if sec.first_chunk < 0:
                    sec.first_chunk = chunk.chunk_index
                sec.last_chunk = chunk.chunk_index
                sec = by_id.get(sec.parent_id) if sec.parent_id else None
