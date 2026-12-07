"""Chunking is a strategy (DESIGN §9.2): the Chunk step delegates to one of these."""

from __future__ import annotations

from typing import Protocol

from app.ingest.models import Chunk, DocumentState


class ChunkingStrategy(Protocol):
    name: str  # recorded in the index manifest and in evaluation results

    def chunk(self, doc: DocumentState) -> list[Chunk]:
        """Turn a document's blocks (with section ids) into chunks, in reading order.
        The Chunk step assigns chunk ids and indexes afterwards."""
        ...


def section_path(doc: DocumentState, section_id: str) -> list[str]:
    """Titles from the Item down to `section_id` (the document root is left out)."""
    by_id = {s.section_id: s for s in doc.sections}
    path, sec = [], by_id.get(section_id)
    while sec is not None and sec.level > 0:
        path.append(sec.title)
        sec = by_id.get(sec.parent_id) if sec.parent_id else None
    return path[::-1]
