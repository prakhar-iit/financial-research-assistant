"""Steps: embed the chunks, then write chunks, sections and manifest to the store."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from datetime import datetime, timezone

from app.core.ports import ChunkStore, Embedder
from app.ingest.models import IngestContext


class Embed:
    name = "embed"

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def run(self, ctx: IngestContext) -> IngestContext:
        chunks = [c for d in ctx.documents for c in d.chunks]
        vectors = self.embedder.embed_documents([c.embed_text for c in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.vector = vector
        ctx.info["embedding_model"] = self.embedder.model
        ctx.info["embedding_dims"] = self.embedder.dims
        ctx.info["embedding_tokens"] = getattr(self.embedder, "tokens_used", None)
        return ctx


class WriteIndex:
    name = "write_index"

    def __init__(self, store: ChunkStore, pipeline_steps: list[str] | None = None) -> None:
        self.store = store
        self.pipeline_steps = pipeline_steps or []

    def run(self, ctx: IngestContext) -> IngestContext:
        chunks, sections = [], []
        for doc in ctx.documents:
            for c in doc.chunks:
                row = asdict(c)
                row["fiscal_year"] = int(row["fiscal_year"])
                chunks.append(row)
            sections.extend(asdict(s) | {"parent_id": s.parent_id or ""} for s in doc.sections)
        manifest = {
            **ctx.info,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pipeline": self.pipeline_steps,
            "documents": {
                d.doc_id: {"file": d.path.name, "sha256": hashlib.sha256(d.path.read_bytes()).hexdigest()}
                for d in ctx.documents
            },
            "chunks": len(chunks),
            "sections": len(sections),
        }
        self.store.write(chunks, sections, manifest)
        ctx.info["manifest"] = manifest
        return ctx
