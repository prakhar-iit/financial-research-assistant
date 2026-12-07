"""Step: write a human-readable ingest report (counts, merges, outlines) next to the index."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from app.ingest.models import DocumentState, IngestContext


class WriteReport:
    name = "report"

    def __init__(self, path: Path, outline_max_level: int = 2) -> None:
        self.path = path
        self.outline_max_level = outline_max_level

    def run(self, ctx: IngestContext) -> IngestContext:
        lines = ["# Ingest report", ""]
        info = {k: v for k, v in ctx.info.items() if k != "manifest"}
        lines += [f"- {k}: {v}" for k, v in info.items()]
        lines += [f"- step timings (s): " + ", ".join(f"{k} {v:.1f}" for k, v in ctx.timings.items()), ""]
        lines += ["| Filing | Pages | Furniture lines removed | Paragraphs joined | Tables merged | Sections | Chunks | Table chunks | Chunk tokens (median / p95 / max) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for d in ctx.documents:
            s, t = d.stats, d.stats.get("chunk_tokens", {})
            lines.append(
                f"| {d.doc_id} | {s.get('pages')} | {s.get('furniture_lines_removed')} | {s.get('paragraphs_joined')} | "
                f"{len(s.get('tables_merged', []))} | {len(d.sections)} | {s.get('chunks')} | {s.get('table_chunks')} | "
                f"{t.get('median')} / {t.get('p95')} / {t.get('max')} |"
            )
        for d in ctx.documents:
            lines += ["", f"## {d.doc_id}", "", f"Furniture removed (examples): {d.stats.get('furniture_examples')}",
                      f"Tables merged across pages (PDF pages): {d.stats.get('tables_merged')}",
                      f"Section-tree lines dropped: {d.stats.get('tree_dropped')}", "", "Outline:", ""]
            lines += self._outline(d)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(lines) + "\n")
        return ctx

    def _outline(self, doc: DocumentState) -> list[str]:
        children = Counter(s.parent_id for s in doc.sections)
        out = []
        for s in doc.sections:
            if 1 <= s.level <= self.outline_max_level:
                indent = "  " * (s.level - 1)
                out.append(f"{indent}- {s.title} (p.{s.page_start}–{s.page_end}, {children[s.section_id]} sub-sections, chunks {s.first_chunk}–{s.last_chunk})")
        return out
