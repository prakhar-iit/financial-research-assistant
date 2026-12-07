"""Step: give every chunk the text that search sees.

- `search_text` (keyword index): a header line with company, year and section
  path, then (for tables) the LLM summary, then the chunk text.
- `embed_text` (embedding): the same header, then the text. For tables, the LLM
  summary plus the caption, units and row/column labels instead of the numbers,
  because grids of numbers make poor embeddings.
"""

from __future__ import annotations

from app.ingest.models import Chunk, DocumentState, IngestContext
from app.ingest.text import is_header_row, table_rows
from app.pipeline.core import PerDocumentStep


def header(doc: DocumentState, chunk: Chunk) -> str:
    return " › ".join([f"{doc.company_name} ({doc.company}) FY{doc.fiscal_year} 10-K", *chunk.section_path])


class ContextualizeWithSectionPath(PerDocumentStep):
    name = "contextualize"

    def __init__(self, max_labels: int = 60) -> None:
        self.max_labels = max_labels

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        for chunk in doc.chunks:
            head = header(doc, chunk)
            summary = f"{chunk.summary}\n" if chunk.type == "table" and chunk.summary else ""
            chunk.search_text = f"{head}\n{summary}{chunk.text}"
            chunk.embed_text = f"{head}\n{summary + self._table_summary(chunk) if chunk.type == 'table' else chunk.text}"

    def _table_summary(self, chunk: Chunk) -> str:
        rows = table_rows(chunk.text)
        # Leading header rows (e.g. "Year Ended December 31," then "2024 | 2025") form the columns.
        n_header = 0
        while n_header < len(rows) and is_header_row(rows[n_header]):
            n_header += 1
        width = max((len(r) for r in rows), default=0)
        columns = []
        for col in range(1, width):
            label = " ".join(r[col] for r in rows[:n_header] if col < len(r) and r[col])
            if label:
                columns.append(label)
        labels = [r[0] for r in rows[n_header:] if r and r[0]][: self.max_labels]
        parts = [f"Table: {chunk.caption}" if chunk.caption else "Table"]
        if chunk.units:
            parts.append(f"Amounts in {chunk.units}")
        if columns:
            parts.append("Columns: " + "; ".join(columns))
        if labels:
            parts.append("Rows: " + "; ".join(labels))
        return "\n".join(parts)
