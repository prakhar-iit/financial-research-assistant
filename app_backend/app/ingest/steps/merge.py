"""Step: undo page breaks that split one paragraph or one table in two.

- Paragraph: the last block on page N is text that doesn't end a sentence, and
  the first block on page N+1 is text starting in lowercase -> join them.
- Table: the last block on page N and the first on page N+1 are tables with the
  same column count, and the second has no header row of its own -> merge.
"""

from __future__ import annotations

from app.ingest.models import Block, DocumentState, IngestContext
from app.ingest.text import TABLE_SEPARATOR, column_count, is_header_row, plain, table_rows
from app.pipeline.core import PerDocumentStep

_SENTENCE_END = (".", "?", "!", ":", ";", ")", '"', "”", "’")


class MergeAcrossPages(PerDocumentStep):
    name = "merge_across_pages"

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        out: list[Block] = []
        joined, merged = 0, []
        seen_pages: set[int] = set()
        for block in doc.blocks:
            first_on_page = block.page not in seen_pages
            seen_pages.add(block.page)
            prev = out[-1] if out else None
            crosses = prev is not None and first_on_page and block.page == prev.page_end + 1
            if crosses and prev.kind == "text" and block.kind == "text" and self._continues(prev, block):
                prev.text = f"{prev.text} {block.text}"
                prev.page_end = block.page_end
                joined += 1
                continue
            if crosses and prev.kind == "table" and block.kind == "table" and self._table_continues(prev, block):
                body = [l for l in block.text.splitlines() if not TABLE_SEPARATOR.match(l.strip())]
                prev.text = prev.text + "\n" + "\n".join(body)
                merged.append(f"{prev.page}-{block.page_end}")
                prev.page_end = block.page_end
                continue
            out.append(block)
        doc.blocks = out
        doc.stats["paragraphs_joined"] = joined
        doc.stats["tables_merged"] = merged

    @staticmethod
    def _continues(prev: Block, nxt: Block) -> bool:
        tail = plain(prev.text).rstrip()
        head = plain(nxt.text).lstrip()
        return bool(tail) and bool(head) and not tail.endswith(_SENTENCE_END) and head[0].islower()

    @staticmethod
    def _table_continues(prev: Block, nxt: Block) -> bool:
        rows = table_rows(nxt.text)
        return bool(rows) and column_count(prev.text) == column_count(nxt.text) and not is_header_row(rows[0])
