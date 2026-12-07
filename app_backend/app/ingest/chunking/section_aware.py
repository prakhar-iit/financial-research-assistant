"""First chunking strategy: chunks never cross a section boundary.

- Text: paragraphs are packed up to `target_tokens`; a paragraph longer than
  `max_tokens` is split at sentence ends. When a section needs several chunks,
  the next chunk repeats the previous chunk's last short paragraph (overlap).
- Tables: always their own chunk, with the caption line before them and their
  units. A table over `table_max_tokens` is split by rows, repeating the header.
- A section that holds only headings (e.g. a category heading followed at once by
  its first sub-heading) produces no chunk; its title is in its children's paths.
"""

from __future__ import annotations

import re
from itertools import groupby

from app.ingest.chunking.base import section_path
from app.ingest.models import Block, Chunk, DocumentState
from app.ingest.text import TABLE_SEPARATOR, estimate_tokens, plain

_UNITS = re.compile(r"\bin\s+(millions|billions|thousands)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


class SectionAwareChunker:
    name = "section_aware_v1"

    def __init__(
        self,
        target_tokens: int = 450,
        max_tokens: int = 650,
        table_max_tokens: int = 1200,
        overlap_max_tokens: int = 120,
        caption_max_words: int = 40,
        lead_in_max_tokens: int = 80,
    ) -> None:
        self.lead_in_max_tokens = lead_in_max_tokens
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.table_max_tokens = table_max_tokens
        self.overlap_max_tokens = overlap_max_tokens
        self.caption_max_words = caption_max_words

    def chunk(self, doc: DocumentState) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section_id, run in groupby(doc.blocks, key=lambda b: b.section_id):
            blocks = list(run)
            if all(b.kind == "heading" for b in blocks):
                continue
            path = section_path(doc, section_id)
            item = next((s.item for s in doc.sections if s.section_id == section_id), "")
            chunks.extend(self._chunk_section(doc, section_id, item, path, blocks))
        return chunks

    def _chunk_section(self, doc, section_id, item, path, blocks: list[Block]) -> list[Chunk]:
        out: list[Chunk] = []
        buffer: list[tuple[str, int, int, bool]] = []  # (text, page_start, page_end, is_heading)

        def make(text: str, start: int, end: int, kind: str = "text", units: str = "", caption: str = "") -> Chunk:
            return Chunk(
                chunk_id="", doc_id=doc.doc_id, company=doc.company, fiscal_year=doc.fiscal_year,
                chunk_index=-1, item=item, section_id=section_id, section_path=path,
                page_start=start, page_end=end, type=kind, text=text, units=units, caption=caption,
            )

        def flush(keep_overlap: bool) -> None:
            if not any(not h for _, _, _, h in buffer):
                return  # headings only: nothing worth a chunk yet
            text = "\n\n".join(t for t, _, _, _ in buffer)
            out.append(make(text, min(p for _, p, _, _ in buffer), max(p for _, _, p, _ in buffer)))
            last = buffer[-1]
            buffer.clear()
            if keep_overlap and not last[3] and estimate_tokens(last[0]) <= self.overlap_max_tokens:
                buffer.append(last)

        for i, block in enumerate(blocks):
            if block.kind == "table":
                caption = self._caption(blocks, i, path)
                units = self._units(blocks, i, caption)
                # A short lead-in ("The following table presents ... (in millions):") goes
                # with its table instead of becoming a tiny chunk of its own.
                lead, lead_start = "", block.page
                if buffer and self._tokens(buffer) <= self.lead_in_max_tokens:
                    lead = "\n\n".join(t for t, _, _, _ in buffer)
                    lead_start = min(p for _, p, _, _ in buffer)
                    buffer.clear()
                else:
                    flush(keep_overlap=False)
                for n, part in enumerate(self._split_table(block.text)):
                    intro = lead if n == 0 and lead else caption
                    text = f"{intro}\n\n{part}" if intro else part
                    start = lead_start if n == 0 else block.page
                    out.append(make(text, start, block.page_end, "table", units, caption))
                continue
            piece = f"**{block.title}**" if block.kind == "heading" else block.text
            for sub in self._split_long(piece):
                if buffer and self._tokens(buffer) + estimate_tokens(sub) > self.target_tokens:
                    flush(keep_overlap=True)
                buffer.append((sub, block.page, block.page_end, block.kind == "heading"))
        flush(keep_overlap=False)
        return out

    @staticmethod
    def _tokens(buffer) -> int:
        return sum(estimate_tokens(t) for t, _, _, _ in buffer)

    def _split_long(self, text: str) -> list[str]:
        if estimate_tokens(text) <= self.max_tokens:
            return [text]
        parts, current = [], ""
        for sentence in _SENTENCE.split(text):
            if current and estimate_tokens(current + " " + sentence) > self.target_tokens:
                parts.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            parts.append(current)
        return parts

    def _split_table(self, table: str) -> list[str]:
        lines = table.splitlines()
        if estimate_tokens(table) <= self.table_max_tokens:
            return [table]
        sep = next((i for i, l in enumerate(lines[:4]) if TABLE_SEPARATOR.match(l.strip())), 0)
        header, body = lines[: sep + 1], lines[sep + 1 :]
        parts, current = [], []
        for row in body:
            if current and estimate_tokens("\n".join(header + current + [row])) > self.table_max_tokens:
                parts.append("\n".join(header + current))
                current = []
            current.append(row)
        if current:
            parts.append("\n".join(header + current))
        return parts

    def _caption(self, blocks: list[Block], i: int, path: list[str]) -> str:
        """The short line just before the table, else the section title."""
        if i > 0 and blocks[i - 1].kind in ("text", "heading"):
            prev = blocks[i - 1].title or plain(blocks[i - 1].text)
            if len(prev.split()) <= self.caption_max_words:
                return prev
        return path[-1] if path else ""

    @staticmethod
    def _units(blocks: list[Block], i: int, caption: str) -> str:
        nearby = [caption] + [plain(b.text) for b in blocks[max(0, i - 2) : i]] + blocks[i].text.splitlines()[:4]
        for text in nearby:
            m = _UNITS.search(text)
            if m:
                return m[1].lower()
        return ""
