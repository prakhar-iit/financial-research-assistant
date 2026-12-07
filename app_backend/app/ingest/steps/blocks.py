"""Step: page Markdown -> heading / text / table blocks, each tagged with its page."""

from __future__ import annotations

import re

from app.ingest.models import Block, DocumentState, IngestContext
from app.ingest.text import plain
from app.pipeline.core import PerDocumentStep

_BOLD_LINE = re.compile(r"^\*\*(?!\*).+\*\*$")
_UNDERLINED_LINE = re.compile(r"^<u>.+</u>$")
_LEAD = re.compile(r"^\*\*(?P<bold>[^*]+?)\*\*\s*(?P<rest>\S.*)$", re.S)


def heading_style(line: str) -> str:
    s = line.strip()
    level = len(s) - len(s.lstrip("#"))
    body = s.lstrip("#").strip()
    flags = []
    if "<u>" in body:
        flags.append("underline")
    inner = re.sub(r"<[^>]{1,20}>", "", body)
    if inner.startswith(("**_", "_**")):
        flags.append("bold-italic")
    elif inner.startswith("**"):
        flags.append("bold")
    elif inner.startswith("_"):
        flags.append("italic")
    text = plain(body)
    if text.isupper() and any(c.isalpha() for c in text):
        flags.append("caps")
    return f"h{level} {'+'.join(flags) or 'plain'}"


class ParseBlocks(PerDocumentStep):
    name = "parse_blocks"

    def __init__(self, max_heading_chars: int = 250) -> None:
        self.max_heading_chars = max_heading_chars

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        blocks: list[Block] = []
        for page_no, page in enumerate(doc.pages, start=1):
            para: list[str] = []
            table: list[str] = []

            def flush() -> None:
                if para:
                    blocks.append(self._text_block("\n".join(para), page_no))
                    para.clear()
                if table:
                    blocks.append(Block("table", "\n".join(table), page_no, page_no))
                    table.clear()

            for raw in page.splitlines():
                line = raw.strip()
                if not line:
                    flush()
                elif line.startswith("|"):
                    if para:
                        flush()
                    table.append(line)
                elif line.startswith("#") or self._standalone_heading(line):
                    flush()
                    title = plain(line)
                    if title:
                        blocks.append(Block("heading", line, page_no, page_no, title=title, style=heading_style(line)))
                else:
                    if table:
                        flush()
                    para.append(line)
            flush()
        doc.blocks = blocks
        doc.stats["blocks"] = len(blocks)

    def _standalone_heading(self, line: str) -> bool:
        """A line on its own that is fully bold, fully underlined, or a short ALL-CAPS label."""
        text = plain(line)
        if not text or len(text) > self.max_heading_chars:
            return False
        if _BOLD_LINE.match(line) or _UNDERLINED_LINE.match(line):
            return True
        words = text.split()
        return text.isupper() and 1 <= len(words) <= 12 and any(c.isalpha() for c in text) and not text.endswith(".")

    @staticmethod
    def _text_block(text: str, page: int) -> Block:
        block = Block("text", text, page, page)
        m = _LEAD.match(text)
        if m:
            bold = plain(m["bold"])
            # A bold opening sentence followed by body text reads as a headline.
            if len(bold.split()) >= 4 and bold.rstrip().endswith((".", ":")):
                block.lead_title = bold.rstrip(":")
        return block
