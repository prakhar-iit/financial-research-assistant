"""Step: build the section tree (document -> Item -> headings) from heading styles.

Generic rules (no company-specific patterns):
- Items come from the 10-K form itself: "Item 1A. Risk Factors". Item numbers only
  move forward, so an Item line that repeats the current Item or an earlier one is a
  running header or a cross-reference and is dropped. Bare "PART II" markers and
  table-of-contents pages (pages listing many Items) are dropped too.
- Inside an Item, the style of the first heading becomes level 2; other heading
  styles nest under it at level 3.
- A paragraph that opens with a bold sentence is a headline one level below the
  nearest real heading (headlines are siblings, never nested in each other).
- Every block belongs to the most recent open section, across page breaks.
"""

from __future__ import annotations

import re
from collections import Counter

from app.ingest.models import Block, DocumentState, IngestContext, Section
from app.ingest.text import plain
from app.pipeline.core import PerDocumentStep

ITEM = re.compile(r"^item\s+(\d{1,2})([a-c]?)\s*[.:\-–—]?\s*(.*)$", re.I)
PART = re.compile(r"^part\s+[ivx]+\b[.:]?\s*$", re.I)
_PART_PREFIX = re.compile(r"^part\s+[ivx]+\b[.:]?\s*(?=item\b)", re.I)
_UNITS_ONLY = re.compile(r"^\(?\s*(in|dollars in|amounts in)\s+(millions|billions|thousands)", re.I)


def _item_key(m: re.Match) -> tuple[int, str]:
    return int(m[1]), m[2].upper()


class BuildSectionTreeByStyle(PerDocumentStep):
    name = "build_section_tree"

    def __init__(self, toc_min_items: int = 5, max_title_chars: int = 200) -> None:
        self.toc_min_items = toc_min_items
        self.max_title_chars = max_title_chars

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        toc_pages = self._toc_pages(doc.blocks)
        toc_last = self._last_item_heading_per_page(doc.blocks, toc_pages)
        counter = iter(range(10**6))
        new_id = lambda: f"{doc.doc_id}-s{next(counter):03d}"  # noqa: E731

        root = Section(new_id(), doc.doc_id, None, 0, f"{doc.company_name} FY{doc.fiscal_year} 10-K", "", 1, 1)
        sections = [root]
        stack: list[tuple[Section, bool]] = [(root, False)]  # (section, is_headline)
        current_item: tuple[int, str] | None = None
        level2_style: str | None = None
        kept: list[Block] = []
        dropped = Counter()

        def open_section(level: int, title: str, item: str, page: int, headline: bool = False) -> Section:
            while stack and (stack[-1][0].level >= level or (headline and stack[-1][1])):
                stack.pop()
            parent = stack[-1][0]
            sec = Section(new_id(), doc.doc_id, parent.section_id, level, title[: self.max_title_chars], item, page, page)
            sections.append(sec)
            stack.append((sec, headline))
            return sec

        for block in doc.blocks:
            title = block.title if block.kind == "heading" else (plain(block.text) if self._short(block) else "")
            # "PART I Item 1A" (a running header) is an Item line with a Part prefix.
            item_match = ITEM.match(_PART_PREFIX.sub("", title)) if title else None

            if title and PART.match(title):
                dropped["part_marker"] += 1
                continue
            if item_match:
                # On a contents page only the last Item heading can be real (the body may start there).
                if block.page in toc_pages and not (block.kind == "heading" and id(block) in toc_last):
                    dropped["table_of_contents"] += 1
                    continue
                key = _item_key(item_match)
                has_title = any(c.isalpha() for c in item_match[3])
                if current_item is not None and key <= current_item or not has_title:
                    dropped["repeated_item_line"] += 1
                    continue
                current_item, level2_style = key, None
                item_code = f"{key[0]}{key[1]}"
                open_section(1, title, item_code, block.page)
                block.kind = "heading"
                block.title = title
            elif block.kind == "heading" and not _UNITS_ONLY.match(block.title):
                if current_item is None:
                    open_section(1, "Front matter", "front", block.page)
                    current_item = (0, "")
                # Compare emphasis only: the same category style can come out at different
                # font-size levels ("h0 underline+caps" vs "h5 underline+caps").
                emphasis = block.style.split(" ", 1)[-1]
                if level2_style is None:
                    level2_style = emphasis
                open_section(2 if emphasis == level2_style else 3, block.title, self._item(stack), block.page)
            elif block.kind == "heading":
                block.kind = "text"  # a units line such as "(In millions)" is content, not a heading
            elif block.lead_title and current_item is not None:
                parent_level = next(s.level for s, is_headline in reversed(stack) if not is_headline)
                open_section(parent_level + 1, block.lead_title, self._item(stack), block.page, headline=True)

            if current_item is None and stack[-1][0] is root:
                open_section(1, "Front matter", "front", block.page)
                current_item = (0, "")
            block.section_id = stack[-1][0].section_id
            kept.append(block)

        self._set_page_ends(sections, kept)
        doc.blocks = kept
        doc.sections = sections
        doc.stats["sections_by_level"] = dict(sorted(Counter(s.level for s in sections).items()))
        doc.stats["tree_dropped"] = dict(dropped)

    def _toc_pages(self, blocks: list[Block]) -> set[int]:
        """A table-of-contents page lists many different Items at line (or cell) starts;
        body pages only mention Items mid-sentence or repeat the current one."""
        per_page: dict[int, set[tuple[int, str]]] = {}
        for b in blocks:
            if b.kind == "heading":
                lines = [b.title]
            elif b.kind == "table":
                lines = [cell for line in b.text.splitlines() for cell in plain(line).split("|")[:3]]
            else:
                lines = plain(b.text).split("\n")
            for line in lines:
                m = ITEM.match(line.strip())
                if m:
                    per_page.setdefault(b.page, set()).add(_item_key(m))
        return {p for p, keys in per_page.items() if len(keys) >= self.toc_min_items}

    @staticmethod
    def _last_item_heading_per_page(blocks: list[Block], pages: set[int]) -> set[int]:
        last: dict[int, Block] = {}
        for b in blocks:
            if b.page in pages and b.kind == "heading" and ITEM.match(b.title):
                last[b.page] = b
        return {id(b) for b in last.values()}

    @staticmethod
    def _short(block: Block) -> bool:
        return block.kind == "text" and len(block.text) <= 150 and "\n" not in block.text.strip()

    @staticmethod
    def _item(stack: list[tuple[Section, bool]]) -> str:
        return next((s.item for s, _ in reversed(stack) if s.item), "")

    @staticmethod
    def _set_page_ends(sections: list[Section], blocks: list[Block]) -> None:
        by_id = {s.section_id: s for s in sections}
        for b in blocks:
            sec = by_id.get(b.section_id)
            while sec is not None:
                sec.page_end = max(sec.page_end, b.page_end)
                sec = by_id.get(sec.parent_id) if sec.parent_id else None
