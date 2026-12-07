"""Step: remove page furniture (running headers, footers, page numbers).

Generic rules, no company-specific patterns:
- a short non-table line at the top or bottom of a page (first/last few lines)
  that repeats there on at least `min_edge_pages` pages, or
- a short non-table line that appears anywhere on more than `min_share` of pages,
- or a bare page number at the top or bottom.
Lines are compared with digits masked, so "Form 10-K | 7" and "| 8" match.
Unit lines such as "(In millions)" are never removed.
"""

from __future__ import annotations

import re
from collections import Counter

from app.ingest.models import DocumentState, IngestContext
from app.ingest.text import plain
from app.pipeline.core import PerDocumentStep

_UNITS = re.compile(r"\bin (millions|billions|thousands)\b", re.I)
_PAGE_NUMBER = re.compile(r"^(page )?#+\.?$|^- ?#+ ?-$")


def _key(line: str) -> str:
    return re.sub(r"\d+", "#", plain(line).lower())


class RemoveFurniture(PerDocumentStep):
    name = "remove_furniture"

    def __init__(self, edge_lines: int = 3, min_edge_pages: int = 3, min_share: float = 0.3, max_len: int = 80) -> None:
        self.edge_lines, self.min_edge_pages, self.min_share, self.max_len = edge_lines, min_edge_pages, min_share, max_len

    def _candidate(self, line: str) -> bool:
        s = line.strip()
        return bool(s) and not s.startswith("|") and len(plain(s)) <= self.max_len and not _UNITS.search(s)

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        anywhere: Counter[str] = Counter()
        at_edge: Counter[str] = Counter()
        mid_page: Counter[str] = Counter()
        for page in doc.pages:
            lines = [l for l in page.splitlines() if l.strip()]
            anywhere.update({_key(l) for l in lines if self._candidate(l)})
            edges = lines[: self.edge_lines] + lines[-self.edge_lines :]
            at_edge.update({_key(l) for l in edges if self._candidate(l)})
            middle = lines[self.edge_lines : -self.edge_lines] if len(lines) > 2 * self.edge_lines else []
            mid_page.update({_key(l) for l in middle if self._candidate(l)})

        min_anywhere = max(3, int(self.min_share * len(doc.pages)))
        # A running header or footer repeats at page edges and never mid-page. A real
        # heading such as "Google Cloud" that happens to start a few pages also appears
        # mid-page somewhere, so it is kept. (Running headers that the extractor places
        # mid-page, e.g. "PART II / Item 8", are dropped by the section-tree step.)
        furniture = {k for k, n in at_edge.items() if n >= self.min_edge_pages and mid_page[k] == 0}
        furniture |= {k for k, n in anywhere.items() if n >= min_anywhere}
        furniture.discard("")

        # Longest first, so "table of contents alphabet inc." is consumed piece by piece.
        pieces = sorted((k for k in furniture if len(k) >= 4), key=len, reverse=True)

        def only_furniture(key: str) -> bool:
            """A line made only of furniture pieces, e.g. two running headers on one line."""
            rest = key
            for piece in pieces:
                rest = rest.replace(piece, " ")
            return rest != key and not re.sub(r"[\W#_]+", "", rest)

        removed: Counter[str] = Counter()
        cleaned = []
        for page in doc.pages:
            lines = page.splitlines()
            nonblank = [i for i, l in enumerate(lines) if l.strip()]
            edge_idx = set(nonblank[: self.edge_lines] + nonblank[-self.edge_lines :])
            keep = []
            for i, line in enumerate(lines):
                if line.strip().startswith("|"):
                    # The extractor sometimes puts a running header into a table row.
                    if only_furniture(_key(line)):
                        removed[_key(line)] += 1
                        continue
                    keep.append(line)
                    continue
                key = _key(line) if self._candidate(line) else None
                if key and (key in furniture or only_furniture(key) or (i in edge_idx and _PAGE_NUMBER.match(key))):
                    removed[key] += 1
                    continue
                keep.append(line)
            cleaned.append("\n".join(keep))
        doc.pages = cleaned
        doc.stats["furniture_lines_removed"] = sum(removed.values())
        doc.stats["furniture_examples"] = [k for k, _ in removed.most_common(6)]
