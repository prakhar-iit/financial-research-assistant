"""ChunkStore adapter: LanceDB, embedded (a folder on disk, no server).

Tables: `chunks` (text, metadata, vector, keyword index on `search_text`) and
`sections` (the heading tree with contiguous chunk ranges). `manifest.json`
records how the index was built.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import lancedb
import numpy as np
from lancedb.index import FTS

CHUNK_COLUMNS = [
    "chunk_id", "doc_id", "company", "fiscal_year", "chunk_index", "item", "section_id",
    "section_path", "page_start", "page_end", "type", "units", "caption", "text", "summary",
]
# Characters the full-text query parser treats as syntax.
_FTS_SYNTAX = re.compile(r"[^\w\s$%.,'-]")
_DOC_ID = re.compile(r"^[A-Z.]{1,10}-FY\d{4}$")
SECTION_CHUNK_COLUMNS = ["chunk_index", "section_id", "page_start", "page_end", "type", "units", "text"]


class LanceDBStore:
    def __init__(self, index_dir: Path) -> None:
        self._dir = index_dir
        self._db = lancedb.connect(str(index_dir / "lancedb"))
        self._chunks = None
        self._sections: dict[str, dict[str, Any]] | None = None
        self._children: dict[str, list[str]] = {}

    def write(self, chunks: list[dict[str, Any]], sections: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        rows = [{**c, "vector": np.asarray(c["vector"], dtype=np.float32)} for c in chunks]
        table = self._db.create_table("chunks", rows, mode="overwrite")
        table.create_index("search_text", config=FTS(), replace=True)
        self._db.create_table("sections", sections, mode="overwrite")
        (self._dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        self._chunks = table
        self._sections = None

    def hybrid_search(self, text: str, vector: list[float], where: str | None, limit: int) -> list[dict[str, Any]]:
        query = (
            self._table()
            .search(query_type="hybrid", vector_column_name="vector", fts_columns="search_text")
            .vector(np.asarray(vector, dtype=np.float32))
            .text(_FTS_SYNTAX.sub(" ", text))
        )
        if where:
            query = query.where(where, prefilter=True)
        rows = query.limit(limit).to_list()
        return [{k: r.get(k) for k in CHUNK_COLUMNS} | {"score": r.get("_relevance_score")} for r in rows]

    def filings(self) -> list[dict[str, Any]]:
        """One row per indexed 10-K: doc_id, company, fiscal_year, title (from the root sections)."""
        rows = [s for s in self._section_map().values() if s["level"] == 0]
        out = []
        for s in sorted(rows, key=lambda s: s["doc_id"]):
            ticker, year = s["doc_id"].split("-FY")
            out.append({"doc_id": s["doc_id"], "company": ticker, "fiscal_year": int(year),
                        "title": s["title"], "section_id": s["section_id"]})
        return out

    def section(self, section_id: str) -> dict[str, Any] | None:
        return self._section_map().get(section_id)

    def child_sections(self, section_id: str) -> list[dict[str, Any]]:
        self._section_map()
        return [self._sections[c] for c in self._children.get(section_id, [])]

    def section_chunks(self, doc_id: str, first: int, last: int) -> list[dict[str, Any]]:
        """Chunks first..last of one filing, in document order (a section and its descendants)."""
        if not _DOC_ID.match(doc_id) or first < 0 or last < first:
            return []
        rows = (
            self._table()
            .search()
            .where(f"doc_id = '{doc_id}' AND chunk_index >= {int(first)} AND chunk_index <= {int(last)}")
            .select(SECTION_CHUNK_COLUMNS)
            .limit(int(last) - int(first) + 1)
            .to_list()
        )
        return sorted(({k: r.get(k) for k in SECTION_CHUNK_COLUMNS} for r in rows), key=lambda r: r["chunk_index"])

    def _section_map(self) -> dict[str, dict[str, Any]]:
        if self._sections is None:
            rows = self._db.open_table("sections").to_arrow().to_pylist()
            self._sections = {r["section_id"]: r for r in rows}
            self._children = {}
            for r in rows:  # rows are in document order, so children are too
                if r["parent_id"]:
                    self._children.setdefault(r["parent_id"], []).append(r["section_id"])
        return self._sections

    def manifest(self) -> dict[str, Any]:
        path = self._dir / "manifest.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _table(self):
        if self._chunks is None:
            self._chunks = self._db.open_table("chunks")
        return self._chunks
