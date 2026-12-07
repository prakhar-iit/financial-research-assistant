"""Step: PDF -> Markdown per page with PyMuPDF4LLM (headings from font style,
tables from layout). OCR is off: these filings have a text layer."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path

import pymupdf4llm

from app.ingest.models import DocumentState, IngestContext
from app.pipeline.core import PerDocumentStep


class ExtractPagesPyMuPDF4LLM(PerDocumentStep):
    name = "extract_pages"

    def __init__(self, cache_dir: Path | None = None) -> None:
        # Extraction is the slow step (~10-20s per filing); the cache keeps reruns fast.
        self._cache_dir = cache_dir

    def process(self, doc: DocumentState, ctx: IngestContext) -> None:
        cache = self._cache_path(doc.path)
        if cache and cache.exists():
            doc.pages = json.loads(cache.read_text())
        else:
            with contextlib.redirect_stdout(io.StringIO()):  # the library prints progress notes
                pages = pymupdf4llm.to_markdown(
                    str(doc.path), page_chunks=True, use_ocr=False, show_progress=False
                )
            doc.pages = [p["text"] for p in pages]
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(doc.pages))
        doc.stats["pages"] = len(doc.pages)
        ctx.info["extractor"] = f"pymupdf4llm {pymupdf4llm.__version__}"

    def _cache_path(self, pdf: Path) -> Path | None:
        if not self._cache_dir:
            return None
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()[:16]
        return self._cache_dir / f"{pdf.stem}.{pymupdf4llm.__version__}.{digest}.json"
