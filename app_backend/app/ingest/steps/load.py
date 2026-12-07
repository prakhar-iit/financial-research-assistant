"""Step: find the filings and identify each one (company, fiscal year)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from app.ingest.models import DocumentState, IngestContext

# Dataset naming convention, e.g. AAPL_FY2025_10-K.pdf.
FILENAME = re.compile(r"^(?P<ticker>[A-Z.]+)_FY(?P<year>\d{4})_10-K\.pdf$")


class LoadDocuments:
    name = "load_documents"

    def __init__(self, pdf_dir: Path, company_names: Callable[[], dict[str, str]] | None = None) -> None:
        self._pdf_dir = pdf_dir
        self._company_names = company_names

    def run(self, ctx: IngestContext) -> IngestContext:
        names = self._company_names() if self._company_names else {}
        for path in sorted(self._pdf_dir.glob("*.pdf")):
            m = FILENAME.match(path.name)
            if not m:
                raise ValueError(f"unexpected filing name {path.name!r}; expected TICKER_FY2025_10-K.pdf")
            ticker, year = m["ticker"], int(m["year"])
            ctx.documents.append(
                DocumentState(
                    path=path,
                    doc_id=f"{ticker}-FY{year}",
                    company=ticker,
                    company_name=names.get(ticker, ticker),
                    fiscal_year=year,
                )
            )
        if not ctx.documents:
            raise FileNotFoundError(f"no PDFs found in {self._pdf_dir}")
        return ctx
