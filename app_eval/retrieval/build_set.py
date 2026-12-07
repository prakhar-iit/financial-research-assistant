"""Build the retrieval evaluation set from the PDF questions in
app_eval/extended_questions.json, which carry PDF page labels like
"AAPL_FY2025_10-K.pdf p.5, p.47" or "MSFT_FY2025_10-K.pdf p.37-38".

Gold labels are (doc_id, PDF pages), not chunk ids, so they survive re-chunking.

    python -m app_eval.retrieval.build_set
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "app_eval" / "extended_questions.json"
OUT = Path(__file__).with_name("retrieval_set.jsonl")

_DOC = re.compile(r"(?P<ticker>[A-Z.]+)_FY(?P<year>\d{4})_10-K\.pdf(?P<pages>[^;]*)")
_PAGES = re.compile(r"p\.\s*(\d+)(?:\s*[-–]\s*(\d+))?")


def parse_sources(sources: list[str]) -> list[dict]:
    gold = []
    for source in sources:
        m = _DOC.search(source)
        if not m:
            continue
        pages = []
        for a, b in _PAGES.findall(m["pages"]):
            pages.extend(range(int(a), int(b or a) + 1))
        if pages:
            gold.append({"doc_id": f"{m['ticker']}-FY{m['year']}", "pages": sorted(set(pages))})
    return gold


def build() -> list[dict]:
    records = []
    for q in json.loads(SOURCE.read_text()):
        if "pdf" not in q.get("required_modalities", []):
            continue
        gold = parse_sources(q.get("sources", []))
        if not gold:
            continue  # no page label to score against
        companies = sorted({g["doc_id"].split("-FY")[0] for g in gold})
        years = sorted({int(g["doc_id"].split("-FY")[1]) for g in gold})
        records.append(
            {
                "id": q["id"],
                "query": q["question"],
                "filters": {"companies": companies, "fiscal_years": years},
                "gold": gold,
                "tier": q.get("tier"),
                "category": q.get("category"),
                "source": "extended",
            }
        )
    return records


def main() -> None:
    records = build()
    OUT.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(f"wrote {len(records)} queries to {OUT}")


if __name__ == "__main__":
    main()
