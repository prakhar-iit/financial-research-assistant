"""Step: give every table chunk a short LLM-written description (DESIGN §9.2).

The summary says what the table reports, which rows it covers and what analysts call
those items ("capital expenditures" for "purchases of property and equipment"). It
contains no numbers and is used only for search, embedding and reranking; the agent
always gets the original table. Summaries are cached by table text, context and
model, so rebuilding the index doesn't call the model again.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.core.ports import TableSummarizer
from app.ingest.models import IngestContext


class SummarizeTables:
    name = "summarize_tables"

    def __init__(self, summarizer: TableSummarizer, cache_dir: Path, workers: int = 8) -> None:
        self.summarizer = summarizer
        self.cache_path = cache_dir / "table_summaries.json"
        self.workers = workers

    def run(self, ctx: IngestContext) -> IngestContext:
        cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        jobs = []
        for doc in ctx.documents:
            for chunk in doc.chunks:
                if chunk.type != "table":
                    continue
                context = " › ".join([f"{doc.company_name} ({doc.company}) FY{doc.fiscal_year} 10-K", *chunk.section_path])
                key = hashlib.sha256(f"{self.summarizer.version}\n{context}\n{chunk.text}".encode()).hexdigest()
                jobs.append((chunk, context, key))

        missing = [(c, ctx_, k) for c, ctx_, k in jobs if k not in cache]
        with ThreadPoolExecutor(self.workers) as pool:
            for (_, _, key), summary in zip(missing, pool.map(lambda j: self.summarizer.summarize(j[1], j[0].text), missing)):
                cache[key] = summary
        for chunk, _, key in jobs:
            chunk.summary = cache[key]

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(cache, indent=0))
        ctx.info["table_summaries"] = {"model": self.summarizer.version, "tables": len(jobs),
                                       "generated": len(missing), "from_cache": len(jobs) - len(missing),
                                       "empty": sum(1 for c, _, _ in jobs if not c.summary)}
        return ctx
