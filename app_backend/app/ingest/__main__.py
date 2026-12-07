"""Build the PDF index: python -m app.ingest"""

from __future__ import annotations

import logging
import sys
import time

from app.adapters.embeddings.fireworks import FireworksEmbedder
from app.adapters.filings.lancedb_store import LanceDBStore
from app.adapters.llm.table_summarizer import FireworksTableSummarizer
from app.core.config import load_settings
from app.ingest.models import IngestContext
from app.ingest.pipeline import build_ingest_pipeline


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings()
    if not settings.fireworks_api_key:
        print("FIREWORKS_API_KEY is not set (needed for embeddings). Add it to .env and retry.", file=sys.stderr)
        return 1
    embedder = FireworksEmbedder(
        settings.fireworks_api_key, settings.fireworks_base_url, settings.embedding_model, settings.embedding_dims
    )
    summarizer = FireworksTableSummarizer(settings.fireworks_api_key, settings.fireworks_base_url, settings.agent_model)
    pipeline = build_ingest_pipeline(settings, embedder, LanceDBStore(settings.index_dir), table_summarizer=summarizer)
    started = time.perf_counter()
    ctx = pipeline.run(IngestContext())
    m = ctx.info["manifest"]
    print(f"Indexed {len(ctx.documents)} filings: {m['chunks']} chunks, {m['sections']} sections "
          f"in {time.perf_counter() - started:.0f}s ({m.get('embedding_tokens')} embedding tokens).")
    print(f"Table summaries: {m.get('table_summaries')} ({summarizer.tokens_used} LLM tokens this run).")
    print("Steps (s): " + ", ".join(f"{k} {v:.1f}" for k, v in ctx.timings.items()))
    print(f"Index: {settings.index_dir}   Report: {settings.index_dir / 'ingest_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
