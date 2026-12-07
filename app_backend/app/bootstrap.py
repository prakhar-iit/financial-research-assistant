"""The one place that knows the concrete adapters. Everything else depends on ports."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from agents import set_tracing_disabled

from app.adapters.embeddings.fireworks import FireworksEmbedder
from app.adapters.filings.lancedb_store import LanceDBStore
from app.adapters.llm.fireworks import FireworksModelProvider
from app.adapters.rerank.fireworks import FireworksReranker
from app.adapters.sessions.sqlite import SQLiteSessionFactory
from app.adapters.sql.sqlite_query import SQLiteQueryEngine
from app.adapters.sql.sqlite_schema import describe_sqlite_schema
from app.adapters.tracing.sqlite import SQLiteTraceSink
from app.agent.builder import build_agent
from app.agent.runner import AgentRunner
from app.core.config import Settings, load_settings
from app.retrieval.pipeline import build_retrieval_pipeline
from app.tools import registry
from app.tools.filings import FilingTools

log = logging.getLogger(__name__)

MISSING_KEY_MESSAGE = (
    "FIREWORKS_API_KEY is not set. Copy .env.example to .env, add your key, "
    "and restart the server."
)


def build_filing_tools(settings: Settings) -> FilingTools | None:
    """The PDF tools need the prebuilt index (data/index); without it the agent runs with SQL only."""
    if not (settings.index_dir / "lancedb").exists():
        log.warning("No filing index at %s; run `python -m app.ingest`. Filing tools are disabled.", settings.index_dir)
        return None
    store = LanceDBStore(settings.index_dir)
    embedder = FireworksEmbedder(settings.fireworks_api_key, settings.fireworks_base_url,
                                 settings.embedding_model, settings.embedding_dims)
    reranker = (FireworksReranker(settings.fireworks_api_key, settings.fireworks_base_url, settings.rerank_model)
                if settings.rerank_model else None)
    return FilingTools(build_retrieval_pipeline(settings, embedder, store, reranker), embedder, store,
                       k=settings.search_k, section_max_tokens=settings.section_max_tokens,
                       max_searches=settings.search_max_per_question)


@dataclass
class Services:
    settings: Settings
    runner: AgentRunner


def build_services(settings: Settings | None = None) -> Services:
    settings = settings or load_settings()
    # The SDK's default tracing exports to OpenAI; we keep our own trace instead.
    set_tracing_disabled(True)

    model_provider = FireworksModelProvider(
        api_key=settings.fireworks_api_key,
        base_url=settings.fireworks_base_url,
        max_retries=settings.llm_max_retries,
    )
    agent = build_agent(
        settings,
        model_provider,
        registry.get_tools(
            sql_engine=SQLiteQueryEngine(
                settings.financials_db,
                max_rows=settings.sql_max_rows,
                timeout_s=settings.sql_timeout_s,
            ),
            filing_tools=build_filing_tools(settings),
        ),
        db_schema=describe_sqlite_schema(settings.financials_db),
    )
    runner = AgentRunner(
        agent,
        sessions=SQLiteSessionFactory(settings.app_state_db),
        trace=SQLiteTraceSink(settings.app_state_db),
        settings=settings,
        startup_error=None if settings.fireworks_api_key else MISSING_KEY_MESSAGE,
    )
    return Services(settings=settings, runner=runner)
