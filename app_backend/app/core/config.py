"""Settings loaded from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# app_backend/app/core/config.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    fireworks_api_key: str | None
    fireworks_base_url: str = "https://api.fireworks.ai/inference/v1"
    agent_model: str = "accounts/fireworks/models/deepseek-v4p1-flash"
    temperature: float = 0.0
    max_turns: int = 8
    llm_max_retries: int = 1
    tool_output_max_chars: int = 4000
    sql_max_rows: int = 200
    sql_timeout_s: float = 5.0
    embedding_model: str = "accounts/fireworks/models/qwen3-embedding-8b"
    embedding_dims: int = 1024
    search_candidates: int = 16  # hybrid-search candidates handed to the reranker
    search_k: int = 3  # hits returned per filing after reranking
    max_hits_per_section: int = 2
    section_max_tokens: int = 4000
    search_max_per_question: int = 10  # soft budget: further searches return a note instead of results
    rerank_model: str = "accounts/fireworks/models/qwen3-reranker-8b"  # empty string turns reranking off
    pdf_dir: Path = PROJECT_ROOT / "data" / "pdfs"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    cache_dir: Path = PROJECT_ROOT / "local_dev" / "cache"  # PDF-extraction and table-summary caches
    financials_db: Path = PROJECT_ROOT / "data" / "financials.db"
    app_state_db: Path = PROJECT_ROOT / "local_dev" / "state" / "app_state.db"  # conversations and traces
    # The system prompt lives in app_backend/prompts/, outside the Python package.
    instructions_path: Path = PROJECT_ROOT / "app_backend" / "prompts" / "agent_instructions.md"
    ui_dist: Path = PROJECT_ROOT / "app_ui" / "dist"


def load_settings() -> Settings:
    """Read settings from the environment. A missing API key is allowed so the
    server and UI can start; the agent reports it as an error on the first question."""
    load_dotenv(PROJECT_ROOT / ".env")
    env = os.environ
    defaults = Settings(fireworks_api_key=None)
    return Settings(
        fireworks_api_key=env.get("FIREWORKS_API_KEY") or None,
        fireworks_base_url=env.get("FIREWORKS_BASE_URL", defaults.fireworks_base_url),
        agent_model=env.get("AGENT_MODEL", defaults.agent_model),
        temperature=float(env.get("AGENT_TEMPERATURE", defaults.temperature)),
        max_turns=int(env.get("MAX_TURNS", defaults.max_turns)),
        llm_max_retries=int(env.get("LLM_MAX_RETRIES", defaults.llm_max_retries)),
        tool_output_max_chars=int(env.get("TOOL_OUTPUT_MAX_CHARS", defaults.tool_output_max_chars)),
        sql_max_rows=int(env.get("SQL_MAX_ROWS", defaults.sql_max_rows)),
        sql_timeout_s=float(env.get("SQL_TIMEOUT_S", defaults.sql_timeout_s)),
        embedding_model=env.get("EMBEDDING_MODEL", defaults.embedding_model),
        embedding_dims=int(env.get("EMBEDDING_DIMS", defaults.embedding_dims)),
        search_candidates=int(env.get("SEARCH_CANDIDATES", defaults.search_candidates)),
        search_k=int(env.get("SEARCH_K", defaults.search_k)),
        max_hits_per_section=int(env.get("MAX_HITS_PER_SECTION", defaults.max_hits_per_section)),
        section_max_tokens=int(env.get("SECTION_MAX_TOKENS", defaults.section_max_tokens)),
        search_max_per_question=int(env.get("SEARCH_MAX_PER_QUESTION", defaults.search_max_per_question)),
        rerank_model=env.get("RERANK_MODEL", defaults.rerank_model),
    )
