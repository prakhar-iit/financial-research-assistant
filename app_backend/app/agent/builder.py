"""Assembles the Agent from instructions, a model and the tool list."""

from __future__ import annotations

import re
from pathlib import Path

from agents import Agent, ModelSettings, Tool

from app.core.config import Settings
from app.core.ports import ModelProvider

AGENT_NAME = "10k-analyst"


def render_instructions(path: Path, *, db_schema: str) -> str:
    """Load the instruction file, drop HTML comments (notes for us, not the model),
    and fill in the schema. Plain replace, so other braces in the file are safe."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->\n?", "", text, flags=re.DOTALL)
    return text.replace("{db_schema}", db_schema).strip()


def build_agent(
    settings: Settings,
    model_provider: ModelProvider,
    tools: list[Tool],
    *,
    db_schema: str,
) -> Agent:
    return Agent(
        name=AGENT_NAME,
        instructions=render_instructions(settings.instructions_path, db_schema=db_schema),
        model=model_provider.get_model(settings.agent_model),
        tools=tools,
        model_settings=ModelSettings(
            temperature=settings.temperature,
            # Providers reject parallel_tool_calls when no tools are sent.
            parallel_tool_calls=True if tools else None,
        ),
    )
