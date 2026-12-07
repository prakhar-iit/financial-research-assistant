"""Test wiring: the real runner, sessions and trace sink, with the SDK's
ScriptedModel standing in for Fireworks (no API key or network needed)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from agents import function_tool, set_tracing_disabled
from agents.testing import ScriptedModel

from app.adapters.sessions.sqlite import SQLiteSessionFactory
from app.adapters.tracing.sqlite import SQLiteTraceSink
from app.agent.builder import build_agent
from app.agent.runner import AgentRunner
from app.bootstrap import Services
from app.core.config import load_settings


@function_tool
def echo(text: str) -> dict:
    """Echo the text back (test-only tool)."""
    return {"echo": text}


class ScriptedProvider:
    def __init__(self, model: ScriptedModel) -> None:
        self.model = model

    def get_model(self, name: str) -> ScriptedModel:
        return self.model


@pytest.fixture
def make_services(tmp_path):
    set_tracing_disabled(True)

    def _make(
        steps, *, max_turns: int = 8, startup_error: str | None = None, usage=None, tools=None
    ):
        settings = replace(
            load_settings(), app_state_db=tmp_path / "app_state.db", max_turns=max_turns
        )
        model = ScriptedModel(steps, default_usage=usage)
        agent = build_agent(
            settings, ScriptedProvider(model), tools or [echo], db_schema="(test schema)"
        )
        runner = AgentRunner(
            agent,
            sessions=SQLiteSessionFactory(settings.app_state_db),
            trace=SQLiteTraceSink(settings.app_state_db),
            settings=settings,
            startup_error=startup_error,
        )
        return Services(settings=settings, runner=runner), model

    return _make
