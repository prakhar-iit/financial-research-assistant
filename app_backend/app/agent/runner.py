"""The harness: runs the agent for one question and yields AgentEvents.

Flow per question: Meta -> (Token* / Step / Evidence)* -> Answer | Error -> Done.
Token events carry answer text as it is written; they are streamed but not stored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from agents import (
    Agent,
    ModelSettings,
    RunErrorHandlerInput,
    RunErrorHandlerResult,
    Runner,
    Usage,
)
from agents.items import ToolCallItem, ToolCallOutputItem
from agents.stream_events import RawResponsesStreamEvent, RunItemStreamEvent
from openai import APIError

from app.agent.metrics import RUN_TOOL_STATE, RUN_USAGE, RunMetrics
from app.core.config import Settings
from app.core.events import AgentEvent, Answer, Done, Error, Evidence, Meta, Step, Token
from app.core.ports import RunRecord, SessionFactory, TraceSink

log = logging.getLogger(__name__)

FALLBACK_PROMPT = (
    "You have reached the limit of tool rounds for this question. Do not call any more "
    "tools. Answer now using only the evidence gathered above, and state clearly what "
    "information is missing."
)

# Fireworks keeps a prompt cache per replica; this header routes every request of a
# conversation to the same replica so its history stays cached. Other
# OpenAI-compatible servers ignore it.
SESSION_AFFINITY_HEADER = "x-session-affinity"


@dataclass
class _RunState:
    status: str = "ok"  # ok | max_turns | error
    answer: str | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    events: list[AgentEvent] = field(default_factory=list)
    metrics: RunMetrics = field(default_factory=RunMetrics)
    summary: dict[str, Any] = field(default_factory=dict)

    def add_usage(self, usage: Usage | None) -> None:
        if usage is None:
            return
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.cached_tokens += getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
        self.reasoning_tokens += getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0


class AgentRunner:
    def __init__(
        self,
        agent: Agent,
        sessions: SessionFactory,
        trace: TraceSink,
        settings: Settings,
        *,
        startup_error: str | None = None,
    ) -> None:
        self._agent = agent
        self._sessions = sessions
        self._trace = trace
        self._settings = settings
        self._startup_error = startup_error
        # One lock per conversation, so two requests can't interleave one session.
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def run(self, question: str, conversation_id: str | None = None) -> AsyncIterator[AgentEvent]:
        conversation_id = conversation_id or uuid.uuid4().hex
        run_id = uuid.uuid4().hex
        state = _RunState()
        started = time.perf_counter()
        latency_ms = 0
        try:
            meta = Meta(conversation_id=conversation_id, run_id=run_id)
            state.events.append(meta)
            yield meta
            async for event in self._execute(question, conversation_id, state):
                if not isinstance(event, Token):  # thousands per answer; the answer itself is stored
                    state.events.append(event)
                yield event
        finally:
            # Runs even if the client disconnects mid-stream.
            latency_ms = int((time.perf_counter() - started) * 1000)
            state.summary = state.metrics.summary(latency_ms)
            self._record(run_id, conversation_id, question, state, latency_ms)
        yield Done(
            run_id=run_id,
            status=state.status,
            latency_ms=latency_ms,
            turns=state.turns,
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            cached_tokens=state.cached_tokens,
            reasoning_tokens=state.reasoning_tokens,
            ttft_ms=state.summary.get("ttft_ms"),
            metrics={k: v for k, v in state.summary.items() if k != "tools"},  # per-tool detail stays in the trace store
        )

    async def _execute(
        self, question: str, conversation_id: str, state: _RunState
    ) -> AsyncIterator[AgentEvent]:
        if self._startup_error:
            state.status = "error"
            yield Error(message=self._startup_error)
            return

        # Per-run copy carrying the affinity header; the max_turns fallback reuses it.
        agent = self._agent.clone(
            model_settings=self._agent.model_settings.resolve(
                ModelSettings(extra_headers={SESSION_AFFINITY_HEADER: conversation_id})
            )
        )
        async with self._locks[conversation_id]:
            # Retrieval usage that the filing tools report for this run (copied into the run's task).
            usage_token = RUN_USAGE.set(state.metrics.retrieval)
            tool_state_token = RUN_TOOL_STATE.set({})  # fresh per question: repeat and budget guards
            result = Runner.run_streamed(
                agent,
                question,
                session=self._sessions.get_session(conversation_id),
                max_turns=self._settings.max_turns,
                error_handlers={"max_turns": self._max_turns_handler(state)},
                hooks=state.metrics,
            )
            RUN_USAGE.reset(usage_token)
            RUN_TOOL_STATE.reset(tool_state_token)
            tool_names: dict[str, str] = {}
            try:
                async for event in result.stream_events():
                    if isinstance(event, RawResponsesStreamEvent):
                        kind = getattr(event.data, "type", "")
                        if kind.endswith(".delta"):
                            state.metrics.on_stream_delta()  # any token counts for TTFT
                        # Only answer text is streamed: not reasoning, not tool-call arguments.
                        if kind == "response.output_text.delta" and getattr(event.data, "delta", ""):
                            yield Token(delta=event.data.delta)
                        continue
                    if not isinstance(event, RunItemStreamEvent):
                        continue
                    if event.name == "tool_called" and isinstance(event.item, ToolCallItem):
                        step = self._to_step(event.item)
                        tool_names[step.call_id] = step.tool
                        state.metrics.on_tool_called(step.tool, step.arguments)
                        yield step
                    elif event.name == "tool_output" and isinstance(event.item, ToolCallOutputItem):
                        yield self._to_evidence(event.item, tool_names)
                answer = "" if result.final_output is None else str(result.final_output)
                state.answer = answer
                yield Answer(content=answer)
            except Exception as exc:  # surfaced to the client as an `error` event
                log.exception("agent run failed")
                state.status = "error"
                yield Error(message=_describe_error(exc))
            finally:
                if not result.is_complete:
                    result.cancel()
                state.turns = result.current_turn
                state.add_usage(result.context_wrapper.usage)

    def _max_turns_handler(self, state: _RunState):
        """On hitting the step cap, ask the model once more with tools disabled so the
        user still gets an answer from the evidence gathered so far. Only that answer
        is saved to the session, not the fallback instruction."""

        async def handle(data: RunErrorHandlerInput) -> RunErrorHandlerResult:
            state.status = "max_turns"
            agent = data.run_data.last_agent
            final_agent = agent.clone(
                model_settings=agent.model_settings.resolve(ModelSettings(tool_choice="none"))
            )
            items = [*data.run_data.history, {"role": "user", "content": FALLBACK_PROMPT}]
            fallback = await Runner.run(final_agent, items, max_turns=1)
            state.add_usage(fallback.context_wrapper.usage)
            return RunErrorHandlerResult(final_output=fallback.final_output, include_in_history=True)

        return handle

    @staticmethod
    def _to_step(item: ToolCallItem) -> Step:
        raw = item.raw_item
        name = _field(raw, "name") or "unknown_tool"
        call_id = _field(raw, "call_id") or _field(raw, "id") or uuid.uuid4().hex
        arguments: dict[str, Any] | str = _field(raw, "arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass  # keep the raw string so the UI can show what the model sent
        return Step(call_id=call_id, tool=name, arguments=arguments)

    def _to_evidence(self, item: ToolCallOutputItem, tool_names: dict[str, str]) -> Evidence:
        call_id = _field(item.raw_item, "call_id") or ""
        output, truncated = _truncate(_decode_json(item.output), self._settings.tool_output_max_chars)
        return Evidence(
            call_id=call_id,
            tool=tool_names.get(call_id, "unknown_tool"),
            output=output,
            truncated=truncated,
        )

    def _record(
        self, run_id: str, conversation_id: str, question: str, state: _RunState, latency_ms: int
    ) -> None:
        try:
            self._trace.record(
                RunRecord(
                    run_id=run_id,
                    conversation_id=conversation_id,
                    question=question,
                    model=self._settings.agent_model,
                    status=state.status,
                    answer=state.answer,
                    latency_ms=latency_ms,
                    turns=state.turns,
                    input_tokens=state.input_tokens,
                    output_tokens=state.output_tokens,
                    cached_tokens=state.cached_tokens,
                    reasoning_tokens=state.reasoning_tokens,
                    events=state.events,
                    ttft_ms=state.summary.get("ttft_ms"),
                    metrics=state.summary,
                )
            )
        except Exception:  # tracing must never break a user request
            log.exception("failed to record run trace")


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _decode_json(output: Any) -> Any:
    """Tools return JSON text (what the model reads); the UI gets the structure back."""
    if isinstance(output, str) and output[:1] in "{[":
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            pass
    return output


def _truncate(output: Any, max_chars: int) -> tuple[Any, bool]:
    """Keep evidence for the UI under `max_chars`. Structured output keeps its shape:
    long strings inside it (passage text) are shortened first, so the UI can still
    show every hit. Only if that isn't enough is it cut to a plain string."""
    text = output if isinstance(output, str) else json.dumps(output, default=str)
    if len(text) <= max_chars:
        return output, False
    if isinstance(output, (dict, list)):
        for limit in (600, 300, 150):
            shrunk = _shorten_strings(output, limit)
            if len(json.dumps(shrunk, default=str)) <= max_chars:
                return shrunk, True
    return text[:max_chars] + " …[truncated]", True


def _shorten_strings(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit].rstrip() + " …"
    if isinstance(value, list):
        return [_shorten_strings(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _shorten_strings(v, limit) for k, v in value.items()}
    return value


def _describe_error(exc: Exception) -> str:
    if isinstance(exc, APIError):
        return f"Model API error: {exc.message}"
    return f"{type(exc).__name__}: {exc}"
