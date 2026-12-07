"""Turns the agent's event stream into SSE frames or a single JSON body."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.core.events import AgentEvent, Answer, Done, Error, Evidence, Meta, Step


def sse_frame(event: AgentEvent) -> str:
    data = json.dumps(event.to_dict(), ensure_ascii=False, default=str)
    return f"event: {event.type}\ndata: {data}\n\n"


async def to_sse(events: AsyncIterator[AgentEvent]) -> AsyncIterator[str]:
    async for event in events:
        yield sse_frame(event)


async def to_json(events: AsyncIterator[AgentEvent]) -> tuple[int, dict[str, Any]]:
    """Collect the whole run. Returns (http_status, body). `answer` is top-level,
    as the API contract requires."""
    body: dict[str, Any] = {"answer": None, "steps": [], "evidence": []}
    error: str | None = None
    async for event in events:
        match event:
            case Meta():
                body["conversation_id"] = event.conversation_id
                body["run_id"] = event.run_id
            case Step():
                body["steps"].append(event.to_dict())
            case Evidence():
                body["evidence"].append(event.to_dict())
            case Answer():
                body["answer"] = event.content
            case Error():
                error = event.message
            case Done():
                body["status"] = event.status
                body["usage"] = {
                    "latency_ms": event.latency_ms,
                    "turns": event.turns,
                    "input_tokens": event.input_tokens,
                    "output_tokens": event.output_tokens,
                    "cached_tokens": event.cached_tokens,
                    "reasoning_tokens": event.reasoning_tokens,
                    "ttft_ms": event.ttft_ms,
                }
                body["metrics"] = event.metrics
    if error is not None:
        body["error"] = error
        return 502, body
    return 200, body
