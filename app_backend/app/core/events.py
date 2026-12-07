"""Events the agent emits. The API layer turns them into SSE or JSON;
the agent never knows about HTTP."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, ClassVar


@dataclass
class _Event:
    type: ClassVar[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Meta(_Event):
    type: ClassVar[str] = "meta"
    conversation_id: str
    run_id: str


@dataclass
class Step(_Event):
    """The model called a tool."""

    type: ClassVar[str] = "step"
    call_id: str
    tool: str
    arguments: dict[str, Any] | str


@dataclass
class Evidence(_Event):
    """A tool returned a result (SQL rows, passages, ...)."""

    type: ClassVar[str] = "evidence"
    call_id: str
    tool: str
    output: Any
    truncated: bool = False


@dataclass
class Token(_Event):
    """A piece of answer text as the model writes it (SSE only, not stored in the trace).
    The `answer` event still follows with the full text, which is the source of truth."""

    type: ClassVar[str] = "token"
    delta: str


@dataclass
class Answer(_Event):
    """The final answer. Emitted exactly once per successful run."""

    type: ClassVar[str] = "answer"
    content: str


@dataclass
class Error(_Event):
    type: ClassVar[str] = "error"
    message: str


@dataclass
class Done(_Event):
    type: ClassVar[str] = "done"
    run_id: str
    status: str  # ok | max_turns | error
    latency_ms: int
    turns: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0  # input tokens served from the provider's prompt cache
    reasoning_tokens: int = 0  # output tokens spent on hidden reasoning
    ttft_ms: int | None = None  # time to the first token of the first model call
    metrics: dict[str, Any] | None = None  # the run's metrics (app/agent/metrics.py), for the trace panel


AgentEvent = Meta | Step | Evidence | Token | Answer | Error | Done
