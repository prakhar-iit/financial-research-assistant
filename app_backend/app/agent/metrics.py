"""Per-run agent metrics: TTFT, per-LLM-call and per-tool timings, token use and waste.

`RunMetrics` is an SDK `RunHooks` (LLM and tool start/end) that also watches the raw
token stream for first-token times. `RUN_USAGE` is a per-run counter the filing tools
add retrieval usage to (searches, rerank and embedding tokens, step timings); it is a
ContextVar, so concurrent runs don't mix.
"""

from __future__ import annotations

import json
import time
from contextvars import ContextVar
from typing import Any

from agents import RunHooks

RUN_USAGE: ContextVar[dict[str, float] | None] = ContextVar("run_usage", default=None)
# Per-run memory for tool guards (which searches and sections were already done).
RUN_TOOL_STATE: ContextVar[dict[str, Any] | None] = ContextVar("run_tool_state", default=None)
CHARS_PER_TOKEN = 4  # rough estimate for tool output that never goes through a tokenizer


def add_run_usage(**counts: float) -> None:
    """Add counts to the current run's usage (no-op outside an agent run)."""
    usage = RUN_USAGE.get()
    if usage is not None:
        for key, value in counts.items():
            usage[key] = usage.get(key, 0) + value


class RunMetrics(RunHooks):
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.llm_calls: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.retrieval: dict[str, float] = {}
        self._open_llm: dict[str, Any] | None = None
        self._open_tools: dict[str, dict[str, Any]] = {}
        self._tool_args: list[str] = []
        self._hit_keys: list[str] = []
        self.tool_errors = 0

    def _now_ms(self) -> int:
        return int(1000 * (time.perf_counter() - self.t0))

    # --- SDK hooks ---------------------------------------------------------
    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        self._open_llm = {"start_ms": self._now_ms(), "ttft_ms": None}

    async def on_llm_end(self, context, agent, response) -> None:
        call = self._open_llm or {"start_ms": self._now_ms(), "ttft_ms": None}
        self._open_llm = None
        u = response.usage
        call.update(
            ms=self._now_ms() - call["start_ms"],
            input_tokens=u.input_tokens or 0,
            cached_tokens=getattr(u.input_tokens_details, "cached_tokens", 0) or 0,
            output_tokens=u.output_tokens or 0,
            reasoning_tokens=getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
        )
        self.llm_calls.append(call)

    async def on_tool_start(self, context, agent, tool) -> None:
        key = getattr(context, "tool_call_id", None) or tool.name
        self._open_tools[key] = {"tool": tool.name, "start_ms": self._now_ms()}

    async def on_tool_end(self, context, agent, tool, result) -> None:
        key = getattr(context, "tool_call_id", None) or tool.name
        entry = self._open_tools.pop(key, {"tool": tool.name, "start_ms": self._now_ms()})
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        entry.update(ms=self._now_ms() - entry["start_ms"], output_chars=len(text))
        self.tools.append(entry)
        self._inspect_output(tool.name, text)

    # --- stream and call events ----------------------------------------------
    def on_stream_delta(self) -> None:
        """A token arrived (text, reasoning or tool-call arguments)."""
        if self._open_llm is not None and self._open_llm["ttft_ms"] is None:
            self._open_llm["ttft_ms"] = self._now_ms() - self._open_llm["start_ms"]

    def on_tool_called(self, tool: str, arguments: Any) -> None:
        self._tool_args.append(tool + json.dumps(arguments, sort_keys=True, default=str))

    def _inspect_output(self, tool: str, text: str) -> None:
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return
        if isinstance(data, dict) and "error" in data:
            self.tool_errors += 1
        if tool == "search_filings" and isinstance(data, dict):
            for filing in data.get("results", []):
                for hit in filing.get("hits", []):
                    self._hit_keys.append(f"{hit.get('section_id')}|{hit.get('pages')}|{hit.get('text', '')[:80]}")

    # --- summary ---------------------------------------------------------------
    def summary(self, total_ms: int) -> dict[str, Any]:
        calls, tools = self.llm_calls, self.tools
        first = calls[0] if calls else None
        last = calls[-1] if calls else None
        inp = sum(c["input_tokens"] for c in calls)
        cached = sum(c["cached_tokens"] for c in calls)
        out_chars = sum(t["output_chars"] for t in tools)
        by_tool: dict[str, dict[str, int]] = {}
        for t in tools:
            b = by_tool.setdefault(t["tool"], {"calls": 0, "ms": 0, "output_chars": 0})
            b["calls"] += 1
            b["ms"] += t["ms"]
            b["output_chars"] += t["output_chars"]

        def first_token(call: dict[str, Any] | None) -> int | None:
            return None if call is None or call["ttft_ms"] is None else call["start_ms"] + call["ttft_ms"]

        return {
            "ttft_ms": first_token(first),
            "answer_start_ms": first_token(last),  # first token of the call that wrote the answer
            "total_ms": total_ms,
            "model_ms": sum(c["ms"] for c in calls),
            "tool_ms": sum(t["ms"] for t in tools),
            "llm_calls": len(calls),
            "tool_calls": len(tools),
            "input_tokens": inp,
            "cached_tokens": cached,
            "uncached_input_tokens": inp - cached,
            "cache_pct": round(100 * cached / inp, 1) if inp else 0.0,
            "output_tokens": sum(c["output_tokens"] for c in calls),
            "reasoning_tokens": sum(c["reasoning_tokens"] for c in calls),
            "answer_output_tokens": last["output_tokens"] if last else 0,
            "tool_output_chars": out_chars,
            "tool_output_tokens_est": out_chars // CHARS_PER_TOKEN,
            "repeated_tool_calls": len(self._tool_args) - len(set(self._tool_args)),
            "repeated_search_hits": len(self._hit_keys) - len(set(self._hit_keys)),
            "tool_errors": self.tool_errors,
            "by_tool": by_tool,
            "retrieval": dict(self.retrieval),
            "llm": calls,
            "tools": tools,
        }
