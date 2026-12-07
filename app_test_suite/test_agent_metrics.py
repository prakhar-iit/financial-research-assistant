"""Per-run agent metrics: recorded in the trace for every run, and the percentile report."""

from __future__ import annotations

import json
import sqlite3

import pytest
from agents.testing import assistant_message, function_call

from app.agent.metrics import RUN_USAGE, RunMetrics, add_run_usage
from app_eval.agent_metrics import percentile, question_type, summarize


@pytest.mark.asyncio
async def test_every_run_records_metrics_in_the_trace(make_services):
    services, _ = make_services(
        [
            [function_call("echo", {"text": "hi"}, call_id="c1"), function_call("echo", {"text": "hi"}, call_id="c2")],
            [assistant_message("final answer")],
        ]
    )
    events = [e async for e in services.runner.run("q?")]
    done = events[-1]
    row = sqlite3.connect(services.settings.app_state_db).execute(
        "SELECT ttft_ms, metrics_json FROM runs WHERE run_id = ?", (done.run_id,)).fetchone()
    metrics = json.loads(row[1])
    assert metrics["llm_calls"] == 2 and metrics["tool_calls"] == 2
    assert metrics["repeated_tool_calls"] == 1  # the same tool with the same arguments, twice
    assert metrics["by_tool"]["echo"]["calls"] == 2
    assert metrics["total_ms"] == done.latency_ms
    assert row[0] == done.ttft_ms == metrics["ttft_ms"]
    assert done.metrics["llm_calls"] == 2 and "tools" not in done.metrics  # sent to the UI with `done`
    assert {"start_ms", "ms", "input_tokens", "cached_tokens", "output_tokens"} <= set(metrics["llm"][0])


def test_repeated_search_hits_and_tool_errors_are_counted():
    m = RunMetrics()
    hit = {"section_id": "s1", "pages": "p.3", "text": "Revenue grew."}
    m._inspect_output("search_filings", json.dumps({"results": [{"filing": "X", "hits": [hit]}]}))
    m._inspect_output("search_filings", json.dumps({"results": [{"filing": "X", "hits": [hit]}]}))
    m._inspect_output("query_sql", json.dumps({"error": "no such column"}))
    s = m.summary(total_ms=10)
    assert s["repeated_search_hits"] == 1 and s["tool_errors"] == 1


def test_run_usage_counts_only_inside_a_run():
    add_run_usage(searches=1)  # no run: ignored
    usage: dict = {}
    token = RUN_USAGE.set(usage)
    add_run_usage(searches=1, rerank_tokens_est=500)
    add_run_usage(searches=1)
    RUN_USAGE.reset(token)
    assert usage == {"searches": 2, "rerank_tokens_est": 500}


def test_percentiles_and_question_types():
    values = list(range(1, 101))
    assert (percentile(values, 50), percentile(values, 90), percentile(values, 95)) == (50, 90, 95)
    assert percentile([7], 99) == 7
    assert question_type({"required_modalities": ["sql", "pdf"]}) == "pdf+sql"
    assert question_type({"required_modalities": []}) == "none"
    s = summarize([{"status": "ok", "m": {"total_ms": 1000}}, {"status": "error", "m": {"total_ms": 3000}}])
    assert s["status"] == {"ok": 1, "error": 1} and s["total_ms"]["max"] == 3000
