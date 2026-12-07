from __future__ import annotations

import json
import sqlite3

import pytest
from agents.testing import assistant_message, function_call

pytestmark = pytest.mark.asyncio


async def collect(runner, question, conversation_id=None):
    return [e async for e in runner.run(question, conversation_id)]


def types(events):
    return [e.type for e in events]


async def test_tool_call_then_answer(make_services):
    services, _ = make_services(
        [
            [function_call("echo", {"text": "hi"}, call_id="c1")],
            [assistant_message("final answer")],
        ]
    )
    events = [e for e in await collect(services.runner, "q?") if e.type != "token"]
    assert types(events) == ["meta", "step", "evidence", "answer", "done"]
    step, evidence, answer, done = events[1:]
    assert step.tool == "echo" and step.arguments == {"text": "hi"} and step.call_id == "c1"
    assert evidence.tool == "echo" and evidence.call_id == "c1"
    assert answer.content == "final answer"
    assert done.status == "ok" and done.turns == 2


async def test_max_turns_falls_back_to_answer_without_tools(make_services):
    services, model = make_services(
        [
            [function_call("echo", {"text": "a"}, call_id="c1")],
            [assistant_message("best effort answer")],  # consumed by the fallback call
        ],
        max_turns=1,
    )
    events = await collect(services.runner, "q?")
    assert types(events) == ["meta", "step", "evidence", "answer", "done"]
    assert events[3].content == "best effort answer"
    assert events[-1].status == "max_turns"
    assert model.last_call.model_settings.tool_choice == "none"


async def test_memory_is_per_conversation(make_services):
    services, model = make_services(
        [[assistant_message("first")], [assistant_message("second")], [assistant_message("fresh")]]
    )
    first = await collect(services.runner, "What was Apple's revenue?")
    conv = first[0].conversation_id
    await collect(services.runner, "And Microsoft?", conv)
    follow_up_input = json.dumps(model.calls[1].input, default=str)
    assert "What was Apple's revenue?" in follow_up_input and "first" in follow_up_input

    await collect(services.runner, "New question")  # no id -> new conversation
    fresh_input = json.dumps(model.calls[2].input, default=str)
    assert "Apple" not in fresh_input


async def test_session_affinity_header_is_the_conversation_id(make_services):
    services, model = make_services(
        [
            [function_call("echo", {"text": "a"}, call_id="c1")],
            [assistant_message("best effort answer")],  # fallback call
        ],
        max_turns=1,
    )
    events = await collect(services.runner, "q?", "conv-123")
    assert events[0].conversation_id == "conv-123"
    for call in model.calls:  # main run and max_turns fallback
        assert call.model_settings.extra_headers == {"x-session-affinity": "conv-123"}


async def test_startup_error_is_reported(make_services):
    services, _ = make_services([], startup_error="key missing")
    events = await collect(services.runner, "q?")
    assert types(events) == ["meta", "error", "done"]
    assert events[1].message == "key missing" and events[-1].status == "error"


async def test_model_error_becomes_error_event(make_services):
    services, _ = make_services([RuntimeError("boom")])
    events = await collect(services.runner, "q?")
    assert types(events) == ["meta", "error", "done"]
    assert "boom" in events[1].message


async def test_run_is_traced(make_services):
    services, _ = make_services([[assistant_message("ok")]])
    events = await collect(services.runner, "traced?")
    with sqlite3.connect(services.settings.app_state_db) as conn:
        row = conn.execute("SELECT question, status, answer, events_json FROM runs").fetchone()
    assert row[:3] == ("traced?", "ok", "ok")
    assert [e["type"] for e in json.loads(row[3])] == ["meta", "answer"]
    assert events[-1].type == "done"


async def test_cached_and_reasoning_tokens_are_reported(make_services):
    from agents import Usage
    from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

    usage = Usage(
        requests=1,
        input_tokens=1000,
        output_tokens=50,
        total_tokens=1050,
        input_tokens_details=InputTokensDetails(cached_tokens=800, cache_write_tokens=0),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=20),
    )
    services, _ = make_services([[assistant_message("ok")]], usage=usage)
    done = (await collect(services.runner, "q?"))[-1]
    assert (done.input_tokens, done.cached_tokens) == (1000, 800)
    assert (done.output_tokens, done.reasoning_tokens) == (50, 20)
    with sqlite3.connect(services.settings.app_state_db) as conn:
        row = conn.execute("SELECT cached_tokens, reasoning_tokens FROM runs").fetchone()
    assert row == (800, 20)


async def test_answer_text_is_streamed_as_tokens_but_not_stored(make_services):
    services, _ = make_services(
        [[function_call("echo", {"text": "x"}, call_id="c1")], [assistant_message("Revenue was $416B.")]]
    )
    events = await collect(services.runner, "q?")
    tokens = [e for e in events if e.type == "token"]
    assert "".join(t.delta for t in tokens) == "Revenue was $416B."
    assert types(events).index("step") < types(events).index("token") < types(events).index("answer")
    row = sqlite3.connect(services.settings.app_state_db).execute(
        "SELECT events_json FROM runs WHERE run_id = ?", (events[-1].run_id,)).fetchone()
    assert "token" not in {e["type"] for e in json.loads(row[0])}  # the trace keeps the answer, not the tokens


async def test_json_api_is_unchanged_by_streaming(make_services):
    from fastapi.testclient import TestClient

    from app.api.server import create_app

    services, _ = make_services([[assistant_message("plain answer")]])
    with TestClient(create_app(services)) as client:
        body = client.post("/api/chat", json={"question": "q?"}).json()
    assert body["answer"] == "plain answer" and "token" not in body


async def test_long_structured_evidence_keeps_its_shape():
    from app.agent.runner import _truncate

    hits = [{"section_id": f"s{i}", "pages": "p.1", "text": "word " * 400} for i in range(9)]
    out, truncated = _truncate({"results": [{"filing": "AAPL FY2025 10-K", "hits": hits}]}, 4000)
    assert truncated and isinstance(out, dict) and len(out["results"][0]["hits"]) == 9
    assert out["results"][0]["hits"][0]["text"].endswith("…")
    text, truncated = _truncate("x" * 5000, 4000)
    assert truncated and isinstance(text, str) and len(text) < 4100
