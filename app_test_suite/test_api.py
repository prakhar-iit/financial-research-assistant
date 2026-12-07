from __future__ import annotations

import json

from agents.testing import assistant_message, function_call
from fastapi.testclient import TestClient

from app.api.server import create_app


def parse_sse(text: str) -> list[tuple[str, dict]]:
    frames = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        frames.append((lines["event"], json.loads(lines["data"])))
    return frames


def test_json_response_has_top_level_answer(make_services):
    services, _ = make_services([[assistant_message("42")]])
    with TestClient(create_app(services)) as client:
        r = client.post("/api/chat", json={"question": "q?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "42" and body["status"] == "ok" and body["conversation_id"]


def test_sse_stream_matches_contract(make_services):
    services, _ = make_services(
        [[function_call("echo", {"text": "x"}, call_id="c1")], [assistant_message("done!")]]
    )
    with TestClient(create_app(services)) as client:
        r = client.post(
            "/api/chat", json={"question": "q?"}, headers={"Accept": "text/event-stream"}
        )
    assert r.headers["content-type"].startswith("text/event-stream")
    frames = parse_sse(r.text)
    assert [name for name, _ in frames if name != "token"] == ["meta", "step", "evidence", "answer", "done"]
    answers = [data for name, data in frames if name == "answer"]
    assert answers == [{"content": "done!"}]  # exactly one `answer` event, {"content": ...}
    # Answer text is also streamed as `token` events before the final `answer`.
    names = [name for name, _ in frames]
    tokens = "".join(data["delta"] for name, data in frames if name == "token")
    assert tokens == "done!" and names.index("token") < names.index("answer")


def test_error_returns_502_json(make_services):
    services, _ = make_services([], startup_error="key missing")
    with TestClient(create_app(services)) as client:
        r = client.post("/api/chat", json={"question": "q?"})
    assert r.status_code == 502 and r.json()["error"] == "key missing"


def test_rejects_bad_conversation_id(make_services):
    services, _ = make_services([])
    with TestClient(create_app(services)) as client:
        r = client.post("/api/chat", json={"question": "q?", "conversation_id": "../../etc"})
    assert r.status_code == 422
