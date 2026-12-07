# Financial Research Assistant

An agentic RAG assistant that answers analysts' questions on Apple, Microsoft and Alphabet (FY2024–FY2025). One agent decides, per question, whether to query a SQL financial database, search the 10-K filings, or both, and cites every figure to its source and page.

**Report:** [design, retrieval, evaluation and trade-offs](https://prakhar-iit.github.io/projects/financial-research-assistant/)

- **96.9%** answer accuracy on 114 questions over two runs
- **0.97** Hit@3 with hybrid search and a reranker (0.93 without)
- **0.3 s** to first words, about 6 s for a full answer

## Run it

**Requirements:** Python 3.11+, [uv](https://github.com/astral-sh/uv), and a [Fireworks](https://fireworks.ai) API key for the models. Node is only needed to change the UI (a prebuilt `app_ui/dist/` is included). The data and the PDF index are included, so there is no ingestion step.

```bash
cp .env.example .env       # then set FIREWORKS_API_KEY in .env
./run.sh                   # creates .venv, installs requirements, serves http://localhost:8000
```

Open http://localhost:8000 for the chat UI.

**Environment variables** (in `.env`; see `.env.example`): `FIREWORKS_API_KEY` is the only required one. `AGENT_MODEL` defaults to `accounts/fireworks/models/deepseek-v4p1-flash`; turn and search limits, the reranker and retrieval sizes are optional and listed with their defaults in `.env.example`.

## API

```bash
# JSON
curl -s -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"question": "What was Apple total revenue in FY2025?"}'

# SSE: events meta, step, evidence, token ({"delta": ...}, answer text as it is written),
#      answer (once, {"content": ...}, the full answer), done, error
curl -sN -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' -d '{"question": "..."}'
```

A request without `conversation_id` starts a new conversation. Send back the `conversation_id` from the response (or the `meta` event) to ask follow-ups.

## How it works

- **Agent:** OpenAI Agents SDK with DeepSeek V4.1 Flash on Fireworks, three tools: `query_sql`, `search_filings` and `read_section`. The system prompt is in `app_backend/prompts/agent_instructions.md`.
- **Database:** the agent writes SQLite itself; the tool runs it read-only with a row limit and timeout.
- **Filings:** an ingestion pipeline turns the six 10-Ks into section-aware chunks with LLM table summaries; retrieval is LanceDB hybrid search (16 candidates), Qwen3 Reranker 8B, a cap of 2 hits per section and the top 3 per filing.
- **Modular pipelines:** ingestion and retrieval are ordered lists of named steps on one shared pipeline core (`app_backend/app/pipeline/core.py`). Steps depend only on interfaces (`app_backend/app/core/ports.py`), and the concrete Fireworks and LanceDB adapters are wired in `app_backend/app/bootstrap.py`.

## Rebuild the PDF index

Only needed if the filings or the ingestion pipeline change.

```bash
PYTHONPATH=app_backend .venv/bin/python -m app.ingest   # ~90 s first time; writes data/index/
```

## Evaluation

Results go to `local_dev/eval_results/`.

```bash
.venv/bin/python -m app_eval.retrieval.build_tool_set   # 60 tool-level + 30 blind queries, checked against the index
.venv/bin/python -m app_eval.retrieval.run              # the agent's retrieval (hybrid 16 -> rerank -> top 3)
.venv/bin/python -m app_eval.retrieval.run --set blind  # 30 queries written before their answers were looked up
.venv/bin/python -m app_eval.agent_metrics run          # 104 questions through the agent: latency, tokens, tool calls
.venv/bin/python -m app_eval.agent_metrics run --repeats 2
.venv/bin/python -m app_eval.agent_metrics report --live   # every stored UI/API run
```

## Develop

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest                  # offline tests, no API key needed
cd app_ui && npm install && npm run dev     # UI on :5173, proxies /api to :8000
cd app_ui && npm run build                  # refresh app_ui/dist
```

## Layout

| Folder | Contents |
|---|---|
| `app_backend/app/` | API, agent, tools, retrieval, ingestion, adapters |
| `app_backend/prompts/` | System prompt, including the data rules |
| `app_ui/` | React UI (prebuilt `dist/` is served by the backend) |
| `app_test_suite/` | pytest suite |
| `app_eval/` | evaluation code and question sets |
| `data/` | SQLite financial database, the six 10-K PDFs (public SEC filings) and the prebuilt index |
| `local_dev/` | created at run time, not committed: conversations, traces, caches, eval outputs |
