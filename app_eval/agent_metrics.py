"""Agent-level metrics by question type (SQL only, PDF only, SQL + PDF).

Every agent run already stores its metrics in the trace (`runs.metrics_json`, see
app/agent/metrics.py). This script runs a question set through the real agent and
reports percentiles per question type, or reports on runs that are already stored.

    python -m app_eval.agent_metrics run                          # all 104 questions
    python -m app_eval.agent_metrics run --repeats 2              # each twice
    python -m app_eval.agent_metrics report                      # latest batch
    python -m app_eval.agent_metrics report --batch 20261125-140000
    python -m app_eval.agent_metrics report --live               # every stored run that has metrics (no types)

Runs are tagged by their conversation id: eval-<batch>-<question id>-r<repeat>.
Reports go to local_dev/eval_results/agent_metrics_<batch>.{md,json}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import re
import sqlite3
import statistics
from datetime import datetime
from pathlib import Path

from app.bootstrap import build_services
from app.core.config import load_settings
from app.core.events import Done

ROOT = Path(__file__).resolve().parents[1]
QUESTION_SETS = {
    "extended": ROOT / "app_eval" / "extended_questions.json",
}
RESULTS = ROOT / "local_dev" / "eval_results"
CONVERSATION = re.compile(r"^eval-(?P<batch>.+)-(?P<qid>(?:q|ext)_\d+)-r(?P<rep>\d+)$")
PERCENTILES = (50, 90, 95, 99)
TYPE_NAMES = {"sql": "SQL only", "pdf": "PDF only", "pdf+sql": "SQL + PDF", "none": "No source needed"}

# (metric, label, unit) in report order; values come from runs.metrics_json.
METRICS = [
    ("ttft_ms", "TTFT", "ms"),
    ("answer_start_ms", "First token of the answering call", "ms"),
    ("total_ms", "Total latency", "ms"),
    ("model_ms", "Model time", "ms"),
    ("tool_ms", "Tool time", "ms"),
    ("search_ms_per_call", "Search latency per call", "ms"),
    ("llm_calls", "LLM calls", ""),
    ("tool_calls", "Tool calls", ""),
    ("searches", "Filing searches", ""),
    ("repeated_tool_calls", "Repeated tool calls", ""),
    ("repeated_search_hits", "Repeated search hits", ""),
    ("input_tokens", "Input tokens", ""),
    ("cached_tokens", "Cached input tokens", ""),
    ("cache_pct", "Cache hit", "%"),
    ("uncached_input_tokens", "Uncached input tokens", ""),
    ("output_tokens", "Output tokens", ""),
    ("reasoning_tokens", "Reasoning tokens", ""),
    ("answer_output_tokens", "Answer tokens (last call)", ""),
    ("tool_output_tokens_est", "Tool output tokens (est.)", ""),
    ("rerank_tokens_est", "Rerank tokens (est.)", ""),
]


def load_questions(which: str) -> list[dict]:
    return json.loads(QUESTION_SETS[which].read_text())


def question_type(q: dict) -> str:
    return "+".join(sorted(q.get("required_modalities") or [])) or "none"


# --- run --------------------------------------------------------------------
async def run_batch(questions: list[dict], batch: str, repeats: int) -> None:
    runner = build_services().runner
    total = len(questions) * repeats
    for rep in range(1, repeats + 1):
        for i, q in enumerate(questions, 1):
            done = None
            async for event in runner.run(q["question"], conversation_id=f"eval-{batch}-{q['id']}-r{rep}"):
                if isinstance(event, Done):
                    done = event
            n = (rep - 1) * len(questions) + i
            print(f"[{n}/{total}] {q['id']} {question_type(q):8} {done.status:9} {done.latency_ms / 1000:5.1f}s "
                  f"ttft {((done.ttft_ms or 0) / 1000):.2f}s in {done.input_tokens:,} (cached {done.cached_tokens:,}) "
                  f"out {done.output_tokens:,}", flush=True)


# --- report -----------------------------------------------------------------
def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile. With few runs the high percentiles equal the maximum."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def flatten(metrics: dict) -> dict[str, float]:
    row = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None}
    retrieval = metrics.get("retrieval") or {}
    row["searches"] = retrieval.get("searches", 0)
    row["rerank_tokens_est"] = retrieval.get("rerank_tokens_est", 0)
    search = (metrics.get("by_tool") or {}).get("search_filings")
    if search:
        row["search_ms_per_call"] = search["ms"] / search["calls"]
    return row


def summarize(rows: list[dict]) -> dict:
    out = {"runs": len(rows), "status": {}}
    for r in rows:
        out["status"][r["status"]] = out["status"].get(r["status"], 0) + 1
    for key, _, _ in METRICS:
        values = [r["m"][key] for r in rows if r["m"].get(key) is not None]
        if values:
            out[key] = {"mean": statistics.mean(values), **{f"p{p}": percentile(values, p) for p in PERCENTILES},
                        "max": max(values), "n": len(values)}
    return out


def fmt(value: float, unit: str) -> str:
    if unit == "ms":
        return f"{value / 1000:.2f} s"
    if unit == "%":
        return f"{value:.0f}%"
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def to_markdown(title: str, groups: dict[str, dict]) -> str:
    lines = [f"# {title}", "",
             "Percentiles are nearest-rank, so with few runs p95 and p99 equal the maximum.", ""]
    for name, s in groups.items():
        status = ", ".join(f"{k} {v}" for k, v in sorted(s["status"].items()))
        lines += [f"## {name} ({s['runs']} runs: {status})", "",
                  "| Metric | mean | p50 | p90 | p95 | p99 | max |", "|---|---|---|---|---|---|---|"]
        for key, label, unit in METRICS:
            if key in s:
                v = s[key]
                lines.append(f"| {label} | " + " | ".join(fmt(v[c], unit) for c in ("mean", "p50", "p90", "p95", "p99", "max")) + " |")
        lines.append("")
    return "\n".join(lines)


def load_runs(batch: str | None, live: bool) -> tuple[str, list[dict]]:
    db = sqlite3.connect(load_settings().app_state_db)
    rows = db.execute("SELECT conversation_id, status, metrics_json, created_at FROM runs ORDER BY created_at").fetchall()
    if live:
        runs = [{"type": "all", "status": s, "m": flatten(json.loads(m))} for c, s, m, _ in rows
                if m and m != "{}" and not c.startswith("eval-")]
        return "live", runs
    tagged = [(CONVERSATION.match(c), s, m) for c, s, m, _ in rows]
    tagged = [(t, s, m) for t, s, m in tagged if t]
    if not tagged:
        raise SystemExit("No eval runs found. Run: python -m app_eval.agent_metrics run")
    batch = batch or tagged[-1][0]["batch"]
    types = {q["id"]: question_type(q) for q in load_questions("extended")}
    runs = [{"type": types.get(t["qid"], "none"), "qid": t["qid"], "status": s, "m": flatten(json.loads(m))}
            for t, s, m in tagged if t["batch"] == batch and m and m != "{}"]
    return batch, runs


def report(batch: str | None, live: bool) -> None:
    batch, runs = load_runs(batch, live)
    groups: dict[str, dict] = {}
    if not live:
        for t in ("sql", "pdf", "pdf+sql", "none"):
            subset = [r for r in runs if r["type"] == t]
            if subset:
                groups[TYPE_NAMES[t]] = summarize(subset)
    groups["All questions"] = summarize(runs)
    title = f"Agent metrics: {'live runs' if live else 'batch ' + batch} ({load_settings().agent_model})"
    md = to_markdown(title, groups)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"agent_metrics_{batch}.md").write_text(md)
    (RESULTS / f"agent_metrics_{batch}.json").write_text(json.dumps(groups, indent=1))
    print(md)
    print(f"Saved {RESULTS / f'agent_metrics_{batch}.md'}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a question set through the agent and record metrics")
    run.add_argument("--set", choices=["extended"], default="extended")
    run.add_argument("--repeats", type=int, default=1, help="run each question this many times (variance)")
    run.add_argument("--batch", default=None, help="name for this batch (default: a timestamp)")
    rep = sub.add_parser("report", help="percentiles per question type")
    rep.add_argument("--batch", default=None, help="batch to report (default: the latest)")
    rep.add_argument("--live", action="store_true", help="every stored non-eval run with metrics")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "run":
        batch = args.batch or datetime.now().strftime("%Y%m%d-%H%M%S")
        asyncio.run(run_batch(load_questions(args.set), batch, args.repeats))
        report(batch, live=False)
    else:
        report(args.batch, args.live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
