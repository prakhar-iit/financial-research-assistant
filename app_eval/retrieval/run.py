"""Evaluate the retrieval pipeline (hybrid).

Two query sets:
- tool (default): app_eval/retrieval/tool_queries.jsonl, 60 queries written the way the
  agent calls `search_filings` (one need, one filing, with filters). This measures the
  retrieval tool itself.
- blind: app_eval/retrieval/blind_queries.jsonl, 30 tool-level queries written before any
  answer was looked up (labels found afterwards from the filing text).
- questions: app_eval/retrieval/retrieval_set.jsonl, the user's whole question passed
  verbatim. Kept only as a contrast; the agent never searches like this.

A hit is relevant when it comes from a gold document and its page range overlaps
a gold page. Metrics:
- Hit@k: at least one relevant hit in the top k (k = 5, 8, 20)
- MRR: 1 / rank of the first relevant hit (top 20)
- Page coverage@8: share of gold (document, page) pairs covered by the top 8
- Doc coverage@8: share of gold documents with a relevant hit in the top 8
  (matters for questions that span several filings)
- Evidence@8 (tool set): a relevant hit in the top 8 whose text also matches the
  query's evidence regex, i.e. the chunk really contains the answer, not just its page
- Latency of the whole retrieval pipeline per query (p50 / p95)

By default it evaluates the agent's pipeline: SEARCH_CANDIDATES hybrid candidates (16),
reranked, cut to SEARCH_K (3).

    python -m app_eval.retrieval.run                   # tool-level set, filters as the agent would set them
    python -m app_eval.retrieval.run --set blind
    python -m app_eval.retrieval.run --set questions   # whole questions passed verbatim (contrast only)
    python -m app_eval.retrieval.run --no-rerank --k 8 # hybrid only, scored at 8
    SEARCH_CANDIDATES=40 python -m app_eval.retrieval.run --k 5   # other settings via env
    python -m app_eval.retrieval.run --no-filters
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
from datetime import datetime
from pathlib import Path

from app.adapters.embeddings.fireworks import FireworksEmbedder
from app.adapters.filings.lancedb_store import LanceDBStore
from app.adapters.rerank.fireworks import FireworksReranker
from app.core.config import load_settings
from app.retrieval.models import Hit, RetrievalRequest
from app.retrieval.pipeline import build_retrieval_pipeline, retrieve

SETS = {"tool": Path(__file__).with_name("tool_queries.jsonl"),
        "blind": Path(__file__).with_name("blind_queries.jsonl"),
        "questions": Path(__file__).with_name("retrieval_set.jsonl")}
RESULTS = Path(__file__).resolve().parents[2] / "local_dev" / "eval_results"  # run outputs stay local
KS = (5, 8, 20)


def is_relevant(hit: Hit, gold: list[dict]) -> bool:
    return any(g["doc_id"] == hit.doc_id and any(hit.page_start <= p <= hit.page_end for p in g["pages"]) for g in gold)


def score_query(hits: list[Hit], gold: list[dict], evidence: str | None = None, cutoff: int = 8) -> dict:
    """Hit@5/8/20 plus Hit, page/doc coverage and evidence at `cutoff` (the k the agent would see)."""
    relevant = [is_relevant(h, gold) for h in hits]
    first = next((i + 1 for i, r in enumerate(relevant) if r), None)
    top8 = hits[:cutoff]
    pairs = [(g["doc_id"], p) for g in gold for p in g["pages"]]
    covered = {(d, p) for d, p in pairs if any(h.doc_id == d and h.page_start <= p <= h.page_end for h in top8)}
    docs_hit = {g["doc_id"] for g in gold if any(is_relevant(h, [g]) for h in top8)}
    extra = {}
    if evidence:
        extra[f"evidence@{cutoff}"] = int(any(r and re.search(evidence, h.text, re.I) for h, r in zip(top8, relevant)))
    return {
        **{f"hit@{k}": int(any(relevant[:k])) for k in sorted({*KS, cutoff})},
        **extra,
        "mrr": 1 / first if first else 0.0,
        f"page_coverage@{cutoff}": len(covered) / len(pairs),
        f"doc_coverage@{cutoff}": len(docs_hit) / len(gold),
        "first_relevant_rank": first,
        "missed_pages": sorted(f"{d} p.{p}" for d, p in set(pairs) - covered),
    }


def summarize(rows: list[dict], cutoff: int = 8) -> dict:
    keys = [f"hit@{k}" for k in sorted({*KS, cutoff})] + ["mrr", f"page_coverage@{cutoff}", f"doc_coverage@{cutoff}"]
    out = {k: round(statistics.mean(r["metrics"][k] for r in rows), 3) for k in keys}
    ev = [r["metrics"][f"evidence@{cutoff}"] for r in rows if f"evidence@{cutoff}" in r["metrics"]]
    out[f"evidence@{cutoff}"] = round(statistics.mean(ev), 3) if ev else None
    lat = sorted(r["latency_ms"] for r in rows)
    out["latency_p50_ms"] = round(statistics.median(lat))
    out["latency_p95_ms"] = round(lat[int(0.95 * (len(lat) - 1))])
    out["queries"] = len(rows)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=sorted(SETS), default="tool", help="query set to evaluate")
    parser.add_argument("--no-filters", action="store_true", help="search all filings, no company/year filters")
    parser.add_argument("--no-rerank", action="store_true", help="hybrid search only, without the reranker")
    parser.add_argument("--label", default=None, help="name for this run in the results file (default: hybrid or hybrid_rerank)")
    parser.add_argument("--k", type=int, default=None, help="cutoff for coverage and evidence (default: SEARCH_K, what the agent sees)")
    parser.add_argument("--show", type=int, default=3, help="top hits to print for each miss")
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = load_settings()
    store = LanceDBStore(settings.index_dir)
    embedder = FireworksEmbedder(settings.fireworks_api_key, settings.fireworks_base_url, settings.embedding_model, settings.embedding_dims)
    use_rerank = bool(settings.rerank_model) and not args.no_rerank
    reranker = FireworksReranker(settings.fireworks_api_key, settings.fireworks_base_url, settings.rerank_model) if use_rerank else None
    pipeline = build_retrieval_pipeline(settings, embedder, store, reranker)
    args.k = args.k or settings.search_k
    args.label = args.label or (f"c{settings.search_candidates}_" + ("hybrid_rerank" if use_rerank else "hybrid"))
    queries = [json.loads(line) for line in SETS[args.set].read_text().splitlines() if line.strip()]

    rows = []
    for q in queries:
        f = {} if args.no_filters else q["filters"]
        request = RetrievalRequest(q["query"], f.get("companies"), f.get("fiscal_years"), None, k=max(KS))
        hits, timings = retrieve(pipeline, request)
        metrics = score_query(hits, q["gold"], q.get("evidence"), args.k)
        rows.append({
            "id": q["id"], "query": q["query"], "tier": q.get("tier"), "gold": q["gold"],
            "kind": q.get("kind"), "style": q.get("style"), "from": q.get("from"), "evidence": q.get("evidence"),
            "latency_ms": round(1000 * sum(timings.values())), "metrics": metrics,
            "step_ms": {k: round(1000 * v) for k, v in timings.items()},
            "top_hits": [{"chunk_id": h.chunk_id, "pages": [h.page_start, h.page_end], "type": h.type,
                          "relevant": is_relevant(h, q["gold"]), "section": " › ".join(h.section_path)[-120:]}
                         for h in hits[:8]],
        })

    K = args.k
    summary = summarize(rows, K)
    groups: dict[str, dict] = {}
    if args.set in ("tool", "blind"):
        for field in ("kind", "style"):
            for value in sorted({r[field] for r in rows}):
                groups[f"{field}={value}"] = summarize([r for r in rows if r[field] == value], K)
        for company in sorted({r["gold"][0]["doc_id"].split("-FY")[0] for r in rows}):
            groups[f"company={company}"] = summarize([r for r in rows if r["gold"][0]["doc_id"].startswith(company)], K)
    else:
        for n in sorted({len(r["gold"]) for r in rows}):
            groups[f"{n}_filing(s)"] = summarize([r for r in rows if len(r["gold"]) == n], K)
    result = {
        "label": args.label,
        "set": args.set,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "filters": not args.no_filters,
        "pipeline": pipeline.step_names,
        "settings": {"search_candidates": settings.search_candidates, "max_hits_per_section": settings.max_hits_per_section, "cutoff_k": K},
        "index": {k: store.manifest().get(k) for k in ("chunking_strategy", "embedding_model", "embedding_dims", "built_at", "chunks")},
        "summary": summary,
        "step_ms_p50": {k: round(statistics.median(r["step_ms"][k] for r in rows)) for k in rows[0]["step_ms"]},
        "tokens": {"embedding_model": settings.embedding_model, "rerank": reranker.tokens_used if reranker else 0},
        "groups": groups,
        "queries": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"retrieval_{args.set}_{args.label}{'' if K == 8 else f'_k{K}'}{'_nofilters' if args.no_filters else ''}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(result, indent=1))

    print(f"Retrieval eval ({args.set} set): {summary['queries']} queries, pipeline {' -> '.join(pipeline.step_names)}, filters={'on' if not args.no_filters else 'off'}")
    cols = sorted({*KS, K})
    print("| Subset | n | " + " | ".join(f"Hit@{k}" for k in cols) + f" | MRR | Page cov@{K} | Doc cov@{K} | Evidence@{K} | p50 ms | p95 ms |")
    print("|---" * (len(cols) + 8) + "|")
    for name, s in [("all", summary), *groups.items()]:
        ev = s[f"evidence@{K}"]
        print(f"| {name} | {s['queries']} | " + " | ".join(str(s[f"hit@{k}"]) for k in cols)
              + f" | {s['mrr']} | {s[f'page_coverage@{K}']} | {s[f'doc_coverage@{K}']} | {ev if ev is not None else '-'} "
              f"| {s['latency_p50_ms']} | {s['latency_p95_ms']} |")
    weak = [r for r in rows if not r["metrics"][f"hit@{K}"] or r["metrics"].get(f"evidence@{K}") == 0]
    print(f"\nMisses at k={K}, or page found but no chunk with the evidence ({len(weak)}):")
    for r in weak:
        m = r["metrics"]
        tag = "MISS" if not m[f"hit@{K}"] else "NO-EVIDENCE"
        print(f"  {r['id']} {tag} rank={m['first_relevant_rank']} [{r.get('kind')}/{r.get('style')}] "
              f"gold={[(g['doc_id'], g['pages']) for g in r['gold']]} :: {r['query'][:90]}")
        for h in r["top_hits"][: args.show]:
            print(f"      p.{h['pages'][0]}-{h['pages'][1]} {h['type']:5} {'✓' if h['relevant'] else '✗'} {h['section'][-90:]}")
    print("\nStep latency p50 (ms):", result["step_ms_p50"], "| rerank tokens:", result["tokens"]["rerank"])
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
