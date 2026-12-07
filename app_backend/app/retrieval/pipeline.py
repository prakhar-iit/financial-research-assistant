"""The one place that assembles the retrieval pipeline."""

from __future__ import annotations

from app.core.config import Settings
from app.core.ports import ChunkStore, Embedder, Reranker
from app.pipeline.core import Pipeline
from app.retrieval.models import Hit, RetrievalContext, RetrievalRequest
from app.retrieval.steps import EmbedQuery, HybridSearch, Rerank, SectionCap, TopK


def build_retrieval_pipeline(settings: Settings, embedder: Embedder, store: ChunkStore,
                             reranker: Reranker | None = None) -> Pipeline:
    pipeline = Pipeline(
        [
            EmbedQuery(embedder),
            HybridSearch(store, candidates=settings.search_candidates),
            SectionCap(settings.max_hits_per_section),
            TopK(),
        ]
    )
    # Optional: re-score the candidates before the section cap.
    return pipeline.insert_after("hybrid_search", Rerank(reranker)) if reranker else pipeline


def retrieve(pipeline: Pipeline, request: RetrievalRequest) -> tuple[list[Hit], dict[str, float]]:
    ctx = pipeline.run(RetrievalContext(request=request))
    return ctx.results, ctx.timings
