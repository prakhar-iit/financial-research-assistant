"""Reranker adapter: Qwen3 Reranker 8B on Fireworks serverless (POST /inference/v1/rerank)."""

from __future__ import annotations

from openai import OpenAI


class FireworksReranker:
    def __init__(self, api_key: str, base_url: str, model: str, max_doc_chars: int = 4000, max_retries: int = 3) -> None:
        self.model = model
        self._max_doc_chars = max_doc_chars
        # The rerank endpoint isn't in the OpenAI SDK; its generic post() reuses auth and retries.
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries, timeout=60)
        self.tokens_used = 0

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, in the documents' order."""
        if not documents:
            return []
        body = {"model": self.model, "query": query, "return_documents": False,
                "documents": [d[: self._max_doc_chars] for d in documents]}
        response = self._client.post("/rerank", body=body, cast_to=object)
        self.tokens_used += (response.get("usage") or {}).get("prompt_tokens", 0)
        scores = [0.0] * len(documents)
        for item in response["data"]:
            scores[item["index"]] = float(item["relevance_score"])
        return scores
