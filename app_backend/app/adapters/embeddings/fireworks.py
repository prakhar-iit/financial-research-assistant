"""Embedder adapter: Qwen3 Embedding 8B on Fireworks serverless (OpenAI-compatible API)."""

from __future__ import annotations

import numpy as np
from openai import OpenAI

# Qwen3 embeddings work best with an instruction on the query side only.
QUERY_INSTRUCTION = "Instruct: Given a question about a company's 10-K filing, retrieve passages that answer it\nQuery: "


class FireworksEmbedder:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        dims: int,
        batch_size: int = 32,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.dims = dims
        self._batch_size = batch_size
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries, timeout=120)
        self.tokens_used = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed(texts[start : start + self._batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([QUERY_INSTRUCTION + text])[0]

    def _embed(self, batch: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self.model, input=batch, dimensions=self.dims)
        self.tokens_used += response.usage.prompt_tokens if response.usage else 0
        matrix = np.array([d.embedding for d in sorted(response.data, key=lambda d: d.index)], dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12  # cosine via dot product
        return matrix.tolist()
