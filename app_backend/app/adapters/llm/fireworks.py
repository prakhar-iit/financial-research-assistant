"""ModelProvider adapter for Fireworks' OpenAI-compatible Chat Completions API."""

from __future__ import annotations

from agents import Model, OpenAIChatCompletionsModel
from openai import AsyncOpenAI


class FireworksModelProvider:
    def __init__(self, api_key: str | None, base_url: str, max_retries: int = 1) -> None:
        # The OpenAI client refuses to start without a key. A placeholder lets the
        # server boot; the runner reports the missing key before calling the model.
        self._client = AsyncOpenAI(
            api_key=api_key or "missing-api-key",
            base_url=base_url,
            max_retries=max_retries,
        )

    def get_model(self, name: str) -> Model:
        return OpenAIChatCompletionsModel(model=name, openai_client=self._client)
