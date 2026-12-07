"""TableSummarizer adapter: a Fireworks chat model describes a 10-K table in words (DESIGN §9.2).

The summary feeds keyword search, embeddings and reranking only; the agent always sees
the original table. It must not contain numbers, so nothing generated can be cited.
"""

from __future__ import annotations

import re

from openai import OpenAI

PROMPT_VERSION = "table-summary-v1"

SYSTEM = """You describe tables from SEC 10-K filings so that a search engine can find them.

Write 2 to 4 plain sentences that say:
- what the table reports (the metrics or line items), for which periods, and in what units;
- which businesses, segments, products, regions or categories its rows cover;
- other words an analyst might use for these items (for example "capital expenditures" or "capex" \
for purchases of property and equipment, "free cash flow" inputs, "headcount", "share buybacks").

Rules: do not write any numbers, amounts, percentages or years from the table cells, and do not \
interpret trends. Describe only what is in the table. Output the sentences only."""

# A 10-K reference ("Item 8", "Note 13") is kept; any other number, amount or percentage is removed.
_NUMBER = re.compile(r"\b(?:Item|Note)\s+\d+[A-C]?\b|([$€£]?\(?\d[\d,.]*\)?\s*%?)")

class FireworksTableSummarizer:
    def __init__(self, api_key: str, base_url: str, model: str, max_retries: int = 3) -> None:
        self.model = model
        self.version = f"{PROMPT_VERSION}:{model}"
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries, timeout=120)
        self.tokens_used = 0

    def summarize(self, context: str, table: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=300,
            reasoning_effort="none",  # a reasoning model otherwise spends the whole budget thinking
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Where it appears: {context}\n\nTable:\n{table}"}],
        )
        if response.usage:
            self.tokens_used += (response.usage.prompt_tokens or 0) + (response.usage.completion_tokens or 0)
        text = (response.choices[0].message.content or "").strip()
        return strip_numbers(text)


def strip_numbers(text: str) -> str:
    """Safety net for the no-numbers rule: remove any number the model still wrote."""
    text = _NUMBER.sub(lambda m: "" if m.group(1) else m.group(0), " ".join(text.split()))
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", text)).strip()
