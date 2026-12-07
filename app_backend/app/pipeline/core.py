"""Step workflow shared by ingestion and retrieval (DESIGN §9.2).

A pipeline is an ordered list of steps that pass one context object along.
Each step reads and writes fields on that context, so a step can be replaced
by another implementation, or a new step inserted, without touching the rest.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from typing import Any, Protocol

log = logging.getLogger(__name__)


class Step(Protocol):
    name: str

    def run(self, ctx: Any) -> Any: ...


class PerDocumentStep:
    """Base for ingestion steps that work one document at a time."""

    name = "per_document"

    def run(self, ctx: Any) -> Any:
        for doc in ctx.documents:
            self.process(doc, ctx)
        return ctx

    def process(self, doc: Any, ctx: Any) -> None:
        raise NotImplementedError


class Pipeline:
    def __init__(self, steps: Iterable[Step]) -> None:
        self.steps: list[Step] = list(steps)
        names = self.step_names
        if len(names) != len(set(names)):
            raise ValueError(f"step names must be unique: {names}")

    @property
    def step_names(self) -> list[str]:
        return [s.name for s in self.steps]

    def run(self, ctx: Any) -> Any:
        """Run every step in order; per-step seconds go to `ctx.timings` if present."""
        timings = getattr(ctx, "timings", None)
        for step in self.steps:
            started = time.perf_counter()
            ctx = step.run(ctx)
            elapsed = time.perf_counter() - started
            if timings is not None:
                timings[step.name] = elapsed
            log.debug("step %s took %.3fs", step.name, elapsed)
        return ctx

    # Composition helpers return a new pipeline, so a base pipeline can be reused.
    def replace(self, name: str, step: Step) -> Pipeline:
        return Pipeline([step if s.name == name else s for s in self._require(name)])

    def insert_after(self, name: str, step: Step) -> Pipeline:
        out: list[Step] = []
        for s in self._require(name):
            out.append(s)
            if s.name == name:
                out.append(step)
        return Pipeline(out)

    def insert_before(self, name: str, step: Step) -> Pipeline:
        out: list[Step] = []
        for s in self._require(name):
            if s.name == name:
                out.append(step)
            out.append(s)
        return Pipeline(out)

    def remove(self, name: str) -> Pipeline:
        return Pipeline([s for s in self._require(name) if s.name != name])

    def _require(self, name: str) -> list[Step]:
        if name not in self.step_names:
            raise KeyError(f"no step named {name!r}; steps are {self.step_names}")
        return self.steps
