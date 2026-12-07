from dataclasses import dataclass, field

import pytest

from app.pipeline.core import Pipeline


@dataclass
class Ctx:
    trail: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


class Mark:
    def __init__(self, name: str, label: str | None = None) -> None:
        self.name, self.label = name, label or name

    def run(self, ctx: Ctx) -> Ctx:
        ctx.trail.append(self.label)
        return ctx


def test_steps_run_in_order_and_are_timed():
    ctx = Pipeline([Mark("a"), Mark("b"), Mark("c")]).run(Ctx())
    assert ctx.trail == ["a", "b", "c"]
    assert set(ctx.timings) == {"a", "b", "c"}


def test_replace_insert_and_remove_return_new_pipelines():
    base = Pipeline([Mark("a"), Mark("b")])
    assert base.replace("b", Mark("b", "B2")).run(Ctx()).trail == ["a", "B2"]
    assert base.insert_after("a", Mark("x")).run(Ctx()).trail == ["a", "x", "b"]
    assert base.insert_before("a", Mark("x")).run(Ctx()).trail == ["x", "a", "b"]
    assert base.remove("a").run(Ctx()).trail == ["b"]
    assert base.run(Ctx()).trail == ["a", "b"]  # base unchanged


def test_unknown_or_duplicate_step_names_fail_fast():
    with pytest.raises(KeyError):
        Pipeline([Mark("a")]).replace("zzz", Mark("z"))
    with pytest.raises(ValueError):
        Pipeline([Mark("a"), Mark("a")])
