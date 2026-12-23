"""Only successful structural isl checks are reusable within an opt-in scope."""

import re
from contextvars import copy_context
from pathlib import Path

import islpy as isl
import pytest
from examples.reshape_layouts import transpose as k

from loopty import Schedule
from loopty.verify import oracle


def test_reuse_page():
    page = Path(__file__).parents[1] / "docs/reuse.md"
    for example in re.findall(r"```python\n(.*?)```", page.read_text(), re.S):
        exec(example, {})


def test_split_changes_the_question():
    base = Schedule(k)
    with oracle.reuse_decisions() as stats:
        base.split(k.i, 4)
        first = stats.misses
        base.split(k.i, 4)
        assert stats.misses == first and stats.hits
        base.split(k.i, 8)
        assert stats.misses > first


def test_key_includes_primitive_and_all_operands_even_on_collision(monkeypatch):
    monkeypatch.setattr(oracle._Operand, "__hash__", lambda _: 0)
    points = isl.Set("{[i]: 0<=i<4}")
    larger = isl.Set("{[i]: 0<=i<=4}")
    identity = points.identity()
    with oracle.reuse_decisions() as stats:
        assert oracle.is_subset(points, larger)
        assert oracle.is_subset(large=larger.copy(), small=points.copy())
        assert stats.hits == 1
        assert not oracle.is_subset(larger, points)
        assert oracle.is_bijective(identity)
        assert not oracle.is_empty(identity)
        assert oracle.is_bijection_on(identity, points)
        assert not oracle.is_bijection_on(identity, larger)
        assert not oracle.is_bijective(isl.Map("{[i]->[0]}"))
        assert oracle.is_monotone(identity, isl.Map("{[1]->[2]}"))
        assert not oracle.is_monotone(identity, isl.Map("{[2]->[1]}"))


def test_context_and_parameter_identity():
    formula = "[n] -> {[i]: i=n}"
    original = isl.Set(formula)
    other = isl.Set.read_from_str(isl.Context(), formula)
    renamed = isl.Set("[m] -> {[i]: i=m}")
    with oracle.reuse_decisions() as stats:
        assert oracle.is_subset(original, original)
        assert oracle.is_subset(other, other)
        assert not oracle.is_subset(original, renamed)
        assert stats == oracle.DecisionStats(hits=0, misses=3)


def test_refutations_keep_fresh_witnesses_and_labels():
    points = isl.Set("[n] -> {[i]: n=3 and i=n}")
    with oracle.reuse_decisions() as stats:
        first = oracle.decide(oracle.Empty(points, labels=("row",)))
        first.parameters["n"] = 17
        second = oracle.decide(oracle.Empty(points, labels=("col",)))
        assert second.parameters == {"n": 3}
        assert "row" in first.detail and "col" in second.detail
        assert stats.hits == 0 and stats.misses == 2


def test_a_cached_refutation_is_the_callers_to_change(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    points = isl.Set("[n] -> {[i]: n=3 and i=n}")
    for _ in range(3):  # decided, then twice from the cache
        verdict = oracle.decide(oracle.Empty(points))
        assert verdict.parameters == {"n": 3}
        verdict.parameters["n"] = 17


def test_lru_and_scope_lifetime():
    a, b, c = [isl.Set(f"{{[i]: i={i}}}") for i in range(3)]

    def check(points):
        assert oracle.is_subset(points, points)

    with oracle.reuse_decisions(capacity=2) as outer:
        for p in (a, b, a, c, a, b):
            check(p)
        assert outer == oracle.DecisionStats(hits=2, misses=4)
        with pytest.raises(RuntimeError), oracle.reuse_decisions() as inner:
            check(a)
            copied = copy_context()
            raise RuntimeError()
        check(a)
        assert outer.hits == 3
        copied.run(check, a)
        assert inner == oracle.DecisionStats(hits=0, misses=1)
    with oracle.reuse_decisions() as fresh:
        check(a)
        assert fresh.hits == 0


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True])
def test_invalid_capacity(capacity):
    with (
        pytest.raises(ValueError, match="positive integer"),
        oracle.reuse_decisions(capacity),
    ):
        pass
