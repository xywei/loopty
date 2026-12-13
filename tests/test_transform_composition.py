"""Recipes compose by their checked effects on ordinary schedules."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from examples.reshape_layouts import transpose
from examples.stencil_skew import jacobi
from examples.typed_gemm import matmul
from lanky.ledger import Status

from loopty import IllegalCast, Schedule
from loopty.stdlib.transforms import compose, register_tile, variants


def _evidence(schedule):
    return [(f.id, f.status, f.rests_on) for f in schedule.facts()]


@pytest.mark.parametrize("kernel", [matmul, transpose])
def test_associativity_and_identity_keep_the_same_cast_evidence(kernel):
    base = Schedule(kernel)

    def tile(s):
        return s.tile(kernel.i, kernel.j, 2, 4)

    def rows(s):
        return s.tag(kernel.i.inner, "ilp")

    def cols(s):
        return s.tag(kernel.j.inner, "ilp")

    expected = cols(rows(tile(base)))
    assert compose()(base) is base
    assert len(expected.history) == 3
    assert _evidence(expected)
    for recipe in (
        compose(tile, rows, cols),
        compose(compose(tile, rows), cols),
        compose(tile, compose(rows, cols)),
        compose(compose(), tile, rows, cols, compose()),
    ):
        actual = recipe(base)
        assert actual.history == expected.history
        assert actual.key == expected.key
        assert _evidence(actual) == _evidence(expected)
    assert base.history == ()


def test_variants_preserve_labels_and_examples_and_start_from_the_same_base():
    a = np.arange(15.0).reshape(3, 5)
    base = Schedule(transpose).example(a=a, b=np.empty((5, 3)))
    tile = partial(register_tile, first=transpose.i, second=transpose.j)
    choices = {"plain": compose(), "small": partial(tile, rows=2), "large": tile}
    schedules = dict(variants(base, choices))
    assert list(schedules) == list(choices)
    assert schedules["plain"] is base
    for name in ("small", "large"):
        result = schedules[name]
        assert result.examples["a"] is a
        assert len(result.history) == 2
        out = np.full((5, 3), np.nan)
        result.compiled()(a=a, b=out)
        np.testing.assert_array_equal(out, a.T)
    assert schedules["small"].key != schedules["large"].key
    assert not base.history


def test_variant_stream_is_lazy_and_stops_with_original_refusal():
    base = Schedule(jacobi, sizes={"nt": 16, "nx": 16})
    requested = []

    def tile(s):
        return s.tile(jacobi.t, jacobi.i, 8, 8)

    def options():
        requested.append("skew first")
        yield "skew first", compose(lambda s: s.skew(jacobi.i, by=jacobi.t), tile)
        requested.append("direct")
        yield "direct", compose(tile, lambda s: pytest.fail("ran past refusal"))
        pytest.fail("consumed a later option")

    stream = variants(base, options())
    assert not requested
    label, candidate = next(stream)
    assert requested == [label] == ["skew first"]
    assert len(candidate.history) == 2
    with pytest.raises(IllegalCast) as refused:
        next(stream)
    assert requested == ["skew first", "direct"]
    assert refused.value.fact.status is Status.REFUTED
    assert refused.value.witness
    assert "direct" in refused.value.__notes__[-1]
    assert not base.history


def test_transform_must_return_a_schedule_for_the_input_source():
    base = Schedule(transpose)
    with pytest.raises(TypeError, match="return a Schedule"):
        compose(lambda s: None)(base)
    with pytest.raises(ValueError, match="different source"):
        next(variants(base, {"other": lambda s: Schedule(matmul)}))


def test_lifting_a_rewrite_preserves_its_prerequisite_and_comparison():
    from loopty.stdlib.identities import exp_as_exp2
    from test_math_exp2 import inputs, weights

    def rewrite(s):
        return s.rewrite(weights.p, by=exp_as_exp2)

    def split(s):
        return s.split(weights.i, 4)

    base = Schedule(weights).example(**inputs())
    [(label, result)] = variants(base, {"base two": compose(rewrite, split)})
    assert label == "base two"
    assert _evidence(result) == _evidence(split(rewrite(base)))
    (rewrite_row,) = [f for f in result.facts() if f.kind == "rewrite"]
    assert exp_as_exp2.fact_id in rewrite_row.rests_on
    (comparison,) = [f for f in result.facts() if f.kind == "rewrite-compared"]
    assert comparison.status is Status.TESTED
