"""Opaque unary calls and bounded indirect array reads in rewrite search."""

from __future__ import annotations

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp

pytest.importorskip("egglog")
pytest.importorskip("lanky.derivation")


@claim
def collect(
    a: Real, b: Real, x: Real
) -> (  # noqa: F821
    a * x + b * x == (a + b) * x  # noqa: F821
):
    """Collect identical Gaussian factors."""


def gaussian(x):
    return exp(-x * x)


@kernel
def repeated(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[m], Fin[n]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(
            a[i] * gaussian(x[idx[j]]) + b[j] * gaussian(x[idx[j]]) for j in idx.dom
        )


@kernel
def weighted(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[m], Fin[n]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    t: Real,
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        d = x[idx[i]] - a[idx[i]]
        w = exp(-(d * d) / (4.0 * t))
        y[i] = a[idx[i]] * w + b[idx[i]] * w


def test_read_through_fin_in_gaussian_sum():
    s = Schedule(repeated, target="c")
    result = propose(s, RewriteSearch(repeated.y, (collect,)))
    assert result is not None
    assert result.history == ("rewrite(repeated.y, by=collect)",)
    a = np.array([1.0, 3.0])
    b = np.array([-0.1, 0.3, 1.0])
    x = np.array([0.3, -0.9])
    idx = np.array([1, 0, 1], dtype=np.int32)
    y = np.zeros_like(x)
    result.compiled()(a=a, b=b, idx=idx, x=x, y=y)
    expected = ((a[:, None] + b) * np.exp(-(x[idx] ** 2))).sum(axis=1)
    np.testing.assert_allclose(y, expected, rtol=1e-14)


def test_gaussian_with_divisor_and_indirect_values():
    s = Schedule(weighted, target="c")
    result = propose(s, RewriteSearch(weighted.y, (collect,)))
    assert result is not None
    assert result.history == ("rewrite(weighted.y, by=collect)",)


@kernel
def different(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[n]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = a[i] * gaussian(x[idx[i]]) + b[j] * gaussian(x[idx[j]])


@kernel
def wrong_bound(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        g = gaussian(x[idx[i]])
        y[i] = a[i] * g + b[i] * g


@kernel
def short_table(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[m], Fin[n]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        g = gaussian(x[idx[i]])
        y[i] = a[i] * g + b[i] * g


@kernel
def written(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[n]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        idx[i] = i
        g = gaussian(x[idx[i]])
        y[i] = a[i] * g + b[i] * g


@pytest.mark.parametrize("fn", [different, wrong_bound, short_table, written])
def test_no_rewrite_when_the_values_may_differ_or_the_read_is_unsafe(fn):
    assert propose(Schedule(fn), RewriteSearch(fn.y, (collect,))) is None


def test_gaussian_benchmark_replay():
    from pathlib import Path

    from lanky.check import import_path

    path = Path(__file__).resolve().parents[1] / "benchmarks/egraph_search.py"
    bench = import_path(str(path))
    fn = bench.gaussian
    base = Schedule(fn, target="c")
    replay = propose(base, RewriteSearch(fn.y, (bench.collect,)))
    assert replay is not None
    assert replay.history == ("rewrite(gaussian.y, by=collect)",)
    inputs = bench.fixture(fn, 5, columns=7)
    assert inputs["x"].shape == (5, 7)
    x = inputs["x"][:, inputs["idx"]]
    expected = np.exp(-(x * x)) @ (inputs["a"] + inputs["b"])
    for schedule in (base, replay):
        inputs["y"].fill(np.nan)
        schedule.compiled()(**inputs)
        np.testing.assert_allclose(inputs["y"], expected, atol=1e-14, rtol=1e-14)
