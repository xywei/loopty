"""Expanding can make a larger tree with fewer distinct arithmetic nodes."""

from __future__ import annotations

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel

pytest.importorskip("egglog")
pytest.importorskip("lanky.derivation")


@claim
def expose(a: Real, b: Real, x: Real) -> (  # noqa: F821
    ((a + b) * x + a * x) + b * x == (a * x + b * x) + (a * x + b * x)  # noqa: F821
):
    """Distribute the first product and regroup."""


@kernel
def shared(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = ((a[i] + b[i]) * x[i] + a[i] * x[i]) + b[i] * x[i]


def test_dag_can_select_a_larger_tree():
    base = Schedule(shared)
    cache = {}
    # Five arithmetic nodes become seven in the tree, four in the DAG.
    request = RewriteSearch(shared.y, (expose,), extractor="greedy-dag")
    replay = propose(base, request, cache=cache)
    assert replay.history == ("rewrite(shared.y, by=expose)",)
    assert propose(base, RewriteSearch(shared.y, (expose,)), cache=cache) is None
    a, b, x = np.random.default_rng(17).normal(size=(3, 5))
    y = np.zeros_like(x)
    replay.compiled()(a=a.copy(), b=b.copy(), x=x.copy(), y=y)
    np.testing.assert_allclose(y, 2 * (a + b) * x)
