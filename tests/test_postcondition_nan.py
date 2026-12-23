"""Concrete IEEE values and the mathematical domain of native postconditions."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
from lanky import Real

from loopty import Arr, Fin, kernel
from loopty.verify.faithful import _at_class, _near


@kernel
def copy_cells(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> all(
    y[i] == x[i] for i in Fin[n]
):
    for i in x.dom:
        y[i] = x[i]


@kernel
def ordered_cells(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> all(
    y[i] <= y[i] for i in Fin[n]
):
    for i in x.dom:
        y[i] = x[i]


def test_copy_equalities_include_paired_nans_and_mathematical_signed_zero():
    values = np.array([np.nan, -0.0, np.inf, -np.inf, 1.5])
    copied = np.array([np.nan, +0.0, np.inf, -np.inf, 1.5])
    context = {"x": values, "y": copied, "n": len(values)}
    assert _at_class(copy_cells.term.post, context, copy_cells.term) is None
    assert _at_class(ordered_cells.term.post, context, ordered_cells.term) is not None
    copied[0] = 2.0
    assert _at_class(copy_cells.term.post, context, copy_cells.term) is not None
    assert _near(complex(float("nan"), 1.0), complex(float("nan"), 1.0), "exact")
    assert not _near(complex(float("nan"), 1.0), complex(float("nan"), 2.0), "exact")
