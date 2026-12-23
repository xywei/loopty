"""Arguments that disagree on a size they share are refused before a run.

A compiled kernel indexes every array with the one value of a size. An array
whose axis written as that size has another extent would be read past its end
or at the wrong stride, so the call is refused, naming both arguments.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor

pytest.importorskip("loopy")


@kernel
def edge_sum(
    w: Arr[Fin[nv], Real],  # noqa: F821
    x: Arr[Fin[np_], Fin[nv], Real],  # noqa: F821
    y: Arr[Fin[np_], Real],  # noqa: F821
):
    """Two arrays that share the size nv."""
    for p in y.dom:
        y[p] = reduce_sum(w[k] * x[p, k] for k in x.dom[p])


def test_arrays_that_disagree_on_a_shared_size_are_refused() -> None:
    w, x = np.ones(2), np.ones((4, 3))
    with pytest.raises(ValueError, match=r"shape mismatch: x.*axis nv.*gives nv = 2"):
        LoopyExecutor().run(edge_sum, w=w, x=x, y=np.zeros(4))
    out = LoopyExecutor().run(edge_sum, w=np.ones(3), x=x, y=np.zeros(4))["y"]
    assert out.tolist() == [3.0] * 4


def test_a_native_call_is_refused_alike() -> None:
    w, x = Arr.from_numpy(np.ones(2)), Arr.from_numpy(np.ones((4, 3)))
    with pytest.raises(ValueError, match=r"shape mismatch: x.*axis nv.*gives nv = 2"):
        edge_sum(w=w, x=x, y=Arr.zeros(4))


def test_a_compiled_call_is_refused_alike() -> None:
    call = Schedule(edge_sum).compiled()
    with pytest.raises(ValueError, match=r"shape mismatch: x.*axis nv.*gives nv = 2"):
        call(w=np.ones(2), x=np.ones((4, 3)), y=np.zeros(4))
