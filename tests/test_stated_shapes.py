"""Arrays that are not of the size that a kernel's type states."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, dims, kernel, reduce_sum
from loopty.backends.wasm import (
    compile_wasm_module,
    detect_wasm_runtime,
    detect_wasm_toolchain,
)

(n,) = dims("n")


@kernel
def row_sums(x: Arr[Fin[n], Fin[8], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in Fin[8])


@kernel
def square_sums(x: Arr[Fin[8], Fin[8], np.float64], y: Arr[Fin[8], np.float64]):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in Fin[8])


def on_c(knl: Any) -> Callable[..., Any]:
    return Schedule(knl).compile_c()


def on_wasm(knl: Any) -> Callable[..., Any]:
    if not (detect_wasm_toolchain() and detect_wasm_runtime()):
        pytest.skip("no WebAssembly toolchain or runtime")
    module = compile_wasm_module([knl])
    return lambda **arguments: module.run(knl.__name__, **arguments)


def loopy(knl: Any) -> Callable[..., Any]:
    return Schedule(knl).compiled()


@pytest.mark.parametrize("run", [on_c, on_wasm, loopy])
@pytest.mark.parametrize("shape", [(4, 3), (4, 16), (4, 8, 2), (32,)])
def test_an_array_with_other_rows_is_refused(run: Any, shape: tuple[int, ...]) -> None:
    """The code read past the end of 4 rows of 3, and across rows of 16."""
    with pytest.raises(ValueError, match="mismatch"):
        run(row_sums)(x=np.ones(shape), y=np.zeros(4))


@pytest.mark.parametrize("run", [on_c, on_wasm])
@pytest.mark.parametrize("shape", [(8, 8), (9, 8), (64,), (8, 8, 1)])
def test_an_array_with_the_same_cells_still_runs(
    run: Any, shape: tuple[int, ...]
) -> None:
    x = np.arange(float(np.prod(shape)))
    y = np.zeros(8)
    run(square_sums)(x=x.reshape(shape), y=y)
    np.testing.assert_array_equal(y, x[:64].reshape(8, 8).sum(axis=1))
