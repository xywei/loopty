"""Compile the CPU tile without requiring host AVX support."""

import loopy as lp
import numpy as np
import pytest
from benchmarks.kernels.simd import outer_update


@pytest.mark.parametrize("rows,width", [(1, 2), (3, 4), (4, 8)])
def test_outer_update(rows, width):
    unit = outer_update(rows, width)
    assert f"vector_size({width * 8})" in lp.generate_code_v2(unit).device_code()
    a = np.arange(rows, dtype=np.float64) - 2
    b = np.arange(width, dtype=np.float64) + 3
    c = np.arange(rows * width, dtype=np.float64).reshape(rows, width)
    _, (d,) = unit.executor()(A=a, B=b, C=c)
    np.testing.assert_array_equal(d, a[:, None] * b[None, :] + c)


@pytest.mark.parametrize("rows,width", [(0, 4), (17, 2), (True, 4), (2, 4.0), (1, 3)])
def test_invalid_tile(rows, width):
    with pytest.raises(ValueError):
        outer_update(rows, width)
