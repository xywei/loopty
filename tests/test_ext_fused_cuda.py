"""Inspect the post-MMA register-to-output path without a CUDA device."""

import re

import numpy as np
import pymbolic as pm
import pytest

from loopty.loopy_ext import Epilogue
from loopty.loopy_ext.async_cuda import source
from loopty.loopy_ext.async_program import AsyncProgram


def _program(**options):
    return AsyncProgram(384, 192, 16, 8, 2, 8, 64, 1, **options)


@pytest.mark.parametrize("scale", [1.0, -0.375])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("relu", [True, False])
def test_epilogue_arguments_and_fp64_order(scale, bias, relu):
    program = _program(epilogue=Epilogue(scale=scale, bias=bias, relu=relu))
    code = source(program)
    assert ("const double *B, const double *bias, double *C" in code) == bias
    assert ("const double *B, double *C" in code) == (not bias)
    _, store = code.rsplit("__syncthreads();", 1)
    assert ("__dmul_rn(" in store) == (scale != 1.0)
    assert ("__dadd_rn(" in store) == bias
    assert ("bias[" in store) == bias
    assert ("? 0.0" in store) == relu
    if scale == 1.0 and not bias and not relu:
        assert " = c[x][y][r];" in store and "value" not in store
        assert code == source(_program())
        return
    steps = ["double value = c[x][y][r];"]
    if scale != 1.0:
        steps.append("value = __dmul_rn(-0.375, value);")
    if bias:
        steps.append("value = __dadd_rn(value, bias[col]);")
    if relu:
        # fmax would alter the NaN and negative-zero contract.
        steps.append("value = value < 0.0 ? 0.0 : value;")
    steps.append(" = value;")
    for step in steps:
        assert step in store
        store = store.split(step, 1)[1]


def _eval(expr, env):
    return pm.evaluate(pm.parse(expr.replace("/", "//")), env)


def test_every_lane_stores_once_and_reads_its_bias_column():
    p = _program(group_rows=2, epilogue=Epilogue(scale=0.125, bias=True, relu=True))
    code = source(p)
    row_tile, col_tile = p.traversal.cuda_coords()
    assert f"int i0 = {row_tile} * 128;" in code
    assert f"int j0 = {col_tile} * 64;" in code
    _, store = code.rsplit("__syncthreads();", 1)
    assert "bias[col]" in store
    col_expr = re.search(r"int col = ([^;]+);", store)[1]
    out_expr = re.search(r"C\[([^\]]+)\] = value;", store)[1]

    # Each warp owns a 64x32 rectangle. Mark all 128 lanes' register
    # destinations across every output tile, including the last short group.
    t, x, y, r = np.indices((128, 4, 4, 4))
    lane = t % 32
    i = 64 * (t // 64) + lane // 4
    seen = np.zeros((p.m, p.n), dtype=np.int8)
    for block in range(p.m // 128 * (p.n // 64)):
        bi, bj = p.traversal.coords(block)
        i0, j0 = bi * 128, bj * 64
        env = dict(t=t, lane=lane, i=i, i0=i0, j0=j0, x=x, y=y, r=r, N=p.n)
        col = _eval(col_expr, env)
        dest = _eval(out_expr, dict(env, col=col))
        rows = i0 + i + 16 * x + 8 * (r // 2)
        cols = j0 + 32 * ((t // 32) % 2) + 8 * y + 2 * (lane % 4) + r % 2
        np.testing.assert_array_equal(col, cols)
        np.testing.assert_array_equal(dest, rows * p.n + cols)
        np.add.at(seen.ravel(), dest, 1)
    np.testing.assert_array_equal(seen, 1)
