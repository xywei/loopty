"""Inspect the post-MMA register-to-output path without a CUDA device."""

import re

import numpy as np
import pymbolic as pm
import pytest
from benchmarks.kernels import Epilogue
from benchmarks.kernels.async_cuda import source
from benchmarks.kernels.async_program import AsyncProgram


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


@pytest.mark.parametrize("warp_rows", [1, 2, 4])
@pytest.mark.parametrize("tiles_m", [2, 4])
@pytest.mark.parametrize("tiles_n", [2, 4])
def test_every_lane_stores_once_and_reads_its_bias_column(tiles_m, tiles_n, warp_rows):
    warp_cols = 4 // warp_rows
    bm, bn = 16 * tiles_m * warp_rows, 8 * tiles_n * warp_cols
    p = AsyncProgram(
        3 * bm,
        2 * bn,
        16,
        8,
        2,
        8,
        bn,
        1,
        warp_rows=warp_rows,
        group_rows=2,
        tiles_m=tiles_m,
        tiles_n=tiles_n,
        epilogue=Epilogue(scale=0.125, bias=True, relu=True),
    )
    code = source(p)
    row_tile, col_tile = p.traversal.cuda_coords()
    assert f"int i0 = {row_tile} * {bm};" in code
    assert f"int j0 = {col_tile} * {bn};" in code
    assert f"double c[{tiles_m}][{tiles_n}][4]" in code
    _, store = code.rsplit("__syncthreads();", 1)
    assert "bias[col]" in store
    col_expr = re.search(r"int col = ([^;]+);", store)[1]
    out_expr = re.search(r"C\[([^\]]+)\] = value;", store)[1]

    # Mark all 128 lanes' register destinations across every output tile,
    # including the last short group when present.
    assert f"for (int x = 0; x < {tiles_m}; x++)" in store
    assert f"for (int y = 0; y < {tiles_n}; y++)" in store
    t, x, y, r = np.indices((128, tiles_m, tiles_n, 4))
    lane = t % 32
    i_expr = re.search(r"int i = ([^,]+), j =", code)[1]
    i = _eval(i_expr, dict(t=t, lane=lane))
    np.testing.assert_array_equal(i, 16 * tiles_m * (t // 32 // warp_cols) + lane // 4)
    seen = np.zeros((p.m, p.n), dtype=np.int8)
    for block in range(p.m // bm * (p.n // bn)):
        bi, bj = p.traversal.coords(block)
        i0, j0 = bi * bm, bj * bn
        env = dict(t=t, lane=lane, i=i, i0=i0, j0=j0, x=x, y=y, r=r, N=p.n)
        col = _eval(col_expr, env)
        dest = _eval(out_expr, dict(env, col=col))
        rows = i0 + i + 16 * x + 8 * (r // 2)
        cols = (
            j0 + 8 * tiles_n * ((t // 32) % warp_cols) + 8 * y + 2 * (lane % 4) + r % 2
        )
        np.testing.assert_array_equal(col, cols)
        np.testing.assert_array_equal(dest, rows * p.n + cols)
        np.add.at(seen.ravel(), dest, 1)
    np.testing.assert_array_equal(seen, 1)


@pytest.mark.parametrize("warp_rows", [1, 2, 4])
@pytest.mark.parametrize("tiles_m", [2, 4])
@pytest.mark.parametrize("tiles_n", [2, 4])
@pytest.mark.parametrize("depth", [8, 16])
def test_fragment_load_bounds_and_shared_addresses(tiles_m, tiles_n, depth, warp_rows):
    warp_cols = 4 // warp_rows
    bm, bn = 16 * tiles_m * warp_rows, 8 * tiles_n * warp_cols
    p = AsyncProgram(
        3 * bm,
        2 * bn,
        32,
        depth,
        2,
        depth + 2,
        bn + 2,
        1,
        tiles_m=tiles_m,
        tiles_n=tiles_n,
        swizzle=("A", "B"),
        warp_rows=warp_rows,
    )
    code = source(p)
    assert f"(blockIdx.x / (N / {bn})) * {bm}" in code
    assert f"(blockIdx.x % (N / {bn})) * {bn}" in code
    assert f"pool + S * {bm} * saPitch" in code
    assert f"double (*)[{bm}][saPitch]" in code
    before, compute, _ = code.split("__syncthreads();")
    assert f"double a[{tiles_m}][4], b[{tiles_n}][2]" in compute
    x_loops = re.findall(r"for \(int x = 0; x < (\d+);", compute)
    bounds = [tiles_m] if tiles_m == tiles_n else [tiles_m, tiles_n]
    assert list(map(int, x_loops)) == [*bounds, tiles_m]
    assert f"for (int y = 0; y < {tiles_n}; y++)" in compute
    i_expr, j_expr = re.search(r"int i = ([^,]+), j = ([^;]+);", code).groups()
    copies = re.findall(
        r"if \(q < steps(?: && t < (\d+))?\) \{\s*#pragma unroll\s*"
        r"for \(int r = 0; r < (\d+); r\+\+\) \{\s*"
        r"int row = ([^,]+), col = ([^;]+);",
        before,
    )
    operands = [("A", tiles_m, 4, bm, depth), ("B", tiles_n, 2, depth, bn)]
    for (operand, group, count, rows, cols), copy in zip(operands, copies, strict=True):
        guard, bound, row_expr, col_expr = copy
        threads = int(guard or 128)
        assert threads == min(128, rows * cols // 2)
        assert int(bound) * threads == rows * cols // 2
        iteration, thread = np.indices((int(bound), threads))
        coords = dict(t=thread, r=iteration)
        pair = threads * iteration + thread
        np.testing.assert_array_equal(_eval(row_expr, coords), 2 * pair // cols)
        np.testing.assert_array_equal(_eval(col_expr, coords), 2 * pair % cols)
        panel = "s" + operand.lower()
        read = re.search(rf"= {panel}\[slot\]\[([^\]]+)\]\[([^\]]+)\]", compute)
        t, step, x, r = np.indices((128, depth // 8, group, count))
        lane = t % 32
        env = dict(t=t, lane=lane, x=x, r=r, k0=8 * step)
        env.update(i=_eval(i_expr, env), j=_eval(j_expr, env))
        if operand == "A":
            row = 16 * (tiles_m * (t // 32 // warp_cols) + x) + lane // 4 + 8 * (r % 2)
            col = 8 * step + lane % 4 + 4 * (r // 2)
        else:
            row = 8 * step + lane % 4 + 4 * r
            col = 8 * (tiles_n * ((t // 32) % warp_cols) + x) + lane // 4
        np.testing.assert_array_equal(_eval(read[1], env), row)
        np.testing.assert_array_equal(
            _eval(read[2], env), p.shared_col(operand, row, col)
        )
