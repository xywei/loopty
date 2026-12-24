# ruff: noqa: F821
"""Steps that write a kernel of their own ask what the given one does first.

``tile_waterfall`` writes the loops of one statement after another's. ``quantize``,
the bfloat16 products of ``precision``, ``pack``, ``fold_symmetric`` and
``mma_tile`` recognize a product and write another program for it. Each refused
kernel here gave wrong numbers. Beside them are kernels the steps must accept,
compared with a direct computation.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
    reduce_sum,
    require,
)
from loopty.backends.cuda.build import build_cubin
from loopty.schedule import IllegalCast

pytest.importorskip("loopy")

n, m, p, T = dims("n m p T")
f16, f32 = np.float16, np.float32
SIZES = {"n": 7, "m": 9, "p": 11, "T": 5}


def _data(*shape: str | int, seed: int = 0, dtype=np.float64) -> np.ndarray:
    """Small integers, which every scheme stores without error."""
    values = np.random.default_rng(seed).integers(
        -3, 4, tuple(SIZES.get(size, size) for size in shape)
    )
    return values.astype(dtype)


# {{{ tile_waterfall


@kernel
def through_one_cell(b: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = b[i]
        y[i] = t[0]


@kernel
def outer_writes_input(x: Arr[Fin[n], Real], y: Arr[Fin[n], Fin[n], Real]):
    for i in Fin[n]:
        for j in Fin[n]:
            y[i, j] = x[0]
        x[i] = 0.5


@kernel
def reads_ahead(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = 2.0 * x[i]
        z[i] = y[n - 1 - i]


@kernel
def in_transposed(y: Arr[Fin[n], Fin[n], Real]):
    for i in Fin[n]:
        for j in Fin[n]:
            y[i, j] = y[j, i] + 1.0


@kernel
def sums_first_output(
    w: Arr[Fin[n], Real], x: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]
):
    for i in Fin[n]:
        y[i] = y[0] + reduce_sum(w[k] * x[i, k] for k in Fin[n])


@kernel
def sums_in_place(w: Arr[Fin[n], Real], x: Arr[Fin[n], Fin[n], Real]):
    for i in Fin[n]:
        for r in Fin[n]:
            x[i, r] = reduce_sum(w[k] * x[i, k] for k in Fin[n])


@pytest.mark.parametrize("widths", [(4, 2, 1), (2, 1)])
@pytest.mark.parametrize(
    ("knl", "loop", "says"),
    [
        (through_one_cell, "i", r"t\[0\], .*scheduled earlier"),
        (outer_writes_input, "j", r"x\[0\], .*scheduled earlier"),
        (outer_writes_input, "i", r"x\[0\], .*scheduled earlier"),
        (reads_ahead, "i", r"reads y\[\d\], overwritten by"),
        (in_transposed, "i", r"y\[\d, \d\], .*scheduled earlier"),
        (sums_first_output, "i", r"writes y\[0\], read by the same statement"),
        (sums_in_place, "i", r"reads x\[0, 0\] in its sum and stores the sum there"),
    ],
)
def test_waterfall_refuses_a_turned_dependence(knl, loop, says, widths) -> None:
    with pytest.raises(IllegalCast, match=says) as refused:
        Schedule(knl).tile_waterfall(loop, widths=widths)
    assert refused.value.witness
    assert len(refused.value.instances) == 2


@kernel
def one_cell_each(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[n], Real]
    for i in Fin[n]:
        t[i] = 2.0 * x[i]
        y[i] = t[i] + x[0]


@kernel
def init_then_add(
    w: Arr[Fin[n], Fin[m], Real],
    x: Arr[Fin[T], Fin[m], Real],
    y: Arr[Fin[T], Fin[n], Real],
):
    for t in Fin[T]:
        for i in Fin[n]:
            y[t, i] = 0.0
            for k in Fin[m]:
                y[t, i] += w[i, k] * x[t, k]


@kernel
def triangular_in_place(w: Arr[Fin[n], Real], x: Arr[Fin[T], Fin[n], Real]):
    for t in Fin[T]:
        for r in Fin[n]:
            x[t, r] = reduce_sum(w[k] * x[t, k] for k in Fin[r])


def _triangular(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = x.copy()
    for r in range(x.shape[1]):
        x[:, r] = x[:, :r] @ w[:r]
    return x


@pytest.mark.parametrize("executor", [None, "c"])
@pytest.mark.parametrize("count", range(1, 9))
def test_waterfall_keeps_accepting_separate_cells(count, executor) -> None:
    x = _data(count, seed=1)
    y = np.zeros(count)
    Schedule(one_cell_each).tile_waterfall("i", widths=(4, 2, 1)).run(
        x=x, y=y, executor=executor
    )
    np.testing.assert_array_equal(y, 2.0 * x + x[0])

    w, x = _data("n", "m", seed=2), _data(count, "m", seed=3)
    y = np.zeros((count, SIZES["n"]))
    Schedule(init_then_add).tile_waterfall("t", widths=(4, 2, 1)).run(
        w=w, x=x, y=y, executor=executor
    )
    np.testing.assert_array_equal(y, x @ w.T)

    w, x = _data("n", seed=4), _data(count, "n", seed=5)
    want = _triangular(w, x)
    Schedule(triangular_in_place).tile_waterfall("t", widths=(4, 2, 1)).run(
        w=w, x=x, executor=executor
    )
    np.testing.assert_array_equal(x, want)


# }}}


# {{{ quantize

@kernel
def input_reversed(
    W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]
):
    for r in Fin[n]:
        y[r] = reduce_sum(W[r, j] * x[m - 1 - j] for j in Fin[m])


@kernel
def input_fixed(W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]):
    for r in Fin[n]:
        y[r] = reduce_sum(W[r, j] * x[0] for j in Fin[m])


@kernel
def rows_reversed(
    W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]
):
    for r in Fin[n]:
        y[r] = reduce_sum(W[n - 1 - r, j] * x[j] for j in Fin[m])


@kernel
def output_reversed(
    W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]
):
    for r in Fin[n]:
        y[n - 1 - r] = reduce_sum(W[r, j] * x[j] for j in Fin[m])


@kernel
def bias_fixed(
    W: Arr[Fin[n], Fin[m], f32],
    x: Arr[Fin[m], f32],
    b: Arr[Fin[n], f32],
    y: Arr[Fin[n], f32],
):
    for r in Fin[n]:
        y[r] = b[0] + reduce_sum(W[r, j] * x[j] for j in Fin[m])


@kernel
def bias_reversed(
    W: Arr[Fin[n], Fin[m], f32],
    x: Arr[Fin[m], f32],
    b: Arr[Fin[n], f32],
    y: Arr[Fin[n], f32],
):
    for r in Fin[n]:
        y[r] = b[n - 1 - r] + reduce_sum(W[r, j] * x[j] for j in Fin[m])


@kernel
def adds_to_output(
    W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]
):
    for r in Fin[n]:
        y[r] += reduce_sum(W[r, j] * x[j] for j in Fin[m])


@kernel
def last_column_left_out(
    W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]
):
    for r in Fin[n]:
        y[r] = reduce_sum(W[r, j] * x[j] for j in Fin[m - 1])


@kernel
def last_row_left_out(
    W: Arr[Fin[n], Fin[m], f32], x: Arr[Fin[m], f32], y: Arr[Fin[n], f32]
):
    for r in Fin[n - 1]:
        y[r] = reduce_sum(W[r, j] * x[j] for j in Fin[m])


@kernel
def batch_input_fixed(
    W: Arr[Fin[n], Fin[m], f32],
    x: Arr[Fin[T], Fin[m], f32],
    y: Arr[Fin[T], Fin[n], f32],
):
    for t in Fin[T]:
        for r in Fin[n]:
            y[t, r] = reduce_sum(W[r, j] * x[0, j] for j in Fin[m])


@kernel
def batch_output_transposed(
    W: Arr[Fin[n], Fin[m], f32],
    x: Arr[Fin[n], Fin[m], f32],
    y: Arr[Fin[n], Fin[n], f32],
):
    for t in Fin[n]:
        for r in Fin[n]:
            y[r, t] = reduce_sum(W[r, j] * x[t, j] for j in Fin[m])


@pytest.mark.parametrize("scheme", ["W7A8", "Q8_0", "Q4_0"])
@pytest.mark.parametrize(
    ("knl", "says"),
    [
        (input_reversed, r"activation 'x' must be indexed as x\[j\]"),
        (input_fixed, r"activation 'x' must be indexed as x\[j\].*got x\[0\]"),
        (rows_reversed, r"weight 'W' must be indexed as W\[r, j\]"),
        (output_reversed, "'y' must be indexed by the 1 loop"),
        (bias_fixed, r"bias 'b' must be indexed as b\[r\].*got b\[0\]"),
        (bias_reversed, r"bias 'b' must be indexed as b\[r\]"),
        (adds_to_output, "without adding to y"),
        (last_column_left_out, "do not run over exactly the cells of activation 'x'"),
        (last_row_left_out, "do not run over exactly the cells of output 'y'"),
        (batch_input_fixed, r"activation 'x' must be indexed as x\[t, j\]"),
        (batch_output_transposed, r"must be indexed as x\[r, j\].*got x\[t, j\]"),
    ],
)
def test_quantize_refuses_what_is_not_the_plain_product(knl, says, scheme) -> None:
    with pytest.raises(ValueError, match=says):
        Schedule(knl, target="c").quantize("W", scheme)


@kernel
def plain_product(
    W: Arr[Fin[n], Fin[m], f32],
    x: Arr[Fin[m], f32],
    b: Arr[Fin[n], f32],
    y: Arr[Fin[n], f32],
):
    require(m % 32 == 0)
    for r in Fin[n]:
        y[r] = reduce_sum(x[j] * W[r, j] for j in Fin[m]) + b[r]


@kernel
def batch_product(
    W: Arr[Fin[n], Fin[m], f32],
    x: Arr[Fin[T], Fin[m], f32],
    y: Arr[Fin[T], Fin[n], f32],
):
    for r in Fin[n]:
        for t in Fin[T]:
            y[t, r] = reduce_sum(W[r, j] * x[t, j] for j in Fin[m])


@pytest.mark.parametrize("executor", [None, "c"])
@pytest.mark.parametrize("scheme", ["W7A8", "Q8_0", "Q4_0"])
def test_quantize_keeps_accepting_the_plain_product(scheme, executor) -> None:
    # entries of -1, 0 and 1 come out of every scheme as they went in
    W = np.sign(_data(4, 32, seed=1, dtype=f32))
    X = np.sign(_data(3, 32, seed=2, dtype=f32))
    b = _data(4, seed=3, dtype=f32)
    q = Schedule(plain_product, target="c").quantize("W", scheme)
    got = q.run(q.pack_weights(W), X[0], bias=b, executor=executor)
    np.testing.assert_allclose(got, W @ X[0] + b, atol=1e-4)
    q = Schedule(batch_product, target="c").quantize("W", scheme)
    got = q.run(q.pack_weights(W), X, executor=executor)
    np.testing.assert_allclose(got, X @ W.T, atol=1e-4)


# }}}


# {{{ bfloat16 products


@pytest.mark.parametrize(
    ("knl", "taken", "want"),
    [
        (batch_product, True, lambda W, x: x @ W.T),
        (input_reversed, False, lambda W, x: W @ x[::-1]),
        (rows_reversed, False, lambda W, x: W[::-1] @ x),
        (last_column_left_out, False, lambda W, x: W[:, :-1] @ x[:-1]),
        (batch_input_fixed, False, lambda W, x: np.array([W @ x[0]] * len(x))),
    ],
)
def test_a_bf16_product_is_the_one_the_kernel_says(knl, taken, want) -> None:
    """``batch_product`` took the input for the weight and transposed the output."""
    batched = knl.term.array_types["x"].ndim == 2
    W = _data("n", "m", seed=1, dtype=f32)
    x = _data(*(("T", "m") if batched else ("m",)), seed=2, dtype=f32)
    y = np.zeros((SIZES["T"], SIZES["n"]) if batched else SIZES["n"], dtype=f32)
    schedule = Schedule(knl, target="c").precision(
        {"W": "bf16", "x": "bf16", "y": "fp32"}, accum="fp32"
    )
    assert (schedule._c_bf16_lowering is not None) is taken
    schedule.compiled()(W=W, x=x, y=y)
    np.testing.assert_allclose(y, want(W, x), rtol=1e-6)


# }}}


# {{{ pack


@kernel
def whole_product(
    A: Arr[Fin[n], Fin[p], Real],
    B: Arr[Fin[p], Fin[m], Real],
    C: Arr[Fin[n], Fin[m], Real],
):
    for i in Fin[n]:
        for j in Fin[m]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in Fin[p])


@kernel
def last_term_left_out(
    A: Arr[Fin[n], Fin[p], Real],
    B: Arr[Fin[p], Fin[m], Real],
    C: Arr[Fin[n], Fin[m], Real],
):
    for i in Fin[n]:
        for j in Fin[m]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in Fin[p - 1])


@kernel
def last_cells_left_out(
    A: Arr[Fin[n], Fin[p], Real],
    B: Arr[Fin[p], Fin[m], Real],
    C: Arr[Fin[n], Fin[m], Real],
):
    for i in Fin[n - 1]:
        for j in Fin[m - 1]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in Fin[p])


@kernel
def scaled_by_a_loop(
    A: Arr[Fin[n], Fin[p], Real],
    B: Arr[Fin[p], Fin[m], Real],
    C: Arr[Fin[n], Fin[m], Real],
):
    for i in Fin[n]:
        for j in Fin[m]:
            C[i, j] = j * reduce_sum(A[i, k] * B[k, j] for k in Fin[p])


def _cells_left_out(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    C = A @ B
    C[-1], C[:, -1] = 0.0, 0.0
    return C


@pytest.mark.parametrize(
    ("knl", "taken", "want"),
    [
        (whole_product, True, lambda A, B: A @ B),
        (last_term_left_out, False, lambda A, B: A[:, :-1] @ B[:-1]),
        (last_cells_left_out, False, _cells_left_out),
        (scaled_by_a_loop, False, lambda A, B: (A @ B) * np.arange(B.shape[1])),
    ],
)
def test_pack_runs_the_loops_of_the_kernel(knl, taken, want) -> None:
    """The packed nest is for whole matrices, and the other kernels keep theirs."""
    from loopty.schedule.pack import _detect_gemm_structure

    A, B = _data("n", "p", seed=1), _data("p", "m", seed=2)
    C = np.zeros((SIZES["n"], SIZES["m"]))
    schedule = Schedule(knl, target="c")
    assert (_detect_gemm_structure(schedule) is not None) is taken
    schedule.pack(knl.B, tile=(4, 4)).compiled()(A=A, B=B, C=C)
    np.testing.assert_allclose(C, want(A, B), rtol=1e-13)


# }}}


# {{{ fold_symmetric


@kernel
def apply_all(W: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])


@kernel
def apply_short(
    W: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
):
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n - 1])


@kernel
def apply_lower(
    W: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
):
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[i])


@kernel
def apply_some_rows(
    W: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
):
    for i in Fin[n - 1]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])


def _symmetric(parity: str) -> np.ndarray:
    W = _data("n", "n", seed=1)
    return {
        "even": W + W[:, ::-1],
        "odd": W - W[:, ::-1],
        "even_odd": W + W[::-1, ::-1],
    }[parity]


@pytest.mark.parametrize("parity", ["even", "odd", "even_odd"])
@pytest.mark.parametrize("knl", [apply_short, apply_lower, apply_some_rows])
def test_a_fold_refuses_loops_over_part_of_the_arrays(knl, parity) -> None:
    with pytest.raises(IllegalCast, match="do not run over the whole arrays"):
        Schedule(knl).fold_symmetric("j", parity=parity, matrix=_symmetric(parity))


@pytest.mark.parametrize("parity", ["even", "odd", "even_odd"])
def test_a_fold_of_whole_arrays_is_accepted(parity) -> None:
    W, x, y = _symmetric(parity), _data("n", seed=2), np.zeros(SIZES["n"])
    Schedule(apply_all, target="c").fold_symmetric(
        "j", parity=parity, matrix=W
    ).compiled()(W=W, x=x, y=y)
    np.testing.assert_allclose(y, W @ x, rtol=1e-12, atol=1e-12)


# }}}


# {{{ mma_tile


@kernel
def tensor_core(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in Fin[p])


@kernel
def tensor_core_swapped(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(b[r, j] * a[i, r] for r in Fin[p])


@kernel
def tensor_core_reversed(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, p - 1 - r] * b[r, j] for r in Fin[p])


@kernel
def tensor_core_scaled(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = 2.0 * reduce_sum(a[i, r] * b[r, j] for r in Fin[p])


@kernel
def tensor_core_transposed(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[n], Fin[p], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[j, r] for r in Fin[p])


@kernel
def tensor_core_wide_input(
    a: Arr[Fin[m], Fin[T], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    require(p <= T)
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in Fin[p])


def _tiled(knl, dtype="float16", **options) -> Schedule:
    schedule = Schedule(knl, target="cuda:sm_90a")
    for size in (knl.m, knl.n, knl.p):
        schedule = schedule.assume(size % 16 == 0)
    return schedule.mma_tile(knl.c, m=16, n=16, k=16, dtype=dtype, **options)


def _call_of_template(schedule: Schedule) -> str:
    (line,) = (
        line
        for line in emit_code(schedule).splitlines()
        if line.strip().startswith("_loopty_wmma_") and "wmma_bk" in line
    )
    return line


def test_tensor_cores_take_the_factors_by_their_indices() -> None:
    plain = _call_of_template(_tiled(tensor_core))
    assert plain.index("a + ") < plain.index("b + ")
    # the factors were taken in the order they are written
    assert _call_of_template(_tiled(tensor_core_swapped)) == plain
    assert "_nt_" in _call_of_template(_tiled(tensor_core_transposed, trans_b=True))


@pytest.mark.parametrize(
    ("knl", "options"),
    [
        (tensor_core_reversed, {}),
        (tensor_core_scaled, {}),
        (tensor_core_transposed, {}),
        (tensor_core, {"trans_b": True}),
        (tensor_core_wide_input, {}),
    ],
)
def test_tensor_cores_refuse_another_product(knl, options) -> None:
    with pytest.raises(IllegalCast, match="is not the plain product"):
        _tiled(knl, **options)


@kernel
def tensor_core_and_more(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
    d: Arr[Fin[m], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in Fin[p])
    for i in Fin[m]:
        d[i] = 1.0


@kernel
def tensor_core_three_factors(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    w: Arr[Fin[p], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] * w[r] for r in Fin[p])


@kernel
def tensor_core_sum_of_sums(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f16],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] + b[r, j] for r in Fin[p])


@kernel
def tensor_core_batch(
    a: Arr[Fin[T], Fin[m], Fin[p], f16],
    b: Arr[Fin[T], Fin[p], Fin[n], f16],
    c: Arr[Fin[T], Fin[m], Fin[n], f32],
):
    for t in Fin[T]:
        for i in Fin[m]:
            for j in Fin[n]:
                c[t, i, j] = reduce_sum(a[t, i, r] * b[t, r, j] for r in Fin[p])


@kernel
def tensor_core_mixed(
    a: Arr[Fin[m], Fin[p], f16],
    b: Arr[Fin[p], Fin[n], f32],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in Fin[p])


@pytest.mark.parametrize(
    ("knl", "why", "fix"),
    [
        (tensor_core_and_more, "has 2 statements", "in a Pipeline"),
        (tensor_core_three_factors, "is not the plain product", "a kernel of its own"),
        (tensor_core_sum_of_sums, "is not the plain product", "a kernel of its own"),
        (tensor_core_batch, "a batch is written for float64 alone", "LoopStage"),
        (tensor_core_mixed, "b is float32", "Give both arrays one type"),
    ],
)
def test_no_tile_is_claimed_where_none_is_written(knl, why, fix) -> None:
    """Each of these was a decided wmma-contract over the plain loop (#804)."""
    with pytest.raises(IllegalCast, match=why) as refused:
        _tiled(knl)
    assert fix in str(refused.value)
    assert refused.value.fact.kind == "wmma-contract"
    assert refused.value.fact.status is Status.REFUTED


def test_the_tiles_do_not_replace_what_another_step_made() -> None:
    schedule = Schedule(tensor_core, target="cuda:sm_90a")
    for size in (tensor_core.m, tensor_core.n, tensor_core.p):
        schedule = schedule.assume(size % 16 == 0)
    with pytest.raises(IllegalCast, match="replace the program that split made"):
        schedule.split(tensor_core.c.i, 4).mma_tile(tensor_core.c)


@kernel
def tensor_core_f32(
    a: Arr[Fin[m], Fin[p], f32],
    b: Arr[Fin[p], Fin[n], f32],
    c: Arr[Fin[m], Fin[n], f32],
):
    for i in Fin[m]:
        for j in Fin[n]:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in Fin[p])


TILES = pytest.mark.parametrize(
    ("knl", "dtype"),
    [
        (tensor_core, "float16"),
        (tensor_core_f32, "float16"),
        (tensor_core_f32, "bfloat16"),
    ],
)


@TILES
def test_the_ledger_says_where_the_factors_are_rounded(knl, dtype) -> None:
    schedule = _tiled(knl, dtype=dtype)
    rounded = knl is tensor_core_f32
    assert ("_f32cast(" in _call_of_template(schedule)) == rounded
    said = " ".join(fact.statement for fact in schedule.facts())
    assert (f"factors are rounded to {dtype}" in said) == rounded


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc, no device")
@TILES
def test_nvcc_builds_the_tiles(knl, dtype) -> None:
    try:
        build_cubin(emit_code(_tiled(knl, dtype=dtype)), arch="sm_90a")
    except RuntimeError as error:
        if "No such file" in str(error):
            pytest.skip("nvcc is here without the headers of CUDA")
        raise


# }}}
