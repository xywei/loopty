# ruff: noqa: F821
"""Tests for PR-U5: Arr[n, m, T] shorthand, domain_product, argmin/argmax,
and OpenMP C Schedule.atomic + atomic_min/atomic_max/atomic_or.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Bool, Int, Nat, Real
from lanky.terms import Var

import loopty
from loopty import (
    Arr,
    Const,
    Dim,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    Sigma,
    TraceError,
    Where,
    argmax,
    argmin,
    atomic_max,
    atomic_min,
    atomic_or,
    decided_facts,
    dims,
    domain_product,
    kernel,
    reduce_sum,
)
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.ir.arr import ArrSpec
from loopty.ir.interpret import interpret
from loopty.schedule import IllegalCast

pytest.importorskip("loopy")

n, m, nb, nc, nv, kdim, nb_s, m_s, n_s = dims("n m nb nc nv kdim nb_s m_s n_s")
pairs = Ragged("pairs")
T = DType("T", default=Real, kind="inexact")


# {{{ Lazy startup and top-level exports


def test_top_level_exports_and_lazy_startup() -> None:
    expected = (
        "domain_product",
        "argmin",
        "argmax",
        "atomic_min",
        "atomic_max",
        "atomic_or",
    )
    for name in expected:
        assert name in loopty.__all__
        assert hasattr(loopty, name)

    code = (
        "import sys, loopty; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "from loopty import argmin, argmax; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "from loopty import domain_product, atomic_min, atomic_max, atomic_or; "
        "assert 'loopy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules;"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0


# }}}


# {{{ 1. Arr[n, m, T] dimension shorthand


@kernel
def shorthand_matmul_like(
    a: Arr[n, m, T],
    b: Arr[4, m, T],
    out: Arr[n, 4, T],
) -> None:
    tmp: Arr[n, m + 1, T]
    for i in a.dom:
        for j in a.dom[i]:
            tmp[i, j] = a[i, j]
        tmp[i, a.dom[i].size] = 0.0
        for col in out.dom[i]:
            out[i, col] = reduce_sum(tmp[i, k] * b[col, k] for k in a.dom[i])


@kernel
def shorthand_ragged_spmv(
    col: Arr[n, pairs, Fin[m]],
    val: Arr[n, pairs, T],
    x: Arr[m, T],
    y: Arr[n, T],
) -> None:
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def shorthand_const_axis(
    x: Arr[n, kdim, Real],
    out: Arr[n, Real],
    *,
    kdim: Const[int] = 4,
) -> None:
    for i in out.dom:
        out[i] = reduce_sum(x[i, j] for j in Fin[kdim])


def test_arr_shorthand_normalization_and_errors() -> None:
    assert Arr[n, m, Real] == Arr[Fin[n], Fin[m], Real]
    assert Arr[4, m, T] == Arr[Fin[4], Fin[m], T]
    assert Arr[n + 1, Real] == Arr[Fin[n + 1], Real]
    assert Arr[2 * n - 1, m // 2, Real] == Arr[Fin[2 * n - 1], Fin[m // 2], Real]
    assert Arr[n, pairs, Real] == Arr[Fin[n], pairs, Real]
    assert Arr[n, Ragged, Real] == Arr[Fin[n], Ragged, Real]
    assert Arr[n, Ragged("fam"), Real] == Arr[Fin[n], Ragged("fam"), Real]
    assert isinstance(Arr[n, m, Real], ArrSpec)

    # Explicit Fin / Where / Sigma / Union preserved identically
    tri = Where[Var("i") : Fin[n], Var("j") : Fin[n], Var("j") < Var("i")]
    sig = Sigma[Var("i") : Fin[n], Fin[Var("i") + 1]]
    assert Arr[tri, Real] == ArrSpec((tri,), Real)
    assert Arr[sig, Real] == ArrSpec((sig,), Real)
    assert Arr[Fin[n] + Fin[m], Real] == ArrSpec((Fin[n] + Fin[m],), Real)

    # Invalid element types and invalid axis names preserve diagnostics
    @kernel
    def bad_dim_dtype(x: Arr[n, m]) -> None:
        for i in x.dom:
            x[i] = 0

    with pytest.raises(TypeError, match=r"uses Dim\('m'\) as an element sort"):
        _ = bad_dim_dtype.term

    @kernel
    def bad_builtin_axis(x: Arr[max, Real]) -> None:  # type: ignore[valid-type]
        for i in x.dom:
            x[i] = 0.0

    with pytest.raises(TraceError, match="not an index type"):
        _ = bad_builtin_axis.term

    @kernel
    def bad_builtin_fin(x: Arr[Fin[max], Real]) -> None:  # type: ignore[valid-type]
        for i in x.dom:
            x[i] = 0.0

    with pytest.raises(TraceError, match="neither a name nor a number"):
        _ = bad_builtin_fin.term


def test_arr_shorthand_eager_and_postponed_annotations() -> None:
    # Local dims under postponed annotations
    r, c = dims("r c")

    @kernel
    def local_postponed(x: Arr[r, c, Real], y: Arr[r, c, Real]) -> None:
        for i, j in x.dom:
            y[i, j] = x[i, j] + 1.0

    # Eager annotations (no `from __future__ import annotations`)
    import linecache

    ns: dict[str, object] = {
        "Arr": Arr,
        "Real": Real,
        "Dim": Dim,
        "dims": dims,
        "kernel": kernel,
    }
    eager_src = """
p, q = dims("p q")
@kernel
def eager_kernel(x: Arr[p, 3, Real], y: Arr[p, 3, Real]):
    tmp: Arr[p, 3, Real]
    for i, j in x.dom:
        tmp[i, j] = 2.0 * x[i, j]
    for i, j in y.dom:
        y[i, j] = tmp[i, j] + 1.0
"""
    eager_fn = "<eager_arr_shorthand>"
    linecache.cache[eager_fn] = (
        len(eager_src),
        None,
        eager_src.splitlines(keepends=True),
        eager_fn,
    )
    exec(compile(eager_src, eager_fn, "exec", dont_inherit=True), ns)
    eager_kernel = ns["eager_kernel"]

    x = np.arange(12, dtype=np.float64).reshape(4, 3)
    y_nat = np.zeros_like(x)
    local_postponed(x, y_nat)
    np.testing.assert_allclose(y_nat, x + 1.0)
    y_c = np.zeros_like(x)
    Schedule(local_postponed, target="c").compiled()(x=x, y=y_c)
    np.testing.assert_allclose(y_c, x + 1.0)

    e_nat = np.zeros_like(x)
    eager_kernel(x, e_nat)  # type: ignore[operator]
    np.testing.assert_allclose(e_nat, 2.0 * x + 1.0)
    e_c = np.zeros_like(x)
    Schedule(eager_kernel, target="c").compiled()(x=x, y=e_c)
    np.testing.assert_allclose(e_c, 2.0 * x + 1.0)


def test_arr_shorthand_execution_c_and_ragged() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(5, 6))
    b = rng.normal(size=(4, 6))
    out_nat = np.zeros((5, 4), dtype=np.float64)
    shorthand_matmul_like(a, b, out_nat)
    np.testing.assert_allclose(out_nat, a @ b.T)

    fact = LoopyExecutor(target="c").differential(
        shorthand_matmul_like[Real],
        Schedule(shorthand_matmul_like[Real], target="c"),
        {"a": a, "b": b, "out": np.zeros((5, 4), dtype=np.float64)},
    )
    assert fact.status is Status.TESTED, fact.provenance

    # Const[int] + shorthand
    xc = rng.normal(size=(5, 4))
    oc_nat = np.zeros(5)
    shorthand_const_axis(xc, oc_nat)
    np.testing.assert_allclose(oc_nat, xc.sum(axis=1))
    oc_c = np.zeros(5)
    Schedule(shorthand_const_axis, target="c").compiled()(x=xc, out=oc_c)
    np.testing.assert_allclose(oc_c, oc_nat)

    # Ragged + shorthand
    offsets = np.array([0, 2, 2, 5], dtype=np.int64)
    col = Arr.ragged(offsets=offsets, values=[0, 2, 1, 2, 3], dtype=np.int32)
    val = Arr.ragged(offsets=offsets, values=[1.0, 2.0, 3.0, 4.0, 5.0])
    xv = np.array([10.0, 20.0, 30.0, 40.0])
    y_nat = np.zeros(3)
    shorthand_ragged_spmv(col, val, xv, y_nat)
    y_c = np.zeros(3)
    Schedule(shorthand_ragged_spmv[Real], target="c").compiled()(
        col=Rows(col.numpy(), offsets=offsets),
        val=Rows(val.numpy(), offsets=offsets),
        x=xv,
        y=y_c,
    )
    np.testing.assert_allclose(y_c, y_nat)


# }}}


# {{{ 2. domain_product(*domains)


@kernel
def outer_sum_dom(
    a: Arr[m, Real],
    b: Arr[n, Real],
    out: Arr[m, n, Real],
) -> None:
    for i, j in domain_product(a.dom, b.dom):
        out[i, j] = a[i] + 2.0 * b[j]


@kernel
def batched_fin_product(
    nb_s: Nat,
    m_s: Nat,
    n_s: Nat,
    a: Arr[nb_s, m_s, Real],
    b: Arr[nb_s, n_s, Real],
    out: Arr[nb_s, m_s, n_s, Real],
) -> None:
    for b_idx, i, j in domain_product(Fin[nb_s], Fin[m_s], Fin[n_s]):
        out[b_idx, i, j] = a[b_idx, i] * b[b_idx, j]


@kernel
def const_fin_product(out: Arr[3, 4, Int]) -> None:
    for i, j in domain_product(Fin[3], Fin[4]):
        out[i, j] = i * 10 + j


def test_domain_product_validation() -> None:
    with pytest.raises(ValueError, match="at least 2 domains"):
        domain_product(Fin[4])
    with pytest.raises(ValueError, match="at least 2 domains"):
        domain_product()
    with pytest.raises(TypeError, match="pass arr.dom instead"):
        domain_product(Arr.zeros(4), Arr.zeros(3))
    with pytest.raises(TypeError, match="expects iteration domains"):
        domain_product(Fin[4], [1, 2, 3])

    @kernel
    def bad_arity(a: Arr[m, Real], b: Arr[n, Real], out: Arr[m, n, Real]) -> None:
        for i, j, k in domain_product(a.dom, b.dom):  # type: ignore[misc]
            out[i, j] = a[i] + b[j] + k

    with pytest.raises(TraceError, match="binds 3 name"):
        _ = bad_arity.term


def test_domain_product_native_interpret_and_c_transforms() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([10.0, 20.0, 30.0, 40.0])
    expected = a[:, None] + 2.0 * b[None, :]

    out_nat = np.zeros((5, 4))
    outer_sum_dom(a, b, out_nat)
    np.testing.assert_allclose(out_nat, expected)

    res_interp = interpret(
        outer_sum_dom.term,
        {"a": Arr.from_numpy(a), "b": Arr.from_numpy(b), "out": Arr.zeros((5, 4))},
    )
    np.testing.assert_allclose(res_interp["out"], expected)

    # Split, reorder, tile, and OpenMP parallel on C
    sched_split = (
        Schedule(outer_sum_dom, target="c")
        .split(outer_sum_dom.i, 2)
        .reorder(outer_sum_dom.j, outer_sum_dom.i.outer, outer_sum_dom.i.inner)
    )
    out_split = np.zeros((5, 4))
    sched_split.compiled()(a=a, b=b, out=out_split)
    np.testing.assert_allclose(out_split, expected)

    sched_tile = (
        Schedule(outer_sum_dom, target="c")
        .tile(outer_sum_dom.i, outer_sum_dom.j, 2, 2)
        .parallel(outer_sum_dom.i.outer)
    )
    assert "#pragma omp parallel for" in emit_code(sched_tile)
    out_tile = np.zeros((5, 4))
    sched_tile.compiled()(a=a, b=b, out=out_tile)
    np.testing.assert_allclose(out_tile, expected)

    # 3D Fin product with symbolic sizes
    rng = np.random.default_rng(11)
    ab = rng.normal(size=(2, 3))
    bb = rng.normal(size=(2, 4))
    out3_nat = np.zeros((2, 3, 4))
    batched_fin_product(2, 3, 4, ab, bb, out3_nat)
    np.testing.assert_allclose(out3_nat, ab[:, :, None] * bb[:, None, :])

    sched3 = Schedule(batched_fin_product, target="c").reorder(
        batched_fin_product.b_idx, batched_fin_product.j, batched_fin_product.i
    )
    out3_c = np.zeros((2, 3, 4))
    sched3.compiled()(nb_s=2, m_s=3, n_s=4, a=ab, b=bb, out=out3_c)
    np.testing.assert_allclose(out3_c, out3_nat)

    # Constant Fin[3] x Fin[4] product (real loops, not unrolled)
    c_nat = np.zeros((3, 4), dtype=np.int64)
    const_fin_product(c_nat)
    c_sched = Schedule(const_fin_product, target="c").reorder(
        const_fin_product.j, const_fin_product.i
    )
    c_out = np.zeros((3, 4), dtype=np.int64)
    c_sched.compiled()(out=c_out)
    np.testing.assert_array_equal(c_out, c_nat)


# }}}


# {{{ 3. argmin and argmax reductions


@kernel
def row_argmin_f64(x: Arr[m, n, Real], out: Arr[m, Int]) -> None:
    for i in out.dom:
        if x.dom[i].size > 0:
            out[i] = argmin(x.dom[i], lambda j: x[i, j])


@kernel
def row_argmax_f64(x: Arr[m, n, Real], out: Arr[m, Int]) -> None:
    for i in out.dom:
        if x.dom[i].size > 0:
            out[i] = argmax(x.dom[i], lambda j: x[i, j])


@kernel
def row_argmin_f32(x: Arr[m, n, np.float32], out: Arr[m, np.int32]) -> None:
    for i in out.dom:
        if x.dom[i].size > 0:
            out[i] = argmin(x.dom[i], lambda j: x[i, j])


@kernel
def row_argmax_i32(x: Arr[m, n, np.int32], out: Arr[m, np.int32]) -> None:
    for i in out.dom:
        if x.dom[i].size > 0:
            out[i] = argmax(x.dom[i], lambda j: x[i, j])


@kernel
def row_argmin_i64(x: Arr[m, n, np.int64], out: Arr[m, np.int64]) -> None:
    for i in out.dom:
        if x.dom[i].size > 0:
            out[i] = argmin(x.dom[i], lambda j: x[i, j])


@kernel
def const_fin_argmin_match(
    targets: Arr[m, Real],
    modes: Arr[5, Real],
    best: Arr[m, Fin[5]],
) -> None:
    for i in targets.dom:
        best[i] = argmin(
            Fin[5],
            lambda k: (targets[i] - modes[k]) * (targets[i] - modes[k]),
        )


@kernel(non_polyhedral=True)
def gather_at_argmin(x: Arr[m, n, Real], y: Arr[m, n, Real], out: Arr[m, Real]) -> None:
    for i in out.dom:
        if x.dom[i].size > 0:
            out[i] = y[i, argmin(x.dom[i], lambda j: x[i, j])]


def test_argmin_argmax_refusals() -> None:
    # Empty constant Fin[0] -> ValueError (native and traced)
    with pytest.raises(ValueError, match="empty domain"):
        argmin(Fin[0], lambda j: j)
    with pytest.raises(ValueError, match="empty domain"):
        argmax(Fin[0], lambda j: j)

    @kernel
    def empty_const(out: Arr[1, Int]) -> None:
        out[0] = argmin(Fin[0], lambda j: j)

    with pytest.raises(ValueError, match="empty domain"):
        _ = empty_const.term

    # Complex / bool bodies -> TraceError (native and traced)
    with pytest.raises(TraceError, match="complex"):
        argmin(Fin[3], lambda j: complex(j, 1.0))
    with pytest.raises(TraceError, match="truth"):
        argmax(Fin[3], lambda j: j == 1)

    @kernel
    def complex_argmin(z: Arr[4, np.complex128], out: Arr[1, Int]) -> None:
        out[0] = argmin(z.dom, lambda j: z[j])

    with pytest.raises(TraceError, match="complex"):
        _ = complex_argmin.term

    @kernel
    def bool_argmax(b: Arr[4, Bool], out: Arr[1, Int]) -> None:
        out[0] = argmax(b.dom, lambda j: b[j])

    with pytest.raises(TraceError, match="truth"):
        _ = bool_argmax.term

    # Unguarded symbolic domain -> TraceError (isl catches empty n=0)
    @kernel
    def unguarded_argmin(x: Arr[m, n, Real], out: Arr[m, Int]) -> None:
        for i in out.dom:
            out[i] = argmin(x.dom[i], lambda j: x[i, j])

    with pytest.raises(TraceError, match="empty"):
        _ = unguarded_argmin.term


def test_argmin_argmax_dtypes_tiebreaking_and_c_openmp() -> None:
    # Deterministic first-index tie-breaking + extreme values (inf, iinfo max/min)
    x_f64 = np.array(
        [
            [5.0, 2.0, 2.0, 3.0],
            [np.inf, np.inf, np.inf, np.inf],
            [-np.inf, -np.inf, 0.0, 1.0],
            [1.0, 9.0, 9.0, 4.0],
        ],
        dtype=np.float64,
    )
    for kern, expected in (
        (row_argmin_f64, np.array([1, 0, 0, 0], dtype=np.int64)),
        (row_argmax_f64, np.array([0, 0, 3, 1], dtype=np.int64)),
    ):
        assert any(
            f.kind == "nonempty" and f.status is Status.DECIDED
            for f in decided_facts(kern.term)
        )
        out_nat = np.full(4, -99, dtype=np.int64)
        kern(x_f64, out_nat)
        np.testing.assert_array_equal(out_nat, expected)

        res_i = interpret(
            kern.term,
            {"x": Arr.from_numpy(x_f64), "out": Arr.zeros(4, dtype=np.int64)},
        )
        np.testing.assert_array_equal(res_i["out"], expected)

        out_c = np.full(4, -99, dtype=np.int64)
        Schedule(kern, target="c").compiled()(x=x_f64, out=out_c)
        np.testing.assert_array_equal(out_c, expected)

        # OpenMP parallel on outer loop
        sched_omp = Schedule(kern, target="c").parallel(kern.i)
        assert "#pragma omp parallel for" in emit_code(sched_omp)
        out_omp = np.full(4, -99, dtype=np.int64)
        sched_omp.compiled()(x=x_f64, out=out_omp)
        np.testing.assert_array_equal(out_omp, expected)

    # float32
    x_f32 = np.array([[3.0, -1.5, -1.5, 2.0], [4.0, 4.0, 1.0, 1.0]], dtype=np.float32)
    out_f32 = np.zeros(2, dtype=np.int32)
    row_argmin_f32(x_f32, out_f32)
    np.testing.assert_array_equal(out_f32, [1, 2])
    out_f32_c = np.zeros(2, dtype=np.int32)
    Schedule(row_argmin_f32, target="c").compiled()(x=x_f32, out=out_f32_c)
    np.testing.assert_array_equal(out_f32_c, [1, 2])

    # int32 (including INT32_MIN / INT32_MAX ties)
    i32_min = np.iinfo(np.int32).min
    i32_max = np.iinfo(np.int32).max
    x_i32 = np.array(
        [[i32_min, i32_min, i32_min], [5, i32_max, i32_max]], dtype=np.int32
    )
    out_i32 = np.zeros(2, dtype=np.int32)
    row_argmax_i32(x_i32, out_i32)
    np.testing.assert_array_equal(out_i32, [0, 1])
    out_i32_c = np.zeros(2, dtype=np.int32)
    Schedule(row_argmax_i32, target="c").compiled()(x=x_i32, out=out_i32_c)
    np.testing.assert_array_equal(out_i32_c, [0, 1])

    # int64 (including INT64_MAX ties)
    i64_max = np.iinfo(np.int64).max
    x_i64 = np.array([[i64_max, i64_max, i64_max], [7, -3, -3]], dtype=np.int64)
    out_i64 = np.zeros(2, dtype=np.int64)
    row_argmin_i64(x_i64, out_i64)
    np.testing.assert_array_equal(out_i64, [0, 1])
    out_i64_c = np.zeros(2, dtype=np.int64)
    Schedule(row_argmin_i64, target="c").compiled()(x=x_i64, out=out_i64_c)
    np.testing.assert_array_equal(out_i64_c, [0, 1])

    # Constant Fin[5] box_mode_match pattern + gather_at_argmin
    targets = np.array([0.1, 2.4, 4.9, 1.5], dtype=np.float64)
    modes = np.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=np.float64)
    best_nat = np.zeros(4, dtype=np.int64)
    const_fin_argmin_match(targets, modes, best_nat)
    np.testing.assert_array_equal(best_nat, [0, 2, 4, 1])
    best_c = np.zeros(4, dtype=np.int32)
    Schedule(const_fin_argmin_match, target="c").parallel(
        const_fin_argmin_match.i
    ).compiled()(targets=targets, modes=modes, best=best_c)
    np.testing.assert_array_equal(best_c, best_nat)

    y_vals = np.arange(16, dtype=np.float64).reshape(4, 4)
    g_nat = np.zeros(4, dtype=np.float64)
    gather_at_argmin(x_f64, y_vals, g_nat)
    g_c = np.zeros(4, dtype=np.float64)
    Schedule(gather_at_argmin, target="c").compiled()(x=x_f64, y=y_vals, out=g_c)
    np.testing.assert_allclose(g_c, g_nat)


# }}}


# {{{ 4. OpenMP C Schedule.atomic + atomic_min / atomic_max / atomic_or


@kernel
def scatter_add_f64(
    cell: Arr[nc, 3, Fin[nv]],
    yl: Arr[nc, 3, Real],
    y: Arr[nv, Real],
) -> None:
    for c in yl.dom:
        for k in yl.dom[c]:
            y[cell[c, k]] += yl[c, k]


@kernel
def scatter_add_i32(
    idx: Arr[n, Fin[nv]],
    vals: Arr[n, np.int32],
    y: Arr[nv, np.int32],
) -> None:
    for i in vals.dom:
        y[idx[i]] += vals[i]


@kernel
def zero_then_scatter_add(
    cell: Arr[nc, 3, Fin[nv]],
    yl: Arr[nc, 3, Real],
    y: Arr[nv, Real],
) -> None:
    for v in y.dom:
        y[v] = 0.0
    for c in yl.dom:
        for k in yl.dom[c]:
            y[cell[c, k]] += yl[c, k]


@kernel
def scatter_min_f64(
    idx: Arr[n, Fin[nv]],
    vals: Arr[n, Real],
    out: Arr[nv, Real],
) -> None:
    for i in vals.dom:
        atomic_min(out, idx[i], vals[i])


@kernel
def scatter_max_f32(
    idx: Arr[n, Fin[nv]],
    vals: Arr[n, np.float32],
    out: Arr[nv, np.float32],
) -> None:
    for i in vals.dom:
        atomic_max(out, idx[i], vals[i])


@kernel
def scatter_min_i64(
    idx: Arr[n, Fin[nv]],
    vals: Arr[n, np.int64],
    out: Arr[nv, np.int64],
) -> None:
    for i in vals.dom:
        atomic_min(out, idx[i], vals[i])


@kernel
def scatter_max_i32(
    idx: Arr[n, Fin[nv]],
    vals: Arr[n, np.int32],
    out: Arr[nv, np.int32],
) -> None:
    for i in vals.dom:
        atomic_max(out, idx[i], vals[i])


@kernel
def scatter_or_i32(
    idx: Arr[n, Fin[nv]],
    bits: Arr[n, np.int32],
    out: Arr[nv, np.int32],
) -> None:
    for i in bits.dom:
        atomic_or(out, idx[i], bits[i])


@kernel
def scatter_or_i64(
    idx: Arr[n, Fin[nv]],
    shifts: Arr[n, Fin[30]],
    out: Arr[nv, np.int64],
) -> None:
    for i in shifts.dom:
        atomic_or(out, idx[i], np.int64(1) << shifts[i])


@kernel
def scratch_atomic_bucket(
    idx: Arr[n, Fin[nv]],
    vals: Arr[n, Real],
    out: Arr[nv, Real],
) -> None:
    buf: Arr[nv, Real]
    for v in buf.dom:
        buf[v] = 0.0
    for i in vals.dom:
        buf[idx[i]] += vals[i]
    for v in out.dom:
        out[v] = buf[v]


def test_atomic_ops_validation() -> None:
    with pytest.raises(TypeError, match="supports int32, int64"):
        atomic_or(np.zeros(4, dtype=np.float64), 0, 1)
    with pytest.raises(TypeError, match="integer value"):
        atomic_or(np.zeros(4, dtype=np.int64), 0, 1.5)
    with pytest.raises(TypeError, match="does not support"):
        atomic_min(np.zeros(4, dtype=np.float64), 0, 1j)
    with pytest.raises(TypeError, match="supports int32, int64, float32, float64"):
        atomic_max(np.zeros(4, dtype=np.complex128), 0, 1.0)

    @kernel
    def bad_or_float(x: Arr[n, Real]) -> None:
        for i in x.dom:
            atomic_or(x, i, 1)

    with pytest.raises(TraceError, match="does not support"):
        _ = bad_or_float.term

    @kernel
    def bad_min_complex(x: Arr[n, np.complex128]) -> None:
        for i in x.dom:
            atomic_min(x, i, 1.0)

    with pytest.raises(TraceError, match="does not support"):
        _ = bad_min_complex.term


def test_openmp_c_atomic_codegen_and_stress_execution() -> None:
    # Unparallelized C atomic still emits plain code
    plain_sched = Schedule(scatter_add_f64, target="c").atomic(scatter_add_f64.y)
    assert "omp atomic" not in emit_code(plain_sched)
    assert "__atomic_compare_exchange_n" not in emit_code(plain_sched)

    # Parallelized C atomic emits #pragma omp atomic update for +=
    omp_add = (
        Schedule(scatter_add_f64, target="c")
        .atomic(scatter_add_f64.y)
        .parallel(scatter_add_f64.c)
    )
    code_add = emit_code(omp_add)
    assert "#pragma omp parallel for" in code_add
    assert "#pragma omp atomic update" in code_add

    # Parallelized zero-then-scatter emits #pragma omp atomic write + update
    omp_zero = (
        Schedule(zero_then_scatter_add, target="c")
        .atomic(zero_then_scatter_add.y)
        .parallel(zero_then_scatter_add.c)
    )
    code_zero = emit_code(omp_zero)
    assert "#pragma omp atomic write" in code_zero
    assert "#pragma omp atomic update" in code_zero

    # High-contention OpenMP stress test: 2048 cells into 7 buckets
    rng = np.random.default_rng(42)
    cells = rng.integers(0, 7, size=(2048, 3), dtype=np.int32)
    yl = rng.normal(size=(2048, 3))
    y_nat = np.zeros(7, dtype=np.float64)
    scatter_add_f64(cells, yl, y_nat)

    y_omp = np.zeros(7, dtype=np.float64)
    omp_add.compiled()(cell=cells, yl=yl, y=y_omp)
    np.testing.assert_allclose(y_omp, y_nat, rtol=1e-11, atol=1e-11)

    y_zero_omp = np.full(7, 999.0, dtype=np.float64)
    omp_zero.compiled()(cell=cells, yl=yl, y=y_zero_omp)
    np.testing.assert_allclose(y_zero_omp, y_nat, rtol=1e-11, atol=1e-11)

    # int32 += atomic
    idx = rng.integers(0, 7, size=4096, dtype=np.int32)
    vals_i32 = rng.integers(-50, 50, size=4096, dtype=np.int32)
    out_i32_nat = np.zeros(7, dtype=np.int32)
    scatter_add_i32(idx, vals_i32, out_i32_nat)
    out_i32_omp = np.zeros(7, dtype=np.int32)
    Schedule(scatter_add_i32, target="c").atomic(scatter_add_i32.y).parallel(
        scatter_add_i32.i
    ).compiled()(idx=idx, vals=vals_i32, y=out_i32_omp)
    np.testing.assert_array_equal(out_i32_omp, out_i32_nat)

    # Scratch temporary updated atomically under OpenMP stays shared (not private!)
    vals_f64 = rng.normal(size=2048)
    s_nat = np.zeros(7, dtype=np.float64)
    scratch_atomic_bucket(idx[:2048], vals_f64, s_nat)
    sched_scratch = (
        Schedule(scratch_atomic_bucket, target="c")
        .atomic(scratch_atomic_bucket.buf)
        .parallel(scratch_atomic_bucket.i)
    )
    code_scratch = emit_code(sched_scratch)
    assert "private(buf)" not in code_scratch
    assert "#pragma omp atomic update" in code_scratch
    s_omp = np.zeros(7, dtype=np.float64)
    sched_scratch.compiled()(idx=idx[:2048], vals=vals_f64, out=s_omp)
    np.testing.assert_allclose(s_omp, s_nat, rtol=1e-11, atol=1e-11)

    # Unsupported dtype (complex128) on C + OpenMP atomic is unbuildable
    @kernel
    def complex_atomic(
        idx: Arr[n, Fin[nv]],
        vals: Arr[n, np.complex128],
        out: Arr[nv, np.complex128],
    ) -> None:
        for i in vals.dom:
            out[idx[i]] += vals[i]

    bad_sched = (
        Schedule(complex_atomic, target="c")
        .atomic(complex_atomic.out)
        .parallel(complex_atomic.i)
    )
    ok, reason = bad_sched.buildable
    assert not ok and "complex128" in reason


def test_atomic_min_max_or_native_interpret_and_c_openmp() -> None:
    rng = np.random.default_rng(123)
    idx = rng.integers(0, 7, size=4096, dtype=np.int32)

    # float64 atomic_min (CAS loop on C/OpenMP)
    vals_f64 = rng.normal(size=4096)
    min_f64_nat = np.full(7, np.inf, dtype=np.float64)
    scatter_min_f64(idx, vals_f64, min_f64_nat)
    sched_min_f64 = (
        Schedule(scatter_min_f64, target="c")
        .atomic(scatter_min_f64.out)
        .parallel(scatter_min_f64.i)
    )
    code_min_f64 = emit_code(sched_min_f64)
    assert "__atomic_compare_exchange_n" in code_min_f64
    assert "#pragma omp parallel for" in code_min_f64
    min_f64_omp = np.full(7, np.inf, dtype=np.float64)
    sched_min_f64.compiled()(idx=idx, vals=vals_f64, out=min_f64_omp)
    np.testing.assert_array_equal(min_f64_omp, min_f64_nat)

    # Interpreter agrees on small input
    res_min = interpret(
        scatter_min_f64.term,
        {
            "idx": Arr.from_numpy(idx[:32]),
            "vals": Arr.from_numpy(vals_f64[:32]),
            "out": Arr.from_numpy(np.full(7, np.inf, dtype=np.float64)),
        },
    )
    ref_small = np.full(7, np.inf, dtype=np.float64)
    scatter_min_f64(idx[:32], vals_f64[:32], ref_small)
    np.testing.assert_array_equal(res_min["out"], ref_small)

    # float32 atomic_max
    vals_f32 = rng.normal(size=4096).astype(np.float32)
    max_f32_nat = np.full(7, -np.inf, dtype=np.float32)
    scatter_max_f32(idx, vals_f32, max_f32_nat)
    sched_max_f32 = (
        Schedule(scatter_max_f32, target="c")
        .atomic(scatter_max_f32.out)
        .parallel(scatter_max_f32.i)
    )
    assert "__atomic_compare_exchange_n" in emit_code(sched_max_f32)
    max_f32_omp = np.full(7, -np.inf, dtype=np.float32)
    sched_max_f32.compiled()(idx=idx, vals=vals_f32, out=max_f32_omp)
    np.testing.assert_array_equal(max_f32_omp, max_f32_nat)

    # int64 atomic_min
    vals_i64 = rng.integers(-10**9, 10**9, size=4096, dtype=np.int64)
    min_i64_nat = np.full(7, np.iinfo(np.int64).max, dtype=np.int64)
    scatter_min_i64(idx, vals_i64, min_i64_nat)
    min_i64_omp = np.full(7, np.iinfo(np.int64).max, dtype=np.int64)
    Schedule(scatter_min_i64, target="c").atomic(scatter_min_i64.out).parallel(
        scatter_min_i64.i
    ).compiled()(idx=idx, vals=vals_i64, out=min_i64_omp)
    np.testing.assert_array_equal(min_i64_omp, min_i64_nat)

    # int32 atomic_max
    vals_i32 = rng.integers(-10**6, 10**6, size=4096, dtype=np.int32)
    max_i32_nat = np.full(7, np.iinfo(np.int32).min, dtype=np.int32)
    scatter_max_i32(idx, vals_i32, max_i32_nat)
    max_i32_omp = np.full(7, np.iinfo(np.int32).min, dtype=np.int32)
    Schedule(scatter_max_i32, target="c").atomic(scatter_max_i32.out).parallel(
        scatter_max_i32.i
    ).compiled()(idx=idx, vals=vals_i32, out=max_i32_omp)
    np.testing.assert_array_equal(max_i32_omp, max_i32_nat)

    # int32 atomic_or (emits #pragma omp atomic update with |=)
    bits_i32 = (np.int32(1) << rng.integers(0, 30, size=4096, dtype=np.int32)).astype(
        np.int32
    )
    or_i32_nat = np.zeros(7, dtype=np.int32)
    scatter_or_i32(idx, bits_i32, or_i32_nat)
    sched_or_i32 = (
        Schedule(scatter_or_i32, target="c")
        .atomic(scatter_or_i32.out)
        .parallel(scatter_or_i32.i)
    )
    code_or_i32 = emit_code(sched_or_i32)
    assert "#pragma omp atomic update" in code_or_i32
    assert "|=" in code_or_i32
    or_i32_omp = np.zeros(7, dtype=np.int32)
    sched_or_i32.compiled()(idx=idx, bits=bits_i32, out=or_i32_omp)
    np.testing.assert_array_equal(or_i32_omp, or_i32_nat)

    # int64 atomic_or with shift expression
    shifts = rng.integers(0, 30, size=4096, dtype=np.int32)
    or_i64_nat = np.zeros(7, dtype=np.int64)
    scatter_or_i64(idx, shifts, or_i64_nat)
    or_i64_omp = np.zeros(7, dtype=np.int64)
    Schedule(scatter_or_i64, target="c").atomic(scatter_or_i64.out).parallel(
        scatter_or_i64.i
    ).compiled()(idx=idx, shifts=shifts, out=or_i64_omp)
    np.testing.assert_array_equal(or_i64_omp, or_i64_nat)

    # Without Schedule.atomic, parallelizing scatter_min is refused with IllegalCast
    with pytest.raises(IllegalCast, match="atomic"):
        Schedule(scatter_min_f64, target="c").parallel(scatter_min_f64.i)


# }}}


# {{{ OpenCL PoCL 7.1 end-to-end tests for all 4 features


def test_all_four_features_opencl_pocl() -> None:
    pytest.importorskip("pyopencl")
    exec_cl = LoopyExecutor(target="opencl")
    rng = np.random.default_rng(99)

    # 1. Arr[n, m, T] shorthand + Scratch[n, m + 1, T] on OpenCL
    a = rng.normal(size=(8, 6))
    b = rng.normal(size=(4, 6))
    sched_short = Schedule(shorthand_matmul_like[Real], target="opencl").parallel_for(
        shorthand_matmul_like[Real].i, local_size=4
    )
    fact = exec_cl.differential(
        shorthand_matmul_like[Real],
        sched_short,
        {"a": a, "b": b, "out": np.zeros((8, 4))},
    )
    assert fact.status is Status.TESTED, fact.provenance

    # 2. domain_product 2D + 3D with parallel_for on OpenCL
    va = rng.normal(size=12)
    vb = rng.normal(size=10)
    sched_prod = Schedule(outer_sum_dom, target="opencl").parallel_for(
        (outer_sum_dom.i, outer_sum_dom.j), local_size=(2, 2)
    )
    fact = exec_cl.differential(
        outer_sum_dom,
        sched_prod,
        {"a": va, "b": vb, "out": np.zeros((12, 10))},
    )
    assert fact.status is Status.TESTED, fact.provenance

    ab = rng.normal(size=(3, 4))
    bb = rng.normal(size=(3, 5))
    sched_prod3 = Schedule(batched_fin_product, target="opencl").parallel_for(
        batched_fin_product.b_idx, local_size=1
    )
    fact = exec_cl.differential(
        batched_fin_product,
        sched_prod3,
        {"nb_s": 3, "m_s": 4, "n_s": 5, "a": ab, "b": bb, "out": np.zeros((3, 4, 5))},
    )
    assert fact.status is Status.TESTED, fact.provenance

    # 3. argmin / argmax across float64, float32, int32, int64 + const Fin[5] on OpenCL
    x_f64 = np.array(
        [[5.0, 2.0, 2.0, 3.0], [np.inf, np.inf, np.inf, np.inf], [-1.0, 9.0, 9.0, 0.0]],
        dtype=np.float64,
    )
    for kern in (row_argmin_f64, row_argmax_f64):
        sched = Schedule(kern, target="opencl").parallel_for(kern.i, local_size=1)
        fact = exec_cl.differential(
            kern, sched, {"x": x_f64, "out": np.zeros(3, dtype=np.int64)}
        )
        assert fact.status is Status.TESTED, fact.provenance

    x_f32 = np.array([[3.0, -1.5, -1.5, 2.0], [4.0, 4.0, 1.0, 1.0]], dtype=np.float32)
    fact = exec_cl.differential(
        row_argmin_f32,
        Schedule(row_argmin_f32, target="opencl").parallel_for(
            row_argmin_f32.i, local_size=1
        ),
        {"x": x_f32, "out": np.zeros(2, dtype=np.int32)},
    )
    assert fact.status is Status.TESTED, fact.provenance

    x_i32 = np.array([[-10, 5, 5, 2], [0, -1, -1, 0]], dtype=np.int32)
    fact = exec_cl.differential(
        row_argmax_i32,
        Schedule(row_argmax_i32, target="opencl").parallel_for(
            row_argmax_i32.i, local_size=1
        ),
        {"x": x_i32, "out": np.zeros(2, dtype=np.int32)},
    )
    assert fact.status is Status.TESTED, fact.provenance

    x_i64 = np.array([[9, -4, -4, 3], [1, 1, 1, 1]], dtype=np.int64)
    fact = exec_cl.differential(
        row_argmin_i64,
        Schedule(row_argmin_i64, target="opencl").parallel_for(
            row_argmin_i64.i, local_size=1
        ),
        {"x": x_i64, "out": np.zeros(2, dtype=np.int64)},
    )
    assert fact.status is Status.TESTED, fact.provenance

    targets = np.array([0.1, 2.4, 4.9, 1.5], dtype=np.float64)
    modes = np.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=np.float64)
    fact = exec_cl.differential(
        const_fin_argmin_match,
        Schedule(const_fin_argmin_match, target="opencl").parallel_for(
            const_fin_argmin_match.i, local_size=2
        ),
        {"targets": targets, "modes": modes, "best": np.zeros(4, dtype=np.int64)},
    )
    assert fact.status is Status.TESTED, fact.provenance

    # 4. atomic_min / atomic_max / atomic_or on OpenCL across all dtypes
    idx = rng.integers(0, 7, size=512, dtype=np.int64)
    for kern, vals, init_val, dtype in (
        (scatter_min_f64, rng.normal(size=512), np.inf, np.float64),
        (
            scatter_max_f32,
            rng.normal(size=512).astype(np.float32),
            -np.inf,
            np.float32,
        ),
        (
            scatter_min_i64,
            rng.integers(-10**6, 10**6, size=512, dtype=np.int64),
            np.iinfo(np.int64).max,
            np.int64,
        ),
        (
            scatter_max_i32,
            rng.integers(-10**5, 10**5, size=512, dtype=np.int32),
            np.iinfo(np.int32).min,
            np.int32,
        ),
    ):
        sched = (
            Schedule(kern, target="opencl")
            .atomic(kern.out)
            .parallel_for(kern.i, local_size=16)
        )
        fact = exec_cl.differential(
            kern,
            sched,
            {"idx": idx, "vals": vals, "out": np.full(7, init_val, dtype=dtype)},
        )
        assert fact.status is Status.TESTED, fact.provenance

    bits_i32 = (np.int32(1) << rng.integers(0, 30, size=512, dtype=np.int32)).astype(
        np.int32
    )
    fact = exec_cl.differential(
        scatter_or_i32,
        Schedule(scatter_or_i32, target="opencl")
        .atomic(scatter_or_i32.out)
        .parallel_for(scatter_or_i32.i, local_size=16),
        {"idx": idx, "bits": bits_i32, "out": np.zeros(7, dtype=np.int32)},
    )
    assert fact.status is Status.TESTED, fact.provenance

    shifts = rng.integers(0, 30, size=512, dtype=np.int64)
    fact = exec_cl.differential(
        scatter_or_i64,
        Schedule(scatter_or_i64, target="opencl")
        .atomic(scatter_or_i64.out)
        .parallel_for(scatter_or_i64.i, local_size=16),
        {"idx": idx, "shifts": shifts, "out": np.zeros(7, dtype=np.int64)},
    )
    assert fact.status is Status.TESTED, fact.provenance


# }}}
