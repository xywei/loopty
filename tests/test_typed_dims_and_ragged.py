"""Tests for typed ``Ragged("name")``/``RaggedFamily``, ``Dim``/``dims``, and typing.

This file intentionally contains ZERO ``# noqa: F821`` or ``# noqa: UP037``
directives: declaring ``n, m = dims("n m")`` and ``pairs = Ragged("pairs")`` /
``RaggedFamily("pairs")`` binds every annotation token cleanly for ruff, mypy,
and pyright.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Nat, Real
from lanky.terms import Var, structurally_equal

import loopty
from loopty import (
    Arr,
    Const,
    Dim,
    Distinct,
    DType,
    Fin,
    Ragged,
    RaggedFamily,
    Rows,
    Schedule,
    Scratch,
    TraceError,
    dims,
    facts_for,
    kernel,
    reduce_sum,
)
from loopty.arr import ArrSpec, RaggedSpec
from loopty.idx import delinearize, linearize, strides_of
from loopty.trace import explicit_ragged_offsets

n, m, row_starts = dims("n m row_starts")
pairs = Ragged("pairs")
fam = RaggedFamily("fam")
T = DType("T", default=Real, kind="inexact")


@kernel
def spmv_direct_ragged(
    col: Arr[Fin[n], pairs, Fin[m]],
    val: Arr[Fin[n], pairs, T],
    x: Arr[Fin[m], T],
    y: Arr[Fin[n], T],
    *,
    accumulate: Const[bool] = False,
) -> None:
    for r in y.dom:
        acc = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])
        if accumulate:
            y[r] += acc
        else:
            y[r] = acc


@kernel
def spmv_wrapped_ragged_family(
    col: Arr[Fin[n], Ragged[fam], Fin[m]],
    val: Arr[Fin[n], Ragged[fam], T],
    x: Arr[Fin[m], T],
    y: Arr[Fin[n], T],
) -> None:
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def diff_n_plus_1(
    prefix: Arr[Fin[n + 1], T],
    out: Arr[Fin[n], T],
) -> None:
    for i in out.dom:
        out[i] = prefix[i + 1] - prefix[i]


@kernel
def scatter_distinct(
    idx: Arr[Fin[n], Distinct[Fin[m]]],
    src: Arr[Fin[n], T],
    dst: Arr[Fin[m], T],
) -> None:
    for i in src.dom:
        dst[idx[i]] = src[i]


@kernel
def scratch_scale_and_add(
    x: Arr[Fin[n], T],
    y: Arr[Fin[n], T],
    tmp: Scratch[Fin[n], T],
) -> None:
    for i in tmp.dom:
        tmp[i] = 2.0 * x[i]
    for i in y.dom:
        y[i] = tmp[i] + 1.0


@kernel
def explicit_offsets_row_sum(
    row_starts: Arr[Fin[n + 1], Nat],
    val: Arr[Fin[n], Ragged[row_starts], Real],
    out: Arr[Fin[n], Real],
) -> None:
    for r in out.dom:
        out[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def param_named_like_count_free_family(
    pairs: Arr[Fin[n], Real],
    val: Arr[Fin[n], Ragged("pairs"), Real],
    out: Arr[Fin[n], Real],
) -> None:
    for r in out.dom:
        out[r] = pairs[r] + reduce_sum(val[r, j] for j in val.dom[r])


def test_top_level_exports_and_lazy_import_hygiene() -> None:
    import lanky

    assert loopty.Dim is Dim
    assert loopty.dims is dims
    assert loopty.RaggedFamily is RaggedFamily
    assert Dim is lanky.Dim
    assert dims is lanky.dims
    for exported in ("Dim", "RaggedFamily", "dims"):
        assert exported in loopty.__all__

    code = (
        "import sys, loopty; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "from loopty import Dim, dims; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "from loopty import Ragged, RaggedFamily; "
        "assert 'loopy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "a, b = dims('a b'); "
        "p = Ragged('pairs'); "
        "q = RaggedFamily('pairs'); "
        "assert p == q and p.explicit is False"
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


def test_ragged_spec_soundness_and_validation() -> None:
    p_call = Ragged("pairs")
    p_family = RaggedFamily("pairs")
    p_sub = Ragged["pairs"]
    p_wrap_call = Ragged[p_call]
    p_wrap_family = Ragged[p_family]

    assert isinstance(p_call, RaggedSpec)
    assert p_call == RaggedSpec(family="pairs", explicit=False)
    assert p_family == p_call
    assert p_sub == p_call
    assert p_wrap_call is p_call
    assert p_wrap_family is p_family
    assert p_call.explicit is False
    assert p_family.explicit is False
    assert p_wrap_call.explicit is False
    assert p_wrap_family.explicit is False

    # Explicit offsets parameter tokens preserve explicit=True
    p_explicit_var = Ragged[Var("row_starts")]
    p_explicit_dim = Ragged[Dim("row_starts")]
    assert p_explicit_var == RaggedSpec(family="row_starts", explicit=True)
    assert p_explicit_dim == RaggedSpec(family="row_starts", explicit=True)
    assert p_explicit_var.explicit is True
    assert p_explicit_dim.explicit is True

    # Direct vs wrapped ArrSpec equality (including symbolic Dim extents)
    direct_spec = Arr[Fin[n], pairs, Real]
    wrapped_spec = Arr[Fin[n], Ragged[pairs], Real]
    str_spec = Arr[Fin[n], Ragged["pairs"], Real]
    assert isinstance(direct_spec, ArrSpec)
    assert direct_spec == wrapped_spec
    assert direct_spec == str_spec
    assert direct_spec != Arr[Fin[m], pairs, Real]

    # Validation rejects empty, non-identifier, keyword, and non-string family names
    for bad in ("", "1pairs", "a-b", "a b", "for", "class", "None", "True"):
        with pytest.raises(ValueError, match="valid non-empty Python identifier"):
            Ragged(bad)
        with pytest.raises(ValueError, match="valid non-empty Python identifier"):
            RaggedFamily(bad)
        with pytest.raises(ValueError, match="valid non-empty Python identifier"):
            _ = Ragged[bad]

    for bad_type in (None, 42, ("pairs",)):
        with pytest.raises(TypeError, match="must be a string"):
            Ragged(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be a string"):
            RaggedFamily(bad_type)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="expects a family name"):
        _ = Ragged[123]


def test_explicit_vs_count_free_family_soundness() -> None:
    # Explicit offsets via Ragged[row_starts] binds row_starts as explicit offsets
    assert explicit_ragged_offsets(explicit_offsets_row_sum.annotations) == (
        ("ragged_row_starts", "row_starts"),
    )
    assert explicit_offsets_row_sum.term.offsets == (
        ("ragged_row_starts", "row_starts"),
    )

    # Count-free Ragged("pairs") has explicit=False, so even a parameter named
    # `pairs` MUST NOT be bound as explicit offsets.
    assert explicit_ragged_offsets(param_named_like_count_free_family.annotations) == ()
    assert param_named_like_count_free_family.term.offsets == ()
    assert all(
        f.status is not Status.REFUTED
        for f in facts_for(param_named_like_count_free_family.term)
    )

    starts = np.array([0, 2, 2, 4], dtype=np.int64)
    dense_pairs = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    rag_vals = Arr.ragged(offsets=starts, values=[1.0, 2.0, 3.0, 4.0])
    out = np.zeros(3, dtype=np.float64)
    param_named_like_count_free_family(dense_pairs, rag_vals, out)
    np.testing.assert_allclose(out, [13.0, 20.0, 37.0])

    out_c = np.zeros(3, dtype=np.float64)
    Schedule(param_named_like_count_free_family, target="c").compiled()(
        pairs=dense_pairs,
        val=Rows(rag_vals.numpy(), offsets=starts),
        out=out_c,
    )
    np.testing.assert_allclose(out_c, [13.0, 20.0, 37.0])


def test_dim_comparisons_and_layout_helpers_never_trigger_symbolic_bool_error() -> None:
    # ArrSpec and ArrType equality with Dim extents returns bool (no SymbolicBoolError)
    spec_a = Arr[Fin[n], Real]
    spec_b = Arr[Fin[m], Real]
    assert (spec_a == spec_b) is False
    assert (spec_a == Arr[Fin[Var("n")], Real]) is True
    assert (
        spmv_direct_ragged.arg_types["x"] == spmv_wrapped_ragged_family.arg_types["x"]
    )
    assert (
        spmv_direct_ragged.arg_types["x"] != spmv_direct_ragged.arg_types["y"]
    )

    # idx layout helpers must not use bare `== 1` / `== 0` / `!= 1` on Dim
    strides = strides_of((Fin[n], Fin[m]))
    assert structurally_equal(strides, (Var("m"), 1))
    i, j = dims("i j")
    flat = linearize((i, j), (Fin[n], Fin[m]))
    assert structurally_equal(flat, i * m + j)
    coords = delinearize(flat, (Fin[n], Fin[m]))
    assert len(coords) == 2

    # Misusing Dim as an element dtype or parameter sort is refused cleanly
    @kernel
    def bad_elem_dtype(x: Arr[Fin[n], m]) -> None:
        for i in x.dom:
            x[i] = 0

    with pytest.raises(TypeError, match=r"uses Dim\('m'\) as an element sort"):
        _ = bad_elem_dtype.term

    @kernel
    def bad_ragged_as_dtype(x: Arr[Fin[n], pairs]) -> None:
        for i in x.dom:
            x[i] = 0

    with pytest.raises(TraceError, match="as an element sort"):
        _ = bad_ragged_as_dtype.term


def test_local_dims_and_ragged_under_postponed_annotations() -> None:
    rows, cols = dims("rows cols")
    local_pairs = Ragged("local_pairs")
    local_fam = RaggedFamily("local_fam")
    U = DType("U", default=Real, kind="inexact")

    @kernel
    def local_spmv(
        col: Arr[Fin[rows], local_pairs, Fin[cols]],
        val: Arr[Fin[rows], Ragged[local_fam], U],
        x: Arr[Fin[cols], U],
        y: Arr[Fin[rows], U],
    ) -> None:
        for r in y.dom:
            y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])

    # Both local_pairs and local_fam resolve to distinct ragged axes, not dense sizes
    assert local_spmv.arg_types["col"].ragged == (False, True)
    assert local_spmv.arg_types["val"].ragged == (False, True)
    assert local_spmv.arg_types["col"].axes[1].name == "local_pairs"
    assert local_spmv.arg_types["val"].axes[1].name == "local_fam"
    assert local_spmv.type_params == (U,)

    spec_f32 = local_spmv.specialize(U=np.float32)
    assert spec_f32.arg_types["x"].dtype is np.float32
    assert spec_f32.arg_types["col"].ragged == (False, True)


def test_eager_annotations_module_and_local_dims_and_ragged() -> None:
    source = """
n, m = dims("n m")
pairs = Ragged("pairs")
fam = RaggedFamily("fam")
T = DType("T", default=Real, kind="inexact")

@kernel
def eager_spmv(
    col: Arr[Fin[n], pairs, Fin[m]],
    val: Arr[Fin[n], Ragged[pairs], T],
    x: Arr[Fin[m], T],
    y: Arr[Fin[n], T],
) -> None:
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])

@kernel
def eager_diff_and_scratch(
    prefix: Arr[Fin[n + 1], T],
    out: Arr[Fin[n], T],
    tmp: Scratch[Fin[n], T],
) -> None:
    for i in tmp.dom:
        tmp[i] = prefix[i + 1] - prefix[i]
    for i in out.dom:
        out[i] = tmp[i]

@kernel
def eager_distinct(
    idx: Arr[Fin[n], Distinct[Fin[m]]],
    src: Arr[Fin[n], T],
    dst: Arr[Fin[m], T],
) -> None:
    for i in src.dom:
        dst[idx[i]] = src[i]

def make_local_eager():
    k, p = dims("k p")
    lf = RaggedFamily("lf")
    @kernel
    def local_eager(
        col: Arr[Fin[k], lf, Fin[p]],
        val: Arr[Fin[k], lf, Real],
        x: Arr[Fin[p], Real],
        y: Arr[Fin[k], Real],
    ) -> None:
        for r in y.dom:
            y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])
    return local_eager
"""
    ns: dict = {
        "Arr": Arr,
        "DType": DType,
        "Distinct": Distinct,
        "Fin": Fin,
        "Ragged": Ragged,
        "RaggedFamily": RaggedFamily,
        "Real": Real,
        "Scratch": Scratch,
        "dims": dims,
        "kernel": kernel,
        "reduce_sum": reduce_sum,
    }
    exec(compile(source, "<eager_typed_dims_ragged>", "exec", dont_inherit=True), ns)

    eager_spmv = ns["eager_spmv"]
    assert not isinstance(eager_spmv.fn.__annotations__["col"], str)
    assert all(f.status is not Status.REFUTED for f in facts_for(eager_spmv.term))

    starts = np.array([0, 2, 2, 5], dtype=np.int64)
    col_vals = np.array([0, 2, 1, 2, 3], dtype=np.int32)
    val_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    y_nat = np.zeros(3, dtype=np.float64)
    eager_spmv(
        Arr.ragged(offsets=starts, values=col_vals),
        Arr.ragged(offsets=starts, values=val_vals),
        x,
        y_nat,
    )
    np.testing.assert_allclose(y_nat, [70.0, 0.0, 380.0])

    y_c = np.zeros(3, dtype=np.float64)
    Schedule(eager_spmv.specialize(T=np.float64), target="c").compiled()(
        col=Rows(col_vals, offsets=starts),
        val=Rows(val_vals, offsets=starts),
        x=x,
        y=y_c,
    )
    np.testing.assert_allclose(y_c, [70.0, 0.0, 380.0])

    # Eager Fin[n + 1] + Scratch[Fin[n], T]
    eager_diff = ns["eager_diff_and_scratch"]
    assert all(f.status is not Status.REFUTED for f in facts_for(eager_diff.term))
    pref = np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float64)
    out = np.zeros(3, dtype=np.float64)
    eager_diff(pref, out)
    np.testing.assert_allclose(out, [3.0, 5.0, 7.0])

    # Eager Distinct[Fin[m]]
    eager_dist = ns["eager_distinct"]
    assert all(f.status is not Status.REFUTED for f in facts_for(eager_dist.term))
    dst = np.zeros(4, dtype=np.float64)
    eager_dist(np.array([3, 1, 0], dtype=np.int32), np.array([5.0, 6.0, 7.0]), dst)
    np.testing.assert_allclose(dst, [7.0, 6.0, 0.0, 5.0])

    # Local eager Dim + RaggedFamily
    local_eager = ns["make_local_eager"]()
    assert not isinstance(local_eager.fn.__annotations__["col"], str)
    assert all(f.status is not Status.REFUTED for f in facts_for(local_eager.term))
    y_loc = np.zeros(3, dtype=np.float64)
    Schedule(local_eager, target="c").compiled()(
        col=Rows(col_vals, offsets=starts),
        val=Rows(val_vals, offsets=starts),
        x=x,
        y=y_loc,
    )
    np.testing.assert_allclose(y_loc, [70.0, 0.0, 380.0])


def test_native_and_c_execution_for_all_typed_forms() -> None:
    for kern in (
        spmv_direct_ragged,
        spmv_wrapped_ragged_family,
        diff_n_plus_1,
        scatter_distinct,
        scratch_scale_and_add,
        explicit_offsets_row_sum,
    ):
        term_facts = facts_for(kern.term)
        assert all(f.status is not Status.REFUTED for f in term_facts), kern.qualname
        sched = Schedule(kern, target="c")
        assert sched.buildable == (True, ""), kern.qualname
        assert all(f.status is not Status.REFUTED for f in sched.facts())

    starts64 = np.array([0, 2, 2, 5], dtype=np.int64)
    col_vals = np.array([0, 2, 1, 2, 3], dtype=np.int32)
    val_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    col_rag = Arr.ragged(offsets=starts64, values=col_vals)
    val_rag = Arr.ragged(offsets=starts64, values=val_vals)

    # Native + C for direct Ragged("pairs") and wrapped Ragged[RaggedFamily("fam")]
    for spmv_kern in (spmv_direct_ragged, spmv_wrapped_ragged_family):
        y_nat = np.zeros(3, dtype=np.float64)
        spmv_kern(col_rag, val_rag, x, y_nat)
        np.testing.assert_allclose(y_nat, [70.0, 0.0, 380.0])

        call_c = Schedule(spmv_kern.specialize(T=np.float64), target="c").compiled()
        for off_dtype in (np.int32, np.int64):
            starts = starts64.astype(off_dtype)
            y_c = np.zeros(3, dtype=np.float64)
            call_c(
                col=Rows(col_vals, offsets=starts),
                val=Rows(val_vals, offsets=starts),
                x=x,
                y=y_c,
            )
            np.testing.assert_allclose(y_c, [70.0, 0.0, 380.0])

    # Const[bool] + complex128 specialization on spmv_direct_ragged
    y_acc = np.array([1.0, 2.0, 3.0], dtype=np.complex128)
    call_acc = Schedule(
        spmv_direct_ragged.specialize(T=np.complex128, accumulate=True), target="c"
    ).compiled()
    call_acc(
        col=Rows(col_vals, offsets=starts64),
        val=Rows(val_vals.astype(np.complex128), offsets=starts64),
        x=x.astype(np.complex128),
        y=y_acc,
    )
    np.testing.assert_allclose(y_acc, [71.0, 2.0, 383.0])

    # Fin[n + 1] arithmetic
    pref = np.array([2.0, 5.0, 11.0, 20.0], dtype=np.float64)
    out_diff_nat = np.zeros(3, dtype=np.float64)
    diff_n_plus_1(pref, out_diff_nat)
    np.testing.assert_allclose(out_diff_nat, [3.0, 6.0, 9.0])
    out_diff_c = np.zeros(3, dtype=np.float64)
    Schedule(diff_n_plus_1.specialize(T=np.float64), target="c").compiled()(
        prefix=pref, out=out_diff_c
    )
    np.testing.assert_allclose(out_diff_c, [3.0, 6.0, 9.0])

    # Distinct[Fin[m]] scatter
    idx = np.array([2, 0, 3], dtype=np.int32)
    src = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    dst_nat = np.zeros(4, dtype=np.float64)
    scatter_distinct(idx, src, dst_nat)
    np.testing.assert_allclose(dst_nat, [20.0, 0.0, 10.0, 30.0])
    dst_c = np.zeros(4, dtype=np.float64)
    Schedule(scatter_distinct.specialize(T=np.float64), target="c").compiled()(
        idx=idx, src=src, dst=dst_c
    )
    np.testing.assert_allclose(dst_c, [20.0, 0.0, 10.0, 30.0])

    # Scratch[Fin[n], T]
    y_scr_nat = np.zeros(4, dtype=np.float64)
    scratch_scale_and_add(x, y_scr_nat)
    np.testing.assert_allclose(y_scr_nat, 2.0 * x + 1.0)
    y_scr_c = np.zeros(4, dtype=np.float64)
    Schedule(scratch_scale_and_add.specialize(T=np.float64), target="c").compiled()(
        x=x, y=y_scr_c
    )
    np.testing.assert_allclose(y_scr_c, 2.0 * x + 1.0)

    # Explicit offsets Ragged[row_starts]
    y_exp_nat = np.zeros(3, dtype=np.float64)
    explicit_offsets_row_sum(starts64, val_rag, y_exp_nat)
    np.testing.assert_allclose(y_exp_nat, [3.0, 0.0, 12.0])
    y_exp_c = np.zeros(3, dtype=np.float64)
    Schedule(explicit_offsets_row_sum, target="c").compiled()(
        row_starts=starts64, val=Rows(val_vals, offsets=starts64), out=y_exp_c
    )
    np.testing.assert_allclose(y_exp_c, [3.0, 0.0, 12.0])


def test_backward_compatibility_bare_fin_and_string_ragged() -> None:
    source = """
from __future__ import annotations

@kernel
def legacy_spmv(
    col: Arr[Fin[n], Ragged["pairs"], Fin[m]],
    val: Arr[Fin[n], Ragged["pairs"], T],
    x: Arr[Fin[m], T],
    y: Arr[Fin[n], T],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])

@kernel
def legacy_explicit(
    starts: Arr[Fin[n + 1], Nat],
    val: Arr[Fin[n], Ragged[starts], Real],
    out: Arr[Fin[n], Real],
):
    for r in out.dom:
        out[r] = reduce_sum(val[r, j] for j in val.dom[r])
"""
    ns: dict = {
        "Arr": Arr,
        "Fin": Fin,
        "Nat": Nat,
        "Ragged": Ragged,
        "Real": Real,
        "T": T,
        "kernel": kernel,
        "reduce_sum": reduce_sum,
    }
    exec(compile(source, "<legacy_compat>", "exec", dont_inherit=True), ns)

    legacy_spmv = ns["legacy_spmv"]
    legacy_explicit = ns["legacy_explicit"]

    # Typed Dim + Ragged("pairs") produces identical parameter ArrTypes to legacy form
    for pname in ("col", "val", "x", "y"):
        assert spmv_direct_ragged.arg_types[pname] == legacy_spmv.arg_types[pname]
    assert spmv_direct_ragged.term.sizes == legacy_spmv.term.sizes

    assert explicit_ragged_offsets(legacy_explicit.annotations) == (
        ("ragged_starts", "starts"),
    )
    starts = np.array([0, 2, 2, 5], dtype=np.int64)
    val_rag = Arr.ragged(offsets=starts, values=[1.0, 2.0, 3.0, 4.0, 5.0])
    out = np.zeros(3, dtype=np.float64)
    legacy_explicit(starts, val_rag, out)
    np.testing.assert_allclose(out, [3.0, 0.0, 12.0])


def test_typed_dims_and_ragged_opencl_pocl() -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)

    col_h = np.array([0, 2, 1, 2, 3], dtype=np.int32)
    val_h = np.array([1.0 + 1j, 2.0, 3.0 - 1j, 4.0, 5.0 + 2j], dtype=np.complex128)
    x_h = np.array([10.0, 20.0 + 1j, 30.0, 40.0 - 2j], dtype=np.complex128)
    expected = np.array(
        [
            val_h[0] * x_h[0] + val_h[1] * x_h[2],
            0.0 + 0.0j,
            val_h[2] * x_h[1] + val_h[3] * x_h[2] + val_h[4] * x_h[3],
        ],
        dtype=np.complex128,
    )

    col_d = cla.to_device(q, col_h)
    val_d = cla.to_device(q, val_h)
    x_d = cla.to_device(q, x_h)

    for spmv_kern in (spmv_direct_ragged, spmv_wrapped_ragged_family):
        sched = Schedule(spmv_kern, target="opencl").on_groups(spmv_kern.r)
        assert all(f.status is not Status.REFUTED for f in sched.facts())
        call = sched.compiled(ctx)
        for off_dtype in (np.int32, np.int64):
            starts_d = cla.to_device(q, np.array([0, 2, 2, 5], dtype=off_dtype))
            y_d = cla.zeros(q, 3, np.complex128)
            call(
                col=Rows(col_d, offsets=starts_d),
                val=Rows(val_d, offsets=starts_d),
                x=x_d,
                y=y_d,
            )
            np.testing.assert_allclose(y_d.get(), expected, rtol=1e-12)

    # Fin[n + 1] + Distinct[Fin[m]] on OpenCL PoCL
    sched_diff = Schedule(diff_n_plus_1, target="opencl").on_groups(diff_n_plus_1.i)
    call_diff = sched_diff.compiled(q)
    pref_d = cla.to_device(q, np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float64))
    out_d = cla.zeros(q, 3, np.float64)
    call_diff(prefix=pref_d, out=out_d)
    np.testing.assert_allclose(out_d.get(), [3.0, 5.0, 7.0], rtol=1e-12)
