# SPDX-License-Identifier: MIT
# ruff: noqa: F821, UP045
"""Unit, soundness, and multi-backend differential tests for:

1. Ergonomic dimension-generic authoring (``MultiFin``, ``unroll_dim``,
   ``unroll_sum``, ``unroll_prod``, ``unroll_reduce``, ``unroll_axes``,
   ``stencil_offsets``, ``axis_offset``, ``nd_shift``, ``nd_in_bounds``,
   ``nd_is_interior``) — writing ONE ``@kernel`` for 1D/2D/3D/4D.
2. Nullable array parameters (``Optional[Arr[...]]`` / ``Arr[...] | None``)
   with compile-time dead-branch elimination, strict unguarded-access rejection,
   ``0 REFUTED`` ISL facts, ``verify_readback="strict"``, LIR support, and
   ``PolymorphicCompiled`` auto-dispatch.
3. Polymorphic ``StageBundle.for_params(...)`` auto-keyed lazy LRU caching
   shared canonically with ``StageBundle.for_target(...)``.
"""

from __future__ import annotations

import gc
import subprocess
import sys
import warnings
import weakref
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import pytest
from lanky.ledger import Status

import loopty
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Nat,
    PerformanceWarning,
    Real,
    Schedule,
    StageBundle,
    StageSpec,
    TraceError,
    decided_facts,
    dims,
    emit_code,
    emit_wasm_c,
    kernel,
    lint_numerics,
)
from loopty.ir.dim_generic import (
    DERIVE_METHODS,
    MultiFin,
    axis_offset,
    nd_in_bounds,
    nd_is_interior,
    nd_shift,
    stencil_offsets,
    unroll_axes,
    unroll_dim,
    unroll_prod,
    unroll_reduce,
    unroll_sum,
)
from loopty.ir.lir import emit_c
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.testing import check_backends_agree


def _assert_zero_refuted(obj) -> None:
    if hasattr(obj, "facts"):
        facts = obj.facts()
        refuted = [f for f in facts if f.status is Status.REFUTED]
        assert not refuted, f"Refuted facts: {refuted}"
        return
    term = obj.term if hasattr(obj, "term") else obj
    checked = decided_facts(term)
    refuted = [f for f in checked if f.status is Status.REFUTED]
    assert not refuted, f"Refuted ISL facts: {refuted}"


# ---------------------------------------------------------------------------
# 1. Lazy import boundary & unit tests for dim_generic helpers
# ---------------------------------------------------------------------------


def test_dim_iter_preserves_zero_heavy_import_boundary() -> None:
    """Importing ``dim_generic`` / ``_dim_iter`` loads zero heavy dependencies."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe = f"""import sys
sys.path.insert(0, {src_dir!r})
import loopty.ir.dim_generic
import loopty.ir._dim_iter
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky', 'pymbolic')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
    for key in (
        "multi_fin",
        "stencil_offsets",
        "unroll_dim",
        "unroll_sum",
        "unroll_prod",
        "unroll_reduce",
        "unroll_axes",
        "axis_offset",
        "nd_shift",
        "nd_in_bounds",
        "nd_is_interior",
    ):
        assert key in DERIVE_METHODS


def test_multifin_and_unroll_helpers_unit() -> None:
    """Unit tests for ``MultiFin``, ``stencil_offsets``, ``unroll_*``, ``nd_*``."""
    mf = MultiFin(3, (2, 3, 4))
    assert mf.dim == 3
    assert mf.extents == (2, 3, 4)
    assert mf.strides == (12, 4, 1)
    assert mf.total_size == 24
    assert len(mf) == 24
    assert mf.as_dim_spec().total_size == 24
    assert mf == MultiFin(3, (2, 3, 4))
    assert hash(mf) == hash(MultiFin(3, (2, 3, 4)))

    cube = MultiFin.hypercube(2, 3)
    assert list(cube) == [(i, j) for i in range(3) for j in range(3)]
    assert list(MultiFin.unrolled(2, 2)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert MultiFin.orthants(2) == ((0, 0), (0, 1), (1, 0), (1, 1))
    assert MultiFin.orthants(2, signs=True) == ((-1, -1), (-1, 1), (1, -1), (1, 1))
    assert len(MultiFin.total_degree(3, 2)) == 10

    # Stencil counts: 1D/2D/3D star (3/5/7) and box (3/9/27)
    for d in (1, 2, 3):
        star = stencil_offsets(d, radius=1, kind="star", include_center=True)
        assert len(star) == 2 * d + 1
        assert star[0] == (0,) * d
        star_no_c = MultiFin.stencil(d, radius=1, kind="star", include_center=False)
        assert len(star_no_c) == 2 * d
        box = stencil_offsets(d, radius=1, kind="box", include_center=True)
        assert len(box) == 3**d
        box_no_c = stencil_offsets(d, radius=1, kind="box", include_center=False)
        assert len(box_no_c) == 3**d - 1

    # Dtype preservation (float32 stays float32, no spurious 0.0 float64 promotion)
    vals32 = [np.float32(1.5), np.float32(2.5), np.float32(3.5)]
    s32 = unroll_sum(3, lambda a: vals32[a])
    p32 = unroll_prod(3, lambda a: vals32[a])
    m32 = unroll_reduce(3, max, lambda a: vals32[a])
    assert type(s32) is np.float32 and float(s32) == pytest.approx(7.5)
    assert type(p32) is np.float32 and float(p32) == pytest.approx(13.125)
    assert type(m32) is np.float32 and float(m32) == pytest.approx(3.5)
    assert unroll_axes(3, lambda a: a + 1) == (1, 2, 3)
    assert list(unroll_dim(3)) == [0, 1, 2]
    assert nd_shift((4, 5, 6), axis_offset(3, 1, -2)) == (4, 3, 6)
    assert nd_in_bounds((1, 2), (4, 4), low=1, margin=1) is True
    assert nd_in_bounds((0, 2), (4, 4), low=1, margin=1) is False
    assert nd_is_interior((2, 2), (4, 4), margin=1) is True
    assert nd_is_interior((3, 2), (4, 4), margin=1) is False

    # Validation errors
    with pytest.raises(ValueError, match="dim"):
        MultiFin(0, 4)
    with pytest.raises(ValueError, match="extents"):
        MultiFin(2, (3, 4, 5))
    with pytest.raises(ValueError, match="non-negative"):
        MultiFin(2, -1)
    with pytest.raises(ValueError, match="kind"):
        stencil_offsets(2, kind="diamond")
    (n,) = dims("n")
    with pytest.raises(TypeError, match="concrete"):
        MultiFin.unrolled(2, n)


# ---------------------------------------------------------------------------
# 2. Single dim-generic @kernel for 1D / 2D / 3D stencils, batches & reductions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_single_dim_generic_laplacian_kernel_1d_2d_3d(
    dim: int, dtype: type[np.floating]
) -> None:
    """ONE ``@kernel`` handles 1D/2D/3D Laplacians with 0 REFUTED & backend parity."""
    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def nd_laplacian(
        u: Arr[MultiFin(dim, n), T],
        out: Arr[MultiFin(dim, n), T],
        dim: Const[int] = 2,
    ):
        for idx in MultiFin.loop(dim, u.shape):
            if nd_is_interior(idx, u.shape, margin=1):
                out[idx] = (
                    unroll_sum(
                        dim,
                        lambda a: u[nd_shift(idx, axis_offset(dim, a, -1))]
                        + u[nd_shift(idx, axis_offset(dim, a, 1))],
                    )
                    - (2.0 * dim) * u[idx]
                )
            else:
                out[idx] = 0.0

    spec = nd_laplacian.specialize(T=dtype, dim=dim)
    _assert_zero_refuted(spec)
    sched = Schedule(spec, target="c")
    assert not lint_numerics(sched).findings

    fn_strict = sched.compile("c", verify_readback="strict")
    fn_c = sched.compile_c()

    rng = np.random.default_rng(100 + dim)
    tol = 1e-5 if dtype is np.float32 else 1e-13

    # Edge cases: empty (0), tiny (1, 2 -> all boundary), odd interior (5)
    for size in (0, 1, 2, 5):
        u = rng.standard_normal((size,) * dim).astype(dtype)
        o_ref = np.full_like(u, np.nan)
        o_s = np.full_like(u, np.nan)
        o_c = np.full_like(u, np.nan)
        spec(u, o_ref)
        fn_strict(u, o_s)
        fn_c(u, o_c)
        np.testing.assert_allclose(o_s, o_ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(o_c, o_ref, rtol=tol, atol=tol)

    # Cross-backend agreement & clean CUDA/WASM codegen on fp64
    if dtype is np.float64:
        u5 = rng.standard_normal((5,) * dim).astype(dtype)
        o5 = np.full_like(u5, np.nan)
        check_backends_agree(
            sched,
            {"u": u5, "out": o5},
            backends=("python", "loopy", "lir"),
            rtol=1e-13,
            atol=1e-13,
        )
        c_src = emit_code(sched)
        assert (f"idx_{dim - 1}" in c_src) or ("idx" in c_src)
        wasm_c = emit_wasm_c(spec)
        assert "nd_laplacian" in wasm_c
        cuda_src = emit_code(Schedule(spec, target="cuda:sm_80"))
        assert "__global__" in cuda_src


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_dim_generic_batched_multifin_and_unrolled_box_stencil(dim: int) -> None:
    """``Arr[Fin[batch], MultiFin(dim, q), T]`` + ``MultiFin.unrolled`` + ``box``."""
    batch, q = dims("batch q")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def batched_scale(
        x: Arr[Fin[batch], MultiFin(dim, q), T],
        y: Arr[Fin[batch], MultiFin(dim, q), T],
        dim: Const[int] = 2,
    ):
        for b in x.dom:
            for idx in MultiFin.loop(dim, x.shape[1:]):
                y[(b, *idx)] = 3.0 * x[(b, *idx)] - 1.0

    spec = batched_scale.specialize(T=np.float64, dim=dim)
    _assert_zero_refuted(spec)
    fn = Schedule(spec, target="c").compile("c", verify_readback="strict")
    rng = np.random.default_rng(200 + dim)
    for b_sz in (0, 3):
        x = rng.standard_normal((b_sz, *([4] * dim)))
        y_ref = np.full_like(x, np.nan)
        y_c = np.full_like(x, np.nan)
        spec(x, y_ref)
        fn(x, y_c)
        np.testing.assert_allclose(y_c, y_ref, rtol=1e-13, atol=1e-13)

    # Box stencil smoothing using stencil_offsets(dim, radius=1, kind="box")
    # with zero PerformanceWarning on unrolled tiny stencil taps.
    (n,) = dims("n")

    @kernel
    def box_smooth(
        u: Arr[MultiFin(dim, n), Real],
        out: Arr[MultiFin(dim, n), Real],
        dim: Const[int] = 2,
    ):
        offs = stencil_offsets(dim, radius=1, kind="box", include_center=True)
        inv_cnt = 1.0 / len(offs)
        for idx in MultiFin.of(u):
            if nd_is_interior(idx, u.shape, margin=1):
                out[idx] = inv_cnt * unroll_sum(
                    len(offs), lambda k: u[nd_shift(idx, offs[k])]
                )
            else:
                out[idx] = u[idx]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerformanceWarning)
        bs = box_smooth.specialize(dim=dim)
        _assert_zero_refuted(bs)
    assert not [w for w in caught if issubclass(w.category, PerformanceWarning)]
    bfn = Schedule(bs, target="c").compile("c", verify_readback="strict")
    u = rng.standard_normal((4,) * dim)
    o_ref = np.full_like(u, np.nan)
    o_c = np.full_like(u, np.nan)
    bs(u, o_ref)
    bfn(u, o_c)
    np.testing.assert_allclose(o_c, o_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_dim_generic_pairwise_distance_and_unroll_prod(dim: int) -> None:
    """Pairwise squared distance and tensor-product weights via ``unroll_sum/prod``."""
    m, n = dims("m n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def pairwise_sqdist_weighted(
        tgt: Arr[Fin[m], Fin[dim], T],
        src: Arr[Fin[n], Fin[dim], T],
        out: Arr[Fin[m], Fin[n], T],
        dim: Const[int] = 3,
    ):
        for i, j in out.dom:
            r2 = unroll_sum(
                dim, lambda a: (tgt[i, a] - src[j, a]) * (tgt[i, a] - src[j, a])
            )
            w = unroll_prod(dim, lambda a: 1.0 + 0.1 * tgt[i, a])
            out[i, j] = r2 * w

    spec = pairwise_sqdist_weighted.specialize(T=np.float64, dim=dim)
    _assert_zero_refuted(spec)
    sched = Schedule(spec, target="c")
    fn = sched.compile("c", verify_readback="strict")

    rng = np.random.default_rng(300 + dim)
    for m_sz, n_sz in ((0, 5), (5, 0), (7, 11)):
        tgt = rng.standard_normal((m_sz, dim))
        src = rng.standard_normal((n_sz, dim))
        out_ref = np.full((m_sz, n_sz), np.nan)
        out_c = np.full((m_sz, n_sz), np.nan)
        spec(tgt, src, out_ref)
        fn(tgt, src, out_c)
        np.testing.assert_allclose(out_c, out_ref, rtol=1e-13, atol=1e-13)


def test_multifin_loop_inside_reduction_rejected_cleanly() -> None:
    """Using ``MultiFin.loop`` as a single reduction binder raises ``TraceError``."""
    (n,) = dims("n")

    @kernel
    def bad_red(x: Arr[Fin[n], Fin[n], Real], out: Arr[Fin[1], Real]):
        out[0] = loopty.reduce_sum(x[idx] for idx in MultiFin.loop(2, n))

    with pytest.raises(TraceError, match="MultiFin.loop"):
        _ = bad_red.term


# ---------------------------------------------------------------------------
# 3. Nullable Array Parameters: Optional[Arr[...]] and Arr[...] | None
# ---------------------------------------------------------------------------


def test_optional_arr_both_spellings_polyhedral_and_differential() -> None:
    """``Optional[Arr[...]]``, ``Arr[...] | None``, and ``None | Arr[...]``."""
    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def scale_opt_typing(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        w: Optional[Arr[Fin[n], T]] = None,
    ):
        for i in y.dom:
            if w is not None:
                y[i] = x[i] * w[i]
            else:
                y[i] = x[i] * 2.0

    @kernel
    def scale_opt_pipe(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        w: Arr[Fin[n], T] | None = None,
    ):
        for i in y.dom:
            if w is not None:
                y[i] = x[i] * w[i]
            else:
                y[i] = x[i] * 2.0

    @kernel
    def scale_opt_rpipe(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        w: None | Arr[Fin[n], T] = None,
    ):
        for i in y.dom:
            if w is not None:
                y[i] = x[i] * w[i]
            else:
                y[i] = x[i] * 2.0

    @kernel
    def scale_opt_annotated(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        w: Optional[Annotated[Arr, Fin[n], T]] = None,
    ):
        for i in y.dom:
            if w is not None:
                y[i] = x[i] * w[i]
            else:
                y[i] = x[i] * 2.0

    for knl in (
        scale_opt_typing,
        scale_opt_pipe,
        scale_opt_rpipe,
        scale_opt_annotated,
    ):
        assert "w" in knl.optional_array_params

        for dt in (np.float64, np.float32):
            tol = 1e-6 if dt is np.float32 else 1e-13
            for sz in (0, 1, 17):
                x = np.linspace(-2.0, 3.0, sz, dtype=dt)
                w = np.linspace(0.5, 1.5, sz, dtype=dt)

                # Native calls (omitted, w=None, positional None, w=arr, positional arr)
                for call_args, call_kw, expected in (
                    ((x,), {}, 2.0 * x),
                    ((x,), {"w": None}, 2.0 * x),
                    ((x, None), {}, 2.0 * x),
                    ((x,), {"w": w}, x * w),
                    ((x, w), {}, x * w),
                ):
                    y_nat = np.full_like(x, np.nan)
                    if len(call_args) == 1:
                        knl(call_args[0], y_nat, **call_kw)
                    else:
                        knl(call_args[0], y_nat, call_args[1])
                    np.testing.assert_allclose(y_nat, expected, rtol=tol, atol=tol)

        # Absent specialization: w=None (and w=False hits exact same cached Kernel!)
        k_none = knl.specialize(T=np.float64, w=None)
        assert k_none is knl.specialize(T=np.float64, w=False)
        assert "w" not in k_none.term.param_names
        _assert_zero_refuted(k_none)
        s_none = Schedule(k_none, target="c")
        assert not lint_numerics(s_none).findings

        # Zero unused pointer in generated C99
        c_none = emit_code(s_none)
        assert "double const *__restrict__ w" not in c_none

        x17 = np.linspace(-2.0, 3.0, 17, dtype=np.float64)
        w17 = np.linspace(0.5, 1.5, 17, dtype=np.float64)

        for compiled_none in (
            s_none.compile("c", verify_readback="strict"),
            s_none.compile_c(),
            s_none.compiled(),
        ):
            y1 = np.full_like(x17, np.nan)
            compiled_none(x17, y1)
            np.testing.assert_allclose(y1, 2.0 * x17, rtol=1e-13, atol=1e-13)
            y2 = np.full_like(x17, np.nan)
            compiled_none(x17, y2, w=None)
            np.testing.assert_allclose(y2, 2.0 * x17, rtol=1e-13, atol=1e-13)
            # Passing a real array when compiled with w=None MUST fail closed!
            with pytest.raises((TypeError, ValueError)):
                compiled_none(x17, np.empty_like(x17), w=w17)

        # Present specialization: w=True
        k_pres = knl.specialize(T=np.float64, w=True)
        assert "w" in k_pres.term.param_names
        assert k_pres.__name__ != k_none.__name__
        _assert_zero_refuted(k_pres)
        s_pres = Schedule(k_pres, target="c")
        check_backends_agree(
            s_pres,
            {"x": x17, "y": np.full_like(x17, np.nan), "w": w17},
            backends=("python", "loopy", "lir"),
            rtol=1e-13,
            atol=1e-13,
        )
        fn_pres = s_pres.compile("c", verify_readback="strict")
        y_p = np.full_like(x17, np.nan)
        fn_pres(x17, y_p, w17)
        np.testing.assert_allclose(y_p, x17 * w17, rtol=1e-13, atol=1e-13)
        # Missing or None when compiled as present MUST fail closed!
        with pytest.raises(TypeError):
            fn_pres(x17, np.empty_like(x17))
        with pytest.raises((TypeError, ValueError)):
            fn_pres(x17, np.empty_like(x17), w=None)


def test_optional_arr_polymorphic_compiled_and_own_size_and_multi() -> None:
    """``PolymorphicCompiled``, independent size ``m``, and multiple optionals."""
    n, m = dims("n m")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def affine_opt(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        scale: Arr[Fin[n], T] | None = None,
        bias: Optional[Arr[Fin[n], T]] = None,
    ):
        for i in y.dom:
            val = x[i] * scale[i] if scale is not None else x[i]
            y[i] = val + bias[i] if bias is not None else val

    # PolymorphicCompiled auto-dispatches across all 4 presence combos & dtypes!
    poly = Schedule(affine_opt, target="c").compiled()
    x = np.linspace(1.0, 5.0, 13, dtype=np.float64)
    sc = np.linspace(0.5, 2.0, 13, dtype=np.float64)
    bi = np.linspace(-1.0, 1.0, 13, dtype=np.float64)

    for s_arg, b_arg, exp in (
        (None, None, x),
        (sc, None, x * sc),
        (None, bi, x + bi),
        (sc, bi, x * sc + bi),
    ):
        y = np.full_like(x, np.nan)
        poly(x=x, y=y, scale=s_arg, bias=b_arg)
        np.testing.assert_allclose(y, exp, rtol=1e-13, atol=1e-13)

    # All 4 specializations produce distinct symbols and 0 REFUTED
    names = set()
    for sp in (False, True):
        for bp in (False, True):
            k = affine_opt.specialize(T=np.float64, scale=sp, bias=bp)
            _assert_zero_refuted(k)
            names.add(k.__name__)
    assert len(names) == 4

    # Optional array with its own size symbol `m` drops `m` completely when None!
    @kernel
    def with_aux(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        aux: Arr[Fin[m], Real] | None = None,
    ):
        for i in y.dom:
            if aux is not None:
                y[i] = x[i] + aux[0]
            else:
                y[i] = x[i]

    k0 = with_aux.specialize(aux=None)
    assert "m" not in k0.term.sizes
    assert "aux" not in k0.term.param_names
    _assert_zero_refuted(k0)
    fn0 = Schedule(k0, target="c").compile("c", verify_readback="strict")
    y0 = np.full_like(x, np.nan)
    fn0(x, y0)
    np.testing.assert_allclose(y0, x)

    k1 = with_aux.specialize(aux=True)
    assert "m" in k1.term.sizes
    s1 = Schedule(k1, target="c").assume(k1.m >= 1)
    _assert_zero_refuted(s1)
    fn1 = s1.compile("c", verify_readback="strict")
    y1 = np.full_like(x, np.nan)
    fn1(x, y1, np.array([7.5]))
    np.testing.assert_allclose(y1, x + 7.5)


def test_optional_arr_soundness_rejects_unguarded_access_and_bad_specs() -> None:
    """Unguarded access to an absent optional array fails at trace/compile time."""
    (n,) = dims("n")

    @kernel
    def unguarded(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        w: Arr[Fin[n], Real] | None = None,
    ):
        for i in y.dom:
            y[i] = x[i] * w[i]

    with pytest.raises(TraceError):
        _ = unguarded.specialize(w=None).term
    with pytest.raises(TraceError):
        Schedule(unguarded, target="c")

    # Optional array without default requires explicit specialization before Schedule
    @kernel
    def no_default(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        w: Arr[Fin[n], Real] | None,
    ):
        for i in y.dom:
            y[i] = x[i] * w[i] if w is not None else x[i]

    with pytest.raises(TraceError, match="specialize"):
        Schedule(no_default, target="c")

    # Bad specialize value rejected cleanly
    with pytest.raises(TypeError, match="Optional"):
        no_default.specialize(w="invalid")

    # Non-None default rejected cleanly
    @kernel
    def bad_default(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        w: Arr[Fin[n], Real] | None = 123,  # type: ignore[assignment]
    ):
        for i in y.dom:
            y[i] = x[i]

    with pytest.raises(TypeError, match="default must be None"):
        _ = bad_default.optional_array_params


def test_optional_arr_nested_subkernel_and_non_polyhedral_lir() -> None:
    """Optional arrays work in nested sub-``@kernel`` inlining & non-polyhedral LIR."""
    (n,) = dims("n")

    @kernel
    def leaf_scale(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        w: Arr[Fin[n], Real] | None = None,
    ):
        for i in y.dom:
            y[i] = x[i] * w[i] if w is not None else x[i] + 1.0

    @kernel
    def caller_without_w(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        leaf_scale(x, y, None)

    @kernel
    def caller_with_w(
        x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], w: Arr[Fin[n], Real]
    ):
        leaf_scale(x, y, w)

    _assert_zero_refuted(caller_without_w)
    _assert_zero_refuted(caller_with_w)
    fn_no = Schedule(caller_without_w, target="c").compile(
        "c", verify_readback="strict"
    )
    fn_yes = Schedule(caller_with_w, target="c").compile("c", verify_readback="strict")
    x = np.linspace(1.0, 5.0, 11)
    w = np.linspace(2.0, 3.0, 11)
    y_no, y_yes = np.full_like(x, np.nan), np.full_like(x, np.nan)
    fn_no(x, y_no)
    fn_yes(x, y_yes, w)
    np.testing.assert_allclose(y_no, x + 1.0)
    np.testing.assert_allclose(y_yes, x * w)

    # Non-polyhedral LIR with Optional[Arr[...]]
    @kernel(non_polyhedral=True)
    def lir_opt_sum(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        n: Nat,
        w: Optional[Arr[Fin[n], Real]] = None,
    ):
        for i in range(n):
            if x[i] < 0.0:
                y[i] = 0.0
                continue
            if w is not None:
                y[i] = x[i] * w[i]
            else:
                y[i] = x[i] * 3.0

    k_lir_none = lir_opt_sum.specialize(w=None)
    low_none = lower_kernel_ast_to_lir(k_lir_none)
    c_lir_none = emit_c(low_none.kernel)
    assert "w[" not in c_lir_none
    fn_lir_none = Schedule(k_lir_none, target="c").compile("c")

    k_lir_pres = lir_opt_sum.specialize(w=True)
    low_pres = lower_kernel_ast_to_lir(k_lir_pres)
    c_lir_pres = emit_c(low_pres.kernel)
    assert "3.0" not in c_lir_pres
    fn_lir_pres = Schedule(k_lir_pres, target="c").compile("c")

    for xs in (
        np.array([], dtype=np.float64),
        np.array([-2.0, 0.0, 1.5, 4.0], dtype=np.float64),
    ):
        ws = np.linspace(0.5, 2.0, len(xs), dtype=np.float64)
        y0_ref, y0_c = np.full_like(xs, np.nan), np.full_like(xs, np.nan)
        y1_ref, y1_c = np.full_like(xs, np.nan), np.full_like(xs, np.nan)
        lir_opt_sum(xs, y0_ref, len(xs))
        fn_lir_none(xs, y0_c, len(xs))
        np.testing.assert_allclose(y0_c, y0_ref)

        lir_opt_sum(xs, y1_ref, len(xs), w=ws)
        fn_lir_pres(xs, y1_c, len(xs), ws)
        np.testing.assert_allclose(y1_c, y1_ref)

    # Unguarded LIR access when w=None MUST fail at lowering time!
    @kernel(non_polyhedral=True)
    def lir_bad_opt(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        n: Nat,
        w: Optional[Arr[Fin[n], Real]] = None,
    ):
        for i in range(n):
            y[i] = x[i] * w[i]

    with pytest.raises(Exception):
        lower_kernel_ast_to_lir(lir_bad_opt.specialize(w=None))


# ---------------------------------------------------------------------------
# 4. StageBundle.for_params(...) polymorphic auto-keyed lazy LRU caching
# ---------------------------------------------------------------------------


def test_stage_bundle_for_params_shared_lru_cache_and_optional_arr() -> None:
    """``StageBundle.for_params`` shares LRU cache with ``for_target``."""
    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def nd_scale_opt(
        x: Arr[MultiFin(dim, n), T],
        y: Arr[MultiFin(dim, n), T],
        w: Arr[MultiFin(dim, n), T] | None = None,
        dim: Const[int] = 2,
    ):
        for idx in MultiFin.loop(dim, x.shape):
            if w is not None:
                y[idx] = x[idx] * w[idx]
            else:
                y[idx] = x[idx] * 2.0

    bundle = StageBundle.from_specs(
        {"op": StageSpec(nd_scale_opt, schedules={"c": "cpu_fast"})},
        name="dim_opt_for_params_sb",
        max_cache_entries=3,
    )

    # Canonical cache sharing: T=fp64, dtype=fp64, {T: fp64}, and for_target all share!
    c1 = bundle.for_params(T=np.float64, dim=2, w=None)
    c2 = bundle.for_params(dtype=np.float64, dim=2, w=None)
    c3 = bundle.for_params({T: np.float64}, dim=2, w=None)
    c4 = bundle.for_target("c", dtype=np.float64, const_args={"dim": 2, "w": None})
    assert c1 is c2 is c3 is c4
    assert bundle.cache_stats()["misses"] == 1
    assert bundle.cache_stats()["hits"] == 3

    # Distinct specialization keys compile separate entries
    c_pres = bundle.for_params(T=np.float64, dim=2, w=True)
    c_3d_f32 = bundle.for_params(T=np.float32, dim=3, w=None)
    assert c_pres is not c1
    assert c_3d_f32 is not c1
    assert bundle.cache_stats()["cache_size"] == 3
    assert bundle.cache_stats()["evictions"] == 0

    # 4th entry triggers LRU eviction (max_cache_entries=3)
    c_1d = bundle.for_params(T=np.float64, dim=1, w=True)
    assert bundle.cache_stats()["cache_size"] == 3
    assert bundle.cache_stats()["evictions"] == 1

    # Verify numerical accuracy & zero array retention
    rng = np.random.default_rng(777)
    x2 = rng.standard_normal((5, 5))
    w2 = rng.standard_normal((5, 5))
    y2_0 = np.full_like(x2, np.nan)
    y2_1 = np.full_like(x2, np.nan)
    c1["op"](x2, y2_0)
    np.testing.assert_allclose(y2_0, 2.0 * x2, rtol=1e-13, atol=1e-13)
    # Passing a real array when compiled with w=None fails cleanly with TypeError
    with pytest.raises(TypeError, match="w=None"):
        c1["op"](x2, np.empty_like(x2), w=w2)
    c_pres["op"](x2, y2_1, w2)
    np.testing.assert_allclose(y2_1, x2 * w2, rtol=1e-13, atol=1e-13)

    x3 = rng.standard_normal((3, 3, 3)).astype(np.float32)
    y3 = np.full_like(x3, np.nan)
    c_3d_f32["op"](x3, y3)
    np.testing.assert_allclose(y3, np.float32(2.0) * x3, rtol=1e-6, atol=1e-6)

    x1 = rng.standard_normal(9)
    w1 = rng.standard_normal(9)
    y1 = np.full_like(x1, np.nan)
    c_1d["op"](x1, y1, w1)
    np.testing.assert_allclose(y1, x1 * w1, rtol=1e-13, atol=1e-13)

    # Zero strong references to user arrays in StageBundle cache!
    class _TrackedArray(np.ndarray):
        pass

    tracked = np.ones((5, 5), dtype=np.float64).view(_TrackedArray)
    ref = weakref.ref(tracked)
    c1["op"](tracked, np.empty_like(tracked))
    del tracked
    gc.collect()
    assert ref() is None
