# SPDX-License-Identifier: MIT
"""Universal ``weakref`` array-lifetime leak regression suite.

Verifies that ZERO strong references to user NumPy arrays are retained by ANY
compiled or interpreted Loopty wrapper after:
- direct calls (cold miss + warm layout-table / C FastPlan hit + error path),
- ``checking_once(...)`` / ``static_inputs=...`` calls on value-checked arrays,
- ``bind(...)`` + ``bound()`` + temporary override ``bound(a=tmp)`` +
  ``bound.replace(a=new)`` + dropping the bound handle,
- ``Compiled.prepare(...)`` + ``prepared.replace(...)`` + dropping ``prepared``.

Covers every execution wrapper across Loopty:
1. ``Schedule(k).compile("c")`` (``CachedLoopyCKernel`` & ``CachedLIRCKernel``)
2. ``Schedule(k).compiled()`` (``Compiled`` + ``Prepared``)
3. ``Schedule(k).compile_c()`` (``NativeCKernel`` + ``BoundNativeCKernel``)
4. ``PolymorphicCompiled`` (generic ``DType`` / ``Const`` schedule)
5. Interpreter (``loopty.ir.interpret.interpret``) & native ``@kernel`` call
6. ``LIRSchedule(k).compile("c", cache=False|True)`` (``CompiledLIRKernel`` &
   ``CachedLIRCKernel`` on ``@kernel(non_polyhedral=True)``)
7. ``StageBundle(...).compile()`` & ``@loopty.stage`` (LIR stage,
   ``@loopty.foreign`` stage, and ``AOTExternalCModule`` stage — direct call,
   ``bind()``, override, and ``replace()``)
8. ``loopty.aot.build_library(...)`` / ``AOTLibrary.load(...)``
   (``AOTKernelHandle`` & ``AOTExternalFuncHandle``)
9. ``@loopty.foreign`` (``CompiledForeignFunc`` direct call, ``bind()``,
   override, ``replace()``) and ``LIRForeignCall`` inside a non-polyhedral
   ``@kernel``.
"""

from __future__ import annotations

import gc
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import (
    Arr,
    DType,
    Fin,
    Int,
    LIRSchedule,
    Real,
    Schedule,
    StageBundle,
    aot,
    dims,
    foreign,
    kernel,
    stage,
)
from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule, AOTLibrary
from loopty.ir.interpret import interpret
from loopty.ir.lir import (
    F64,
    I64,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir

# ---------------------------------------------------------------------------
# Shared Helpers & Kernels
# ---------------------------------------------------------------------------


def _assert_all_collected(refs: dict[str, weakref.ref[Any]], context: str) -> None:
    """Force full GC and assert every tracked NumPy array was collected."""
    gc.collect()
    gc.collect()
    leaked = [name for name, ref in refs.items() if ref() is not None]
    assert not leaked, (
        f"{context}: leaked strong reference(s) to user NumPy array(s): {leaked}"
    )


def _make_external_scale_module() -> AOTExternalCModule:
    c_src = r"""
void leak_test_ext_scale(int64_t n, double alpha, const double *x, double *out) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = alpha * x[i] + 1.0;
    }
}
"""
    fn = AOTExternalCFunc(
        name="leak_test_ext_scale",
        arg_names=("n", "alpha", "x", "out"),
        arg_dtypes=("i64", "f64", "const f64*", "f64*"),
    )
    return AOTExternalCModule(
        name="leak_test_ext_scale_mod",
        c_source=c_src,
        functions=(fn,),
    )


m, n = dims("m n")


@kernel
def _add_2d(
    a: Arr[Fin[m], Fin[n], Real],
    b: Arr[Fin[m], Fin[n], Real],
    out: Arr[Fin[m], Fin[n], Real],
) -> None:
    for i, j in out.dom:
        out[i, j] = a[i, j] + b[i, j]


@kernel
def _gather_1d(
    src: Arr[Fin[m], Real],
    idx: Arr[Fin[n], Fin[m]],
    out: Arr[Fin[n], Real],
) -> None:
    for i in out.dom:
        out[i] = src[idx[i]]


@kernel
def _scale_1d(
    x: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
) -> None:
    for i in out.dom:
        out[i] = 2.5 * x[i] + 1.0


@kernel(non_polyhedral=True)
def _nonpoly_while_accum(
    x: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
    n: Int,
) -> None:
    for i in Fin[n]:
        acc = 0.0
        k = 0
        while k < 3:
            acc = acc + x[i]
            k = k + 1
        out[i] = acc


T = DType("T", default=np.float64)


@kernel
def _poly_scale(
    x: Arr[Fin[n], T],
    out: Arr[Fin[n], T],
) -> None:
    for i in out.dom:
        out[i] = x[i] + x[i]


@pytest.fixture()
def isolated_c_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate disk C cache so tests stay deterministic and clean."""
    cache_dir = tmp_path / "c_cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(cache_dir))
    return cache_dir


# ---------------------------------------------------------------------------
# Reusable Exercise Helpers for Call / Bind / Override / Replace / Error
# ---------------------------------------------------------------------------


def _exercise_add2d_direct_and_bind(
    wrapper: Any,
    label: str,
    *,
    supports_bind: bool = True,
    supports_override: bool = True,
) -> None:
    """Verify direct calls (miss + warm hit + error), bind, override, replace."""
    # 1. Cold + warm direct calls with distinct allocations of same & different shapes.
    for shape in ((4, 5), (4, 5), (3, 7)):
        a = np.full(shape, 2.0, dtype=np.float64)
        b = np.full(shape, 3.0, dtype=np.float64)
        out = np.zeros(shape, dtype=np.float64)
        refs = {"a": weakref.ref(a), "b": weakref.ref(b), "out": weakref.ref(out)}
        res = wrapper(a=a, b=b, out=out)
        np.testing.assert_array_equal(out, 5.0)
        del res, a, b, out
        _assert_all_collected(refs, f"{label} direct call shape={shape}")

    # 2. Error path (aliased written buffer) must not retain arrays either.
    a_err = np.ones((4, 5), dtype=np.float64)
    b_err = np.ones((4, 5), dtype=np.float64)
    refs_err = {"a_err": weakref.ref(a_err), "b_err": weakref.ref(b_err)}
    with pytest.raises((ValueError, TypeError)):
        wrapper(a=a_err, b=b_err, out=a_err)
    del a_err, b_err
    _assert_all_collected(refs_err, f"{label} aliased error path")

    if not supports_bind:
        return

    # 3. bind() -> call -> temporary override -> replace() -> drop old & new.
    a1 = np.full((4, 5), 1.0, dtype=np.float64)
    b1 = np.full((4, 5), 2.0, dtype=np.float64)
    out1 = np.zeros((4, 5), dtype=np.float64)
    ref_a1 = weakref.ref(a1)
    ref_b1 = weakref.ref(b1)
    ref_out1 = weakref.ref(out1)

    bound1 = wrapper.bind(a=a1, b=b1, out=out1)
    r1 = bound1()
    np.testing.assert_array_equal(out1, 3.0)
    del r1

    if supports_override:
        a_tmp = np.full((4, 5), 10.0, dtype=np.float64)
        ref_a_tmp = weakref.ref(a_tmp)
        r_ov = bound1(a=a_tmp)
        np.testing.assert_array_equal(out1, 12.0)
        del r_ov, a_tmp
        _assert_all_collected(
            {"a_tmp": ref_a_tmp}, f"{label} bind() temporary override"
        )

    a2 = np.full((4, 5), 6.0, dtype=np.float64)
    ref_a2 = weakref.ref(a2)
    bound2 = bound1.replace(a=a2)
    r2 = bound2()
    np.testing.assert_array_equal(out1, 8.0)
    del r2

    # Dropping bound1 and a1 must immediately free a1 even while bound2 lives.
    del bound1, a1
    _assert_all_collected({"a1": ref_a1}, f"{label} bind().replace() old array")

    # Dropping bound2 and remaining arrays must free everything.
    del bound2, a2, b1, out1
    _assert_all_collected(
        {"a2": ref_a2, "b1": ref_b1, "out1": ref_out1},
        f"{label} bind() release",
    )


def _exercise_gather_value_checked(
    wrapper: Any, label: str, *, index_dtype: Any = np.int32
) -> None:
    """Verify value-checked Fin[m] index arrays (direct, bind, replace, error)."""
    # Test both native index dtype (zero-copy) and wide int64 (converting path).
    for dt in (index_dtype, np.int64, index_dtype):
        src = np.arange(8, dtype=np.float64) * 2.0
        idx = np.array([3, 0, 7, 1], dtype=dt)
        out = np.zeros(4, dtype=np.float64)
        refs = {
            "src": weakref.ref(src),
            "idx": weakref.ref(idx),
            "out": weakref.ref(out),
        }
        res = wrapper(src=src, idx=idx, out=out)
        np.testing.assert_array_equal(out, src[idx])
        del res, src, idx, out
        _assert_all_collected(refs, f"{label} direct gather dtype={dt}")

    # Out-of-bounds index error must not retain arrays.
    src_e = np.arange(8, dtype=np.float64)
    idx_e = np.array([0, 99, 1, 2], dtype=index_dtype)
    out_e = np.zeros(4, dtype=np.float64)
    refs_e = {
        "src_e": weakref.ref(src_e),
        "idx_e": weakref.ref(idx_e),
        "out_e": weakref.ref(out_e),
    }
    with pytest.raises((ValueError, IndexError)):
        wrapper(src=src_e, idx=idx_e, out=out_e)
    del src_e, idx_e, out_e
    _assert_all_collected(refs_e, f"{label} oob gather error")

    if hasattr(wrapper, "bind"):
        src1 = np.arange(8, dtype=np.float64) * 3.0
        idx1 = np.array([1, 2, 3, 4], dtype=index_dtype)
        out1 = np.zeros(4, dtype=np.float64)
        ref_src1 = weakref.ref(src1)
        ref_idx1 = weakref.ref(idx1)
        ref_out1 = weakref.ref(out1)

        b1 = wrapper.bind(src=src1, idx=idx1, out=out1)
        r = b1()
        np.testing.assert_array_equal(out1, src1[idx1])
        del r

        idx2 = np.array([7, 6, 5, 0], dtype=index_dtype)
        ref_idx2 = weakref.ref(idx2)
        b2 = b1.replace(idx=idx2)
        r2 = b2()
        np.testing.assert_array_equal(out1, src1[idx2])
        del r2, b1, idx1
        _assert_all_collected({"idx1": ref_idx1}, f"{label} gather replace() old idx")

        del b2, src1, idx2, out1
        _assert_all_collected(
            {"src1": ref_src1, "idx2": ref_idx2, "out1": ref_out1},
            f"{label} gather bind() release",
        )


# ---------------------------------------------------------------------------
# 1. Schedule.compile("c") — CachedLoopyCKernel & CachedLIRCKernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["loopy", "lir"])
def test_schedule_compile_c_no_array_leaks(
    backend: str, isolated_c_cache: Path
) -> None:
    """``Schedule.compile('c', backend=...)`` retains zero user array references."""
    compiled = Schedule(_add_2d).compile("c", backend=backend, openmp=False)
    _exercise_add2d_direct_and_bind(compiled, f"Schedule.compile(backend={backend!r})")


@pytest.mark.parametrize("backend", ["loopy", "lir"])
@pytest.mark.parametrize("static_mode", [False, True])
def test_schedule_compile_c_value_checked_and_checking_once_no_leaks(
    backend: str, static_mode: bool, isolated_c_cache: Path
) -> None:
    """Value-checked & ``checking_once`` cached C kernels retain zero user arrays."""
    kw: dict[str, Any] = {"backend": backend, "openmp": False}
    if static_mode:
        kw["checking_once"] = ("idx",)
    compiled = Schedule(_gather_1d).compile("c", **kw)
    _exercise_gather_value_checked(
        compiled,
        f"Schedule.compile(backend={backend!r}, checking_once={static_mode})",
    )


# ---------------------------------------------------------------------------
# 2. Schedule.compiled() — Compiled & Prepared + NativeCKernel (compile_c)
# ---------------------------------------------------------------------------


def test_compiled_and_prepared_no_array_leaks() -> None:
    """``Compiled`` direct calls, ``prepare()``, and ``prepare().replace()`` leak 0."""
    compiled = Schedule(_add_2d, target="c").compiled()
    _exercise_add2d_direct_and_bind(
        compiled, "Schedule.compiled()", supports_bind=False
    )
    # WeakKeyArrayCache entries must also be automatically evicted on array GC!
    assert len(compiled._checked_cache) == 0

    # Also test Prepared & Prepared.replace()
    a1 = np.full((4, 5), 1.0, dtype=np.float64)
    b1 = np.full((4, 5), 2.0, dtype=np.float64)
    out1 = np.zeros((4, 5), dtype=np.float64)
    ref_a1, ref_b1, ref_out1 = weakref.ref(a1), weakref.ref(b1), weakref.ref(out1)

    prep1 = compiled.prepare(a=a1, b=b1, out=out1)
    r1 = prep1()
    np.testing.assert_array_equal(out1, 3.0)
    del r1

    a2 = np.full((4, 5), 5.0, dtype=np.float64)
    ref_a2 = weakref.ref(a2)
    prep2 = prep1.replace(a=a2)
    r2 = prep2()
    np.testing.assert_array_equal(out1, 7.0)
    del r2, prep1, a1
    _assert_all_collected({"a1": ref_a1}, "Prepared.replace() old array")

    del prep2, a2, b1, out1
    _assert_all_collected(
        {"a2": ref_a2, "b1": ref_b1, "out1": ref_out1},
        "Prepared release",
    )

    # Value-checked Compiled + checking_once (+ _HOST_BUFFER_TOKENS eviction)
    from loopty.backends.device_contract import _HOST_BUFFER_TOKENS

    g_compiled = Schedule(_gather_1d, target="c").compiled()
    _exercise_gather_value_checked(g_compiled, "Compiled(gather)")

    g_once = g_compiled.checking_once("idx")
    _exercise_gather_value_checked(g_once, "Compiled(gather).checking_once")

    src = np.arange(8, dtype=np.float64)
    idx = np.array([1, 3, 5, 7], dtype=np.int32)
    out = np.zeros(4, dtype=np.float64)
    idx_id = id(idx)
    ref_idx = weakref.ref(idx)
    r = g_once(src=src, idx=idx, out=out)
    assert idx_id in _HOST_BUFFER_TOKENS
    del r, src, idx, out
    _assert_all_collected({"idx": ref_idx}, "Compiled checking_once idx")
    assert idx_id not in _HOST_BUFFER_TOKENS


def test_native_c_kernel_no_array_leaks(isolated_c_cache: Path) -> None:
    """``NativeCKernel`` (``compile_c()``) direct, bind, override, replace leak 0."""
    knl = Schedule(_add_2d, target="c").compile_c(openmp=False)
    _exercise_add2d_direct_and_bind(knl, "NativeCKernel")

    g_knl = Schedule(_gather_1d, target="c").compile_c(
        openmp=False, checking_once=False
    )
    _exercise_gather_value_checked(g_knl, "NativeCKernel(gather)")

    g_knl_once = Schedule(_gather_1d, target="c").compile_c(
        openmp=False, checking_once=("idx",)
    )
    _exercise_gather_value_checked(g_knl_once, "NativeCKernel(gather, checking_once)")


def test_polymorphic_compiled_no_array_leaks() -> None:
    """``PolymorphicCompiled`` retains zero user array references across dtypes."""
    poly = Schedule(_poly_scale, target="c").compiled()
    for dt in (np.float64, np.float32, np.float64):
        x = np.arange(12, dtype=dt)
        out = np.zeros(12, dtype=dt)
        refs = {"x": weakref.ref(x), "out": weakref.ref(out)}
        res = poly(x=x, out=out)
        np.testing.assert_array_equal(out, x * 2)
        del res, x, out
        _assert_all_collected(refs, f"PolymorphicCompiled dtype={dt}")


# ---------------------------------------------------------------------------
# 3. Interpreter & Native Python Kernel Execution
# ---------------------------------------------------------------------------


def test_interpreter_and_native_kernel_no_array_leaks() -> None:
    """``interpret()`` and direct native ``@kernel`` calls retain zero user arrays."""
    # Direct native @kernel execution
    a = np.full((3, 4), 2.0, dtype=np.float64)
    b = np.full((3, 4), 5.0, dtype=np.float64)
    out = np.zeros((3, 4), dtype=np.float64)
    refs = {"a": weakref.ref(a), "b": weakref.ref(b), "out": weakref.ref(out)}
    _add_2d(a, b, out)
    np.testing.assert_array_equal(out, 7.0)
    del a, b, out
    _assert_all_collected(refs, "native @kernel call")

    # IR interpreter execution
    a2 = np.full((3, 4), 3.0, dtype=np.float64)
    b2 = np.full((3, 4), 4.0, dtype=np.float64)
    out2 = np.zeros((3, 4), dtype=np.float64)
    refs2 = {"a2": weakref.ref(a2), "b2": weakref.ref(b2), "out2": weakref.ref(out2)}
    res = interpret(_add_2d.term, {"a": a2, "b": b2, "out": out2})
    np.testing.assert_array_equal(out2, 7.0)
    del res, a2, b2, out2
    _assert_all_collected(refs2, "loopty.ir.interpret")


# ---------------------------------------------------------------------------
# 4. LIRSchedule.compile("c") — Non-Polyhedral @kernel(non_polyhedral=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cache", [False, True])
def test_lir_schedule_non_polyhedral_no_array_leaks(
    cache: bool, isolated_c_cache: Path
) -> None:
    """``LIRSchedule.compile('c', cache=False|True)`` retains zero user arrays."""
    lir_knl = lower_kernel_ast_to_lir(_nonpoly_while_accum).kernel
    sched = LIRSchedule(lir_knl)
    compiled = sched.compile("c", cache=cache, openmp=False)

    try:
        for sz in (8, 8, 13):
            x = np.arange(sz, dtype=np.float64) + 1.0
            out = np.zeros(sz, dtype=np.float64)
            refs = {"x": weakref.ref(x), "out": weakref.ref(out)}
            res = compiled(x=x, out=out, n=sz)
            np.testing.assert_allclose(out, 3.0 * x)
            del res, x, out
            _assert_all_collected(
                refs, f"LIRSchedule.compile(cache={cache}) direct sz={sz}"
            )

        if hasattr(compiled, "bind"):
            x1 = np.arange(8, dtype=np.float64) + 1.0
            out1 = np.zeros(8, dtype=np.float64)
            ref_x1, ref_out1 = weakref.ref(x1), weakref.ref(out1)

            b1 = compiled.bind(x=x1, out=out1, n=8)
            r1 = b1()
            np.testing.assert_allclose(out1, 3.0 * x1)
            del r1

            x_ov = np.full(8, 5.0, dtype=np.float64)
            ref_x_ov = weakref.ref(x_ov)
            r_ov = b1(x=x_ov)
            np.testing.assert_allclose(out1, 15.0)
            del r_ov, x_ov
            _assert_all_collected(
                {"x_ov": ref_x_ov}, "LIRSchedule.compile(cache=True) bind() override"
            )

            x2 = np.full(8, 2.0, dtype=np.float64)
            ref_x2 = weakref.ref(x2)
            b2 = b1.replace(x=x2)
            r2 = b2()
            np.testing.assert_allclose(out1, 6.0)
            del r2, b1, x1
            _assert_all_collected(
                {"x1": ref_x1}, "LIRSchedule.compile(cache=True) replace() old x1"
            )

            del b2, x2, out1
            _assert_all_collected(
                {"x2": ref_x2, "out1": ref_out1},
                "LIRSchedule.compile(cache=True) bind() release",
            )
    finally:
        if hasattr(compiled, "close"):
            compiled.close()

    # Also verify unified Schedule(non_polyhedral_kernel).compile("c") route
    if cache:
        unified = Schedule(_nonpoly_while_accum).compile("c", cache=True, openmp=False)
        xu = np.arange(6, dtype=np.float64) + 1.0
        ou = np.zeros(6, dtype=np.float64)
        refs_u = {"xu": weakref.ref(xu), "ou": weakref.ref(ou)}
        ru = unified(x=xu, out=ou, n=6)
        np.testing.assert_allclose(ou, 3.0 * xu)
        del ru, xu, ou
        _assert_all_collected(refs_u, "Schedule(non_polyhedral).compile('c')")


# ---------------------------------------------------------------------------
# 5. StageBundle & @loopty.stage (LIR + @foreign + AOTExternalCModule)
# ---------------------------------------------------------------------------


def test_stage_bundle_and_stage_decorator_no_array_leaks(
    isolated_c_cache: Path,
) -> None:
    """``StageBundle`` (LIR + ``@foreign`` + external C) & ``@stage`` leak 0."""
    ext_mod = _make_external_scale_module()

    @foreign(
        symbol="leak_test_ext_scale",
        library=ext_mod,
        reads=("x",),
        writes=("out",),
    )
    def ffi_scale(
        n: Int,
        alpha: Real,
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None: ...

    bundle = StageBundle(
        {
            "add2d": Schedule(_add_2d),
            "scale1d": Schedule(_scale_1d),
            "ffi_scale": ffi_scale,
        },
        external_modules=[ext_mod],
        name="leak_regression_bundle",
        openmp=False,
    ).compile()

    # 5a. Polyhedral LIR stage inside StageBundle
    _exercise_add2d_direct_and_bind(bundle["add2d"], "StageBundle['add2d']")

    # 5b. @foreign stage inside StageBundle
    x1 = np.arange(10, dtype=np.float64)
    out1 = np.zeros(10, dtype=np.float64)
    ref_x1, ref_out1 = weakref.ref(x1), weakref.ref(out1)
    r = bundle["ffi_scale"](n=10, alpha=3.0, x=x1, out=out1)
    np.testing.assert_allclose(out1, 3.0 * x1 + 1.0)
    del r, x1, out1
    _assert_all_collected(
        {"x1": ref_x1, "out1": ref_out1}, "StageBundle['ffi_scale'] direct"
    )

    x1 = np.arange(10, dtype=np.float64)
    out1 = np.zeros(10, dtype=np.float64)
    ref_x1, ref_out1 = weakref.ref(x1), weakref.ref(out1)
    bf = bundle.bind("ffi_scale", n=10, alpha=2.0, x=x1, out=out1)
    r = bf()
    np.testing.assert_allclose(out1, 2.0 * x1 + 1.0)
    del r

    x_ov = np.full(10, 4.0, dtype=np.float64)
    ref_x_ov = weakref.ref(x_ov)
    r_ov = bf(x=x_ov)
    np.testing.assert_allclose(out1, 9.0)
    del r_ov, x_ov
    _assert_all_collected({"x_ov": ref_x_ov}, "StageBundle['ffi_scale'] override")

    x2 = np.full(10, 7.0, dtype=np.float64)
    ref_x2 = weakref.ref(x2)
    bf.replace(x=x2)
    r2 = bf()
    np.testing.assert_allclose(out1, 15.0)
    del r2, x1
    _assert_all_collected({"x1": ref_x1}, "StageBundle['ffi_scale'] replace old x1")
    del bf, x2, out1
    _assert_all_collected(
        {"x2": ref_x2, "out1": ref_out1}, "StageBundle['ffi_scale'] bind release"
    )

    # 5c. AOTExternalCFunc stage inside StageBundle (StageExternalFuncHandle)
    ext_handle = bundle["leak_test_ext_scale"]
    xe = np.arange(8, dtype=np.float64)
    oe = np.zeros(8, dtype=np.float64)
    ref_xe, ref_oe = weakref.ref(xe), weakref.ref(oe)
    ext_handle(n=8, alpha=4.0, x=xe, out=oe)
    np.testing.assert_allclose(oe, 4.0 * xe + 1.0)
    del xe, oe
    _assert_all_collected(
        {"xe": ref_xe, "oe": ref_oe}, "StageExternalFuncHandle direct"
    )

    xe1 = np.arange(8, dtype=np.float64)
    oe1 = np.zeros(8, dtype=np.float64)
    ref_xe1, ref_oe1 = weakref.ref(xe1), weakref.ref(oe1)
    be = ext_handle.bind(n=8, alpha=2.0, x=xe1, out=oe1)
    be()
    np.testing.assert_allclose(oe1, 2.0 * xe1 + 1.0)

    xe_ov = np.full(8, 3.0, dtype=np.float64)
    ref_xe_ov = weakref.ref(xe_ov)
    be(x=xe_ov)
    np.testing.assert_allclose(oe1, 7.0)
    del xe_ov
    _assert_all_collected({"xe_ov": ref_xe_ov}, "BoundStageExternalCall override")

    xe2 = np.full(8, 5.0, dtype=np.float64)
    ref_xe2 = weakref.ref(xe2)
    be.replace(x=xe2)
    be()
    np.testing.assert_allclose(oe1, 11.0)
    del xe1
    _assert_all_collected({"xe1": ref_xe1}, "BoundStageExternalCall replace old xe1")
    del be, xe2, oe1
    _assert_all_collected(
        {"xe2": ref_xe2, "oe1": ref_oe1}, "BoundStageExternalCall release"
    )

    # 5d. @loopty.stage single-entry bundle
    @stage
    def st_scale(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = 3.0 * x[i]

    st_compiled = st_scale.compile(openmp=False)
    xs = np.arange(6, dtype=np.float64)
    os_ = np.zeros(6, dtype=np.float64)
    ref_xs, ref_os = weakref.ref(xs), weakref.ref(os_)
    r = st_compiled(x=xs, out=os_)
    np.testing.assert_allclose(os_, 3.0 * xs)
    del r, xs, os_
    _assert_all_collected({"xs": ref_xs, "os_": ref_os}, "@stage direct")


# ---------------------------------------------------------------------------
# 6. loopty.aot.build_library & AOTKernelHandle / AOTExternalFuncHandle
# ---------------------------------------------------------------------------


def test_aot_library_handles_no_array_leaks(tmp_path: Path) -> None:
    """``AOTKernelHandle`` & ``AOTExternalFuncHandle`` retain zero user arrays."""
    ext_mod = _make_external_scale_module()
    out_dir = tmp_path / "aot_leak_lib"
    result = aot.build_library(
        [Schedule(_scale_1d), Schedule(_add_2d)],
        out_dir,
        name="leak_aot_lib",
        target="c",
        openmp=False,
        external_modules=[ext_mod],
    )
    lib = AOTLibrary.load(result.shared_lib_path, verify_sha256=True)

    # AOTKernelHandle (direct calls across multiple shapes + empty array + error path)
    scale_handle = lib["_scale_1d"]
    for sz in (10, 10, 0, 7):
        x = np.arange(sz, dtype=np.float64)
        out = np.zeros(sz, dtype=np.float64)
        refs = {"x": weakref.ref(x), "out": weakref.ref(out)}
        scale_handle(x=x, out=out)
        if sz > 0:
            np.testing.assert_allclose(out, 2.5 * x + 1.0)
        del x, out
        _assert_all_collected(refs, f"AOTKernelHandle(_scale_1d) sz={sz}")

    # AOTKernelHandle error path (wrong dtype)
    x_bad = np.ones(4, dtype=np.float32)
    out_bad = np.zeros(4, dtype=np.float64)
    refs_bad = {"x_bad": weakref.ref(x_bad), "out_bad": weakref.ref(out_bad)}
    with pytest.raises(TypeError):
        scale_handle(x=x_bad, out=out_bad)
    del x_bad, out_bad
    _assert_all_collected(refs_bad, "AOTKernelHandle error path")

    # AOTExternalFuncHandle
    ext_handle = lib["leak_test_ext_scale"]
    for sz in (9, 9, 0):
        x = np.arange(sz, dtype=np.float64)
        out = np.zeros(sz, dtype=np.float64)
        refs = {"x": weakref.ref(x), "out": weakref.ref(out)}
        ext_handle(n=sz, alpha=2.0, x=x, out=out)
        if sz > 0:
            np.testing.assert_allclose(out, 2.0 * x + 1.0)
        del x, out
        _assert_all_collected(refs, f"AOTExternalFuncHandle sz={sz}")


# ---------------------------------------------------------------------------
# 7. @loopty.foreign (CompiledForeignFunc) & LIRForeignCall Inside @kernel
# ---------------------------------------------------------------------------


def test_foreign_ffi_and_lir_foreign_call_no_array_leaks(
    isolated_c_cache: Path,
) -> None:
    """``@loopty.foreign`` standalone + ``LIRForeignCall`` inside LIR leak 0."""
    ext_mod = _make_external_scale_module()

    @foreign(
        symbol="leak_test_ext_scale",
        library=ext_mod,
        reads=("x",),
        writes=("out",),
    )
    def ffi_scale(
        n: Int,
        alpha: Real,
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None: ...

    # 7a. Standalone CompiledForeignFunc: direct, error, bind, override, replace.
    cf = ffi_scale.compile()
    for sz in (12, 12, 5):
        x = np.arange(sz, dtype=np.float64)
        out = np.zeros(sz, dtype=np.float64)
        refs = {"x": weakref.ref(x), "out": weakref.ref(out)}
        res = cf(n=sz, alpha=2.0, x=x, out=out)
        np.testing.assert_allclose(out, 2.0 * x + 1.0)
        del res, x, out
        _assert_all_collected(refs, f"CompiledForeignFunc direct sz={sz}")

    # Aliased error path
    x_e = np.arange(6, dtype=np.float64)
    ref_xe = weakref.ref(x_e)
    with pytest.raises(ValueError):
        cf(n=6, alpha=2.0, x=x_e, out=x_e)
    del x_e
    _assert_all_collected({"x_e": ref_xe}, "CompiledForeignFunc aliased error")

    # bind() + override + replace() + release
    x1 = np.arange(10, dtype=np.float64)
    out1 = np.zeros(10, dtype=np.float64)
    ref_x1, ref_out1 = weakref.ref(x1), weakref.ref(out1)
    bf = cf.bind(n=10, alpha=3.0, x=x1, out=out1)
    r = bf()
    np.testing.assert_allclose(out1, 3.0 * x1 + 1.0)
    del r

    x_ov = np.full(10, 2.0, dtype=np.float64)
    ref_x_ov = weakref.ref(x_ov)
    r_ov = bf(x=x_ov)
    np.testing.assert_allclose(out1, 7.0)
    del r_ov, x_ov
    _assert_all_collected({"x_ov": ref_x_ov}, "BoundForeignCall override")

    x2 = np.full(10, 5.0, dtype=np.float64)
    ref_x2 = weakref.ref(x2)
    bf.replace(x=x2)
    r2 = bf()
    np.testing.assert_allclose(out1, 16.0)
    del r2, x1
    _assert_all_collected({"x1": ref_x1}, "BoundForeignCall replace() old x1")
    del bf, x2, out1
    _assert_all_collected(
        {"x2": ref_x2, "out1": ref_out1}, "BoundForeignCall release"
    )

    # 7b. LIRForeignCall embedded inside a non-polyhedral @kernel (cached & uncached)
    @kernel(non_polyhedral=True)
    def caller_with_ffi(
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
        n: Int,
    ) -> None:
        ffi_scale(n, 4.0, x, out)

    for use_cache in (False, True):
        compiled_caller = LIRSchedule(
            lower_kernel_ast_to_lir(caller_with_ffi).kernel
        ).compile("c", cache=use_cache, openmp=False)
        try:
            for sz in (9, 9):
                xc = np.arange(sz, dtype=np.float64)
                oc = np.zeros(sz, dtype=np.float64)
                refs = {"xc": weakref.ref(xc), "oc": weakref.ref(oc)}
                res = compiled_caller(x=xc, out=oc, n=sz)
                np.testing.assert_allclose(oc, 4.0 * xc + 1.0)
                del res, xc, oc
                _assert_all_collected(
                    refs, f"LIRForeignCall kernel (cache={use_cache}) direct"
                )

            if hasattr(compiled_caller, "bind"):
                xc1 = np.arange(9, dtype=np.float64)
                oc1 = np.zeros(9, dtype=np.float64)
                ref_xc1, ref_oc1 = weakref.ref(xc1), weakref.ref(oc1)
                bc1 = compiled_caller.bind(x=xc1, out=oc1, n=9)
                r = bc1()
                np.testing.assert_allclose(oc1, 4.0 * xc1 + 1.0)
                del r

                xc2 = np.full(9, 2.0, dtype=np.float64)
                ref_xc2 = weakref.ref(xc2)
                bc2 = bc1.replace(x=xc2)
                r2 = bc2()
                np.testing.assert_allclose(oc1, 9.0)
                del r2, bc1, xc1
                _assert_all_collected(
                    {"xc1": ref_xc1}, "LIRForeignCall kernel replace() old xc1"
                )
                del bc2, xc2, oc1
                _assert_all_collected(
                    {"xc2": ref_xc2, "oc1": ref_oc1},
                    "LIRForeignCall kernel bind() release",
                )
        finally:
            if hasattr(compiled_caller, "close"):
                compiled_caller.close()


# ---------------------------------------------------------------------------
# 8. Raw LIRKernel (including unused buffer param) & DispatchSchedule
# ---------------------------------------------------------------------------


def test_raw_lir_kernel_and_dispatch_schedule_no_leaks(
    isolated_c_cache: Path,
) -> None:
    """Raw ``LIRKernel`` (with extra buffer) & ``CompiledDispatch`` leak 0."""
    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    raw_knl = LIRKernel(
        name="raw_copy_with_extra",
        params=(
            LIRParam("x", F64, shape=(n_var,), readonly=True),
            LIRParam("extra", F64, shape=(n_var,), readonly=True),
            LIRParam("out", F64, shape=(n_var,), readonly=False),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=(LIRStore("out", (i_var,), LIRLoad("x", (i_var,), F64)),),
            ),
        ),
    )
    compiled = LIRSchedule(raw_knl).compile("c", cache=True, openmp=False)

    x1 = np.arange(8, dtype=np.float64)
    e1 = np.ones(8, dtype=np.float64)
    o1 = np.zeros(8, dtype=np.float64)
    refs = {"x1": weakref.ref(x1), "e1": weakref.ref(e1), "o1": weakref.ref(o1)}
    r = compiled(x=x1, extra=e1, out=o1, n=8)
    np.testing.assert_array_equal(o1, x1)
    del r, x1, e1, o1
    _assert_all_collected(refs, "raw LIRKernel direct")

    x1 = np.arange(8, dtype=np.float64)
    e1 = np.ones(8, dtype=np.float64)
    o1 = np.zeros(8, dtype=np.float64)
    ref_x1, ref_e1, ref_o1 = weakref.ref(x1), weakref.ref(e1), weakref.ref(o1)
    b1 = compiled.bind(x=x1, extra=e1, out=o1, n=8)
    r = b1()
    np.testing.assert_array_equal(o1, x1)
    del r

    e2 = np.full(8, 9.0, dtype=np.float64)
    ref_e2 = weakref.ref(e2)
    b2 = b1.replace(extra=e2)
    r2 = b2()
    np.testing.assert_array_equal(o1, x1)
    del r2, b1, e1
    _assert_all_collected({"e1": ref_e1}, "raw LIRKernel replace() old extra")

    del b2, x1, e2, o1
    _assert_all_collected(
        {"x1": ref_x1, "e2": ref_e2, "o1": ref_o1}, "raw LIRKernel bind() release"
    )

    # DispatchSchedule (CompiledDispatch + NativeCDispatch)
    from loopty.schedule.guards import Compare, specialize_when

    sched_dispatch = specialize_when(
        Schedule(_scale_1d, target="c"),
        Compare("n", ">=", 16),
        lambda s: s,
        label="large",
    )
    dispatch = sched_dispatch.compiled()
    for sz in (8, 24, 8):
        x = np.arange(sz, dtype=np.float64)
        out = np.zeros(sz, dtype=np.float64)
        refs_d = {"x": weakref.ref(x), "out": weakref.ref(out)}
        rd = dispatch(x=x, out=out)
        np.testing.assert_allclose(out, 2.5 * x + 1.0)
        del rd, x, out
        _assert_all_collected(refs_d, f"CompiledDispatch sz={sz}")

    native_dispatch = sched_dispatch.compile_c()
    for sz in (8, 24, 8):
        x = np.arange(sz, dtype=np.float64)
        out = np.zeros(sz, dtype=np.float64)
        refs_native = {"x": weakref.ref(x), "out": weakref.ref(out)}
        res_native = native_dispatch(x=x, out=out)
        np.testing.assert_allclose(out, 2.5 * x + 1.0)
        del res_native, x, out
        _assert_all_collected(refs_native, f"NativeCDispatch sz={sz}")


# ---------------------------------------------------------------------------
# 9. Non-Contiguous Slices & Arr Wrappers (Base + View Collection)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["loopy", "lir"])
def test_non_contiguous_slice_and_arr_wrapper_no_leaks(
    backend: str, isolated_c_cache: Path
) -> None:
    """Strided read-only slices and ``Arr`` wrappers leak neither view nor base."""
    compiled = Schedule(_scale_1d).compile("c", backend=backend, openmp=False)

    # Strided read-only input slice (triggers non-direct copy path)
    base = np.arange(20, dtype=np.float64)
    view = base[::2]
    out = np.zeros(10, dtype=np.float64)
    refs = {
        "base": weakref.ref(base),
        "view": weakref.ref(view),
        "out": weakref.ref(out),
    }
    r = compiled(x=view, out=out)
    np.testing.assert_allclose(out, 2.5 * view + 1.0)
    del r, view, base, out
    _assert_all_collected(refs, f"strided slice backend={backend!r}")

    # loopty.Arr wrapper (track underlying NumPy buffers: if Arr were leaked,
    # its backing ndarray would stay alive too)
    raw_x = np.arange(10, dtype=np.float64)
    raw_out = np.zeros(10, dtype=np.float64)
    arr_x = Arr.from_numpy(raw_x)
    arr_out = Arr.from_numpy(raw_out)
    refs_a = {
        "raw_x": weakref.ref(raw_x),
        "raw_out": weakref.ref(raw_out),
    }
    r2 = compiled(x=arr_x, out=arr_out)
    np.testing.assert_allclose(raw_out, 2.5 * raw_x + 1.0)
    del r2, arr_x, arr_out, raw_x, raw_out
    _assert_all_collected(refs_a, f"Arr wrapper backend={backend!r}")
