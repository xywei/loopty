# SPDX-License-Identifier: MIT
"""Regression suite for Loopty v0.18.1 soundness & loopy-affine architecture.

Covers all 4 critical v0.18.0 bugs plus the explicit architectural mandate
(``loopy`` is a hard dependency and lowers ALL affine pieces; ``LIR`` is
strictly the non-polyhedral glue layer above ``loopy`` below ``TermIR``):

1. Reproducer 1: ``Schedule.substitute(...)`` lowers via ``loopy`` and returns
   exact values (never dropping producers / reading uninitialized temps); LIR
   defense-in-depth refuses ``substitute`` and ``verify_lir`` rejects
   read-before-write uninitialized local buffers.
2. Reproducer 2: ``Schedule.fuse(..., shift=...)`` lowers via ``loopy``
   (``isl.AstBuild`` exact per-statement guards) with exact boundary values and
   zero OOB accesses; LIR defense-in-depth refuses shifted fusions.
3. Reproducer 3: Strict C99 readback (``verify_readback="strict"`` /
   ``LOOPTY_STRICT=1``) verifies against the ORIGINAL ``@kernel`` ``Term`` /
   ``Schedule`` and rejects tampered/dropped-loop or mismatched-shift C code.
4. Reproducer 4: Strict runtime array-rank & per-axis shape bounds checking on
   EVERY compiled call path (default ``Schedule.compile()``, ``Compiled``,
   ``CachedLIRCKernel``, ``CompiledLIRKernel``, and ``AOTLibrary.load()``)
   raises ``ValueError`` BEFORE touching C memory.
5. Reproducer 5: Affine ``Schedule.compile()`` routes through ``loopy`` with
   persistent disk-cache warm reloads, while non-affine enclosing ``LIR``
   (``while``, sub-``@kernel`` calls) uses ``LIR`` strictly as non-polyhedral
   glue with ``loopy_outline`` lowering its ``LIRAffineRegion`` via ``loopy``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Nat,
    Real,
    Schedule,
    aot,
    clear_c_cache,
    dims,
    emit_code,
    kernel,
    region,
)
from loopty.backends.aot import AOTKernelSpec, AOTVerificationError
from loopty.backends.c_cache import clear_c_cache_memory, compile_lir_c_cached
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.backends.loopy_outline import (
    execute_hybrid_lir_loopy,
    find_affine_regions,
    outline_affine_region,
    specialize_region_with_loopy,
)
from loopty.ir.lir import (
    F64,
    I64,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    verify_lir,
)
from loopty.ir.lir_schedule import LIRSchedule
from loopty.verify.c_readback import verify_c_readback
from loopty.verify.read_back import read_back

(_n,) = dims("n")


@kernel
def _k_sub(x: Arr[Fin[_n], Real], out: Arr[Fin[_n], Real]):
    t = Arr.zeros_like(x)
    for i in x.dom:
        t[i] = 2.0 * x[i]
    for j in out.dom:
        out[j] = t[j] + 1.0


@kernel
def _k_shift(
    x: Arr[Fin[_n], Real],
    t: Arr[Fin[_n], Real],
    out: Arr[Fin[_n], Real],
):
    for i in t.dom:
        t[i] = 2.0 * x[i]
    for j in out.dom:
        if j > 0:
            out[j] = t[j - 1] + 1.0
        else:
            out[j] = 0.0


@kernel
def _k_shift_two_stage(
    x: Arr[Fin[_n], Real],
    a: Arr[Fin[_n], Real],
    b: Arr[Fin[_n], Real],
):
    for i in a.dom:
        a[i] = 3.0 * x[i] - 0.5
    for j in b.dom:
        b[j] = a[j] + 2.0


@kernel
def _k_copy_sized(
    n: Nat,
    x: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in Fin[n]:
        out[i] = x[i] + 1.0


@kernel
def _k_copy_implicit(
    x: Arr[Fin[_n], Real],
    out: Arr[Fin[_n], Real],
):
    for i in out.dom:
        out[i] = x[i] + 1.0


@pytest.fixture
def isolated_c_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_root = tmp_path / "v0181_cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    clear_c_cache()
    return cache_root / "aot_c_cache"


# ---------------------------------------------------------------------------
# Reproducer 1: Schedule.substitute(...) Soundness & Defense in Depth
# ---------------------------------------------------------------------------


def test_reproducer_1_substitute_uses_loopy_and_returns_exact_values(
    isolated_c_cache: Path,
) -> None:
    sched = Schedule(_k_sub).substitute(_k_sub.t)
    fn = sched.compile("c")
    assert getattr(fn, "backend", None) == "loopy"
    assert "loopy-lowered" in fn.evidence

    rng = np.random.default_rng(181)
    for size in (1, 4, 7, 64):
        x = rng.standard_normal(size)
        out = np.full(size, np.nan)
        fn(x, out)
        np.testing.assert_allclose(out, 2.0 * x + 1.0, atol=1e-13, rtol=1e-13)

    # v0.19.0 switchover: lower_schedule_to_lir now routes through loopy -> LIRTarget,
    # cleanly eliminating the substituted temporary buffer with exact values!
    lir_sub = lower_schedule_to_lir(sched)
    assert verify_lir(lir_sub) == []
    assert not any(isinstance(st, LIRAlloc) for st in lir_sub.body)
    fn_lir_sub = sched.compile_c(backend="lir")
    for size in (1, 4, 7, 64):
        x = rng.standard_normal(size)
        out = np.full(size, np.nan)
        fn_lir_sub(x, out)
        np.testing.assert_allclose(out, 2.0 * x + 1.0, atol=1e-13, rtol=1e-13)

    # Defense in depth: verify_lir MUST reject any LIRKernel that reads an
    # uninitialized local LIRAlloc buffer without ever writing it.
    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    bad_lir = LIRKernel(
        name="dropped_prod",
        params=(
            LIRParam("x", F64, shape=(n_var,), readonly=True),
            LIRParam("out", F64, shape=(n_var,), readonly=False),
            LIRParam("n", I64),
        ),
        body=(
            LIRAlloc("t", F64, shape=(n_var,)),
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_var,
                body=(
                    LIRStore(
                        "out",
                        (i_var,),
                        LIRBinary(
                            "+",
                            LIRLoad("t", (i_var,), F64),
                            LIRConst(1.0, F64),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
    )
    errs = verify_lir(bad_lir)
    assert any("without ever being written" in e for e in errs), errs


# ---------------------------------------------------------------------------
# Reproducer 2: Schedule.fuse(..., shift=...) Soundness & Boundary Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shift_val", [1, 2, 3])
def test_reproducer_2_fuse_shift_uses_loopy_with_exact_boundary_values(
    isolated_c_cache: Path,
    shift_val: int,
) -> None:
    sched1 = Schedule(_k_shift).fuse(_k_shift.i, _k_shift.j, shift=shift_val)
    fn1 = sched1.compile("c")
    assert getattr(fn1, "backend", None) == "loopy"

    rng = np.random.default_rng(181 + shift_val)
    for size in (1, 2, 3, 8, 37):
        x = rng.standard_normal(size)
        t = np.full(size, np.nan)
        out = np.full(size, np.nan)
        fn1(x, t, out)
        np.testing.assert_allclose(t, 2.0 * x, atol=1e-13, rtol=1e-13)
        expected_out = np.zeros(size)
        if size > 1:
            expected_out[1:] = 2.0 * x[:-1] + 1.0
        np.testing.assert_allclose(out, expected_out, atol=1e-13, rtol=1e-13)

    sched2 = Schedule(_k_shift_two_stage).fuse(
        _k_shift_two_stage.i, _k_shift_two_stage.j, shift=shift_val
    )
    fn2 = sched2.compile("c")
    for size in (1, 2, 5, 29):
        x = rng.standard_normal(size)
        a = np.full(size, np.nan)
        b = np.full(size, np.nan)
        fn2(x, a, b)
        np.testing.assert_allclose(a, 3.0 * x - 0.5, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(b, 3.0 * x + 1.5, atol=1e-13, rtol=1e-13)

    # v0.19.0 switchover: lower_schedule_to_lir now routes through loopy -> LIRTarget,
    # emitting exact ISL per-statement domain guards with zero OOB accesses!
    lir_shift = lower_schedule_to_lir(sched1)
    assert verify_lir(lir_shift) == []
    fn_lir_shift = sched1.compile_c(backend="lir")
    for size in (1, 2, 3, 8, 37):
        x = rng.standard_normal(size)
        t_lir = np.full(size, np.nan)
        out_lir = np.full(size, np.nan)
        fn_lir_shift(x, t_lir, out_lir)
        np.testing.assert_allclose(t_lir, 2.0 * x, atol=1e-13, rtol=1e-13)
        expected_out = np.zeros(size)
        if size > 1:
            expected_out[1:] = 2.0 * x[:-1] + 1.0
        np.testing.assert_allclose(out_lir, expected_out, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# Reproducer 3: Strict C Readback Verifies Against Original Term / Schedule
# ---------------------------------------------------------------------------


def test_reproducer_3_strict_readback_rejects_dropped_loop_and_bad_shift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOOPTY_STRICT", "1")

    # 1. Valid loopy-lowered substitute and shifted-fuse schedules pass strict readback.
    s_sub = Schedule(_k_sub).substitute(_k_sub.t)
    fn_sub = s_sub.compile("c", verify_readback="strict", openmp=False)
    assert fn_sub.readback_report is not None
    assert fn_sub.readback_report.verdict == "accepted"
    assert "readback-checked" in fn_sub.evidence

    s_shift = Schedule(_k_shift_two_stage).fuse(
        _k_shift_two_stage.i, _k_shift_two_stage.j, shift=1
    )
    fn_shift = s_shift.compile("c", verify_readback="strict", openmp=False)
    assert fn_shift.readback_report is not None
    assert fn_shift.readback_report.verdict == "accepted"

    # 2. Dropped-producer C (exact v0.18.0 Bug 1 output) MUST be refused!
    dropped_producer_c = """
#include <stdint.h>
void _k_sub(const double *__restrict__ x, double *__restrict__ out, int64_t n) {
    double t[(n)];
    if ((n >= 1LL)) {
        for (int64_t j = 0LL; j < n; j += 1LL) {
            out[j] = (t[j] + 1.0);
        }
    }
}
"""
    rep_dropped = verify_c_readback(s_sub, dropped_producer_c)
    assert rep_dropped.verdict == "refused", rep_dropped

    # Even when verified against a matching buggy LIRKernel, passing
    # original_term=_k_sub.term MUST catch and refuse the dropped producer!
    n_v = LIRVar("n", I64)
    j_v = LIRVar("j", I64)
    buggy_lir = LIRKernel(
        name="_k_sub",
        params=(
            LIRParam("x", F64, shape=(n_v,), readonly=True),
            LIRParam("out", F64, shape=(n_v,), readonly=False),
            LIRParam("n", I64),
        ),
        body=(
            LIRAlloc("t", F64, shape=(n_v,)),
            LIRFor(
                "j",
                LIRConst(0, I64),
                n_v,
                body=(
                    LIRStore(
                        "out",
                        (j_v,),
                        LIRBinary(
                            "+",
                            LIRLoad("t", (j_v,), F64),
                            LIRConst(1.0, F64),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
    )
    rep_lir_vs_term = verify_c_readback(
        buggy_lir, dropped_producer_c, original_term=_k_sub.term
    )
    assert rep_lir_vs_term.verdict == "refused", rep_lir_vs_term

    # 3. Mismatched-shift C MUST be refused against the original Schedule/Term!
    good_shift_c = emit_code(s_shift)
    tampered_shift_c = good_shift_c.replace("-1 + i", "-2 + i").replace(
        "i - 1", "i - 2"
    )
    assert tampered_shift_c != good_shift_c
    rb_tampered = read_back(s_shift, tampered_shift_c)
    assert rb_tampered.verdict == "refused", rb_tampered
    rep_tampered = verify_c_readback(s_shift, tampered_shift_c)
    assert rep_tampered.verdict == "refused", rep_tampered

    # 4. AOT strict readback MUST reject tampered C source against original Term!
    tampered_copy_c = (
        "#include <stdint.h>\n"
        "void _k_copy_implicit(const double *__restrict__ x, "
        "double *__restrict__ out, int64_t n) {\n"
        "    if ((n >= 1LL)) {\n"
        "        for (int64_t i = 0LL; i < n; i += 1LL) {\n"
        "            out[i] = 1.0;\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    with pytest.raises(AOTVerificationError):
        aot.build_library(
            [
                AOTKernelSpec(
                    source=Schedule(_k_copy_implicit),
                    c_source_override=tampered_copy_c,
                    verify_readback="strict",
                )
            ],
            tmp_path / "tampered_aot",
            name="tampered_aot",
            openmp=False,
        )


# ---------------------------------------------------------------------------
# Reproducer 4: Strict Runtime Array-Size & Shape Bounds Checking
# ---------------------------------------------------------------------------


def test_reproducer_4_runtime_shape_bounds_checking_all_paths(
    tmp_path: Path,
    isolated_c_cache: Path,
) -> None:
    x_big = np.ones(100, dtype=np.float64)
    out_short = np.zeros(5, dtype=np.float64)
    out_2d = np.zeros((10, 10), dtype=np.float64)

    # 1. Default Schedule.compile("c") (CachedLoopyCKernel)
    fn_default = Schedule(_k_copy_implicit).compile("c")
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_default(x_big, out_short)
    assert np.all(out_short == 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_default(x_big, out_2d)

    fn_sized = Schedule(_k_copy_sized).compile("c")
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_sized(100, x_big, out_short)
    assert np.all(out_short == 0.0)

    # 2. Schedule.compiled() (Compiled)
    fn_compiled = Schedule(_k_copy_sized).compiled()
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_compiled(100, x_big, out_short)
    assert np.all(out_short == 0.0)

    # 3. CachedLIRCKernel (Schedule-backed & pure LIRKernel-backed)
    fn_lir = Schedule(_k_copy_sized).compile("c", backend="lir")
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_lir(100, x_big, out_short)
    assert np.all(out_short == 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_lir(100, x_big, out_2d)

    n_v = LIRVar("n", I64)
    i_v = LIRVar("i", I64)
    pure_lir = LIRKernel(
        name="pure_copy",
        params=(
            LIRParam("x", F64, shape=(n_v,), readonly=True),
            LIRParam("out", F64, shape=(n_v,), readonly=False),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_v,
                body=(
                    LIRStore(
                        "out",
                        (i_v,),
                        LIRBinary(
                            "+",
                            LIRLoad("x", (i_v,), F64),
                            LIRConst(1.0, F64),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
    )
    fn_pure_lir = compile_lir_c_cached(pure_lir, openmp=False)
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_pure_lir(x=x_big, out=out_short, n=100)
    assert np.all(out_short == 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        fn_pure_lir(x=x_big, out=out_short)  # implicit n inferred from x
    assert np.all(out_short == 0.0)

    # 4. CompiledLIRKernel (LIRSchedule.compile().execute)
    comp_lir = LIRSchedule(pure_lir).compile(openmp=False, cache=False)
    try:
        with pytest.raises(ValueError, match="shape mismatch"):
            comp_lir.execute({"x": x_big, "out": out_short, "n": 100})
        assert np.all(out_short == 0.0)
    finally:
        comp_lir.close()

    # 5. AOTLibrary.load() (AOTKernelHandle)
    art = aot.build_library(
        [AOTKernelSpec(source=pure_lir)],
        tmp_path / "bounds_aot",
        name="bounds_aot",
        openmp=False,
        verify_readback=False,
    )
    lib = art.load(verify_sha256=True)
    with pytest.raises(ValueError, match="shape mismatch"):
        lib.pure_copy(x=x_big, out=out_short, n=100)
    assert np.all(out_short == 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        lib.pure_copy(x=x_big, out=out_short)
    assert np.all(out_short == 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        lib.pure_copy(x=x_big, out=out_2d, n=100)

    # Valid call succeeds cleanly.
    out_ok = np.zeros(100, dtype=np.float64)
    lib.pure_copy(x=x_big, out=out_ok, n=100)
    np.testing.assert_allclose(out_ok, 2.0)


# ---------------------------------------------------------------------------
# Reproducer 5: Architectural Split (loopy for Affine, LIR as Non-Affine Glue)
# ---------------------------------------------------------------------------


def test_reproducer_5_affine_uses_loopy_and_nonaffine_lir_outlines_to_loopy(
    isolated_c_cache: Path,
) -> None:
    # 1. Affine Schedule.compile("c") lowers via loopy + hits persistent disk cache.
    fn1 = Schedule(_k_copy_sized).compile("c", preset="cpu_fast")
    assert getattr(fn1, "backend", None) == "loopy"
    assert "loopy-lowered" in fn1.evidence
    assert fn1.cache_hit is False

    clear_c_cache_memory()
    fn2 = Schedule(_k_copy_sized).compile("c", preset="cpu_fast")
    assert getattr(fn2, "backend", None) == "loopy"
    assert fn2.cache_hit is True
    assert fn2.cache_tier == "disk"

    # 2. Non-affine enclosing @kernel (while loop + affine region) uses LIR as glue
    #    and outlines its LIRAffineRegion to loopy via loopy_outline!
    @kernel(non_polyhedral=True)
    def iter_with_affine_core(
        n: Nat,
        iters: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        step = 0
        while step < iters:
            with region("affine_step"):
                for i in Fin[n]:
                    y[i] = 0.5 * y[i] + x[i]
            step += 1

    sched_na = Schedule(iter_with_affine_core)
    assert sched_na._is_lir_backed()
    lir_knl = sched_na._lir_schedule.kernel

    cands = find_affine_regions(lir_knl)
    assert any(c.region_id == "affine_step" for c in cands)
    core_cand = next(c for c in cands if c.region_id == "affine_step")
    outlined = outline_affine_region(lir_knl, core_cand, name="affine_step_lp")
    spec = specialize_region_with_loopy(
        outlined.regions["affine_step_lp"],
        transforms=[("split_iname", "i", 4)],
        target="c",
    )
    assert "affine_step_lp" in spec.code

    x_in = np.linspace(1.0, 4.0, 16, dtype=np.float64)
    y_hybrid = np.zeros(16, dtype=np.float64)
    res = execute_hybrid_lir_loopy(
        outlined,
        {"affine_step_lp": spec},
        {"n": 16, "iters": 3, "x": x_in, "y": y_hybrid},
    )
    assert res.backend_kind == "hybrid-lir-c99+loopy-c"

    y_ref = np.zeros(16, dtype=np.float64)
    for _ in range(3):
        y_ref = 0.5 * y_ref + x_in
    np.testing.assert_allclose(res.outputs["y"], y_ref, atol=1e-13, rtol=1e-13)


def test_native_c_variant_for_preserves_multidim_dim_tags_when_shape_is_none() -> None:
    """Polymorphic index-dtype variants must preserve 2D/3D rank when shape=None."""
    from loopty.backends.native_c import _array_arg_ndim

    (_m, _d) = dims("m d")

    @kernel
    def gather_2d(
        idx: Arr[Fin[_m], Fin[_n]],
        src: Arr[Fin[_n], Fin[_d], Real],
        out: Arr[Fin[_m], Fin[_d], Real],
    ):
        for i, j in out.dom:
            out[i, j] = src[idx[i], j]

    # Verify _array_arg_ndim preserves rank from dim_tags when arg.shape is None.
    import loopy as lp

    arg_3d = lp.GlobalArg(
        "mpole",
        dtype=np.float64,
        shape=None,
        dim_tags=("stride:auto", "stride:auto", "stride:1"),
    )
    assert _array_arg_ndim(arg_3d) == 3

    # Verify compile_c(strided=True) polymorphic int64 index variant works on 2D array.
    fn = Schedule(gather_2d).compile_c(strided=True)
    rng = np.random.default_rng(181)
    src = rng.standard_normal((12, 5))
    idx32 = np.array([0, 3, 7, 2], dtype=np.int32)
    idx64 = idx32.astype(np.int64)
    out32 = np.zeros((4, 5), dtype=np.float64)
    out64 = np.zeros((4, 5), dtype=np.float64)
    fn(idx=idx32, src=src, out=out32)
    fn(idx=idx64, src=src, out=out64)
    np.testing.assert_allclose(out32, src[idx32])
    np.testing.assert_allclose(out64, src[idx64])

