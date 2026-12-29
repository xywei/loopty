# SPDX-License-Identifier: MIT
"""End-to-end tests & cold-compile benchmark for Loopty v0.20 Pilot 2.

Covers:
1. Multi-kernel ``StageBundle`` (1 ``cc`` call for a 10-kernel FMM-like stage
   vs 10 separate ``Schedule.compile()`` calls, disk cache, unified ``CallPlan``
   bounds/overlap checks including ``AOTExternalCFunc``s, ``loopty_arena_t``
   workspace, and ``weakref.ref`` zero-array-retention verification).
2. ``@loopty.stage`` multi-region authoring (pack -> polyhedral matvec ->
   ``@loopty.foreign`` -> unpack in 1 ``.so`` and 1 Python call with Step-5
   inner contracts).
3. Thread-private ``local_scratch(shape, dtype)`` inside
   ``#pragma omp parallel for`` (zero ``malloc``, stack-allocated).
4. ``break``, ``continue``, and short-circuit ``if`` in ``LIRFrontend``
   (skipping ``1 / sqrt(r2)`` for ``r2 <= 1e-28`` without ``NaN`` and early
   ``break`` stopping work immediately).
5. Generic ``Real | Complex`` (``DType(..., kind="real_or_complex")``) in
   ``LIR`` / ``LIRFrontend`` across ``f64``, ``c128``, and ``c64`` with
   ``+``, ``-``, ``*``, ``/``, ``real``, ``imag``, ``conj``, ``abs``.
6. Trace-time rejection of unbound ``Fin[d]`` element/scalar bounds.
"""

from __future__ import annotations

import gc
import math
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Int,
    LIRBreak,
    LIRContinue,
    LIRSchedule,
    NonPolyhedralError,
    Real,
    Schedule,
    StageBundle,
    TraceError,
    dims,
    foreign,
    kernel,
    local_scratch,
    reduce_sum,
    stage,
)
from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule
from loopty.backends.c_cache import clear_c_cache_memory
from loopty.ir.lir import (
    F64,
    I64,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRParam,
    LIRStore,
    LIRVar,
    verify_lir,
)
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir


def _make_external_scale_module() -> AOTExternalCModule:
    c_src = r"""
void ext_affine_scale(int64_t n, double alpha, const double *x, double *out) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = alpha * x[i] + 0.25;
    }
}
"""
    fn = AOTExternalCFunc(
        name="ext_affine_scale",
        arg_names=("n", "alpha", "x", "out"),
        arg_dtypes=("i64", "f64", "const f64*", "f64*"),
    )
    return AOTExternalCModule(
        name="pilot2_ext_scale",
        c_source=c_src,
        functions=(fn,),
    )


# ---------------------------------------------------------------------------
# 1. StageBundle: 10-Kernel FMM-Like Stage (1 cc call vs 10 compiles)
# ---------------------------------------------------------------------------


def test_stage_bundle_10_kernels_cold_compile_speedup_parity_and_gc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """10-kernel FMM-like stage compiles in 1 cc call vs 10 separate compiles."""
    m, n = dims("m n")

    @kernel
    def fmm_pack(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] * 1.5

    @kernel
    def fmm_matvec(
        w: Arr[Fin[m], Fin[n], Real],
        x: Arr[Fin[n], Real],
        y: Arr[Fin[m], Real],
    ) -> None:
        for i in Fin[m]:
            y[i] = reduce_sum(w[i, j] * x[j] for j in Fin[n])

    @kernel
    def fmm_p2m(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            y[i] = x[i] + 0.5

    @kernel
    def fmm_m2m(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            y[i] = x[i] * 0.75 + 0.1

    @kernel
    def fmm_m2l(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            y[i] = x[i] * 0.5 - 0.2

    @kernel
    def fmm_l2l(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            y[i] = x[i] * 1.25

    @kernel
    def fmm_l2p(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            y[i] = x[i] + 1.0

    @kernel
    def fmm_unpack(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] * 2.0 - 0.5

    ext_mod = _make_external_scale_module()

    @foreign(
        symbol="ext_affine_scale",
        library=ext_mod,
        reads=("x",),
        writes=("out",),
        thread_safe=True,
    )
    def ffi_scale(
        n: Int, alpha: Real, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ) -> None: ...

    @kernel(non_polyhedral=True)
    def fmm_ffi_step(
        n: Int,
        alpha: Real,
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        ffi_scale(n, alpha, x, out)

    @kernel
    def fmm_residual(
        a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ) -> None:
        for i in Fin[n]:
            out[i] = a[i] - b[i]

    poly_schedules = {
        "pack": Schedule(fmm_pack),
        "matvec": Schedule(fmm_matvec),
        "p2m": Schedule(fmm_p2m),
        "m2m": Schedule(fmm_m2m),
        "m2l": Schedule(fmm_m2l),
        "l2l": Schedule(fmm_l2l),
        "l2p": Schedule(fmm_l2p),
        "unpack": Schedule(fmm_unpack),
        "residual": Schedule(fmm_residual),
    }

    # --- Cold baseline: 10 separate compilations (fresh isolated cache dir) ---
    separate_cache = tmp_path / "cache_separate"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(separate_cache))
    clear_c_cache_memory()

    t_sep_0 = time.perf_counter()
    sep_compiled = {
        k: s.compile(openmp=False, native=False)
        for k, s in poly_schedules.items()
    }
    sep_compiled["ffi_step"] = LIRSchedule(
        lower_kernel_ast_to_lir(fmm_ffi_step).kernel
    ).compile(openmp=False, native=False)
    t_sep_ms = (time.perf_counter() - t_sep_0) * 1000.0

    # --- StageBundle: ALL 10 kernels + external module in 1 cc call ---
    bundle_cache = tmp_path / "cache_bundle"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(bundle_cache))
    clear_c_cache_memory()

    stages_map: dict[str, object] = {
        **poly_schedules,
        "ffi_step": LIRSchedule(lower_kernel_ast_to_lir(fmm_ffi_step).kernel),
        "ffi_direct": ffi_scale,
    }
    bundle = StageBundle.from_stages(
        stages_map,
        name="fmm_10_stage",
        external_modules=(ext_mod,),
        arena_bytes=4096,
        openmp=False,
        native=False,
    )
    t_bun_0 = time.perf_counter()
    compiled = bundle.compile()
    t_bun_ms = (time.perf_counter() - t_bun_0) * 1000.0

    assert compiled.cc_invocations == 1
    assert not compiled.cache_hit
    assert compiled.so_path.is_file()
    speedup = t_sep_ms / max(t_bun_ms, 1e-6)
    print(
        f"\n[Cold-Compile Benchmark] 10 separate compiles: {t_sep_ms:.1f} ms vs "
        f"StageBundle (1 cc call): {t_bun_ms:.1f} ms -> {speedup:.2f}x speedup"
    )
    assert t_bun_ms < t_sep_ms, (
        f"Expected StageBundle ({t_bun_ms:.1f} ms) faster than 10 separate "
        f"compiles ({t_sep_ms:.1f} ms)"
    )

    # Warm reload from disk cache (after clearing memory cache): 0 cc calls!
    clear_c_cache_memory()
    compiled_warm = bundle.compile()
    assert compiled_warm.cc_invocations == 0
    assert compiled_warm.cache_hit
    assert compiled_warm.cache_tier == "disk"

    # Numerical parity across pack -> matvec -> ffi_step -> unpack -> residual
    rng = np.random.default_rng(42)
    N = 32
    x = rng.standard_normal(N)
    w = rng.standard_normal((N, N))
    packed = np.empty(N, dtype=np.float64)
    mv_out = np.empty(N, dtype=np.float64)
    ffi_out = np.empty(N, dtype=np.float64)
    unpacked = np.empty(N, dtype=np.float64)
    ext_out = np.empty(N, dtype=np.float64)
    res_out = np.empty(N, dtype=np.float64)

    compiled["pack"](x=x, out=packed)
    compiled["matvec"](w=w, x=packed, y=mv_out)
    compiled["ffi_step"](n=N, alpha=3.0, x=mv_out, out=ffi_out)
    compiled["unpack"](x=ffi_out, out=unpacked)
    compiled["ext_affine_scale"](n=N, alpha=3.0, x=mv_out, out=ext_out)
    compiled["residual"](a=ffi_out, b=ext_out, out=res_out)

    expected_packed = x * 1.5
    expected_mv = w @ expected_packed
    expected_ffi = 3.0 * expected_mv + 0.25
    expected_unpacked = expected_ffi * 2.0 - 0.5

    rel_err = float(np.max(np.abs(unpacked - expected_unpacked))) / max(
        1.0, float(np.max(np.abs(expected_unpacked)))
    )
    assert rel_err <= 1e-14
    assert float(np.max(np.abs(res_out))) <= 1e-14

    # Also verify bit-exact parity against separately compiled kernels!
    sep_packed = np.empty(N, dtype=np.float64)
    sep_mv = np.empty(N, dtype=np.float64)
    sep_ffi = np.empty(N, dtype=np.float64)
    sep_unpacked = np.empty(N, dtype=np.float64)
    sep_compiled["pack"](x=x, out=sep_packed)
    sep_compiled["matvec"](w=w, x=sep_packed, y=sep_mv)
    sep_compiled["ffi_step"](n=N, alpha=3.0, x=sep_mv, out=sep_ffi)
    sep_compiled["unpack"](x=sep_ffi, out=sep_unpacked)
    assert float(np.max(np.abs(unpacked - sep_unpacked))) <= 1e-14

    # CallPlan bounds / extent / overlap rejection on BOTH LIR and External C!
    with pytest.raises((ValueError, TypeError)):
        compiled["pack"](x=x, out=np.empty(N + 3, dtype=np.float64))
    with pytest.raises(ValueError, match="share storage|overlap|alias"):
        compiled["pack"](x=packed, out=packed)
    with pytest.raises(ValueError, match="overlap|alias"):
        compiled["ext_affine_scale"](n=N, alpha=2.0, x=ext_out, out=ext_out)
    with pytest.raises(ValueError, match="contiguous"):
        compiled["ext_affine_scale"](
            n=N // 2, alpha=2.0, x=mv_out[::2], out=ext_out[: N // 2]
        )

    # Arena creation backed by the bundle's single .so
    arena = compiled.create_arena(use_static=True)
    assert arena.capacity == 4096
    p1 = arena.alloc(100, alignment=64)
    p2 = arena.alloc(64, alignment=64)
    assert p1 is not None and p2 is not None
    assert (p2 - p1) == 128
    assert arena.used == 192
    arena.reset()
    assert arena.used == 0
    assert arena.peak == 192

    # Zero user array retention verified by weakref.ref + gc.collect()!
    a_tmp = np.ones(N, dtype=np.float64)
    b_tmp = np.zeros(N, dtype=np.float64)
    w_a = weakref.ref(a_tmp)
    w_b = weakref.ref(b_tmp)

    bound_pack = compiled["pack"].bind(x=a_tmp, out=b_tmp)
    bound_pack()
    assert float(np.max(np.abs(b_tmp - 1.5))) <= 1e-14

    bound_ext = compiled["ext_affine_scale"].bind(
        n=N, alpha=2.0, x=a_tmp, out=b_tmp
    )
    bound_ext()
    assert float(np.max(np.abs(b_tmp - 2.25))) <= 1e-14

    del bound_pack, bound_ext, a_tmp, b_tmp
    gc.collect()
    assert w_a() is None, "StageBundle leaked strong reference to bound input array"
    assert w_b() is None, "StageBundle leaked strong reference to bound output array"


# ---------------------------------------------------------------------------
# 2. @loopty.stage Multi-Region Authoring (1 .so, 1 Python call, Step-5)
# ---------------------------------------------------------------------------


def test_at_stage_pack_poly_foreign_unpack_single_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """@loopty.stage composes pack -> polyhedral -> foreign -> unpack in 1 .so."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "stage_cache"))
    clear_c_cache_memory()

    n = dims("n")[0]
    ext_mod = _make_external_scale_module()

    @foreign(
        symbol="ext_affine_scale",
        library=ext_mod,
        reads=("x",),
        writes=("out",),
        thread_safe=True,
    )
    def ext_scale(
        n: Int, alpha: Real, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ) -> None: ...

    @kernel
    def poly_matvec(
        w: Arr[Fin[n], Fin[n], Real],
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            y[i] = reduce_sum(w[i, j] * x[j] for j in Fin[n])

    @stage(openmp=False, native=False)
    def fused_fmm_operator(
        x: Arr[Fin[n], Real],
        w: Arr[Fin[n], Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        packed: Arr[Fin[n], Real]
        mv: Arr[Fin[n], Real]
        scaled: Arr[Fin[n], Real]
        for i in Fin[n]:
            packed[i] = x[i] * 2.0  # noqa: F821
        poly_matvec(w, packed, mv)  # noqa: F821
        ext_scale(n, 0.5, mv, scaled)  # noqa: F821
        for i in Fin[n]:
            out[i] = scaled[i] + 1.0  # noqa: F821

    # Shared workspace arena plan across the stage's local buffers
    plan = fused_fmm_operator.arena_plan(sizes={"n": 16})
    assert plan.arena_bytes >= 3 * 16 * 8

    compiled = fused_fmm_operator.compile()
    assert compiled.cc_invocations == 1
    assert "fused_fmm_operator" in compiled.inner_contract_reports

    rng = np.random.default_rng(7)
    N = 16
    x = rng.standard_normal(N)
    w = rng.standard_normal((N, N))
    out = np.zeros(N, dtype=np.float64)

    # Execute the entire 4-step pipeline in ONE Python call!
    compiled(x=x, w=w, out=out)

    expected = (0.5 * (w @ (x * 2.0)) + 0.25) + 1.0
    assert float(np.max(np.abs(out - expected))) <= 1e-14

    # Verify weakref GC on stage .bind(...)
    x_tmp = x.copy()
    w_tmp = w.copy()
    o_tmp = np.zeros(N, dtype=np.float64)
    rx, ro = weakref.ref(x_tmp), weakref.ref(o_tmp)
    bound = compiled.bind(x=x_tmp, w=w_tmp, out=o_tmp)
    bound()
    assert float(np.max(np.abs(o_tmp - expected))) <= 1e-14
    del bound, x_tmp, w_tmp, o_tmp
    gc.collect()
    assert rx() is None and ro() is None


# ---------------------------------------------------------------------------
# 3. Thread-Private local_scratch(shape, dtype) Inside #pragma omp parallel for
# ---------------------------------------------------------------------------


def test_local_scratch_thread_private_openmp_parallel_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """local_scratch lowers to stack LIRAlloc(PRIVATE) safe inside OpenMP."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "scratch_cache"))
    clear_c_cache_memory()

    n = dims("n")[0]

    @kernel(non_polyhedral=True)
    def poly_eval_with_scratch(
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
        deg: Const[int] = 6,
    ) -> None:
        for i in Fin[n]:
            buf = local_scratch((deg,), float)
            xi = x[i]
            p = 1.0
            for k in range(deg):
                buf[k] = p
                p = p * xi
            acc = 0.0
            for k in range(deg):
                acc += buf[k] * (k + 1.0)
            out[i] = acc

    lowered = lower_kernel_ast_to_lir(poly_eval_with_scratch)
    sched = LIRSchedule(lowered.kernel).parallelize_disjoint("i")
    c_src = sched.emit_c(openmp=True)

    assert "#pragma omp parallel for" in c_src
    assert "double buf[6];" in c_src
    assert "malloc" not in c_src

    compiled = sched.compile(openmp=True, native=False)
    rng = np.random.default_rng(123)
    x = rng.uniform(-0.8, 0.8, size=512)
    out = np.zeros_like(x)
    compiled(x=x, out=out)

    expected = sum((k + 1.0) * (x**k) for k in range(6))
    assert float(np.max(np.abs(out - expected))) <= 1e-14


# ---------------------------------------------------------------------------
# 4. break, continue, and Short-Circuit if in LIRFrontend
# ---------------------------------------------------------------------------


def test_lir_break_continue_and_short_circuit_if(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short-circuit if skips 1/sqrt(0) without NaN; break halts search early."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cf_cache"))
    clear_c_cache_memory()

    n = dims("n")[0]

    @kernel(non_polyhedral=True)
    def yukawa_near_skip_self(
        px: Arr[Fin[n], Real],
        py: Arr[Fin[n], Real],
        q: Arr[Fin[n], Real],
        kappa: Real,
        out: Arr[Fin[n], Real],
        eval_count: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            acc = 0.0
            cnt = 0
            xi = px[i]
            yi = py[i]
            for j in Fin[n]:
                dx = xi - px[j]
                dy = yi - py[j]
                r2 = dx * dx + dy * dy
                if r2 <= 1e-28:
                    continue
                r = math.sqrt(r2)
                acc += math.exp(-kappa * r) / r * q[j]
                cnt += 1
            out[i] = acc
            eval_count[i] = cnt

    @kernel(non_polyhedral=True)
    def early_break_search(
        vals: Arr[Fin[n], Real],
        thresh: Real,
        first_idx: Arr[Fin[1], Int],
        steps_taken: Arr[Fin[1], Int],
    ) -> None:
        found = -1
        steps = 0
        for i in Fin[n]:
            steps += 1
            if vals[i] > thresh:
                found = i
                break
        first_idx[0] = found
        steps_taken[0] = steps

    # Emit C and confirm real control flow (`if`, `continue`, `break`)
    c_yukawa = LIRSchedule(
        lower_kernel_ast_to_lir(yukawa_near_skip_self).kernel
    ).emit_c(openmp=False)
    assert "continue;" in c_yukawa
    assert "if (" in c_yukawa

    c_break = LIRSchedule(
        lower_kernel_ast_to_lir(early_break_search).kernel
    ).emit_c(openmp=False)
    assert "break;" in c_break

    bundle = StageBundle(
        {
            "yukawa": yukawa_near_skip_self,
            "search": early_break_search,
        },
        name="cf_bundle",
        openmp=False,
        native=False,
    ).compile()
    assert bundle.cc_invocations == 1

    # Self-interaction (r2 == 0) is skipped cleanly -> zero NaNs, N-1 evals/row!
    rng = np.random.default_rng(99)
    N = 24
    px = rng.uniform(0.0, 2.0, size=N)
    py = rng.uniform(0.0, 2.0, size=N)
    q = rng.standard_normal(N)
    out = np.zeros(N, dtype=np.float64)
    counts = np.zeros(N, dtype=np.int64)
    kappa = 1.3
    bundle["yukawa"](px=px, py=py, q=q, kappa=kappa, out=out, eval_count=counts)

    assert np.all(np.isfinite(out))
    assert np.all(counts == N - 1)
    dx = px[:, None] - px[None, :]
    dy = py[:, None] - py[None, :]
    r2 = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(r2)
        kern = np.where(r2 > 1e-28, np.exp(-kappa * r) / r, 0.0)
    expected = kern @ q
    assert float(np.max(np.abs(out - expected))) <= 1e-14

    # Early break stops right at index 5 without scanning remaining 94 elements!
    vals = np.linspace(0.0, 10.0, 100)
    first_idx = np.zeros(1, dtype=np.int64)
    steps_taken = np.zeros(1, dtype=np.int64)
    bundle["search"](
        vals=vals, thresh=0.45, first_idx=first_idx, steps_taken=steps_taken
    )
    expected_idx = int(np.argmax(vals > 0.45))
    assert int(first_idx[0]) == expected_idx
    assert int(steps_taken[0]) == expected_idx + 1

    # Verify verify_lir rejects invalid break/continue placements
    bad_outside = LIRKernel(
        name="bad_break",
        params=(LIRParam("x", F64, (LIRConst(4, I64),)),),
        body=(LIRBreak(),),
    )
    assert any("outside of an enclosing loop" in e for e in verify_lir(bad_outside))

    bad_cont = LIRKernel(
        name="bad_cont",
        params=(LIRParam("x", F64, (LIRConst(4, I64),)),),
        body=(LIRContinue(),),
    )
    assert any("outside of an enclosing loop" in e for e in verify_lir(bad_cont))

    bad_par_break = LIRKernel(
        name="bad_par_break",
        params=(LIRParam("x", F64, (LIRConst(4, I64),)),),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=4,
                parallel=True,
                body=(
                    LIRStore("x", (LIRVar("i", I64),), LIRConst(1.0, F64)),
                    LIRBreak(),
                ),
            ),
        ),
    )
    assert any("parallel LIRFor" in e for e in verify_lir(bad_par_break))

    # Plain @kernel (without non_polyhedral=True) refuses break/continue loudly
    with pytest.raises(NonPolyhedralError):

        @kernel
        def _bad_plain_break(x: Arr[Fin[n], Real]) -> None:
            for i in Fin[n]:
                if i > 2:
                    break
                x[i] = 1.0

        _ = _bad_plain_break.term


# ---------------------------------------------------------------------------
# 5. Generic Real | Complex (f64 / c128 / c64) in LIR / LIRFrontend
# ---------------------------------------------------------------------------


def test_generic_real_and_complex_lir_kernel_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single generic T = DType('T', kind='real_or_complex') LIR kernel."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "complex_cache"))
    clear_c_cache_memory()

    n = dims("n")[0]
    T = DType("T", kind="real_or_complex")

    @kernel(non_polyhedral=True)
    def generic_hermitian_op(
        a: Arr[Fin[n], T],
        b: Arr[Fin[n], T],
        out: Arr[Fin[n], T],
        mags: Arr[Fin[n], Real],
        real_parts: Arr[Fin[n], Real],
        imag_parts: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            tmp = local_scratch((2,), T)
            tmp[0] = a[i] + b[i]
            tmp[1] = a[i] - b[i]
            prod = tmp[0] * tmp[1].conjugate()
            quot = prod / (b[i] + 2.5)
            out[i] = quot
            mags[i] = abs(quot)
            real_parts[i] = quot.real
            imag_parts[i] = quot.imag

    k_f64 = generic_hermitian_op.specialize(T=np.float64)
    k_c128 = generic_hermitian_op.specialize(T=np.complex128)
    k_c64 = generic_hermitian_op.specialize(T=np.complex64)

    bundle = StageBundle(
        {"op_f64": k_f64, "op_c128": k_c128, "op_c64": k_c64},
        name="generic_rc_bundle",
        openmp=False,
        native=False,
    ).compile()
    assert bundle.cc_invocations == 1
    assert "_Complex" not in bundle.c_source  # portable split (re, im) lowering

    rng = np.random.default_rng(2026)
    N = 32

    # f64 parity
    af = rng.uniform(0.5, 2.0, size=N)
    bf = rng.uniform(0.5, 2.0, size=N)
    of = np.zeros(N, dtype=np.float64)
    mf = np.zeros(N, dtype=np.float64)
    rf = np.zeros(N, dtype=np.float64)
    imf = np.zeros(N, dtype=np.float64)
    bundle["op_f64"](
        a=af, b=bf, out=of, mags=mf, real_parts=rf, imag_parts=imf
    )
    exp_f = ((af + bf) * (af - bf)) / (bf + 2.5)
    assert float(np.max(np.abs(of - exp_f))) <= 1e-14
    assert float(np.max(np.abs(mf - np.abs(exp_f)))) <= 1e-14
    assert float(np.max(np.abs(rf - exp_f))) <= 1e-14
    assert float(np.max(np.abs(imf))) <= 1e-14

    # c128 parity
    ac = rng.uniform(0.5, 2.0, size=N) + 1j * rng.uniform(-1.5, 1.5, size=N)
    bc = rng.uniform(0.5, 2.0, size=N) + 1j * rng.uniform(-1.5, 1.5, size=N)
    oc = np.zeros(N, dtype=np.complex128)
    mc = np.zeros(N, dtype=np.float64)
    rc = np.zeros(N, dtype=np.float64)
    imc = np.zeros(N, dtype=np.float64)
    bundle["op_c128"](
        a=ac, b=bc, out=oc, mags=mc, real_parts=rc, imag_parts=imc
    )
    exp_c = ((ac + bc) * np.conj(ac - bc)) / (bc + 2.5)
    assert float(np.max(np.abs(oc - exp_c))) <= 1e-14
    assert float(np.max(np.abs(mc - np.abs(exp_c)))) <= 1e-14
    assert float(np.max(np.abs(rc - exp_c.real))) <= 1e-14
    assert float(np.max(np.abs(imc - exp_c.imag))) <= 1e-14

    # c64 parity
    ac32 = ac.astype(np.complex64)
    bc32 = bc.astype(np.complex64)
    oc32 = np.zeros(N, dtype=np.complex64)
    mc32 = np.zeros(N, dtype=np.float64)
    rc32 = np.zeros(N, dtype=np.float64)
    imc32 = np.zeros(N, dtype=np.float64)
    bundle["op_c64"](
        a=ac32, b=bc32, out=oc32, mags=mc32, real_parts=rc32, imag_parts=imc32
    )
    exp_c32 = ((ac32 + bc32) * np.conj(ac32 - bc32)) / (bc32 + np.float32(2.5))
    assert float(np.max(np.abs(oc32 - exp_c32))) <= 1e-5


# ---------------------------------------------------------------------------
# 6. Trace-Time Unbound Fin[d] Rejection (Soundness Blind Spot)
# ---------------------------------------------------------------------------


def test_trace_time_unbound_fin_bound_rejection() -> None:
    """Unbound Fin[n_ch_d] element/scalar bounds fail immediately at trace time."""
    n, m, n_ch_d = dims("n m n_ch_d")

    # 1. Exact octree_link_parents_kernel bug: Arr[Fin[n], Fin[n_ch_d]]
    @kernel
    def bad_octree_link(
        child_octant: Arr[Fin[n], Fin[n_ch_d]],
        out: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            out[i] = child_octant[i]

    with pytest.raises(TraceError, match="n_ch_d"):
        _ = bad_octree_link.term

    # 2. Distinct[Fin[n_ch_d]] with unbound dim
    @kernel
    def bad_distinct_unbound(
        idx: Arr[Fin[n], Distinct[Fin[n_ch_d]]],
        out: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            out[i] = idx[i]

    with pytest.raises(TraceError, match="n_ch_d"):
        _ = bad_distinct_unbound.term

    # 3. Scalar parameter with unbound Fin[n_ch_d]
    @kernel
    def bad_scalar_fin(
        slot: Fin[n_ch_d],
        out: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            out[i] = slot

    with pytest.raises(TraceError, match="n_ch_d"):
        _ = bad_scalar_fin.term

    # 4. Non-polyhedral LIR kernel with unbound Fin[n_ch_d]
    @kernel(non_polyhedral=True)
    def bad_non_poly_fin(
        child_octant: Arr[Fin[n], Fin[n_ch_d]],
        out: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            out[i] = child_octant[i]

    with pytest.raises(TraceError, match="n_ch_d"):
        lower_kernel_ast_to_lir(bad_non_poly_fin)

    # 5. Properly bound Fin[8], Fin[m] (from another array), and Fin[n_ch] (scalar)
    @kernel
    def ok_constant_fin(
        child_octant: Arr[Fin[n], Fin[8]],
        out: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            out[i] = child_octant[i]

    assert ok_constant_fin.term.name == "ok_constant_fin"

    @kernel
    def ok_array_bound_fin(
        idx: Arr[Fin[n], Fin[m]],
        table: Arr[Fin[m], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            out[i] = table[idx[i]]

    assert ok_array_bound_fin.term.name == "ok_array_bound_fin"

    @kernel
    def ok_scalar_bound_fin(
        n_ch: Int,
        child_octant: Arr[Fin[n], Fin[n_ch]],  # noqa: F821
        out: Arr[Fin[n], Int],
    ) -> None:
        for i in Fin[n]:
            out[i] = child_octant[i]

    assert ok_scalar_bound_fin.term.name == "ok_scalar_bound_fin"

    # Verify top-level lazy exports
    assert loopty.StageBundle is StageBundle
    assert loopty.stage is stage
    assert loopty.local_scratch is local_scratch
