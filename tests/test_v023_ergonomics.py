# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Regression & differential tests for Loopty v0.23 ergonomics & compiler hints.

Covers:
1. LIR early-return lowering (`@kernel(non_polyhedral=True)`): scalar helpers,
   void early exits, nested loops/branches, heap-alloc cleanup before return,
   StageBundle composition, and OpenMP parallel-loop soundness rejection.
2. Dead-in-`Const`-branch array parameters (`Term.set_aside` proof) and
   pre-ISL boolean constant folding (`False | affine_guard -> affine_guard`).
3. Target-polymorphic `StageBundle.from_specs`, `StageSpec`, `specialize`,
   thread-safe bounded LRU `for_target(...)`, fallback, `DispatchBundle`
   integration, and public `.contract` / `.written_names` / `.param_names`.
4. `Schedule.with_compiler_hint(...)` / `CompilerQuirkSpec` on CPU (GCC/Clang)
   and CUDA (`nvcc`/`ptxas`) codegen + `QuirkReport.apply_best(...)`.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

import loopty
from loopty import (
    Arr,
    CompilerQuirkSpec,
    Const,
    DispatchBundle,
    DType,
    Fin,
    Nat,
    Real,
    Schedule,
    StageBundle,
    StageSpec,
    decided_facts,
    dims,
    kernel,
)
from loopty.backends.lower.generic import LoweringError
from loopty.ir.lir import (
    F64,
    I64,
    LIRFor,
    LIRKernel,
    LIRParam,
    LIRReturn,
    emit_c,
    verify_lir,
)
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.perf.quirks import (
    benchmark_quirks,
    c_ftz_daz,
    c_funroll_loops,
    c_ivdep_pragma,
    c_restrict_aligned,
    cuda_fast_math_safe,
    cuda_launch_bounds,
    cuda_restrict_ptrs,
    cuda_use_fast_math,
    extract_cuda_global_symbol,
    ptxas_cutlass_symbol,
    ptxas_maxrregcount,
)

# ---------------------------------------------------------------------------
# 1. LIR Early-Return Lowering (@kernel(non_polyhedral=True))
# ---------------------------------------------------------------------------


def test_lir_scalar_helper_early_return_differential() -> None:
    """Early ``return expr`` in scalar LIR helpers exits immediately."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def classify(v: Real) -> Real:
        if v < -2.0:
            return -10.0
        if v < 0.0:
            return -1.0
        if v == 0.0:
            return 0.0
        if v > 5.0:
            return 100.0
        return v * v + 1.0

    @kernel(non_polyhedral=True)
    def apply_classify(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], n: Nat):
        for i in range(n):
            y[i] = classify(x[i])

    low = lower_kernel_ast_to_lir(apply_classify)
    helper_c = emit_c(low.callees[0])
    assert "return (-(10.0));" in helper_c
    assert "__return__" not in helper_c

    compiled = Schedule(apply_classify, target="c").compile("c")
    sb = StageBundle({"apply": apply_classify}, name="early_ret_scalar_sb").compile()

    for xs in (
        np.array([], dtype=np.float64),
        np.array([-3.5, -0.5, 0.0, 2.0, 5.0, 9.0, -2.0], dtype=np.float64),
    ):
        y_ref = np.full_like(xs, np.nan)
        y_c = np.full_like(xs, np.nan)
        y_sb = np.full_like(xs, np.nan)
        apply_classify(xs, y_ref, len(xs))
        compiled(xs, y_c, len(xs))
        sb["apply"](xs, y_sb, len(xs))
        np.testing.assert_allclose(y_c, y_ref, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(y_sb, y_ref, rtol=0.0, atol=0.0)


def test_lir_early_return_inside_loop_and_void_early_exit() -> None:
    """Early ``return`` inside a loop and bare ``return`` in void LIR kernels."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def first_positive_idx(x: Arr[Fin[n], Real], n: Nat) -> np.int64:
        for i in range(n):
            if x[i] > 0.0:
                return i
        return -1

    @kernel(non_polyhedral=True)
    def find_and_store(
        x: Arr[Fin[n], Real], out: Arr[Fin[1], np.int64], n: Nat
    ):
        if n <= 0:
            out[0] = -2
            return
        out[0] = first_positive_idx(x, n)

    compiled = Schedule(find_and_store, target="c").compile("c")
    for xs in (
        np.array([], dtype=np.float64),
        np.array([-3.0, -1.0, 0.0], dtype=np.float64),
        np.array([-3.0, 0.0, 4.5, 9.0], dtype=np.float64),
    ):
        o_ref = np.array([-99], dtype=np.int64)
        o_got = np.array([-99], dtype=np.int64)
        find_and_store(xs, o_ref, len(xs))
        compiled(xs, o_got, len(xs))
        assert int(o_got[0]) == int(o_ref[0])


def test_lir_void_early_return_with_scratch_cleanup() -> None:
    """Early ``return`` in void LIR kernel frees dynamic body-local buffers cleanly."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def guarded_work(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], n: Nat):
        buf: Arr[Fin[n], Real]
        if n <= 1:
            if n == 1:
                y[0] = -x[0]
            return
        for i in range(n):
            buf[i] = x[i] * 2.0
        if buf[0] < 0.0:
            for i in range(n):
                y[i] = -buf[i]
            return
        for i in range(n):
            y[i] = buf[i] + 1.0

    low = lower_kernel_ast_to_lir(guarded_work)
    emitted_c = emit_c(low.kernel)
    # Dynamic body-local buffer must be freed on every early-return exit path.
    assert emitted_c.count("free(buf);") >= 2
    assert "return;" in emitted_c

    compiled = Schedule(guarded_work, target="c").compile("c")
    for xs in (
        np.array([], dtype=np.float64),
        np.array([7.0], dtype=np.float64),
        np.array([-2.0, 3.0, 4.0], dtype=np.float64),
        np.array([2.0, 3.0, 4.0], dtype=np.float64),
    ):
        y_ref = np.full_like(xs, np.nan)
        y_got = np.full_like(xs, np.nan)
        guarded_work(xs, y_ref, len(xs))
        compiled(xs, y_got, len(xs))
        np.testing.assert_allclose(y_got, y_ref, rtol=0.0, atol=0.0)


def test_lir_verify_rejects_return_inside_parallel_loop() -> None:
    """``verify_lir`` rejects ``LIRReturn`` inside an enclosing parallel loop."""
    knl = LIRKernel(
        name="bad_omp_ret",
        params=(LIRParam("x", F64, shape=(10,)), LIRParam("n", I64)),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=10,
                step=1,
                parallel=True,
                body=(LIRReturn(None),),
            ),
        ),
        return_type=None,
    )
    errs = verify_lir(knl)
    assert any("parallel" in e and "LIRReturn" in e for e in errs), errs


# ---------------------------------------------------------------------------
# 2. Dead-in-Const-Branch Array Parameters & Const Bool Folding
# ---------------------------------------------------------------------------


def test_dead_in_const_branch_array_param_accepted_and_unused_still_rejected() -> None:
    """Arrays dead solely due to ``Const`` pruning compile cleanly; unused ones fail."""
    n, m = dims("n m")

    @kernel
    def weighted_scale(
        x: Arr[Fin[n], Real],
        w: Arr[Fin[m], Real],
        y: Arr[Fin[n], Real],
        use_weights: Const[int] = 1,
    ):
        for i in y.dom:
            if use_weights == 1:
                y[i] = x[i] * w[0]
            else:
                y[i] = x[i] * 2.0

    s0 = Schedule(weighted_scale, target="c").specialize(use_weights=0)
    assert s0.term.set_aside == ("w",)
    assert not [f for f in decided_facts(s0.term) if f.status is Status.REFUTED]

    x = np.linspace(-3.0, 5.0, 17, dtype=np.float64)
    w_empty = np.empty(0, dtype=np.float64)
    for compiled in (
        s0.compile("c", verify_readback="strict"),
        s0.compile_c(),
        s0.compiled(),
        StageBundle({"ws": s0}, name="dead_const_arr_sb").compile()["ws"],
    ):
        y = np.full_like(x, np.nan)
        compiled(x, w_empty, y)
        np.testing.assert_allclose(y, 2.0 * x, rtol=0.0, atol=0.0)

    # Specialized with use_weights=1 uses w normally.
    k1 = weighted_scale.specialize(use_weights=1)
    s1 = Schedule(k1, target="c").assume(k1.m >= 1)
    assert s1.term.set_aside == ()
    fn1 = s1.compile("c", verify_readback="strict")
    y1 = np.full_like(x, np.nan)
    fn1(x, np.array([3.5]), y1)
    np.testing.assert_allclose(y1, 3.5 * x, rtol=0.0, atol=0.0)

    # Genuinely forgotten unused array params MUST still fail LoweringError.
    @kernel
    def forgotten(
        x: Arr[Fin[n], Real], unused: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
    ):
        for i in y.dom:
            y[i] = x[i]

    with pytest.raises(LoweringError, match="never read or written"):
        Schedule(forgotten, target="c").compile("c")

    @kernel
    def forgotten_with_const(
        x: Arr[Fin[n], Real],
        unused: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        scale: Const[int] = 2,
    ):
        for i in y.dom:
            y[i] = scale * x[i]

    with pytest.raises(LoweringError, match="never read or written"):
        Schedule(forgotten_with_const, target="c").specialize(scale=3).compile("c")


def test_const_bool_or_folding_before_isl_narrowing() -> None:
    """``(const_flag == 0) | affine_guard`` folds before ISL -> 0 REFUTED."""
    (n,) = dims("n")

    @kernel
    def guarded_shift(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        flag: Const[int] = 1,
    ):
        for i in y.dom:
            if (flag == 0) | (i + 1 < y.dom.size):
                y[i] = x[i + 1]
            else:
                y[i] = x[i]

    sp1 = guarded_shift.specialize(flag=1)
    ref1 = [f for f in decided_facts(sp1.term) if f.status is Status.REFUTED]
    assert not ref1, ref1

    fn1 = Schedule(sp1, target="c").compile("c", verify_readback="strict")
    for x in (
        np.array([], dtype=np.float64),
        np.array([4.0], dtype=np.float64),
        np.linspace(1.0, 17.0, 17, dtype=np.float64),
    ):
        y_ref = np.full_like(x, np.nan)
        y_got = np.full_like(x, np.nan)
        sp1(x, y_ref)
        fn1(x, y_got)
        np.testing.assert_allclose(y_got, y_ref, rtol=0.0, atol=0.0)

    # Also inside reduce_sum generator guard!
    @kernel
    def sum_guarded_shift(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        flag: Const[int] = 1,
    ):
        for i in y.dom:
            y[i] = loopty.reduce_sum(
                x[j + 1] for j in Fin[n] if (flag == 0) | (j + 1 < n)
            )

    sp_sum = sum_guarded_shift.specialize(flag=1)
    ref_sum = [f for f in decided_facts(sp_sum.term) if f.status is Status.REFUTED]
    assert not ref_sum, ref_sum


def test_lir_const_boolop_folding() -> None:
    """LIR lowers ``(const_flag == 0) or cond`` without dead disjuncts or branches."""
    (n,) = dims("n")

    @kernel(non_polyhedral=True)
    def lir_or_fold(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        n: Nat,
        flag: Const[int] = 1,
    ):
        for i in range(n):
            if (flag == 0) or (i + 1 < n):
                y[i] = x[i] + 1.0
            else:
                y[i] = -x[i]

    fn1 = Schedule(lir_or_fold.specialize(flag=1), target="c").compile("c")
    assert "false ||" not in fn1.c_source
    assert "0 ||" not in fn1.c_source

    fn0 = Schedule(lir_or_fold.specialize(flag=0), target="c").compile("c")
    # Static short-circuit eliminates the `else` branch completely.
    assert "(-(" not in fn0.c_source

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    y0 = np.full_like(x, np.nan)
    y1 = np.full_like(x, np.nan)
    fn0(x, y0, len(x))
    fn1(x, y1, len(x))
    np.testing.assert_allclose(y0, [2.0, 3.0, 4.0])
    np.testing.assert_allclose(y1, [2.0, 3.0, -3.0])


# ---------------------------------------------------------------------------
# 3. Target-Polymorphic StageBundle, StageSpec & Public Handle Properties
# ---------------------------------------------------------------------------


def test_stage_bundle_from_specs_specialize_for_target_and_public_props() -> None:
    """``StageBundle.from_specs``, ``for_target`` LRU cache, fallback, public props."""
    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def scale_k(x: Arr[Fin[n], T], y: Arr[Fin[n], T], factor: Const[int] = 2):
        for i in y.dom:
            y[i] = factor * x[i]

    @kernel
    def add_k(x: Arr[Fin[n], T], y: Arr[Fin[n], T]):
        for i in y.dom:
            y[i] = x[i] + 1.0

    bundle = StageBundle.from_specs(
        {
            "scale": StageSpec(scale_k, schedules={"c": "cpu_fast"}),
            "add": StageSpec(add_k, schedules={"c": lambda s: s}),
        },
        name="v023_poly_bundle",
        max_cache_entries=4,
    )

    c64 = bundle.for_target("c", dtype=np.float64, const_args={"factor": 4})
    c64_again = bundle.for_target("c", dtype=np.float64, const_args={"factor": 4})
    assert c64 is c64_again
    assert c64.target == "c"
    assert c64.cc_invocations in (0, 1)
    assert bundle.cache_stats()["hits"] == 1
    assert bundle.cache_stats()["misses"] == 1

    x = np.linspace(-2.0, 2.0, 19, dtype=np.float64)
    tmp = np.full_like(x, np.nan)
    out = np.full_like(x, np.nan)
    c64["scale"](x, tmp)
    c64["add"](tmp, out)
    np.testing.assert_allclose(out, 4.0 * x + 1.0, rtol=1e-14, atol=1e-14)

    # float32 specialization
    c32 = bundle.for_target("c", dtype=np.float32, const_args={"factor": 3})
    x32 = x.astype(np.float32)
    t32 = np.full_like(x32, np.nan)
    o32 = np.full_like(x32, np.nan)
    c32["scale"](x32, t32)
    c32["add"](t32, o32)
    np.testing.assert_allclose(o32, 3.0 * x32 + 1.0, rtol=1e-6, atol=1e-6)

    # OpenCL without queue raises unless allow_fallback=True
    with pytest.raises(RuntimeError, match="pyopencl"):
        bundle.for_target("opencl", dtype=np.float64, const_args={"factor": 2})

    fb = bundle.for_target(
        "opencl",
        dtype=np.float64,
        const_args={"factor": 2},
        allow_fallback=True,
        fallback_order=("c",),
    )
    assert fb.target == "c"

    # Public read-only inspection properties (zero private _* probing needed)
    h = c64["scale"]
    assert h.written_names == frozenset({"y"})
    assert h.param_names == ("x", "y")
    assert hasattr(h, "contract")

    # Also check NativeCKernel public properties
    nat_fn = Schedule(add_k.specialize(T=np.float64), target="c").compile_c()
    assert nat_fn.written_names == frozenset({"y"})
    assert nat_fn.param_names == ("x", "y")
    assert nat_fn.contract is not None

    # DispatchBundle wrapping a specialized StageBundle
    spec_sb = bundle.specialize(T=np.float64, factor=5)
    disp = DispatchBundle(
        spec_sb, targets=("opencl", "c"), fallback_order=("c",), stage_name="scale"
    )
    out_d = np.full_like(x, np.nan)
    disp(x, out_d)
    np.testing.assert_allclose(out_d, 5.0 * x, rtol=1e-14, atol=1e-14)

    cleared = bundle.clear_cache(reset_stats=True)
    assert cleared >= 2
    assert bundle.cache_stats()["cache_size"] == 0


# ---------------------------------------------------------------------------
# 4. Schedule.with_compiler_hint(...) / CompilerQuirkSpec (CPU & CUDA)
# ---------------------------------------------------------------------------


def test_schedule_with_compiler_hint_cpu_and_validation() -> None:
    """CPU compiler hints emit expected C99 pragmas/flags, parity, & provenance."""
    (n,) = dims("n")

    @kernel
    def saxpy_hint(
        a: np.float32,
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            y[i] = a * x[i] + y[i]

    base = Schedule(saxpy_hint, target="c")
    assert base.compiler_hints == ()

    # Target mismatch rejected cleanly
    with pytest.raises(ValueError, match="targets 'cuda'"):
        base.with_compiler_hint(ptxas_cutlass_symbol)

    # fp_relaxed rejected unless allow_fp_relaxed=True
    with pytest.raises(ValueError, match="allow_fp_relaxed=True"):
        base.with_compiler_hint(c_ftz_daz)

    hinted = base.with_compiler_hint(
        c_ivdep_pragma,
        c_restrict_aligned(64),
        "c_funroll_loops",
    )
    # Original schedule stays immutable
    assert base.compiler_hints == ()
    assert len(hinted.compiler_hints) == 3
    assert all(isinstance(h, CompilerQuirkSpec) for h in hinted.compiler_hints)

    c_src = loopty.emit_code(hinted)
    assert "#pragma GCC ivdep" in c_src
    assert "__builtin_assume_aligned" in c_src

    # Compile via both Schedule.compile("c") and Schedule.compile_c()
    fn_loopy = hinted.compile("c", verify_readback="strict")
    assert "-funroll-loops" in fn_loopy.compile_flags
    assert "quirk:c:pragma:c_ivdep_pragma" in fn_loopy.evidence
    assert "quirk:c:compiler_flag:c_funroll_loops" in fn_loopy.evidence

    fn_native = hinted.compile_c()
    assert "-funroll-loops" in fn_native.compile_flags

    x = np.linspace(-2.0, 2.0, 33, dtype=np.float32)
    y0 = np.linspace(1.0, 3.0, 33, dtype=np.float32)
    y_ref = y0.copy()
    saxpy_hint(np.float32(2.5), x, y_ref)
    for fn in (fn_loopy, fn_native):
        y_got = y0.copy()
        fn(np.float32(2.5), x, y_got)
        np.testing.assert_allclose(y_got, y_ref, rtol=1e-6, atol=1e-6)

    # Microbenchmark harness + QuirkReport.apply_best
    report = benchmark_quirks(
        base,
        {"a": np.float32(2.5), "x": x, "y": y0.copy()},
        quirks=(c_ivdep_pragma, c_funroll_loops),
        min_speedup=0.0,
        warmup=1,
        reps=2,
    )
    assert report.best is not None
    applied = report.apply_best(base)
    assert report.best.quirk in applied.compiler_hints


def test_schedule_with_compiler_hint_cuda_codegen() -> None:
    """CUDA compiler hints emit cutlass symbol, launch bounds, restrict, & flags."""
    (n,) = dims("n")

    @kernel
    def vadd_cu(
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
        z: Arr[Fin[n], np.float32],
    ):
        for i in z.dom:
            z[i] = x[i] + y[i]

    base_cu = Schedule(vadd_cu, target="cuda:sm_80")
    with pytest.raises(ValueError, match="targets 'c'"):
        base_cu.with_compiler_hint(c_ivdep_pragma)
    with pytest.raises(ValueError, match="allow_fp_relaxed=True"):
        base_cu.with_compiler_hint(cuda_use_fast_math)

    hinted_cu = base_cu.with_compiler_hint(
        ptxas_cutlass_symbol,
        cuda_launch_bounds(128, 2),
        cuda_restrict_ptrs,
        ptxas_maxrregcount(64),
        cuda_fast_math_safe,
    )
    src_cu = loopty.emit_code(hinted_cu)
    assert extract_cuda_global_symbol(src_cu) == "cutlass_vadd_cu"
    assert "__launch_bounds__(128, 2)" in src_cu
    assert "__restrict__" in src_cu

    from loopty.ir.compiler_hints import collect_compiler_hint_cflags

    cflags = collect_compiler_hint_cflags(hinted_cu.compiler_hints, target="cuda")
    assert "-maxrregcount=64" in cflags
    assert "--extra-device-vectorization" in cflags
    assert "-ftz=false" in cflags

    # Opt-in fp_relaxed CUDA hint
    relaxed_cu = base_cu.with_compiler_hint(cuda_use_fast_math, allow_fp_relaxed=True)
    assert "-use_fast_math" in collect_compiler_hint_cflags(
        relaxed_cu.compiler_hints, target="cuda"
    )
