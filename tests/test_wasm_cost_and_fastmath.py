"""Tests for Wasm SIMD128/Relaxed-SIMD cost-model profiles & exactness fast-math."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

import loopty
from loopty import (
    Arr,
    Const,
    Fin,
    MathPolicy,
    Schedule,
    dims,
    freestanding_math_preamble,
    kernel,
    math_policy_for,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.backends.fast_math import (
    c_compiler_flags,
    fast_math_facts,
    fp_contract_pragma,
    opencl_fp_pragma,
)
from loopty.backends.lower import lower, lower_generic
from loopty.math import cos, exp, exp2, sin, tanh
from loopty.perf.tools import (
    CostModelReport,
    DeviceProfile,
    analyze_schedule,
    assert_perf_budget,
    rank_schedules,
)
from loopty.verify.isl_reading import declining

lp = pytest.importorskip("loopy")

M, K, P, N = dims("M K P N")


# {{{ Test kernels


@kernel
def _wasm_matvec(
    A: Arr[M, K, np.float32],
    x: Arr[K, np.float32],
    y: Arr[M, np.float32],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, k] * x[k] for k in x.dom)


@kernel
def _wasm_matvec_transposed(
    A: Arr[K, M, np.float32],
    x: Arr[K, np.float32],
    y: Arr[M, np.float32],
):
    for j in y.dom:
        y[j] = reduce_sum(A[k, j] * x[k] for k in x.dom)


@kernel
def _wasm_sum_1d(
    x: Arr[N, np.float32],
    out: Arr[Fin[1], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(x[k] for k in x.dom)


@kernel
def _wasm_gemm(
    A: Arr[M, K, np.float32],
    B: Arr[K, P, np.float32],
    C: Arr[M, P, np.float32],
):
    for m, p in C.dom:
        C[m, p] = reduce_sum(A[m, k] * B[k, p] for k in A.dom[m])


@kernel
def _wasm_heavy_scratch(
    x: Arr[M, Fin[64], np.float32],
    out: Arr[M, Fin[64], np.float32],
    width: Const[int] = 64,
):
    for i in out.dom:
        acc = scratch((width,), dtype=np.float32)
        for j in acc.dom:
            acc[j] = x[i, j] * np.float32(2.0) + np.float32(1.0)
        for j in out.dom[i]:
            out[i, j] = acc[j]


@kernel
def _transcendental_exact(
    x: Arr[N, Real.exact],
    y: Arr[N, Real.exact],
):
    for i in y.dom:
        y[i] = exp(x[i]) + tanh(x[i]) + sin(x[i]) + cos(x[i])


@kernel
def _transcendental_approx(
    x: Arr[N, np.float32],
    y: Arr[N, np.float32],
):
    for i in y.dom:
        y[i] = exp(x[i]) + tanh(x[i]) + sin(x[i]) + cos(x[i])


@kernel
def _fma_exact(
    a: Arr[N, Real.exact],
    b: Arr[N, Real.exact],
    c: Arr[N, Real.exact],
    y: Arr[N, Real.exact],
):
    for i in y.dom:
        y[i] = a[i] * b[i] + c[i]


@kernel
def _fma_reassoc(
    a: Arr[N, Real.reassoc],
    b: Arr[N, Real.reassoc],
    c: Arr[N, Real.reassoc],
    y: Arr[N, Real.reassoc],
):
    for i in y.dom:
        y[i] = a[i] * b[i] + c[i]


@kernel
def _fma_approx(
    a: Arr[N, np.float32],
    b: Arr[N, np.float32],
    c: Arr[N, np.float32],
    y: Arr[N, np.float32],
):
    for i in y.dom:
        y[i] = a[i] * b[i] + c[i]


@kernel
def _exp2_approx_f32(
    x: Arr[N, np.float32],
    y: Arr[N, np.float32],
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def _exp2_reassoc(
    x: Arr[N, Real.reassoc],
    y: Arr[N, Real.reassoc],
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def _row_softmax_max(
    x: Arr[M, K, np.float32],
    y: Arr[M, K, np.float32],
):
    for i in x.dom:
        mval = reduce_max(x[i, j] for j in x.dom[i])
        for k in y.dom[i]:
            y[i, k] = exp(x[i, k] - mval)


# }}}


# {{{ 1. Wasm Device Profiles & Wasm-native report.summary()


def test_wasm_device_profiles_and_defaults() -> None:
    simd128 = DeviceProfile.preset("wasm_simd128")
    assert simd128.kind == "wasm"
    assert simd128.v128_regs == 16
    assert simd128.simd_width_bits == 128
    assert simd128.default_memory_budget_mb == pytest.approx(128.0)
    assert simd128.relaxed_simd is False
    assert simd128.has_relaxed_fma is False
    assert simd128.has_i8x16_dot is False

    relaxed = DeviceProfile.preset("wasm_relaxed_simd")
    assert relaxed.kind == "wasm"
    assert relaxed.v128_regs == 16
    assert relaxed.simd_width_bits == 128
    assert relaxed.default_memory_budget_mb == pytest.approx(128.0)
    assert relaxed.relaxed_simd is True
    assert relaxed.has_relaxed_fma is True
    assert relaxed.has_i8x16_dot is True
    assert relaxed.peak_fp32_gflops > simd128.peak_fp32_gflops

    # target="wasm" with device=None defaults to wasm_simd128
    sched = Schedule(_wasm_matvec, target="wasm").vectorize(_wasm_matvec.k, 4)
    rep = analyze_schedule(sched, shape_hints={"M": 256, "K": 256})
    assert rep.device.name == "wasm_simd128"


def test_wasm_report_summary_readout() -> None:
    sched = Schedule(_wasm_matvec, target="wasm").vectorize(_wasm_matvec.k, 4)
    rep = analyze_schedule(
        sched,
        device="wasm_simd128",
        shape_hints={"M": 512, "K": 512},
    )
    summary = rep.summary()
    assert summary == rep.summary_line()
    assert "v128_regs=" in summary
    assert "/16" in summary
    assert "est_mem=" in summary
    assert "MB" in summary
    assert "vec_loops=1" in summary
    assert "score=" in summary
    full = str(rep)
    assert "Wasm SIMD: 128-bit" in full
    assert "Linear memory:" in full


# }}}


# {{{ 2. Wasm Cost-Model Cliff Diagnostics & assert_perf_budget


@pytest.mark.parametrize("device", ["wasm_simd128", "wasm_relaxed_simd"])
def test_unvectorized_inner_reduction_detected_and_fixed(device: str) -> None:
    sched_scalar = Schedule(_wasm_matvec, target="wasm")
    rep_scalar = analyze_schedule(sched_scalar, device=device)
    assert "UNVECTORIZED_INNER_REDUCTION" in rep_scalar.warning_codes()
    diag = next(
        w for w in rep_scalar.warnings if w.code == "UNVECTORIZED_INNER_REDUCTION"
    )
    assert diag.severity == "high"
    assert ".vectorize" in diag.suggestion or ".simd" in diag.suggestion
    assert rep_scalar.unvectorized_reductions >= 1

    # Simple 1D scalar reduction (no MAC/dot) emits medium severity
    rep_1d = analyze_schedule(Schedule(_wasm_sum_1d, target="wasm"), device=device)
    assert "UNVECTORIZED_INNER_REDUCTION" in rep_1d.warning_codes()
    diag_1d = next(
        w for w in rep_1d.warnings if w.code == "UNVECTORIZED_INNER_REDUCTION"
    )
    assert diag_1d.severity == "medium"

    # Transposed matvec has non-unit stride along k even when .vectorize(k) is set!
    sched_strided = Schedule(_wasm_matvec_transposed, target="wasm").vectorize(
        _wasm_matvec_transposed.k
    )
    rep_strided = analyze_schedule(sched_strided, device=device)
    assert "UNVECTORIZED_INNER_REDUCTION" in rep_strided.warning_codes()
    strided_diag = next(
        w for w in rep_strided.warnings if w.code == "UNVECTORIZED_INNER_REDUCTION"
    )
    assert strided_diag.severity == "high"
    assert "non-contiguous" in strided_diag.detail

    # Vectorizing the contiguous inner reduction axis fixes the cliff completely
    sched_vec = Schedule(_wasm_matvec, target="wasm").vectorize(_wasm_matvec.k, 4)
    rep_vec = assert_perf_budget(
        sched_vec,
        max_v128_regs=16,
        max_memory_mb=128.0,
        allow_warnings=False,
        device=device,
        shape_hints={"M": 512, "K": 512},
    )
    assert isinstance(rep_vec, CostModelReport)
    assert rep_vec.vectorized_loops >= 1
    assert rep_vec.unvectorized_reductions == 0
    assert rep_vec.warnings == ()

    # Outer-vectorized GEMM along contiguous output axis p also passes cleanly
    sched_gemm = Schedule(_wasm_gemm, target="wasm").vectorize(_wasm_gemm.p, 4)
    rep_gemm = assert_perf_budget(
        sched_gemm,
        max_v128_regs=16,
        max_memory_mb=128.0,
        allow_warnings=False,
        device=device,
        shape_hints={"M": 64, "K": 64, "P": 64},
    )
    assert rep_gemm.warnings == ()

    # Ranking places vectorized schedule far above scalar & strided schedules
    ranked = rank_schedules(
        {
            "scalar": sched_scalar,
            "strided": sched_strided,
            "vectorized": sched_vec,
        },
        device=device,
        shape_hints={"M": 512, "K": 512},
    )
    assert ranked[0][0] == "vectorized"
    assert ranked[0][1].score > ranked[1][1].score * 2.0


def test_wasm_relaxed_simd_scores_higher_than_portable_simd128() -> None:
    sched = Schedule(_wasm_matvec, target="wasm").vectorize(_wasm_matvec.k, 4)
    rep_simd = analyze_schedule(
        sched, device="wasm_simd128", shape_hints={"M": 256, "K": 256}
    )
    rep_relaxed = analyze_schedule(
        sched, device="wasm_relaxed_simd", shape_hints={"M": 256, "K": 256}
    )
    assert rep_relaxed.score > rep_simd.score


def test_v128_register_spill_detection_and_budget() -> None:
    # Over-unrolled 16-row matvec exceeds 16 live v128 registers on V8 x86-64
    sched_spill_unroll = (
        Schedule(_wasm_matvec, target="wasm")
        .unroll(_wasm_matvec.i, factor=16)
        .vectorize(_wasm_matvec.k, 4)
    )
    rep_spill = analyze_schedule(sched_spill_unroll, device="wasm_simd128")
    assert rep_spill.estimated_v128_regs is not None
    assert rep_spill.estimated_v128_regs > 16
    assert "V128_REGISTER_SPILL" in rep_spill.warning_codes()
    spill_diag = next(
        w for w in rep_spill.warnings if w.code == "V128_REGISTER_SPILL"
    )
    assert spill_diag.severity == "high"

    with pytest.raises(AssertionError, match="v128 registers"):
        assert_perf_budget(
            sched_spill_unroll,
            max_v128_regs=16,
            device="wasm_simd128",
        )

    # Large private scratch accumulator also triggers V128_REGISTER_SPILL
    spec_heavy = _wasm_heavy_scratch.specialize(width=64)
    sched_scratch = Schedule(spec_heavy, target="wasm").vectorize(spec_heavy.j[0], 4)
    rep_scratch = analyze_schedule(sched_scratch, device="wasm_relaxed_simd")
    assert rep_scratch.estimated_v128_regs is not None
    assert rep_scratch.estimated_v128_regs > 16
    assert "V128_REGISTER_SPILL" in rep_scratch.warning_codes()

    # 4-row unrolled vectorized dot stays comfortably inside 16 v128 registers
    sched_packed4 = (
        Schedule(_wasm_matvec, target="wasm")
        .unroll(_wasm_matvec.i, factor=4)
        .vectorize(_wasm_matvec.k, 4)
    )
    rep_ok = assert_perf_budget(
        sched_packed4,
        max_v128_regs=16,
        allow_warnings=False,
        device="wasm_relaxed_simd",
    )
    assert rep_ok.estimated_v128_regs is not None
    assert rep_ok.estimated_v128_regs <= 16


def test_wasm_linear_memory_budget_exceeded_and_within() -> None:
    sched = Schedule(_wasm_matvec, target="wasm").vectorize(_wasm_matvec.k, 4)

    # 8192 * 8192 * 4B = 256 MB weight matrix -> exceeds 128 MB Workers Free Plan
    rep_huge = analyze_schedule(
        sched,
        device="wasm_simd128",
        shape_hints={"M": 8192, "K": 8192},
    )
    assert rep_huge.estimated_memory_mb is not None
    assert rep_huge.estimated_memory_mb > 256.0
    assert "WASM_LINEAR_MEM_EXCEEDED" in rep_huge.warning_codes()
    mem_diag = next(
        w for w in rep_huge.warnings if w.code == "WASM_LINEAR_MEM_EXCEEDED"
    )
    assert mem_diag.severity == "high"

    with pytest.raises(AssertionError, match="linear memory"):
        assert_perf_budget(
            sched,
            max_memory_mb=128.0,
            device="wasm_simd128",
            shape_hints={"M": 8192, "K": 8192},
        )

    # Moderate working set (~4 MB) fits comfortably
    rep_fit = assert_perf_budget(
        sched,
        max_v128_regs=16,
        max_memory_mb=128.0,
        allow_warnings=False,
        device="wasm_simd128",
        shape_hints={"M": 1024, "K": 1024},
    )
    assert rep_fit.estimated_memory_mb is not None
    assert 4.0 <= rep_fit.estimated_memory_mb <= 5.0


def test_scalar_transcendental_in_hot_loop_exact_vs_approx() -> None:
    sched_exact = Schedule(_transcendental_exact, target="wasm").vectorize(
        _transcendental_exact.i, 4
    )
    rep_exact = analyze_schedule(sched_exact, device="wasm_simd128")
    assert "SCALAR_TRANSCENDENTAL_IN_HOT_LOOP" in rep_exact.warning_codes()
    diag = next(
        w
        for w in rep_exact.warnings
        if w.code == "SCALAR_TRANSCENDENTAL_IN_HOT_LOOP"
    )
    assert diag.severity == "medium"
    for fn in ("exp", "tanh", "sin", "cos"):
        assert fn in diag.detail

    sched_approx = Schedule(_transcendental_approx, target="wasm").vectorize(
        _transcendental_approx.i, 4
    )
    rep_approx = assert_perf_budget(
        sched_approx,
        max_v128_regs=16,
        allow_warnings=False,
        device="wasm_simd128",
    )
    assert "SCALAR_TRANSCENDENTAL_IN_HOT_LOOP" not in rep_approx.warning_codes()


# }}}


# {{{ 3. Shared Exactness-Driven Fast Math (MathPolicy, Flags, Preamble, Facts)


def test_lazy_top_level_fast_math_exports() -> None:
    assert loopty.MathPolicy is MathPolicy
    assert loopty.math_policy_for is math_policy_for
    assert loopty.freestanding_math_preamble is freestanding_math_preamble

    probe = """import sys
import loopty
for name in ('MathPolicy', 'math_policy_for', 'freestanding_math_preamble'):
    getattr(loopty, name)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_math_policy_across_exactness_levels_and_targets() -> None:
    s_exact = Schedule(_fma_exact, target="c")
    s_reassoc = Schedule(_fma_reassoc, target="c")
    s_approx = Schedule(_fma_approx, target="c")

    p_exact = math_policy_for(s_exact)
    assert p_exact.exactness == "exact"
    assert p_exact.target == "c"
    assert p_exact.allow_fma is False
    assert p_exact.fast_transcendentals is False
    assert p_exact.max_ulp_bound <= 0.5
    assert c_compiler_flags(p_exact) == ("-fno-fast-math", "-ffp-contract=off")
    assert opencl_fp_pragma(p_exact) == "#pragma OPENCL FP_CONTRACT OFF"
    assert freestanding_math_preamble(p_exact, ["expf", "tanhf", "rsqrtf"]) == ""

    p_reassoc = math_policy_for(s_reassoc)
    assert p_reassoc.exactness == "reassoc"
    assert p_reassoc.allow_fma is True
    assert p_reassoc.fast_transcendentals is False
    assert p_reassoc.max_ulp_bound <= 1.0
    assert c_compiler_flags(p_reassoc) == ("-ffp-contract=fast",)
    assert opencl_fp_pragma(p_reassoc) == "#pragma OPENCL FP_CONTRACT ON"
    assert freestanding_math_preamble(p_reassoc, ["expf", "tanhf"]) == ""

    p_approx = math_policy_for(s_approx)
    assert p_approx.exactness == "approx"
    assert p_approx.allow_fma is True
    assert p_approx.fast_transcendentals is True
    assert p_approx.max_ulp_bound == pytest.approx(4.0)
    assert p_approx.ulp_bound_for("expf") <= 4.0
    assert p_approx.ulp_bound_for("tanhf") <= 4.0
    assert p_approx.ulp_bound_for("rsqrtf") <= 1.5
    assert p_approx.ulp_bound_for("sigmoidf") <= 4.0
    assert p_approx.ulp_bound_for("siluf") <= 4.0
    assert c_compiler_flags(p_approx) == ("-ffast-math", "-fno-finite-math-only")
    assert opencl_fp_pragma(p_approx) == "#pragma OPENCL FP_CONTRACT ON"
    assert fp_contract_pragma(math_policy_for(s_approx, target="opencl")) == (
        "#pragma OPENCL FP_CONTRACT ON"
    )

    # Weakening an exact schedule is forbidden
    with pytest.raises(ValueError, match="cannot weaken"):
        math_policy_for(s_exact, exactness="approx")
    with pytest.raises(ValueError, match="cannot weaken"):
        math_policy_for(s_exact, exactness="reassoc")

    # Tightening an approx schedule is permitted
    tight = math_policy_for(s_approx, exactness="reassoc")
    assert tight.exactness == "reassoc"
    assert tight.fast_transcendentals is False


def test_freestanding_math_preamble_selective_emission_and_targets() -> None:
    p_wasm = math_policy_for("approx", target="wasm")
    p_c = math_policy_for("approx", target="c")
    p_ocl = math_policy_for("approx", target="opencl")

    # Only requested ops (and direct deps) are emitted
    pre_rsqrt = freestanding_math_preamble(p_wasm, ["rsqrtf"])
    assert "static inline float rsqrtf(" in pre_rsqrt
    assert "__builtin_sqrtf" in pre_rsqrt
    assert "expf(" not in pre_rsqrt
    assert "tanhf(" not in pre_rsqrt
    assert "siluf(" not in pre_rsqrt

    pre_silu = freestanding_math_preamble(p_wasm, ["siluf"])
    assert "static inline float expf(" in pre_silu
    assert "static inline float siluf(" in pre_silu
    assert "tanhf(" not in pre_silu
    assert "rsqrtf(" not in pre_silu

    # Hosted C prefixes with loopty_fast_ to avoid colliding with <math.h>
    pre_c = freestanding_math_preamble(p_c, ["expf", "sigmoidf"])
    assert "static inline float loopty_fast_expf(" in pre_c
    assert "static inline float loopty_fast_sigmoidf(" in pre_c
    assert "tanhf(" not in pre_c

    # OpenCL emits OpenCL-native builtins (as_float, rint, INFINITY, sqrt)
    pre_ocl = freestanding_math_preamble(p_ocl, ["expf", "rsqrtf", "tanhf"])
    assert "as_float(" in pre_ocl
    assert "INFINITY" in pre_ocl
    assert "1.0f / sqrt(x)" in pre_ocl
    assert "__builtin_" not in pre_ocl


def test_fast_math_ledger_facts_document_policy_and_ulp_bounds() -> None:
    s_exact = Schedule(_fma_exact, target="c")
    f_exact = fast_math_facts(s_exact)
    assert len(f_exact) == 1
    assert f_exact[0].kind == "exactness"
    assert f_exact[0].status is Status.DECIDED
    assert f_exact[0].provenance["exactness"] == "exact"
    assert f_exact[0].provenance["allow_fma"] is False
    assert f_exact[0].provenance["max_ulp"] == pytest.approx(0.5)
    assert "-ffp-contract=off" in f_exact[0].provenance["compiler_flags"]

    s_approx = Schedule(_transcendental_approx, target="wasm")
    f_approx = fast_math_facts(s_approx)
    # 1 summary policy fact + per-op facts for expf and tanhf
    assert len(f_approx) >= 3
    summary_fact = f_approx[0]
    assert summary_fact.status is Status.DECIDED
    assert summary_fact.provenance["exactness"] == "approx"
    assert summary_fact.provenance["fast_transcendentals"] is True
    assert summary_fact.provenance["max_ulp"] == pytest.approx(4.0)
    assert "expf" in summary_fact.provenance["op_ulp_bounds"]
    op_facts = {f.provenance["op"]: f for f in f_approx[1:]}
    assert "expf" in op_facts and op_facts["expf"].provenance["max_ulp"] <= 4.0
    assert "tanhf" in op_facts and op_facts["tanhf"].provenance["max_ulp"] <= 4.0


# }}}


# {{{ 4. Lowering integration (C & OpenCL targets respect MathPolicy)


def test_lower_c_and_opencl_respect_math_policy(plain_opencl) -> None:
    # Exact kernel NEVER enables unsafe FMA/fast-math, even with fast_math=True
    # or an explicit approx MathPolicy!
    approx_pol = math_policy_for("approx", target="c")
    for kwargs in ({"fast_math": True}, {"math_policy": approx_pol}):
        low_c = lower_generic(_fma_exact.term, target="c", **kwargs)
        assert low_c.contraction is False
        assert low_c.math_policy.exactness == "exact"
        opts = list(low_c.kernel.default_entrypoint.options.build_options or ())
        assert "-fno-fast-math" in opts
        assert "-ffp-contract=off" in opts
        assert "-ffast-math" not in opts
        with declining():
            code_c = lp.generate_code_v2(low_c.kernel).device_code()
        assert "#pragma STDC FP_CONTRACT OFF" in code_c

        low_ocl = lower_generic(_fma_exact.term, target="opencl", **kwargs)
        assert low_ocl.contraction is False
        with declining():
            code_ocl = lp.generate_code_v2(low_ocl.kernel).device_code()
        assert "#pragma OPENCL FP_CONTRACT OFF" in code_ocl
        assert "#pragma OPENCL FP_CONTRACT ON" not in code_ocl

    # Reassoc kernel: C gets -ffp-contract=fast (no -ffast-math),
    # OpenCL gets FP_CONTRACT ON.
    low_re_c = lower_generic(_fma_reassoc.term, target="c", fast_math=True)
    assert low_re_c.contraction is True
    assert low_re_c.math_policy.exactness == "reassoc"
    opts_re = list(low_re_c.kernel.default_entrypoint.options.build_options or ())
    assert "-ffp-contract=fast" in opts_re
    assert "-ffast-math" not in opts_re

    low_re_ocl = lower_generic(_exp2_reassoc.term, target="opencl", fast_math=True)
    with declining():
        code_re_ocl = lp.generate_code_v2(low_re_ocl.kernel).device_code()
    assert "#pragma OPENCL FP_CONTRACT ON" in code_re_ocl
    assert "native_exp2(" not in code_re_ocl

    # Approx kernel: C gets -ffast-math -fno-finite-math-only,
    # OpenCL gets FP_CONTRACT ON + native_exp2.
    low_ap_c = lower_generic(_fma_approx.term, target="c", fast_math=True)
    assert low_ap_c.contraction is True
    assert low_ap_c.math_policy.exactness == "approx"
    opts_ap = list(low_ap_c.kernel.default_entrypoint.options.build_options or ())
    assert "-ffast-math" in opts_ap
    assert "-fno-finite-math-only" in opts_ap

    knl_ap_ocl = lower(_exp2_approx_f32.term, target="opencl", fast_math=True)
    with declining():
        code_ap_ocl = lp.generate_code_v2(knl_ap_ocl).device_code()
    assert "#pragma OPENCL FP_CONTRACT ON" in code_ap_ocl
    assert "native_exp2(" in code_ap_ocl


def test_c_approx_fast_math_keeps_reduce_max_infinity_safe() -> None:
    """Running C lowering with -ffast-math -fno-finite-math-only handles -inf safely."""
    knl = lower(_row_softmax_max.term, target="c", fast_math=True)
    x = np.array(
        [
            [-1000.0, -500.0, -10.0, -10.0],
            [-np.inf, -np.inf, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    y = np.zeros_like(x)
    try:
        with declining():
            _evt, (out_y,) = knl.executor()(x=x, y=y)
    except Exception as exc:  # pragma: no cover - depends on local C toolchain
        if "compil" in str(exc).lower() or isinstance(exc, OSError):
            pytest.skip(f"C toolchain unavailable: {exc}")
        raise
    expected = np.exp(x - np.max(x, axis=1, keepdims=True)).astype(np.float32)
    np.testing.assert_allclose(out_y, expected, rtol=1e-6, atol=1e-6)
    assert out_y[1, 0] == 0.0
    assert out_y[1, 1] == 0.0
    assert out_y[1, 2] == pytest.approx(1.0, rel=1e-6)


# }}}


# {{{ 5. Numerical accuracy & edge-case verification of freestanding C math helpers


def test_freestanding_math_helpers_numerical_accuracy_and_edges(tmp_path) -> None:
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if compiler is None:  # pragma: no cover
        pytest.skip("no C compiler available to verify freestanding math helpers")

    policy = math_policy_for("approx", target="c")
    preamble = freestanding_math_preamble(
        policy, ["expf", "tanhf", "rsqrtf", "sigmoidf", "siluf"]
    )
    flags = list(c_compiler_flags(policy))
    assert "-ffast-math" in flags and "-fno-finite-math-only" in flags

    c_src = f"""
#include <stdint.h>
{preamble}
void eval_all(int32_t n, const float *x, float *o_exp, float *o_tanh,
              float *o_rsqrt, float *o_sig, float *o_silu) {{
  for (int32_t i = 0; i < n; ++i) {{
    float v = x[i];
    o_exp[i] = loopty_fast_expf(v);
    o_tanh[i] = loopty_fast_tanhf(v);
    o_rsqrt[i] = loopty_fast_rsqrtf(v);
    o_sig[i] = loopty_fast_sigmoidf(v);
    o_silu[i] = loopty_fast_siluf(v);
  }}
}}
"""
    src_path = tmp_path / "fast_math_test.c"
    so_path = tmp_path / "fast_math_test.so"
    src_path.write_text(c_src, encoding="utf-8")
    cmd = [
        compiler,
        "-O2",
        *flags,
        "-shared",
        "-fPIC",
        "-o",
        str(so_path),
        str(src_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    lib = ctypes.CDLL(str(so_path))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.eval_all.argtypes = [ctypes.c_int32, fp, fp, fp, fp, fp, fp]
    lib.eval_all.restype = None

    def _run(xs: np.ndarray):
        xs = np.ascontiguousarray(xs, dtype=np.float32)
        n = xs.size
        o_exp = np.empty(n, dtype=np.float32)
        o_tanh = np.empty(n, dtype=np.float32)
        o_rsqrt = np.empty(n, dtype=np.float32)
        o_sig = np.empty(n, dtype=np.float32)
        o_silu = np.empty(n, dtype=np.float32)
        lib.eval_all(
            n,
            xs.ctypes.data_as(fp),
            o_exp.ctypes.data_as(fp),
            o_tanh.ctypes.data_as(fp),
            o_rsqrt.ctypes.data_as(fp),
            o_sig.ctypes.data_as(fp),
            o_silu.ctypes.data_as(fp),
        )
        return o_exp, o_tanh, o_rsqrt, o_sig, o_silu

    # 1. Dense sweep over normal range
    xs = np.concatenate(
        [
            np.linspace(-80.0, 80.0, 10000, dtype=np.float32),
            np.linspace(-1.0, 1.0, 5000, dtype=np.float32),
            np.array([-87.0, 88.5, -0.25, 0.25, 0.0, -0.0], dtype=np.float32),
        ]
    )
    got_exp, got_tanh, _got_rsq, got_sig, got_silu = _run(xs)
    x64 = xs.astype(np.float64)

    ref_exp = np.exp(x64)
    rel_exp = np.abs(got_exp.astype(np.float64) - ref_exp) / ref_exp
    assert float(rel_exp.max()) < 1e-6
    ulp_exp = np.abs(
        got_exp.view(np.int32) - ref_exp.astype(np.float32).view(np.int32)
    )
    assert int(ulp_exp.max()) <= 4

    ref_tanh = np.tanh(x64)
    abs_tanh = np.abs(got_tanh.astype(np.float64) - ref_tanh)
    assert float(abs_tanh.max()) < 1e-6

    ref_sig = 1.0 / (1.0 + np.exp(-x64))
    abs_sig = np.abs(got_sig.astype(np.float64) - ref_sig)
    assert float(abs_sig.max()) < 1e-6

    ref_silu = x64 * ref_sig
    rel_silu = np.abs(got_silu.astype(np.float64) - ref_silu) / np.maximum(
        np.abs(ref_silu), 1.0
    )
    assert float(rel_silu.max()) < 1e-6

    # 2. Positive sweep for rsqrtf
    xs_pos = np.geomspace(1e-6, 1e6, 5000, dtype=np.float32)
    _, _, got_rsq, _, _ = _run(xs_pos)
    ref_rsq = 1.0 / np.sqrt(xs_pos.astype(np.float64))
    rel_rsq = np.abs(got_rsq.astype(np.float64) - ref_rsq) / ref_rsq
    assert float(rel_rsq.max()) < 1e-6

    # 3. Edge cases: -inf, large negatives, 0.0, +inf
    edges = np.array(
        [-np.inf, -1e30, -1000.0, -100.0, 0.0, 4.0, 100.0, np.inf],
        dtype=np.float32,
    )
    e_exp, e_tanh, e_rsq, e_sig, e_silu = _run(edges)
    # expf edges
    assert e_exp[0] == 0.0  # -inf -> 0.0 (online softmax safe!)
    assert e_exp[1] == 0.0  # -1e30 -> 0.0
    assert e_exp[2] == 0.0  # -1000 -> 0.0
    assert 0.0 <= e_exp[3] < 1e-37  # -100 -> subnormal or 0.0
    assert e_exp[4] == pytest.approx(1.0, rel=1e-6)  # 0.0 -> 1.0
    assert np.isposinf(e_exp[6])  # 100 -> +inf
    assert np.isposinf(e_exp[7])  # +inf -> +inf

    # tanhf edges
    assert e_tanh[0] == pytest.approx(-1.0)
    assert e_tanh[2] == pytest.approx(-1.0)
    assert e_tanh[4] == 0.0
    assert e_tanh[6] == pytest.approx(1.0)
    assert e_tanh[7] == pytest.approx(1.0)

    # rsqrtf edge
    assert e_rsq[5] == pytest.approx(0.5, rel=1e-6)

    # sigmoidf edges
    assert e_sig[0] == 0.0
    assert e_sig[2] == 0.0
    assert e_sig[4] == pytest.approx(0.5, rel=1e-6)
    assert e_sig[6] == pytest.approx(1.0, rel=1e-6)
    assert e_sig[7] == pytest.approx(1.0, rel=1e-6)

    # siluf edges
    assert e_silu[0] == 0.0
    assert e_silu[2] == 0.0
    assert e_silu[4] == 0.0


# }}}
