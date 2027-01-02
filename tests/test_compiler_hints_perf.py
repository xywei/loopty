"""Real CPU compiler-hint microbenchmark & verification suite (#1107).

Exercises ``Schedule.with_compiler_hint(...)``, ``CompilerQuirkSpec``,
``benchmark_quirks(...)``, and ``QuirkReport.apply_best(...)`` end-to-end on
the host C99 compiler (GCC/Clang):

1. SIMD/alignment/unroll/math-flag codegen & ``objdump`` assembly checks.
2. Strict correctness parity via ``check_backends_agree`` and
   ``verify_readback="strict"`` across streaming, stencil, and reduction kernels.
3. Opt-in ``c_ftz_daz`` (``allow_fp_relaxed=True``) subnormal handling and
   MXCSR state restoration after kernel exit.
4. End-to-end ABBA ``benchmark_quirks(...)`` + ``QuirkReport.apply_best(...)``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

import loopty
from loopty import Arr, Fin, Real, Schedule, decided_facts, dims, kernel, reduce_sum
from loopty.ir.compiler_hints import (
    CompilerQuirkSpec,
    c_ftz_daz,
    c_funroll_loops,
    c_ivdep_pragma,
    c_no_trapping_math,
    c_restrict_aligned,
    ptxas_cutlass_symbol,
)
from loopty.perf.quirks import (
    QuirkReport,
    benchmark_quirks,
    summarize_objdump_asm,
)
from loopty.testing import check_backends_agree


def test_cpu_compiler_hints_codegen_readback_and_backends_agree() -> None:
    """CPU compiler hints emit expected pragmas/flags and pass readback & parity."""
    (n,) = dims("n")

    @kernel
    def fma_stream(
        a: np.float64,
        b: np.float64,
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float64],
        out: Arr[Fin[n], np.float64],
    ):
        for i in out.dom:
            out[i] = a * x[i] + b * y[i]

    facts = decided_facts(fma_stream.term)
    assert not [f for f in facts if f.status is Status.REFUTED]

    base = Schedule(fma_stream, target="c")

    # Target mismatch and fp_relaxed gating
    with pytest.raises(ValueError, match="targets 'cuda'"):
        base.with_compiler_hint(ptxas_cutlass_symbol)
    with pytest.raises(ValueError, match="allow_fp_relaxed=True"):
        base.with_compiler_hint(c_ftz_daz)

    hinted = base.with_compiler_hint(
        c_ivdep_pragma,
        c_restrict_aligned(64),
        c_funroll_loops,
        c_no_trapping_math,
    )
    assert base.compiler_hints == ()
    assert len(hinted.compiler_hints) == 4
    assert all(isinstance(h, CompilerQuirkSpec) for h in hinted.compiler_hints)

    c_src = loopty.emit_code(hinted)
    assert "#pragma GCC ivdep" in c_src
    assert "__builtin_assume_aligned" in c_src

    # Strict L3 C99 readback on hinted schedule
    fn_loopy = hinted.compile("c", verify_readback="strict")
    assert "-funroll-loops" in fn_loopy.compile_flags
    assert "-fno-trapping-math" in fn_loopy.compile_flags
    assert "quirk:c:pragma:c_ivdep_pragma" in fn_loopy.evidence
    assert "quirk:c:pragma:restrict_aligned_64" in fn_loopy.evidence
    assert "quirk:c:compiler_flag:c_funroll_loops" in fn_loopy.evidence
    assert "quirk:c:compiler_flag:c_no_trapping_math" in fn_loopy.evidence

    # Native-C compilation + objdump disassembly check when objdump is present
    fn_native = hinted.compile_c()
    assert "-funroll-loops" in fn_native.compile_flags
    if shutil.which("objdump") is not None:
        so_path = getattr(fn_native, "so_path", None)
        if so_path is not None and Path(so_path).is_file():
            asm = summarize_objdump_asm(Path(so_path), symbol="fma_stream")
            assert asm is not None
            assert asm.total_instructions > 0

    # Differential check across backends + odd/empty/aligned sizes
    for size in (0, 1, 31, 256):
        x = np.linspace(-3.0, 3.0, size, dtype=np.float64)
        y = np.linspace(2.0, -1.0, size, dtype=np.float64)
        want = 1.75 * x - 0.5 * y

        for fn in (fn_loopy, fn_native):
            out = np.full(size, np.nan, dtype=np.float64)
            fn(1.75, -0.5, x, y, out)
            np.testing.assert_allclose(out, want, rtol=1e-13, atol=1e-13)

        report = check_backends_agree(
            hinted,
            {
                "a": 1.75,
                "b": -0.5,
                "x": x,
                "y": y,
                "out": np.zeros(size, dtype=np.float64),
            },
            backends=("python", "loopy", "lir", "optimize_lir"),
            rtol=1e-13,
            atol=1e-13,
        )
        assert "loopy" in report.backends_checked


def test_cpu_compiler_hints_on_2d_matvec_and_stencil() -> None:
    """Verify hints preserve exactness on 2D reduction (matvec) and 1D stencil."""
    m, k, n = dims("m k n")

    @kernel
    def matvec_hint(
        a: Arr[Fin[m], Fin[k], Real],
        x: Arr[Fin[k], Real],
        y: Arr[Fin[m], Real],
    ):
        for i in y.dom:
            y[i] = reduce_sum(a[i, j] * x[j] for j in x.dom)

    @kernel
    def stencil3_hint(
        u: Arr[Fin[n + 2], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in out.dom:
            out[i] = 0.25 * u[i] + 0.5 * u[i + 1] + 0.25 * u[i + 2]

    s_mv = Schedule(matvec_hint, target="c").with_compiler_hint(
        c_ivdep_pragma, c_funroll_loops
    )
    fn_mv = s_mv.compile("c", verify_readback="strict")

    rng = np.random.default_rng(1107)
    a_arr = rng.standard_normal((24, 37), dtype=np.float64)
    x_arr = rng.standard_normal(37, dtype=np.float64)
    y_got = np.full(24, np.nan, dtype=np.float64)
    fn_mv(a_arr, x_arr, y_got)
    np.testing.assert_allclose(y_got, a_arr @ x_arr, rtol=1e-12, atol=1e-12)

    check_backends_agree(
        s_mv,
        {"a": a_arr, "x": x_arr, "y": np.zeros(24, dtype=np.float64)},
        backends=("python", "loopy", "lir"),
        rtol=1e-12,
        atol=1e-12,
    )

    s_st = Schedule(stencil3_hint, target="c").with_compiler_hint(
        c_ivdep_pragma, c_restrict_aligned(32)
    )
    fn_st = s_st.compile("c", verify_readback="strict")
    u_arr = rng.standard_normal(131, dtype=np.float64)
    out_st = np.full(129, np.nan, dtype=np.float64)
    fn_st(u_arr, out_st)
    want_st = 0.25 * u_arr[:-2] + 0.5 * u_arr[1:-1] + 0.25 * u_arr[2:]
    np.testing.assert_allclose(out_st, want_st, rtol=1e-13, atol=1e-13)


def test_cpu_ftz_daz_hint_restores_fp_state_and_tags_provenance() -> None:
    """Opt-in c_ftz_daz tags fp_relaxed provenance and restores host FP state."""
    (n,) = dims("n")

    @kernel
    def scale_f32(
        s: np.float32,
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            y[i] = s * x[i]

    sched_ftz = Schedule(scale_f32, target="c").with_compiler_hint(
        c_ftz_daz, allow_fp_relaxed=True
    )
    fn_ftz = sched_ftz.compile("c", verify_readback="strict")
    assert "quirk:c:fp_env:c_ftz_daz" in fn_ftz.evidence
    assert c_ftz_daz.semantics == "fp_relaxed"

    # Normal numbers match exactly
    x_norm = np.linspace(-4.0, 4.0, 64, dtype=np.float32)
    y_norm = np.full_like(x_norm, np.nan)
    fn_ftz(np.float32(0.5), x_norm, y_norm)
    np.testing.assert_allclose(y_norm, np.float32(0.5) * x_norm, rtol=1e-6, atol=1e-6)

    # Host process MXCSR must NOT remain stuck in FTZ/DAZ after kernel returns
    subnormal = np.float32(1e-40)
    assert float(subnormal) != 0.0
    assert float(np.float32(2.0) * subnormal) != 0.0


def test_cpu_benchmark_quirks_abba_and_apply_best() -> None:
    """benchmark_quirks runs real ABBA microbenchmarks and apply_best keeps winner."""
    (n,) = dims("n")

    @kernel
    def triad_bench(
        a: np.float32,
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
        z: Arr[Fin[n], np.float32],
    ):
        for i in z.dom:
            z[i] = a * x[i] + y[i]

    base = Schedule(triad_bench, target="c")
    size = 16384
    rng = np.random.default_rng(42)
    x = rng.standard_normal(size, dtype=np.float32)
    y = rng.standard_normal(size, dtype=np.float32)
    z = np.zeros(size, dtype=np.float32)

    report = benchmark_quirks(
        base,
        {"a": np.float32(1.5), "x": x, "y": y, "z": z},
        quirks=(
            c_ivdep_pragma,
            c_restrict_aligned(64),
            c_funroll_loops,
            c_no_trapping_math,
        ),
        min_speedup=0.0,
        warmup=2,
        reps=5,
        capture_asm=True,
    )
    assert isinstance(report, QuirkReport)
    assert len(report.trials) == 4
    for trial in report.trials:
        assert trial.parity_ok, f"parity failed for {trial.quirk.name}: {trial.reason}"
        assert trial.baseline_median_s > 0.0
        assert trial.quirk_median_s > 0.0
        assert trial.speedup > 0.0
    assert report.best is not None
    summary_text = report.summary()
    assert "c_ivdep_pragma" in summary_text
    assert "c_funroll_loops" in summary_text

    # apply_best returns an immutable new Schedule carrying the winning quirk
    tuned = report.apply_best(base)
    assert base.compiler_hints == ()
    assert report.best.quirk in tuned.compiler_hints
    fn_tuned = tuned.compile("c", verify_readback="strict")
    z_out = np.full(size, np.nan, dtype=np.float32)
    fn_tuned(np.float32(1.5), x, y, z_out)
    np.testing.assert_allclose(
        z_out, np.float32(1.5) * x + y, rtol=1e-5, atol=1e-5
    )

    # High min_speedup threshold yields no-op apply_best (no spurious hint attached)
    strict_report = benchmark_quirks(
        base,
        {"a": np.float32(1.5), "x": x, "y": y, "z": np.zeros_like(z)},
        quirks=(c_ivdep_pragma,),
        min_speedup=1e6,
        warmup=1,
        reps=2,
    )
    assert strict_report.best is None
    assert strict_report.apply_best(base) is base
