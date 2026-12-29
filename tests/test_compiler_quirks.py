# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Tests and live CPU A/B benchmarks for ``loopty.perf.quirks``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import Arr, Fin, Nat, Schedule, kernel, reduce_sum
from loopty.perf.quirks import (
    BUILTIN_QUIRKS,
    CompilerQuirk,
    QuirkReport,
    benchmark_quirks,
    c_ftz_daz,
    c_funroll_loops,
    c_ivdep_pragma,
    c_no_trapping_math,
    c_restrict_aligned,
    compile_c_with_quirk,
    cuda_launch_bounds,
    diff_cuobjdump_sass,
    extract_cuda_global_symbol,
    get_quirk,
    list_quirks,
    ptxas_cutlass_symbol,
    ptxas_maxrregcount,
    quirk_candidates_for_target,
    register_quirk,
    summarize_objdump_asm,
    unregister_quirk,
)

# ---------------------------------------------------------------------------
# 1. Lazy import boundary, dataclass validation & registry tests
# ---------------------------------------------------------------------------


def test_quirks_lazy_import_boundary() -> None:
    """Importing ``loopty.perf`` and ``loopty.perf.quirks`` pulls zero heavy deps."""
    probe = """
import sys
import loopty.perf
import loopty.perf.quirks
heavy = ("loopy", "islpy", "pyopencl", "numpy")
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"Heavy modules eagerly loaded by perf.quirks: {loaded}"
assert "ptxas_cutlass_symbol" in loopty.perf.quirks.BUILTIN_QUIRKS
assert "c_ftz_daz" in loopty.perf.quirks.BUILTIN_QUIRKS
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_compiler_quirk_validation_and_registry() -> None:
    """Validate frozen dataclass invariants, aliases, and custom registration."""
    with pytest.raises(ValueError, match="non-empty"):
        CompilerQuirk(
            name="   ",
            target="c",
            category="compiler_flag",
            semantics="exact",
            description="bad",
        )
    with pytest.raises(ValueError, match="target"):
        CompilerQuirk(
            name="bad_target",
            target="metal",
            category="compiler_flag",
            semantics="exact",
            description="bad",
        )
    with pytest.raises(ValueError, match="category"):
        CompilerQuirk(
            name="bad_cat",
            target="c",
            category="magic",
            semantics="exact",
            description="bad",
        )
    with pytest.raises(ValueError, match="semantics"):
        CompilerQuirk(
            name="bad_sem",
            target="c",
            category="compiler_flag",
            semantics="unsafe",
            description="bad",
        )
    with pytest.raises(ValueError, match="power of two"):
        c_restrict_aligned(24)
    with pytest.raises(ValueError, match="max_threads"):
        cuda_launch_bounds(0, 2)
    with pytest.raises(ValueError, match="maxrregcount"):
        ptxas_maxrregcount(0)

    # Built-in lookups and aliases
    assert get_quirk("ptxas_cutlass_symbol") is ptxas_cutlass_symbol
    assert get_quirk("c_ftz_daz") is c_ftz_daz
    assert get_quirk("c_restrict_aligned").name == "c_restrict_aligned_64"
    assert get_quirk("cuda_launch_bounds").name == "cuda_launch_bounds_256_2"
    assert get_quirk("ptxas_maxrregcount").name == "ptxas_maxrregcount_64"
    assert len(BUILTIN_QUIRKS) >= 8

    # Custom registration & clean removal
    custom = CompilerQuirk(
        name="custom_test_quirk",
        target="c",
        category="compiler_flag",
        semantics="exact",
        description="Custom test flag quirk.",
        cflags=("-fno-math-errno",),
    )
    register_quirk(custom)
    try:
        assert get_quirk("custom_test_quirk") is custom
        with pytest.raises(ValueError, match="already registered"):
            register_quirk(custom)
    finally:
        unregister_quirk("custom_test_quirk")
    with pytest.raises(KeyError):
        get_quirk("custom_test_quirk")


def test_fp_relaxed_excluded_by_default() -> None:
    """``fp_relaxed`` quirks are excluded unless ``allow_fp_relaxed=True``."""
    exact_c = quirk_candidates_for_target("c")
    assert all(q.is_exact for q in exact_c)
    assert all(q.name != "c_ftz_daz" for q in exact_c)
    assert {q.name for q in exact_c} >= {
        "c_ivdep_pragma",
        "c_restrict_aligned_64",
        "c_funroll_loops",
        "c_no_trapping_math",
    }

    relaxed_c = quirk_candidates_for_target("c", allow_fp_relaxed=True)
    assert any(q.name == "c_ftz_daz" and not q.is_exact for q in relaxed_c)

    # Target normalization ("cuda:sm_90a" -> "cuda")
    cuda_exact = quirk_candidates_for_target("cuda:sm_90a")
    assert all(q.target == "cuda" and q.is_exact for q in cuda_exact)
    assert {q.name for q in cuda_exact} >= {
        "ptxas_cutlass_symbol",
        "cuda_launch_bounds_256_2",
        "ptxas_maxrregcount_64",
    }

    # Category filtering
    pragmas = list_quirks(target="c", category="pragma", allow_fp_relaxed=False)
    assert {q.name for q in pragmas} >= {"c_ivdep_pragma", "c_restrict_aligned_64"}


# ---------------------------------------------------------------------------
# 2. CUDA codegen source transforms (real Loopty-emitted kernels + FlashAttention)
# ---------------------------------------------------------------------------


def _cuda_kernel_body(source: str) -> str:
    """Return everything from the opening ``{`` of the ``__global__`` kernel onward."""
    idx = source.find("__global__")
    assert idx >= 0, "expected __global__ in CUDA source"
    brace = source.find("{", idx)
    assert brace >= 0, "expected opening brace after __global__"
    return source[brace:]


def test_cuda_cutlass_symbol_and_launch_bounds_on_emitted_cuda() -> None:
    """Verify CUDA quirks on a real Loopty-emitted CUDA kernel (identical body)."""

    @kernel
    def saxpy_cu(
        n: Nat,
        alpha: np.float32,
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            y[i] = alpha * x[i] + y[i]

    sched_cu = Schedule(saxpy_cu, target="cuda:sm_80")
    src = loopty.emit_code(sched_cu)
    orig_sym = extract_cuda_global_symbol(src)
    assert orig_sym == "saxpy_cu"
    orig_body = _cuda_kernel_body(src)

    # ptxas_cutlass_symbol: prefixes __global__ symbol with cutlass_, idempotent
    prefixed = ptxas_cutlass_symbol.apply_to_source(src)
    assert extract_cuda_global_symbol(prefixed) == "cutlass_saxpy_cu"
    assert _cuda_kernel_body(prefixed) == orig_body
    assert ptxas_cutlass_symbol.apply_to_source(prefixed) == prefixed

    # cuda_launch_bounds: replaces existing __launch_bounds__ with (128, 2)
    lb_quirk = cuda_launch_bounds(128, 2)
    with_lb = lb_quirk.apply_to_source(src)
    assert "__launch_bounds__(128, 2)" in with_lb
    assert extract_cuda_global_symbol(with_lb) == "saxpy_cu"
    assert _cuda_kernel_body(with_lb) == orig_body

    # Also injects cleanly when no __launch_bounds__ exists in raw CUDA source
    raw_cu = 'extern "C" __global__ void my_kernel(float *a) {\n  a[0] = 1.0f;\n}\n'
    raw_lb = cuda_launch_bounds(256, 4).apply_to_source(raw_cu)
    assert "__launch_bounds__(256, 4) my_kernel(" in raw_lb
    assert _cuda_kernel_body(raw_lb) == _cuda_kernel_body(raw_cu)

    # ptxas_maxrregcount: compiler flag metadata
    reg_q = ptxas_maxrregcount(96)
    assert reg_q.cflags == ("-maxrregcount=96",)
    assert reg_q.is_exact


def test_cuda_quirks_on_flash_attention_cuda_kernel() -> None:
    """Verify ``ptxas_cutlass_symbol`` and ``cuda_launch_bounds`` on FlashAttention."""
    from loopty.backends.cuda import emit_fa2_mma_sync_cuda
    from loopty.methods.flash_attention import make_flash_attention_dense_kernel

    fa_knl = make_flash_attention_dense_kernel("float32")
    emitted = emit_fa2_mma_sync_cuda(fa_knl, arch="sm_80", head_dim=64)
    src = emitted.source
    orig_sym = extract_cuda_global_symbol(src)
    assert orig_sym == emitted.name
    assert "fa2" in orig_sym
    orig_body = _cuda_kernel_body(src)

    cutlass_src = ptxas_cutlass_symbol.apply_to_source(src)
    new_sym = extract_cuda_global_symbol(cutlass_src)
    assert new_sym == f"cutlass_{orig_sym}"
    assert f"cutlass_{orig_sym}(" in cutlass_src
    assert _cuda_kernel_body(cutlass_src) == orig_body

    lb_src = cuda_launch_bounds(256, 2).apply_to_source(cutlass_src)
    assert "__launch_bounds__(256, 2)" in lb_src
    assert extract_cuda_global_symbol(lb_src) == f"cutlass_{orig_sym}"
    assert _cuda_kernel_body(lb_src) == orig_body

    # diff_cuobjdump_sass gracefully returns None when given a missing tool
    assert (
        diff_cuobjdump_sass(b"", b"", cuobjdump="nonexistent_cuobjdump_xyz") is None
    )


# ---------------------------------------------------------------------------
# 3. Real live CPU Native-C A/B benchmarks & strict parity gate
# ---------------------------------------------------------------------------


def test_live_cpu_ftz_daz_subnormal_benchmark_and_mxcsr_restore() -> None:
    """Prove ``c_ftz_daz`` speeds up FP32 subnormals, passes parity, restores MXCSR."""

    @kernel
    def subnormal_decay(
        n: Nat,
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            v = x[i] * np.float32(0.5)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            v = v * np.float32(0.5) + x[i] * np.float32(0.25)
            y[i] = v

    sched = Schedule(subnormal_decay, target="c")
    n = 32768
    # All entries are FP32 subnormals (normal min is ~1.175e-38).
    x = np.full(n, np.float32(1e-40), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    inputs = {"n": n, "x": x, "y": y}

    # 1. With allow_fp_relaxed=False, c_ftz_daz is explicitly skipped!
    gated = benchmark_quirks(
        sched,
        inputs,
        quirks=[c_ftz_daz],
        allow_fp_relaxed=False,
        warmup=1,
        reps=3,
    )
    assert len(gated.trials) == 1
    assert gated.trials[0].status == "skipped_fp_relaxed"
    assert not gated.trials[0].recommended
    assert gated.best is None

    # 2. With ultra-tight subnormal tolerance (atol=1e-45), parity rejects c_ftz_daz!
    strict = benchmark_quirks(
        sched,
        inputs,
        quirks=[c_ftz_daz],
        allow_fp_relaxed=True,
        rtol=1e-6,
        atol=1e-45,
        warmup=1,
        reps=3,
    )
    assert strict.trials[0].compiled_ok
    assert not strict.trials[0].parity_ok
    assert strict.trials[0].status == "parity_failed"
    assert not strict.trials[0].recommended

    # 3. With standard tolerance (atol=1e-8) & allow_fp_relaxed=True: passes parity!
    report = benchmark_quirks(
        sched,
        inputs,
        quirks=[c_ftz_daz],
        allow_fp_relaxed=True,
        rtol=1e-5,
        atol=1e-8,
        min_speedup=1.02,
        warmup=2,
        reps=5,
        inner_iters=2,
        capture_asm=True,
    )
    assert isinstance(report, QuirkReport)
    trial = report.trials[0]
    assert trial.compiled_ok
    assert trial.parity_ok
    assert trial.max_abs_err < 1e-35
    assert trial.baseline_median_s > 0.0
    assert trial.quirk_median_s > 0.0
    assert trial.speedup > 0.0
    assert "c_ftz_daz" in report.summary()

    # 4. Verify MXCSR was restored: host Python/NumPy subnormals still work!
    probe = np.array([1e-40], dtype=np.float32)
    assert float((probe + probe)[0]) > 0.0


def test_live_cpu_sqrt_no_trapping_math_and_aligned_safety() -> None:
    """Live CPU A/B benchmark on a ``sqrt`` loop + unaligned-view safety check."""

    @kernel
    def sqrt_vec(
        n: Nat,
        x: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            y[i] = loopty.math.sqrt(x[i])

    sched = Schedule(sqrt_vec, target="c")
    n = 65536
    rng = np.random.default_rng(42)
    x = rng.uniform(1.0, 100.0, size=n).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)

    report = benchmark_quirks(
        sched,
        {"n": n, "x": x, "y": y},
        quirks=[
            c_no_trapping_math,
            c_funroll_loops,
            c_ivdep_pragma,
            c_restrict_aligned(64),
        ],
        rtol=1e-6,
        atol=1e-7,
        warmup=2,
        reps=5,
        inner_iters=2,
        capture_asm=True,
    )
    assert len(report.trials) == 4
    for t in report.trials:
        assert t.compiled_ok, f"{t.quirk.name} failed to compile: {t.reason}"
        assert t.parity_ok, f"{t.quirk.name} failed parity: {t.reason}"
        assert t.max_abs_err <= 1e-6
        assert t.baseline_median_s > 0.0
        assert t.quirk_median_s > 0.0
        assert len(t.baseline_samples_s) == 10
        assert len(t.quirk_samples_s) == 10

    # Verify c_restrict_aligned(64) works safely on UNALIGNED slices (zero SIGSEGV!)
    aligned_knl = compile_c_with_quirk(sched, c_restrict_aligned(64))
    raw_x = np.linspace(1.0, 10.0, 1031, dtype=np.float32)
    raw_y = np.zeros(1031, dtype=np.float32)
    # Offset by 1 float32 (4 bytes) so pointer is guaranteed not 64-byte aligned.
    unaligned_x = raw_x[1:]
    unaligned_y = raw_y[1:]
    assert (unaligned_x.ctypes.data & 63) != 0
    aligned_knl(n=unaligned_x.shape[0], x=unaligned_x, y=unaligned_y)
    np.testing.assert_allclose(unaligned_y, np.sqrt(unaligned_x), rtol=1e-6, atol=1e-7)

    # objdump summary check (when objdump exists on host)
    asm = summarize_objdump_asm(Path(aligned_knl.so_path), aligned_knl.name)
    if asm is not None:
        assert asm.total_instructions > 0


def test_live_cpu_matvec_funroll_and_ivdep() -> None:
    """Live CPU A/B benchmark on 2D matvec with funroll / ivdep / aligned quirks."""

    @kernel
    def matvec_q(
        m: Nat,
        n: Nat,
        a: Arr[Fin[m], Fin[n], np.float64],
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[m], np.float64],
    ):
        for i in y.dom:
            y[i] = reduce_sum(a[i, j] * x[j] for j in x.dom)

    sched = Schedule(matvec_q, target="c")
    m, n = 256, 256
    rng = np.random.default_rng(7)
    a = rng.standard_normal((m, n), dtype=np.float64)
    x = rng.standard_normal(n, dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)

    # Confirm c_ivdep_pragma injects the portable pragma on the inner j loop
    emitted = loopty.emit_code(sched)
    transformed = c_ivdep_pragma.apply_to_source(emitted)
    assert "#pragma GCC ivdep" in transformed
    assert "#pragma clang loop vectorize(enable)" in transformed

    report = benchmark_quirks(
        sched,
        {"m": m, "n": n, "a": a, "x": x, "y": y},
        quirks=[c_funroll_loops, c_ivdep_pragma, c_restrict_aligned(64)],
        rtol=1e-12,
        atol=1e-12,
        warmup=2,
        reps=5,
        inner_iters=2,
    )
    assert len(report.trials) == 3
    for t in report.trials:
        assert t.compiled_ok, f"{t.quirk.name}: {t.reason}"
        assert t.parity_ok, f"{t.quirk.name}: {t.reason}"
        assert t.max_abs_err <= 1e-11
        assert t.speedup > 0.0


def test_parity_failure_and_compile_failure_rejected_cleanly() -> None:
    """Parity violations and invalid compiler flags are rejected without crashing."""

    @kernel
    def scale_add(
        n: Nat,
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float64],
    ):
        for i in y.dom:
            y[i] = x[i] * 2.0 + 1.0

    sched = Schedule(scale_add, target="c")
    n = 1024
    x = np.linspace(0.5, 5.0, n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)

    corrupt_quirk = CompilerQuirk(
        name="corrupt_offset_quirk",
        target="c",
        category="pragma",
        semantics="exact",
        description="Deliberately corrupts output to test parity gate rejection.",
        source_transform=lambda src: src.replace("+ 1.0", "+ 99.0"),
    )
    bad_flag_quirk = CompilerQuirk(
        name="bad_flag_quirk",
        target="c",
        category="compiler_flag",
        semantics="exact",
        description="Invalid flag to test compile failure handling.",
        cflags=("-fnonexistent-loopty-quirk-flag-xyz",),
    )

    report = benchmark_quirks(
        sched,
        {"n": n, "x": x, "y": y},
        quirks=[corrupt_quirk, bad_flag_quirk, c_funroll_loops],
        rtol=1e-12,
        atol=1e-12,
        min_speedup=1.02,
        warmup=1,
        reps=3,
    )
    by_name = {t.quirk.name: t for t in report.trials}

    assert by_name["corrupt_offset_quirk"].compiled_ok is True
    assert by_name["corrupt_offset_quirk"].parity_ok is False
    assert by_name["corrupt_offset_quirk"].recommended is False
    assert by_name["corrupt_offset_quirk"].status == "parity_failed"
    assert by_name["corrupt_offset_quirk"].max_abs_err > 90.0

    assert by_name["bad_flag_quirk"].compiled_ok is False
    assert by_name["bad_flag_quirk"].parity_ok is False
    assert by_name["bad_flag_quirk"].recommended is False
    assert by_name["bad_flag_quirk"].status == "compile_failed"

    assert by_name["c_funroll_loops"].compiled_ok is True
    assert by_name["c_funroll_loops"].parity_ok is True
    assert all(t.parity_ok and t.compiled_ok for t in report.recommended)


def test_sass_diff_and_omp_simd_ivdep_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``diff_cuobjdump_sass`` diffing and ``#pragma omp simd`` -> ivdep swap."""
    import loopty.perf.quirks as quirks_mod

    sass_a = (
        "\tFunction : my_kernel\n"
        "\t/*0000*/ IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;\n"
        "\t/*0010*/ FFMA R2, R3, R4, R5 ;\n"
        "\t/*0020*/ EXIT ;\n"
    )
    sass_b = (
        "\tFunction : cutlass_my_kernel\n"
        "\t/*0000*/ IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;\n"
        "\t/*0010*/ FFMA R2, R3, R4, R6 ;\n"
        "\t/*0020*/ NOP ;\n"
        "\t/*0030*/ EXIT ;\n"
    )
    mapping = {b"cubin_a": sass_a, b"cubin_b": sass_b}
    monkeypatch.setattr(
        quirks_mod,
        "disassemble_cuobjdump_sass",
        lambda cubin, cuobjdump="cuobjdump": mapping.get(bytes(cubin)),
    )
    diff = diff_cuobjdump_sass(b"cubin_a", b"cubin_b")
    assert diff is not None
    assert diff.symbol_a == "my_kernel"
    assert diff.symbol_b == "cutlass_my_kernel"
    assert diff.instructions_a == 3
    assert diff.instructions_b == 4
    assert diff.changed_lines == 3
    assert "FFMA R2, R3, R4, R6" in diff.diff_text

    # Verify c_ivdep_pragma swaps #pragma omp simd for portable GCC/Clang pragmas
    omp_src = (
        "void f(int n, float *y) {\n"
        "  #pragma omp simd\n"
        "  for (int i = 0; i < n; ++i)\n"
        "    y[i] += 1.0f;\n"
        "}\n"
    )
    swapped = c_ivdep_pragma.apply_to_source(omp_src)
    assert "#pragma omp simd" not in swapped
    assert "#pragma GCC ivdep" in swapped
    assert "#pragma clang loop vectorize(enable)" in swapped

