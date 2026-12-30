# SPDX-License-Identifier: MIT
"""Tests for Loopty's unified single-toggle diagnostics, telemetry, and debug layer."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import Arr, Fin, Nat, Real, Schedule, StageBundle, kernel
from loopty.backends.c_cache import c_cache_key, clear_c_cache, compile_c_source_cached
from loopty.backends.native_c import clear_native_c_cache
from loopty.diagnostics import (
    CallTelemetry,
    DiagnosticsConfig,
    KernelDiagnostics,
    asan_preload_path,
    c_diagnostic_flags,
    cuda_diagnostic_flags,
    current_diagnostics,
    diagnostics_from_env,
    enable,
    parse_compiler_feedback,
    resolve_diagnostics,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"

_DIAG_ENV_VARS = (
    "LOOPTY_DIAGNOSTICS",
    "LOOPTY_TELEMETRY",
    "LOOPTY_DEBUG",
    "LOOPTY_SANITIZE",
)


@pytest.fixture(autouse=True)
def _clean_diag_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep diagnostics env vars isolated between tests."""
    for var in _DIAG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _make_axpy_kernel():
    @kernel
    def diag_axpy(
        n: Nat,
        a: Real,
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = a * x[i] + y[i]

    return diag_axpy


def _make_scale_kernel():
    @kernel
    def diag_scale(
        n: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = 2.0 * x[i] + 1.0

    return diag_scale


# ---------------------------------------------------------------------------
# 1. Import hygiene, public API cap, and toggle precedence
# ---------------------------------------------------------------------------


def test_diagnostics_module_lazy_and_public_api_cap() -> None:
    """Importing ``loopty.diagnostics`` loads zero heavy modules; __all__ <= 100."""
    assert len(loopty.__all__) <= 100
    assert hasattr(loopty, "diagnostics")
    assert loopty.diagnostics.enable is enable

    probe = (
        "import sys\n"
        "import loopty\n"
        "mod = loopty.diagnostics\n"
        "assert mod.current_diagnostics().mode == 'off'\n"
        "forbidden = ('loopy', 'islpy', 'pyopencl', 'numpy', 'lanky')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'heavy imports loaded: {loaded}'\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_SRC)}
    for var in _DIAG_ENV_VARS:
        env.pop(var, None)
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)


def test_toggle_precedence_and_env_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Precedence is strictly: explicit kwarg > context manager > env var."""
    # Default off.
    cfg0 = current_diagnostics()
    assert cfg0 == DiagnosticsConfig("off")
    assert cfg0.keep_source is False
    assert cfg0.record_calls is False
    assert cfg0.sanitize is False

    # Env aliases.
    monkeypatch.setenv("LOOPTY_TELEMETRY", "1")
    cfg_tel = diagnostics_from_env()
    assert cfg_tel.mode == "perf"
    assert cfg_tel.record_calls is True
    assert cfg_tel.keep_source is False

    monkeypatch.delenv("LOOPTY_TELEMETRY")
    monkeypatch.setenv("LOOPTY_DEBUG", "1")
    cfg_dbg = diagnostics_from_env()
    assert cfg_dbg.mode == "debug"
    assert cfg_dbg.keep_source is True
    assert cfg_dbg.record_calls is False

    monkeypatch.setenv("LOOPTY_TELEMETRY", "1")
    cfg_both = diagnostics_from_env()
    assert cfg_both.mode == "full"
    assert cfg_both.keep_source is True
    assert cfg_both.record_calls is True

    monkeypatch.setenv("LOOPTY_DIAGNOSTICS", "perf")
    monkeypatch.setenv("LOOPTY_SANITIZE", "1")
    cfg_env = current_diagnostics()
    assert cfg_env.mode == "perf"
    assert cfg_env.sanitize is True

    # Context manager overrides env var.
    with enable("debug", sanitize=False) as ctx_cfg:
        assert ctx_cfg.mode == "debug"
        assert ctx_cfg.sanitize is False
        assert current_diagnostics() == ctx_cfg
        # Explicit arg overrides context manager.
        assert resolve_diagnostics(False) == DiagnosticsConfig("off")
        assert resolve_diagnostics(True) == DiagnosticsConfig("perf")
        assert resolve_diagnostics("full").mode == "full"
        # Nested context manager restores cleanly.
        with enable("off"):
            assert current_diagnostics().mode == "off"
        assert current_diagnostics().mode == "debug"

    # Restored to env var after context exit.
    assert current_diagnostics().mode == "perf"
    assert current_diagnostics().sanitize is True

    with pytest.raises(ValueError, match="Invalid diagnostics mode"):
        DiagnosticsConfig("bogus_mode")
    with pytest.raises(TypeError, match="diagnostics must be"):
        resolve_diagnostics(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Compiler flag generation (CPU C99 GCC/Clang + CUDA) & parser
# ---------------------------------------------------------------------------


def test_c_and_cuda_diagnostic_flags() -> None:
    """Flag helpers produce accurate GCC, Clang, and nvcc flags for all modes."""
    off = DiagnosticsConfig("off")
    perf = DiagnosticsConfig("perf")
    dbg = DiagnosticsConfig("debug")
    dbg_san = DiagnosticsConfig("debug", sanitize=True)
    full = DiagnosticsConfig("full")

    # Off adds zero flags.
    assert c_diagnostic_flags("gcc", off) == ()
    assert c_diagnostic_flags("clang", off) == ()
    assert cuda_diagnostic_flags(off) == ()

    # Perf keeps -O3 (not overridden) and adds line info + vectorization reports.
    gcc_perf = c_diagnostic_flags("gcc", perf)
    assert "-g1" in gcc_perf
    assert "-fopt-info-vec-optimized" in gcc_perf
    assert "-fopt-info-vec-missed" in gcc_perf

    clang_perf = c_diagnostic_flags("clang", perf)
    assert "-gline-tables-only" in clang_perf
    assert "-Rpass=loop-vectorize" in clang_perf
    assert "-Rpass-missed=loop-vectorize" in clang_perf

    # Debug emits -g -Og, plus sanitizers when sanitize=True.
    assert c_diagnostic_flags("gcc", dbg) == ("-g", "-Og")
    assert c_diagnostic_flags("clang", dbg) == ("-g", "-Og")
    assert c_diagnostic_flags("gcc", dbg_san) == (
        "-g",
        "-Og",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=undefined",
    )

    # Full emits -g + vectorization reports.
    assert c_diagnostic_flags("gcc", full) == (
        "-g",
        "-fopt-info-vec-optimized",
        "-fopt-info-vec-missed",
    )
    assert c_diagnostic_flags("clang", full) == (
        "-g",
        "-Rpass=loop-vectorize",
        "-Rpass-missed=loop-vectorize",
    )

    # CUDA flags ready for backends/cuda/build.py.
    assert cuda_diagnostic_flags(perf) == (
        "-lineinfo",
        "-Xptxas",
        "-v,-warn-spills,-warn-lmem-usage",
    )
    assert cuda_diagnostic_flags(dbg) == ("-g", "-G", "-lineinfo")
    assert cuda_diagnostic_flags(full) == (
        "-g",
        "-lineinfo",
        "-Xptxas",
        "-v,-warn-spills,-warn-lmem-usage",
    )

    # Cache keys are mutually isolated.
    keys = {
        off.cache_key(),
        perf.cache_key(),
        dbg.cache_key(),
        dbg_san.cache_key(),
        full.cache_key(),
    }
    assert len(keys) == 5
    assert off.cache_key() == "off"


def test_parse_compiler_feedback_gcc_clang_and_ptxas() -> None:
    """Parser handles GCC -fopt-info, Clang -Rpass, and nvcc/ptxas outputs."""
    gcc_out = (
        "/tmp/k.c:12:5: optimized: loop vectorized using 32 byte vectors\n"
        "/tmp/k.c:20:5: missed: couldn't vectorize loop\n"
        "/tmp/k.c:25:5: warning: unused variable 'z'\n"
    )
    fb_gcc = parse_compiler_feedback(gcc_out, compiler="gcc", kernel_name="k")
    assert len(fb_gcc.vectorized_loops) == 1
    assert fb_gcc.vectorized_loops[0]["line"] == 12
    assert fb_gcc.vectorized_loops[0]["vector_bytes"] == 32
    assert len(fb_gcc.missed_vectorizations) == 1
    assert fb_gcc.missed_vectorizations[0]["line"] == 20
    assert len(fb_gcc.warnings) == 1

    clang_out = (
        "/tmp/k.c:8:5: remark: vectorized loop (vectorization width: 4, "
        "interleaved count: 2) [-Rpass=loop-vectorize]\n"
        "/tmp/k.c:19:5: remark: loop not vectorized: loop contains a switch "
        "[-Rpass-missed=loop-vectorize]\n"
    )
    fb_clang = parse_compiler_feedback(clang_out, compiler="clang", kernel_name="k")
    assert len(fb_clang.vectorized_loops) == 1
    assert fb_clang.vectorized_loops[0]["width"] == 4
    assert fb_clang.vectorized_loops[0]["interleave"] == 2
    assert len(fb_clang.missed_vectorizations) == 1
    assert "switch" in fb_clang.missed_vectorizations[0]["reason"]

    ptxas_out = (
        "ptxas info    : Compiling entry function 'gemm_knl' for 'sm_80'\n"
        "ptxas info    : Used 48 registers, 4096 bytes smem, 368 bytes cmem[0]\n"
        "ptxas info    : 0 bytes stack frame, "
        "0 bytes spill stores, 0 bytes spill loads\n"
    )
    fb_nvcc = parse_compiler_feedback(ptxas_out, compiler="nvcc")
    assert fb_nvcc.kernel_name == "gemm_knl"
    assert fb_nvcc.registers == 48
    assert fb_nvcc.shared_mem_bytes == 4096
    assert fb_nvcc.const_mem_bytes == 368
    assert fb_nvcc.zero_spills is True


# ---------------------------------------------------------------------------
# 3. "off" mode: zero flags & zero call timing overhead
# ---------------------------------------------------------------------------


def test_off_mode_adds_zero_flags_and_records_zero_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default 'off' mode adds zero diagnostic flags and records zero call timings."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    clear_c_cache()
    clear_native_c_cache()

    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")

    x = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    y = np.linspace(1.0, 2.0, 64, dtype=np.float64)
    out = np.zeros_like(x)

    for fn in (
        sched.compile("c"),
        sched.compile("c", backend="lir"),
        sched.compile_c(),
    ):
        diag = fn.diagnostics
        assert isinstance(diag, KernelDiagnostics)
        assert diag.mode == "off"
        assert diag.source_path is None
        assert diag.compiler_feedback is None
        assert diag.telemetry.enabled is False
        assert "-g" not in diag.compile_flags
        assert "-g1" not in diag.compile_flags
        assert "-gline-tables-only" not in diag.compile_flags
        assert "-Og" not in diag.compile_flags
        assert not any(
            f.startswith(("-fopt-info", "-Rpass", "-fsanitize"))
            for f in diag.compile_flags
        )

        for _ in range(5):
            fn(64, 2.5, x, y, out)
        np.testing.assert_allclose(out, 2.5 * x + y, rtol=1e-13, atol=1e-13)
        assert diag.telemetry.calls == 0
        assert diag.telemetry.total_ms == 0.0
        assert diag.telemetry.min_ms == 0.0
        assert diag.telemetry.median_ms == 0.0
        assert diag.telemetry.p95_ms == 0.0


# ---------------------------------------------------------------------------
# 4. "perf" / True mode: kwarg, context manager, AND LOOPTY_TELEMETRY=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("via", ["kwarg_str", "kwarg_bool", "context", "env"])
def test_perf_mode_captures_vectorization_and_call_telemetry(
    via: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'perf' captures compiler vectorization feedback, compile time, and telemetry."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / f"cache_{via}"))
    clear_c_cache()

    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")

    if via == "kwarg_str":
        fn = sched.compile("c", backend="lir", diagnostics="perf")
    elif via == "kwarg_bool":
        fn = sched.compile("c", backend="lir", diagnostics=True)
    elif via == "context":
        with enable("perf"):
            fn = sched.compile("c", backend="lir")
    else:
        monkeypatch.setenv("LOOPTY_TELEMETRY", "1")
        fn = sched.compile("c", backend="lir")

    diag = fn.diagnostics
    assert isinstance(diag, KernelDiagnostics)
    assert diag.mode == "perf"
    assert "-O3" in diag.compile_flags
    assert any(f in diag.compile_flags for f in ("-g1", "-gline-tables-only"))
    assert any(
        f in diag.compile_flags
        for f in ("-fopt-info-vec-optimized", "-Rpass=loop-vectorize")
    )
    assert diag.compile_time_ms >= 0.0
    assert diag.source_path is None
    assert diag.binary_path is not None and diag.binary_path.is_file()
    assert diag.compiler_feedback is not None
    # On GCC/Clang with -O3 + restrict pointers, axpy emits real vectorization feedback.
    fb = diag.compiler_feedback
    assert (
        len(fb.vectorized_loops) + len(fb.missed_vectorizations) > 0
        or fb.raw_diagnostics != ""
    )

    n = 1024
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    y = np.linspace(1.0, 2.0, n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)

    for _ in range(12):
        fn(n, 3.0, x, y, out)
    np.testing.assert_allclose(out, 3.0 * x + y, rtol=1e-13, atol=1e-13)

    tel = diag.telemetry
    assert isinstance(tel, CallTelemetry)
    assert tel.enabled is True
    assert tel.calls == 12
    assert tel.total_ms > 0.0
    assert 0.0 < tel.min_ms <= tel.median_ms <= tel.p95_ms <= tel.max_ms

    # Summary & JSON serialization are crisp and valid.
    summary = diag.summary()
    assert "diag_axpy" in summary
    assert "mode=perf" in summary
    assert "12 calls" in summary
    parsed = json.loads(diag.to_json())
    assert parsed["mode"] == "perf"
    assert parsed["telemetry"]["calls"] == 12
    assert parsed["compiler_feedback"] is not None

    # Reset clears call counters cleanly.
    tel.reset()
    assert tel.calls == 0
    assert tel.total_ms == 0.0
    assert tel.min_ms == 0.0


def test_native_c_and_bound_perf_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Schedule.compile_c(diagnostics='perf') and .bind() record telemetry."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache_nc"))
    clear_native_c_cache()

    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")
    fn = sched.compile_c(diagnostics="perf")

    diag = fn.diagnostics
    assert diag.mode == "perf"
    assert diag.backend == "native_c"
    assert "-O3" in diag.compile_flags
    assert diag.compiler_feedback is not None

    x = np.ones(128, dtype=np.float64)
    y = np.full(128, 2.0, dtype=np.float64)
    out = np.zeros(128, dtype=np.float64)

    fn(128, 4.0, x, y, out)
    fn(128, 4.0, x, y, out)
    assert diag.telemetry.calls == 2

    bound = fn.bind(128, 4.0, x, y, out)
    assert bound.diagnostics is diag
    for _ in range(4):
        bound()
    assert diag.telemetry.calls == 6
    np.testing.assert_allclose(out, 6.0, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 5. "debug" & "full" modes: DWARF symbols, kept .c source, cache isolation
# ---------------------------------------------------------------------------


def test_debug_mode_emits_dwarf_keeps_source_and_isolates_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'debug' emits -g/-Og + .debug_info, keeps .c on disk, isolates cache keys."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache_dbg"))
    clear_c_cache()

    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")

    fn_off = sched.compile("c", backend="lir", diagnostics="off")
    fn_dbg = sched.compile("c", backend="lir", diagnostics="debug")
    fn_off_again = sched.compile("c", backend="lir", diagnostics="off")

    # Cache isolation: debug build MUST NOT collide with or poison release build!
    assert fn_off.cache_key != fn_dbg.cache_key
    assert fn_off.so_path != fn_dbg.so_path
    assert fn_off_again.cache_key == fn_off.cache_key
    assert fn_off_again.so_path == fn_off.so_path
    assert "-g" not in fn_off_again.compile_flags
    assert "-O3" in fn_off_again.compile_flags

    # Debug flags & kept source file on disk.
    diag = fn_dbg.diagnostics
    assert diag.mode == "debug"
    assert "-g" in diag.compile_flags
    assert "-Og" in diag.compile_flags
    assert "-O3" not in diag.compile_flags
    assert diag.source_path is not None
    assert diag.source_path.is_file()
    assert diag.source_path.suffix == ".c"
    assert "diag_axpy" in diag.source_path.read_text(encoding="utf-8")
    assert diag.binary_path is not None and diag.binary_path.is_file()

    # Verify real DWARF .debug_info section in compiled shared library.
    inspector = shutil.which("readelf") or shutil.which("objdump")
    if inspector is not None:
        flag = "-S" if Path(inspector).name == "readelf" else "-h"
        sec_out = subprocess.check_output(
            [inspector, flag, str(diag.binary_path)], text=True
        )
        assert ".debug_info" in sec_out

    # Debug kernel executes accurately (and does not record call timings by default).
    x = np.arange(32, dtype=np.float64)
    y = np.ones(32, dtype=np.float64)
    out = np.zeros(32, dtype=np.float64)
    fn_dbg(32, 2.0, x, y, out)
    np.testing.assert_allclose(out, 2.0 * x + y, rtol=1e-13, atol=1e-13)
    assert diag.telemetry.enabled is False
    assert diag.telemetry.calls == 0

    # Verify c_cache_key directly separates diagnostics keys.
    k_off = c_cache_key(
        "void f(void){}", compiler_id="gcc", cflags=("-O3",), openmp=False, isa_tag="x"
    )
    k_dbg = c_cache_key(
        "void f(void){}",
        compiler_id="gcc",
        cflags=("-O3",),
        openmp=False,
        isa_tag="x",
        diagnostics_key=DiagnosticsConfig("debug").cache_key(),
    )
    assert k_off != k_dbg


def test_full_mode_combines_debug_symbols_vectorization_source_and_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'full' emits -g + vectorization report + keeps .c source + records calls."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache_full"))
    clear_c_cache()

    sched = Schedule(_make_scale_kernel(), target="c")
    fn = sched.compile("c", diagnostics="full")
    diag = fn.diagnostics

    assert diag.mode == "full"
    assert "-g" in diag.compile_flags
    assert "-O3" in diag.compile_flags
    assert diag.source_path is not None and diag.source_path.is_file()
    assert diag.compiler_feedback is not None
    assert diag.telemetry.enabled is True

    x = np.arange(64, dtype=np.float64)
    out = np.zeros(64, dtype=np.float64)
    fn(64, x, out)
    fn(64, x, out)
    np.testing.assert_allclose(out, 2.0 * x + 1.0, rtol=1e-13, atol=1e-13)
    assert diag.telemetry.calls == 2


# ---------------------------------------------------------------------------
# 6. sanitize=True: ASan + UBSan flags & real OOB/UB catching
# ---------------------------------------------------------------------------


def test_sanitize_guard_and_catches_oob_and_ub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sanitize=True emits -fsanitize=address,undefined and catches OOB & UB."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache_san"))
    clear_c_cache()

    san_cfg = DiagnosticsConfig("debug", sanitize=True)
    # Without LD_PRELOAD of libasan, in-process dlopen fails cleanly with an
    # actionable RuntimeError instead of aborting the interpreter.
    if not loopty.diagnostics.asan_runtime_loaded():
        with pytest.raises(RuntimeError, match="LD_PRELOAD|DYLD_INSERT_LIBRARIES"):
            compile_c_source_cached(
                "void san_ok(int n, double *x) { for (int i=0;i<n;++i) x[i]=i; }\n",
                entry_name="san_ok",
                diagnostics=san_cfg,
                cache=False,
            )

    libasan = asan_preload_path()
    if libasan is None or sys.platform == "win32":
        pytest.skip("shared libasan not available on this host")

    preload_var = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    sub_env = {
        **os.environ,
        "PYTHONPATH": str(REPO_SRC),
        "LOOPTY_CACHE_DIR": str(tmp_path / "cache_san_sub"),
        preload_var: libasan,
        "ASAN_OPTIONS": "detect_leaks=0",
    }

    # 1. Valid Loopty-emitted C99 kernel runs cleanly under ASan+UBSan and
    #    records sanitizer flags (pure-C subprocess avoids C++ extension
    #    __cxa_throw interceptor conflicts on standalone Python builds).
    scale_c_source = Schedule(_make_scale_kernel(), target="c").compile(
        "c", backend="lir"
    ).c_source
    c_src_file = tmp_path / "san_scale_src.c"
    c_src_file.write_text(scale_c_source, encoding="utf-8")

    ok_script = (
        "import ctypes\n"
        "from pathlib import Path\n"
        "from loopty.backends.c_cache import compile_c_source_cached\n"
        "from loopty.diagnostics import DiagnosticsConfig, build_kernel_diagnostics\n"
        f"c_src = Path({str(c_src_file)!r}).read_text(encoding='utf-8')\n"
        "cfg = DiagnosticsConfig('debug', sanitize=True)\n"
        "shared = compile_c_source_cached(\n"
        "    c_src, entry_name='diag_scale', cache=False, diagnostics=cfg,\n"
        ")\n"
        "assert '-fsanitize=address,undefined' in shared.compile_flags\n"
        "assert '-fno-sanitize-recover=undefined' in shared.compile_flags\n"
        "diag = build_kernel_diagnostics(\n"
        "    kernel_name='diag_scale', backend='lir_c', compiler='cc',\n"
        "    compile_flags=shared.compile_flags,\n"
        "    compile_time_ms=shared.load_time_ms, config=cfg,\n"
        "    source_path=shared.source_path, binary_path=shared.so_path,\n"
        ")\n"
        "assert diag.sanitize is True\n"
        "assert diag.source_path is not None and diag.source_path.is_file()\n"
        "shared.fn.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]\n"
        "x = (ctypes.c_double * 16)(*range(16))\n"
        "out = (ctypes.c_double * 16)()\n"
        "shared.fn(16, ctypes.byref(x), ctypes.byref(out))\n"
        "for i in range(16):\n"
        "    assert abs(out[i] - (2.0 * i + 1.0)) < 1e-12\n"
        "print('SAN_OK')\n"
    )
    proc_ok = subprocess.run(
        [sys.executable, "-c", ok_script],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "SAN_OK" in proc_ok.stdout

    # 2. Deliberate heap OOB write is caught cleanly by ASan.
    oob_script = (
        "import ctypes\n"
        "from loopty.backends.c_cache import compile_c_source_cached\n"
        "from loopty.diagnostics import DiagnosticsConfig\n"
        "src = (\n"
        "    '#include <stdlib.h>\\n'\n"
        "    'void trig_oob(int n) {'\n"
        "    ' double *p = (double*)malloc((size_t)n * sizeof(double));'\n"
        "    ' p[n] = 42.0; free(p); }\\n'\n"
        ")\n"
        "lib = compile_c_source_cached(\n"
        "    src, entry_name='trig_oob', cache=False,\n"
        "    diagnostics=DiagnosticsConfig('debug', sanitize=True),\n"
        ")\n"
        "lib.fn.argtypes = [ctypes.c_int]\n"
        "lib.fn(4)\n"
    )
    proc_oob = subprocess.run(
        [sys.executable, "-c", oob_script],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc_oob.returncode != 0
    assert (
        "AddressSanitizer" in proc_oob.stderr
        or "runtime error:" in proc_oob.stderr
    )

    # 3. Deliberate invalid bit-shift UB is caught cleanly by UBSan.
    ub_script = (
        "import ctypes\n"
        "from loopty.backends.c_cache import compile_c_source_cached\n"
        "from loopty.diagnostics import DiagnosticsConfig\n"
        "src = 'void trig_ub(int s) { volatile int y = 1 << s; (void)y; }\\n'\n"
        "lib = compile_c_source_cached(\n"
        "    src, entry_name='trig_ub', cache=False,\n"
        "    diagnostics=DiagnosticsConfig('debug', sanitize=True),\n"
        ")\n"
        "lib.fn.argtypes = [ctypes.c_int]\n"
        "lib.fn(40)\n"
    )
    proc_ub = subprocess.run(
        [sys.executable, "-c", ub_script],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc_ub.returncode != 0
    assert "runtime error:" in proc_ub.stderr


# ---------------------------------------------------------------------------
# 7. StageBundle.compile(..., diagnostics="perf"): precision_floor, summary, JSON
# ---------------------------------------------------------------------------


def test_stage_bundle_diagnostics_summary_json_and_precision_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """StageBundle.compile(diagnostics='perf') exposes summary, JSON, precision."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache_sb"))
    clear_c_cache()

    k1 = _make_scale_kernel()
    k2 = _make_axpy_kernel()

    bundle = StageBundle(
        {"scale": Schedule(k1, target="c"), "axpy": Schedule(k2, target="c")},
        name="diag_solver",
        check_cancellation=True,
    )
    compiled = bundle.compile(diagnostics="perf")

    diag = compiled.diagnostics
    assert isinstance(diag, KernelDiagnostics)
    assert diag.mode == "perf"
    assert diag.backend == "stage_bundle"
    assert diag.kernel_name == "diag_solver"
    assert diag.precision_floor is not None
    assert diag.precision_floor == pytest.approx(compiled.precision_floor)
    assert diag.numeric_lint_count == 0
    assert diag.evidence_tier is not None and "ISL-decided" in diag.evidence_tier
    assert diag.compiler_feedback is not None

    x = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    mid = np.zeros(64, dtype=np.float64)
    out = np.zeros(64, dtype=np.float64)

    for _ in range(5):
        compiled["scale"](64, x, mid)
        compiled["axpy"](64, 2.0, mid, x, out)

    np.testing.assert_allclose(out, 2.0 * (2.0 * x + 1.0) + x, rtol=1e-13, atol=1e-13)

    # Per-stage and bundle-level telemetry roll up cleanly without double counting.
    assert compiled["scale"].diagnostics.telemetry.calls == 5
    assert compiled["axpy"].diagnostics.telemetry.calls == 5
    assert diag.telemetry.calls == 10
    assert diag.telemetry.min_ms > 0.0
    assert diag.telemetry.min_ms <= diag.telemetry.median_ms <= diag.telemetry.p95_ms

    # Crisp summary & JSON export include precision_floor and telemetry.
    summary = diag.summary()
    assert "diag_solver" in summary
    assert "precision_floor=" in summary
    assert "numeric_lint=0" in summary
    assert "10 calls" in summary

    payload = json.loads(diag.to_json())
    assert payload["kernel_name"] == "diag_solver"
    assert payload["mode"] == "perf"
    assert payload["precision_floor"] == pytest.approx(compiled.precision_floor)
    assert payload["numeric_lint_count"] == 0
    assert payload["telemetry"]["calls"] == 10
    assert payload["evidence_tier"] is not None
