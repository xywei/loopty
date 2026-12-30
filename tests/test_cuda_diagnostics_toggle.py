# SPDX-License-Identifier: MIT
"""Host-runnable unit tests for Loopty's single-toggle CUDA diagnostics wiring.

Verifies without requiring a GPU, real ``nvcc``, or ``cuda.core``:
1. ``nvcc`` flag assembly in ``backends/cuda/build.py`` for ``off``, ``perf``,
   ``debug``, and ``full`` (including stripping ``-O3``/``-DNDEBUG`` under
   ``debug`` ``-G`` and preserving paired ``-Xptxas`` flags without duplicates).
2. Cubin cache-key isolation via ``cfg.cache_key()`` so ``debug`` (``-g -G``),
   ``perf``, and ``full`` builds NEVER collide with or poison ``off`` cubins.
3. Toggle precedence (explicit kwarg > context manager > ``LOOPTY_*`` env vars)
   across ``build_cubin``, ``build_kernel``, ``CudaKernel``, and ``compiled``.
4. ``CudaKernel.diagnostics`` (``KernelDiagnostics``) populated with ``ptxas``
   ``CompilerFeedback`` (register, smem, cmem, stack frame, and spill parsing)
   into ``.summary()`` and ``.to_json()``, plus ``source_path``/``binary_path``.
5. Zero ``perf_counter()`` overhead on hot ``CudaKernel.__call__`` and
   ``launch_raw`` paths when ``mode == "off"`` (or ``"debug"``), and accurate
   ``CallTelemetry`` recording when ``mode in ("perf", "full")``.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import loopy as lp
import numpy as np
import pytest

from loopty.backends.cuda import CudaTarget, build, executor
from loopty.backends.cuda.build import Build, _apply_cuda_diagnostic_flags, build_cubin
from loopty.backends.cuda.executor import ArrayView, CudaKernel, compiled
from loopty.diagnostics import (
    CallTelemetry,
    DiagnosticsConfig,
    KernelDiagnostics,
    enable,
)

_DIAG_ENV_VARS = (
    "LOOPTY_DIAGNOSTICS",
    "LOOPTY_TELEMETRY",
    "LOOPTY_DEBUG",
    "LOOPTY_SANITIZE",
)

_PTXAS_ZERO_SPILL_LOG = (
    "ptxas info    : 0 bytes gmem\n"
    "ptxas info    : Compiling entry function 'scale_cuda' for 'sm_80'\n"
    "ptxas info    : Function properties for scale_cuda\n"
    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    "ptxas info    : Used 32 registers, 2048 bytes smem, 368 bytes cmem[0]\n"
)

_PTXAS_SPILL_LOG = (
    "ptxas info    : 0 bytes gmem\n"
    "ptxas info    : Compiling entry function 'scale_cuda' for 'sm_80'\n"
    "ptxas info    : Function properties for scale_cuda\n"
    "    32 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads\n"
    "ptxas warning : Registers are spilled to local memory in function "
    "'scale_cuda', 16 bytes spill stores, 24 bytes spill loads\n"
    "ptxas info    : Used 64 registers, 4096 bytes smem, 384 bytes cmem[0]\n"
)


@pytest.fixture(autouse=True)
def _clean_diag_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep diagnostics env vars and nvcc version cache isolated per test."""
    for var in _DIAG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    build._version.cache_clear()


def _make_script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_fake_toolchain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ptxas_log: str = _PTXAS_ZERO_SPILL_LOG,
) -> dict[str, Any]:
    """Create executable fake ``nvcc``, ``g++``, and ``cuobjdump`` scripts."""
    log_file = tmp_path / "ptxas_fixture.log"
    log_file.write_text(ptxas_log, encoding="utf-8")
    invocations_file = tmp_path / "nvcc_invocations.txt"

    ccbin = _make_script(tmp_path / "g++", "echo 'g++ (GCC) 14.2.0'")
    nvcc = _make_script(
        tmp_path / "nvcc",
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Cuda compilation tools, release 12.8, V12.8.0"\n'
        "  exit 0\n"
        "fi\n"
        f'printf "%s\\n" "$*" >> "{invocations_file}"\n'
        f'cat "{log_file}" >&2\n'
        'out=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "-o" ]; then out="$2"; shift 2; continue; fi\n'
        "  shift\n"
        "done\n"
        'printf "CUBIN" > "$out"\n',
    )
    _make_script(tmp_path / "cuobjdump", 'echo "/* fake SASS */"')

    monkeypatch.setenv("LOOPTY_NVCC_CCBIN", str(ccbin))
    return {
        "nvcc": str(nvcc),
        "ccbin": str(ccbin),
        "invocations_file": invocations_file,
    }


def _make_1d_t_unit(name: str = "scale_cuda") -> lp.TranslationUnit:
    knl = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        "y[i] = 2.0 * x[i]",
        [
            lp.GlobalArg("x", np.float32, shape=("n",)),
            lp.GlobalArg("y", np.float32, shape=("n",)),
            lp.ValueArg("n", np.int32),
        ],
        target=CudaTarget("sm_80"),
        name=name,
        lang_version=(2018, 2),
    )
    return lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")


def _install_fake_cuda_core(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Install a minimal fake ``cuda.core`` into ``sys.modules``."""
    launches: list[Any] = []

    class FakeStream:
        def __init__(self, handle: int) -> None:
            self.handle = handle

    class FakeDevice:
        def __init__(self, device_id: int) -> None:
            self.device_id = device_id

        def set_current(self) -> None:
            pass

    class FakeObjectCode:
        @classmethod
        def from_cubin(cls, cubin: bytes, *, name: str) -> FakeObjectCode:
            return cls()

        def get_kernel(self, name: str) -> str:
            return f"fn:{name}"

    class FakeLaunchConfig:
        def __init__(
            self, *, grid: tuple[int, ...], block: tuple[int, ...]
        ) -> None:
            self.grid = grid
            self.block = block

    class FakeSMV:
        pass

    def fake_launch(
        stream: FakeStream, config: FakeLaunchConfig, fn: str, *args: Any
    ) -> None:
        launches.append((stream.handle, config.grid, config.block, fn, args))

    cuda_pkg: Any = types.ModuleType("cuda")
    core_mod: Any = types.ModuleType("cuda.core")
    utils_mod: Any = types.ModuleType("cuda.core.utils")

    core_mod.Device = FakeDevice
    core_mod.Stream = FakeStream
    core_mod.ObjectCode = FakeObjectCode
    core_mod.LaunchConfig = FakeLaunchConfig
    core_mod.LEGACY_DEFAULT_STREAM = FakeStream(0)
    core_mod.launch = fake_launch
    core_mod.utils = utils_mod
    utils_mod.StridedMemoryView = FakeSMV
    cuda_pkg.core = core_mod

    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.core", core_mod)
    monkeypatch.setitem(sys.modules, "cuda.core.utils", utils_mod)
    return launches


# ---------------------------------------------------------------------------
# 1. nvcc flag assembly across off / perf / debug / full
# ---------------------------------------------------------------------------


def test_cuda_flag_assembly_for_all_modes_and_paired_xptxas() -> None:
    """Flag merging handles off/perf/debug/full cleanly without corrupting pairs."""
    f_off = _apply_cuda_diagnostic_flags(build.FLAGS, DiagnosticsConfig("off"))
    assert f_off == build.FLAGS
    assert "-O3" in f_off
    assert "-DNDEBUG" in f_off
    assert "-g" not in f_off
    assert "-G" not in f_off

    f_perf = _apply_cuda_diagnostic_flags(build.FLAGS, DiagnosticsConfig("perf"))
    assert "-O3" in f_perf
    assert "-lineinfo" in f_perf
    assert "-Xptxas" in f_perf
    assert f_perf.count("-lineinfo") == 1
    assert f_perf.count("-Xptxas") == 1
    assert "-g" not in f_perf
    assert "-G" not in f_perf

    f_dbg = _apply_cuda_diagnostic_flags(build.FLAGS, DiagnosticsConfig("debug"))
    assert "-g" in f_dbg
    assert "-G" in f_dbg
    assert "-lineinfo" in f_dbg
    assert f_dbg.count("-lineinfo") == 1
    assert "-O3" not in f_dbg
    assert "-DNDEBUG" not in f_dbg

    f_full = _apply_cuda_diagnostic_flags(build.FLAGS, DiagnosticsConfig("full"))
    assert "-g" in f_full
    assert "-G" not in f_full
    assert "-O3" in f_full
    assert "-lineinfo" in f_full
    assert f_full.count("-Xptxas") == 1

    # Paired -Xptxas flags in extra_flags are preserved without clobbering.
    minimal_base = ("-cubin", "-O3")
    merged = _apply_cuda_diagnostic_flags(
        minimal_base,
        DiagnosticsConfig("perf"),
        extra_flags=("-Xptxas", "-maxrregcount=64"),
    )
    idx = merged.index("-Xptxas")
    assert merged[idx + 1] == "-v,-warn-spills,-warn-lmem-usage"


# ---------------------------------------------------------------------------
# 2. Cubin cache-key isolation & real build_cubin flag verification
# ---------------------------------------------------------------------------


def test_build_cubin_isolates_cache_keys_and_assembles_nvcc_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'debug' (-g -G), 'perf', and 'full' cubins NEVER collide with 'off'."""
    tc = _make_fake_toolchain(tmp_path, monkeypatch, ptxas_log=_PTXAS_SPILL_LOG)
    cache_root = tmp_path / "build_cache"
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", str(cache_root))

    src = '__global__ void scale_cuda(float *y, const float *x, int n) {}\n'

    b_off = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"], diagnostics="off")
    b_perf = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"], diagnostics="perf")
    b_dbg = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"], diagnostics="debug")
    b_full = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"], diagnostics="full")

    # All four modes have strictly distinct cache keys & directories.
    keys = {b_off.key, b_perf.key, b_dbg.key, b_full.key}
    assert len(keys) == 4
    assert all(b.cached is False for b in (b_off, b_perf, b_dbg, b_full))
    assert all(b.directory is not None and b.directory.is_dir() for b in (
        b_off, b_perf, b_dbg, b_full
    ))

    # Rebuilding 'off' hits the release cache (never poisoned by 'debug'!).
    b_off_hit = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"], diagnostics="off")
    assert b_off_hit.cached is True
    assert b_off_hit.key == b_off.key
    assert b_off_hit.directory == b_off.directory
    assert "-g" not in b_off_hit.command
    assert "-G" not in b_off_hit.command
    assert "-O3" in b_off_hit.command

    # Verify assembled nvcc flags per mode.
    assert "-g" not in b_off.command and "-G" not in b_off.command
    assert "-O3" in b_off.command

    assert "-g" not in b_perf.command and "-G" not in b_perf.command
    assert "-O3" in b_perf.command
    assert "-lineinfo" in b_perf.command
    assert "-Xptxas" in b_perf.command

    assert "-g" in b_dbg.command and "-G" in b_dbg.command
    assert "-lineinfo" in b_dbg.command
    assert "-O3" not in b_dbg.command
    assert "-DNDEBUG" not in b_dbg.command

    assert "-g" in b_full.command and "-G" not in b_full.command
    assert "-O3" in b_full.command
    assert "-lineinfo" in b_full.command
    assert "-Xptxas" in b_full.command

    # Source & binary paths exist on disk when cached.
    assert b_dbg.source_path is not None and b_dbg.source_path.is_file()
    assert b_dbg.binary_path is not None and b_dbg.binary_path.is_file()

    # key() directly isolates identical flags when diagnostics_key differs.
    k_off = build.key(src, ("-O3",), nvcc=tc["nvcc"], ccbin=tc["ccbin"])
    k_perf = build.key(
        src,
        ("-O3",),
        nvcc=tc["nvcc"],
        ccbin=tc["ccbin"],
        diagnostics_key=DiagnosticsConfig("perf").cache_key(),
    )
    k_dbg = build.key(
        src,
        ("-O3",),
        nvcc=tc["nvcc"],
        ccbin=tc["ccbin"],
        diagnostics_key=DiagnosticsConfig("debug").cache_key(),
    )
    assert len({k_off, k_perf, k_dbg}) == 3


# ---------------------------------------------------------------------------
# 3. Toggle precedence (kwarg > context manager > env vars)
# ---------------------------------------------------------------------------


def test_toggle_precedence_in_build_cubin_and_cuda_kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Precedence is strictly: kwarg > context manager > LOOPTY_* env vars."""
    tc = _make_fake_toolchain(tmp_path, monkeypatch)
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", "off")
    src = "__global__ void k(void) {}\n"

    # Env var alone activates debug mode.
    monkeypatch.setenv("LOOPTY_DEBUG", "1")
    b_env = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"])
    assert "-g" in b_env.command and "-G" in b_env.command

    # LOOPTY_DEBUG=1 + LOOPTY_TELEMETRY=1 -> full (-g + -O3, no -G).
    monkeypatch.setenv("LOOPTY_TELEMETRY", "1")
    b_env_full = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"])
    assert "-g" in b_env_full.command
    assert "-G" not in b_env_full.command
    assert "-O3" in b_env_full.command

    # Context manager overrides env vars.
    with enable("off"):
        b_ctx = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"])
        assert "-g" not in b_ctx.command and "-G" not in b_ctx.command
        # Explicit kwarg overrides context manager.
        b_kw = build_cubin(src, arch="sm_80", nvcc=tc["nvcc"], diagnostics="debug")
        assert "-g" in b_kw.command and "-G" in b_kw.command

    # Verify CudaKernel / compiled() forwards resolved DiagnosticsConfig.
    seen: list[DiagnosticsConfig] = []

    def _fake_build_kernel(t_unit: Any, **kwargs: Any) -> Build:
        seen.append(kwargs["diagnostics"])
        return Build(
            "k",
            tmp_path,
            b"cubin",
            ("/usr/bin/nvcc", "-cubin", "-O3", "-o", "k.cubin", "k.cu"),
            _PTXAS_ZERO_SPILL_LOG,
            "",
            cached=False,
        )

    monkeypatch.setattr(build, "build_kernel", _fake_build_kernel)
    t_unit = _make_1d_t_unit()

    # Env LOOPTY_DIAGNOSTICS overrides LOOPTY_DEBUG/LOOPTY_TELEMETRY.
    monkeypatch.setenv("LOOPTY_DIAGNOSTICS", "perf")
    k_env = compiled(t_unit)
    assert k_env.diagnostics.mode == "perf"
    assert seen[-1].mode == "perf"

    with enable("debug"):
        k_ctx = CudaKernel(t_unit)
        assert k_ctx.diagnostics.mode == "debug"
        assert seen[-1].mode == "debug"

        k_override = compiled(t_unit, diagnostics=False)
        assert k_override.diagnostics.mode == "off"
        assert seen[-1].mode == "off"


# ---------------------------------------------------------------------------
# 4. ptxas spill parsing into KernelDiagnostics.summary() & source/binary paths
# ---------------------------------------------------------------------------


def test_cuda_kernel_diagnostics_parses_ptxas_spills_and_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ptxas registers, smem, cmem, and spills flow into .diagnostics.summary()."""
    build_dir = tmp_path / "cached_cubin"
    build_dir.mkdir()
    (build_dir / "kernel.cu").write_text("// cuda source\n", encoding="utf-8")
    (build_dir / "kernel.cubin").write_bytes(b"CUBIN")

    fake_spill_build = Build(
        key="abc123",
        directory=build_dir,
        cubin=b"CUBIN",
        command=(
            "/usr/local/cuda/bin/nvcc",
            "-cubin",
            "-std=c++17",
            "-O3",
            "-g",
            "-lineinfo",
            "-Xptxas",
            "-v,-warn-spills,-warn-lmem-usage",
            "-arch=sm_80",
            "-o",
            str(build_dir / "kernel.cubin"),
            str(build_dir / "kernel.cu"),
        ),
        ptxas_log=_PTXAS_SPILL_LOG,
        sass="/* sass */",
        cached=False,
        compile_time_ms=42.5,
    )
    monkeypatch.setattr(
        build, "build_kernel", lambda t_unit, **kwargs: fake_spill_build
    )

    t_unit = _make_1d_t_unit("scale_cuda")

    # Full mode: parses ptxas feedback, keeps source/binary paths, enables telemetry.
    knl_full = CudaKernel(t_unit, diagnostics="full")
    diag = knl_full.diagnostics
    assert isinstance(diag, KernelDiagnostics)
    assert diag.mode == "full"
    assert diag.backend == "cuda"
    assert diag.kernel_name == "scale_cuda"
    assert diag.compiler == "/usr/local/cuda/bin/nvcc"
    assert diag.compile_time_ms == pytest.approx(42.5)
    assert "-g" in diag.compile_flags
    assert "-O3" in diag.compile_flags
    assert "-o" not in diag.compile_flags
    assert diag.source_path == build_dir / "kernel.cu"
    assert diag.binary_path == build_dir / "kernel.cubin"
    assert diag.cache_hit is False
    assert diag.cache_tier == "compile"

    fb = diag.compiler_feedback
    assert fb is not None
    assert fb.registers == 64
    assert fb.shared_mem_bytes == 4096
    assert fb.const_mem_bytes == 384
    assert fb.stack_frame_bytes == 32
    assert fb.spill_stores_bytes == 16
    assert fb.spill_loads_bytes == 24
    assert fb.zero_spills is False

    summary = diag.summary()
    assert "scale_cuda" in summary
    assert "mode=full, backend=cuda" in summary
    assert "64 regs, spills=16B/24B, smem=4096B" in summary
    assert str(build_dir / "kernel.cu") in summary
    assert str(build_dir / "kernel.cubin") in summary

    payload = json.loads(diag.to_json())
    assert payload["backend"] == "cuda"
    assert payload["compiler_feedback"]["registers"] == 64
    assert payload["compiler_feedback"]["spill_stores_bytes"] == 16
    assert payload["compiler_feedback"]["spill_loads_bytes"] == 24
    assert payload["source_path"] == str(build_dir / "kernel.cu")
    assert payload["binary_path"] == str(build_dir / "kernel.cubin")

    # Perf mode: parses ptxas feedback, omits source_path (keep_source=False).
    knl_perf = CudaKernel(t_unit, diagnostics="perf")
    assert knl_perf.diagnostics.source_path is None
    assert knl_perf.diagnostics.binary_path == build_dir / "kernel.cubin"
    assert knl_perf.diagnostics.compiler_feedback is not None
    assert knl_perf.diagnostics.compiler_feedback.spill_stores_bytes == 16

    # Zero-spill ptxas log reports zero_spills is True.
    fake_clean = Build(
        key="clean1",
        directory=build_dir,
        cubin=b"CUBIN",
        command=("nvcc", "-cubin", "-O3", "-o", "k.cubin", "k.cu"),
        ptxas_log=_PTXAS_ZERO_SPILL_LOG,
        sass="",
        cached=True,
    )
    monkeypatch.setattr(build, "build_kernel", lambda t_unit, **kwargs: fake_clean)
    knl_clean = CudaKernel(t_unit, diagnostics=True)
    assert knl_clean.diagnostics.cache_hit is True
    assert knl_clean.diagnostics.cache_tier == "disk"
    assert knl_clean.diagnostics.compiler_feedback is not None
    assert knl_clean.diagnostics.compiler_feedback.zero_spills is True
    assert "32 regs, spills=0B/0B, smem=2048B" in knl_clean.diagnostics.summary()


# ---------------------------------------------------------------------------
# 5. Zero timing overhead when "off" vs active CallTelemetry in "perf"/"full"
# ---------------------------------------------------------------------------


def test_cuda_kernel_zero_timing_overhead_when_off_and_telemetry_when_perf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'off'/'debug' bypass perf_counter completely; 'perf'/'full' record telemetry."""
    launches = _install_fake_cuda_core(monkeypatch)
    fake_build = Build(
        key="k",
        directory=None,
        cubin=b"CUBIN",
        command=("nvcc", "-cubin", "-O3", "-o", "k.cubin", "k.cu"),
        ptxas_log=_PTXAS_ZERO_SPILL_LOG,
        sass="",
        cached=False,
    )
    monkeypatch.setattr(build, "build_kernel", lambda t_unit, **kwargs: fake_build)

    t_unit = _make_1d_t_unit("scale_cuda")
    x = ArrayView(1 << 20, (256,), (1,), 4, "f", False, 0, dtype_name="float32")
    y = ArrayView(2 << 20, (256,), (1,), 4, "f", False, 0, dtype_name="float32")

    # 1. 'off' mode: no feedback, disabled telemetry, ZERO perf_counter calls.
    knl_off = CudaKernel(t_unit, diagnostics="off")
    assert knl_off.diagnostics.mode == "off"
    assert knl_off.diagnostics.compiler_feedback is None
    assert knl_off.diagnostics.telemetry.enabled is False
    assert knl_off._record_telemetry is None

    prepared_off = knl_off.prepare_launch(x=x, y=y)

    def _boom_perf_counter() -> float:
        raise AssertionError("perf_counter must NOT be called when diagnostics='off'")

    with monkeypatch.context() as mp:
        mp.setattr(executor.time, "perf_counter", _boom_perf_counter)
        for _ in range(5):
            knl_off(x=x, y=y)
            knl_off.launch_raw(prepared_off)

    assert len(launches) == 10
    assert knl_off.diagnostics.telemetry.calls == 0
    assert knl_off.diagnostics.telemetry.total_ms == 0.0

    # 2. 'debug' mode: also zero perf_counter overhead on launch hot path.
    knl_dbg = CudaKernel(t_unit, diagnostics="debug")
    assert knl_dbg.diagnostics.telemetry.enabled is False
    assert knl_dbg._record_telemetry is None
    with monkeypatch.context() as mp:
        mp.setattr(executor.time, "perf_counter", _boom_perf_counter)
        knl_dbg(x=x, y=y)
    assert knl_dbg.diagnostics.telemetry.calls == 0

    # 3. 'perf' mode: records both __call__ and launch_raw timings accurately.
    knl_perf = CudaKernel(t_unit, diagnostics="perf")
    tel = knl_perf.diagnostics.telemetry
    assert isinstance(tel, CallTelemetry)
    assert tel.enabled is True
    prepared_perf = knl_perf.prepare_launch(x=x, y=y)

    for _ in range(4):
        knl_perf(x=x, y=y)
    for _ in range(3):
        knl_perf.launch_raw(prepared_perf)

    assert tel.calls == 7
    assert tel.total_ms > 0.0
    assert 0.0 < tel.min_ms <= tel.median_ms <= tel.p95_ms <= tel.max_ms
    assert "7 calls" in knl_perf.diagnostics.summary()

    tel.reset()
    assert tel.calls == 0
    assert tel.total_ms == 0.0
