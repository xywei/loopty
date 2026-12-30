"""Tests for declarative CPU, WebAssembly, and unified hardware arch registries."""

from __future__ import annotations

import platform
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

import loopty
from loopty.backends.c_isa_simd import (
    HostCIsa,
    detect_host_c_isa,
    preferred_c_bf16_isa,
    preferred_c_vnni_isa,
)
from loopty.backends.hw_arch import (
    BUILTIN_CPU_ARCHES,
    BUILTIN_WASM_ARCHES,
    CpuArchSpec,
    CustomHardwareSpec,
    HardwareSpec,
    WasmArchSpec,
    detect_cpu_arch,
    get_cpu_arch,
    get_wasm_arch,
    list_cpu_arches,
    list_hardware_arches,
    list_wasm_arches,
    parse_cpuinfo_flags,
    register_cpu_arch,
    register_hardware_arch,
    register_wasm_arch,
    resolve_cpu_arch,
    resolve_hardware_arch,
    resolve_wasm_arch,
    select_cpu_arch_from_flags,
    temporary_cpu_arch,
    temporary_hardware_arch,
    temporary_wasm_arch,
    unregister_cpu_arch,
    unregister_hardware_arch,
    unregister_wasm_arch,
)

# ---------------------------------------------------------------------------
# 1. Lazy Import Hygiene & Public Surface Cap
# ---------------------------------------------------------------------------


def test_hw_arch_zero_heavy_top_level_imports() -> None:
    probe = """import sys
import loopty.backends.hw_arch as hw
for mod in ("numpy", "islpy", "loopy", "pyopencl", "lanky", "scipy", "sympy"):
    assert mod not in sys.modules, f"{mod} eagerly imported by hw_arch"
assert hw.get_cpu_arch("x86_64_avx2").vector_width_bytes == 32
assert hw.get_wasm_arch("wasm32_simd128").vector_width_bytes == 16
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
    assert len(loopty.__all__) <= 100


# ---------------------------------------------------------------------------
# 2. Built-in CPU Architecture Specs & Registry
# ---------------------------------------------------------------------------


EXPECTED_BUILTIN_CPUS: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "x86_64_baseline": ("x86_64", 16, ("sse2",)),
    "x86_64_v2": ("x86_64", 16, ("sse2", "sse4_2", "popcnt")),
    "x86_64_avx2": ("x86_64", 32, ("avx2", "fma", "f16c")),
    "x86_64_avx512": (
        "x86_64",
        64,
        ("avx512f", "avx512dq", "avx512bw", "avx512vl", "fma"),
    ),
    "x86_64_avx512_bf16": (
        "x86_64",
        64,
        ("avx512f", "bf16", "avx512_bf16", "vnni", "avx512_vnni"),
    ),
    "x86_64_amx": (
        "x86_64",
        64,
        ("amx_tile", "amx_bf16", "amx_int8", "amx_fp16", "bf16", "fp16"),
    ),
    "aarch64_neon": ("aarch64", 16, ("neon", "fma")),
    "aarch64_neon_fp16": ("aarch64", 16, ("neon", "fp16", "bf16", "dotprod")),
    "aarch64_sve": ("aarch64", 16, ("neon", "fma", "fp16", "sve")),
    "aarch64_apple_m": (
        "aarch64",
        16,
        ("neon", "fp16", "bf16", "dotprod", "apple_amx"),
    ),
    "riscv64_rvv": ("riscv64", 16, ("rvv", "fma")),
}


@pytest.mark.parametrize(
    ("arch", "expected"),
    list(EXPECTED_BUILTIN_CPUS.items()),
)
def test_builtin_cpu_specs_complete_and_conformant(
    arch: str, expected: tuple[str, int, tuple[str, ...]]
) -> None:
    family, width_bytes, required_caps = expected
    assert arch in BUILTIN_CPU_ARCHES
    spec = get_cpu_arch(arch)
    assert isinstance(spec, CpuArchSpec)
    assert isinstance(spec, HardwareSpec)
    assert spec.arch == arch
    assert spec.family == family
    assert spec.backend == "cpu"
    assert spec.vector_width_bytes == width_bytes
    assert spec.supports_all(required_caps)
    for cap in required_caps:
        assert spec.supports(cap)
        spec.require(cap)
    assert resolve_cpu_arch(arch) is spec
    assert resolve_cpu_arch(spec) is spec
    assert resolve_hardware_arch(arch) is spec
    assert resolve_hardware_arch(f"cpu:{arch}") is spec


def test_cpu_spec_flags_gcc_vs_clang_and_msvc() -> None:
    assert get_cpu_arch("x86_64_baseline").compiler_flags("gcc") == ("-march=x86-64",)
    assert get_cpu_arch("x86_64_v2").compiler_flags("gcc") == ("-march=x86-64-v2",)
    assert get_cpu_arch("x86_64_avx2").compiler_flags("gcc") == (
        "-mavx2",
        "-mfma",
        "-mf16c",
    )
    assert get_cpu_arch("x86_64_avx512").compiler_flags("clang") == (
        "-mavx512f",
        "-mavx512dq",
        "-mavx512bw",
        "-mavx512vl",
        "-mfma",
    )
    bf16_flags = get_cpu_arch("x86_64_avx512_bf16").compiler_flags("gcc")
    assert "-mavx512bf16" in bf16_flags
    assert "-mavx512vnni" in bf16_flags

    amx = get_cpu_arch("x86_64_amx")
    assert amx.tile_bytes == 1024
    assert "-mamx-tile" in amx.compiler_flags("gcc")
    assert "-mamx-bf16" in amx.compiler_flags("clang")

    assert get_cpu_arch("aarch64_neon").compiler_flags("gcc") == ("-march=armv8-a",)
    assert get_cpu_arch("aarch64_neon_fp16").compiler_flags("gcc") == (
        "-march=armv8.4-a+fp16+bf16+dotprod",
    )
    sve = get_cpu_arch("aarch64_sve")
    assert sve.scalable_vector is True
    assert sve.compiler_flags("gcc") == ("-march=armv8.2-a+sve",)

    # Distinct GCC vs Clang flag generation on Apple Silicon
    apple = get_cpu_arch("aarch64_apple_m")
    assert apple.compiler_flags("gcc") == ("-march=armv8.5-a+fp16+bf16+dotprod",)
    assert apple.compiler_flags("clang") == ("-mcpu=apple-m1",)
    assert apple.compiler_flags("apple-clang") == ("-mcpu=apple-m1",)

    rvv = get_cpu_arch("riscv64_rvv")
    assert rvv.scalable_vector is True
    assert rvv.compiler_flags("gcc") == ("-march=rv64gcv",)
    assert rvv.compiler_flags("clang") == ("-march=rv64gcv",)

    # MSVC flags
    assert get_cpu_arch("x86_64_avx2").compiler_flags("msvc") == ("/arch:AVX2",)
    assert get_cpu_arch("x86_64_avx512").compiler_flags("msvc") == ("/arch:AVX512",)
    with pytest.raises(ValueError, match="no MSVC compiler flags"):
        get_cpu_arch("riscv64_rvv").compiler_flags("msvc")
    with pytest.raises(ValueError, match="unsupported CPU compiler"):
        get_cpu_arch("x86_64_avx2").compiler_flags("icc-unknown")


def test_cpu_aliases_filtering_and_errors() -> None:
    assert resolve_cpu_arch("avx2").arch == "x86_64_avx2"
    assert resolve_cpu_arch("x86-64-avx2").arch == "x86_64_avx2"
    assert resolve_cpu_arch("x86-64-v2").arch == "x86_64_v2"
    assert resolve_cpu_arch("avx512-bf16").arch == "x86_64_avx512_bf16"
    assert resolve_cpu_arch("sapphirerapids").arch == "x86_64_amx"
    assert resolve_cpu_arch("arm64").arch == "aarch64_neon"
    assert resolve_cpu_arch("apple-silicon").arch == "aarch64_apple_m"
    assert resolve_cpu_arch("rv64gcv").arch == "riscv64_rvv"
    assert resolve_cpu_arch("native") == detect_cpu_arch()
    assert resolve_cpu_arch("host") == detect_cpu_arch()

    x86_arches = list_cpu_arches(family="x86_64")
    assert len(x86_arches) == 6
    assert all(s.family == "x86_64" for s in x86_arches)

    arm_arches = list_cpu_arches(family="aarch64")
    assert len(arm_arches) == 4
    assert all(s.family == "aarch64" for s in arm_arches)

    bf16_arches = {s.arch for s in list_cpu_arches(capability="bf16")}
    assert {
        "x86_64_avx512_bf16",
        "x86_64_amx",
        "aarch64_neon_fp16",
        "aarch64_apple_m",
    } <= bf16_arches

    with pytest.raises(KeyError, match="unregistered CPU architecture"):
        get_cpu_arch("nonexistent_cpu")
    with pytest.raises(ValueError, match="unknown CPU architecture"):
        resolve_cpu_arch("nonexistent_cpu")
    with pytest.raises(TypeError, match="str or CpuArchSpec"):
        resolve_cpu_arch(cast(Any, 123))


# ---------------------------------------------------------------------------
# 3. Built-in WebAssembly Architecture Specs & Registry
# ---------------------------------------------------------------------------


def test_builtin_wasm_specs_flags_and_registry() -> None:
    assert set(BUILTIN_WASM_ARCHES) == {
        "wasm32_mvp",
        "wasm32_simd128",
        "wasm32_relaxed_simd",
    }

    mvp = get_wasm_arch("wasm32_mvp")
    simd = get_wasm_arch("wasm32_simd128")
    relaxed = get_wasm_arch("wasm32_relaxed_simd")

    for spec in (mvp, simd, relaxed):
        assert isinstance(spec, WasmArchSpec)
        assert isinstance(spec, HardwareSpec)
        assert spec.family == "wasm32"
        assert spec.backend == "wasm"

    assert mvp.vector_width_bytes == 4
    assert mvp.supports("scalar")
    assert not mvp.supports("simd128")
    assert mvp.compiler_flags("clang") == ()
    assert mvp.compiler_flags("gcc") == ()
    assert mvp.compiler_flags("zig") == ("-mcpu=generic-simd128",)

    assert simd.vector_width_bytes == 16
    assert simd.supports("simd128")
    assert not simd.supports("relaxed_simd")
    assert simd.compiler_flags("clang") == ("-msimd128",)
    assert simd.compiler_flags("emcc") == ("-msimd128",)
    assert simd.compiler_flags("zig") == ("-mcpu=generic+simd128",)

    assert relaxed.vector_width_bytes == 16
    assert relaxed.supports_all(
        ("simd128", "relaxed_simd", "relaxed_fma", "relaxed_minmax")
    )
    assert relaxed.compiler_flags("clang") == ("-msimd128", "-mrelaxed-simd")
    assert relaxed.compiler_flags("zig") == ("-mcpu=generic+simd128+relaxed_simd",)

    assert resolve_wasm_arch("wasm32-simd128") is simd
    assert resolve_wasm_arch("wasm:wasm32_relaxed_simd") is relaxed
    assert resolve_wasm_arch(mvp) is mvp
    assert resolve_hardware_arch("wasm32_simd128") is simd
    assert resolve_hardware_arch("wasm:wasm32_mvp") is mvp

    assert {s.arch for s in list_wasm_arches(capability="simd128")} == {
        "wasm32_simd128",
        "wasm32_relaxed_simd",
    }
    assert {s.arch for s in list_wasm_arches(capability="relaxed_simd")} == {
        "wasm32_relaxed_simd",
    }

    with pytest.raises(ValueError, match="unsupported WebAssembly compiler"):
        simd.compiler_flags("msvc")
    with pytest.raises(KeyError, match="unregistered WebAssembly architecture"):
        get_wasm_arch("wasm64_unknown")
    with pytest.raises(ValueError, match="unknown WebAssembly architecture"):
        resolve_wasm_arch("wasm64_unknown")


# ---------------------------------------------------------------------------
# 4. Actionable `require()` Error Messages
# ---------------------------------------------------------------------------


def test_require_actionable_errors() -> None:
    avx2 = get_cpu_arch("x86_64_avx2")
    with pytest.raises(ValueError) as exc_cpu:
        avx2.require("bf16", context="BF16 GEMM kernel")
    msg = str(exc_cpu.value)
    assert "BF16 GEMM kernel:" in msg
    assert "x86_64_avx2" in msg
    assert "'bf16'" in msg
    assert "x86_64_avx512_bf16" in msg
    assert "Available capabilities" in msg

    mvp = get_wasm_arch("wasm32_mvp")
    with pytest.raises(ValueError) as exc_wasm:
        mvp.require("relaxed_simd", context="FMA lowering")
    wmsg = str(exc_wasm.value)
    assert "FMA lowering:" in wmsg
    assert "wasm32_mvp" in wmsg
    assert "'relaxed_simd'" in wmsg
    assert "wasm32_relaxed_simd" in wmsg


# ---------------------------------------------------------------------------
# 5. Host Detection (`detect_cpu_arch()` mock `/proc/cpuinfo` & live host)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("machine", "cpuinfo_text", "expected_arch"),
    [
        (
            "x86_64",
            "processor\t: 0\nflags\t\t: fpu vme de pse tsc msr pae mce sse sse2\n",
            "x86_64_baseline",
        ),
        (
            "x86_64",
            "processor\t: 0\nflags\t\t: fpu sse2 ssse3 sse4_1 sse4_2 popcnt\n",
            "x86_64_v2",
        ),
        (
            "amd64",
            "processor\t: 0\nflags\t\t: fpu sse2 sse4_2 popcnt avx avx2 fma f16c\n",
            "x86_64_avx2",
        ),
        (
            "x86_64",
            "processor\t: 0\n"
            "flags\t\t: sse2 avx2 fma avx512f avx512dq avx512bw avx512vl\n",
            "x86_64_avx512",
        ),
        (
            "x86_64",
            "processor\t: 0\n"
            "flags\t\t: avx2 fma avx512f avx512dq avx512bw avx512vl "
            "avx512_vnni avx512_bf16\n",
            "x86_64_avx512_bf16",
        ),
        (
            "x86_64",
            "processor\t: 0\n"
            "flags\t\t: avx2 fma avx512f avx512dq avx512bw avx512vl "
            "avx512_vnni avx512_bf16 avx512_fp16 amx_tile amx_bf16 amx_int8\n",
            "x86_64_amx",
        ),
        (
            "aarch64",
            "processor\t: 0\nFeatures\t: fp asimd evtstrm crc32\n",
            "aarch64_neon",
        ),
        (
            "aarch64",
            "processor\t: 0\nFeatures\t: fp asimd fphp asimdhp asimddp bf16\n",
            "aarch64_neon_fp16",
        ),
        (
            "aarch64",
            "processor\t: 0\nFeatures\t: fp asimd fphp asimdhp sve\n",
            "aarch64_sve",
        ),
        (
            "riscv64",
            "processor\t: 0\nhart\t\t: 0\nisa\t\t: rv64imafdcv\n",
            "riscv64_rvv",
        ),
        (
            "riscv64",
            "processor\t: 0\nisa\t\t: rv64imafdc_zba_zbb_v\n",
            "riscv64_rvv",
        ),
    ],
)
def test_detect_cpu_arch_mock_cpuinfo(
    tmp_path: Path, machine: str, cpuinfo_text: str, expected_arch: str
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(cpuinfo_text, encoding="utf-8")
    spec = detect_cpu_arch(cpuinfo_path=cpuinfo, machine=machine)
    assert spec.arch == expected_arch


def test_detect_cpu_arch_apple_and_deterministic_fallbacks(tmp_path: Path) -> None:
    apple = select_cpu_arch_from_flags("arm64", ("neon", "bf16"), system="Darwin")
    assert apple.arch == "aarch64_apple_m"

    missing = tmp_path / "does_not_exist"
    assert (
        detect_cpu_arch(cpuinfo_path=missing, machine="x86_64").arch
        == "x86_64_baseline"
    )
    assert (
        detect_cpu_arch(cpuinfo_path=missing, machine="aarch64").arch
        == "aarch64_neon"
    )
    assert (
        detect_cpu_arch(cpuinfo_path=missing, machine="unknown_isa").arch
        == "x86_64_baseline"
    )
    assert detect_cpu_arch(cpuinfo_path=missing, machine="").arch == "x86_64_baseline"
    assert (
        detect_cpu_arch(cpuinfo_path=missing, machine="riscv64").arch
        == "x86_64_baseline"
    )

    assert parse_cpuinfo_flags("isa : rv64imafdcv") >= {"rvv", "fma"}
    assert parse_cpuinfo_flags("") == frozenset()


def test_detect_cpu_arch_never_raises_when_platform_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom() -> str:
        raise RuntimeError("platform probe failed")

    monkeypatch.setattr(platform, "machine", _boom)
    spec = detect_cpu_arch()
    assert isinstance(spec, CpuArchSpec)
    assert spec.arch == "x86_64_baseline"


def test_detect_cpu_arch_live_host_and_c_isa_simd_parity() -> None:
    live_spec = detect_cpu_arch()
    host_isa = detect_host_c_isa()

    assert isinstance(live_spec, CpuArchSpec)
    assert isinstance(live_spec, HardwareSpec)
    assert live_spec.arch in BUILTIN_CPU_ARCHES

    if live_spec.family == "x86_64":
        if live_spec.supports("avx512_bf16"):
            assert host_isa.avx512bf16 is True
            assert preferred_c_bf16_isa(host_isa) == "avx512_bf16"
        if live_spec.supports("avx512_vnni"):
            assert host_isa.avx512vnni is True
            assert preferred_c_vnni_isa(host_isa) == "avx512_vnni"
        if live_spec.supports("avx512f"):
            assert host_isa.avx512f is True
            assert host_isa.avx512bw is True
            assert host_isa.avx512vl is True
        if live_spec.supports("avx2"):
            assert host_isa.avx2 is True
            assert host_isa.fma is True
    elif live_spec.family == "aarch64":
        assert host_isa.arm_neon is True
        if live_spec.supports("arm_bf16"):
            assert host_isa.arm_bf16 is True
        if live_spec.supports("arm_dotprod"):
            assert host_isa.arm_dotprod is True


def test_host_c_isa_capabilities_and_cpu_arch_spec_parity() -> None:
    z5 = HostCIsa(
        arch="x86_64",
        avx2=True,
        fma=True,
        avx512f=True,
        avx512bw=True,
        avx512vl=True,
        avx512bf16=True,
        avx512vnni=True,
    )
    assert z5.supports("avx512_bf16")
    assert z5.supports("avx512_vnni")
    assert z5.supports("bf16")
    assert z5.supports("vnni")
    assert z5.cpu_arch_spec().arch == "x86_64_avx512_bf16"
    assert preferred_c_bf16_isa(z5) == "avx512_bf16"
    assert preferred_c_vnni_isa(z5) == "avx512_vnni"

    avx2 = HostCIsa(arch="x86_64", avx2=True, fma=True)
    assert avx2.cpu_arch_spec().arch == "x86_64_avx2"
    assert preferred_c_bf16_isa(avx2) == "portable"
    assert preferred_c_vnni_isa(avx2) == "avx2"

    arm = HostCIsa(arch="aarch64", arm_neon=True, arm_dotprod=True, arm_bf16=True)
    assert arm.supports("neon")
    assert arm.supports("arm_dotprod")
    assert arm.supports("arm_bf16")
    assert arm.cpu_arch_spec().arch == "aarch64_neon_fp16"
    assert preferred_c_bf16_isa(arm) == "arm_bf16"
    assert preferred_c_vnni_isa(arm) == "arm_sdot"


# ---------------------------------------------------------------------------
# 6. Custom / Future ISA Registration & Context Managers
# ---------------------------------------------------------------------------


def test_custom_future_cpu_isa_avx10_registration_and_cleanup() -> None:
    avx10 = CpuArchSpec(
        arch="x86_64_avx10",
        family="x86_64",
        vector_width_bytes=64,
        capabilities=get_cpu_arch("x86_64_avx512_bf16").capabilities
        | frozenset({"avx10_1", "avx10_2", "fp16"}),
        gcc_flags=("-mavx10.1-512", "-mfma"),
        clang_flags=("-mavx10.1", "-mevex512", "-mfma"),
        aliases=("avx10", "x86-64-avx10"),
    )

    with temporary_cpu_arch(avx10) as registered:
        assert registered is avx10
        assert get_cpu_arch("x86_64_avx10") is avx10
        assert resolve_cpu_arch("avx10") is avx10
        assert resolve_hardware_arch("x86_64_avx10") is avx10
        assert avx10.compiler_flags("gcc") == ("-mavx10.1-512", "-mfma")
        assert avx10.compiler_flags("clang") == ("-mavx10.1", "-mevex512", "-mfma")
        assert any(
            s.arch == "x86_64_avx10" for s in list_cpu_arches(capability="avx10_2")
        )

        with pytest.raises(ValueError, match="already registered"):
            register_cpu_arch(avx10)

    with pytest.raises(KeyError):
        get_cpu_arch("x86_64_avx10")


def test_builtin_overwrite_and_unregister_restores_builtin() -> None:
    orig = get_cpu_arch("x86_64_avx2")
    custom = CpuArchSpec(
        arch="x86_64_avx2",
        family="x86_64",
        vector_width_bytes=32,
        capabilities=orig.capabilities | frozenset({"custom_probe"}),
        gcc_flags=orig.gcc_flags,
    )
    register_cpu_arch(custom, overwrite=True)
    try:
        assert get_cpu_arch("x86_64_avx2").supports("custom_probe")
    finally:
        unregister_cpu_arch("x86_64_avx2")
    assert get_cpu_arch("x86_64_avx2") is orig
    assert not get_cpu_arch("x86_64_avx2").supports("custom_probe")


def test_custom_wasm_and_accelerator_sku_registration() -> None:
    wasm64 = WasmArchSpec(
        arch="wasm64_simd128",
        family="wasm64",
        vector_width_bytes=16,
        capabilities=frozenset({"mvp", "memory64", "simd128"}),
        clang_flags=("-mmemory64", "-msimd128"),
        zig_flags=("-mcpu=generic+memory64+simd128",),
    )
    with temporary_wasm_arch(wasm64):
        assert resolve_hardware_arch("wasm64_simd128") is wasm64
        assert wasm64.supports("memory64")
        with pytest.raises(ValueError, match="already registered"):
            register_wasm_arch(wasm64)
    unregister_wasm_arch("wasm64_simd128")
    with pytest.raises(KeyError):
        get_wasm_arch("wasm64_simd128")

    npu = CustomHardwareSpec(
        arch="custom_npu_v1",
        family="tensor_npu",
        backend="npu",
        vector_width_bytes=128,
        capabilities=frozenset({"bf16", "fp8_e4m3", "int8_systolic"}),
        flags_by_compiler={"npucc": ("--target=npu-v1", "--bf16")},
        default_flags=("--target=npu-v1",),
    )
    assert isinstance(npu, HardwareSpec)
    with temporary_hardware_arch(npu):
        assert resolve_hardware_arch("custom_npu_v1") is npu
        assert npu.compiler_flags("npucc") == ("--target=npu-v1", "--bf16")
        assert npu.compiler_flags("gcc") == ("--target=npu-v1",)
        assert list_hardware_arches(backend="npu") == (npu,)
        with pytest.raises(ValueError, match="already registered"):
            register_hardware_arch(npu)
        with pytest.raises(ValueError, match="NPU architecture 'custom_npu_v1'"):
            npu.require("fp4_e2m1", context="FP4 matmul")
    unregister_hardware_arch("custom_npu_v1")
    assert list_hardware_arches(backend="npu") == ()


# ---------------------------------------------------------------------------
# 7. Unified Lookup & Lazy CUDA Delegation (Pre- and Post-#1095 Compatibility)
# ---------------------------------------------------------------------------


def test_unified_list_and_lazy_cuda_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_and_wasm = list_hardware_arches()
    arches = {s.arch for s in cpu_and_wasm}
    assert set(BUILTIN_CPU_ARCHES) <= arches
    assert set(BUILTIN_WASM_ARCHES) <= arches

    assert all(s.backend == "cpu" for s in list_hardware_arches(backend="cpu"))
    assert all(s.backend == "wasm" for s in list_hardware_arches(backend="wasm"))

    # Simulate a fake loopty.backends.cuda.arch module matching #1095's CudaArchSpec
    @dataclass(frozen=True)
    class _MockCudaArchSpec:
        arch: str
        family: str
        sm_major: int
        sm_minor: int
        capabilities: frozenset[str]
        warp_size: int = 32

        @property
        def nvcc_arch_flag(self) -> str:
            return f"-arch={self.arch}"

        def supports(self, cap: str) -> bool:
            return cap in self.capabilities

        def require(self, cap: str, *, context: str = "") -> None:
            if cap not in self.capabilities:
                prefix = f"{context}: " if context else ""
                raise ValueError(f"{prefix}CUDA {self.arch} lacks {cap}")

    mock_sm90a = _MockCudaArchSpec(
        arch="sm_90a",
        family="hopper",
        sm_major=9,
        sm_minor=0,
        capabilities=frozenset({"fp16", "bf16", "tma", "wgmma"}),
    )
    mock_sm100a = _MockCudaArchSpec(
        arch="sm_100a",
        family="blackwell",
        sm_major=10,
        sm_minor=0,
        capabilities=frozenset({"fp16", "bf16", "tma", "tcgen05", "tmem"}),
    )
    mock_by_name = {"sm_90a": mock_sm90a, "sm_100a": mock_sm100a}

    fake_cuda_arch_mod = types.ModuleType("loopty.backends.cuda.arch")

    def _resolve_cuda_arch(name: str) -> Any:
        if name not in mock_by_name:
            raise ValueError(f"unknown CUDA arch {name!r}")
        return mock_by_name[name]

    def _list_cuda_arches(
        *, family: str | None = None, capability: str | None = None
    ) -> tuple[Any, ...]:
        items = list(mock_by_name.values())
        if family is not None:
            items = [i for i in items if i.family == family.lower()]
        if capability is not None:
            items = [i for i in items if i.supports(capability)]
        return tuple(items)

    setattr(fake_cuda_arch_mod, "resolve_cuda_arch", _resolve_cuda_arch)
    setattr(fake_cuda_arch_mod, "list_cuda_arches", _list_cuda_arches)

    monkeypatch.setitem(sys.modules, "loopty.backends.cuda.arch", fake_cuda_arch_mod)

    sm90 = resolve_hardware_arch("sm_90a")
    assert isinstance(sm90, HardwareSpec)
    assert sm90.arch == "sm_90a"
    assert sm90.family == "hopper"
    assert sm90.backend == "cuda"
    assert sm90.vector_width_bytes == 128
    assert sm90.supports("wgmma")
    assert sm90.compiler_flags("nvcc") == ("-arch=sm_90a",)
    assert sm90.compiler_flags("clang") == ("--cuda-gpu-arch=sm_90a",)

    sm100 = resolve_hardware_arch("cuda:sm_100a")
    assert sm100.arch == "sm_100a"
    assert sm100.supports("tcgen05")
    with pytest.raises(ValueError, match="CUDA sm_100a lacks wgmma"):
        sm100.require("wgmma", context="FA3")

    cuda_listed = list_hardware_arches(backend="cuda")
    assert {s.arch for s in cuda_listed} == {"sm_90a", "sm_100a"}
    tcgen05_arches = list_hardware_arches(backend="cuda", capability="tcgen05")
    assert {s.arch for s in tcgen05_arches} == {"sm_100a"}

    # Verify graceful degradation when cuda.arch is unavailable
    monkeypatch.setitem(sys.modules, "loopty.backends.cuda.arch", None)  # type: ignore[arg-type]
    assert list_hardware_arches(backend="cuda") == ()
    with pytest.raises(ValueError, match="loopty.backends.cuda.arch is unavailable"):
        resolve_hardware_arch("sm_90a")
    with pytest.raises(ValueError, match="loopty.backends.cuda.arch is unavailable"):
        resolve_hardware_arch("cuda:sm_100a")
