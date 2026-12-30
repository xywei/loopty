"""Declarative CPU and WebAssembly hardware architecture specs and registries.

Complements :mod:`loopty.backends.cuda.arch` with a uniform :class:`HardwareSpec`
protocol and declarative, extensible registries for CPU ISAs (``x86_64``,
``aarch64``, ``riscv64``), WebAssembly targets (``wasm32``), and custom
accelerator SKUs.

Adding support for a new CPU ISA (for example ``x86_64_avx10``), WebAssembly
feature profile, or custom accelerator requires registering a single spec via
:func:`register_cpu_arch`, :func:`register_wasm_arch`, or
:func:`register_hardware_arch` instead of scattering ad-hoc platform checks.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, ``pyopencl``, or ``lanky``.
"""

from __future__ import annotations

import importlib
import platform
import re
import subprocess
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "BUILTIN_CPU_ARCHES",
    "BUILTIN_WASM_ARCHES",
    "CpuArchSpec",
    "CustomHardwareSpec",
    "HardwareSpec",
    "WasmArchSpec",
    "detect_cpu_arch",
    "get_cpu_arch",
    "get_wasm_arch",
    "list_cpu_arches",
    "list_hardware_arches",
    "list_wasm_arches",
    "parse_cpuinfo_flags",
    "read_cpu_flag_tokens",
    "register_cpu_arch",
    "register_hardware_arch",
    "register_wasm_arch",
    "resolve_cpu_arch",
    "resolve_hardware_arch",
    "resolve_wasm_arch",
    "select_cpu_arch_from_flags",
    "temporary_cpu_arch",
    "temporary_hardware_arch",
    "temporary_wasm_arch",
    "unregister_cpu_arch",
    "unregister_hardware_arch",
    "unregister_wasm_arch",
]

_ARCH_NAME_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_CUDA_SM_RE = re.compile(r"sm_[0-9]+[a-z]?")
_RISCV_ISA_PREFIX_RE = re.compile(r"^rv(?:32|64|128)([a-z]+)")


def _normalize_key(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def _validate_arch_name(arch: str, kind: str) -> None:
    if not isinstance(arch, str) or not _ARCH_NAME_RE.fullmatch(arch):
        raise ValueError(f"invalid {kind} architecture name {arch!r}")


def _validate_compiler_name(compiler: str) -> str:
    if not isinstance(compiler, str) or not compiler.strip():
        raise ValueError(f"compiler must be a non-empty string, got {compiler!r}")
    return compiler.strip().lower()


# ---------------------------------------------------------------------------
# Shared HardwareSpec Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class HardwareSpec(Protocol):
    """Uniform hardware architecture specification interface across all backends."""

    @property
    def arch(self) -> str: ...

    @property
    def family(self) -> str: ...

    @property
    def backend(self) -> str: ...

    @property
    def capabilities(self) -> frozenset[str]: ...

    @property
    def vector_width_bytes(self) -> int: ...

    def supports(self, cap: str) -> bool: ...

    def require(self, cap: str, *, context: str = "") -> None: ...

    def compiler_flags(self, compiler: str = "gcc") -> tuple[str, ...]: ...


def _format_missing_capability(
    spec: HardwareSpec,
    cap: str,
    *,
    candidates: Iterable[HardwareSpec],
    context: str = "",
) -> str:
    prefix = f"{context}: " if context else ""
    supporters = [s.arch for s in candidates if s.supports(cap)]
    if supporters:
        supported_clause = f"supported on: {', '.join(supporters)}"
    else:
        supported_clause = (
            f"no registered {spec.backend} architecture advertises {cap!r}"
        )
    avail = sorted(spec.capabilities)
    avail_clause = (
        f" Available capabilities on {spec.arch!r}: {', '.join(avail)}."
        if avail
        else f" Architecture {spec.arch!r} advertises no optional capabilities."
    )
    return (
        f"{prefix}{spec.backend.upper()} architecture {spec.arch!r} "
        f"({spec.family}) does not support capability {cap!r} "
        f"({supported_clause}).{avail_clause}"
    )


# ---------------------------------------------------------------------------
# Declarative CPU Architecture Spec & Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CpuArchSpec:
    """Declarative hardware and ISA specification for one CPU target."""

    arch: str
    family: str
    vector_width_bytes: int
    capabilities: frozenset[str] = frozenset()
    gcc_flags: tuple[str, ...] = ()
    clang_flags: tuple[str, ...] | None = None
    msvc_flags: tuple[str, ...] | None = None
    scalable_vector: bool = False
    tile_bytes: int = 0
    aliases: tuple[str, ...] = ()
    default_roofline_profile: str = "generic_cpu"
    backend: str = "cpu"

    def __post_init__(self) -> None:
        _validate_arch_name(self.arch, "CPU")
        if not self.family or not self.family.strip():
            raise ValueError("CPU architecture family must be non-empty")
        if self.vector_width_bytes <= 0:
            raise ValueError(
                f"vector_width_bytes must be positive, got {self.vector_width_bytes}"
            )
        if self.tile_bytes < 0:
            raise ValueError(f"tile_bytes must be non-negative, got {self.tile_bytes}")
        if self.backend != "cpu":
            raise ValueError(f"CpuArchSpec.backend must be 'cpu', got {self.backend!r}")
        if not isinstance(self.capabilities, frozenset):
            object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        if not isinstance(self.gcc_flags, tuple):
            object.__setattr__(self, "gcc_flags", tuple(self.gcc_flags))
        if self.clang_flags is not None and not isinstance(self.clang_flags, tuple):
            object.__setattr__(self, "clang_flags", tuple(self.clang_flags))
        if self.msvc_flags is not None and not isinstance(self.msvc_flags, tuple):
            object.__setattr__(self, "msvc_flags", tuple(self.msvc_flags))
        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(self.aliases))

    def supports(self, cap: str) -> bool:
        """Return ``True`` iff this CPU architecture supports capability ``cap``."""
        return cap in self.capabilities

    def supports_all(self, caps: Iterable[str]) -> bool:
        """Return ``True`` iff this CPU architecture supports every cap in ``caps``."""
        return all(cap in self.capabilities for cap in caps)

    def require(self, cap: str, *, context: str = "") -> None:
        """Raise an actionable :class:`ValueError` if ``cap`` is unsupported."""
        if cap in self.capabilities:
            return
        raise ValueError(
            _format_missing_capability(
                self, cap, candidates=list_cpu_arches(), context=context
            )
        )

    def compiler_flags(self, compiler: str = "gcc") -> tuple[str, ...]:
        """Return ISA compiler flags for ``compiler`` (``gcc``, ``clang``, ``msvc``)."""
        cc = _validate_compiler_name(compiler)
        if cc in ("gcc", "g++", "cc", "gnu"):
            return self.gcc_flags
        if cc in ("clang", "clang++", "apple-clang", "apple_clang", "zig", "zig-cc"):
            return self.gcc_flags if self.clang_flags is None else self.clang_flags
        if cc in ("msvc", "cl", "clang-cl"):
            if self.msvc_flags is not None:
                return self.msvc_flags
            raise ValueError(
                f"CPU architecture {self.arch!r} has no MSVC compiler flags defined"
            )
        raise ValueError(
            f"unsupported CPU compiler {compiler!r}; expected 'gcc', 'clang', or 'msvc'"
        )


_X86_BASELINE_CAPS = frozenset({"sse2"})
_X86_V2_CAPS = _X86_BASELINE_CAPS | frozenset(
    {"sse3", "ssse3", "sse4_1", "sse4_2", "popcnt"}
)
_X86_AVX2_CAPS = _X86_V2_CAPS | frozenset(
    {"avx", "avx2", "fma", "f16c", "bmi1", "bmi2"}
)
_X86_AVX512_CAPS = _X86_AVX2_CAPS | frozenset(
    {"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512cd"}
)
_X86_AVX512_BF16_CAPS = _X86_AVX512_CAPS | frozenset(
    {"bf16", "avx512_bf16", "vnni", "avx512_vnni"}
)
_X86_AMX_CAPS = _X86_AVX512_BF16_CAPS | frozenset(
    {"fp16", "avx512_fp16", "amx", "amx_tile", "amx_bf16", "amx_int8", "amx_fp16"}
)

_AARCH64_NEON_CAPS = frozenset({"neon", "fma"})
_AARCH64_NEON_FP16_CAPS = _AARCH64_NEON_CAPS | frozenset(
    {"fp16", "bf16", "dotprod", "arm_dotprod", "arm_bf16"}
)
_AARCH64_SVE_CAPS = _AARCH64_NEON_CAPS | frozenset({"fp16", "sve"})
_AARCH64_APPLE_M_CAPS = _AARCH64_NEON_FP16_CAPS | frozenset({"amx", "apple_amx"})

_RISCV64_RVV_CAPS = frozenset({"rvv", "fma"})

_BUILTIN_CPU_LIST: tuple[CpuArchSpec, ...] = (
    CpuArchSpec(
        arch="x86_64_baseline",
        family="x86_64",
        vector_width_bytes=16,
        capabilities=_X86_BASELINE_CAPS,
        gcc_flags=("-march=x86-64",),
        clang_flags=("-march=x86-64",),
        msvc_flags=(),
        aliases=("x86_64", "x86-64", "amd64", "sse2"),
    ),
    CpuArchSpec(
        arch="x86_64_v2",
        family="x86_64",
        vector_width_bytes=16,
        capabilities=_X86_V2_CAPS,
        gcc_flags=("-march=x86-64-v2",),
        clang_flags=("-march=x86-64-v2",),
        msvc_flags=(),
        aliases=("x86-64-v2", "sse4_2", "sse4.2"),
    ),
    CpuArchSpec(
        arch="x86_64_avx2",
        family="x86_64",
        vector_width_bytes=32,
        capabilities=_X86_AVX2_CAPS,
        gcc_flags=("-mavx2", "-mfma", "-mf16c"),
        clang_flags=("-mavx2", "-mfma", "-mf16c"),
        msvc_flags=("/arch:AVX2",),
        aliases=("x86-64-avx2", "x86_64_v3", "x86-64-v3", "avx2"),
    ),
    CpuArchSpec(
        arch="x86_64_avx512",
        family="x86_64",
        vector_width_bytes=64,
        capabilities=_X86_AVX512_CAPS,
        gcc_flags=("-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mfma"),
        clang_flags=("-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mfma"),
        msvc_flags=("/arch:AVX512",),
        aliases=("x86-64-avx512", "x86_64_v4", "x86-64-v4", "avx512", "avx512f"),
    ),
    CpuArchSpec(
        arch="x86_64_avx512_bf16",
        family="x86_64",
        vector_width_bytes=64,
        capabilities=_X86_AVX512_BF16_CAPS,
        gcc_flags=(
            "-mavx512f",
            "-mavx512dq",
            "-mavx512bw",
            "-mavx512vl",
            "-mfma",
            "-mavx512bf16",
            "-mavx512vnni",
        ),
        clang_flags=(
            "-mavx512f",
            "-mavx512dq",
            "-mavx512bw",
            "-mavx512vl",
            "-mfma",
            "-mavx512bf16",
            "-mavx512vnni",
        ),
        msvc_flags=("/arch:AVX512",),
        aliases=("x86-64-avx512-bf16", "avx512_bf16", "avx512-bf16"),
    ),
    CpuArchSpec(
        arch="x86_64_amx",
        family="x86_64",
        vector_width_bytes=64,
        capabilities=_X86_AMX_CAPS,
        gcc_flags=(
            "-mavx512f",
            "-mavx512dq",
            "-mavx512bw",
            "-mavx512vl",
            "-mfma",
            "-mavx512bf16",
            "-mavx512vnni",
            "-mavx512fp16",
            "-mamx-tile",
            "-mamx-bf16",
            "-mamx-int8",
            "-mamx-fp16",
        ),
        clang_flags=(
            "-mavx512f",
            "-mavx512dq",
            "-mavx512bw",
            "-mavx512vl",
            "-mfma",
            "-mavx512bf16",
            "-mavx512vnni",
            "-mavx512fp16",
            "-mamx-tile",
            "-mamx-bf16",
            "-mamx-int8",
            "-mamx-fp16",
        ),
        msvc_flags=("/arch:AVX512",),
        tile_bytes=1024,
        aliases=(
            "x86-64-amx",
            "amx",
            "sapphirerapids",
            "emeraldrapids",
            "graniterapids",
        ),
    ),
    CpuArchSpec(
        arch="aarch64_neon",
        family="aarch64",
        vector_width_bytes=16,
        capabilities=_AARCH64_NEON_CAPS,
        gcc_flags=("-march=armv8-a",),
        clang_flags=("-march=armv8-a",),
        aliases=("aarch64", "arm64", "neon", "aarch64-neon"),
    ),
    CpuArchSpec(
        arch="aarch64_neon_fp16",
        family="aarch64",
        vector_width_bytes=16,
        capabilities=_AARCH64_NEON_FP16_CAPS,
        gcc_flags=("-march=armv8.4-a+fp16+bf16+dotprod",),
        clang_flags=("-march=armv8.4-a+fp16+bf16+dotprod",),
        aliases=("aarch64-neon-fp16", "neon_fp16", "arm64_fp16"),
    ),
    CpuArchSpec(
        arch="aarch64_sve",
        family="aarch64",
        vector_width_bytes=16,
        capabilities=_AARCH64_SVE_CAPS,
        gcc_flags=("-march=armv8.2-a+sve",),
        clang_flags=("-march=armv8.2-a+sve",),
        scalable_vector=True,
        aliases=("aarch64-sve", "sve", "arm64_sve"),
    ),
    CpuArchSpec(
        arch="aarch64_apple_m",
        family="aarch64",
        vector_width_bytes=16,
        capabilities=_AARCH64_APPLE_M_CAPS,
        gcc_flags=("-march=armv8.5-a+fp16+bf16+dotprod",),
        clang_flags=("-mcpu=apple-m1",),
        aliases=(
            "aarch64-apple-m",
            "apple_m",
            "apple-m",
            "apple_silicon",
            "apple-silicon",
        ),
    ),
    CpuArchSpec(
        arch="riscv64_rvv",
        family="riscv64",
        vector_width_bytes=16,
        capabilities=_RISCV64_RVV_CAPS,
        gcc_flags=("-march=rv64gcv",),
        clang_flags=("-march=rv64gcv",),
        scalable_vector=True,
        aliases=("riscv64-rvv", "riscv64", "rvv", "rv64gcv"),
    ),
)

BUILTIN_CPU_ARCHES: Mapping[str, CpuArchSpec] = MappingProxyType(
    {spec.arch: spec for spec in _BUILTIN_CPU_LIST}
)

_CPU_ARCH_REGISTRY: dict[str, CpuArchSpec] = dict(BUILTIN_CPU_ARCHES)


def _cpu_alias_map() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for arch, spec in _CPU_ARCH_REGISTRY.items():
        aliases[_normalize_key(arch)] = arch
        for alias in spec.aliases:
            aliases.setdefault(_normalize_key(alias), arch)
    return aliases


def get_cpu_arch(arch: str) -> CpuArchSpec:
    """Return the registered :class:`CpuArchSpec` for exact name ``arch``."""
    spec = _CPU_ARCH_REGISTRY.get(arch)
    if spec is None:
        raise KeyError(
            f"unregistered CPU architecture {arch!r}; registered: "
            f"{', '.join(s.arch for s in list_cpu_arches())}"
        )
    return spec


def resolve_cpu_arch(arch: str | CpuArchSpec) -> CpuArchSpec:
    """Resolve ``arch`` (canonical name, alias, ``'native'``/``'host'``, or spec)."""
    if isinstance(arch, CpuArchSpec):
        return arch
    if not isinstance(arch, str):
        raise TypeError(
            f"arch must be a str or CpuArchSpec, got {type(arch).__name__}"
        )
    raw = arch.strip()
    if raw.lower().startswith("cpu:"):
        raw = raw[4:].strip()
    if raw in _CPU_ARCH_REGISTRY:
        return _CPU_ARCH_REGISTRY[raw]
    norm = _normalize_key(raw)
    if norm in ("native", "host", "auto"):
        return detect_cpu_arch()
    canonical = _cpu_alias_map().get(norm)
    if canonical is not None:
        return _CPU_ARCH_REGISTRY[canonical]
    raise ValueError(
        f"unknown CPU architecture {arch!r}; registered: "
        f"{', '.join(s.arch for s in list_cpu_arches())}"
    )


def list_cpu_arches(
    *,
    family: str | None = None,
    capability: str | None = None,
) -> tuple[CpuArchSpec, ...]:
    """List registered CPU architectures ordered by family, vector width, and name."""
    specs = sorted(
        _CPU_ARCH_REGISTRY.values(),
        key=lambda s: (s.family, s.vector_width_bytes, len(s.capabilities), s.arch),
    )
    if family is not None:
        fam_low = family.strip().lower()
        specs = [s for s in specs if s.family.lower() == fam_low]
    if capability is not None:
        specs = [s for s in specs if s.supports(capability)]
    return tuple(specs)


def register_cpu_arch(
    spec: CpuArchSpec, *, overwrite: bool = False
) -> CpuArchSpec:
    """Register a custom (or updated) :class:`CpuArchSpec`."""
    if not isinstance(spec, CpuArchSpec):
        raise TypeError(f"expected CpuArchSpec, got {type(spec).__name__}")
    if spec.arch in _CPU_ARCH_REGISTRY and not overwrite:
        raise ValueError(
            f"CPU architecture {spec.arch!r} is already registered "
            "(pass overwrite=True to replace)"
        )
    _CPU_ARCH_REGISTRY[spec.arch] = spec
    return spec


def unregister_cpu_arch(arch: str) -> None:
    """Remove a custom CPU architecture (restores shadowed built-ins)."""
    if arch in BUILTIN_CPU_ARCHES:
        _CPU_ARCH_REGISTRY[arch] = BUILTIN_CPU_ARCHES[arch]
    else:
        _CPU_ARCH_REGISTRY.pop(arch, None)


@contextmanager
def temporary_cpu_arch(
    spec: CpuArchSpec, *, overwrite: bool = False
) -> Iterator[CpuArchSpec]:
    """Context manager registering ``spec`` temporarily and restoring on exit."""
    had_prev = spec.arch in _CPU_ARCH_REGISTRY
    prev = _CPU_ARCH_REGISTRY.get(spec.arch)
    register_cpu_arch(spec, overwrite=overwrite)
    try:
        yield spec
    finally:
        if had_prev and prev is not None:
            _CPU_ARCH_REGISTRY[spec.arch] = prev
        else:
            _CPU_ARCH_REGISTRY.pop(spec.arch, None)


# ---------------------------------------------------------------------------
# Safe Host CPU Detection (/proc/cpuinfo, sysctl, platform.machine)
# ---------------------------------------------------------------------------


def _parse_riscv_isa_tokens(isa_str: str) -> set[str]:
    tokens: set[str] = set()
    for part in isa_str.lower().split():
        base, *exts = part.split("_")
        match = _RISCV_ISA_PREFIX_RE.match(base)
        if match is not None:
            letters = match.group(1)
            if "v" in letters:
                tokens.add("rvv")
            if "f" in letters or "d" in letters:
                tokens.add("fma")
        for ext in exts:
            if ext == "v" or ext.startswith("zve"):
                tokens.add("rvv")
            if ext:
                tokens.add(ext)
    return tokens


def parse_cpuinfo_flags(text: str) -> frozenset[str]:
    """Extract normalized CPU ISA feature tokens from ``/proc/cpuinfo`` text."""
    tokens: set[str] = set()
    for line in text.splitlines():
        low = line.lower()
        key, sep, rhs = low.partition(":")
        if not sep:
            continue
        key_s = key.strip()
        if key_s in ("flags", "features"):
            tokens.update(rhs.split())
            break
        if key_s == "isa":
            tokens.update(_parse_riscv_isa_tokens(rhs))
            break
    return frozenset(tokens)


def _read_darwin_sysctl_tokens() -> tuple[frozenset[str], str]:
    tokens: set[str] = set()
    brand = ""
    try:
        out = subprocess.check_output(
            ["sysctl", "-a"], text=True, stderr=subprocess.DEVNULL, timeout=3
        ).lower()
        for line in out.splitlines():
            if line.startswith("machdep.cpu.brand_string"):
                _, _, rhs = line.partition(":")
                brand = rhs.strip()
            if "hw.optional" in line or "machdep.cpu.features" in line:
                key, sep, val = line.partition(":")
                if sep:
                    val_s = val.strip()
                    if key.startswith("hw.optional") and val_s in ("0", "false"):
                        continue
                    tokens.add(key.strip())
                    tokens.update(val_s.split())
                else:
                    tokens.update(line.split())
    except Exception:
        pass
    return frozenset(tokens), brand


def read_cpu_flag_tokens(
    cpuinfo_path: str | Path = "/proc/cpuinfo",
) -> frozenset[str]:
    """Read host CPU ISA flag tokens from ``cpuinfo_path`` or Darwin ``sysctl``."""
    path = Path(cpuinfo_path)
    try:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            tokens = parse_cpuinfo_flags(text)
            if tokens:
                return tokens
    except OSError:
        pass
    if str(path) == "/proc/cpuinfo":
        try:
            if platform.system() == "Darwin":
                darwin_tokens, _ = _read_darwin_sysctl_tokens()
                return darwin_tokens
        except Exception:
            pass
    return frozenset()


def select_cpu_arch_from_flags(
    machine: str,
    flags: Iterable[str],
    *,
    system: str = "",
    brand: str = "",
) -> CpuArchSpec:
    """Deterministically classify ``(machine, flags)`` into a :class:`CpuArchSpec`."""
    mach = (machine or "").strip().lower()
    flag_set = frozenset(str(f).strip().lower() for f in flags)

    if mach in ("x86_64", "amd64", "x64"):
        has_avx512_core = (
            "avx512f" in flag_set
            and "avx512dq" in flag_set
            and "avx512bw" in flag_set
            and "avx512vl" in flag_set
            and "fma" in flag_set
        )
        has_bf16 = "avx512_bf16" in flag_set or "avx512bf16" in flag_set
        has_vnni = "avx512_vnni" in flag_set or "avx512vnni" in flag_set
        has_amx = "amx_tile" in flag_set and (
            "amx_bf16" in flag_set
            or "amx_int8" in flag_set
            or "amx_fp16" in flag_set
        )
        if has_avx512_core and has_bf16 and has_vnni and has_amx:
            return get_cpu_arch("x86_64_amx")
        if has_avx512_core and has_bf16 and has_vnni:
            return get_cpu_arch("x86_64_avx512_bf16")
        if has_avx512_core:
            return get_cpu_arch("x86_64_avx512")
        if "avx2" in flag_set and "fma" in flag_set:
            return get_cpu_arch("x86_64_avx2")
        if ("sse4_2" in flag_set or "sse4.2" in flag_set) and "popcnt" in flag_set:
            return get_cpu_arch("x86_64_v2")
        return get_cpu_arch("x86_64_baseline")

    if mach in ("aarch64", "arm64"):
        if (
            system.strip().lower() == "darwin"
            or "apple" in brand.lower()
            or "apple_amx" in flag_set
            or "hw.optional.amx_version" in flag_set
        ):
            return get_cpu_arch("aarch64_apple_m")
        if "sve" in flag_set:
            return get_cpu_arch("aarch64_sve")
        has_arm_dp = (
            "asimddp" in flag_set
            or "dotprod" in flag_set
            or "arm_dotprod" in flag_set
            or "hw.optional.arm.feat_dotprod" in flag_set
        )
        has_arm_bf16 = (
            "bf16" in flag_set
            or "arm_bf16" in flag_set
            or "hw.optional.arm.feat_bf16" in flag_set
        )
        if has_arm_dp and has_arm_bf16:
            return get_cpu_arch("aarch64_neon_fp16")
        return get_cpu_arch("aarch64_neon")

    if mach in ("riscv64", "riscv"):
        if "rvv" in flag_set or "v" in flag_set:
            return get_cpu_arch("riscv64_rvv")
        return get_cpu_arch("x86_64_baseline")

    return get_cpu_arch("x86_64_baseline")


def detect_cpu_arch(
    *,
    cpuinfo_path: str | Path | None = None,
    machine: str | None = None,
) -> CpuArchSpec:
    """Safely detect the active host :class:`CpuArchSpec` (never raises).

    Reads ``/proc/cpuinfo`` (or ``cpuinfo_path`` when supplied) and
    ``platform.machine()`` (or ``machine`` when supplied), falling back
    deterministically to ``x86_64_baseline`` or ``aarch64_neon``.
    """
    try:
        mach = platform.machine() if machine is None else machine
    except Exception:
        mach = ""
    try:
        system = platform.system() if cpuinfo_path is None and machine is None else ""
    except Exception:
        system = ""
    brand = ""
    try:
        if cpuinfo_path is not None:
            flags = read_cpu_flag_tokens(cpuinfo_path)
        else:
            flags = read_cpu_flag_tokens("/proc/cpuinfo")
            if not flags and system == "Darwin":
                flags, brand = _read_darwin_sysctl_tokens()
    except Exception:
        flags = frozenset()
    try:
        return select_cpu_arch_from_flags(mach, flags, system=system, brand=brand)
    except Exception:
        if (mach or "").strip().lower() in ("aarch64", "arm64"):
            return BUILTIN_CPU_ARCHES["aarch64_neon"]
        return BUILTIN_CPU_ARCHES["x86_64_baseline"]


# ---------------------------------------------------------------------------
# Declarative WebAssembly Architecture Spec & Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WasmArchSpec:
    """Declarative feature and flag specification for one WebAssembly target."""

    arch: str
    family: str
    vector_width_bytes: int
    capabilities: frozenset[str] = frozenset()
    clang_flags: tuple[str, ...] = ()
    zig_flags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    backend: str = "wasm"

    def __post_init__(self) -> None:
        _validate_arch_name(self.arch, "WebAssembly")
        if not self.family or not self.family.strip():
            raise ValueError("WebAssembly architecture family must be non-empty")
        if self.vector_width_bytes <= 0:
            raise ValueError(
                f"vector_width_bytes must be positive, got {self.vector_width_bytes}"
            )
        if self.backend != "wasm":
            raise ValueError(
                f"WasmArchSpec.backend must be 'wasm', got {self.backend!r}"
            )
        if not isinstance(self.capabilities, frozenset):
            object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        if not isinstance(self.clang_flags, tuple):
            object.__setattr__(self, "clang_flags", tuple(self.clang_flags))
        if not isinstance(self.zig_flags, tuple):
            object.__setattr__(self, "zig_flags", tuple(self.zig_flags))
        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(self.aliases))

    def supports(self, cap: str) -> bool:
        """Return ``True`` iff this WASM target supports capability ``cap``."""
        return cap in self.capabilities

    def supports_all(self, caps: Iterable[str]) -> bool:
        """Return ``True`` iff this WASM target supports every cap in ``caps``."""
        return all(cap in self.capabilities for cap in caps)

    def require(self, cap: str, *, context: str = "") -> None:
        """Raise an actionable :class:`ValueError` if ``cap`` is unsupported."""
        if cap in self.capabilities:
            return
        raise ValueError(
            _format_missing_capability(
                self, cap, candidates=list_wasm_arches(), context=context
            )
        )

    def compiler_flags(self, compiler: str = "clang") -> tuple[str, ...]:
        """Return WASM feature flags for ``clang``, ``emcc``, ``gcc``, or ``zig``."""
        cc = _validate_compiler_name(compiler)
        if cc in ("clang", "clang++", "emcc", "gcc", "cc"):
            return self.clang_flags
        if cc in ("zig", "zig-cc"):
            return self.zig_flags
        raise ValueError(
            f"unsupported WebAssembly compiler {compiler!r}; "
            "expected 'clang', 'emcc', 'zig', or 'gcc'"
        )


_WASM_MVP_CAPS = frozenset({"mvp", "scalar"})
_WASM_SIMD128_CAPS = _WASM_MVP_CAPS | frozenset(
    {"simd128", "nontrapping_fptoint", "bulk_memory", "sign_ext"}
)
_WASM_RELAXED_SIMD_CAPS = _WASM_SIMD128_CAPS | frozenset(
    {"relaxed_simd", "relaxed_fma", "relaxed_minmax"}
)

_BUILTIN_WASM_LIST: tuple[WasmArchSpec, ...] = (
    WasmArchSpec(
        arch="wasm32_mvp",
        family="wasm32",
        vector_width_bytes=4,
        capabilities=_WASM_MVP_CAPS,
        clang_flags=(),
        zig_flags=("-mcpu=generic-simd128",),
        aliases=("wasm32", "wasm32-mvp", "mvp"),
    ),
    WasmArchSpec(
        arch="wasm32_simd128",
        family="wasm32",
        vector_width_bytes=16,
        capabilities=_WASM_SIMD128_CAPS,
        clang_flags=("-msimd128",),
        zig_flags=("-mcpu=generic+simd128",),
        aliases=("wasm32-simd128", "simd128", "wasm_simd128"),
    ),
    WasmArchSpec(
        arch="wasm32_relaxed_simd",
        family="wasm32",
        vector_width_bytes=16,
        capabilities=_WASM_RELAXED_SIMD_CAPS,
        clang_flags=("-msimd128", "-mrelaxed-simd"),
        zig_flags=("-mcpu=generic+simd128+relaxed_simd",),
        aliases=("wasm32-relaxed-simd", "relaxed_simd", "wasm_relaxed_simd"),
    ),
)

BUILTIN_WASM_ARCHES: Mapping[str, WasmArchSpec] = MappingProxyType(
    {spec.arch: spec for spec in _BUILTIN_WASM_LIST}
)

_WASM_ARCH_REGISTRY: dict[str, WasmArchSpec] = dict(BUILTIN_WASM_ARCHES)


def _wasm_alias_map() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for arch, spec in _WASM_ARCH_REGISTRY.items():
        aliases[_normalize_key(arch)] = arch
        for alias in spec.aliases:
            aliases.setdefault(_normalize_key(alias), arch)
    return aliases


def get_wasm_arch(arch: str) -> WasmArchSpec:
    """Return the registered :class:`WasmArchSpec` for exact name ``arch``."""
    spec = _WASM_ARCH_REGISTRY.get(arch)
    if spec is None:
        raise KeyError(
            f"unregistered WebAssembly architecture {arch!r}; registered: "
            f"{', '.join(s.arch for s in list_wasm_arches())}"
        )
    return spec


def resolve_wasm_arch(arch: str | WasmArchSpec) -> WasmArchSpec:
    """Resolve ``arch`` (canonical name, alias, or :class:`WasmArchSpec`)."""
    if isinstance(arch, WasmArchSpec):
        return arch
    if not isinstance(arch, str):
        raise TypeError(
            f"arch must be a str or WasmArchSpec, got {type(arch).__name__}"
        )
    raw = arch.strip()
    if raw.lower().startswith("wasm:"):
        raw = raw[5:].strip()
    if raw in _WASM_ARCH_REGISTRY:
        return _WASM_ARCH_REGISTRY[raw]
    canonical = _wasm_alias_map().get(_normalize_key(raw))
    if canonical is not None:
        return _WASM_ARCH_REGISTRY[canonical]
    raise ValueError(
        f"unknown WebAssembly architecture {arch!r}; registered: "
        f"{', '.join(s.arch for s in list_wasm_arches())}"
    )


def list_wasm_arches(
    *,
    family: str | None = None,
    capability: str | None = None,
) -> tuple[WasmArchSpec, ...]:
    """List registered WebAssembly architectures ordered by width and name."""
    specs = sorted(
        _WASM_ARCH_REGISTRY.values(),
        key=lambda s: (s.family, s.vector_width_bytes, len(s.capabilities), s.arch),
    )
    if family is not None:
        fam_low = family.strip().lower()
        specs = [s for s in specs if s.family.lower() == fam_low]
    if capability is not None:
        specs = [s for s in specs if s.supports(capability)]
    return tuple(specs)


def register_wasm_arch(
    spec: WasmArchSpec, *, overwrite: bool = False
) -> WasmArchSpec:
    """Register a custom (or updated) :class:`WasmArchSpec`."""
    if not isinstance(spec, WasmArchSpec):
        raise TypeError(f"expected WasmArchSpec, got {type(spec).__name__}")
    if spec.arch in _WASM_ARCH_REGISTRY and not overwrite:
        raise ValueError(
            f"WebAssembly architecture {spec.arch!r} is already registered "
            "(pass overwrite=True to replace)"
        )
    _WASM_ARCH_REGISTRY[spec.arch] = spec
    return spec


def unregister_wasm_arch(arch: str) -> None:
    """Remove a custom WebAssembly architecture (restores shadowed built-ins)."""
    if arch in BUILTIN_WASM_ARCHES:
        _WASM_ARCH_REGISTRY[arch] = BUILTIN_WASM_ARCHES[arch]
    else:
        _WASM_ARCH_REGISTRY.pop(arch, None)


@contextmanager
def temporary_wasm_arch(
    spec: WasmArchSpec, *, overwrite: bool = False
) -> Iterator[WasmArchSpec]:
    """Context manager registering ``spec`` temporarily and restoring on exit."""
    had_prev = spec.arch in _WASM_ARCH_REGISTRY
    prev = _WASM_ARCH_REGISTRY.get(spec.arch)
    register_wasm_arch(spec, overwrite=overwrite)
    try:
        yield spec
    finally:
        if had_prev and prev is not None:
            _WASM_ARCH_REGISTRY[spec.arch] = prev
        else:
            _WASM_ARCH_REGISTRY.pop(spec.arch, None)


# ---------------------------------------------------------------------------
# Generic / Custom Accelerator HardwareSpec & Unified Lookup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CustomHardwareSpec:
    """Declarative :class:`HardwareSpec` for OpenCL or custom accelerator SKUs."""

    arch: str
    family: str
    backend: str
    vector_width_bytes: int
    capabilities: frozenset[str] = frozenset()
    flags_by_compiler: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    default_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_arch_name(self.arch, "hardware")
        if not self.family or not self.family.strip():
            raise ValueError("hardware architecture family must be non-empty")
        if not self.backend or not self.backend.strip():
            raise ValueError("hardware backend must be non-empty")
        if self.vector_width_bytes <= 0:
            raise ValueError(
                f"vector_width_bytes must be positive, got {self.vector_width_bytes}"
            )
        if not isinstance(self.capabilities, frozenset):
            object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        if not isinstance(self.default_flags, tuple):
            object.__setattr__(self, "default_flags", tuple(self.default_flags))
        normalized = {
            k.strip().lower(): tuple(v) for k, v in self.flags_by_compiler.items()
        }
        object.__setattr__(self, "flags_by_compiler", MappingProxyType(normalized))

    def supports(self, cap: str) -> bool:
        return cap in self.capabilities

    def supports_all(self, caps: Iterable[str]) -> bool:
        return all(cap in self.capabilities for cap in caps)

    def require(self, cap: str, *, context: str = "") -> None:
        if cap in self.capabilities:
            return
        raise ValueError(
            _format_missing_capability(
                self,
                cap,
                candidates=list_hardware_arches(backend=self.backend),
                context=context,
            )
        )

    def compiler_flags(self, compiler: str = "gcc") -> tuple[str, ...]:
        cc = _validate_compiler_name(compiler)
        if cc in self.flags_by_compiler:
            return self.flags_by_compiler[cc]
        return self.default_flags


_CUSTOM_HW_REGISTRY: dict[str, HardwareSpec] = {}


def register_hardware_arch(
    spec: HardwareSpec, *, overwrite: bool = False
) -> HardwareSpec:
    """Register any :class:`HardwareSpec` (CPU, WASM, or custom accelerator SKU)."""
    if isinstance(spec, CpuArchSpec):
        return register_cpu_arch(spec, overwrite=overwrite)
    if isinstance(spec, WasmArchSpec):
        return register_wasm_arch(spec, overwrite=overwrite)
    if not isinstance(spec, HardwareSpec):
        raise TypeError(f"expected HardwareSpec, got {type(spec).__name__}")
    if spec.arch in _CUSTOM_HW_REGISTRY and not overwrite:
        raise ValueError(
            f"hardware architecture {spec.arch!r} is already registered "
            "(pass overwrite=True to replace)"
        )
    _CUSTOM_HW_REGISTRY[spec.arch] = spec
    return spec


def unregister_hardware_arch(arch: str) -> None:
    """Remove a custom hardware architecture from whichever registry holds it."""
    if arch in _CUSTOM_HW_REGISTRY:
        _CUSTOM_HW_REGISTRY.pop(arch, None)
    if arch in _CPU_ARCH_REGISTRY:
        unregister_cpu_arch(arch)
    if arch in _WASM_ARCH_REGISTRY:
        unregister_wasm_arch(arch)


@contextmanager
def temporary_hardware_arch(
    spec: HardwareSpec, *, overwrite: bool = False
) -> Iterator[HardwareSpec]:
    """Context manager registering any :class:`HardwareSpec` temporarily."""
    if isinstance(spec, CpuArchSpec):
        with temporary_cpu_arch(spec, overwrite=overwrite) as registered:
            yield registered
        return
    if isinstance(spec, WasmArchSpec):
        with temporary_wasm_arch(spec, overwrite=overwrite) as registered:
            yield registered
        return
    had_prev = spec.arch in _CUSTOM_HW_REGISTRY
    prev = _CUSTOM_HW_REGISTRY.get(spec.arch)
    register_hardware_arch(spec, overwrite=overwrite)
    try:
        yield spec
    finally:
        if had_prev and prev is not None:
            _CUSTOM_HW_REGISTRY[spec.arch] = prev
        else:
            _CUSTOM_HW_REGISTRY.pop(spec.arch, None)


@dataclass(frozen=True)
class _CudaHardwareAdapter:
    """Adapt a ``CudaArchSpec`` from ``cuda.arch`` to ``HardwareSpec``."""

    cuda_spec: Any

    @property
    def arch(self) -> str:
        return str(self.cuda_spec.arch)

    @property
    def family(self) -> str:
        return str(self.cuda_spec.family)

    @property
    def backend(self) -> str:
        return "cuda"

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset(self.cuda_spec.capabilities)

    @property
    def vector_width_bytes(self) -> int:
        warp = int(getattr(self.cuda_spec, "warp_size", 32))
        return warp * 4

    def supports(self, cap: str) -> bool:
        return bool(self.cuda_spec.supports(cap))

    def supports_all(self, caps: Iterable[str]) -> bool:
        return all(self.supports(c) for c in caps)

    def require(self, cap: str, *, context: str = "") -> None:
        self.cuda_spec.require(cap, context=context)

    def compiler_flags(self, compiler: str = "nvcc") -> tuple[str, ...]:
        cc = _validate_compiler_name(compiler)
        flag = str(getattr(self.cuda_spec, "nvcc_arch_flag", f"-arch={self.arch}"))
        if cc in ("nvcc", "cuda", "gcc", "clang", "nvrtc"):
            if cc == "clang":
                return (f"--cuda-gpu-arch={self.arch}",)
            return (flag,)
        raise ValueError(
            f"unsupported CUDA compiler {compiler!r}; "
            "expected 'nvcc', 'nvrtc', or 'clang'"
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.cuda_spec, name)


def _adapt_cuda_spec(spec: Any) -> HardwareSpec:
    if isinstance(spec, HardwareSpec):
        return spec
    return _CudaHardwareAdapter(spec)


def _try_resolve_cuda_arch(name: str) -> HardwareSpec | None:
    try:
        mod = importlib.import_module("loopty.backends.cuda.arch")
        resolver = getattr(mod, "resolve_cuda_arch", None)
        if resolver is None:
            return None
        return _adapt_cuda_spec(resolver(name))
    except (ImportError, AttributeError):
        return None


def _try_list_cuda_arches(
    *,
    family: str | None = None,
    capability: str | None = None,
) -> tuple[HardwareSpec, ...]:
    try:
        mod = importlib.import_module("loopty.backends.cuda.arch")
        lister = getattr(mod, "list_cuda_arches", None)
        if lister is None:
            return ()
        return tuple(
            _adapt_cuda_spec(s)
            for s in lister(family=family, capability=capability)
        )
    except (ImportError, AttributeError):
        return ()


def resolve_hardware_arch(name: str | HardwareSpec) -> HardwareSpec:
    """Resolve any CPU, WASM, CUDA (``sm_*``), or custom hardware architecture."""
    if isinstance(name, HardwareSpec):
        return name
    if not isinstance(name, str):
        raise TypeError(
            f"name must be a str or HardwareSpec, got {type(name).__name__}"
        )
    raw = name.strip()
    if not raw:
        raise ValueError("hardware architecture name must be non-empty")

    low = raw.lower()
    if low.startswith("cpu:"):
        return resolve_cpu_arch(raw[4:])
    if low.startswith("wasm:"):
        return resolve_wasm_arch(raw[5:])
    if low.startswith("cuda:"):
        cuda_name = raw[5:].strip()
        resolved_cuda = _try_resolve_cuda_arch(cuda_name)
        if resolved_cuda is not None:
            return resolved_cuda
        raise ValueError(
            f"CUDA architecture {cuda_name!r} could not be resolved "
            "(loopty.backends.cuda.arch is unavailable)"
        )

    if raw in _CUSTOM_HW_REGISTRY:
        return _CUSTOM_HW_REGISTRY[raw]
    norm = _normalize_key(raw)
    for key, spec in _CUSTOM_HW_REGISTRY.items():
        if _normalize_key(key) == norm:
            return spec

    if raw in _CPU_ARCH_REGISTRY or norm in ("native", "host", "auto") or (
        norm in _cpu_alias_map()
    ):
        return resolve_cpu_arch(raw)

    if raw in _WASM_ARCH_REGISTRY or norm in _wasm_alias_map():
        return resolve_wasm_arch(raw)

    if _CUDA_SM_RE.fullmatch(low):
        resolved_cuda = _try_resolve_cuda_arch(low)
        if resolved_cuda is not None:
            return resolved_cuda
        raise ValueError(
            f"CUDA architecture {raw!r} could not be resolved "
            "(loopty.backends.cuda.arch is unavailable)"
        )

    available = ", ".join(s.arch for s in list_hardware_arches())
    raise ValueError(
        f"unknown hardware architecture {name!r}; registered: {available}"
    )


def list_hardware_arches(
    *,
    backend: str | None = None,
    family: str | None = None,
    capability: str | None = None,
) -> tuple[HardwareSpec, ...]:
    """List registered hardware architectures across CPU, WASM, CUDA, and custom."""
    backend_norm = None if backend is None else backend.strip().lower()
    results: list[HardwareSpec] = []

    if backend_norm in (None, "cpu"):
        results.extend(list_cpu_arches(family=family, capability=capability))
    if backend_norm in (None, "wasm"):
        results.extend(list_wasm_arches(family=family, capability=capability))
    if backend_norm in (None, "cuda"):
        results.extend(_try_list_cuda_arches(family=family, capability=capability))

    custom_specs = sorted(
        _CUSTOM_HW_REGISTRY.values(),
        key=lambda s: (s.backend, s.family, s.vector_width_bytes, s.arch),
    )
    for spec in custom_specs:
        if backend_norm is not None and spec.backend.lower() != backend_norm:
            continue
        if family is not None and spec.family.lower() != family.strip().lower():
            continue
        if capability is not None and not spec.supports(capability):
            continue
        results.append(spec)

    return tuple(results)
