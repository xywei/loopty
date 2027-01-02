"""Declarative CUDA GPU architecture specifications, capabilities, and emitter registry.

Adding support for a new GPU generation (for example ``sm_110a`` or a custom
SKU) requires registering a single :class:`CudaArchSpec` here (or via
:func:`register_cuda_arch`) instead of editing scattered version checks across
the CUDA backend and roofline profiler.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, ``pyopencl``, or ``lanky``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "BUILTIN_CUDA_ARCHES",
    "CudaArchSpec",
    "RegisteredCudaEmitter",
    "format_compute_cap",
    "get_cuda_arch",
    "get_cuda_emitter",
    "list_cuda_arches",
    "list_cuda_emitters",
    "parse_cuda_sm",
    "register_cuda_arch",
    "register_cuda_emitter",
    "resolve_cuda_arch",
    "temporary_cuda_arch",
    "temporary_cuda_emitter",
    "unregister_cuda_arch",
    "unregister_cuda_emitter",
]

_ARCH_RE = re.compile(r"sm_([0-9]+)([a-z]?)")

#: Architecture-locked capabilities that are not automatically forward-inherited
#: by unknown/unregistered newer SM numbers.
_ARCH_LOCKED_CAPABILITIES: frozenset[str] = frozenset({"wgmma", "tcgen05"})


def parse_cuda_sm(arch: str) -> int:
    """Return the numeric SM architecture version (e.g. ``'sm_90a' -> 90``)."""
    match = _ARCH_RE.fullmatch(arch)
    if match is None:
        raise ValueError(f"invalid CUDA architecture {arch!r}")
    return int(match.group(1))


def _parse_arch_parts(arch: str) -> tuple[int, int, int, bool]:
    """Parse ``'sm_100a'`` into ``(sm_num, major, minor, accelerated)``."""
    match = _ARCH_RE.fullmatch(arch)
    if match is None:
        raise ValueError(f"invalid CUDA architecture {arch!r}")
    sm_num = int(match.group(1))
    suffix = match.group(2)
    major, minor = divmod(sm_num, 10)
    return sm_num, major, minor, suffix == "a"


@dataclass(frozen=True)
class CudaArchSpec:
    """Declarative hardware and ISA specification for one CUDA SM architecture."""

    arch: str
    family: str
    sm_major: int
    sm_minor: int
    arch_accelerated: bool = False
    capabilities: frozenset[str] = frozenset()
    warp_size: int = 32
    max_smem_per_block_kb: int = 48
    tmem_per_sm_kb: int = 0
    registers_per_sm: int = 65536
    min_ptx_isa: str = "7.0"
    tensor_core_families: tuple[str, ...] = ()
    default_roofline_profile: str = "generic_gpu"

    def __post_init__(self) -> None:
        sm_num, parsed_major, parsed_minor, parsed_accel = _parse_arch_parts(self.arch)
        if not self.family or not self.family.strip():
            raise ValueError(f"CudaArchSpec.family must be non-empty for {self.arch!r}")
        if not self.min_ptx_isa or not self.min_ptx_isa.strip():
            raise ValueError(
                f"CudaArchSpec.min_ptx_isa must be non-empty for {self.arch!r}"
            )
        if self.sm_major <= 0 or self.sm_minor < 0:
            raise ValueError(
                f"invalid SM compute capability ({self.sm_major}, {self.sm_minor})"
            )
        if self.sm_major != parsed_major or self.sm_minor != parsed_minor:
            raise ValueError(
                f"CudaArchSpec {self.arch!r} (sm_{sm_num}) does not match "
                f"sm_major={self.sm_major}, sm_minor={self.sm_minor}"
            )
        if bool(self.arch_accelerated) != parsed_accel:
            raise ValueError(
                f"CudaArchSpec {self.arch!r} "
                f"arch_accelerated={self.arch_accelerated!r} "
                f"conflicts with arch suffix (expected {parsed_accel!r})"
            )
        if self.warp_size <= 0:
            raise ValueError(f"warp_size must be positive, got {self.warp_size}")
        if self.max_smem_per_block_kb < 0:
            raise ValueError(
                f"max_smem_per_block_kb must be non-negative, got "
                f"{self.max_smem_per_block_kb}"
            )
        if self.tmem_per_sm_kb < 0:
            raise ValueError(
                f"tmem_per_sm_kb must be non-negative, got {self.tmem_per_sm_kb}"
            )
        if self.registers_per_sm <= 0:
            raise ValueError(
                f"registers_per_sm must be positive, got {self.registers_per_sm}"
            )
        if not isinstance(self.capabilities, frozenset):
            object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        if not isinstance(self.tensor_core_families, tuple):
            object.__setattr__(
                self, "tensor_core_families", tuple(self.tensor_core_families)
            )

    @property
    def sm_version(self) -> int:
        """Numeric SM version (e.g. ``90`` for ``sm_90a``, ``100`` for ``sm_100a``)."""
        return self.sm_major * 10 + self.sm_minor

    @property
    def nvcc_arch_flag(self) -> str:
        """``nvcc`` architecture flag (e.g. ``'-arch=sm_100a'``)."""
        return f"-arch={self.arch}"

    def supports(self, cap: str) -> bool:
        """Return ``True`` iff this architecture supports capability ``cap``."""
        return cap in self.capabilities

    def supports_all(self, caps: Iterable[str]) -> bool:
        """Return ``True`` iff this architecture supports every cap in ``caps``."""
        return all(cap in self.capabilities for cap in caps)

    def require(self, cap: str, *, context: str = "") -> None:
        """Raise an actionable :class:`ValueError` if ``cap`` is unsupported."""
        if cap in self.capabilities:
            return
        raise ValueError(_format_missing_capability(self, cap, context=context))

    def supports_dtype(self, dtype: str) -> bool:
        """Return ``True`` iff this architecture supports storage/compute ``dtype``."""
        key = dtype.strip().lower()
        if key in (
            "fp64",
            "float64",
            "f64",
            "double",
            "fp32",
            "float32",
            "f32",
            "float",
        ):
            return True
        cap = _DTYPE_TO_CAPABILITY.get(key)
        if cap is None:
            raise ValueError(
                f"unknown CUDA dtype {dtype!r}; expected one of fp64, fp32, tf32, "
                "fp16, bf16, fp8_e4m3, fp8_e5m2, fp4_e2m1"
            )
        return self.supports(cap)


_DTYPE_TO_CAPABILITY: Mapping[str, str] = MappingProxyType(
    {
        "tf32": "tf32",
        "fp16": "fp16",
        "float16": "fp16",
        "f16": "fp16",
        "half": "fp16",
        "__half": "fp16",
        "fp16_fp32acc": "fp16",
        "bf16": "bf16",
        "bfloat16": "bf16",
        "__nv_bfloat16": "bf16",
        "bf16_fp32acc": "bf16",
        "fp8": "fp8_e4m3",
        "fp8_e4m3": "fp8_e4m3",
        "fp8_e4m3fn": "fp8_e4m3",
        "float8_e4m3fn": "fp8_e4m3",
        "__nv_fp8_e4m3": "fp8_e4m3",
        "fp8_e4m3_scaled": "fp8_e4m3",
        "fp8_e5m2": "fp8_e5m2",
        "float8_e5m2": "fp8_e5m2",
        "__nv_fp8_e5m2": "fp8_e5m2",
        "fp4": "fp4_e2m1",
        "nvfp4": "fp4_e2m1",
        "fp4_e2m1": "fp4_e2m1",
        "float4_e2m1fn": "fp4_e2m1",
        "__nv_fp4_e2m1": "fp4_e2m1",
        "nvfp4_scaled": "fp4_e2m1",
    }
)


def _format_missing_capability(
    spec: CudaArchSpec, cap: str, *, context: str = ""
) -> str:
    """Build a clear, actionable refusal naming arch, capability, and alternatives."""
    prefix = f"{context}: " if context else ""
    supporting = [
        entry.arch
        for entry in list_cuda_arches(capability=cap)
    ]
    supported_on = (
        f"supported on: {', '.join(supporting)}"
        if supporting
        else "not enabled on any currently registered CUDA architecture"
    )

    if cap == "wgmma":
        if spec.family == "blackwell" or spec.supports("tcgen05"):
            tmem_note = (
                " (with TMEM on datacenter sm_100a)"
                if spec.supports("tmem") or spec.supports("tcgen05")
                else ""
            )
            return (
                f"{prefix}CUDA architecture {spec.arch!r} ({spec.family}) does not "
                f"support Hopper-only 'wgmma'; Blackwell uses 'tcgen05'{tmem_note} "
                f"rather than Hopper 'wgmma' ({supported_on}). Supported alternatives "
                f"on {spec.arch!r}: 'mma_sync' (emit_fa2_mma_sync_cuda), "
                "'decode_fp16_gqa' (emit_decode_fp16_gqa_cuda), or a custom emitter "
                "registered via register_cuda_emitter(...)."
            )
        if spec.sm_major == 9 and spec.sm_minor == 0 and not spec.arch_accelerated:
            return (
                f"{prefix}CUDA architecture {spec.arch!r} ({spec.family}) does not "
                f"support 'wgmma'; Hopper 'wgmma' requires the accelerated target "
                f"'sm_90a' ({supported_on}). Supported alternatives on "
                f"{spec.arch!r}: 'mma_sync' (emit_fa2_mma_sync_cuda) or "
                "'decode_fp16_gqa' (emit_decode_fp16_gqa_cuda)."
            )
        alts = (
            "'mma_sync' (emit_fa2_mma_sync_cuda), 'decode_fp16_gqa' "
            "(emit_decode_fp16_gqa_cuda), or a custom registered emitter"
            if spec.supports("mma_sync")
            else "'wmma' or a custom registered emitter"
        )
        return (
            f"{prefix}CUDA architecture {spec.arch!r} ({spec.family}) does not "
            f"support 'wgmma' ({supported_on}). Supported alternatives on "
            f"{spec.arch!r}: {alts}."
        )

    alternatives: list[str] = []
    if cap == "tcgen05" and spec.supports("wgmma"):
        alternatives.append("'wgmma' (Hopper sm_90a)")
    if spec.supports("mma_sync") and cap not in ("mma_sync", "cp_async"):
        alternatives.append("'mma_sync'")
    if spec.supports("wmma") and cap != "wmma":
        alternatives.append("'wmma'")
    alt_clause = (
        f" Available alternatives on {spec.arch!r}: {', '.join(alternatives)}."
        if alternatives
        else ""
    )
    return (
        f"{prefix}CUDA architecture {spec.arch!r} ({spec.family}) does not support "
        f"capability {cap!r} ({supported_on}).{alt_clause}"
    )


_VOLTA_CAPS = frozenset({"fp16", "wmma"})
_AMPERE_CAPS = _VOLTA_CAPS | frozenset(
    {"bf16", "tf32", "mma_sync", "dmma", "cp_async"}
)
_ADA_CAPS = _AMPERE_CAPS | frozenset({"fp8_e4m3", "fp8_e5m2"})
_HOPPER_CAPS = _ADA_CAPS | frozenset({"tma", "cluster", "dsmem", "pdl"})
_HOPPER_ACCEL_CAPS = _HOPPER_CAPS | frozenset({"wgmma"})
_BLACKWELL_DC_CAPS = _HOPPER_CAPS | frozenset({"fp4_e2m1", "tmem"})
_BLACKWELL_DC_ACCEL_CAPS = _BLACKWELL_DC_CAPS | frozenset({"tcgen05"})
_BLACKWELL_WS_CAPS = _HOPPER_CAPS | frozenset({"fp4_e2m1"})

_BUILTIN_ARCH_LIST: tuple[CudaArchSpec, ...] = (
    CudaArchSpec(
        arch="sm_70",
        family="volta",
        sm_major=7,
        sm_minor=0,
        arch_accelerated=False,
        capabilities=_VOLTA_CAPS,
        warp_size=32,
        max_smem_per_block_kb=96,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="6.0",
        tensor_core_families=("wmma",),
        default_roofline_profile="generic_gpu",
    ),
    CudaArchSpec(
        arch="sm_80",
        family="ampere",
        sm_major=8,
        sm_minor=0,
        arch_accelerated=False,
        capabilities=_AMPERE_CAPS,
        warp_size=32,
        max_smem_per_block_kb=164,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="7.0",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="generic_gpu",
    ),
    CudaArchSpec(
        arch="sm_86",
        family="ampere",
        sm_major=8,
        sm_minor=6,
        arch_accelerated=False,
        capabilities=_AMPERE_CAPS,
        warp_size=32,
        max_smem_per_block_kb=99,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="7.1",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="generic_gpu",
    ),
    CudaArchSpec(
        arch="sm_89",
        family="ada",
        sm_major=8,
        sm_minor=9,
        arch_accelerated=False,
        capabilities=_ADA_CAPS,
        warp_size=32,
        max_smem_per_block_kb=99,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="7.8",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="generic_gpu",
    ),
    CudaArchSpec(
        arch="sm_90",
        family="hopper",
        sm_major=9,
        sm_minor=0,
        arch_accelerated=False,
        capabilities=_HOPPER_CAPS,
        warp_size=32,
        max_smem_per_block_kb=228,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="8.0",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="hopper_gpu",
    ),
    CudaArchSpec(
        arch="sm_90a",
        family="hopper",
        sm_major=9,
        sm_minor=0,
        arch_accelerated=True,
        capabilities=_HOPPER_ACCEL_CAPS,
        warp_size=32,
        max_smem_per_block_kb=228,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="8.0",
        tensor_core_families=("wmma", "mma_sync", "dmma", "wgmma"),
        default_roofline_profile="hopper_gpu",
    ),
    CudaArchSpec(
        arch="sm_100",
        family="blackwell",
        sm_major=10,
        sm_minor=0,
        arch_accelerated=False,
        capabilities=_BLACKWELL_DC_CAPS,
        warp_size=32,
        max_smem_per_block_kb=228,
        tmem_per_sm_kb=256,
        registers_per_sm=65536,
        min_ptx_isa="8.6",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="blackwell_gpu",
    ),
    CudaArchSpec(
        arch="sm_100a",
        family="blackwell",
        sm_major=10,
        sm_minor=0,
        arch_accelerated=True,
        capabilities=_BLACKWELL_DC_ACCEL_CAPS,
        warp_size=32,
        max_smem_per_block_kb=228,
        tmem_per_sm_kb=256,
        registers_per_sm=65536,
        min_ptx_isa="8.6",
        tensor_core_families=("wmma", "mma_sync", "dmma", "tcgen05"),
        default_roofline_profile="blackwell_gpu",
    ),
    CudaArchSpec(
        arch="sm_120",
        family="blackwell",
        sm_major=12,
        sm_minor=0,
        arch_accelerated=False,
        capabilities=_BLACKWELL_WS_CAPS,
        warp_size=32,
        max_smem_per_block_kb=99,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="8.7",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="blackwell_gpu",
    ),
    CudaArchSpec(
        arch="sm_120a",
        family="blackwell",
        sm_major=12,
        sm_minor=0,
        arch_accelerated=True,
        capabilities=_BLACKWELL_WS_CAPS,
        warp_size=32,
        max_smem_per_block_kb=99,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="8.7",
        tensor_core_families=("wmma", "mma_sync", "dmma"),
        default_roofline_profile="blackwell_gpu",
    ),
)

#: Immutable mapping of built-in CUDA SM specifications.
BUILTIN_CUDA_ARCHES: Mapping[str, CudaArchSpec] = MappingProxyType(
    {spec.arch: spec for spec in _BUILTIN_ARCH_LIST}
)

_ARCH_REGISTRY: dict[str, CudaArchSpec] = dict(BUILTIN_CUDA_ARCHES)


def format_compute_cap(major: int, minor: int) -> str:
    """Format a CUDA compute capability pair into an ``nvcc`` target name.

    Automatically appends the architecture-accelerated ``'a'`` suffix whenever
    ``sm_<major><minor>a`` is registered with ``arch_accelerated=True``
    (e.g. ``(9, 0) -> 'sm_90a'``, ``(10, 0) -> 'sm_100a'``,
    ``(12, 0) -> 'sm_120a'``).
    """
    accel_name = f"sm_{major}{minor}a"
    accel_spec = _ARCH_REGISTRY.get(accel_name)
    if accel_spec is not None and accel_spec.arch_accelerated:
        return accel_spec.arch
    return f"sm_{major}{minor}"


def get_cuda_arch(arch: str) -> CudaArchSpec:
    """Return the registered :class:`CudaArchSpec` for ``arch``."""
    spec = _ARCH_REGISTRY.get(arch)
    if spec is None:
        raise KeyError(
            f"unregistered CUDA architecture {arch!r}; registered: "
            f"{', '.join(s.arch for s in list_cuda_arches())}"
        )
    return spec


def _synthesize_fallback_spec(arch: str) -> CudaArchSpec:
    """Construct a conservative :class:`CudaArchSpec` for an unregistered SM string."""
    sm_num, major, minor, accelerated = _parse_arch_parts(arch)
    candidates = [
        spec
        for spec in _ARCH_REGISTRY.values()
        if spec.sm_version <= sm_num and not spec.arch_accelerated
    ]
    if candidates:
        base = max(candidates, key=lambda s: s.sm_version)
        caps = base.capabilities - _ARCH_LOCKED_CAPABILITIES
        tc_families = tuple(
            f for f in base.tensor_core_families if f not in _ARCH_LOCKED_CAPABILITIES
        )
        family = (
            base.family
            if base.sm_major == major
            else ("blackwell" if major in (10, 12) else f"sm_{major}x")
        )
        return CudaArchSpec(
            arch=arch,
            family=family,
            sm_major=major,
            sm_minor=minor,
            arch_accelerated=accelerated,
            capabilities=caps,
            warp_size=base.warp_size,
            max_smem_per_block_kb=base.max_smem_per_block_kb,
            tmem_per_sm_kb=0,
            registers_per_sm=base.registers_per_sm,
            min_ptx_isa=base.min_ptx_isa,
            tensor_core_families=tc_families,
            default_roofline_profile=base.default_roofline_profile,
        )
    return CudaArchSpec(
        arch=arch,
        family=f"sm_{major}x",
        sm_major=major,
        sm_minor=minor,
        arch_accelerated=accelerated,
        capabilities=frozenset(),
        warp_size=32,
        max_smem_per_block_kb=48,
        tmem_per_sm_kb=0,
        registers_per_sm=65536,
        min_ptx_isa="5.0",
        tensor_core_families=(),
        default_roofline_profile="generic_gpu",
    )


def resolve_cuda_arch(arch: str | CudaArchSpec) -> CudaArchSpec:
    """Resolve ``arch`` (a registered name, valid ``sm_*`` string, or spec)."""
    if isinstance(arch, CudaArchSpec):
        return arch
    if not isinstance(arch, str):
        raise TypeError(
            f"arch must be a str or CudaArchSpec, got {type(arch).__name__}"
        )
    registered = _ARCH_REGISTRY.get(arch)
    if registered is not None:
        return registered
    return _synthesize_fallback_spec(arch)


def list_cuda_arches(
    *,
    family: str | None = None,
    capability: str | None = None,
) -> tuple[CudaArchSpec, ...]:
    """List registered CUDA architectures ordered by SM version."""
    specs = sorted(
        _ARCH_REGISTRY.values(),
        key=lambda s: (s.sm_major, s.sm_minor, s.arch_accelerated, s.arch),
    )
    if family is not None:
        fam_low = family.strip().lower()
        specs = [s for s in specs if s.family.lower() == fam_low]
    if capability is not None:
        specs = [s for s in specs if s.supports(capability)]
    return tuple(specs)


def register_cuda_arch(
    spec: CudaArchSpec, *, overwrite: bool = False
) -> CudaArchSpec:
    """Register a custom (or updated) :class:`CudaArchSpec`."""
    if not isinstance(spec, CudaArchSpec):
        raise TypeError(f"expected CudaArchSpec, got {type(spec).__name__}")
    if spec.arch in _ARCH_REGISTRY and not overwrite:
        raise ValueError(
            f"CUDA architecture {spec.arch!r} is already registered "
            "(pass overwrite=True to replace)"
        )
    _ARCH_REGISTRY[spec.arch] = spec
    return spec


def unregister_cuda_arch(arch: str) -> None:
    """Remove a custom architecture registration (restores shadowed built-ins)."""
    if arch in BUILTIN_CUDA_ARCHES:
        _ARCH_REGISTRY[arch] = BUILTIN_CUDA_ARCHES[arch]
    else:
        _ARCH_REGISTRY.pop(arch, None)


@contextmanager
def temporary_cuda_arch(
    spec: CudaArchSpec, *, overwrite: bool = False
) -> Iterator[CudaArchSpec]:
    """Context manager registering ``spec`` temporarily and restoring on exit."""
    had_prev = spec.arch in _ARCH_REGISTRY
    prev = _ARCH_REGISTRY.get(spec.arch)
    register_cuda_arch(spec, overwrite=overwrite)
    try:
        yield spec
    finally:
        if had_prev and prev is not None:
            _ARCH_REGISTRY[spec.arch] = prev
        else:
            _ARCH_REGISTRY.pop(spec.arch, None)


# {{{ Extensible CUDA kernel emitter registry


@dataclass(frozen=True)
class RegisteredCudaEmitter:
    """Metadata and callable for a registered CUDA kernel emitter."""

    name: str
    emitter: Callable[..., Any]
    required_capabilities: frozenset[str] = frozenset()
    description: str = ""


def _lazy_emitter(module_name: str, attr_name: str) -> Callable[..., Any]:
    """Defer importing a built-in emitter module until first invocation."""

    def _call(*args: Any, **kwargs: Any) -> Any:
        import importlib

        fn = getattr(importlib.import_module(module_name), attr_name)
        return fn(*args, **kwargs)

    _call.__name__ = attr_name
    _call.__qualname__ = f"{module_name}.{attr_name}"
    return _call


_BUILTIN_EMITTERS: Mapping[str, RegisteredCudaEmitter] = MappingProxyType(
    {
        "fa2_mma_sync": RegisteredCudaEmitter(
            name="fa2_mma_sync",
            emitter=_lazy_emitter(
                "loopty.backends.cuda.mma_ptx", "emit_fa2_mma_sync_cuda"
            ),
            required_capabilities=frozenset({"fp16", "mma_sync", "cp_async"}),
            description="Multi-warp PTX mma.sync.m16n8k16 + ldmatrix FA2 attention",
        ),
        "fa3_wgmma": RegisteredCudaEmitter(
            name="fa3_wgmma",
            emitter=_lazy_emitter(
                "loopty.backends.cuda.tma_wgmma", "emit_fa3_wgmma_cuda"
            ),
            required_capabilities=frozenset({"fp16", "wgmma", "cp_async"}),
            description="Hopper sm_90a warp-specialized WGMMA + mbarrier FA3 attention",
        ),
        "dmma_multiwarp": RegisteredCudaEmitter(
            name="dmma_multiwarp",
            emitter=_lazy_emitter(
                "loopty.backends.cuda.mma_ptx", "emit_dmma_multiwarp_cuda"
            ),
            required_capabilities=frozenset({"dmma", "cp_async"}),
            description="Multi-warp FP64 mma.sync.m8n8k4 Tensor-Core GEMM",
        ),
        "decode_fp16_gqa": RegisteredCudaEmitter(
            name="decode_fp16_gqa",
            emitter=_lazy_emitter(
                "loopty.backends.cuda.decode_fp16", "emit_decode_fp16_gqa_cuda"
            ),
            required_capabilities=frozenset({"fp16"}),
            description="Split-K half8 register-broadcast GQA decode attention",
        ),
    }
)

_EMITTER_REGISTRY: dict[str, RegisteredCudaEmitter] = dict(_BUILTIN_EMITTERS)


def register_cuda_emitter(
    name: str,
    emitter: Callable[..., Any],
    *,
    required_capabilities: Iterable[str] = (),
    description: str = "",
    overwrite: bool = False,
) -> RegisteredCudaEmitter:
    """Register a custom CUDA kernel emitter gated by ``CudaArchSpec`` capabilities."""
    key = name.strip()
    if not key:
        raise ValueError("emitter name must be a non-empty string")
    if not callable(emitter):
        raise TypeError(f"emitter must be callable, got {type(emitter).__name__}")
    if key in _EMITTER_REGISTRY and not overwrite:
        raise ValueError(
            f"CUDA emitter {key!r} is already registered "
            "(pass overwrite=True to replace)"
        )
    entry = RegisteredCudaEmitter(
        name=key,
        emitter=emitter,
        required_capabilities=frozenset(required_capabilities),
        description=description,
    )
    _EMITTER_REGISTRY[key] = entry
    return entry


def unregister_cuda_emitter(name: str) -> None:
    """Remove a custom CUDA emitter (restores shadowed built-ins)."""
    if name in _BUILTIN_EMITTERS:
        _EMITTER_REGISTRY[name] = _BUILTIN_EMITTERS[name]
    else:
        _EMITTER_REGISTRY.pop(name, None)


def get_cuda_emitter(
    name: str, arch: str | CudaArchSpec | None = None
) -> Callable[..., Any]:
    """Look up CUDA emitter ``name`` and verify ``arch`` supports its capabilities."""
    entry = _EMITTER_REGISTRY.get(name)
    if entry is None:
        raise KeyError(
            f"unknown CUDA emitter {name!r}; registered: "
            f"{', '.join(sorted(_EMITTER_REGISTRY))}"
        )
    if arch is not None:
        spec = resolve_cuda_arch(arch)
        for cap in sorted(entry.required_capabilities):
            spec.require(cap, context=f"CUDA emitter {name!r}")
    return entry.emitter


def list_cuda_emitters(
    *, arch: str | CudaArchSpec | None = None
) -> tuple[RegisteredCudaEmitter, ...]:
    """List registered CUDA emitters, optionally filtered to those usable on arch."""
    entries = sorted(_EMITTER_REGISTRY.values(), key=lambda e: e.name)
    if arch is not None:
        spec = resolve_cuda_arch(arch)
        entries = [
            e for e in entries if spec.supports_all(e.required_capabilities)
        ]
    return tuple(entries)


@contextmanager
def temporary_cuda_emitter(
    name: str,
    emitter: Callable[..., Any],
    *,
    required_capabilities: Iterable[str] = (),
    description: str = "",
    overwrite: bool = False,
) -> Iterator[RegisteredCudaEmitter]:
    """Context manager registering a CUDA emitter temporarily."""
    had_prev = name in _EMITTER_REGISTRY
    prev = _EMITTER_REGISTRY.get(name)
    entry = register_cuda_emitter(
        name,
        emitter,
        required_capabilities=required_capabilities,
        description=description,
        overwrite=overwrite,
    )
    try:
        yield entry
    finally:
        if had_prev and prev is not None:
            _EMITTER_REGISTRY[name] = prev
        else:
            _EMITTER_REGISTRY.pop(name, None)


# }}}
