"""Calibrated hardware profiles and neutral hardware profile resolution."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from loopty.backends.cuda.arch import BUILTIN_CUDA_ARCHES, resolve_cuda_arch

_SM_ARCH_RE = re.compile(r"sm_[0-9]+[a-z]?")


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated hardware-pipe, memory-hierarchy, and latency parameters."""

    name: str
    kind: str  # "gpu", "cpu", "wasm"
    cost_model_device: str
    num_sms: int
    warp_size: int
    max_warps_per_sm: int
    peak_bw_gb_s: float
    dram_latency_ns: float
    cache_line_bytes: int
    vector_load_max_bytes: int
    barrier_latency_us: float
    launch_latency_us: float
    scalar_fp64_gflops: float
    scalar_fp32_gflops: float
    simd_fp32_gflops: float
    tensor_fp16_gflops: float
    dp4a_gops: float
    int8_dot_gops: float
    local_mem_bytes: int = 48 * 1024
    supports_tensor_core: bool = False
    supports_dp4a: bool = True
    native_simd_bits: int = 128
    l1_bw_gb_s: float | None = None
    tensor_fp64_gflops: float = 0.0
    effective_stream_gb_s: float | None = None
    default_mem_budget_mb: float | None = None
    l2_bw_gb_s: float | None = None
    local_mem_bw_gb_s: float | None = None
    l1_size_bytes: int | None = None
    l2_size_bytes: int | None = None
    h2d_bw_gb_s: float | None = None
    d2h_bw_gb_s: float | None = None
    max_work_group_size: int = 1024
    v128_regs: int = 0
    relaxed_simd: bool = False
    cuda_arch: str | None = None

    @property
    def bandwidth_delay_product_bytes(self) -> float:
        """Little's-Law bytes in flight required to saturate ``peak_bw_gb_s``."""
        return float(self.peak_bw_gb_s * self.dram_latency_ns)


_HOPPER_GPU = HardwareProfile(
    name="hopper_gpu",
    kind="gpu",
    cost_model_device="hopper_gpu",
    num_sms=132,
    warp_size=32,
    max_warps_per_sm=64,
    peak_bw_gb_s=3350.0,
    dram_latency_ns=600.0,
    cache_line_bytes=128,
    vector_load_max_bytes=16,
    barrier_latency_us=0.05,
    launch_latency_us=6.0,
    scalar_fp64_gflops=34000.0,
    scalar_fp32_gflops=67000.0,
    simd_fp32_gflops=67000.0,
    tensor_fp16_gflops=989000.0,
    dp4a_gops=268000.0,
    int8_dot_gops=1979000.0,
    local_mem_bytes=228 * 1024,
    supports_tensor_core=True,
    supports_dp4a=True,
    native_simd_bits=128,
    l1_bw_gb_s=18000.0,
    tensor_fp64_gflops=67000.0,
    effective_stream_gb_s=2400.0,
    default_mem_budget_mb=81920.0,
    l2_bw_gb_s=6500.0,
    local_mem_bw_gb_s=18000.0,
    h2d_bw_gb_s=50.0,
    d2h_bw_gb_s=50.0,
    cuda_arch="sm_90a",
)


_CPU_BASE = HardwareProfile(
    name="cpu",
    kind="cpu",
    cost_model_device="generic_cpu",
    num_sms=16,
    warp_size=8,
    max_warps_per_sm=2,
    peak_bw_gb_s=60.0,
    dram_latency_ns=80.0,
    cache_line_bytes=64,
    vector_load_max_bytes=32,
    barrier_latency_us=0.5,
    launch_latency_us=0.5,
    scalar_fp64_gflops=32.0,
    scalar_fp32_gflops=64.0,
    simd_fp32_gflops=512.0,
    tensor_fp16_gflops=0.0,
    dp4a_gops=1024.0,
    int8_dot_gops=1024.0,
    local_mem_bytes=32 * 1024,
    supports_tensor_core=False,
    supports_dp4a=True,
    native_simd_bits=256,
    effective_stream_gb_s=35.0,
    default_mem_budget_mb=4096.0,
)


_WASM_SIMD128 = HardwareProfile(
    name="wasm_simd128",
    kind="wasm",
    cost_model_device="wasm_simd128",
    num_sms=1,
    warp_size=4,
    max_warps_per_sm=1,
    peak_bw_gb_s=29.9,
    dram_latency_ns=60.0,
    cache_line_bytes=64,
    vector_load_max_bytes=16,
    barrier_latency_us=0.1,
    launch_latency_us=2.0,
    scalar_fp64_gflops=6.0,
    scalar_fp32_gflops=12.0,
    simd_fp32_gflops=24.0,
    tensor_fp16_gflops=0.0,
    dp4a_gops=55.0,
    int8_dot_gops=55.0,
    local_mem_bytes=32 * 1024,
    supports_tensor_core=False,
    supports_dp4a=True,
    native_simd_bits=128,
    l1_bw_gb_s=60.0,
    effective_stream_gb_s=10.0,
    default_mem_budget_mb=128.0,
    l2_bw_gb_s=42.0,
    max_work_group_size=1,
    v128_regs=16,
    relaxed_simd=False,
)


#: Single canonical table of built-in hardware profiles.
HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "hopper_gpu": _HOPPER_GPU,
    "h200_sxm": replace(
        _HOPPER_GPU,
        name="h200_sxm",
        cost_model_device="h200_sxm",
        peak_bw_gb_s=4800.0,
        effective_stream_gb_s=3400.0,
        default_mem_budget_mb=144384.0,
    ),
    "full_fp64_141g_gpu": replace(
        _HOPPER_GPU,
        name="full_fp64_141g_gpu",
        cost_model_device="full_fp64_141g_gpu",
        peak_bw_gb_s=3030.0,
        effective_stream_gb_s=2400.0,
        default_mem_budget_mb=144384.0,
    ),
    "blackwell_gpu": replace(
        _HOPPER_GPU,
        name="blackwell_gpu",
        cost_model_device="blackwell_gpu",
        num_sms=160,
        peak_bw_gb_s=8000.0,
        dram_latency_ns=550.0,
        launch_latency_us=5.0,
        scalar_fp64_gflops=45000.0,
        scalar_fp32_gflops=90000.0,
        simd_fp32_gflops=90000.0,
        tensor_fp16_gflops=2250000.0,
        dp4a_gops=4500000.0,
        int8_dot_gops=4500000.0,
        l1_bw_gb_s=32000.0,
        tensor_fp64_gflops=90000.0,
        effective_stream_gb_s=5600.0,
        default_mem_budget_mb=196608.0,
        l2_bw_gb_s=14000.0,
        local_mem_bw_gb_s=32000.0,
        h2d_bw_gb_s=64.0,
        d2h_bw_gb_s=64.0,
        cuda_arch="sm_100a",
    ),
    "generic_gpu": replace(
        _HOPPER_GPU,
        name="generic_gpu",
        cost_model_device="generic_gpu",
        num_sms=64,
        max_warps_per_sm=48,
        peak_bw_gb_s=1500.0,
        dram_latency_ns=500.0,
        barrier_latency_us=0.08,
        launch_latency_us=10.0,
        scalar_fp64_gflops=10000.0,
        scalar_fp32_gflops=20000.0,
        simd_fp32_gflops=20000.0,
        tensor_fp16_gflops=312000.0,
        dp4a_gops=80000.0,
        int8_dot_gops=624000.0,
        local_mem_bytes=48 * 1024,
        l1_bw_gb_s=8000.0,
        tensor_fp64_gflops=19500.0,
        effective_stream_gb_s=1000.0,
        default_mem_budget_mb=16384.0,
        l2_bw_gb_s=3500.0,
        local_mem_bw_gb_s=8000.0,
        h2d_bw_gb_s=24.0,
        d2h_bw_gb_s=24.0,
        cuda_arch="sm_80",
    ),
    "cpu": _CPU_BASE,
    "avx512_cpu": replace(
        _CPU_BASE,
        name="avx512_cpu",
        num_sms=32,
        warp_size=16,
        peak_bw_gb_s=200.0,
        dram_latency_ns=90.0,
        vector_load_max_bytes=64,
        scalar_fp64_gflops=64.0,
        scalar_fp32_gflops=128.0,
        simd_fp32_gflops=2048.0,
        dp4a_gops=4096.0,
        int8_dot_gops=8192.0,
        local_mem_bytes=48 * 1024,
        native_simd_bits=512,
        effective_stream_gb_s=140.0,
    ),
    "wasm_relaxed_simd": replace(
        _WASM_SIMD128,
        name="wasm_relaxed_simd",
        cost_model_device="wasm_relaxed_simd",
        launch_latency_us=1.5,
        simd_fp32_gflops=48.0,
        dp4a_gops=120.0,
        int8_dot_gops=120.0,
        effective_stream_gb_s=14.0,
        relaxed_simd=True,
    ),
    "wasm_simd128": _WASM_SIMD128,
}


_PROFILE_ALIASES: dict[str, str] = {
    **{
        spec.arch: spec.default_roofline_profile
        for spec in BUILTIN_CUDA_ARCHES.values()
    },
    "generic_cpu": "cpu",
    "host": "cpu",
    "c": "cpu",
    "wasm": "wasm_simd128",
    "wasm_relaxed": "wasm_relaxed_simd",
    "hopper": "hopper_gpu",
    "h100": "hopper_gpu",
    "h200": "h200_sxm",
    "hopper_h200": "h200_sxm",
    "blackwell": "blackwell_gpu",
    "b200": "blackwell_gpu",
    "b100": "blackwell_gpu",
    "gb200": "blackwell_gpu",
    "volta": "generic_gpu",
    "ampere": "generic_gpu",
    "ada": "generic_gpu",
    "gpu": "generic_gpu",
    "cuda": "hopper_gpu",
    "opencl": "generic_gpu",
}

_BUILTIN_HARDWARE_PROFILES: dict[str, HardwareProfile] = dict(HARDWARE_PROFILES)
_BUILTIN_PROFILE_ALIASES: dict[str, str] = dict(_PROFILE_ALIASES)


def register_hardware_profile(
    name: str,
    profile: HardwareProfile,
    *,
    aliases: Iterable[str] = (),
    overwrite: bool = False,
) -> HardwareProfile:
    """Register a custom :class:`HardwareProfile` for roofline analysis."""
    key = name.strip().lower()
    if not key:
        raise ValueError("hardware profile name must be non-empty")
    if not isinstance(profile, HardwareProfile):
        raise TypeError(
            f"expected HardwareProfile, got {type(profile).__name__}"
        )
    if key in HARDWARE_PROFILES and not overwrite:
        raise ValueError(
            f"hardware profile {name!r} is already registered "
            "(pass overwrite=True to replace)"
        )
    HARDWARE_PROFILES[key] = profile
    for alias in aliases:
        alias_key = alias.strip().lower()
        if not alias_key:
            continue
        if alias_key in _PROFILE_ALIASES and not overwrite:
            raise ValueError(
                f"hardware profile alias {alias!r} is already registered "
                "(pass overwrite=True to replace)"
            )
        _PROFILE_ALIASES[alias_key] = key
    return profile


def unregister_hardware_profile(name: str) -> None:
    """Remove a custom hardware profile (restores shadowed built-ins)."""
    key = name.strip().lower()
    if key in _BUILTIN_HARDWARE_PROFILES:
        HARDWARE_PROFILES[key] = _BUILTIN_HARDWARE_PROFILES[key]
    else:
        HARDWARE_PROFILES.pop(key, None)
    for alias in [a for a, target in _PROFILE_ALIASES.items() if target == key]:
        if alias in _BUILTIN_PROFILE_ALIASES:
            _PROFILE_ALIASES[alias] = _BUILTIN_PROFILE_ALIASES[alias]
        else:
            _PROFILE_ALIASES.pop(alias, None)


@contextmanager
def temporary_hardware_profile(
    name: str,
    profile: HardwareProfile,
    *,
    aliases: Iterable[str] = (),
    overwrite: bool = False,
) -> Iterator[HardwareProfile]:
    """Context manager registering a :class:`HardwareProfile` temporarily."""
    key = name.strip().lower()
    had_prev = key in HARDWARE_PROFILES
    prev = HARDWARE_PROFILES.get(key)
    alias_keys = [a.strip().lower() for a in aliases if a.strip()]
    prev_aliases = {a: _PROFILE_ALIASES.get(a) for a in alias_keys}
    register_hardware_profile(name, profile, aliases=alias_keys, overwrite=overwrite)
    try:
        yield profile
    finally:
        if had_prev and prev is not None:
            HARDWARE_PROFILES[key] = prev
        else:
            HARDWARE_PROFILES.pop(key, None)
        for alias_key, old_val in prev_aliases.items():
            if old_val is not None:
                _PROFILE_ALIASES[alias_key] = old_val
            else:
                _PROFILE_ALIASES.pop(alias_key, None)


def _profile_key_for_cuda_arch(arch: str) -> str:
    """Map a CUDA ``sm_*`` architecture to its canonical roofline profile key."""
    spec = resolve_cuda_arch(arch)
    key = spec.default_roofline_profile.strip().lower()
    if key in HARDWARE_PROFILES:
        return key
    aliased = _PROFILE_ALIASES.get(key, "")
    if aliased in HARDWARE_PROFILES:
        return aliased
    return "generic_gpu"


def _select_base_profile(
    raw_target: str, label_low: str, fallback: str = ""
) -> HardwareProfile:
    """Pick the neutral fallback architectural profile for a target + label."""
    if raw_target.startswith("wasm"):
        is_rel = "relaxed" in raw_target or "relaxed" in label_low
        return HARDWARE_PROFILES["wasm_relaxed_simd" if is_rel else "wasm_simd128"]
    if raw_target == "cuda" or raw_target.startswith("cuda:"):
        arch_part = raw_target.split(":", 1)[1].strip() if ":" in raw_target else ""
        if _SM_ARCH_RE.fullmatch(arch_part):
            return HARDWARE_PROFILES[_profile_key_for_cuda_arch(arch_part)]
        sm_match = _SM_ARCH_RE.search(label_low)
        if sm_match is not None:
            return HARDWARE_PROFILES[_profile_key_for_cuda_arch(sm_match.group(0))]
        if any(
            t in raw_target or t in label_low
            for t in ("blackwell", "b200", "b100", "gb200")
        ):
            return HARDWARE_PROFILES["blackwell_gpu"]
        if any(
            t in raw_target or t in label_low for t in ("hopper", "h100", "h200")
        ):
            return HARDWARE_PROFILES["hopper_gpu"]
        return HARDWARE_PROFILES["generic_gpu"]
    if raw_target in ("c", "cpu", "host") or (
        raw_target == "opencl" and ("cpu" in label_low or "fallback" in label_low)
    ):
        return HARDWARE_PROFILES["avx512_cpu" if "avx512" in label_low else "cpu"]
    key = _PROFILE_ALIASES.get(raw_target, _PROFILE_ALIASES.get(fallback.lower()))
    return HARDWARE_PROFILES.get(key or "generic_gpu", HARDWARE_PROFILES["generic_gpu"])


def _pos_float(val: Any, default: float) -> float:
    return float(val) if (val is not None and float(val) > 0.0) else default


def _pos_int(val: Any, default: int) -> int:
    return int(val) if (val is not None and int(val) > 0) else default


def _hardware_profile_from_calibrated(
    cal: Any, *, target: str = "opencl"
) -> HardwareProfile:
    """Convert a ``CalibratedDevice`` into a ``HardwareProfile``."""
    raw_target = str(getattr(cal, "target", "") or target).strip().lower()
    label = str(getattr(cal, "device_label", "") or "").strip()
    label_low = label.lower()
    base = _select_base_profile(raw_target, label_low, fallback=target)
    kind = base.kind

    num_sms = _pos_int(getattr(cal, "compute_units", None), 0)
    if num_sms <= 0:
        m_cu = re.search(r"-(\d+)cu\b", label_low)
        m_th = re.search(r"-(\d+)t(?:-|\b)", label_low) if kind == "cpu" else None
        m = m_cu or m_th
        num_sms = max(1, int(m.group(1))) if m else base.num_sms

    simd_bits = _pos_int(getattr(cal, "simd_width_bits", None), 0)
    if simd_bits <= 0:
        if kind == "cpu":
            simd_bits = (
                512
                if "avx512" in label_low
                else (
                    256
                    if "avx2" in label_low
                    else (
                        128
                        if ("neon" in label_low or "sve" in label_low)
                        else base.native_simd_bits
                    )
                )
            )
        else:
            simd_bits = base.native_simd_bits

    warp_default = max(1, simd_bits // 32) if kind == "cpu" else base.warp_size
    warp_size = _pos_int(getattr(cal, "warp_size", None), warp_default)
    cal_mwg = getattr(cal, "max_work_group_size", None)
    max_warps = (
        max(1, int(cal_mwg) // warp_size)
        if (cal_mwg and int(cal_mwg) > 0 and warp_size > 0)
        else base.max_warps_per_sm
    )

    fp32_fb = _pos_float(getattr(cal, "compute_gflops", None), base.simd_fp32_gflops)
    fp32_peak = _pos_float(getattr(cal, "fp32_gflops", None), fp32_fb)
    scale = fp32_peak / base.simd_fp32_gflops if base.simd_fp32_gflops > 0.0 else 1.0
    scalar_fp32 = (
        fp32_peak
        if kind == "gpu"
        else (
            fp32_peak / max(1, simd_bits // 32)
            if kind == "cpu"
            else base.scalar_fp32_gflops * scale
        )
    )
    fp64_raw, fp16_raw, int8_raw = (
        getattr(cal, "fp64_gflops", None),
        getattr(cal, "fp16_gflops", None),
        getattr(cal, "int8_giops", None),
    )
    scalar_fp64 = (
        max(0.0, float(fp64_raw))
        if fp64_raw is not None
        else base.scalar_fp64_gflops * scale
    )
    if fp16_raw is not None:
        tensor_fp16 = max(0.0, float(fp16_raw))
        supports_tc = bool(kind == "gpu" and tensor_fp16 > fp32_peak * 2.5)
    else:
        tensor_fp16 = (
            base.tensor_fp16_gflops * scale if base.supports_tensor_core else 0.0
        )
        supports_tc = bool(base.supports_tensor_core)
    if int8_raw is not None:
        dp4a_gops = int8_dot = max(0.0, float(int8_raw))
        supports_dp4a = dp4a_gops > 0.0
    else:
        dp4a_gops, int8_dot = base.dp4a_gops * scale, base.int8_dot_gops * scale
        supports_dp4a = bool(base.supports_dp4a)

    opt = {
        dst: getattr(cal, src, None) or getattr(base, dst)
        for dst, src in (
            ("l1_bw_gb_s", "l1_bw_gbs"),
            ("l2_bw_gb_s", "l2_bw_gbs"),
            ("local_mem_bw_gb_s", "local_mem_bw_gbs"),
            ("l1_size_bytes", "l1_size_bytes"),
            ("l2_size_bytes", "l2_size_bytes"),
            ("h2d_bw_gb_s", "h2d_bw_gbs"),
            ("d2h_bw_gb_s", "d2h_bw_gbs"),
        )
    }
    return replace(
        base,
        name=label or base.name,
        num_sms=num_sms,
        warp_size=warp_size,
        max_warps_per_sm=max_warps,
        peak_bw_gb_s=_pos_float(getattr(cal, "dram_bw_gbs", None), base.peak_bw_gb_s),
        dram_latency_ns=_pos_float(
            getattr(cal, "dram_latency_ns", None), base.dram_latency_ns
        ),
        vector_load_max_bytes=(
            max(16, simd_bits // 8) if kind == "cpu" else base.vector_load_max_bytes
        ),
        launch_latency_us=max(
            0.0, float(getattr(cal, "launch_overhead_us", base.launch_latency_us))
        ),
        scalar_fp64_gflops=scalar_fp64,
        scalar_fp32_gflops=scalar_fp32,
        simd_fp32_gflops=fp32_peak,
        tensor_fp16_gflops=tensor_fp16,
        dp4a_gops=dp4a_gops,
        int8_dot_gops=int8_dot,
        local_mem_bytes=_pos_int(
            getattr(cal, "local_mem_bytes", None), base.local_mem_bytes
        ),
        supports_tensor_core=supports_tc,
        supports_dp4a=supports_dp4a,
        native_simd_bits=simd_bits,
        tensor_fp64_gflops=(
            base.tensor_fp64_gflops * scale
            if (supports_tc and fp64_raw is None)
            else 0.0
        ),
        max_work_group_size=_pos_int(cal_mwg, base.max_work_group_size),
        **opt,
    )


def resolve_hardware_profile(
    profile: HardwareProfile | str | Any | None,
    *,
    target: str = "opencl",
) -> HardwareProfile:
    """Resolve ``profile`` (preset name, ``HardwareProfile``, or device profile)."""
    if isinstance(profile, HardwareProfile):
        return profile
    if profile is None:
        t_low = target.strip().lower()
        if t_low.startswith("cuda:"):
            arch_part = t_low.split(":", 1)[1].strip()
            key = (
                _profile_key_for_cuda_arch(arch_part)
                if _SM_ARCH_RE.fullmatch(arch_part)
                else _PROFILE_ALIASES.get(arch_part, "generic_gpu")
            )
        else:
            key = _PROFILE_ALIASES.get(t_low, "generic_gpu")
        return HARDWARE_PROFILES[key]
    if isinstance(profile, str):
        norm = profile.strip().lower()
        if _SM_ARCH_RE.fullmatch(norm) and norm not in HARDWARE_PROFILES:
            return HARDWARE_PROFILES[_profile_key_for_cuda_arch(norm)]
        key = _PROFILE_ALIASES.get(norm, norm)
        if key in HARDWARE_PROFILES:
            return HARDWARE_PROFILES[key]
        if norm.startswith("cuda:"):
            arch_part = norm.split(":", 1)[1].strip()
            if _SM_ARCH_RE.fullmatch(arch_part):
                return HARDWARE_PROFILES[_profile_key_for_cuda_arch(arch_part)]
        raise ValueError(
            f"unknown hardware profile {profile!r}; expected one of: "
            f"{', '.join(sorted(HARDWARE_PROFILES))}"
        )
    if all(
        hasattr(profile, a)
        for a in ("dram_bw_gbs", "compute_gflops", "launch_overhead_us")
    ):
        return _hardware_profile_from_calibrated(profile, target=target)
    if hasattr(profile, "bandwidth_gb_s") and hasattr(profile, "compute_units"):
        kind = str(getattr(profile, "kind", "gpu"))
        pname = str(getattr(profile, "name", "") or "").strip().lower()
        base = HARDWARE_PROFILES.get(
            _PROFILE_ALIASES.get(pname, pname),
            HARDWARE_PROFILES["cpu" if kind == "cpu" else "generic_gpu"],
        )
        fp32 = float(getattr(profile, "peak_fp32_gflops", base.simd_fp32_gflops))
        return replace(
            base,
            name=str(getattr(profile, "name", base.name)),
            kind=kind,
            num_sms=max(1, int(getattr(profile, "compute_units", base.num_sms))),
            warp_size=max(1, int(getattr(profile, "warp_size", base.warp_size))),
            peak_bw_gb_s=float(getattr(profile, "bandwidth_gb_s", base.peak_bw_gb_s)),
            scalar_fp64_gflops=float(
                getattr(profile, "peak_fp64_gflops", base.scalar_fp64_gflops)
            ),
            scalar_fp32_gflops=fp32,
            simd_fp32_gflops=fp32,
            local_mem_bytes=int(
                getattr(profile, "local_mem_bytes", base.local_mem_bytes)
            ),
        )
    raise TypeError(
        "profile must be a HardwareProfile, CalibratedDevice, DeviceProfile, "
        f"preset name, or None; got {type(profile)}"
    )
