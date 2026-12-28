"""Static analytical cost, occupancy, coalescing, and register-pressure model.

Sits in core :mod:`loopty` (zero imports from :mod:`loopty.perf.tools` or
:mod:`loopty.stdlib`) and imports ``loopy``, ``islpy``, ``pymbolic``, and
``pyopencl`` strictly lazily inside functions.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty.backends.protocol import get_target_caps
from loopty.perf.roofline import (
    _PROFILE_ALIASES,
    HARDWARE_PROFILES,
    HardwareProfile,
    _count_expr_flops_generic,
    _dtype_itemsize_and_kind,
    _isl_dim_extents,
    _walk_expr,
)
from loopty.perf.roofline import (
    _TRANSCENDENTALS as _TRANSCENDENTAL_FUNCS,
)
from loopty.perf.roofline import (
    _eval_symbolic_int as _eval_int_expr,
)
from loopty.perf.roofline import (
    _expr_vars_generic as _expr_vars,
)

__all__ = [
    "PERF_WARNINGS_ENV",
    "CostModelReport",
    "DeviceProfile",
    "PerfDiagnostic",
    "PerformanceWarning",
    "warn_of_performance",
    "analyze_schedule",
    "assert_perf_budget",
    "rank_schedules",
]

#: Environment variable that disables automatic compile-time PerformanceWarnings.
PERF_WARNINGS_ENV = "LOOPTY_NO_PERF_WARNINGS"

_CL_DEVICE_TYPE_CPU = 1 << 1
_CL_DEVICE_TYPE_GPU = 1 << 2


from loopty.backends.hooks import PerformanceWarning  # noqa: E402, F401


def _perf_warnings_disabled() -> bool:
    return os.environ.get(PERF_WARNINGS_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def warn_of_performance(message: str, *, stacklevel: int = 2) -> None:
    """Issue a :class:`PerformanceWarning`, unless :data:`PERF_WARNINGS_ENV` is set."""
    if not _perf_warnings_disabled():
        warnings.warn(message, PerformanceWarning, stacklevel=stacklevel + 1)


# {{{ Device profiles


@dataclass(frozen=True)
class DeviceProfile:
    """Portable hardware parameters used by the static cost and occupancy model."""

    name: str
    kind: str = "gpu"
    local_mem_bytes: int = 48 * 1024
    registers_per_sm: int = 65536
    max_registers_per_item: int = 255
    max_threads_per_sm: int = 2048
    max_wgs_per_sm: int = 32
    max_wg_size: int = 1024
    warp_size: int = 32
    compute_units: int = 64
    bandwidth_gb_s: float = 1500.0
    peak_fp64_gflops: float = 10000.0
    peak_fp32_gflops: float = 20000.0
    private_spill_threshold_bytes: int = 256
    register_spill_threshold: int = 128
    v128_regs: int = 0
    simd_width_bits: int = 0
    default_memory_budget_mb: float | None = None
    relaxed_simd: bool = False
    has_relaxed_fma: bool = False
    has_i8x16_dot: bool = False

    @classmethod
    def from_hardware_profile(
        cls, hw: HardwareProfile, *, name: str | None = None
    ) -> DeviceProfile:
        is_gpu, is_wasm = hw.kind == "gpu", hw.kind == "wasm"
        return cls(
            name=name or hw.cost_model_device or hw.name,
            kind=hw.kind,
            local_mem_bytes=0 if is_wasm else hw.local_mem_bytes,
            registers_per_sm=65536 if is_gpu else 0,
            max_registers_per_item=16 if is_wasm else 255,
            max_threads_per_sm=2048 if is_gpu else 1,
            max_wgs_per_sm=32 if is_gpu else 1,
            max_wg_size=hw.max_work_group_size,
            warp_size=hw.warp_size,
            compute_units=hw.num_sms,
            bandwidth_gb_s=hw.peak_bw_gb_s,
            peak_fp64_gflops=hw.scalar_fp64_gflops,
            peak_fp32_gflops=hw.simd_fp32_gflops,
            private_spill_threshold_bytes=256,
            register_spill_threshold=16 if is_wasm else 128,
            v128_regs=hw.v128_regs,
            simd_width_bits=hw.native_simd_bits if is_wasm else 0,
            default_memory_budget_mb=hw.default_mem_budget_mb if is_wasm else None,
            relaxed_simd=hw.relaxed_simd,
            has_relaxed_fma=hw.relaxed_simd,
            has_i8x16_dot=hw.relaxed_simd,
        )

    @classmethod
    def preset(cls, name: str) -> DeviceProfile:
        key = name.strip().lower()
        hw = HARDWARE_PROFILES.get(_PROFILE_ALIASES.get(key, key))
        if hw is None:
            known = ", ".join(sorted({*HARDWARE_PROFILES, "generic_cpu"}))
            raise ValueError(
                f"unknown DeviceProfile preset {name!r}; expected one of: {known}"
            )
        return cls.from_hardware_profile(hw)

    @classmethod
    def from_opencl_device(cls, dev: Any) -> DeviceProfile:
        if hasattr(dev, "device") and dev.device is not None:
            dev = dev.device
        elif hasattr(dev, "devices") and dev.devices:
            dev = dev.devices[0]

        raw_name = str(getattr(dev, "name", "") or "").strip() or "opencl_device"
        raw_type = getattr(dev, "type", 0)
        if isinstance(raw_type, str):
            upper = raw_type.upper()
            is_cpu = "CPU" in upper and "GPU" not in upper
        elif isinstance(raw_type, int) and not isinstance(raw_type, bool):
            is_cpu = bool(raw_type & _CL_DEVICE_TYPE_CPU) and not bool(
                raw_type & _CL_DEVICE_TYPE_GPU
            )
        else:
            is_cpu = False

        base = cls.preset("generic_cpu" if is_cpu else "generic_gpu")

        def _pos_int(attr: str, default: int) -> int:
            val = getattr(dev, attr, None)
            return (
                int(val)
                if (isinstance(val, int) and not isinstance(val, bool) and val > 0)
                else default
            )

        max_wg = _pos_int("max_work_group_size", base.max_wg_size)
        warp = next(
            (
                int(v)
                for a in (
                    "preferred_work_group_size_multiple",
                    "warp_size",
                    "wavefront_width",
                )
                if isinstance(v := getattr(dev, a, None), int)
                and not isinstance(v, bool)
                and v > 0
            ),
            base.warp_size,
        )
        from dataclasses import replace

        return replace(
            base,
            name=raw_name,
            kind="cpu" if is_cpu else "gpu",
            local_mem_bytes=_pos_int("local_mem_size", base.local_mem_bytes),
            registers_per_sm=0 if is_cpu else base.registers_per_sm,
            max_threads_per_sm=1 if is_cpu else max(base.max_threads_per_sm, max_wg),
            max_wgs_per_sm=1 if is_cpu else base.max_wgs_per_sm,
            max_wg_size=max_wg,
            warp_size=warp,
            compute_units=_pos_int("max_compute_units", base.compute_units),
        )


def resolve_device_profile(
    device: DeviceProfile | str | Any | None, *, target: str = "opencl"
) -> DeviceProfile:
    """Resolve ``device`` (None, preset str, DeviceProfile, or OpenCL object)."""
    if isinstance(device, DeviceProfile):
        return device
    if isinstance(device, HardwareProfile):
        return DeviceProfile.from_hardware_profile(device)
    if isinstance(device, str):
        return DeviceProfile.preset(device)
    if device is None:
        caps = get_target_caps(target)
        return DeviceProfile.preset(
            "wasm_simd128"
            if caps.is_wasm
            else ("generic_cpu" if caps.is_cpu else "generic_gpu")
        )
    return DeviceProfile.from_opencl_device(device)


# }}}


# {{{ Diagnostics & Report dataclasses


@dataclass(frozen=True)
class PerfDiagnostic:
    """Structured static performance diagnostic emitted by the cost model."""

    code: str
    severity: str
    summary: str
    detail: str
    suggestion: str

    @property
    def kind(self) -> str:
        return self.code.lower()

    def __str__(self) -> str:
        return (
            f"[{self.severity.upper()}] {self.code}: {self.summary} — "
            f"{self.detail} Suggestion: {self.suggestion}"
        )


@dataclass(frozen=True)
class CostModelReport:
    """Static analytical cost, occupancy, coalescing, and register-pressure report."""

    kernel_name: str
    target: str
    device: DeviceProfile
    wg_size: int | None
    local_mem_bytes: int
    private_mem_bytes: int
    estimated_registers_per_item: int
    estimated_wgs_per_sm: int | None
    estimated_occupancy_pct: float | None
    barrier_count: int
    coalesced_global_reads: int
    strided_global_reads: int
    coalesced_global_writes: int
    strided_global_writes: int
    estimated_flops_per_wg: float | None
    estimated_global_bytes_per_wg: float | None
    arithmetic_intensity: float | None
    score: float
    warnings: tuple[PerfDiagnostic, ...]
    buildable: bool = True
    error: str | None = None
    estimated_v128_regs: int | None = None
    estimated_memory_mb: float | None = None
    vectorized_loops: int = 0
    unvectorized_reductions: int = 0
    warp_tail_waste_pct: float | None = None

    @property
    def high_warnings(self) -> tuple[PerfDiagnostic, ...]:
        return tuple(w for w in self.warnings if w.severity == "high")

    def warning_codes(self) -> tuple[str, ...]:
        return tuple(w.code for w in self.warnings)

    def summary(self) -> str:
        return self.summary_line()

    def summary_line(self) -> str:
        if not self.buildable:
            return (
                f"{self.kernel_name} ({self.device.name}): "
                f"UNBUILDABLE ({self.error or 'refuted'})"
            )
        warn_s = (
            f", warnings=[{', '.join(w.code for w in self.warnings)}]"
            if self.warnings
            else ""
        )
        if self.device.kind == "wasm":
            cap = self.device.v128_regs or 16
            v128_s = (
                f"{self.estimated_v128_regs}/{cap}"
                if self.estimated_v128_regs is not None
                else f"n/a/{cap}"
            )
            mem_s = (
                f"{self.estimated_memory_mb:.2f} MB"
                if self.estimated_memory_mb is not None
                else "n/a MB"
            )
            return (
                f"{self.kernel_name} ({self.device.name}): v128_regs={v128_s}, "
                f"est_mem={mem_s}, vec_loops={self.vectorized_loops}, "
                f"score={self.score:.1f}{warn_s}"
            )
        occ_s = (
            f"{self.estimated_occupancy_pct:.1f}%"
            if self.estimated_occupancy_pct is not None
            else "n/a"
        )
        wg_s = str(self.wg_size) if self.wg_size is not None else "sym"
        return (
            f"{self.kernel_name} ({self.device.name}): wg={wg_s}, occ={occ_s}, "
            f"local={self.local_mem_bytes}B, private={self.private_mem_bytes}B, "
            f"est_regs={self.estimated_registers_per_item}, "
            f"barriers={self.barrier_count}, score={self.score:.1f}{warn_s}"
        )

    def __str__(self) -> str:
        header = (
            f"CostModelReport({self.kernel_name}, "
            f"target={self.target}, device={self.device.name})"
        )
        if not self.buildable:
            return "\n".join(
                [
                    f"{header}: UNBUILDABLE",
                    f"  Error: {self.error}",
                    *(f"  - {w}" for w in self.warnings),
                ]
            )
        if self.device.kind == "wasm":
            cap = self.device.v128_regs or 16
            v128_s = (
                f"{self.estimated_v128_regs}/{cap}"
                if self.estimated_v128_regs is not None
                else f"n/a/{cap}"
            )
            mem_s = (
                f"{self.estimated_memory_mb:.2f} MB"
                if self.estimated_memory_mb is not None
                else "n/a"
            )
            budget_s = (
                f" / {self.device.default_memory_budget_mb:.0f} MB"
                if self.device.default_memory_budget_mb is not None
                else ""
            )
            relaxed_s = (
                "relaxed-fma+i8x16-dot"
                if self.device.relaxed_simd
                else "portable-simd128"
            )
            lines = [
                header,
                f"  Wasm SIMD: {self.device.simd_width_bits}-bit ({relaxed_s}) | "
                f"v128_regs={v128_s} | vec_loops={self.vectorized_loops} | "
                f"Score: {self.score:.1f}",
                f"  Linear memory: est_mem={mem_s}{budget_s}, "
                f"private_scratch={self.private_mem_bytes} B, "
                f"unvec_reductions={self.unvectorized_reductions}",
            ]
        else:
            occ_s = (
                f"{self.estimated_occupancy_pct:.1f}% "
                f"({self.estimated_wgs_per_sm} WGs/SM)"
                if self.estimated_occupancy_pct is not None
                else "n/a"
            )
            wg_s = str(self.wg_size) if self.wg_size is not None else "symbolic"
            waste_s = (
                f" | Warp tail waste: {self.warp_tail_waste_pct:.1f}%"
                if (
                    self.warp_tail_waste_pct is not None
                    and self.warp_tail_waste_pct > 0.0
                )
                else ""
            )
            lines = [
                header,
                f"  Work-group size: {wg_s} | Occupancy: {occ_s}{waste_s} | "
                f"Score: {self.score:.1f}",
                f"  Memory: __local={self.local_mem_bytes} B, "
                f"__private={self.private_mem_bytes} B, "
                f"est_regs={self.estimated_registers_per_item}/item, "
                f"barriers={self.barrier_count}",
                f"  Global coalescing: reads={self.coalesced_global_reads} "
                f"coalesced / {self.strided_global_reads} strided, "
                f"writes={self.coalesced_global_writes} coalesced / "
                f"{self.strided_global_writes} strided",
            ]
            if (
                self.estimated_flops_per_wg is not None
                and self.estimated_global_bytes_per_wg is not None
            ):
                ai_s = (
                    f"{self.arithmetic_intensity:.3f} FLOP/B"
                    if self.arithmetic_intensity is not None
                    else "n/a"
                )
                lines.append(
                    f"  Roofline/WG: {self.estimated_flops_per_wg:.0f} FLOPs, "
                    f"{self.estimated_global_bytes_per_wg:.0f} B, AI={ai_s}"
                )
        if self.warnings:
            lines.extend(
                [
                    f"  Diagnostics ({len(self.warnings)}):",
                    *(f"    - {w}" for w in self.warnings),
                ]
            )
        return "\n".join(lines)


# }}}


# {{{ Symbolic expression, dtype & coalescing helpers


def _extract_iname_extents(sub: Any, hints: Mapping[str, int]) -> dict[str, int]:
    from loopty.verify.named import as_isl_set

    extents: dict[str, int] = {}
    for dom in getattr(sub, "domains", ()):
        try:
            for name, ext in _isl_dim_extents(as_isl_set(dom), hints).items():
                extents.setdefault(name, ext)
        except Exception:  # noqa: BLE001
            continue
    return extents


def _dtype_itemsize(dtype_obj: Any) -> int | None:
    if dtype_obj is None:
        return None
    try:
        return int(np.dtype(getattr(dtype_obj, "numpy_dtype", dtype_obj)).itemsize)
    except Exception:  # noqa: BLE001
        return None


def _dtype_is_inexact(dtype_obj: Any) -> bool:
    return True if dtype_obj is None else _dtype_itemsize_and_kind(dtype_obj)[1] in "fc"


def _eval_shape_elems(shape: Any, hints: Mapping[str, int], lp_auto: Any) -> int | None:
    if shape is None or shape == () or shape is lp_auto:
        return 1
    if not isinstance(shape, tuple):
        return None
    dims = [_eval_int_expr(d, hints) for d in shape]
    if not all(d is not None and d >= 0 for d in dims):
        return None
    return math.prod(d for d in dims if d is not None) if dims else 1


def _contains_subscript_with_vars(expr: Any, target_vars: set[str]) -> bool:
    for node in _walk_expr(expr, include_aggregate=False):
        if type(node).__name__ == "Subscript":
            idx = node.index
            if any(
                _expr_vars(it) & target_vars
                for it in (idx if isinstance(idx, tuple) else (idx,))
            ):
                return True
    return False


def _affine_stride(expr: Any, var_name: str) -> tuple[bool, int | None]:
    """Compute linear coefficient of ``var_name`` in ``expr``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, int | float | np.number | bool):
        return True, 0
    if isinstance(expr, VAR_TYPES):
        return (True, 1) if expr.name == var_name else (True, 0)
    if isinstance(expr, ADD_TYPES):
        total = 0
        for child in expr.children:
            ok, c = _affine_stride(child, var_name)
            if not ok or c is None:
                return False, None
            total += c
        return True, total
    if isinstance(expr, PRODUCT_TYPES):
        dep_coeff: int | None = None
        const_scale = 1
        has_sym = False
        for child in expr.children:
            if var_name in _expr_vars(child):
                if dep_coeff is not None:
                    return False, None
                ok, c = _affine_stride(child, var_name)
                if not ok or c is None:
                    return False, None
                dep_coeff = c
            elif isinstance(child, int | np.integer) and not isinstance(child, bool):
                const_scale *= int(child)
            else:
                has_sym = True
        if dep_coeff is None:
            return True, 0
        return (False, None) if has_sym else (True, dep_coeff * const_scale)
    if isinstance(expr, REMAINDER_TYPES):
        return (
            (False, None)
            if var_name in _expr_vars(expr.denominator)
            else _affine_stride(expr.numerator, var_name)
        )
    return (True, 0) if var_name not in _expr_vars(expr) else (False, None)


def _unit_stride_axis(arg: Any, ndim: int) -> int:
    if ndim <= 1:
        return 0
    dim_tags = getattr(arg, "dim_tags", None)
    if dim_tags is not None and len(dim_tags) == ndim:
        if type(dim_tags[-1]).__name__ == "VectorArrayDimTag" and ndim >= 2:
            return ndim - 2
        for axis, tag in enumerate(dim_tags):
            stride = getattr(tag, "stride", None)
            if isinstance(stride, int | np.integer) and int(stride) == 1:
                return axis
        for axis, tag in enumerate(dim_tags):
            if getattr(tag, "layout_nesting_level", None) == 0:
                return axis
    return ndim - 1


def _collect_subscripts(expr: Any) -> list[Any]:
    return [
        n
        for n in _walk_expr(expr, include_aggregate=False)
        if type(n).__name__ == "Subscript"
    ]


def _check_subscript_stride(
    sub_node: Any,
    arrays: Mapping[str, Any],
    target_vars: set[str],
    label: str,
) -> tuple[bool, bool, str | None]:
    """Check whether ``sub_node`` has contiguous access along ``target_vars``."""
    from loopty.ir.expr import VAR_TYPES

    if not target_vars or not isinstance(sub_node.aggregate, VAR_TYPES):
        return False, True, None
    arr_name = sub_node.aggregate.name
    arg = arrays.get(arr_name)
    if arg is None:
        return False, True, None

    raw_idx = sub_node.index
    idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    unit_axis = _unit_stride_axis(arg, len(idx_tuple))
    used_axes = [ax for ax, e in enumerate(idx_tuple) if _expr_vars(e) & target_vars]
    if not used_axes:
        return False, True, None
    if any(
        _contains_subscript_with_vars(idx_tuple[ax], target_vars) for ax in used_axes
    ):
        return (label != "l.0"), True, None

    non_unit = [ax for ax in used_axes if ax != unit_axis]
    if non_unit:
        return (
            True,
            False,
            f"{arr_name}[...] has {label} on non-innermost axis {non_unit[0]} "
            f"(unit-stride axis is {unit_axis})",
        )

    unit_expr = idx_tuple[unit_axis]
    active = [v for v in sorted(target_vars) if v in _expr_vars(unit_expr)]
    if len(active) != 1:
        return (
            True,
            False,
            f"{arr_name}[...] combines multiple {label} inames on axis {unit_axis}",
        )
    ok, coeff = _affine_stride(unit_expr, active[0])
    if ok and coeff is not None and abs(coeff) == 1:
        return True, True, None
    stride_desc = (
        f"stride {abs(coeff)} > 1"
        if (ok and coeff is not None and abs(coeff) > 1)
        else (
            f"stride {abs(coeff)}"
            if (ok and coeff is not None)
            else "non-unit symbolic stride"
        )
    )
    return True, False, f"{arr_name}[...] has {label} {stride_desc} on axis {unit_axis}"


def _classify_global_subscript(
    sub_node: Any, global_arrays: Mapping[str, Any], l0_inames: set[str]
) -> tuple[str | None, str | None]:
    dep, unit_ok, detail = _check_subscript_stride(
        sub_node, global_arrays, l0_inames, "l.0"
    )
    if not dep:
        return None, None
    return ("coalesced", None) if unit_ok else ("strided", detail)


def _check_unit_stride_along(
    sub_node: Any, arrays: Mapping[str, Any], var_name: str
) -> tuple[bool, bool, str | None]:
    return _check_subscript_stride(sub_node, arrays, {var_name}, var_name)


# }}}


# {{{ FLOPs, bytes, barriers & Wasm analysis


def _count_expr_flops(expr: Any, iname_extents: Mapping[str, int]) -> float | None:
    def _trip(red: Any) -> int | None:
        trip = 1
        for iname in red.inames:
            ext = iname_extents.get(iname)
            if ext is None:
                return None
            trip *= ext
        return trip

    return _count_expr_flops_generic(
        expr, outer_card=1, reduction_trip=_trip, count_floor_div=False
    )


def _collect_reduction_nodes(expr: Any) -> list[Any]:
    return [n for n in _walk_expr(expr) if hasattr(n, "inames") and hasattr(n, "expr")]


def _tile_registers(
    sub: Any,
    dtypes: Mapping[str, Any],
    global_arrays: Mapping[str, Any],
    unrolled: Mapping[str, int],
) -> int:
    """Registers of 32 bits that the sums of an unrolled tile keep alive at once.

    A sum keeps one running value for each copy of its statement. Each element that
    the copies read is loaded once and kept: ``a[i, r]`` of a ``4 x 8`` tile is 4
    values, not 32. A ``float64`` takes two registers and a ``complex128`` takes four.
    The statements of one loop nest are alive together, those of different nests are
    not.
    """
    import loopy as lp

    def words(dtype: Any) -> int:
        return max(1, math.ceil((_dtype_itemsize(dtype) or 4) / 4))

    def copies(names: Iterable[str]) -> int:
        return math.prod(unrolled[n] for n in set(names) if n in unrolled)

    running: dict[frozenset[str], int] = {}
    loaded: dict[frozenset[str], dict[str, int]] = {}
    for insn in sub.instructions:
        if not isinstance(insn, lp.Assignment):
            continue
        sums = _collect_reduction_nodes(insn.expression)
        if not sums:
            continue
        nest = frozenset(insn.within_inames)
        width = words(dtypes.get(getattr(insn, "assignee_name", "")))
        inner = {id(n) for s in sums for n in _collect_reduction_nodes(s.expr)}
        outermost = sum(id(s) not in inner for s in sums)
        running[nest] = running.get(nest, 0) + outermost * width * copies(nest)
        # Two sums over the same range name its index differently and read the same.
        summed = [name for s in sums for name in s.inames if name not in unrolled]
        reads = loaded.setdefault(nest, {})
        for node in _collect_subscripts(insn.expression):
            name = getattr(node.aggregate, "name", "")
            if name in global_arrays:
                key = re.sub(
                    r"\w+", lambda w: "_" if w[0] in summed else w[0], str(node)
                )
                reads[key] = words(dtypes.get(name)) * copies(
                    _expr_vars(node.index)
                )
    return max((running[n] + sum(loaded[n].values()) for n in running), default=0)


def _collect_transcendental_calls(expr: Any) -> list[str]:
    found: list[str] = []
    for node in _walk_expr(expr):
        if type(node).__name__ == "Call":
            raw = getattr(node.function, "name", "")
            base = (
                raw[:-1]
                if raw.endswith("f") and raw[:-1] in _TRANSCENDENTAL_FUNCS
                else raw
            )
            if base in _TRANSCENDENTAL_FUNCS and base not in found:
                found.append(base)
    return found


def _expr_is_dot_or_mac(expr: Any) -> bool:
    sub_arrays: set[str] = set()
    for node in _walk_expr(expr, descend_subscripts=False):
        cls = type(node).__name__
        if cls == "Product" or (
            cls == "Call" and getattr(node.function, "name", "") in ("fma", "mad")
        ):
            return True
        if cls == "Subscript" and isinstance(
            agg := getattr(node.aggregate, "name", None), str
        ):
            sub_arrays.add(agg)
    return len(sub_arrays) >= 2


def _infer_tunit_exactness(t_unit: Any, explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    entry = getattr(t_unit, "default_entrypoint", None)
    if entry is None:
        return "approx"
    opts = tuple(getattr(getattr(entry, "options", None), "build_options", ()) or ())
    pre_text = "\n".join(
        str(p[1])
        for p in (getattr(entry, "preambles", ()) or ())
        if isinstance(p, tuple) and len(p) >= 2
    )
    if (
        "-ffp-contract=off" in opts
        or "-fno-fast-math" in opts
        or "FP_CONTRACT OFF" in pre_text
    ):
        return "exact"
    if "-ffast-math" in opts:
        return "approx"
    return (
        "reassoc"
        if ("-ffp-contract=fast" in opts or "FP_CONTRACT ON" in pre_text)
        else "approx"
    )


def _analyze_wasm_subkernels(
    t_unit: Any,
    subs: list[Any],
    *,
    profile: DeviceProfile,
    hints: Mapping[str, int],
    exactness: str | None,
    max_memory_mb: float | None,
) -> tuple[int, float | None, int, int, int, list[PerfDiagnostic]]:
    """Run Wasm SIMD128 / Relaxed-SIMD static analysis across ``subs``."""
    import loopy as lp
    from loopy.kernel.data import IlpBaseTag, UnrollTag, VectorizeTag

    from loopty.backends.lower import HostLanes
    from loopty.ir.expr import VAR_TYPES

    eff_exactness = _infer_tunit_exactness(t_unit, exactness)
    mem_budget_mb = float(
        max_memory_mb
        if max_memory_mb is not None
        else (
            profile.default_memory_budget_mb
            if profile.default_memory_budget_mb is not None
            else 128.0
        )
    )

    est_v128 = v128_private_peak = v128_body_peak = vec_loops = unvec_red_count = (
        scalar_trans_count
    ) = 0
    unvec_red_high = resolved_any_array = False
    unvec_red_details: list[str] = []
    scalar_trans_ops: list[str] = []
    seen_arg_footprints: dict[str, int] = {}
    temp_footprints: list[tuple[str, int]] = []

    for sub in subs:
        iname_extents = _extract_iname_extents(sub, hints)
        arrays: dict[str, Any] = {}
        for arg in sub.args:
            if isinstance(arg, lp.ArrayArg):
                arrays[arg.name] = arg
                if arg.name not in seen_arg_footprints:
                    shape = getattr(arg, "shape", None)
                    itemsize = _dtype_itemsize(getattr(arg, "dtype", None))
                    if isinstance(shape, tuple) and shape and itemsize is not None:
                        n_el = _eval_shape_elems(shape, hints, lp.auto)
                        if n_el is not None:
                            seen_arg_footprints[arg.name] = n_el * itemsize
                            resolved_any_array = True

        sub_private_v128 = 0
        for tv_name, tv in sub.temporary_variables.items():
            arrays[tv_name] = tv
            n_elems = _eval_shape_elems(getattr(tv, "shape", ()), hints, lp.auto)
            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if n_elems is not None and itemsize is not None:
                nbytes = n_elems * itemsize
                temp_footprints.append((tv_name, nbytes))
                if n_elems > 1:
                    resolved_any_array = True
                if getattr(tv, "address_space", None) in (
                    lp.AddressSpace.PRIVATE,
                    lp.auto,
                ):
                    sub_private_v128 += (
                        1 if n_elems == 1 else max(1, math.ceil(nbytes / 16))
                    )

        vec_inames: set[str] = set()
        unr_extents: dict[str, int] = {}
        explicit_vec_widths: dict[str, int] = {}
        for name, iname in sub.inames.items():
            tags = iname.tags
            if any(isinstance(t, VectorizeTag | HostLanes) for t in tags):
                vec_inames.add(name)
            if any(isinstance(t, VectorizeTag) for t in tags):
                if (ext := iname_extents.get(name)) is not None and ext > 0:
                    explicit_vec_widths[name] = ext
            if any(isinstance(t, UnrollTag | IlpBaseTag) for t in tags):
                unr_extents[name] = max(1, iname_extents.get(name, 2))
        vec_loops += len(vec_inames)

        sub_max_body_v128 = 0
        for insn in sub.instructions:
            if not isinstance(insn, lp.Assignment):
                continue
            red_nodes = _collect_reduction_nodes(insn.expression)
            all_red_inames = {n for rn in red_nodes for n in rn.inames}
            assignee_subs = _collect_subscripts(insn.assignee)
            expr_subs = _collect_subscripts(insn.expression)

            loop_carried: tuple[str, ...] = ()
            if not red_nodes and assignee_subs:
                target_arr = getattr(insn, "assignee_name", None)
                a_vars = set().union(*(_expr_vars(s.index) for s in assignee_subs))
                if any(
                    isinstance(s.aggregate, VAR_TYPES)
                    and s.aggregate.name == target_arr
                    for s in expr_subs
                ):
                    extra = [
                        ln
                        for ln in sorted(insn.within_inames)
                        if ln not in a_vars and iname_extents.get(ln, 8) >= 4
                    ]
                    if extra:
                        loop_carried = tuple(extra)

            active_inames = set(insn.within_inames) | all_red_inames
            has_vec = bool(active_inames & vec_inames)
            unr_prod = 1
            for ln in active_inames:
                if ln in unr_extents:
                    unr_prod *= unr_extents[ln]
                if ln in explicit_vec_widths:
                    arr_obj = arrays.get(getattr(insn, "assignee_name", ""))
                    lanes = max(
                        1, 16 // (_dtype_itemsize(getattr(arr_obj, "dtype", None)) or 4)
                    )
                    if explicit_vec_widths[ln] > lanes:
                        unr_prod *= math.ceil(explicit_vec_widths[ln] / lanes)

            n_reads = len(
                {
                    s.aggregate.name
                    for s in expr_subs
                    if isinstance(s.aggregate, VAR_TYPES)
                    and s.aggregate.name in arrays
                }
            )
            n_red = len(red_nodes) + (1 if loop_carried else 0)
            v_extra = 1 if has_vec else 0
            body_v128 = (
                (n_red * unr_prod) + n_reads + v_extra
                if n_red > 0
                else (
                    unr_prod + n_reads + v_extra
                    if unr_prod > 1
                    else max(2, n_reads + v_extra)
                )
            )
            sub_max_body_v128 = max(sub_max_body_v128, body_v128)

            red_checks = [(tuple(rn.inames), rn.expr) for rn in red_nodes]
            if loop_carried:
                red_checks.append((loop_carried, insn.expression))
            for r_inames, r_expr in red_checks:
                known_trips = [
                    iname_extents[ln] for ln in r_inames if ln in iname_extents
                ]
                if len(known_trips) == len(r_inames) and math.prod(known_trips) < 4:
                    continue
                r_subs = _collect_subscripts(r_expr)
                vec_r = [ln for ln in r_inames if ln in vec_inames]
                is_dot = _expr_is_dot_or_mac(r_expr)
                if vec_r:
                    strided = [
                        d
                        for vname in vec_r
                        for snode in r_subs
                        if (res := _check_unit_stride_along(snode, arrays, vname))[0]
                        and not res[1]
                        and (d := res[2])
                    ]
                    if strided:
                        unvec_red_count += 1
                        unvec_red_high = True
                        if len(unvec_red_details) < 4:
                            unvec_red_details.append(
                                f"reduction over {', '.join(r_inames)} has "
                                f"non-contiguous access: {strided[0]}"
                            )
                else:
                    outer_vec = [ln for ln in insn.within_inames if ln in vec_inames]
                    outer_clean = any(
                        any(
                            _check_unit_stride_along(s, arrays, ov)[0]
                            for s in (*r_subs, *assignee_subs)
                        )
                        and all(
                            _check_unit_stride_along(s, arrays, ov)[1]
                            for s in (*r_subs, *assignee_subs)
                        )
                        for ov in outer_vec
                    )
                    if not outer_clean:
                        unvec_red_count += 1
                        if is_dot or bool(outer_vec):
                            unvec_red_high = True
                        if len(unvec_red_details) < 4:
                            kind_r = "dot/MAC" if is_dot else "scalar"
                            unvec_red_details.append(
                                f"{kind_r} reduction over ({', '.join(r_inames)}) "
                                f"in {insn.id} lacks .vectorize()/.simd()"
                            )

            if has_vec and eff_exactness == "exact":
                for fn_name in _collect_transcendental_calls(insn.expression):
                    scalar_trans_count += 1
                    if fn_name not in scalar_trans_ops:
                        scalar_trans_ops.append(fn_name)

        sub_v128 = sub_private_v128 + sub_max_body_v128
        if sub_v128 > est_v128:
            est_v128, v128_private_peak, v128_body_peak = (
                sub_v128,
                sub_private_v128,
                sub_max_body_v128,
            )

    total_bytes = sum(seen_arg_footprints.values()) + sum(
        nb for _, nb in temp_footprints
    )
    est_mem_mb = total_bytes / (1024.0 * 1024.0) if resolved_any_array else None
    diags: list[PerfDiagnostic] = []

    if unvec_red_count > 0:
        diags.append(
            PerfDiagnostic(
                "UNVECTORIZED_INNER_REDUCTION",
                "high" if unvec_red_high else "medium",
                f"{unvec_red_count} inner reduction/dot loop(s) not vectorized "
                "with contiguous SIMD128 access",
                f"{'; '.join(unvec_red_details[:3])}. Unvectorized inner reductions "
                "fail to lower to Wasm v128 dot/FMA lanes and can run 3x+ slower.",
                "Vectorize the contiguous innermost reduction axis with "
                ".vectorize(loop, 4) or .simd(loop) (or pack/transpose weights so "
                "the reduction axis is unit-stride).",
            )
        )
    v128_limit = profile.v128_regs or 16
    if est_v128 > v128_limit:
        diags.append(
            PerfDiagnostic(
                "V128_REGISTER_SPILL",
                "high",
                f"Estimated {est_v128} live v128 registers exceeds "
                f"{v128_limit}-register Wasm/V8 xmm file",
                f"Estimated {est_v128} live v128 vectors "
                f"(private_scratch={v128_private_peak}, "
                f"unroll/tile_body={v128_body_peak}) exceeds the {v128_limit} "
                "architectural xmm/v128 registers on V8 x86-64, causing stack spills.",
                f"Reduce unroll factor (e.g. <= 4 rows), shrink private accumulator "
                f"scratch arrays, or narrow inner tile widths so live v128 <= "
                f"{v128_limit}.",
            )
        )
    if est_mem_mb is not None and est_mem_mb > mem_budget_mb:
        top = sorted(
            [*seen_arg_footprints.items(), *temp_footprints],
            key=lambda kv: kv[1],
            reverse=True,
        )[:4]
        breakdown = ", ".join(
            f"{name}={nb / (1024.0 * 1024.0):.1f} MB" for name, nb in top
        )
        diags.append(
            PerfDiagnostic(
                "WASM_LINEAR_MEM_EXCEEDED",
                "high",
                f"Estimated Wasm linear memory ({est_mem_mb:.1f} MB) exceeds "
                f"{mem_budget_mb:.1f} MB budget",
                f"Static argument + scratch working set is {est_mem_mb:.2f} MB "
                f"({breakdown}), exceeding the {mem_budget_mb:.1f} MB isolate "
                f"limit on {profile.name}.",
                "Tile or stream large tensors in smaller slabs, quantize weights "
                f"(e.g. int8/fp16), or shrink scratch buffers to fit within "
                f"{mem_budget_mb:.0f} MB.",
            )
        )
    if scalar_trans_count > 0:
        ops_s = ", ".join(scalar_trans_ops)
        diags.append(
            PerfDiagnostic(
                "SCALAR_TRANSCENDENTAL_IN_HOT_LOOP",
                "medium",
                f"Scalar transcendental ({ops_s}) under exactness='exact' inside "
                "a vectorized inner loop",
                f"Found {ops_s} in a vectorized loop under strict IEEE 'exact' mode, "
                "preventing branchless f32x4 minimax SIMD lowering.",
                "Use exactness='approx' (e.g. Real/float32 or fast-math lowering) "
                "to enable vectorizable branchless minimax f32x4 transcendentals.",
            )
        )

    return est_v128, est_mem_mb, vec_loops, unvec_red_count, scalar_trans_count, diags


def _analyze_barriers(
    sub: Any, *, wg_size: int | None, iname_extents: Mapping[str, int]
) -> tuple[int, int, int | None]:
    """Return ``(barrier_count, barriers_in_loop, max_enclosing_loop_trip)``."""
    import loopy as lp
    from loopy.kernel.data import GroupInameTag, LocalInameTag, UnrollTag

    def _is_seq(name: str) -> bool:
        iname = sub.inames.get(name)
        return iname is None or not any(
            isinstance(t, GroupInameTag | LocalInameTag | UnrollTag) for t in iname.tags
        )

    barrier_count = barriers_in_loop = 0
    max_loop_trip: int | None = None

    def _record_barrier(enclosing: Iterable[str]) -> None:
        nonlocal barrier_count, barriers_in_loop, max_loop_trip
        barrier_count += 1
        seq_loops = [ln for ln in enclosing if _is_seq(ln)]
        if seq_loops:
            barriers_in_loop += 1
            trips = [iname_extents[ln] for ln in seq_loops if ln in iname_extents]
            if trips:
                p = math.prod(trips)
                max_loop_trip = p if max_loop_trip is None else max(max_loop_trip, p)

    linearization = getattr(sub, "linearization", None)
    if linearization is not None:
        loop_stack: list[str] = []
        for item in linearization:
            cls = type(item).__name__
            if cls == "EnterLoop":
                loop_stack.append(item.iname)
            elif cls == "LeaveLoop" and loop_stack:
                loop_stack.pop()
            elif cls == "Barrier":
                _record_barrier(loop_stack)
        return barrier_count, barriers_in_loop, max_loop_trip

    for insn in sub.instructions:
        if isinstance(insn, lp.BarrierInstruction):
            _record_barrier(insn.within_inames)

    local_vars = {
        n
        for n, tv in sub.temporary_variables.items()
        if getattr(tv, "address_space", None) == lp.AddressSpace.LOCAL
    }
    if local_vars and (wg_size is None or wg_size > 1):
        insn_by_id = {insn.id: insn for insn in sub.instructions}
        synced: set[str] = set()
        for insn in sub.instructions:
            if isinstance(insn, lp.BarrierInstruction):
                continue
            r_loc = set(insn.read_dependency_names()) & local_vars
            w_loc = set(insn.write_dependency_names()) & local_vars
            if not (r_loc or w_loc):
                continue
            for dep_id in getattr(insn, "depends_on", frozenset()) or frozenset():
                src = insn_by_id.get(dep_id)
                if src is None or src.id == insn.id:
                    continue
                src_w = set(src.write_dependency_names()) & local_vars
                src_r = set(src.read_dependency_names()) & local_vars
                if (src_w & (r_loc | w_loc)) or (src_r & w_loc):
                    if insn.id not in synced:
                        synced.add(insn.id)
                        _record_barrier(insn.within_inames & src.within_inames)
                    break

    return barrier_count, barriers_in_loop, max_loop_trip


# }}}


# {{{ Core TranslationUnit analysis


def _iter_subkernels(t_unit: Any) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    callables = list(getattr(t_unit, "callables_table", {}).values())
    if (
        not callables
        and (entry := getattr(t_unit, "default_entrypoint", None)) is not None
    ):
        callables = [entry]
    for item in callables:
        sub = getattr(item, "subkernel", item)
        if hasattr(sub, "instructions") and id(sub) not in seen:
            seen.add(id(sub))
            out.append(sub)
    return out


def _resolve_wg_size(
    t_unit: Any,
    sub: Any,
    *,
    target: str,
    device: DeviceProfile,
    hints: Mapping[str, int],
    iname_extents: Mapping[str, int],
) -> int | None:
    from loopy.kernel.data import LocalInameTag

    local_by_axis: dict[int, list[str]] = {}
    for name, iname in sub.inames.items():
        for tag in iname.tags:
            if isinstance(tag, LocalInameTag):
                local_by_axis.setdefault(tag.axis, []).append(name)
    if not local_by_axis:
        return 1 if (device.kind == "gpu" and get_target_caps(target).is_gpu) else None

    try:
        _g, local_dims = sub.get_grid_size_upper_bounds_as_exprs(t_unit.callables_table)
    except Exception:  # noqa: BLE001
        local_dims = ()
    if local_dims:
        vals = [_eval_int_expr(d, hints) for d in local_dims]
        if all(v is not None and v > 0 for v in vals):
            return math.prod(v for v in vals if v is not None)

    total = 1
    for _axis, names in sorted(local_by_axis.items()):
        exts = [iname_extents.get(n) for n in names]
        if any(e is None for e in exts):
            return None
        axis_ext = max(e for e in exts if e is not None)
        if axis_ext <= 0:
            return None
        total *= axis_ext
    return total


def analyze_tunit(
    t_unit: Any,
    *,
    kernel_name: str | None = None,
    target: str = "opencl",
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    barrier_count_override: int | None = None,
    exactness: str | None = None,
    max_memory_mb: float | None = None,
) -> CostModelReport:
    """Statically analyze a Loopy ``TranslationUnit`` into a CostModelReport."""
    import loopy as lp
    from loopy.kernel.data import (
        GroupInameTag,
        IlpBaseTag,
        LocalInameTag,
        UnrollTag,
        VectorizeTag,
    )

    profile = resolve_device_profile(device, target=target)
    hints = {str(k): int(v) for k, v in (shape_hints or {}).items()}
    subs = _iter_subkernels(t_unit)
    entry = getattr(t_unit, "default_entrypoint", subs[0] if subs else None)
    resolved_name = kernel_name or getattr(entry, "name", "kernel")

    if not subs:
        return CostModelReport(
            kernel_name=resolved_name,
            target=target,
            device=profile,
            wg_size=None,
            local_mem_bytes=0,
            private_mem_bytes=0,
            estimated_registers_per_item=0,
            estimated_wgs_per_sm=None,
            estimated_occupancy_pct=None,
            barrier_count=0,
            coalesced_global_reads=0,
            strided_global_reads=0,
            coalesced_global_writes=0,
            strided_global_writes=0,
            estimated_flops_per_wg=None,
            estimated_global_bytes_per_wg=None,
            arithmetic_intensity=None,
            score=0.0,
            warnings=(),
        )

    local_mem_bytes = private_mem_bytes = est_regs = barrier_count = (
        barriers_in_loop
    ) = 0
    coal_reads = strided_reads = coal_writes = strided_writes = 0
    any_sym_wg = False
    wg_sizes: list[int] = []
    max_barrier_trip: int | None = None
    strided_details: list[str] = []
    flops_total: float | None = 0.0
    bytes_total: float | None = 0.0

    for sub in subs:
        iname_extents = _extract_iname_extents(sub, hints)
        sub_wg = _resolve_wg_size(
            t_unit,
            sub,
            target=target,
            device=profile,
            hints=hints,
            iname_extents=iname_extents,
        )
        if sub_wg is not None:
            wg_sizes.append(sub_wg)
        elif profile.kind == "gpu" and get_target_caps(target).is_gpu:
            any_sym_wg = True

        sub_regs = 8
        global_arrays: dict[str, Any] = {}
        arg_dtypes: dict[str, Any] = {}
        for arg in sub.args:
            arg_dtypes[arg.name] = getattr(arg, "dtype", None)
            if isinstance(arg, lp.ArrayArg):
                sub_regs += 2
                if arg.address_space == lp.AddressSpace.GLOBAL:
                    global_arrays[arg.name] = arg
            else:
                sub_regs += max(
                    1,
                    math.ceil((_dtype_itemsize(getattr(arg, "dtype", None)) or 4) / 4),
                )

        for tv_name, tv in sub.temporary_variables.items():
            arg_dtypes[tv_name] = getattr(tv, "dtype", None)
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.GLOBAL:
                global_arrays[tv_name] = tv
            n_elems = _eval_shape_elems(getattr(tv, "shape", ()), hints, lp.auto)
            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if n_elems is None or itemsize is None:
                continue
            nbytes = n_elems * itemsize
            regs_per_elem = max(1, math.ceil(itemsize / 4))
            if addr == lp.AddressSpace.LOCAL:
                local_mem_bytes += nbytes
            elif addr == lp.AddressSpace.PRIVATE:
                private_mem_bytes += nbytes
                sub_regs += n_elems * regs_per_elem
            elif addr is lp.auto:
                sub_regs += min(n_elems, 32) * regs_per_elem

        unr_ilp_inames: dict[str, int] = {}
        seq_inames: set[str] = set()
        l0_inames: set[str] = set()
        g_inames: set[str] = set()
        for name, iname in sub.inames.items():
            tags = iname.tags
            if any(isinstance(t, LocalInameTag) and t.axis == 0 for t in tags):
                l0_inames.add(name)
            if any(isinstance(t, GroupInameTag) for t in tags):
                g_inames.add(name)
            if any(isinstance(t, UnrollTag | IlpBaseTag | VectorizeTag) for t in tags):
                unr_ilp_inames[name] = max(1, iname_extents.get(name, 2))
            elif not any(isinstance(t, GroupInameTag | LocalInameTag) for t in tags):
                seq_inames.add(name)
        sub_regs += len(seq_inames)

        b_cnt, b_in_loop, b_trip = _analyze_barriers(
            sub, wg_size=sub_wg, iname_extents=iname_extents
        )
        barrier_count += b_cnt
        barriers_in_loop += b_in_loop
        if b_trip is not None:
            max_barrier_trip = (
                b_trip if max_barrier_trip is None else max(max_barrier_trip, b_trip)
            )

        n_assign = 0
        for insn in sub.instructions:
            if not isinstance(insn, lp.Assignment):
                continue
            n_assign += 1
            unr_factor = 1
            for ln in insn.within_inames:
                if ln in unr_ilp_inames:
                    unr_factor = min(32, unr_factor * unr_ilp_inames[ln])
            n_red = len(_collect_reduction_nodes(insn.expression))
            if not n_red and unr_factor > 1:
                sub_regs += min(16, unr_factor)

            read_subs = _collect_subscripts(insn.expression)
            for pred in getattr(insn, "predicates", ()):
                read_subs.extend(_collect_subscripts(pred))
            write_subs = _collect_subscripts(insn.assignee)

            for subs_list, is_read in ((read_subs, True), (write_subs, False)):
                for snode in subs_list:
                    cls_res, detail = _classify_global_subscript(
                        snode, global_arrays, l0_inames
                    )
                    if cls_res == "coalesced":
                        if is_read:
                            coal_reads += 1
                        else:
                            coal_writes += 1
                    elif cls_res == "strided":
                        if is_read:
                            strided_reads += 1
                        else:
                            strided_writes += 1
                        if detail and len(strided_details) < 6:
                            strided_details.append(
                                f"{'read' if is_read else 'write'} {detail}"
                            )

            wg_inames = [ln for ln in insn.within_inames if ln not in g_inames]
            if flops_total is not None:
                exts = [iname_extents.get(ln) for ln in wg_inames]
                if any(e is None for e in exts):
                    flops_total = None
                elif _dtype_is_inexact(
                    arg_dtypes.get(getattr(insn, "assignee_name", ""))
                ):
                    expr_f = _count_expr_flops(insn.expression, iname_extents)
                    flops_total = (
                        None
                        if expr_f is None
                        else flops_total
                        + float(math.prod(e for e in exts if e is not None)) * expr_f
                    )

            if bytes_total is not None:
                for snode in (*read_subs, *write_subs):
                    agg = getattr(snode.aggregate, "name", None)
                    if agg not in global_arrays:
                        continue
                    itemsize = _dtype_itemsize(arg_dtypes.get(agg)) or 8
                    idx_vars = _expr_vars(snode.index)
                    active_in = [ln for ln in wg_inames if ln in idx_vars]
                    red_in = [
                        v
                        for v in idx_vars
                        if v in sub.inames and v not in g_inames and v not in active_in
                    ]
                    a_exts = [iname_extents.get(ln) for ln in (*active_in, *red_in)]
                    if any(e is None for e in a_exts):
                        bytes_total = None
                        break
                    bytes_total += float(
                        math.prod(e for e in a_exts if e is not None) * itemsize
                    )

        sub_regs += _tile_registers(sub, arg_dtypes, global_arrays, unr_ilp_inames)
        est_regs = max(est_regs, sub_regs + min(16, max(0, n_assign - 4)))

    if barrier_count_override is not None and barrier_count_override > barrier_count:
        barrier_count = int(barrier_count_override)
    wg_size = None if (any_sym_wg or not wg_sizes) else max(wg_sizes)

    est_wgs_per_sm: int | None = None
    est_occ_pct: float | None = None
    warp_tail_waste_pct: float | None = None
    limit_local: int | None = None
    limit_non_local: int | None = None

    if profile.kind == "gpu":
        limit_local = (
            0
            if local_mem_bytes > profile.local_mem_bytes
            else (
                profile.local_mem_bytes // local_mem_bytes
                if local_mem_bytes > 0
                else profile.max_wgs_per_sm
            )
        )
        if wg_size is not None and wg_size > 0:
            eff_threads = math.ceil(wg_size / profile.warp_size) * profile.warp_size
            warp_tail_waste_pct = 100.0 * (1.0 - wg_size / eff_threads)
            if wg_size > profile.max_wg_size:
                est_wgs_per_sm, est_occ_pct, limit_non_local = 0, 0.0, 0
            else:
                regs_per_wg = eff_threads * min(
                    est_regs, profile.max_registers_per_item
                )
                limit_regs = (
                    profile.registers_per_sm // regs_per_wg
                    if (profile.registers_per_sm > 0 and regs_per_wg > 0)
                    else profile.max_wgs_per_sm
                )
                limit_non_local = min(
                    profile.max_threads_per_sm // eff_threads,
                    profile.max_wgs_per_sm,
                    limit_regs,
                )
                est_wgs_per_sm = min(limit_non_local, limit_local)
                est_occ_pct = min(
                    100.0, 100.0 * est_wgs_per_sm * wg_size / profile.max_threads_per_sm
                )

    ai = (
        flops_total / bytes_total
        if (flops_total is not None and bytes_total is not None and bytes_total > 0.0)
        else None
    )
    diags: list[PerfDiagnostic] = []

    if profile.kind == "gpu":
        if local_mem_bytes > 0 and limit_local is not None:
            exceeds = local_mem_bytes > profile.local_mem_bytes
            caps_res = (
                limit_local <= 2
                and (limit_non_local is None or limit_local < limit_non_local)
                and (est_occ_pct is None or est_occ_pct < 25.0 or limit_local <= 1)
            )
            caps_occ = (
                est_occ_pct is not None
                and est_occ_pct < 25.0
                and limit_non_local is not None
                and limit_local < limit_non_local
            )
            if exceeds or caps_res or caps_occ:
                sev = (
                    "high"
                    if (
                        exceeds
                        or limit_local <= 1
                        or (est_occ_pct is not None and est_occ_pct < 25.0)
                    )
                    else "medium"
                )
                occ_desc = (
                    f"{est_occ_pct:.1f}% occupancy"
                    if est_occ_pct is not None
                    else "low occupancy"
                )
                diags.append(
                    PerfDiagnostic(
                        "LOW_OCCUPANCY_LOCAL_MEM",
                        sev,
                        f"__local memory ({local_mem_bytes} B) limits residency "
                        f"to {limit_local} WG/SM ({occ_desc})",
                        f"Device {profile.name} provides {profile.local_mem_bytes} B "
                        f"local memory/SM; {local_mem_bytes} B/WG allows at most "
                        f"{limit_local} resident work-group(s)/SM.",
                        "Shrink per-work-group __local tiles, reuse scratch buffers "
                        "across stages, or split the contraction into smaller passes.",
                    )
                )

        if wg_size is not None and wg_size < profile.warp_size:
            idle_pct = 100.0 * (1.0 - wg_size / profile.warp_size)
            diags.append(
                PerfDiagnostic(
                    "SMALL_WORK_GROUP",
                    "high",
                    f"Work-group size {wg_size} underfills a "
                    f"{profile.warp_size}-lane warp/wavefront",
                    f"Only {wg_size}/{profile.warp_size} SIMD lanes are active "
                    f"({idle_pct:.1f}% lanes idle per issued warp).",
                    f"Map a loop of extent >= {profile.warp_size} onto l.0 "
                    f"(e.g. split(..., {max(64, profile.warp_size)}) + on_items(...)) "
                    "or pack a second dimension onto l.1.",
                )
            )
        elif (
            wg_size is not None
            and wg_size > profile.warp_size
            and warp_tail_waste_pct is not None
            and warp_tail_waste_pct >= 10.0
        ):
            warps_issued = math.ceil(wg_size / profile.warp_size)
            issued_lanes = warps_issued * profile.warp_size
            wasted_lanes = issued_lanes - wg_size
            lower_mult = max(
                profile.warp_size, (wg_size // profile.warp_size) * profile.warp_size
            )
            diags.append(
                PerfDiagnostic(
                    "WARP_TAIL_WASTE",
                    "high" if warp_tail_waste_pct >= 25.0 else "medium",
                    f"Work-group size {wg_size} wastes {warp_tail_waste_pct:.1f}% "
                    f"warp lanes ({wasted_lanes}/{issued_lanes} idle across "
                    f"{warps_issued} warps)",
                    f"On {profile.name} (warp_size={profile.warp_size}), WG={wg_size} "
                    f"occupies {warps_issued} warp(s) ({issued_lanes} lanes) leaving "
                    f"{wasted_lanes} lanes ({warp_tail_waste_pct:.1f}%) masked off.",
                    f"Choose a work-group size that is a multiple of "
                    f"{profile.warp_size} (e.g. {lower_mult} or {issued_lanes}) via "
                    "split/coarsening or multi-box work-group packing.",
                )
            )

        if strided_reads > 0 or strided_writes > 0:
            examples = "; ".join(strided_details[:3])
            ex_s = f": {examples}." if examples else "."
            diags.append(
                PerfDiagnostic(
                    "UNCOALESCED_GLOBAL_ACCESS",
                    "high",
                    f"Uncoalesced global access ({strided_reads} strided reads, "
                    f"{strided_writes} strided writes on l.0)",
                    f"Detected {strided_reads} strided global read(s) and "
                    f"{strided_writes} strided global write(s){ex_s}",
                    "Map l.0 to the innermost (unit-stride) array dimension, "
                    "transpose layout, or stage a coalesced tile through __local.",
                )
            )

    if profile.kind != "wasm" and (
        private_mem_bytes > profile.private_spill_threshold_bytes
        or est_regs > profile.register_spill_threshold
    ):
        spills = (
            private_mem_bytes > profile.private_spill_threshold_bytes
            or est_regs > profile.max_registers_per_item
        )
        diags.append(
            PerfDiagnostic(
                "REGISTER_SPILL_RISK",
                "high" if profile.kind == "gpu" and spills else "medium",
                f"A thread needs about {est_regs} registers of 32 bits (an estimate) "
                f"and {private_mem_bytes} B of __private arrays",
                f"A thread has {profile.max_registers_per_item} registers. What does "
                "not fit, or is over "
                f"{profile.private_spill_threshold_bytes} B of __private, goes to "
                "memory."
                if spills
                else f"It fits in the {profile.max_registers_per_item} registers of a "
                f"thread. Over {profile.register_spill_threshold}, fewer threads run "
                "at once.",
                "Flatten per-item scratch arrays into work-group/global parallelism "
                "or move shared scratch into a tiled __local buffer; take a smaller "
                "register tile.",
            )
        )

    dyn_priv_hits = (
        _find_dynamic_private_array_indices(subs, hints=hints)
        if profile.kind != "wasm"
        else ()
    )
    for arr_name, elem_count, arr_bytes, dyn_loops in dyn_priv_hits:
        loops_str = ", ".join(dyn_loops)
        diags.append(
            PerfDiagnostic(
                "DYNAMIC_PRIVATE_ARRAY_INDEX",
                "high",
                f"Private/register array '{arr_name}' ({elem_count} elems, "
                f"{arr_bytes} B) indexed dynamically by non-unrolled: {loops_str}",
                f"Subscripting __private array '{arr_name}' with runtime loop "
                f"variable(s) ({loops_str}) prevents register promotion and forces "
                "local-stack spills on every access.",
                f"Unroll the indexing loop(s) ({loops_str}) via .unroll(...) or "
                ".tag({loop: 'unr'}) so every subscript is a compile-time constant.",
            )
        )

    est_v128_regs: int | None = None
    est_memory_mb: float | None = None
    vec_loops = unvec_reductions = scalar_transcendentals = 0
    if profile.kind == "wasm":
        (
            est_v128_regs,
            est_memory_mb,
            vec_loops,
            unvec_reductions,
            scalar_transcendentals,
            wasm_diags,
        ) = _analyze_wasm_subkernels(
            t_unit,
            subs,
            profile=profile,
            hints=hints,
            exactness=exactness,
            max_memory_mb=max_memory_mb,
        )
        diags.extend(wasm_diags)

    if (
        barriers_in_loop >= 2
        or (
            barriers_in_loop >= 1
            and max_barrier_trip is not None
            and max_barrier_trip >= 8
        )
        or barrier_count >= 12
    ):
        trip_s = (
            f" (enclosing trip count ~{max_barrier_trip})."
            if max_barrier_trip is not None
            else "."
        )
        diags.append(
            PerfDiagnostic(
                "EXCESSIVE_BARRIERS",
                "high" if (barriers_in_loop >= 4 or barrier_count >= 24) else "medium",
                f"High barrier overhead ({barrier_count} total, "
                f"{barriers_in_loop} inside sequential loops)",
                f"Found {barrier_count} work-group barrier(s) with "
                f"{barriers_in_loop} inside sequential loop nest(s){trip_s}",
                "Fuse consecutive local-memory stages, increase work per barrier via "
                "tiling/coarsening, or avoid unnecessary __local synchronization.",
            )
        )

    score = _compute_score(
        profile=profile,
        wg_size=wg_size,
        est_occ_pct=est_occ_pct,
        local_mem_bytes=local_mem_bytes,
        private_mem_bytes=private_mem_bytes,
        est_regs=est_regs,
        coal_reads=coal_reads,
        strided_reads=strided_reads,
        coal_writes=coal_writes,
        strided_writes=strided_writes,
        barrier_count=barrier_count,
        barriers_in_loop=barriers_in_loop,
        arithmetic_intensity=ai,
        est_v128_regs=est_v128_regs,
        est_memory_mb=est_memory_mb,
        max_memory_mb=max_memory_mb,
        vec_loops=vec_loops,
        unvec_reductions=unvec_reductions,
        scalar_transcendentals=scalar_transcendentals,
    )
    if dyn_priv_hits:
        score = round(score * (0.55 ** len(dyn_priv_hits)), 2)

    return CostModelReport(
        kernel_name=resolved_name,
        target=target,
        device=profile,
        wg_size=wg_size,
        local_mem_bytes=local_mem_bytes,
        private_mem_bytes=private_mem_bytes,
        estimated_registers_per_item=est_regs,
        estimated_wgs_per_sm=est_wgs_per_sm,
        estimated_occupancy_pct=est_occ_pct,
        barrier_count=barrier_count,
        coalesced_global_reads=coal_reads,
        strided_global_reads=strided_reads,
        coalesced_global_writes=coal_writes,
        strided_global_writes=strided_writes,
        estimated_flops_per_wg=flops_total,
        estimated_global_bytes_per_wg=bytes_total,
        arithmetic_intensity=ai,
        score=score,
        warnings=tuple(diags),
        buildable=True,
        error=None,
        estimated_v128_regs=est_v128_regs,
        estimated_memory_mb=est_memory_mb,
        vectorized_loops=vec_loops,
        unvectorized_reductions=unvec_reductions,
        warp_tail_waste_pct=warp_tail_waste_pct,
    )


def _find_dynamic_private_array_indices(
    subs: Iterable[Any], *, hints: Mapping[str, int] | None = None
) -> tuple[tuple[str, int, int, tuple[str, ...]], ...]:
    """Detect ``__private`` arrays (size > 2) indexed by non-unrolled loop inames."""
    import loopy as lp
    from loopy.kernel.data import UnrollTag
    from loopy.symbolic import get_dependencies

    from loopty.ir.expr import VAR_TYPES

    hits: dict[str, tuple[int, int, set[str]]] = {}
    hmap = dict(hints or {})
    for sub in subs:
        priv_arrays: dict[str, tuple[int, int]] = {}
        for name, tv in sub.temporary_variables.items():
            if tv.address_space != lp.AddressSpace.PRIVATE or not getattr(
                tv, "shape", ()
            ):
                continue
            elem_count = 1
            for ax in tv.shape:
                val = _eval_int_expr(ax, hmap)
                elem_count = (
                    elem_count * val
                    if (val is not None and val > 0)
                    else max(elem_count, 2)
                )
            if elem_count > 2:
                itemsize = _dtype_itemsize(getattr(tv, "dtype", None)) or 4
                priv_arrays[name] = (elem_count, elem_count * itemsize)
        if not priv_arrays:
            continue

        all_inames = set(sub.all_inames())
        const_inames: set[str] = set()
        for iname in all_inames:
            if sub.iname_tags_of_type(iname, UnrollTag):
                const_inames.add(iname)
                continue
            try:
                if sub.get_constant_iname_length(iname) == 1:
                    const_inames.add(iname)
            except Exception:  # noqa: BLE001
                pass

        for insn in sub.instructions:
            for root in (
                *getattr(insn, "assignees", ()),
                getattr(insn, "expression", None),
            ):
                for node in _collect_subscripts(root):
                    if (
                        not isinstance(node.aggregate, VAR_TYPES)
                        or node.aggregate.name not in priv_arrays
                    ):
                        continue
                    idx_deps = {
                        d
                        for d in get_dependencies(node.index)
                        if d in all_inames and d not in const_inames
                    }
                    if idx_deps:
                        aname = node.aggregate.name
                        ec, nb = priv_arrays[aname]
                        hits.setdefault(aname, (ec, nb, set()))[2].update(idx_deps)

    return tuple(
        (n, ec, nb, tuple(sorted(ls))) for n, (ec, nb, ls) in sorted(hits.items())
    )


def _compute_score(
    *,
    profile: DeviceProfile,
    wg_size: int | None,
    est_occ_pct: float | None,
    local_mem_bytes: int,
    private_mem_bytes: int,
    est_regs: int,
    coal_reads: int,
    strided_reads: int,
    coal_writes: int,
    strided_writes: int,
    barrier_count: int,
    barriers_in_loop: int,
    arithmetic_intensity: float | None,
    est_v128_regs: int | None = None,
    est_memory_mb: float | None = None,
    max_memory_mb: float | None = None,
    vec_loops: int = 0,
    unvec_reductions: int = 0,
    scalar_transcendentals: int = 0,
) -> float:
    roof_bonus = (
        1.0 + 0.5 * math.log1p(arithmetic_intensity)
        if (arithmetic_intensity is not None and arithmetic_intensity > 0.0)
        else 1.0
    )
    if profile.kind == "wasm":
        vec_bonus = (1.45 if profile.relaxed_simd else 1.25) if vec_loops > 0 else 1.0
        v128_limit = profile.v128_regs or 16
        v128_f = (
            1.0 / (1.0 + 0.5 * (est_v128_regs - v128_limit))
            if (est_v128_regs is not None and est_v128_regs > v128_limit)
            else 1.0
        )
        budget_mb = (
            max_memory_mb
            if max_memory_mb is not None
            else (profile.default_memory_budget_mb or 128.0)
        )
        mem_f = (
            0.1 if (est_memory_mb is not None and est_memory_mb > budget_mb) else 1.0
        )
        return float(
            100.0
            * vec_bonus
            / (1.0 + 2.0 * unvec_reductions)
            * v128_f
            * mem_f
            / (1.0 + 0.4 * scalar_transcendentals)
            * roof_bonus
        )

    total_strided = strided_reads + strided_writes
    total_global = coal_reads + coal_writes + total_strided
    coal_f = (
        1.0 / (1.0 + 4.0 * total_strided / total_global) if total_global > 0 else 1.0
    )

    reg_f = 1.0
    if private_mem_bytes > profile.private_spill_threshold_bytes:
        reg_f /= 1.0 + 1.5 * private_mem_bytes / max(
            1, profile.private_spill_threshold_bytes
        )
    if est_regs > profile.register_spill_threshold:
        reg_f /= 1.0 + (est_regs - profile.register_spill_threshold) / 64.0
    barrier_f = 1.0 / (1.0 + 0.02 * barrier_count + 0.12 * barriers_in_loop)

    occ_f = 1.0
    if profile.kind == "gpu":
        if est_occ_pct is not None:
            occ_f = (
                0.01
                if est_occ_pct <= 0.0
                else (0.05 + 0.95 * ((est_occ_pct / 100.0) ** 0.6))
            )
            if wg_size is not None and wg_size < profile.warp_size:
                occ_f *= max(1, wg_size) / profile.warp_size
        else:
            occ_f = 0.5
        if local_mem_bytes > profile.local_mem_bytes:
            occ_f *= 0.05
    return float(100.0 * occ_f * coal_f * reg_f * barrier_f * roof_bonus)


# }}}


# {{{ Public API: analyze_schedule, rank_schedules, assert_perf_budget


def _unbuildable_report(
    *, kernel_name: str, target: str, device: DeviceProfile, reason: str
) -> CostModelReport:
    warn = PerfDiagnostic(
        "UNBUILDABLE_SCHEDULE",
        "high",
        f"Schedule is not buildable: {reason}",
        reason,
        "Adjust the schedule or target constraints so it builds.",
    )
    is_gpu = device.kind == "gpu"
    return CostModelReport(
        kernel_name,
        target,
        device,
        None,
        0,
        0,
        0,
        0 if is_gpu else None,
        0.0 if is_gpu else None,
        0,
        0,
        0,
        0,
        0,
        None,
        None,
        None,
        float("-inf"),
        (warn,),
        buildable=False,
        error=reason,
    )


def _aggregate_phase_reports(
    kernel_name: str, target: str, device: DeviceProfile, reports: list[CostModelReport]
) -> CostModelReport:
    if not reports:
        return _unbuildable_report(
            kernel_name=kernel_name,
            target=target,
            device=device,
            reason="empty multi-phase schedule",
        )
    if len(reports) == 1:
        return reports[0]
    if unb := [r for r in reports if not r.buildable]:
        return _unbuildable_report(
            kernel_name=kernel_name,
            target=target,
            device=device,
            reason="; ".join(r.error or "unbuildable phase" for r in unb),
        )

    def _opt(attr: str, fn: Any) -> Any:
        vals = [v for r in reports if (v := getattr(r, attr)) is not None]
        return fn(vals) if vals else None

    all_flops = [
        r.estimated_flops_per_wg
        for r in reports
        if r.estimated_flops_per_wg is not None
    ]
    all_bytes = [
        r.estimated_global_bytes_per_wg
        for r in reports
        if r.estimated_global_bytes_per_wg is not None
    ]
    tot_flops = sum(all_flops) if len(all_flops) == len(reports) else None
    tot_bytes = sum(all_bytes) if len(all_bytes) == len(reports) else None

    seen: set[tuple[str, str]] = set()
    merged_warnings: list[PerfDiagnostic] = []
    for r in reports:
        for w in r.warnings:
            if (key := (w.code, w.summary)) not in seen:
                seen.add(key)
                merged_warnings.append(w)

    return CostModelReport(
        kernel_name=kernel_name,
        target=target,
        device=device,
        wg_size=_opt("wg_size", min),
        local_mem_bytes=max(r.local_mem_bytes for r in reports),
        private_mem_bytes=max(r.private_mem_bytes for r in reports),
        estimated_registers_per_item=max(
            r.estimated_registers_per_item for r in reports
        ),
        estimated_wgs_per_sm=_opt("estimated_wgs_per_sm", min),
        estimated_occupancy_pct=_opt("estimated_occupancy_pct", min),
        barrier_count=sum(r.barrier_count for r in reports),
        coalesced_global_reads=sum(r.coalesced_global_reads for r in reports),
        strided_global_reads=sum(r.strided_global_reads for r in reports),
        coalesced_global_writes=sum(r.coalesced_global_writes for r in reports),
        strided_global_writes=sum(r.strided_global_writes for r in reports),
        estimated_flops_per_wg=tot_flops,
        estimated_global_bytes_per_wg=tot_bytes,
        arithmetic_intensity=(tot_flops / tot_bytes)
        if (tot_flops is not None and tot_bytes is not None and tot_bytes > 0)
        else None,
        score=min(r.score for r in reports),
        warnings=tuple(merged_warnings),
        buildable=True,
        error=None,
        estimated_v128_regs=_opt("estimated_v128_regs", max),
        estimated_memory_mb=_opt("estimated_memory_mb", max),
        vectorized_loops=sum(r.vectorized_loops for r in reports),
        unvectorized_reductions=sum(r.unvectorized_reductions for r in reports),
        warp_tail_waste_pct=_opt("warp_tail_waste_pct", max),
    )


def analyze_schedule(
    schedule_or_compiled: Any,
    *,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    max_memory_mb: float | None = None,
) -> CostModelReport:
    """Statically analyze a Loopty schedule or compiled kernel in < 1 ms."""
    from loopty.backends.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _choose_wg_tile,
    )
    from loopty.backends.fast_math import math_policy_for
    from loopty.pipeline.launches import LaunchPlan, _MultiPhaseCompiled
    from loopty.schedule import Schedule

    if isinstance(schedule_or_compiled, CostModelReport):
        return schedule_or_compiled
    if isinstance(schedule_or_compiled, PolymorphicCompiled):
        raise TypeError(
            "Cannot analyze an unspecialized PolymorphicCompiled directly; "
            "call compiled.specialize(...) first."
        )
    if isinstance(schedule_or_compiled, Compiled):
        return analyze_tunit(
            schedule_or_compiled._kernel,
            kernel_name=schedule_or_compiled._term.name,
            target=schedule_or_compiled._target,
            device=device if device is not None else schedule_or_compiled._device,
            shape_hints=shape_hints,
            exactness=math_policy_for(
                schedule_or_compiled._term, target=schedule_or_compiled._target
            ).exactness,
            max_memory_mb=max_memory_mb,
        )
    if isinstance(schedule_or_compiled, AdaptiveCompiled):
        tile = _choose_wg_tile(
            schedule_or_compiled._device,
            None,
            None,
            prefer_inner=schedule_or_compiled._prefer_inner,
            target_wg=schedule_or_compiled._target_wg,
        )
        return analyze_schedule(
            schedule_or_compiled._get_variant(tile),
            device=device if device is not None else schedule_or_compiled._device,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )
    if isinstance(schedule_or_compiled, _MultiPhaseCompiled):
        dev_in = (
            device
            if device is not None
            else getattr(schedule_or_compiled._phases[0], "_device", None)
        )
        profile = resolve_device_profile(dev_in, target=schedule_or_compiled._target)
        return _aggregate_phase_reports(
            schedule_or_compiled._term.name,
            schedule_or_compiled._target,
            profile,
            [
                analyze_schedule(
                    p,
                    device=profile,
                    shape_hints=shape_hints,
                    max_memory_mb=max_memory_mb,
                )
                for p in schedule_or_compiled._phases
            ],
        )
    if isinstance(schedule_or_compiled, LaunchPlan):
        sched = schedule_or_compiled._checked_schedule()
        return analyze_tunit(
            schedule_or_compiled._unit,
            kernel_name=sched.term.name,
            target=sched.target,
            device=resolve_device_profile(device, target=sched.target),
            shape_hints=shape_hints,
            exactness=math_policy_for(sched).exactness,
            max_memory_mb=max_memory_mb,
        )
    if isinstance(schedule_or_compiled, Schedule):
        if getattr(schedule_or_compiled.source, "is_generic", False):
            raise TypeError(
                "Cannot analyze a generic Schedule with unbound DType/Const "
                "parameters; call schedule.specialize(...) first."
            )
        target = schedule_or_compiled.target
        profile = resolve_device_profile(device, target=target)
        ok, reason = schedule_or_compiled.buildable
        if not ok:
            return _unbuildable_report(
                kernel_name=schedule_or_compiled.term.name,
                target=target,
                device=profile,
                reason=reason or "unbuildable schedule",
            )
        tunit = schedule_or_compiled.kernel
        if target == "opencl":
            from loopty.backends.lower import lower_opencl_vector_axes

            tunit = lower_opencl_vector_axes(tunit)
        return analyze_tunit(
            tunit,
            kernel_name=schedule_or_compiled.term.name,
            target=target,
            device=profile,
            shape_hints=shape_hints,
            exactness=math_policy_for(schedule_or_compiled).exactness,
            max_memory_mb=max_memory_mb,
        )
    if hasattr(schedule_or_compiled, "callables_table") or hasattr(
        schedule_or_compiled, "default_entrypoint"
    ):
        return analyze_tunit(
            schedule_or_compiled,
            target="opencl",
            device=device,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )
    raise TypeError(
        "analyze_schedule expects a Schedule, Compiled, LaunchPlan, or "
        f"TranslationUnit, got {type(schedule_or_compiled).__name__}"
    )


def rank_schedules(
    candidates: Mapping[str, Any] | Iterable[tuple[str, Any]] | Iterable[Any],
    *,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    max_memory_mb: float | None = None,
) -> list[tuple[str, CostModelReport]]:
    """Rank candidate schedules by predicted throughput (highest score first)."""
    if isinstance(candidates, Mapping):
        pairs = [(str(k), v) for k, v in candidates.items()]
    else:
        pairs = [
            (item[0], item[1])
            if (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str))
            else (f"candidate_{idx}", item)
            for idx, item in enumerate(candidates)
        ]

    evaluated: list[tuple[str, CostModelReport]] = []
    for label, cand in pairs:
        try:
            report = analyze_schedule(
                cand,
                device=device,
                shape_hints=shape_hints,
                max_memory_mb=max_memory_mb,
            )
        except Exception as exc:  # noqa: BLE001
            target = getattr(cand, "target", "opencl")
            report = _unbuildable_report(
                kernel_name=getattr(getattr(cand, "term", None), "name", label),
                target=target,
                device=resolve_device_profile(device, target=target),
                reason=f"{type(exc).__name__}: {exc}",
            )
        evaluated.append((label, report))

    evaluated.sort(key=lambda item: (item[1].buildable, item[1].score), reverse=True)
    return evaluated


def assert_perf_budget(
    report_or_sched: CostModelReport | Any,
    *,
    max_local_bytes: int | None = None,
    max_private_bytes: int | None = None,
    min_occupancy_pct: float | None = None,
    max_strided_reads: int | None = None,
    max_strided_writes: int | None = None,
    max_barriers: int | None = None,
    max_v128_regs: int | None = None,
    max_memory_mb: float | None = None,
    allow_warnings: bool = True,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
) -> CostModelReport:
    """Assert that a schedule or :class:`CostModelReport` stays within perf budgets."""
    report = (
        report_or_sched
        if isinstance(report_or_sched, CostModelReport)
        else analyze_schedule(
            report_or_sched,
            device=device,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )
    )
    failures: list[str] = []
    if not report.buildable:
        failures.append(f"schedule is not buildable ({report.error})")
    for val, limit, label, unit in (
        (report.local_mem_bytes, max_local_bytes, "__local memory", " B"),
        (report.private_mem_bytes, max_private_bytes, "__private memory", " B"),
        (report.strided_global_reads, max_strided_reads, "strided global reads", ""),
        (report.strided_global_writes, max_strided_writes, "strided global writes", ""),
        (report.barrier_count, max_barriers, "barrier count", ""),
    ):
        if limit is not None and val > limit:
            failures.append(f"{label} {val}{unit} exceeds budget {limit}{unit}")
    if min_occupancy_pct is not None:
        if report.estimated_occupancy_pct is None:
            failures.append(
                f"estimated occupancy is unknown (required >= {min_occupancy_pct:.1f}%)"
                "; pass shape_hints or a GPU DeviceProfile"
            )
        elif report.estimated_occupancy_pct < min_occupancy_pct:
            failures.append(
                f"estimated occupancy {report.estimated_occupancy_pct:.1f}% is below "
                f"budget {min_occupancy_pct:.1f}% (wg_size={report.wg_size}, "
                f"__local={report.local_mem_bytes} B, "
                f"est_regs={report.estimated_registers_per_item})"
            )
    if max_v128_regs is not None:
        if report.estimated_v128_regs is None:
            failures.append(
                f"estimated v128 registers is unknown (budget <= {max_v128_regs}); "
                "pass a Wasm DeviceProfile (e.g. device='wasm_simd128')"
            )
        elif report.estimated_v128_regs > max_v128_regs:
            failures.append(
                f"estimated v128 registers {report.estimated_v128_regs} "
                f"exceeds budget {max_v128_regs}"
            )
    if max_memory_mb is not None:
        if report.estimated_memory_mb is None:
            failures.append(
                f"estimated linear memory is unknown (budget <= {max_memory_mb:.2f} "
                "MB); pass shape_hints to resolve symbolic array shapes"
            )
        elif report.estimated_memory_mb > max_memory_mb:
            failures.append(
                f"estimated linear memory {report.estimated_memory_mb:.2f} MB "
                f"exceeds budget {max_memory_mb:.2f} MB"
            )
    if not allow_warnings and report.warnings:
        codes = ", ".join(w.code for w in report.warnings)
        failures.append(
            f"unexpected performance warning(s) with allow_warnings=False: {codes}"
        )

    if failures:
        lines = [
            f"Performance budget violated for {report.kernel_name} "
            f"({report.device.name}):",
            *(f"  * {f}" for f in failures),
        ]
        if report.warnings:
            lines.extend(
                ["Static diagnostics:", *(f"  - {w}" for w in report.warnings)]
            )
        raise AssertionError("\n".join(lines))
    return report


# }}}


# {{{ Automatic compile-time PerformanceWarning hook (called by compiled.py)


def emit_perf_warnings_for_kernel(
    t_unit: Any,
    *,
    target: str,
    device: Any = None,
    kernel_name: str | None = None,
    stacklevel: int = 3,
) -> CostModelReport | None:
    """Run fast static analysis once per compiled GPU core and warn on high cliffs."""
    if _perf_warnings_disabled() or not get_target_caps(target).is_gpu:
        return None
    try:
        profile = resolve_device_profile(device, target=target)
        if profile.kind != "gpu":
            return None
        report = analyze_tunit(
            t_unit, kernel_name=kernel_name, target=target, device=profile
        )
    except Exception:  # noqa: BLE001
        return None
    if high := report.high_warnings:
        warnings.warn(
            "\n".join(
                [
                    f"loopty static cost model detected {len(high)} high-severity "
                    f"performance cliff(s) in {report.kernel_name!r} on "
                    f"{profile.name} ({report.summary_line()}):",
                    *(f"  - {w}" for w in high),
                    f"Suppress with {PERF_WARNINGS_ENV}=1 or "
                    'warnings.filterwarnings("ignore", category=PerformanceWarning).',
                ]
            ),
            PerformanceWarning,
            stacklevel=stacklevel,
        )
    return report


# }}}
