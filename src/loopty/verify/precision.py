"""Mixed-precision specifications, transforms, and stage-by-stage observability.

Zero heavy top-level imports (no ``loopy``, ``islpy``, ``pyopencl``, or
``lanky`` at import time), preserving Loopty's lazy import boundary.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from loopty.perf.roofline import HardwareProfile

__all__ = [
    "PRECISION_SPECS",
    "ConditioningReport",
    "FP8ScaledBlock",
    "MixedPrecisionCompiled",
    "MixedPrecisionSchedule",
    "NVFP4Block",
    "PrecisionBudgetError",
    "PrecisionPlan",
    "PrecisionReport",
    "PrecisionSpec",
    "PrecisionTraceReport",
    "PrecisionTracer",
    "StagePrecisionReport",
    "StagePrecisionStats",
    "cast_precision",
    "check_conditioning",
    "check_precision_budget",
    "check_sparse_pack",
    "decode_fp8_e4m3",
    "decode_nvfp4",
    "dot_error_bound",
    "dynamic_range_safe",
    "encode_fp8_e4m3",
    "encode_nvfp4",
    "gamma_n",
    "get_precision_spec",
    "per_box_rescale",
    "per_box_unscale",
    "pipeline_precision_report",
    "quantize_tensor",
    "recommend_precision",
    "schedule_precision_report",
    "select_minimal_precision",
    "trace_precision",
    "transform_pipeline_precision",
    "transform_schedule_precision",
]


# {{{ precision specifications & error budget model


class PrecisionBudgetError(ValueError):
    """Raised when a precision configuration violates the error or range budget."""

    def __init__(
        self,
        message: str,
        *,
        spec: PrecisionSpec | None = None,
        estimated_error: float | None = None,
        eps: float | None = None,
        fact: Any = None,
    ) -> None:
        super().__init__(message)
        self.spec = spec
        self.estimated_error = estimated_error
        self.eps = eps
        self.fact = fact


def _check_pos_finite(val: float, name: str) -> None:
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val}")


def _check_min_n(n: int) -> None:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")


def _fact_meta(fact: Any) -> dict[str, Any]:
    return {
        "fact_id": getattr(fact, "id", None),
        "fact_kind": getattr(fact, "kind", None),
        "fact_status": getattr(getattr(fact, "status", None), "value", None),
    }


@dataclass(frozen=True)
class PrecisionSpec:
    """Numerical characteristics of a floating-point / micro-scaled format."""

    name: str
    storage_fmt: str
    compute_fmt: str
    accum_fmt: str
    storage_bits: int
    bytes_per_elem: float
    exponent_bits: int
    mantissa_bits: int
    unit_roundoff: float
    accum_unit_roundoff: float
    max_val: float
    min_normal: float
    min_subnormal: float
    is_ieee: bool
    is_block_scaled: bool = False
    block_size: int | None = None
    cuda_peak_multiplier: float = 1.0
    opencl_peak_multiplier: float = 1.0
    cpu_peak_multiplier: float = 1.0
    max_finite_exact: Fraction | None = None
    min_normal_exact: Fraction | None = None

    @property
    def bit_width(self) -> int:
        return self.storage_bits

    @property
    def exact_unit_roundoff(self) -> Fraction:
        return Fraction(1, 1 << (self.mantissa_bits + 1))

    @property
    def exact_machine_epsilon(self) -> Fraction:
        return 2 * self.exact_unit_roundoff

    @property
    def exact_max_finite(self) -> Fraction:
        if self.max_finite_exact is not None:
            return self.max_finite_exact
        return Fraction(self.max_val)

    @property
    def exact_min_normal(self) -> Fraction:
        if self.min_normal_exact is not None:
            return self.min_normal_exact
        return Fraction(self.min_normal)

    @property
    def vram_compression_ratio(self) -> float:
        return 8.0 / self.bytes_per_elem

    @property
    def vram_savings_vs_fp64(self) -> float:
        return 1.0 - (self.bytes_per_elem / 8.0)

    @property
    def needs_per_box_scale(self) -> bool:
        return self.is_block_scaled or self.exponent_bits <= 5

    @property
    def normal_dynamic_range_decades(self) -> float:
        return math.log10(self.max_val / self.min_normal)

    def peak_multiplier(self, target: str | HardwareProfile = "cuda") -> float:
        """Estimated compute peak multiplier vs FP64 for ``target``."""
        from loopty.perf.roofline import (
            _PROFILE_ALIASES,
            HARDWARE_PROFILES,
            HardwareProfile,
        )

        if isinstance(target, HardwareProfile):
            if target.kind == "gpu":
                use_tc = target.supports_tensor_core and target.name != "generic_gpu"
                return (
                    self.cuda_peak_multiplier
                    if use_tc
                    else self.opencl_peak_multiplier
                )
            return self.cpu_peak_multiplier
        norm = target.strip().lower()
        if norm == "cuda" or norm.startswith("cuda:"):
            return self.cuda_peak_multiplier
        if norm == "opencl" or norm.startswith("opencl:"):
            return self.opencl_peak_multiplier
        if norm in ("c", "c-source", "cpu", "generic_cpu", "host") or norm.startswith(
            "wasm"
        ):
            return self.cpu_peak_multiplier
        canonical = _PROFILE_ALIASES.get(norm, norm)
        if canonical in HARDWARE_PROFILES:
            return self.peak_multiplier(HARDWARE_PROFILES[canonical])
        raise ValueError(
            f"unknown target {target!r}; expected one of: cuda, opencl, c, cpu, wasm"
        )

    def error_bound(
        self,
        *,
        n: int = 64,
        cond_est: float = 1.0,
        error_model: Literal["worst_case", "rms"] = "worst_case",
    ) -> float:
        """Higham mixed-precision forward error bound (worst_case or rms)."""
        _check_min_n(n)
        _check_pos_finite(cond_est, "cond_est")
        if error_model == "worst_case":
            gamma = _gamma_n(n, self.accum_unit_roundoff)
        elif error_model == "rms":
            gamma = _gamma_rms(n, self.accum_unit_roundoff)
        else:
            raise ValueError(
                f"unknown error_model {error_model!r}; expected 'worst_case' or 'rms'"
            )
        return float(cond_est * (self.unit_roundoff + gamma))

    def to_dict(self) -> dict[str, Any]:
        """Neutral JSON-serializable representation."""
        keys = (
            "name", "storage_fmt", "compute_fmt", "accum_fmt", "storage_bits",
            "bytes_per_elem", "exponent_bits", "mantissa_bits", "unit_roundoff",
            "accum_unit_roundoff", "max_val", "min_normal", "min_subnormal",
            "is_ieee", "is_block_scaled", "block_size", "cuda_peak_multiplier",
            "opencl_peak_multiplier", "cpu_peak_multiplier",
            "vram_savings_vs_fp64", "vram_compression_ratio",
        )
        return {k: getattr(self, k) for k in keys}


def _gamma_n(n: int, u: float) -> float:
    nu = n * u
    return math.inf if nu >= 1.0 else nu / (1.0 - nu)


def _gamma_rms(n: int, u: float) -> float:
    s = math.sqrt(n) * u
    return math.inf if s >= 1.0 else s / (1.0 - s)


_FP32_VS_FP64_MULT: float = 2.0


def _build_precision_specs() -> dict[str, PrecisionSpec]:
    m = _FP32_VS_FP64_MULT
    f64, f32 = np.finfo(np.float64), np.finfo(np.float32)
    rows: list[tuple[Any, ...]] = [
        (
            "fp64", "fp64", "fp64", "fp64", 64, 8.0, 11, 52, 2.0**-53,
            float(f64.max), float(f64.tiny),
            float(np.nextafter(np.float64(0.0), np.float64(1.0))),
            True, False, None, (1.0, 1.0, 1.0),
            Fraction(((1 << 53) - 1) << 971, 1), Fraction(1, 1 << 1022),
        ),
        (
            "fp32", "fp32", "fp32", "fp32", 32, 4.0, 8, 23, 2.0**-24,
            float(f32.max), float(f32.tiny),
            float(np.nextafter(np.float32(0.0), np.float32(1.0))),
            True, False, None, (m, m, m),
            Fraction(((1 << 24) - 1) << 104, 1), Fraction(1, 1 << 126),
        ),
        (
            "tf32", "fp32", "tf32", "fp32", 32, 4.0, 8, 10, 2.0**-24,
            (2047.0 / 1024.0) * (2.0**127), 2.0**-126, 2.0**-136,
            False, False, None, (8.0, m, m),
            Fraction(((1 << 11) - 1) << 117, 1), Fraction(1, 1 << 126),
        ),
        (
            "fp16_fp32acc", "fp16", "fp16", "fp32", 16, 2.0, 5, 10, 2.0**-24,
            65504.0, 2.0**-14, 2.0**-24, True, False, None, (16.0, 4.0, m),
            Fraction(65504, 1), Fraction(1, 1 << 14),
        ),
        (
            "bf16_fp32acc", "bf16", "bf16", "fp32", 16, 2.0, 8, 7, 2.0**-24,
            (255.0 / 128.0) * (2.0**127), 2.0**-126, 2.0**-133,
            False, False, None, (16.0, m, m),
            Fraction(((1 << 8) - 1) << 120, 1), Fraction(1, 1 << 126),
        ),
        # 32 x 1B E4M3 + 4B FP32 block scale = 36B / 32 = 1.125 B/elem
        (
            "fp8_e4m3_scaled", "fp8_e4m3", "fp8_e4m3", "fp32", 8, 1.125, 4, 3,
            2.0**-24, 448.0, 2.0**-6, 2.0**-9, False, True, 32, (32.0, m, m),
            Fraction(448, 1), Fraction(1, 1 << 6),
        ),
        # Blackwell NVFP4: 16 x 0.5B E2M1 + 1B E4M3 scale = 9B / 16 = 0.5625 B/elem
        (
            "nvfp4_scaled", "nvfp4", "nvfp4", "fp32", 4, 0.5625, 2, 1, 2.0**-24,
            6.0, 1.0, 0.5, False, True, 16, (64.0, m, m),
            Fraction(6 * 448, 1), Fraction(1, 1 << 6),
        ),
    ]
    out: dict[str, PrecisionSpec] = {}
    for (
        name, s_fmt, c_fmt, a_fmt, bits, bpe, ebits, mbits, acc_u,
        mx, mn, msub, ieee, bscaled, bsz, (cp, op, hp), mx_ex, mn_ex,
    ) in rows:
        out[name] = PrecisionSpec(
            name=name, storage_fmt=s_fmt, compute_fmt=c_fmt, accum_fmt=a_fmt,
            storage_bits=bits, bytes_per_elem=bpe, exponent_bits=ebits,
            mantissa_bits=mbits, unit_roundoff=2.0 ** -(mbits + 1),
            accum_unit_roundoff=acc_u, max_val=mx, min_normal=mn,
            min_subnormal=msub, is_ieee=ieee, is_block_scaled=bscaled,
            block_size=bsz, cuda_peak_multiplier=cp, opencl_peak_multiplier=op,
            cpu_peak_multiplier=hp, max_finite_exact=mx_ex,
            min_normal_exact=mn_ex,
        )
    return out


#: Canonical precision specifications indexed by format name.
PRECISION_SPECS: dict[str, PrecisionSpec] = _build_precision_specs()

_FORMAT_ALIASES: dict[str, str] = {
    alias: canon
    for canon, aliases in (
        ("fp64", ("fp64", "float64", "f64", "double", "complex128", "c128")),
        ("fp32", ("fp32", "float32", "f32", "float", "single", "complex64", "c64")),
        ("tf32", ("tf32",)),
        ("fp16_fp32acc", ("fp16", "float16", "f16", "half", "fp16_fp32acc")),
        ("bf16_fp32acc", ("bf16", "bfloat16", "bf16_fp32acc")),
        ("fp8_e4m3_scaled", ("fp8", "fp8_e4m3", "e4m3", "fp8_e4m3_scaled")),
        ("nvfp4_scaled", ("nvfp4", "fp4", "e2m1", "nvfp4_scaled")),
    )
    for alias in aliases
}

_COMPLEX_ALIASES: frozenset[str] = frozenset({"complex64", "c64", "complex128", "c128"})


def _is_complex_spec(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _COMPLEX_ALIASES
    if isinstance(value, np.dtype):
        return value.kind == "c"
    if isinstance(value, type) and issubclass(value, np.complexfloating):
        return True
    return value is complex


def get_precision_spec(spec: Any) -> PrecisionSpec:
    """Resolve a format name, PrecisionSpec, PrecisionPlan, or NumPy dtype."""
    if isinstance(spec, PrecisionSpec):
        return spec
    if isinstance(spec, PrecisionPlan):
        return spec.spec
    if isinstance(spec, np.dtype):
        name = spec.name
    elif isinstance(spec, type) and issubclass(spec, np.generic):
        name = np.dtype(spec).name
    elif spec in (float, complex):
        name = "fp64"
    elif isinstance(spec, str):
        name = spec.strip().lower()
    else:
        raise TypeError(
            "expected precision name, PrecisionSpec, PrecisionPlan, or numpy dtype, "
            f"got {spec!r}"
        )
    canonical = _FORMAT_ALIASES.get(name)
    if canonical is None:
        known = ", ".join(sorted(PRECISION_SPECS))
        raise ValueError(f"unknown precision format {spec!r}; expected one of: {known}")
    return PRECISION_SPECS[canonical]


def _make_precision_budget_fact(
    *,
    owner: str,
    spec: PrecisionSpec,
    eps: float | None,
    n: int,
    cond_est: float,
    estimated_error: float,
    per_box_scale: bool,
    target: str,
    passed: bool,
    error_model: Literal["worst_case", "rms"] = "worst_case",
    detail: str = "",
) -> Any:
    """Build a ``lanky.ledger.Fact(kind='precision-budget')`` lazily."""
    from lanky.ledger import Fact, Status, fact_id

    eps_text = f"{eps:.3e}" if eps is not None else "unconstrained"
    cmp_op = "<=" if passed else ">"
    gamma_label = (
        f"gamma_rms_{n}(u_acc)" if error_model == "rms" else f"gamma_{n}(u_acc)"
    )
    stmt = (
        f"precision {spec.name} (storage={spec.storage_fmt}, "
        f"compute={spec.compute_fmt}, accum={spec.accum_fmt}, "
        f"per_box_scale={per_box_scale}, target={target}, "
        f"error_model={error_model}) has Higham error bound "
        f"cond_est*(u + {gamma_label}) = {estimated_error:.3e} "
        f"{cmp_op} eps={eps_text} (cond_est={cond_est:.3e}, "
        f"u={spec.unit_roundoff:.3e}, u_acc={spec.accum_unit_roundoff:.3e})"
    )
    fid = fact_id(
        "precision-budget",
        owner,
        detail=detail or f"{spec.name}:{target}:{error_model}",
    )
    return Fact(
        id=fid,
        kind="precision-budget",
        statement=stmt,
        status=Status.DECIDED if passed else Status.REFUTED,
        decided_by="loopty.verify.precision",
        provenance={
            "format": spec.name,
            "storage_fmt": spec.storage_fmt,
            "compute_fmt": spec.compute_fmt,
            "accum_fmt": spec.accum_fmt,
            "per_box_scale": per_box_scale,
            "target": target,
            "error_model": error_model,
            "n": n,
            "cond_est": cond_est,
            "eps": eps,
            "estimated_error": estimated_error,
            "unit_roundoff": spec.unit_roundoff,
            "accum_unit_roundoff": spec.accum_unit_roundoff,
            "vram_savings_vs_fp64": spec.vram_savings_vs_fp64,
            "gpu_peak_multiplier": spec.peak_multiplier(target),
        },
        owner=owner,
    )


@dataclass(frozen=True)
class PrecisionPlan:
    """Adaptive precision recommendation produced by :func:`recommend_precision`."""

    spec: PrecisionSpec
    storage_fmt: str
    compute_fmt: str
    accum_fmt: str
    per_box_scale: bool
    eps: float
    n: int
    cond_est: float
    target: str
    estimated_error: float
    gpu_peak_multiplier: float
    vram_savings_vs_fp64: float
    vram_compression_ratio: float
    fits_budget: bool
    fact: Any
    rationale: str
    error_model: Literal["worst_case", "rms"] = "worst_case"

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def target_peak_multiplier(self) -> float:
        return self.gpu_peak_multiplier

    def summary(self) -> str:
        """Render a concise Markdown summary of the recommended precision plan."""
        verdict = "SAFE" if self.fits_budget else "EXCEEDS BUDGET"
        return "\n".join([
            f"### Precision Plan: `{self.name}` ({verdict})",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Storage / Compute / Accum | `{self.storage_fmt}` / "
            f"`{self.compute_fmt}` / `{self.accum_fmt}` |",
            f"| Per-Box Scaling | `{self.per_box_scale}` |",
            f"| Target | `{self.target}` |",
            f"| Error Model | `{self.error_model}` |",
            f"| Error Bound vs Budget | `{self.estimated_error:.3e}` vs "
            f"`{self.eps:.3e}` (n={self.n}, cond_est={self.cond_est:.3e}) |",
            f"| Est. Peak Multiplier vs FP64 | `{self.gpu_peak_multiplier:.1f}x` |",
            f"| VRAM Savings vs FP64 | `{self.vram_savings_vs_fp64 * 100.0:.1f}%` "
            f"(`{self.vram_compression_ratio:.2f}x` smaller) |",
            "",
            f"**Rationale:** {self.rationale}",
        ])

    def to_dict(self) -> dict[str, Any]:
        """Neutral JSON-serializable export."""
        return {
            "name": self.name,
            "storage_fmt": self.storage_fmt,
            "compute_fmt": self.compute_fmt,
            "accum_fmt": self.accum_fmt,
            "per_box_scale": self.per_box_scale,
            "eps": _json_float(self.eps),
            "n": self.n,
            "cond_est": _json_float(self.cond_est),
            "target": self.target,
            "error_model": self.error_model,
            "estimated_error": _json_float(self.estimated_error),
            "gpu_peak_multiplier": _json_float(self.gpu_peak_multiplier),
            "vram_savings_vs_fp64": _json_float(self.vram_savings_vs_fp64),
            "vram_compression_ratio": _json_float(self.vram_compression_ratio),
            "fits_budget": self.fits_budget,
            **_fact_meta(self.fact),
            "rationale": self.rationale,
        }


def recommend_precision(
    eps: float,
    *,
    n: int = 64,
    cond_est: float = 1.0,
    target: str = "cuda",
    allow_non_ieee: bool = False,
    strict: bool = False,
    owner: str = "recommend_precision",
    error_model: Literal["worst_case", "rms"] = "worst_case",
) -> PrecisionPlan:
    """Recommend the fastest provably safe precision configuration for ``eps``."""
    _check_pos_finite(eps, "eps")
    _check_min_n(n)
    _check_pos_finite(cond_est, "cond_est")
    if error_model not in ("worst_case", "rms"):
        raise ValueError(
            f"unknown error_model {error_model!r}; expected 'worst_case' or 'rms'"
        )
    norm_target = target.strip().lower()
    PRECISION_SPECS["fp64"].peak_multiplier(norm_target)

    safe: list[tuple[PrecisionSpec, float]] = []
    for spec in PRECISION_SPECS.values():
        if not (allow_non_ieee or spec.is_ieee):
            continue
        bound = spec.error_bound(n=n, cond_est=cond_est, error_model=error_model)
        if bound <= eps:
            safe.append((spec, bound))

    model_label = "RMS" if error_model == "rms" else "worst-case"
    if safe:
        best_spec, best_err = max(
            safe,
            key=lambda item: (
                item[0].peak_multiplier(norm_target),
                item[0].vram_compression_ratio,
                not item[0].needs_per_box_scale,
                item[0].exponent_bits,
            ),
        )
        fits_budget = True
        rationale = (
            f"Selected {best_spec.name}: fastest safe format on {norm_target} "
            f"({best_spec.peak_multiplier(norm_target):.1f}x FP64 peak, "
            f"{best_spec.vram_savings_vs_fp64 * 100.0:.1f}% VRAM savings) with "
            f"{model_label} error bound {best_err:.3e} <= eps={eps:.3e}."
        )
    else:
        best_spec = PRECISION_SPECS["fp64"]
        best_err = best_spec.error_bound(
            n=n, cond_est=cond_est, error_model=error_model
        )
        fits_budget = False
        rationale = (
            f"No format satisfies eps={eps:.3e} at n={n}, cond_est={cond_est:.3e}; "
            f"even fp64 has {model_label} bound {best_err:.3e}. Consider extended "
            f"precision or preconditioning."
        )

    per_box_scale = best_spec.needs_per_box_scale
    fact = _make_precision_budget_fact(
        owner=owner, spec=best_spec, eps=eps, n=n, cond_est=cond_est,
        estimated_error=best_err, per_box_scale=per_box_scale,
        target=norm_target, passed=fits_budget, error_model=error_model,
    )
    if not fits_budget and strict:
        raise PrecisionBudgetError(
            rationale, spec=best_spec, estimated_error=best_err, eps=eps, fact=fact
        )

    return PrecisionPlan(
        spec=best_spec, storage_fmt=best_spec.storage_fmt,
        compute_fmt=best_spec.compute_fmt, accum_fmt=best_spec.accum_fmt,
        per_box_scale=per_box_scale, eps=float(eps), n=int(n),
        cond_est=float(cond_est), target=norm_target, estimated_error=best_err,
        gpu_peak_multiplier=best_spec.peak_multiplier(norm_target),
        vram_savings_vs_fp64=best_spec.vram_savings_vs_fp64,
        vram_compression_ratio=best_spec.vram_compression_ratio,
        fits_budget=fits_budget, fact=fact, rationale=rationale,
        error_model=error_model,
    )


# }}}


# {{{ exact rational Higham roundoff & dynamic-range decision procedures


_EXACT_ORACLE = "loopty.verify.precision"


def _as_fraction(
    value: int | float | Fraction, *, name: str, allow_zero: bool = False
) -> Fraction:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(value, Fraction):
        frac = value
    elif isinstance(value, int):
        frac = Fraction(value, 1)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        frac = Fraction(value)
    else:
        raise TypeError(
            f"{name} must be int, float, or Fraction, got {type(value).__name__}"
        )
    if allow_zero:
        if frac < 0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
    elif frac <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return frac


def _validate_nonneg_n(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return n


def _floor_log2_frac(value: Fraction) -> int:
    if value <= 0:
        raise ValueError(f"value must be positive, got {value}")
    num, den = value.numerator, value.denominator
    k = num.bit_length() - den.bit_length()
    if (k >= 0 and num < (den << k)) or (k < 0 and (num << (-k)) < den):
        k -= 1
    return k


def _pow2_frac(exponent: int) -> Fraction:
    return (
        Fraction(1 << exponent, 1)
        if exponent >= 0
        else Fraction(1, 1 << (-exponent))
    )


def _ceil_pow2_frac(value: Fraction) -> Fraction:
    base = _pow2_frac(_floor_log2_frac(value))
    return base if base == value else base * 2


def _floor_pow2_frac(value: Fraction) -> Fraction:
    return _pow2_frac(_floor_log2_frac(value))


def _fmt_frac(value: Fraction) -> str:
    if value.denominator == 1 and abs(value.numerator) <= 10**6:
        return str(value.numerator)
    try:
        approx = float(value)
    except OverflowError:
        approx = math.inf
    return f"{approx:.6g}" if math.isfinite(approx) else str(value)


def _suggest_range_scale(
    max_frac: Fraction,
    min_frac: Fraction | None,
    fmt: PrecisionSpec,
    *,
    overflow: bool,
    underflow: bool,
) -> tuple[Fraction | None, bool]:
    s_min = max_frac / fmt.exact_max_finite if max_frac > 0 else Fraction(0)
    if min_frac is None:
        return (Fraction(1, 1), True) if s_min == 0 else (_ceil_pow2_frac(s_min), True)
    s_max = min_frac / fmt.exact_min_normal
    if s_min > s_max:
        return None, False
    if overflow:
        cand = _ceil_pow2_frac(s_min) if s_min > 0 else _floor_pow2_frac(s_max)
        if s_min <= cand <= s_max:
            return cand, True
    if underflow:
        cand = _floor_pow2_frac(s_max)
        if s_min <= cand <= s_max:
            return cand, True
    return (s_min + s_max) / 2, True


def gamma_n(n: int, u: int | float | Fraction) -> Fraction:
    """Exact rational Higham factor ``gamma_n(u) = n * u / (1 - n * u)``."""
    _validate_nonneg_n(n)
    u_frac = _as_fraction(u, name="u")
    nu = n * u_frac
    if nu >= 1:
        raise ValueError(
            f"Higham gamma_n diverges for n={n}, u={u_frac}: n * u = {nu} >= 1"
        )
    return nu / (1 - nu)


def dot_error_bound(n: int, fmt_in: Any, fmt_acc: Any | None = None) -> Fraction:
    """Exact first-order Higham mixed-precision dot-product error bound."""
    _validate_nonneg_n(n)
    spec_in = get_precision_spec(fmt_in)
    spec_acc = spec_in if fmt_acc is None else get_precision_spec(fmt_acc)
    if n == 0:
        return Fraction(0)
    return spec_in.exact_unit_roundoff + gamma_n(n, spec_acc.exact_unit_roundoff)


def _make_exact_fact(
    *,
    kind: str,
    owner: str,
    detail: str,
    statement: str,
    passed: bool,
    provenance: dict[str, Any],
) -> Any:
    from lanky.ledger import Fact, Status, fact_id

    return Fact(
        id=fact_id(kind, owner, detail=detail),
        kind=kind,
        statement=statement,
        term=None,
        status=Status.DECIDED if passed else Status.REFUTED,
        decided_by=_EXACT_ORACLE,
        provenance=provenance,
        owner=owner,
    )


def dynamic_range_safe(
    max_abs: int | float | Fraction,
    min_nonzero_abs: int | float | Fraction | None,
    fmt: Any,
    *,
    scale: int | float | Fraction = 1,
    name: str = "",
) -> Any:
    """Verify overflow and normal-range underflow safety in exact rationals."""
    spec = get_precision_spec(fmt)
    max_frac = _as_fraction(max_abs, name="max_abs", allow_zero=True)
    scale_frac = _as_fraction(scale, name="scale")
    min_frac: Fraction | None = None
    if min_nonzero_abs is not None:
        min_frac = _as_fraction(min_nonzero_abs, name="min_nonzero_abs")
        if max_frac > 0 and min_frac > max_frac:
            raise ValueError(
                f"min_nonzero_abs ({min_nonzero_abs}) cannot exceed max_abs ({max_abs})"
            )

    scaled_max = max_frac / scale_frac
    scaled_min = None if min_frac is None else min_frac / scale_frac
    max_fin, min_norm = spec.exact_max_finite, spec.exact_min_normal
    overflow = scaled_max > max_fin
    underflow = scaled_min is not None and scaled_min < min_norm

    owner = name or spec.name
    detail = f"{spec.name}:max={max_frac}:min={min_frac}:scale={scale_frac}"
    scale_str, max_str = _fmt_frac(scale_frac), _fmt_frac(max_frac)
    if min_frac is None:
        statement = (
            f"max|x| / {scale_str} <= {_fmt_frac(max_fin)} "
            f"({spec.name}.max_finite, max|x| = {max_str})"
        )
    else:
        statement = (
            f"{_fmt_frac(min_norm)} <= |x| / {scale_str} <= {_fmt_frac(max_fin)} "
            f"({spec.name}, |x| in [{_fmt_frac(min_frac)}, {max_str}])"
        )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure", "format": spec.name,
        "max_abs": max_frac, "min_nonzero_abs": min_frac, "scale": scale_frac,
        "scaled_max": scaled_max, "scaled_min": scaled_min,
        "max_finite": max_fin, "min_normal": min_norm,
        "overflow": overflow, "underflow": underflow,
    }
    if name:
        provenance["label"] = name

    passed = not overflow and not underflow
    if passed:
        if scaled_max > 0:
            provenance["overflow_headroom"] = max_fin / scaled_max
        if scaled_min is not None:
            provenance["underflow_headroom"] = scaled_min / min_norm
    else:
        suggested_scale, feasible = _suggest_range_scale(
            max_frac, min_frac, spec, overflow=overflow, underflow=underflow
        )
        reasons: list[str] = []
        if overflow:
            reasons.append(
                f"overflow in {spec.name}: scaled max {_fmt_frac(scaled_max)} "
                f"(exact {scaled_max}) > max_finite {_fmt_frac(max_fin)}"
            )
        if underflow and scaled_min is not None:
            reasons.append(
                f"underflow/subnormal in {spec.name}: scaled min "
                f"{_fmt_frac(scaled_min)} (exact {scaled_min}) < "
                f"min_normal {_fmt_frac(min_norm)}"
            )
        if feasible and suggested_scale is not None:
            reasons.append(
                f"rescale with scale={_fmt_frac(suggested_scale)} "
                f"(exact {suggested_scale})"
            )
        else:
            reasons.append(
                f"no single scalar scale fits [{_fmt_frac(min_frac or Fraction(0))}, "
                f"{max_str}] into {spec.name} normal range"
            )
        witness: dict[str, Any] = {
            "format": spec.name, "overflow": overflow, "underflow": underflow,
            "scaled_max": scaled_max, "max_finite": max_fin,
            "scaled_min": scaled_min, "min_normal": min_norm,
            "rescaling_feasible": feasible, "suggested_scale": suggested_scale,
        }
        if overflow:
            witness["overflow_ratio"] = scaled_max / max_fin
        if underflow and scaled_min is not None:
            witness["underflow_ratio"] = min_norm / scaled_min
        if not feasible and min_frac is not None:
            witness["input_dynamic_range"] = max_frac / min_frac
            witness["format_dynamic_range"] = max_fin / min_norm
        provenance.update({
            "rescaling_feasible": feasible, "suggested_scale": suggested_scale,
            "witness": witness, "reason": "; ".join(reasons),
        })
    return _make_exact_fact(
        kind="dynamic-range", owner=owner, detail=detail,
        statement=statement, passed=passed, provenance=provenance,
    )


def check_precision_budget(
    eps: int | float | Fraction,
    *,
    n: int,
    cond_est: int | float | Fraction = 1.0,
    fmt_in: Any,
    fmt_acc: Any | None = None,
    name: str = "",
) -> Any:
    """Certify or refute ``cond_est * dot_error_bound(n, fmt_in, fmt_acc) <= eps``."""
    _validate_nonneg_n(n)
    eps_frac = _as_fraction(eps, name="eps")
    cond_frac = _as_fraction(cond_est, name="cond_est")
    spec_in = get_precision_spec(fmt_in)
    spec_acc = spec_in if fmt_acc is None else get_precision_spec(fmt_acc)

    pair_label = (
        spec_in.name if spec_in == spec_acc else f"{spec_in.name}->{spec_acc.name}"
    )
    owner = name or pair_label
    detail = f"{pair_label}:n={n}:cond={cond_frac}:eps={eps_frac}"
    statement = (
        f"{_fmt_frac(cond_frac)} * "
        f"dot_error_bound(n={n}, {spec_in.name}, {spec_acc.name}) "
        f"<= {_fmt_frac(eps_frac)}"
    )

    u_in, u_acc = spec_in.exact_unit_roundoff, spec_acc.exact_unit_roundoff
    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
        "format_in": spec_in.name, "format_acc": spec_acc.name,
        "n": n, "cond_est": cond_frac, "eps": eps_frac,
        "unit_roundoff_in": u_in, "unit_roundoff_acc": u_acc,
    }
    if name:
        provenance["label"] = name

    nu = n * u_acc
    base_witness = {
        "n": n, "cond_est": cond_frac, "format_in": spec_in.name,
        "format_acc": spec_acc.name, "eps": eps_frac,
    }
    if n > 0 and nu >= 1:
        provenance.update({
            "diverged": True, "dot_error_bound": None, "total_error_bound": None,
            "witness": {
                **base_witness, "u_acc": u_acc, "n_times_u_acc": nu, "diverged": True,
            },
            "reason": (
                f"Higham gamma_n diverges for n={n} in {spec_acc.name}: "
                f"n * u_acc = {nu} >= 1 (cannot certify eps={_fmt_frac(eps_frac)})"
            ),
        })
        passed = False
    else:
        dot_bound = dot_error_bound(n, spec_in, spec_acc)
        total_bound = cond_frac * dot_bound
        provenance.update({
            "diverged": False,
            "dot_error_bound": dot_bound,
            "total_error_bound": total_bound,
        })
        passed = total_bound <= eps_frac
        if passed:
            provenance["headroom"] = eps_frac - total_bound
        else:
            excess = total_bound - eps_frac
            violation_ratio = total_bound / eps_frac
            provenance.update({
                "excess": excess,
                "violation_ratio": violation_ratio,
                "witness": {
                    **base_witness, "dot_error_bound": dot_bound,
                    "total_error_bound": total_bound, "excess": excess,
                    "violation_ratio": violation_ratio, "diverged": False,
                },
                "reason": (
                    f"precision budget exceeded for ({spec_in.name}, "
                    f"{spec_acc.name}): cond_est * dot_error_bound(n={n}) = "
                    f"{_fmt_frac(total_bound)} > eps = {_fmt_frac(eps_frac)} "
                    f"({_fmt_frac(violation_ratio)}x over budget)"
                ),
            })
    return _make_exact_fact(
        kind="precision-budget", owner=owner, detail=detail,
        statement=statement, passed=passed, provenance=provenance,
    )


def _default_exact_candidates() -> tuple[tuple[PrecisionSpec, PrecisionSpec], ...]:
    s = PRECISION_SPECS
    pairs = (
        ("nvfp4_scaled", "fp32"), ("fp8_e4m3_scaled", "fp32"),
        ("fp16_fp32acc", "fp16_fp32acc"), ("bf16_fp32acc", "fp32"),
        ("fp16_fp32acc", "fp32"), ("tf32", "fp32"),
        ("fp32", "fp32"), ("fp32", "fp64"), ("fp64", "fp64"),
    )
    return tuple((s[a], s[b]) for a, b in pairs)


def select_minimal_precision(
    eps: int | float | Fraction,
    *,
    n: int = 64,
    cond_est: int | float | Fraction = 1.0,
    candidates: Sequence[tuple[Any, Any]] | None = None,
) -> tuple[PrecisionSpec, PrecisionSpec, Any]:
    """Select the narrowest provably safe ``(fmt_in, fmt_acc)`` pair for ``eps``."""
    from lanky.ledger import Status

    _validate_nonneg_n(n)
    eps_frac = _as_fraction(eps, name="eps")
    cond_frac = _as_fraction(cond_est, name="cond_est")
    pool = (
        _default_exact_candidates()
        if candidates is None
        else tuple(
            (get_precision_spec(a), get_precision_spec(b)) for a, b in candidates
        )
    )
    if not pool:
        raise ValueError("candidates must not be empty")

    ordered = sorted(
        pool,
        key=lambda p: (
            p[0].bit_width, p[1].bit_width, p[0].mantissa_bits, p[1].mantissa_bits
        ),
    )
    best_bound: Fraction | None = None
    best_pair: tuple[PrecisionSpec, PrecisionSpec] | None = None
    for spec_in, spec_acc in ordered:
        fact = check_precision_budget(
            eps_frac, n=n, cond_est=cond_frac, fmt_in=spec_in, fmt_acc=spec_acc
        )
        if fact.status is Status.DECIDED:
            return spec_in, spec_acc, fact
        bound = fact.provenance.get("total_error_bound")
        if isinstance(bound, Fraction) and (best_bound is None or bound < best_bound):
            best_bound, best_pair = bound, (spec_in, spec_acc)

    prefix = (
        f"no candidate satisfies eps={_fmt_frac(eps_frac)} for n={n}, "
        f"cond_est={_fmt_frac(cond_frac)}"
    )
    if best_pair is not None and best_bound is not None:
        raise ValueError(
            f"{prefix}; tightest candidate ({best_pair[0].name}, {best_pair[1].name}) "
            f"achieves {_fmt_frac(best_bound)}"
        )
    raise ValueError(f"{prefix} (all candidates diverged)")


# }}}


# {{{ pure-NumPy exact quantizers (BF16, TF32, FP8 E4M3FN, Blackwell NVFP4)


def _build_e4m3fn_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 256-entry decode LUT and positive RNE midpoint table for E4M3FN."""
    pos_vals = np.empty(127, dtype=np.float64)
    for code in range(127):
        exp, mant = (code >> 3) & 0xF, code & 0x7
        pos_vals[code] = (
            (mant / 8.0) * (2.0**-6)
            if exp == 0
            else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        )
    lut = np.empty(256, dtype=np.float32)
    lut[:127] = pos_vals.astype(np.float32)
    lut[127] = lut[255] = np.float32(np.nan)
    lut[128:255] = (-pos_vals).astype(np.float32)
    return lut, pos_vals, 0.5 * (pos_vals[:-1] + pos_vals[1:])


_E4M3_DECODE_LUT, _E4M3_POS_VALS, _E4M3_POS_MIDPOINTS = _build_e4m3fn_tables()
_E2M1_POS_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_E2M1_POS_MIDPOINTS = 0.5 * (_E2M1_POS_VALS[:-1] + _E2M1_POS_VALS[1:])
_E2M1_DECODE_LUT = np.concatenate([_E2M1_POS_VALS, -_E2M1_POS_VALS]).astype(np.float32)


def _rne_lut_encode(
    x: np.ndarray,
    midpoints: np.ndarray,
    max_val: float,
    sign_bit: int,
    nan_code: int | None = None,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    sign = np.where(np.signbit(arr), np.uint8(sign_bit), np.uint8(0))
    is_nan = np.isnan(arr)
    ax = np.where(is_nan, 0.0, np.minimum(np.abs(arr), max_val))
    idx = np.searchsorted(midpoints, ax, side="left")
    safe_idx = np.minimum(idx, len(midpoints) - 1)
    is_tie = (idx < len(midpoints)) & (ax == midpoints[safe_idx])
    code = np.where(is_tie & ((idx & 1) == 1), idx + 1, idx).astype(np.uint8)
    out = sign | code
    return np.where(is_nan, sign | np.uint8(nan_code), out) if nan_code else out


def _encode_e4m3fn_raw(x: np.ndarray) -> np.ndarray:
    return _rne_lut_encode(x, _E4M3_POS_MIDPOINTS, 448.0, 0x80, nan_code=0x7F)


def _decode_e4m3fn_raw(codes: np.ndarray) -> np.ndarray:
    return _E4M3_DECODE_LUT[np.asarray(codes, dtype=np.uint8)]


def _encode_e2m1_nibbles(x: np.ndarray) -> np.ndarray:
    return _rne_lut_encode(x, _E2M1_POS_MIDPOINTS, 6.0, 0x08)


def _round_truncated_f32(x: np.ndarray, shift: int, bias: int, mask: int) -> np.ndarray:
    from loopty.backends.c_isa_simd import as_float32

    f32 = np.ascontiguousarray(as_float32(x))
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(shift)) & np.uint32(1)
    rounded = (u32 + np.uint32(bias) + lsb) & np.uint32(mask)
    qnan = (u32 | np.uint32(0x00400000)) & np.uint32(mask)
    return np.where(is_nan, qnan, rounded).astype(np.uint32).view(np.float32)


def _round_bf16_f32(x: np.ndarray) -> np.ndarray:
    return _round_truncated_f32(x, 16, 0x7FFF, 0xFFFF0000)


def _round_tf32_f32(x: np.ndarray) -> np.ndarray:
    return _round_truncated_f32(x, 13, 0x0FFF, 0xFFFFE000)


def _pad_and_block(
    x: Any, block_size: int
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], int]:
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    if arr.ndim == 0:
        arr = arr.reshape(1)
    pad = (-arr.shape[-1]) % block_size
    if pad:
        padded = np.pad(
            arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)],
            mode="constant", constant_values=0.0,
        )
    else:
        padded = arr
    n_blocks = padded.shape[-1] // block_size
    prefix = padded.shape[:-1]
    return padded.reshape(*prefix, n_blocks, block_size), orig_shape, prefix, n_blocks


def _unblock_and_trim(restored: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    reshaped = restored.reshape(
        *restored.shape[:-2], restored.shape[-2] * restored.shape[-1]
    )
    if not orig_shape:
        return reshaped.reshape(()).astype(np.float32)
    trimmed = reshaped[..., : orig_shape[-1]]
    return np.ascontiguousarray(trimmed.reshape(orig_shape), dtype=np.float32)


@dataclass(frozen=True)
class FP8ScaledBlock:
    """Micro-scaled OCP FP8 E4M3FN quantized tensor."""

    codes: np.ndarray  # uint8, padded shape (..., n_blocks, block_size)
    scales: np.ndarray  # float32, shape (..., n_blocks)
    orig_shape: tuple[int, ...]
    block_size: int = 32

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes)

    def decode(self) -> np.ndarray:
        return decode_fp8_e4m3(self)


def encode_fp8_e4m3(x: Any, *, block_size: int = 32) -> FP8ScaledBlock:
    """Encode an array into micro-scaled FP8 E4M3FN (pure NumPy, exact RNE)."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    blocked, orig_shape, _, _ = _pad_and_block(x, block_size)
    finite_abs = np.where(np.isfinite(blocked), np.abs(blocked), 0.0)
    block_amax = np.max(finite_abs, axis=-1)
    scales = np.where(block_amax > 0.0, block_amax / 448.0, 1.0).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled = blocked / scales.astype(np.float64)[..., None]
    return FP8ScaledBlock(
        codes=_encode_e4m3fn_raw(scaled), scales=scales,
        orig_shape=orig_shape, block_size=block_size,
    )


def decode_fp8_e4m3(block: FP8ScaledBlock) -> np.ndarray:
    """Decode an :class:`FP8ScaledBlock` back to ``float32``."""
    return _unblock_and_trim(
        _decode_e4m3fn_raw(block.codes) * block.scales[..., None], block.orig_shape
    )


@dataclass(frozen=True)
class NVFP4Block:
    """Blackwell NVFP4 quantized tensor: block-16 E2M1 + E4M3FN block scales."""

    packed_data: np.ndarray  # uint8, shape (..., n_blocks, block_size // 2)
    block_scales_e4m3: np.ndarray  # uint8, shape (..., n_blocks)
    tensor_scale: float  # FP32 global tensor scale
    orig_shape: tuple[int, ...]
    block_size: int = 16

    @property
    def nbytes(self) -> int:
        return int(self.packed_data.nbytes + self.block_scales_e4m3.nbytes + 4)

    def decode(self) -> np.ndarray:
        return decode_nvfp4(self)


def encode_nvfp4(x: Any, *, block_size: int = 16) -> NVFP4Block:
    """Encode an array into Blackwell NVFP4 (block-16 E2M1 + E4M3FN scales)."""
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError(
            f"NVFP4 block_size must be a positive even integer, got {block_size}"
        )
    blocked, orig_shape, prefix, n_blocks = _pad_and_block(x, block_size)
    finite_abs = np.where(np.isfinite(blocked), np.abs(blocked), 0.0)
    global_amax = float(np.max(finite_abs)) if finite_abs.size else 0.0
    if global_amax == 0.0:
        return NVFP4Block(
            packed_data=np.zeros((*prefix, n_blocks, block_size // 2), dtype=np.uint8),
            block_scales_e4m3=np.zeros((*prefix, n_blocks), dtype=np.uint8),
            tensor_scale=1.0, orig_shape=orig_shape, block_size=block_size,
        )

    tensor_scale = float(np.float32(global_amax / (6.0 * 448.0)))
    if tensor_scale == 0.0:
        tensor_scale = float(np.finfo(np.float32).tiny)
    bscales_e4m3 = _encode_e4m3fn_raw(
        np.max(finite_abs, axis=-1) / (6.0 * float(tensor_scale))
    )
    eff_scale = float(tensor_scale) * _decode_e4m3fn_raw(bscales_e4m3).astype(
        np.float64
    )
    safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        normalized = np.where(
            eff_scale[..., None] > 0.0, blocked / safe_scale[..., None], 0.0
        )
    nibbles = _encode_e2m1_nibbles(normalized)
    packed = (
        (nibbles[..., 0::2] & np.uint8(0x0F))
        | ((nibbles[..., 1::2] & np.uint8(0x0F)) << np.uint8(4))
    ).astype(np.uint8)
    return NVFP4Block(
        packed_data=packed, block_scales_e4m3=bscales_e4m3,
        tensor_scale=tensor_scale, orig_shape=orig_shape, block_size=block_size,
    )


def decode_nvfp4(block: NVFP4Block) -> np.ndarray:
    """Decode an :class:`NVFP4Block` back to ``float32``."""
    packed = block.packed_data
    nibbles = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    nibbles[..., 0::2] = packed & np.uint8(0x0F)
    nibbles[..., 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    eff_scale = np.float32(block.tensor_scale) * _decode_e4m3fn_raw(
        block.block_scales_e4m3
    )
    return _unblock_and_trim(
        _E2M1_DECODE_LUT[nibbles] * eff_scale[..., None], block.orig_shape
    )


def _normalize_rescale_axes(
    axis: int | tuple[int, ...] | None, ndim: int
) -> tuple[int, ...] | None:
    if axis is None:
        return None
    raw = (axis,) if isinstance(axis, int) else tuple(axis)
    norm: list[int] = []
    for ax in raw:
        if isinstance(ax, bool) or not isinstance(ax, int):
            raise TypeError(f"axis entries must be ints, got {ax!r}")
        idx = ax + ndim if ax < 0 else ax
        if idx < 0 or idx >= ndim:
            raise ValueError(
                f"axis {ax} is out of bounds for array of dimension {ndim}"
            )
        if idx in norm:
            raise ValueError(f"duplicate axis {ax} in axis={axis!r}")
        norm.append(idx)
    return tuple(sorted(norm))


def per_box_rescale(
    x: Any,
    axis: int | tuple[int, ...] | None = -1,
    target_fmt: str | PrecisionSpec = "fp16",
    *,
    target_peak: float = 1.0,
    keepdims: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Rescale each box/slice of ``x`` along ``axis`` to fit ``target_fmt``."""
    _check_pos_finite(target_peak, "target_peak")
    spec = get_precision_spec(target_fmt)
    arr = np.asarray(x)
    is_complex = np.iscomplexobj(arr)
    work = arr.astype(np.complex128 if is_complex else np.float64, copy=False)
    if arr.ndim == 0:
        amax = np.abs(work)
        scale_val = (
            float(amax / target_peak) if (np.isfinite(amax) and amax > 0) else 1.0
        )
        scales_keep = scales_out = np.asarray(scale_val, dtype=np.float64)
    else:
        norm_axes = _normalize_rescale_axes(axis, arr.ndim)
        if arr.size == 0:
            scale_shape = (
                (1,) * arr.ndim
                if norm_axes is None
                else tuple(
                    1 if i in norm_axes else dim for i, dim in enumerate(arr.shape)
                )
            )
            scales_keep = np.ones(scale_shape, dtype=np.float64)
        else:
            finite_abs = np.where(np.isfinite(work), np.abs(work), 0.0)
            amax = np.max(finite_abs, axis=norm_axes, keepdims=True)
            scales_keep = np.where(amax > 0.0, amax / target_peak, 1.0).astype(
                np.float64
            )
        if keepdims:
            scales_out = scales_keep
        elif norm_axes is None:
            scales_out = np.asarray(scales_keep.reshape(()), dtype=np.float64)
        else:
            scales_out = np.squeeze(scales_keep, axis=norm_axes)
    normalized = work / scales_keep
    if is_complex:
        re = quantize_tensor(normalized.real, spec, preserve_storage_dtype=True)
        im = quantize_tensor(normalized.imag, spec, preserve_storage_dtype=True)
        out_dt = np.complex64 if spec.storage_bits <= 32 else np.complex128
        x_scaled = (re.astype(np.float64) + 1j * im.astype(np.float64)).astype(out_dt)
    else:
        x_scaled = quantize_tensor(normalized, spec, preserve_storage_dtype=True)
    return x_scaled, scales_out


def per_box_unscale(
    x_scaled: Any,
    scales: Any,
    axis: int | tuple[int, ...] | None = -1,
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Restore a tensor rescaled by :func:`per_box_rescale` to original units."""
    xs, sc = np.asarray(x_scaled), np.asarray(scales)
    if xs.ndim > 0 and axis is not None:
        norm_axes = _normalize_rescale_axes(axis, xs.ndim)
        if (
            norm_axes is not None
            and 0 < sc.ndim < xs.ndim
            and sc.ndim + len(norm_axes) == xs.ndim
        ):
            sc = np.expand_dims(sc, axis=norm_axes)
    if np.iscomplexobj(xs):
        out_dt = (
            np.complex128
            if np.dtype(dtype) == np.dtype(np.float64)
            else np.dtype(dtype)
        )
        return np.asarray(xs.astype(out_dt) * sc, dtype=out_dt)
    out_dt = np.dtype(dtype)
    return np.asarray(xs.astype(out_dt) * sc.astype(out_dt), dtype=out_dt)


def quantize_tensor(
    x: Any,
    fmt: str | PrecisionSpec | PrecisionPlan,
    *,
    per_box_scale: bool = False,
    axis: int | tuple[int, ...] | None = -1,
    preserve_storage_dtype: bool = False,
    unscaled_fp8: bool = False,
) -> np.ndarray:
    """Quantize a NumPy array to ``fmt`` (exact pure-NumPy emulation)."""
    spec = get_precision_spec(fmt)
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        kw = dict(
            per_box_scale=per_box_scale, axis=axis,
            preserve_storage_dtype=False, unscaled_fp8=unscaled_fp8,
        )
        re, im = quantize_tensor(arr.real, spec, **kw), quantize_tensor(
            arr.imag, spec, **kw
        )
        out_dt = np.complex128 if spec.name == "fp64" else np.complex64
        return (re.astype(np.float64) + 1j * im.astype(np.float64)).astype(out_dt)

    cfmt = spec.compute_fmt
    if per_box_scale and cfmt not in ("fp64", "fp32", "tf32", "nvfp4"):
        if cfmt == "fp8_e4m3" and not unscaled_fp8:
            blk = encode_fp8_e4m3(arr, block_size=spec.block_size or 32)
            return decode_fp8_e4m3(blk)
        x_s, scales = per_box_rescale(arr, axis=axis, target_fmt=spec)
        out_dt = np.float64 if spec.accum_fmt == "fp64" else np.float32
        return per_box_unscale(x_s, scales, axis=axis, dtype=out_dt)

    if cfmt == "fp64":
        return np.asarray(arr, dtype=np.float64)
    if cfmt == "fp32":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.asarray(arr, dtype=np.float32)
    if cfmt == "tf32":
        return _round_tf32_f32(arr)
    if cfmt == "fp16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            f16 = np.asarray(arr, dtype=np.float16)
        if preserve_storage_dtype:
            return f16
        return f16.astype(np.float64 if spec.accum_fmt == "fp64" else np.float32)
    if cfmt == "bf16":
        return _round_bf16_f32(arr)
    if cfmt == "fp8_e4m3":
        if unscaled_fp8:
            return _decode_e4m3fn_raw(_encode_e4m3fn_raw(arr))
        return decode_fp8_e4m3(encode_fp8_e4m3(arr, block_size=spec.block_size or 32))
    if cfmt == "nvfp4":
        return decode_nvfp4(encode_nvfp4(arr, block_size=spec.block_size or 16))
    raise ValueError(f"unsupported precision format {spec.name!r}")


# }}}


# {{{ mixed-precision transform primitive (cast_precision)


def _resolve_accum_spec(
    storage_spec: PrecisionSpec,
    accum: str | PrecisionSpec | type[np.generic] | np.dtype | None,
) -> PrecisionSpec:
    return get_precision_spec(storage_spec.accum_fmt if accum is None else accum)


def _numpy_dtype_for_format(
    fmt_name: str, *, complex_mode: bool = False
) -> type[np.generic]:
    if complex_mode:
        return np.complex128 if fmt_name == "fp64" else np.complex64
    return {"fp64": np.float64, "fp16": np.float16}.get(fmt_name, np.float32)


def _extract_param_rw(term: Any) -> tuple[set[str], set[str], dict[str, Any]]:
    from loopty.ir.flow import statement_accesses

    reads: set[str] = set()
    writes: set[str] = set()
    param_types: dict[str, Any] = dict(term.params)
    for stmt in term.stmts:
        for arr_name, _indices, kind, _inames, _dom in statement_accesses(stmt, term):
            if arr_name not in param_types:
                continue
            if kind in ("write", "acc"):
                writes.add(arr_name)
            if kind != "write":
                reads.add(arr_name)
    return reads, writes, param_types


def _is_floating_or_complex_param(ptype: Any) -> bool:
    from loopty.ir.contract import native_storage
    from loopty.ir.term import ArrType

    elem = ptype.dtype if isinstance(ptype, ArrType) else ptype
    dt = native_storage(elem)
    if dt is None:
        try:
            dt = np.dtype(elem)
        except TypeError:
            return False
    return dt.kind in ("f", "c")


def _compiled_param_dtype(ptype: Any) -> np.dtype | None:
    from loopty.ir.contract import compiled_storage
    from loopty.ir.term import ArrType

    return compiled_storage(ptype.dtype if isinstance(ptype, ArrType) else ptype)


class MixedPrecisionCompiled:
    """Compiled callable returned by :meth:`MixedPrecisionSchedule.compiled`."""

    def __init__(
        self,
        mp_schedule: Any,
        compiled_fn: Any,
        *,
        queue: Any = None,
        per_array_specs: Mapping[str, PrecisionSpec] | None = None,
    ) -> None:
        self.mp_schedule = mp_schedule
        self._compiled = compiled_fn
        self._queue = queue
        self._per_array_specs: dict[str, PrecisionSpec] = dict(per_array_specs or {})
        self._term = mp_schedule.schedule.source.term
        self._reads, self._writes, self._param_types = _extract_param_rw(self._term)
        self._param_order = tuple(name for name, _ in self._term.params)
        self.last_overflow_count: int = 0
        self.last_underflow_count: int = 0
        self._c_bf16_lowering = (
            getattr(mp_schedule.schedule, "_c_bf16_lowering", None)
            if not mp_schedule.per_block_scale
            else None
        )
        self._c_bf16_compiled: Any = None

    def _get_c_bf16(
        self,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> Any:
        from loopty.backends.c_isa_simd import compile_c_bf16_linear

        if native and openmp and not extra_flags:
            if self._c_bf16_compiled is None:
                self._c_bf16_compiled = compile_c_bf16_linear(self._c_bf16_lowering)
            return self._c_bf16_compiled
        return compile_c_bf16_linear(
            self._c_bf16_lowering,
            native=native,
            openmp=openmp,
            extra_flags=extra_flags,
        )

    @property
    def c_bf16(self) -> Any:
        """Compiled native-C AVX-512 BF16 / portable callable, if active."""
        if self._c_bf16_lowering is None:
            return None
        return self._get_c_bf16()

    def compile_c(
        self,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> Any:
        """Compile native-C BF16 lowering with explicit ISA/OpenMP flags."""
        if self._c_bf16_lowering is None:
            raise ValueError(
                f"{self.mp_schedule.name!r} has no native-C BF16 linear lowering"
            )
        return self._get_c_bf16(
            native=native, openmp=openmp, extra_flags=extra_flags
        )

    def _bind_arguments(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        if len(args) > len(self._param_order):
            raise TypeError(
                f"{self.mp_schedule.name} takes at most {len(self._param_order)} "
                f"positional argument(s), got {len(args)}"
            )
        bound = dict(zip(self._param_order, args, strict=False))
        for name, val in kwargs.items():
            if name in bound:
                raise TypeError(
                    f"{self.mp_schedule.name} got multiple values for argument {name!r}"
                )
            bound[name] = val
        return bound

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._c_bf16_lowering is not None:
            self.last_overflow_count = self.last_underflow_count = 0
            return self._get_c_bf16()(*args, **kwargs)

        bound = self._bind_arguments(args, kwargs)
        mp = self.mp_schedule
        spec = mp.spec

        if mp.is_direct_compiled and not mp.per_block_scale:
            all_match = True
            for name, val in bound.items():
                ptype = self._param_types.get(name)
                if ptype is None or not _is_floating_or_complex_param(ptype):
                    continue
                want_dt = _compiled_param_dtype(ptype)
                if isinstance(val, np.ndarray) and want_dt is not None:
                    if val.dtype != want_dt:
                        all_match = False
                        break
            if all_match:
                self.last_overflow_count = self.last_underflow_count = 0
                return self._compiled(**bound)

        call_kwargs: dict[str, Any] = {}
        writebacks: list[tuple[str, np.ndarray, np.ndarray]] = []
        overflow_total = underflow_total = 0

        for name, val in bound.items():
            ptype = self._param_types.get(name)
            want_dt = (
                _compiled_param_dtype(ptype)
                if ptype is not None and _is_floating_or_complex_param(ptype)
                else None
            )
            if want_dt is None:
                call_kwargs[name] = val
                continue
            is_written = name in self._writes
            is_read = name in self._reads or not is_written
            arr_spec = self._per_array_specs.get(name, spec)
            if isinstance(val, np.ndarray):
                if is_read:
                    q = quantize_tensor(val, arr_spec, per_box_scale=mp.per_block_scale)
                    overflow_total += int(np.sum(np.isinf(q)))
                    underflow_total += int(np.sum((val != 0) & (q == 0)))
                    work = np.ascontiguousarray(q, dtype=want_dt)
                else:
                    work = np.empty(val.shape, dtype=want_dt)
                call_kwargs[name] = work
                if is_written:
                    writebacks.append((name, val, work))
            else:
                q_scalar = quantize_tensor(
                    np.asarray(val), arr_spec, per_box_scale=False
                )
                call_kwargs[name] = want_dt.type(q_scalar.item())

        result = self._compiled(**call_kwargs)
        for name, caller_arr, work_arr in writebacks:
            arr_spec = self._per_array_specs.get(name, spec)
            q_out = quantize_tensor(
                work_arr, arr_spec, per_box_scale=mp.per_block_scale
            )
            overflow_total += int(np.sum(np.isinf(q_out)))
            underflow_total += int(np.sum((work_arr != 0) & (q_out == 0)))
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                caller_arr[...] = q_out.astype(caller_arr.dtype, copy=False)

        self.last_overflow_count = overflow_total
        self.last_underflow_count = underflow_total
        return result


@dataclass(frozen=True)
class MixedPrecisionSchedule:
    """Checked mixed-precision schedule produced by :func:`cast_precision`."""

    schedule: Any
    spec: PrecisionSpec
    storage_fmt: str
    accum_fmt: str
    per_block_scale: bool
    eps: float | None
    cond_est: float
    n: int
    estimated_error: float
    budget_ok: bool
    is_specialized: bool
    is_direct_compiled: bool
    complex_mode: bool
    fact: Any
    target: str
    warnings: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        src = getattr(self.schedule, "source", None)
        return getattr(src, "__name__", getattr(src, "qualname", "kernel"))

    def code(self) -> str:
        from loopty.backends.executor import emit_code

        return emit_code(self.schedule)

    def compiled(self, queue: Any = None) -> MixedPrecisionCompiled:
        return MixedPrecisionCompiled(self, self.schedule.compiled(queue), queue=queue)

    def summary(self) -> str:
        status = "OK" if self.budget_ok else "BUDGET EXCEEDED"
        lines = [
            f"### MixedPrecisionSchedule `{self.name}` ({status})",
            "",
            f"- **Format:** `{self.spec.name}` "
            f"(storage=`{self.storage_fmt}`, accum=`{self.accum_fmt}`)",
            f"- **Target:** `{self.target}` | **Specialized:** `{self.is_specialized}` "
            f"| **Per-Block Scale:** `{self.per_block_scale}`",
            f"- **Error Bound:** `{self.estimated_error:.3e}` "
            f"(eps=`{self.eps}`, cond_est=`{self.cond_est:.3e}`, n=`{self.n}`)",
            f"- **VRAM Savings vs FP64:** "
            f"`{self.spec.vram_savings_vs_fp64 * 100.0:.1f}%`",
        ]
        if self.warnings:
            lines.append("- **Warnings:** " + "; ".join(self.warnings))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "format": self.spec.name,
            "storage_fmt": self.storage_fmt,
            "accum_fmt": self.accum_fmt,
            "per_block_scale": self.per_block_scale,
            "eps": _json_float(self.eps) if self.eps is not None else None,
            "cond_est": _json_float(self.cond_est),
            "n": self.n,
            "estimated_error": _json_float(self.estimated_error),
            "budget_ok": self.budget_ok,
            "is_specialized": self.is_specialized,
            "is_direct_compiled": self.is_direct_compiled,
            "complex_mode": self.complex_mode,
            "target": self.target,
            **_fact_meta(self.fact),
            "warnings": list(self.warnings),
        }


def cast_precision(
    kernel_or_sched: Any,
    *,
    storage: str | PrecisionSpec | PrecisionPlan | type[np.generic] | np.dtype = "fp32",
    accum: str | PrecisionSpec | type[np.generic] | np.dtype | None = None,
    per_block_scale: bool = False,
    eps: float | None = None,
    cond_est: float = 1.0,
    n: int = 64,
    strict: bool = True,
    target: str | None = None,
    max_abs_est: float | None = None,
    error_model: Literal["worst_case", "rms"] = "worst_case",
) -> MixedPrecisionSchedule:
    """Transform a Loopty ``@kernel`` or ``Schedule`` into a checked
    :class:`MixedPrecisionSchedule`.
    """
    from loopty.schedule import Schedule

    _check_min_n(n)
    _check_pos_finite(cond_est, "cond_est")
    if eps is not None:
        _check_pos_finite(eps, "eps")

    complex_mode = _is_complex_spec(storage)
    base_spec = get_precision_spec(storage)
    accum_spec = _resolve_accum_spec(base_spec, accum)
    if accum is not None and accum_spec.storage_fmt != base_spec.accum_fmt:
        effective_spec = replace(
            base_spec,
            name=f"{base_spec.storage_fmt}_{accum_spec.storage_fmt}acc",
            accum_fmt=accum_spec.storage_fmt,
            accum_unit_roundoff=accum_spec.unit_roundoff,
            is_ieee=base_spec.is_ieee and accum_spec.is_ieee,
        )
    else:
        effective_spec = base_spec

    resolved_scale = bool(
        per_block_scale
        or effective_spec.is_block_scaled
        or (isinstance(storage, PrecisionPlan) and storage.per_box_scale)
    )
    if isinstance(kernel_or_sched, Schedule):
        base_sched, base_source = kernel_or_sched, kernel_or_sched.source
        resolved_target = (target or kernel_or_sched.target).strip().lower()
    elif hasattr(kernel_or_sched, "term") or hasattr(kernel_or_sched, "specialize"):
        base_sched, base_source = None, kernel_or_sched
        resolved_target = (target or "c").strip().lower()
    else:
        raise TypeError(
            "cast_precision expects a Loopty @kernel, @program, or Schedule, "
            f"got {type(kernel_or_sched).__name__}"
        )

    owner_name = getattr(
        base_source, "__name__", getattr(base_source, "qualname", "kernel")
    )
    estimated_error = effective_spec.error_bound(
        n=n, cond_est=cond_est, error_model=error_model
    )
    violation_reasons: list[str] = []
    if eps is not None and (
        cond_est * effective_spec.unit_roundoff > eps or estimated_error > eps
    ):
        rec = recommend_precision(
            eps, n=n, cond_est=cond_est, target=resolved_target, error_model=error_model
        )
        violation_reasons.append(
            f"precision {effective_spec.name} violates budget eps={eps:.3e}: "
            f"cond_est*u={cond_est * effective_spec.unit_roundoff:.3e}, "
            f"Higham bound ({error_model})={estimated_error:.3e} "
            f"(n={n}, cond_est={cond_est:.3e}); recommended: {rec.name}"
        )
    if (
        max_abs_est is not None
        and not resolved_scale
        and max_abs_est > 0.5 * effective_spec.max_val
    ):
        violation_reasons.append(
            f"max_abs_est={max_abs_est:.3e} exceeds safe dynamic range "
            f"0.5 * {effective_spec.max_val:.3e} for unscaled {effective_spec.name}; "
            "enable per_block_scale=True or promote storage precision"
        )

    budget_ok = not violation_reasons
    fact = _make_precision_budget_fact(
        owner=owner_name, spec=effective_spec, eps=eps, n=n, cond_est=cond_est,
        estimated_error=estimated_error, per_box_scale=resolved_scale,
        target=resolved_target, passed=budget_ok, error_model=error_model,
        detail=f"cast:{effective_spec.name}:{resolved_target}:{error_model}",
    )
    if not budget_ok and strict:
        raise PrecisionBudgetError(
            "; ".join(violation_reasons), spec=effective_spec,
            estimated_error=estimated_error, eps=eps, fact=fact,
        )

    if (
        effective_spec.storage_fmt == "fp16"
        and effective_spec.accum_fmt == "fp16"
        and resolved_target == "cuda"
        and not complex_mode
    ):
        compile_np_dtype: type[np.generic] = np.float16
    else:
        compile_np_dtype = _numpy_dtype_for_format(
            effective_spec.accum_fmt, complex_mode=complex_mode
        )

    bindings: dict[Any, Any] = {}
    for dt in getattr(base_source, "unbound_type_params", ()):
        if dt.kind in (None, "floating", "inexact", "signed"):
            if dt.kind == "floating" and complex_mode:
                raise TypeError(
                    f"cannot cast floating-only DType({dt.name!r}) to complex"
                )
            bindings[dt] = compile_np_dtype
        elif dt.kind == "complex":
            bindings[dt] = _numpy_dtype_for_format(
                effective_spec.accum_fmt, complex_mode=True
            )

    is_specialized = bool(bindings)
    if base_sched is not None:
        sched = base_sched.specialize(bindings) if bindings else base_sched
        if resolved_target != sched.target:
            sched = sched.retarget(resolved_target)
    else:
        src = base_source.specialize(bindings) if bindings else base_source
        sched = Schedule(src, target=resolved_target)

    is_direct_compiled = (
        is_specialized
        and not resolved_scale
        and effective_spec.storage_fmt == effective_spec.compute_fmt
        and effective_spec.storage_fmt == effective_spec.accum_fmt
        and effective_spec.storage_fmt in ("fp64", "fp32", "fp16")
    )
    return MixedPrecisionSchedule(
        schedule=sched, spec=effective_spec,
        storage_fmt=effective_spec.storage_fmt, accum_fmt=effective_spec.accum_fmt,
        per_block_scale=resolved_scale, eps=eps, cond_est=float(cond_est),
        n=int(n), estimated_error=estimated_error, budget_ok=budget_ok,
        is_specialized=is_specialized, is_direct_compiled=is_direct_compiled,
        complex_mode=complex_mode, fact=fact, target=resolved_target,
        warnings=tuple(violation_reasons),
    )


# }}}


# {{{ observability, tracing & debugging suite


def _json_float(value: float) -> float | str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


def _format_ulp_spacing(ref_abs: np.ndarray, spec: PrecisionSpec) -> np.ndarray:
    if spec.compute_fmt == "fp64":
        return np.spacing(ref_abs.astype(np.float64))
    if spec.compute_fmt == "fp32":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.spacing(ref_abs.astype(np.float32)).astype(np.float64)
    if spec.compute_fmt == "fp16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            clamped = np.minimum(ref_abs, spec.max_val).astype(np.float16)
            return np.maximum(
                np.spacing(clamped).astype(np.float64), spec.min_subnormal
            )
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.maximum(ref_abs, 1e-300)
        exp = np.where(ref_abs > 0.0, np.floor(np.log2(safe)), 0.0)
    normal_ulp = np.ldexp(
        np.ones_like(ref_abs), exp.astype(np.int32) - spec.mantissa_bits
    )
    return np.where(ref_abs < spec.min_normal, spec.min_subnormal, normal_ulp)


def _rel_l2_error(cand: np.ndarray, ref: np.ndarray) -> float:
    c, r = np.asarray(cand), np.asarray(ref)
    if np.any(~np.isfinite(c)):
        return math.inf
    dt = np.complex128 if (np.iscomplexobj(c) or np.iscomplexobj(r)) else np.float64
    c_f, r_f = c.astype(dt), r.astype(dt)
    diff_norm = float(np.linalg.norm((c_f - r_f).ravel()))
    ref_norm = float(np.linalg.norm(r_f.ravel()))
    return diff_norm if ref_norm == 0.0 else diff_norm / ref_norm


def _compute_err_amplification(
    stage_rel_err: float, incoming_rel_err: float, unit_roundoff: float
) -> float:
    if math.isinf(incoming_rel_err) or math.isnan(incoming_rel_err):
        return 1.0
    if math.isinf(stage_rel_err) or math.isnan(stage_rel_err):
        return math.inf
    return stage_rel_err / max(incoming_rel_err, unit_roundoff, 1e-16)


def _culprit_sort_key(st: StagePrecisionStats) -> tuple[int, float, float]:
    return (
        1 if math.isinf(st.err_amplification) else 0,
        0.0 if math.isnan(st.err_amplification) else st.err_amplification,
        0.0 if math.isnan(st.rel_l2_err) else st.rel_l2_err,
    )


@dataclass(frozen=True)
class StagePrecisionStats:
    """Per-stage, per-tensor telemetry captured by :class:`PrecisionTracer`."""

    stage_name: str
    tensor_name: str
    shape: tuple[int, ...]
    candidate_precision: str
    reference_precision: str
    max_abs: float
    min_nonzero_abs: float
    dynamic_range_decades: float
    n_elements: int
    n_nan: int
    n_inf: int
    n_subnormal: int
    n_overflow_risk: int
    n_underflow_to_zero: int
    rel_l2_err: float
    max_abs_err: float
    ulp_max: float
    incoming_rel_l2_err: float
    err_amplification: float
    recommendations: tuple[str, ...] = ()

    @property
    def has_nonfinite(self) -> bool:
        return self.n_nan > 0 or self.n_inf > 0

    def to_dict(self) -> dict[str, Any]:
        float_fields = (
            "max_abs", "min_nonzero_abs", "dynamic_range_decades",
            "rel_l2_err", "max_abs_err", "ulp_max",
            "incoming_rel_l2_err", "err_amplification",
        )
        plain_fields = (
            "stage_name", "tensor_name", "candidate_precision",
            "reference_precision", "n_elements", "n_nan", "n_inf",
            "n_subnormal", "n_overflow_risk", "n_underflow_to_zero",
        )
        out: dict[str, Any] = {k: getattr(self, k) for k in plain_fields}
        out["shape"] = list(self.shape)
        for k in float_fields:
            out[k] = _json_float(getattr(self, k))
        out["recommendations"] = list(self.recommendations)
        return out


@dataclass(frozen=True)
class PrecisionTraceReport:
    """Complete stage-by-stage mixed-precision diagnostic report."""

    candidate_precision: str
    reference_precision: str
    tol: float
    stages: tuple[StagePrecisionStats, ...]
    passed: bool
    culprit_stage: str | None
    recommendations: tuple[str, ...]
    diagnosis: str

    @property
    def culprit_stats(self) -> StagePrecisionStats | None:
        if self.culprit_stage is None:
            return None
        matches = [s for s in self.stages if s.stage_name == self.culprit_stage]
        return max(matches, key=_culprit_sort_key) if matches else None

    def stage_map(self) -> dict[str, StagePrecisionStats]:
        out: dict[str, StagePrecisionStats] = {}
        for st in self.stages:
            prev = out.get(st.stage_name)
            if prev is None or st.rel_l2_err > prev.rel_l2_err:
                out[st.stage_name] = st
        return out

    def summary(self) -> str:
        """Render a crisp Markdown table and culprit diagnosis."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"## Precision Trace Report: `{self.candidate_precision}` vs "
            f"`{self.reference_precision}` (tol=`{self.tol:.2e}`) — **{status}**",
            "",
            "| Stage | Tensor | Max Abs | Dyn Range (dec) | NaN/Inf | "
            "Ovfl Risk | Underflow | Rel L2 Err | Max Abs Err | ULP Max | "
            "Err Amp | Fixes |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | --- |",
        ]
        for st in self.stages:
            fixes = ", ".join(st.recommendations) if st.recommendations else "-"
            stage_label = (
                f"**{st.stage_name}**"
                if st.stage_name == self.culprit_stage
                else st.stage_name
            )
            lines.append(
                f"| {stage_label} | {st.tensor_name} | {_fmt_num(st.max_abs)} | "
                f"{_fmt_num(st.dynamic_range_decades, precision=2)} | "
                f"{st.n_nan}/{st.n_inf} | {st.n_overflow_risk} | "
                f"{st.n_underflow_to_zero} | {_fmt_num(st.rel_l2_err)} | "
                f"{_fmt_num(st.max_abs_err)} | {_fmt_num(st.ulp_max)} | "
                f"{_fmt_num(st.err_amplification, precision=2)}x | {fixes} |"
            )
        lines.append("")
        if self.culprit_stage is not None:
            lines.append(f"**Culprit Stage:** `{self.culprit_stage}`")
        lines.append(f"**Diagnosis:** {self.diagnosis}")
        if self.recommendations:
            lines.append(
                "**Recommended Fixes:** "
                + ", ".join(f"`{r}`" for r in self.recommendations)
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_precision": self.candidate_precision,
            "reference_precision": self.reference_precision,
            "tol": _json_float(self.tol),
            "passed": self.passed,
            "culprit_stage": self.culprit_stage,
            "recommendations": list(self.recommendations),
            "diagnosis": self.diagnosis,
            "stages": [st.to_dict() for st in self.stages],
        }


def _fmt_num(val: float, *, precision: int = 3) -> str:
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if val == 0.0:
        return "0"
    if abs(val) >= 1e4 or abs(val) < 1e-2:
        return f"{val:.{precision}e}"
    return f"{val:.{precision}f}"


class PrecisionTracer:
    """Stateful stage-by-stage mixed-precision telemetry collector."""

    def __init__(
        self,
        *,
        candidate_precision: str | PrecisionSpec | PrecisionPlan = "fp16_fp32acc",
        reference_precision: str | PrecisionSpec | PrecisionPlan = "fp64",
        tol: float = 1e-3,
        auto_suggest_scaling: bool = True,
        per_box_scale: bool = False,
        unscaled_fp8: bool = False,
    ) -> None:
        _check_pos_finite(tol, "tol")
        self.cand_spec = get_precision_spec(candidate_precision)
        self.ref_spec = get_precision_spec(reference_precision)
        self.tol = float(tol)
        self.auto_suggest_scaling = bool(auto_suggest_scaling)
        self.per_box_scale = bool(per_box_scale)
        self.unscaled_fp8 = bool(unscaled_fp8)
        self._records: list[StagePrecisionStats] = []
        self._last_err: float = self.cand_spec.unit_roundoff

    @property
    def records(self) -> tuple[StagePrecisionStats, ...]:
        return tuple(self._records)

    def _suggest_fixes(
        self,
        *,
        max_abs: float,
        dynamic_range_decades: float,
        n_nan: int,
        n_inf: int,
        n_overflow_risk: int,
        n_underflow_to_zero: int,
        rel_l2_err: float,
        err_amplification: float,
        incoming_rel_l2_err: float,
    ) -> tuple[str, ...]:
        spec = self.cand_spec
        fixes: list[str] = []
        range_issue = (
            n_inf > 0
            or n_overflow_risk > 0
            or (math.isfinite(max_abs) and max_abs > 0.5 * spec.max_val)
            or n_underflow_to_zero > 0
        )
        inherited_nonfinite = math.isinf(incoming_rel_l2_err)
        if (
            self.auto_suggest_scaling
            and range_issue
            and not inherited_nonfinite
            and (spec.exponent_bits <= 5 or spec.is_block_scaled)
            and not self.per_box_scale
        ):
            fixes.append("per_box_scale")

        fp32_u = PRECISION_SPECS["fp32"].unit_roundoff
        if spec.accum_unit_roundoff > fp32_u and (
            rel_l2_err > self.tol or err_amplification > 10.0
        ):
            fixes.append("use_fp32_accum")

        if (
            not inherited_nonfinite
            and (rel_l2_err > self.tol or n_nan > 0)
            and (
                err_amplification > 10.0
                or not range_issue
                or (
                    math.isfinite(dynamic_range_decades)
                    and dynamic_range_decades > spec.normal_dynamic_range_decades
                )
            )
        ):
            if spec.unit_roundoff > fp32_u:
                fixes.append("promote_stage_to_fp32")
            elif spec.name == "fp32":
                fixes.append("promote_stage_to_fp64")
        return tuple(dict.fromkeys(fixes))

    def record(
        self,
        stage_name: str,
        candidate_tensor: Any,
        reference_tensor: Any,
        *,
        tensor_name: str = "output",
        incoming_rel_l2_err: float | None = None,
        pre_quant_candidate: Any | None = None,
    ) -> StagePrecisionStats:
        """Record telemetry comparing ``candidate_tensor`` to ``reference_tensor``."""
        spec = self.cand_spec
        cand, ref = np.asarray(candidate_tensor), np.asarray(reference_tensor)
        if cand.shape != ref.shape:
            raise ValueError(
                f"stage {stage_name!r} tensor {tensor_name!r} shape mismatch: "
                f"candidate {cand.shape} vs reference {ref.shape}"
            )

        abs_cand = np.abs(cand).astype(np.float64, copy=False)
        abs_ref = np.abs(ref).astype(np.float64, copy=False)
        abs_pre = (
            np.abs(np.asarray(pre_quant_candidate)).astype(np.float64, copy=False)
            if pre_quant_candidate is not None
            else abs_cand
        )
        n_elements = int(cand.size)
        is_nan, is_inf = np.isnan(cand), np.isinf(cand)
        n_nan, n_inf = int(np.sum(is_nan)), int(np.sum(is_inf))
        finite_mask = np.isfinite(abs_cand)

        if n_elements == 0:
            max_abs = min_nonzero_abs = dyn_decades = 0.0
        elif n_inf > 0:
            max_abs = dyn_decades = math.inf
            nz = abs_cand[finite_mask & (abs_cand > 0.0)]
            min_nonzero_abs = float(np.min(nz)) if nz.size else 0.0
        elif np.any(finite_mask):
            finite_vals = abs_cand[finite_mask]
            max_abs = float(np.max(finite_vals))
            nz = finite_vals[finite_vals > 0.0]
            min_nonzero_abs = float(np.min(nz)) if nz.size else 0.0
            dyn_decades = (
                float(math.log10(max_abs / min_nonzero_abs))
                if (max_abs > 0.0 and min_nonzero_abs > 0.0)
                else 0.0
            )
        else:
            max_abs = dyn_decades = math.nan
            min_nonzero_abs = 0.0

        n_subnormal = int(
            np.sum(finite_mask & (abs_cand > 0.0) & (abs_cand < spec.min_normal))
        )
        if self.per_box_scale:
            overflow_risk_mask = is_inf
        else:
            thr = 0.5 * spec.max_val
            overflow_risk_mask = (
                is_inf
                | (np.isfinite(abs_cand) & (abs_cand > thr))
                | (np.isfinite(abs_pre) & (abs_pre > thr))
                | (np.isfinite(abs_ref) & (abs_ref > thr))
            )
        n_overflow_risk = int(np.sum(overflow_risk_mask))
        n_underflow_to_zero = int(np.sum((abs_ref > 0.0) & (abs_cand == 0.0)))

        rel_l2_err = _rel_l2_error(cand, ref)
        if n_nan > 0 or n_inf > 0:
            max_abs_err = ulp_max = math.inf
        elif n_elements == 0:
            max_abs_err = ulp_max = 0.0
        else:
            cmp_dt = (
                np.complex128
                if np.iscomplexobj(cand) or np.iscomplexobj(ref)
                else np.float64
            )
            diff_abs = np.abs(cand.astype(cmp_dt) - ref.astype(cmp_dt))
            max_abs_err = float(np.max(diff_abs))
            spacing = _format_ulp_spacing(abs_ref, spec)
            with np.errstate(divide="ignore", invalid="ignore"):
                ulps = np.where(spacing > 0.0, diff_abs / spacing, 0.0)
            ulp_max = float(np.max(ulps)) if ulps.size else 0.0

        inc_err = (
            self._last_err
            if incoming_rel_l2_err is None
            else float(incoming_rel_l2_err)
        )
        err_amp = _compute_err_amplification(rel_l2_err, inc_err, spec.unit_roundoff)
        recs = self._suggest_fixes(
            max_abs=max_abs, dynamic_range_decades=dyn_decades,
            n_nan=n_nan, n_inf=n_inf, n_overflow_risk=n_overflow_risk,
            n_underflow_to_zero=n_underflow_to_zero, rel_l2_err=rel_l2_err,
            err_amplification=err_amp, incoming_rel_l2_err=inc_err,
        )
        stats = StagePrecisionStats(
            stage_name=stage_name, tensor_name=tensor_name,
            shape=tuple(int(d) for d in cand.shape),
            candidate_precision=spec.name, reference_precision=self.ref_spec.name,
            max_abs=max_abs, min_nonzero_abs=min_nonzero_abs,
            dynamic_range_decades=dyn_decades, n_elements=n_elements,
            n_nan=n_nan, n_inf=n_inf, n_subnormal=n_subnormal,
            n_overflow_risk=n_overflow_risk,
            n_underflow_to_zero=n_underflow_to_zero, rel_l2_err=rel_l2_err,
            max_abs_err=max_abs_err, ulp_max=ulp_max,
            incoming_rel_l2_err=inc_err, err_amplification=err_amp,
            recommendations=recs,
        )
        self._records.append(stats)
        self._last_err = rel_l2_err
        return stats

    def report(self) -> PrecisionTraceReport:
        """Finalize telemetry into a :class:`PrecisionTraceReport`."""
        stages = tuple(self._records)
        passed = all(
            (not st.has_nonfinite) and st.rel_l2_err <= self.tol for st in stages
        )

        culprit_stage: str | None = None
        if not passed and stages:
            origin = [
                st
                for st in stages
                if st.has_nonfinite and math.isinf(st.err_amplification)
            ]
            if origin:
                culprit_stage = origin[0].stage_name
            else:
                failing = [
                    st for st in stages if st.has_nonfinite or st.rel_l2_err > self.tol
                ]
                culprit_stage = max(
                    failing or list(stages), key=_culprit_sort_key
                ).stage_name

        all_recs = tuple(dict.fromkeys(r for st in stages for r in st.recommendations))
        if passed:
            max_err = max((st.rel_l2_err for st in stages), default=0.0)
            diagnosis = (
                f"All {len(stages)} stage record(s) passed within tol={self.tol:.2e} "
                f"in {self.cand_spec.name} (worst rel_l2_err={max_err:.3e})."
            )
        else:
            culprit = next(
                (st for st in stages if st.stage_name == culprit_stage), None
            )
            if culprit is None:
                diagnosis = f"Trace failed tol={self.tol:.2e} in {self.cand_spec.name}."
            elif culprit.n_inf > 0 or culprit.n_overflow_risk > 0:
                diagnosis = (
                    f"Dynamic-range overflow detected at stage {culprit.stage_name!r} "
                    f"(tensor={culprit.tensor_name!r}, n_inf={culprit.n_inf}, "
                    f"n_overflow_risk={culprit.n_overflow_risk}, "
                    f"max_abs={_fmt_num(culprit.max_abs)}, "
                    f"format max={self.cand_spec.max_val:.1f})."
                )
            elif culprit.n_nan > 0:
                diagnosis = (
                    f"NaN generated at stage {culprit.stage_name!r} "
                    f"(tensor={culprit.tensor_name!r}, n_nan={culprit.n_nan})."
                )
            else:
                diagnosis = (
                    f"Accuracy collapsed at stage {culprit.stage_name!r} "
                    f"(tensor={culprit.tensor_name!r}, "
                    f"rel_l2_err={culprit.rel_l2_err:.3e} > tol={self.tol:.2e}, "
                    f"err_amplification={culprit.err_amplification:.2f}x)."
                )

        return PrecisionTraceReport(
            candidate_precision=self.cand_spec.name,
            reference_precision=self.ref_spec.name,
            tol=self.tol, stages=stages, passed=passed,
            culprit_stage=culprit_stage, recommendations=all_recs,
            diagnosis=diagnosis,
        )


def _map_state_tree(state: Any, leaf_fn: Callable[[Any], Any]) -> Any:
    if isinstance(state, Mapping):
        return {k: _map_state_tree(v, leaf_fn) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(_map_state_tree(v, leaf_fn) for v in state)
    if isinstance(state, list):
        return [_map_state_tree(v, leaf_fn) for v in state]
    return leaf_fn(state)


def _cast_state_to_dtype(state: Any, dtype: type[np.generic]) -> Any:
    def _cast_leaf(val: Any) -> Any:
        if isinstance(val, np.ndarray):
            if val.dtype.kind == "c":
                return val.astype(
                    np.complex128 if dtype is np.float64 else np.complex64, copy=True
                )
            return val.astype(dtype, copy=True) if val.dtype.kind == "f" else val.copy()
        return dtype(val) if isinstance(val, float | np.floating) else val

    return _map_state_tree(state, _cast_leaf)


def _quantize_state(
    state: Any,
    spec: PrecisionSpec,
    *,
    per_box_scale: bool,
    accum_dtype: type[np.generic],
    unscaled_fp8: bool = False,
) -> Any:
    def _quant_leaf(val: Any) -> Any:
        if not isinstance(val, np.ndarray):
            return val
        if val.dtype.kind not in ("f", "c"):
            return val.copy()
        q = quantize_tensor(
            val, spec, per_box_scale=per_box_scale, unscaled_fp8=unscaled_fp8
        )
        if q.dtype.kind == "c":
            return q.astype(
                np.complex128 if accum_dtype is np.float64 else np.complex64, copy=False
            )
        return q.astype(accum_dtype, copy=False)

    return _map_state_tree(state, _quant_leaf)


def _invoke_stage_callable(fn: Callable[..., Any], state: Any) -> Any:
    if isinstance(state, Mapping):
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            return fn(state)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        if len(params) == 1 and params[0].name not in state and not has_var_kw:
            return fn(state)
        kw_kinds = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        if params and all(
            p.name in state or p.default is not inspect.Parameter.empty
            for p in params
            if p.kind in kw_kinds
        ):
            call_kw = (
                dict(state)
                if has_var_kw
                else {p.name: state[p.name] for p in params if p.name in state}
            )
            return fn(**call_kw)
    return fn(state)


def _extract_named_tensors(obj: Any) -> list[tuple[str, np.ndarray]]:
    if isinstance(obj, np.ndarray):
        return [("output", obj)]
    if isinstance(obj, Mapping):
        return [(str(k), v) for k, v in obj.items() if isinstance(v, np.ndarray)]
    if isinstance(obj, tuple | list):
        return [
            (f"output_{i}", v)
            for i, v in enumerate(obj)
            if isinstance(v, np.ndarray)
        ]
    return [("output", np.asarray(obj))]


def _state_rel_l2_error(cand_state: Any, ref_state: Any) -> float:
    cand_t = dict(_extract_named_tensors(cand_state))
    errs = [
        _rel_l2_error(cand_t[name], ref_arr)
        for name, ref_arr in _extract_named_tensors(ref_state)
        if name in cand_t and ref_arr.dtype.kind in ("f", "c")
    ]
    return max(errs) if errs else 0.0


def _trace_loopty_pipeline(
    pipeline: Any,
    inputs: Mapping[str, Any],
    *,
    tracer: PrecisionTracer,
    unscaled_fp8: bool = False,
) -> PrecisionTraceReport:
    """Execute a Loopty :class:`~loopty.pipeline.Pipeline` stage-by-stage."""
    from loopty.ir.term import ArrType
    from loopty.pipeline.arena import (
        LoopStage,
        Stage,
        _binding_target,
        _eval_dim_expr,
        _stage_rw_params,
        _stage_term,
    )

    if not isinstance(inputs, Mapping):
        raise TypeError(
            "tracing a Loopty Pipeline requires a dict/Mapping of named inputs"
        )

    cand_spec, ref_spec = tracer.cand_spec, tracer.ref_spec
    ref_dtype = _numpy_dtype_for_format(ref_spec.accum_fmt)
    cand_accum_dtype = _numpy_dtype_for_format(cand_spec.accum_fmt)

    sizes: dict[str, int] = dict(getattr(pipeline, "size_hints", {}))
    for name, val in inputs.items():
        if isinstance(val, int | np.integer) and not isinstance(val, bool | np.bool_):
            sizes[name] = int(val)
        elif isinstance(val, np.ndarray):
            shape_expr = pipeline._buffer_shapes.get(name)
            if shape_expr and len(shape_expr) == val.ndim:
                for ax, dim_val in zip(shape_expr, val.shape, strict=True):
                    ax_name = getattr(ax, "name", ax if isinstance(ax, str) else None)
                    if ax_name and isinstance(ax_name, str) and ax_name.isidentifier():
                        sizes.setdefault(ax_name, int(dim_val))

    ref_bufs: dict[str, Any] = {}
    cand_bufs: dict[str, Any] = {}
    buf_errors: dict[str, float] = {}
    for name, val in inputs.items():
        if isinstance(val, np.ndarray):
            if val.dtype.kind in ("f", "c"):
                r_arr = _cast_state_to_dtype(val, ref_dtype)
                c_arr = _quantize_state(
                    val, cand_spec, per_box_scale=tracer.per_box_scale,
                    accum_dtype=cand_accum_dtype, unscaled_fp8=unscaled_fp8,
                )
                ref_bufs[name], cand_bufs[name] = r_arr, c_arr
                buf_errors[name] = _rel_l2_error(c_arr, r_arr)
            else:
                ref_bufs[name], cand_bufs[name], buf_errors[name] = (
                    val.copy(), val.copy(), 0.0
                )
        else:
            ref_bufs[name] = cand_bufs[name] = val

    all_bufs = (
        set(pipeline._buffer_shapes)
        | set(pipeline._output_specs)
        | set(pipeline._scratch_specs)
    )
    for bname in all_bufs:
        if bname in ref_bufs or pipeline._buffer_is_scalar.get(bname, False):
            continue
        shape_expr = pipeline._buffer_shapes.get(bname)
        if not shape_expr:
            continue
        shape = tuple(_eval_dim_expr(ax, sizes) for ax in shape_expr)
        dt = pipeline._buffer_dtypes.get(bname, np.dtype(np.float64))
        if dt.kind in ("f", "c"):
            ref_bufs[bname] = np.zeros(
                shape, dtype=np.complex128 if dt.kind == "c" else ref_dtype
            )
            cand_bufs[bname] = np.zeros(
                shape, dtype=np.complex64 if dt.kind == "c" else cand_accum_dtype
            )
        else:
            ref_bufs[bname] = np.zeros(shape, dtype=dt)
            cand_bufs[bname] = np.zeros(shape, dtype=dt)
        buf_errors[bname] = 0.0

    stage_counter = 0

    def _q_scalar(v: Any) -> Any:
        if not isinstance(v, float | np.floating):
            return v
        return float(
            quantize_tensor(
                np.asarray(v, dtype=np.float64), cand_spec, unscaled_fp8=unscaled_fp8
            ).item()
        )

    def _run_nodes(nodes: Sequence[Any], loop_env: dict[str, int]) -> None:
        nonlocal stage_counter
        for node in nodes:
            if isinstance(node, LoopStage):
                for it in range(_eval_dim_expr(node.count, {**sizes, **loop_env})):
                    _run_nodes(node.stages, {**loop_env, node.var: it})
                continue
            assert isinstance(node, Stage)
            term = _stage_term(node)
            reads, writes = _stage_rw_params(term)
            base_kern = getattr(node.schedule, "source", node.schedule)
            unbound = tuple(getattr(base_kern, "unbound_type_params", ()))
            if unbound:
                ref_kern = base_kern.specialize({dt: ref_dtype for dt in unbound})
                cand_kern = base_kern.specialize(
                    {dt: cand_accum_dtype for dt in unbound}
                )
            else:
                ref_kern = cand_kern = base_kern

            stage_label = node.name or getattr(
                base_kern, "__name__", f"stage_{stage_counter}"
            )
            if loop_env:
                suffix = ",".join(f"{k}={v}" for k, v in loop_env.items())
                stage_label = f"{stage_label}[{suffix}]"
            stage_counter += 1

            read_errs = [
                buf_errors[tb]
                for pname, ptype in term.params
                if pname in reads and isinstance(ptype, ArrType)
                for tb, _, _ in (_binding_target(node.args.get(pname, pname)),)
                if tb in buf_errors
            ]
            incoming_err = max(read_errs) if read_errs else cand_spec.unit_roundoff

            ref_call: dict[str, Any] = {}
            cand_call: dict[str, Any] = {}
            written_targets: list[tuple[str, str]] = []
            for pname, ptype in term.params:
                target_buf, _off, lit = _binding_target(node.args.get(pname, pname))
                if target_buf is None and lit is not None:
                    ref_call[pname] = lit
                    cand_call[pname] = _q_scalar(lit) if isinstance(lit, float) else lit
                    continue
                assert target_buf is not None
                if target_buf in loop_env:
                    ref_call[pname] = cand_call[pname] = loop_env[target_buf]
                    continue
                if isinstance(ptype, ArrType):
                    exp_dt = _compiled_param_dtype(ptype)
                    rv, cv = ref_bufs[target_buf], cand_bufs[target_buf]
                    ref_call[pname] = (
                        rv.astype(exp_dt, copy=True)
                        if exp_dt is not None and rv.dtype != exp_dt
                        else rv
                    )
                    cand_call[pname] = (
                        cv.astype(exp_dt, copy=True)
                        if exp_dt is not None and cv.dtype != exp_dt
                        else cv
                    )
                    if pname in writes:
                        written_targets.append((pname, target_buf))
                else:
                    ref_call[pname] = ref_bufs[target_buf]
                    cand_call[pname] = _q_scalar(cand_bufs[target_buf])

            ref_kern(**ref_call)
            cand_kern(**cand_call)
            for pname, target_buf in written_targets:
                r_out, c_pre = ref_call[pname], cand_call[pname]
                ref_bufs[target_buf] = r_out
                if r_out.dtype.kind not in ("f", "c"):
                    cand_bufs[target_buf] = c_pre
                    continue
                c_quant = quantize_tensor(
                    c_pre, cand_spec,
                    per_box_scale=tracer.per_box_scale, unscaled_fp8=unscaled_fp8,
                )
                cand_bufs[target_buf] = c_quant.astype(
                    np.complex64 if c_quant.dtype.kind == "c" else cand_accum_dtype,
                    copy=False,
                )
                st = tracer.record(
                    stage_label, c_quant, r_out, tensor_name=target_buf,
                    incoming_rel_l2_err=incoming_err, pre_quant_candidate=c_pre,
                )
                buf_errors[target_buf] = st.rel_l2_err

    _run_nodes(pipeline.stages, {})
    return tracer.report()


def trace_precision(
    stages_or_fn: Any,
    inputs: Any,
    *,
    candidate_precision: str | PrecisionSpec | PrecisionPlan = "fp16_fp32acc",
    reference_precision: str | PrecisionSpec | PrecisionPlan = "fp64",
    tol: float = 1e-3,
    auto_suggest_scaling: bool = True,
    per_box_scale: bool = False,
    unscaled_fp8: bool = False,
) -> PrecisionTraceReport:
    """Execute a multi-stage computation in reference & candidate precision and
    return stage-by-stage telemetry with exact culprit diagnosis.
    """
    tracer = PrecisionTracer(
        candidate_precision=candidate_precision,
        reference_precision=reference_precision,
        tol=tol,
        auto_suggest_scaling=auto_suggest_scaling,
        per_box_scale=per_box_scale,
        unscaled_fp8=unscaled_fp8,
    )
    if (
        type(stages_or_fn).__name__ == "Pipeline"
        and type(stages_or_fn).__module__.startswith("loopty")
    ):
        return _trace_loopty_pipeline(
            stages_or_fn, inputs, tracer=tracer, unscaled_fp8=unscaled_fp8
        )
    if (
        type(stages_or_fn).__name__ in ("Schedule", "Kernel")
        and type(stages_or_fn).__module__.startswith("loopty")
    ):
        return _trace_loopty_kernel_or_schedule(
            stages_or_fn, inputs, tracer=tracer, unscaled_fp8=unscaled_fp8
        )

    stage_list: list[tuple[str, Callable[..., Any]]]
    if callable(stages_or_fn):
        stage_list = [(getattr(stages_or_fn, "__name__", "stage_0"), stages_or_fn)]
    elif isinstance(stages_or_fn, Mapping):
        stage_list = [(str(k), v) for k, v in stages_or_fn.items()]
    elif isinstance(stages_or_fn, Sequence):
        stage_list = []
        for idx, item in enumerate(stages_or_fn):
            if isinstance(item, tuple) and len(item) == 2 and callable(item[1]):
                stage_list.append((str(item[0]), item[1]))
            elif callable(item):
                stage_list.append((getattr(item, "__name__", f"stage_{idx}"), item))
            else:
                raise TypeError(
                    f"expected (stage_name, callable) pair or callable at index {idx}, "
                    f"got {item!r}"
                )
    else:
        raise TypeError(
            "trace_precision expects a Pipeline, callable, dict of callables, or "
            f"list of (stage_name, callable) pairs, got {type(stages_or_fn).__name__}"
        )
    if not stage_list:
        raise ValueError("trace_precision requires at least one stage")

    cand_spec, ref_spec = tracer.cand_spec, tracer.ref_spec
    ref_dtype = _numpy_dtype_for_format(ref_spec.accum_fmt)
    cand_accum_dtype = _numpy_dtype_for_format(cand_spec.accum_fmt)
    ref_state = _cast_state_to_dtype(inputs, ref_dtype)
    cand_state = _quantize_state(
        inputs, cand_spec, per_box_scale=per_box_scale,
        accum_dtype=cand_accum_dtype, unscaled_fp8=unscaled_fp8,
    )
    incoming_err = _state_rel_l2_error(cand_state, ref_state)

    for stage_name, fn in stage_list:
        ref_out = _invoke_stage_callable(fn, ref_state)
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            cand_pre = _invoke_stage_callable(fn, cand_state)
        cand_out = _quantize_state(
            cand_pre, cand_spec, per_box_scale=per_box_scale,
            accum_dtype=cand_accum_dtype, unscaled_fp8=unscaled_fp8,
        )
        cand_pre_map = dict(_extract_named_tensors(cand_pre))
        cand_out_map = dict(_extract_named_tensors(cand_out))

        stage_errs: list[float] = []
        for tname, ref_arr in _extract_named_tensors(ref_out):
            if tname not in cand_out_map:
                continue
            st = tracer.record(
                stage_name, cand_out_map[tname], ref_arr, tensor_name=tname,
                incoming_rel_l2_err=incoming_err,
                pre_quant_candidate=cand_pre_map.get(tname),
            )
            stage_errs.append(st.rel_l2_err)

        if isinstance(ref_state, Mapping) and isinstance(ref_out, Mapping):
            ref_state = {**ref_state, **ref_out}
            cand_state = {**cand_state, **cand_out}
        else:
            ref_state, cand_state = ref_out, cand_out
        incoming_err = max(stage_errs) if stage_errs else incoming_err

    return tracer.report()


# }}}


# {{{ checked Schedule.precision(...) & Pipeline.precision(...) transforms


@dataclass(frozen=True)
class StagePrecisionReport:
    """Certified precision, dynamic-range, and error-budget report for one stage."""

    stage_name: str
    storage_fmt: str
    accum_fmt: str
    array_formats: dict[str, str]
    reduction_length: int
    has_reduction: bool
    peak_dynamic_range: float | None
    min_nonzero_abs: float | None
    certified_error_bound: float
    tol: float | None
    cond_est: float
    error_model: Literal["worst_case", "rms"]
    passed: bool
    per_block_scale: bool
    memory_savings_vs_fp64: float
    bandwidth_compression_ratio: float
    facts: tuple[Any, ...] = ()
    warnings: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "storage_fmt": self.storage_fmt,
            "accum_fmt": self.accum_fmt,
            "array_formats": dict(self.array_formats),
            "reduction_length": self.reduction_length,
            "has_reduction": self.has_reduction,
            "peak_dynamic_range": (
                _json_float(self.peak_dynamic_range)
                if self.peak_dynamic_range is not None
                else None
            ),
            "min_nonzero_abs": (
                _json_float(self.min_nonzero_abs)
                if self.min_nonzero_abs is not None
                else None
            ),
            "certified_error_bound": _json_float(self.certified_error_bound),
            "tol": _json_float(self.tol) if self.tol is not None else None,
            "cond_est": _json_float(self.cond_est),
            "error_model": self.error_model,
            "passed": self.passed,
            "per_block_scale": self.per_block_scale,
            "memory_savings_vs_fp64": _json_float(self.memory_savings_vs_fp64),
            "bandwidth_compression_ratio": _json_float(
                self.bandwidth_compression_ratio
            ),
            "facts": [_fact_meta(f) for f in self.facts],
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
        }


@dataclass(frozen=True)
class PrecisionReport:
    """Structured precision & error-budget report for a Schedule or Pipeline."""

    name: str
    target: str
    stages: tuple[StagePrecisionReport, ...]
    tol: float | None
    passed: bool
    worst_error_bound: float
    peak_dynamic_range: float | None
    memory_savings_vs_fp64: float
    bandwidth_compression_ratio: float
    facts: tuple[Any, ...] = ()
    warnings: tuple[str, ...] = ()
    recommendations: tuple[str, ...] = ()

    @property
    def storage_fmt(self) -> str:
        if not self.stages:
            return "fp64"
        fmts = {st.storage_fmt for st in self.stages}
        return next(iter(fmts)) if len(fmts) == 1 else "mixed"

    @property
    def accum_fmt(self) -> str:
        if not self.stages:
            return "fp64"
        fmts = {st.accum_fmt for st in self.stages}
        return next(iter(fmts)) if len(fmts) == 1 else "mixed"

    def stage_map(self) -> dict[str, StagePrecisionReport]:
        return {st.stage_name: st for st in self.stages}

    def summary(self) -> str:
        """Render a Markdown precision attribution table and formal verdict."""
        verdict = "VERIFIED" if self.passed else "REFUTED"
        tol_str = f"`{self.tol:.2e}`" if self.tol is not None else "`unconstrained`"
        lines = [
            f"## Precision Report: `{self.name}` (target=`{self.target}`, "
            f"tol={tol_str}) — **{verdict}**",
            "",
            "| Stage | Storage | Accum | Red Len | Peak |x| | Certified Err | "
            "Tol | Mem Savings vs FP64 | Status |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for st in self.stages:
            peak = (
                _fmt_num(st.peak_dynamic_range)
                if st.peak_dynamic_range is not None
                else "-"
            )
            st_tol = _fmt_num(st.tol) if st.tol is not None else "-"
            status_str = "PASS" if st.passed else "FAIL"
            lines.append(
                f"| {st.stage_name} | `{st.storage_fmt}` | `{st.accum_fmt}` | "
                f"{st.reduction_length} | {peak} | "
                f"{_fmt_num(st.certified_error_bound)} | {st_tol} | "
                f"{st.memory_savings_vs_fp64 * 100.0:.1f}% "
                f"({st.bandwidth_compression_ratio:.2f}x) | {status_str} |"
            )
        lines.append("")
        lines.append(
            f"**Summary:** worst certified error = "
            f"`{_fmt_num(self.worst_error_bound)}`, "
            f"avg memory/bandwidth savings vs FP64 = "
            f"`{self.memory_savings_vs_fp64 * 100.0:.1f}%` "
            f"(`{self.bandwidth_compression_ratio:.2f}x`), "
            f"discharged facts = `{len(self.facts)}`."
        )
        if self.warnings:
            lines.append("**Warnings:** " + "; ".join(self.warnings))
        if self.recommendations:
            lines.append(
                "**Recommendations:** "
                + ", ".join(f"`{r}`" for r in self.recommendations)
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "storage_fmt": self.storage_fmt,
            "accum_fmt": self.accum_fmt,
            "tol": _json_float(self.tol) if self.tol is not None else None,
            "passed": self.passed,
            "worst_error_bound": _json_float(self.worst_error_bound),
            "peak_dynamic_range": (
                _json_float(self.peak_dynamic_range)
                if self.peak_dynamic_range is not None
                else None
            ),
            "memory_savings_vs_fp64": _json_float(self.memory_savings_vs_fp64),
            "bandwidth_compression_ratio": _json_float(
                self.bandwidth_compression_ratio
            ),
            "stages": [st.to_dict() for st in self.stages],
            "facts": [_fact_meta(f) for f in self.facts],
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
        }


def _trace_loopty_kernel_or_schedule(
    obj: Any,
    inputs: Any,
    *,
    tracer: PrecisionTracer,
    unscaled_fp8: bool = False,
) -> PrecisionTraceReport:
    """Trace a Loopty ``@kernel`` or ``Schedule`` in ref and candidate precision."""
    if not isinstance(inputs, Mapping):
        raise TypeError(
            "tracing a Loopty Kernel or Schedule requires a dict/Mapping of inputs"
        )
    base_kern = getattr(obj, "source", obj)
    term = base_kern.term
    reads, writes, param_types = _extract_param_rw(term)
    cand_spec, ref_spec = tracer.cand_spec, tracer.ref_spec
    ref_dtype = _numpy_dtype_for_format(ref_spec.accum_fmt)
    cand_accum_dtype = _numpy_dtype_for_format(cand_spec.accum_fmt)

    if hasattr(base_kern, "refine_precision"):
        ref_kern = base_kern.refine_precision(ref_dtype)
        cand_kern = base_kern.refine_precision(cand_accum_dtype)
    elif getattr(base_kern, "unbound_type_params", ()):
        unbound = base_kern.unbound_type_params
        ref_kern = base_kern.specialize({dt: ref_dtype for dt in unbound})
        cand_kern = base_kern.specialize({dt: cand_accum_dtype for dt in unbound})
    else:
        ref_kern = cand_kern = base_kern

    ref_call: dict[str, Any] = {}
    cand_call: dict[str, Any] = {}
    in_errs: list[float] = []
    for name, val in inputs.items():
        ptype = param_types.get(name)
        is_fp = ptype is not None and _is_floating_or_complex_param(ptype)
        if isinstance(val, np.ndarray):
            if is_fp or val.dtype.kind in ("f", "c"):
                r_arr = _cast_state_to_dtype(val, ref_dtype)
                c_arr = _quantize_state(
                    val,
                    cand_spec,
                    per_box_scale=tracer.per_box_scale,
                    accum_dtype=cand_accum_dtype,
                    unscaled_fp8=unscaled_fp8,
                )
                ref_call[name], cand_call[name] = r_arr, c_arr
                if name in reads:
                    in_errs.append(_rel_l2_error(c_arr, r_arr))
            else:
                ref_call[name], cand_call[name] = val.copy(), val.copy()
        elif isinstance(val, float | np.floating):
            ref_call[name] = ref_dtype(val)
            q_s = quantize_tensor(
                np.asarray(val, dtype=np.float64), cand_spec, unscaled_fp8=unscaled_fp8
            )
            cand_call[name] = cand_accum_dtype(q_s.item())
        else:
            ref_call[name] = cand_call[name] = val

    ref_kern(**ref_call)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        cand_kern(**cand_call)

    stage_name = getattr(base_kern, "__name__", term.name)
    incoming_err = max(in_errs) if in_errs else cand_spec.unit_roundoff
    for name in sorted(writes):
        if name not in ref_call or not isinstance(ref_call[name], np.ndarray):
            continue
        r_out, c_pre = ref_call[name], cand_call[name]
        if r_out.dtype.kind not in ("f", "c"):
            continue
        c_quant = quantize_tensor(
            c_pre,
            cand_spec,
            per_box_scale=tracer.per_box_scale,
            unscaled_fp8=unscaled_fp8,
        )
        tracer.record(
            stage_name,
            c_quant,
            r_out,
            tensor_name=name,
            incoming_rel_l2_err=incoming_err,
            pre_quant_candidate=c_pre,
        )
    return tracer.report()


# {{{ term reduction analysis & interval dynamic-range propagation


def _parse_bound_entry(
    val: Any, *, label: str = "bounds"
) -> tuple[float, float, float | None]:
    """Normalize a bound spec into ``(lo, hi, min_nonzero_abs)``."""
    if isinstance(val, bool):
        raise TypeError(f"{label} cannot be bool")
    if isinstance(val, int | float | Fraction | np.number):
        m = float(val)
        if not math.isfinite(m) or m < 0.0:
            raise ValueError(f"{label} scalar magnitude must be finite >= 0, got {val}")
        return -m, m, None
    if isinstance(val, tuple | list) and len(val) == 2:
        lo, hi = float(val[0]), float(val[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(
                f"{label} interval (lo, hi) must satisfy lo <= hi, got {val}"
            )
        min_nz: float | None = None
        if lo > 0.0:
            min_nz = lo
        elif hi < 0.0:
            min_nz = abs(hi)
        return lo, hi, min_nz
    if isinstance(val, Mapping):
        if "lo" in val and "hi" in val:
            lo, hi = float(val["lo"]), float(val["hi"])
            if lo > hi:
                raise ValueError(f"{label}: lo ({lo}) > hi ({hi})")
            min_nz = (
                float(val["min_nonzero_abs"])
                if val.get("min_nonzero_abs") is not None
                else (lo if lo > 0 else (abs(hi) if hi < 0 else None))
            )
            return lo, hi, min_nz
        if "max_abs" in val:
            m = float(val["max_abs"])
            if not math.isfinite(m) or m < 0.0:
                raise ValueError(f"{label}.max_abs must be finite >= 0, got {m}")
            min_nz = (
                float(val["min_nonzero_abs"])
                if val.get("min_nonzero_abs") is not None
                else None
            )
            return -m, m, min_nz
    raise TypeError(
        f"unsupported {label} specification {val!r}; expected float max_abs, "
        "(lo, hi) interval, or dict with max_abs/lo/hi"
    )


def _normalize_term_bounds(
    bounds: Any,
    floating_names: Sequence[str],
) -> dict[str, tuple[float, float, float | None]]:
    """Map floating parameter names to normalized ``(lo, hi, min_nonzero_abs)``."""
    if bounds is None:
        return {}
    if isinstance(bounds, Mapping) and not (
        {"max_abs", "lo", "hi", "min_nonzero_abs"} & set(bounds)
    ):
        out: dict[str, tuple[float, float, float | None]] = {}
        default_entry = (
            _parse_bound_entry(bounds["*"], label="bounds['*']")
            if "*" in bounds
            else (
                _parse_bound_entry(bounds["default"], label="bounds['default']")
                if "default" in bounds
                else None
            )
        )
        for name in floating_names:
            if name in bounds:
                out[name] = _parse_bound_entry(bounds[name], label=f"bounds[{name!r}]")
            elif default_entry is not None:
                out[name] = default_entry
        for k, v in bounds.items():
            if k not in ("*", "default") and k not in out:
                out[k] = _parse_bound_entry(v, label=f"bounds[{k!r}]")
        return out
    entry = _parse_bound_entry(bounds)
    return {name: entry for name in floating_names}


def _isl_reduction_trip_count(
    red: Any, sizes: Mapping[str, int]
) -> int | None:
    """Compute concrete reduction trip count from ``red.domain`` + ``sizes``."""
    try:
        import islpy as isl
    except ImportError:
        return None
    dom = red.domain
    if dom is None:
        return None
    try:
        n_params = dom.dim(isl.dim_type.param)
        for i in range(n_params):
            pname = dom.get_dim_name(isl.dim_type.param, i)
            if pname in sizes:
                val = isl.Val.int_from_si(dom.get_ctx(), int(sizes[pname]))
                dom = dom.fix_val(isl.dim_type.param, i, val)
        red_inames = set(getattr(red, "inames", ()))
        n_set = dom.dim(isl.dim_type.set)
        total = 1
        found_any = False
        for d in range(n_set):
            dname = dom.get_dim_name(isl.dim_type.set, d)
            if red_inames and dname not in red_inames:
                continue
            found_any = True
            # Project to dim d to get constant bounds
            proj = dom
            if d + 1 < n_set:
                proj = proj.project_out(isl.dim_type.set, d + 1, n_set - (d + 1))
            if d > 0:
                proj = proj.project_out(isl.dim_type.set, 0, d)
            lo_pw = proj.dim_min(0)
            hi_pw = proj.dim_max(0)
            pieces_lo: list[int] = []
            pieces_hi: list[int] = []
            lo_pw.foreach_piece(
                lambda _s, aff: pieces_lo.append(
                    int(aff.get_constant_val().to_python())
                )
                if aff.is_cst()
                else None
            )
            hi_pw.foreach_piece(
                lambda _s, aff: pieces_hi.append(
                    int(aff.get_constant_val().to_python())
                )
                if aff.is_cst()
                else None
            )
            if not pieces_lo or not pieces_hi:
                return None
            span = max(0, max(pieces_hi) - min(pieces_lo) + 1)
            total *= span
        if not found_any:
            return None
        return max(1, total) if total > 0 else 1
    except Exception:  # noqa: BLE001
        return None


def _analyze_term_reductions(
    term: Any,
    *,
    sizes: Mapping[str, int] | None = None,
    reduction_len: int | None = None,
) -> tuple[bool, int]:
    """Return ``(has_floating_sum_reduction, max_reduction_length)`` for ``term``."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, ArrType, Reduction

    arr_types = {
        n: t for n, t in (*term.params, *term.temporaries) if isinstance(t, ArrType)
    }
    size_map = dict(sizes or {})
    has_red = False
    max_k = 1

    def _is_float_arr(name: str) -> bool:
        typ = arr_types.get(name)
        if typ is None:
            return False
        return _is_floating_or_complex_param(typ)

    for stmt in term.stmts:
        assignee_fp = _is_float_arr(stmt.assignee.array)
        stack: list[Any] = [stmt.expr]
        while stack:
            node = stack.pop()
            if isinstance(node, Reduction):
                if node.op == "sum" and assignee_fp:
                    has_red = True
                    if reduction_len is not None:
                        k_val = int(reduction_len)
                    else:
                        inferred = _isl_reduction_trip_count(node, size_map)
                        k_val = inferred if inferred is not None else 64
                    max_k = max(max_k, k_val)
                stack.append(node.body)
            elif isinstance(node, Access):
                continue
            elif isinstance(node, tuple | list):
                stack.extend(node)
            elif isinstance(node, prim.ExpressionNode):
                from loopty.ir.description import fast_init_args

                stack.extend(fast_init_args(node))
        if stmt.kind == "accumulate" and assignee_fp:
            has_red = True
            if reduction_len is not None:
                max_k = max(max_k, int(reduction_len))
            else:
                max_k = max(max_k, 64)

    return has_red, (max_k if has_red else 1)


def _interval_hull(
    a: tuple[float, float, float | None] | None,
    b: tuple[float, float, float | None] | None,
) -> tuple[float, float, float | None] | None:
    if a is None:
        return b
    if b is None:
        return a
    lo = min(a[0], b[0])
    hi = max(a[1], b[1])
    if a[2] is not None and b[2] is not None:
        mnz: float | None = min(a[2], b[2])
    else:
        mnz = lo if lo > 0.0 else (abs(hi) if hi < 0.0 else None)
    return lo, hi, mnz


def _expr_array_name(expr: Any) -> str | None:
    import pymbolic.primitives as prim

    from loopty.ir.term import Access

    if isinstance(expr, Access):
        return expr.array
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        return expr.aggregate.name
    return None


def _is_negated_array(expr: Any) -> str | None:
    import pymbolic.primitives as prim

    if isinstance(expr, prim.Product) and len(expr.children) == 2:
        c0, c1 = expr.children
        if isinstance(c0, int | float | np.number) and float(c0) == -1.0:
            return _expr_array_name(c1)
        if isinstance(c1, int | float | np.number) and float(c1) == -1.0:
            return _expr_array_name(c0)
    return None


def _eval_interval(
    expr: Any,
    env: Mapping[str, tuple[float, float, float | None]],
    *,
    sizes: Mapping[str, int],
    reduction_len: int | None,
    max_of: Mapping[str, str] | None = None,
    unit_peak_arrays: frozenset[str] = frozenset(),
) -> tuple[float, float, float | None] | None:
    """Conservative interval arithmetic evaluator over Loopty ``Term`` expressions."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, Reduction

    if isinstance(expr, bool | np.bool_):
        return None
    if isinstance(expr, int | float | np.number):
        v = float(expr)
        return (v, v, abs(v) if v != 0.0 else None)
    if isinstance(expr, Access):
        return env.get(expr.array)
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        return env.get(expr.aggregate.name)
    if isinstance(expr, prim.Variable):
        return env.get(expr.name)
    if isinstance(expr, Reduction):
        inner = _eval_interval(
            expr.body,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if inner is None:
            return None
        lo, hi, _mnz = inner
        if expr.op in ("max", "min"):
            return inner
        if expr.op == "sum":
            k_val = (
                int(reduction_len)
                if reduction_len is not None
                else (_isl_reduction_trip_count(expr, sizes) or 64)
            )
            body_arr = _expr_array_name(expr.body)
            lo_sum = lo * k_val
            if body_arr is not None and body_arr in unit_peak_arrays:
                # Shifted softmax exp(x - max(x)) achieves 1.0 at the argmax
                lo_sum = max(lo_sum, 1.0)
            mnz = lo_sum if lo_sum > 0.0 else None
            return (lo_sum, hi * k_val, mnz)
        return None
    if isinstance(expr, prim.Sum):
        lo_s = hi_s = 0.0
        for child in expr.children:
            iv = _eval_interval(
                child,
                env,
                sizes=sizes,
                reduction_len=reduction_len,
                max_of=max_of,
                unit_peak_arrays=unit_peak_arrays,
            )
            if iv is None:
                return None
            lo_s += iv[0]
            hi_s += iv[1]
        # Exact identity: x - reduce_max(x) <= 0 (shifted softmax / log-sum-exp)
        if max_of and len(expr.children) == 2:
            a0 = _expr_array_name(expr.children[0])
            b1 = _is_negated_array(expr.children[1])
            a1 = _expr_array_name(expr.children[1])
            b0 = _is_negated_array(expr.children[0])
            if (a0 and b1 and max_of.get(b1) == a0) or (
                a1 and b0 and max_of.get(b0) == a1
            ):
                hi_s = min(hi_s, 0.0)
        mnz = lo_s if lo_s > 0.0 else (abs(hi_s) if hi_s < 0.0 else None)
        return (lo_s, hi_s, mnz)
    if isinstance(expr, prim.Product):
        lo_p = hi_p = 1.0
        for child in expr.children:
            iv = _eval_interval(
                child,
                env,
                sizes=sizes,
                reduction_len=reduction_len,
                max_of=max_of,
                unit_peak_arrays=unit_peak_arrays,
            )
            if iv is None:
                return None
            cands = (lo_p * iv[0], lo_p * iv[1], hi_p * iv[0], hi_p * iv[1])
            lo_p, hi_p = min(cands), max(cands)
        mnz = lo_p if lo_p > 0.0 else (abs(hi_p) if hi_p < 0.0 else None)
        return (lo_p, hi_p, mnz)
    if isinstance(expr, prim.Quotient):
        num = _eval_interval(
            expr.numerator,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        den = _eval_interval(
            expr.denominator,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if num is None or den is None:
            return None
        if den[0] <= 0.0 <= den[1]:
            return None
        cands = (
            num[0] / den[0], num[0] / den[1], num[1] / den[0], num[1] / den[1]
        )
        lo_q, hi_q = min(cands), max(cands)
        mnz = lo_q if lo_q > 0.0 else (abs(hi_q) if hi_q < 0.0 else None)
        return (lo_q, hi_q, mnz)
    if isinstance(expr, prim.If):
        t_iv = _eval_interval(
            expr.then,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        e_iv = _eval_interval(
            expr.else_,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        return _interval_hull(t_iv, e_iv)
    if isinstance(expr, prim.Call) and isinstance(expr.function, prim.Variable):
        fname = expr.function.name
        if not expr.parameters:
            return None
        a0 = _eval_interval(
            expr.parameters[0],
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if a0 is None:
            return None
        if fname == "exp":
            lo_e = math.exp(max(a0[0], -700.0))
            hi_e = math.inf if a0[1] > 709.0 else math.exp(a0[1])
            return (lo_e, hi_e, None)
        if fname == "tanh":
            return (math.tanh(a0[0]), math.tanh(a0[1]), None)
        if fname == "sqrt":
            lo_r = math.sqrt(max(0.0, a0[0]))
            hi_r = math.sqrt(max(0.0, a0[1]))
            return (lo_r, hi_r, lo_r if lo_r > 0.0 else None)
        if fname in ("abs", "fabs"):
            lo_a = 0.0 if (a0[0] <= 0.0 <= a0[1]) else min(abs(a0[0]), abs(a0[1]))
            hi_a = max(abs(a0[0]), abs(a0[1]))
            return (lo_a, hi_a, lo_a if lo_a > 0.0 else None)
        if fname in ("fmax", "fmin") and len(expr.parameters) == 2:
            a1 = _eval_interval(
                expr.parameters[1],
                env,
                sizes=sizes,
                reduction_len=reduction_len,
                max_of=max_of,
                unit_peak_arrays=unit_peak_arrays,
            )
            if a1 is None:
                return None
            if fname == "fmax":
                lo_m, hi_m = max(a0[0], a1[0]), max(a0[1], a1[1])
            else:
                lo_m, hi_m = min(a0[0], a1[0]), min(a0[1], a1[1])
            mnz = lo_m if lo_m > 0.0 else (abs(hi_m) if hi_m < 0.0 else None)
            return (lo_m, hi_m, mnz)
    if type(expr).__name__ == "Abs":
        op = getattr(expr, "operand", getattr(expr, "child", None))
        a0 = _eval_interval(
            op,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=unit_peak_arrays,
        )
        if a0 is None:
            return None
        lo_a = 0.0 if (a0[0] <= 0.0 <= a0[1]) else min(abs(a0[0]), abs(a0[1]))
        hi_a = max(abs(a0[0]), abs(a0[1]))
        return (lo_a, hi_a, lo_a if lo_a > 0.0 else None)
    return None


def _propagate_term_bounds(
    term: Any,
    init_bounds: Mapping[str, tuple[float, float, float | None]],
    *,
    sizes: Mapping[str, int],
    reduction_len: int | None,
) -> dict[str, tuple[float, float, float | None]]:
    """Propagate conservative value intervals through statements of ``term``."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    env = dict(init_bounds)
    if not env:
        return env
    max_of: dict[str, str] = {}
    unit_peak: set[str] = set()
    for stmt in term.stmts:
        arr = stmt.assignee.array
        if isinstance(stmt.expr, Reduction) and stmt.expr.op == "max":
            src = _expr_array_name(stmt.expr.body)
            if src is not None:
                max_of[arr] = src
        iv = _eval_interval(
            stmt.expr,
            env,
            sizes=sizes,
            reduction_len=reduction_len,
            max_of=max_of,
            unit_peak_arrays=frozenset(unit_peak),
        )
        if (
            isinstance(stmt.expr, prim.Call)
            and isinstance(stmt.expr.function, prim.Variable)
            and stmt.expr.function.name == "exp"
            and iv is not None
            and iv[1] == 1.0
        ):
            unit_peak.add(arr)
        if iv is not None:
            if arr in init_bounds:
                env[arr] = _interval_hull(env[arr], iv) or iv
            else:
                env[arr] = _interval_hull(env.get(arr), iv) or iv
    return env


# }}}


def _resolve_array_specs(
    term: Any,
    spec: Any,
    accum: Any,
) -> tuple[dict[str, PrecisionSpec], PrecisionSpec, PrecisionSpec]:
    """Resolve uniform or per-array ``spec`` and ``accum`` into ``PrecisionSpec``s."""
    floating_names = [
        name
        for name, typ in (*term.params, *term.temporaries)
        if _is_floating_or_complex_param(typ)
    ]
    all_names = {name for name, _ in (*term.params, *term.temporaries)}

    if isinstance(spec, Mapping):
        default_raw = spec.get("*", spec.get("default"))
        explicit_specs: dict[str, PrecisionSpec] = {}
        for k, v in spec.items():
            if k in ("*", "default"):
                continue
            if k not in all_names:
                raise KeyError(
                    f"kernel {term.name!r} has no parameter or local array {k!r}; "
                    f"known names: {', '.join(sorted(all_names))}"
                )
            if k not in floating_names:
                raise TypeError(
                    f"cannot set floating precision for non-floating array/param "
                    f"{k!r} in {term.name!r}"
                )
            explicit_specs[k] = get_precision_spec(v)
        if default_raw is not None:
            fallback = get_precision_spec(default_raw)
        elif explicit_specs:
            # Default unmentioned floating arrays/locals to widest declared format
            fallback = max(
                explicit_specs.values(), key=lambda s: (s.storage_bits, s.mantissa_bits)
            )
        else:
            fallback = PRECISION_SPECS["fp32"]
        arr_specs = {
            name: explicit_specs.get(name, fallback) for name in floating_names
        }
        # Representative primary storage spec: narrowest input/storage format
        primary_spec = (
            min(arr_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
            if arr_specs
            else fallback
        )
    else:
        primary_spec = get_precision_spec(spec)
        arr_specs = {name: primary_spec for name in floating_names}

    accum_spec = _resolve_accum_spec(primary_spec, accum)
    return arr_specs, primary_spec, accum_spec


def _verify_stage_precision(
    *,
    owner: str,
    term: Any,
    arr_specs: Mapping[str, PrecisionSpec],
    primary_spec: PrecisionSpec,
    accum_spec: PrecisionSpec,
    target: str,
    bounds: Any,
    tol: float | None,
    sizes: Mapping[str, int],
    reduction_len: int | None,
    cond_est: float,
    per_block_scale: bool,
    error_model: Literal["worst_case", "rms"],
) -> tuple[
    StagePrecisionReport,
    list[str],
    dict[str, tuple[float, float, float | None]],
]:
    """Discharge dynamic-range, accumulator-width, and Higham error-bound facts."""
    from lanky.ledger import Status

    _check_pos_finite(cond_est, "cond_est")
    if tol is not None:
        _check_pos_finite(tol, "tol")
    if error_model not in ("worst_case", "rms"):
        raise ValueError(
            f"unknown error_model {error_model!r}; expected 'worst_case' or 'rms'"
        )

    reads, _writes, _ptypes = _extract_param_rw(term)
    floating_names = list(arr_specs.keys())
    has_red, red_k = _analyze_term_reductions(
        term, sizes=sizes, reduction_len=reduction_len
    )
    init_bounds = _normalize_term_bounds(bounds, floating_names)
    prop_bounds = _propagate_term_bounds(
        term, init_bounds, sizes=sizes, reduction_len=reduction_len
    )

    facts: list[Any] = []
    violations: list[str] = []
    warnings_list: list[str] = []
    recs: list[str] = []

    # 1. Dynamic-range overflow / underflow verification per bounded floating array
    peak_dyn: float | None = None
    min_nz_overall: float | None = None
    for name in floating_names:
        iv = prop_bounds.get(name)
        if iv is None:
            continue
        lo, hi, min_nz = iv
        max_abs = max(abs(lo), abs(hi))
        peak_dyn = max_abs if peak_dyn is None else max(peak_dyn, max_abs)
        if min_nz is not None:
            min_nz_overall = (
                min_nz if min_nz_overall is None else min(min_nz_overall, min_nz)
            )
        fspec = arr_specs[name]
        if not math.isfinite(max_abs):
            fact = _make_exact_fact(
                kind="dynamic-range",
                owner=f"{owner}.{name}",
                detail=f"{fspec.name}:overflow-inf",
                statement=(
                    f"max|{name}| <= {_fmt_frac(fspec.exact_max_finite)} "
                    f"({fspec.name}.max_finite, computed max|{name}| = inf)"
                ),
                passed=False,
                provenance={
                    "trust_class": "decision-procedure",
                    "format": fspec.name,
                    "overflow": True,
                    "underflow": False,
                    "reason": f"interval overflow to infinity in {owner}.{name}",
                },
            )
            facts.append(fact)
            if not per_block_scale:
                violations.append(
                    f"dynamic-range overflow in {owner}.{name} for "
                    f"{fspec.storage_fmt}: computed bound is non-finite "
                    f"(max_finite={fspec.max_val:.1f})"
                )
                recs.append("promote_to_fp32")
            continue

        dr_fact = dynamic_range_safe(
            max_abs, min_nz, fspec, name=f"{owner}.{name}"
        )
        facts.append(dr_fact)
        if dr_fact.status is Status.REFUTED and not per_block_scale:
            reason = dr_fact.provenance.get("reason", dr_fact.statement)
            violations.append(
                f"dynamic-range check failed for {owner}.{name}: {reason}"
            )
            if fspec.exponent_bits <= 5:
                recs.append("per_block_scale=True")
            if fspec.storage_bits < 32:
                recs.append("promote_to_fp32")
            elif fspec.storage_fmt == "fp32":
                recs.append("promote_to_fp64")

    # 2. Reduction accumulator width verification
    u_acc_frac = accum_spec.exact_unit_roundoff
    eps_acc_frac = accum_spec.exact_machine_epsilon
    acc_diverged = has_red and (red_k * u_acc_frac >= 1)
    if has_red:
        k_eps_float = float(red_k * eps_acc_frac)
        acc_ok = not acc_diverged
        acc_reason = ""
        if acc_diverged:
            acc_reason = (
                f"reduction accumulator {accum_spec.storage_fmt} diverges over "
                f"K={red_k}: K * u_acc = {float(red_k * u_acc_frac):.3g} >= 1; "
                f"use accum='fp32'"
            )
            recs.append("accum='fp32'")
        elif tol is not None:
            acc_gamma = float(gamma_n(red_k, u_acc_frac))
            acc_err = cond_est * (
                _gamma_rms(red_k, accum_spec.unit_roundoff)
                if error_model == "rms"
                else acc_gamma
            )
            if acc_err > tol or (
                accum_spec.storage_bits < 32
                and error_model == "worst_case"
                and cond_est * k_eps_float > tol
            ):
                acc_ok = False
                suggest_acc = "fp32" if accum_spec.storage_bits < 32 else "fp64"
                acc_reason = (
                    f"reduction accumulator {accum_spec.storage_fmt} is too narrow "
                    f"for K={red_k} (K * eps_acc = {k_eps_float:.3e}, "
                    f"cond_est * gamma_K(u_acc) = {acc_err:.3e} > tol={tol:.3e}); "
                    f"use accum={suggest_acc!r}"
                )
                recs.append(f"accum='{suggest_acc}'")
        elif accum_spec.storage_bits < 32 and k_eps_float > 0.05:
            warnings_list.append(
                f"narrow {accum_spec.storage_fmt} accumulator over K={red_k} "
                f"(K * eps_acc = {k_eps_float:.3e}); recommend accum='fp32'"
            )
            recs.append("accum='fp32'")

        acc_fact = _make_exact_fact(
            kind="reduction-accum-width",
            owner=owner,
            detail=f"{accum_spec.storage_fmt}:K={red_k}:tol={tol}",
            statement=(
                f"reduction accumulator {accum_spec.storage_fmt} over K={red_k} "
                f"(K * eps_acc = {k_eps_float:.3e})"
                + (f" <= tol={tol:.3e}" if tol is not None else " is non-divergent")
            ),
            passed=acc_ok,
            provenance={
                "trust_class": "decision-procedure",
                "accum_fmt": accum_spec.storage_fmt,
                "reduction_len": red_k,
                "k_eps_acc": k_eps_float,
                "diverged": acc_diverged,
                "tol": tol,
                **({"reason": acc_reason} if acc_reason else {}),
            },
        )
        facts.append(acc_fact)
        if not acc_ok:
            violations.append(acc_reason)

    # 3. Certified Higham mixed-precision forward error bound vs tol
    input_specs = [arr_specs[n] for n in floating_names if n in reads] or list(
        arr_specs.values()
    )
    worst_in = (
        max(input_specs, key=lambda s: s.unit_roundoff)
        if input_specs
        else primary_spec
    )
    effective_spec = (
        replace(
            worst_in,
            name=(
                worst_in.name
                if worst_in.accum_fmt == accum_spec.storage_fmt
                else f"{worst_in.storage_fmt}_{accum_spec.storage_fmt}acc"
            ),
            accum_fmt=accum_spec.storage_fmt,
            accum_unit_roundoff=accum_spec.unit_roundoff,
            is_ieee=worst_in.is_ieee and accum_spec.is_ieee,
        )
    )
    if has_red:
        if acc_diverged:
            cert_err = math.inf
        elif error_model == "worst_case":
            cert_err = float(
                _as_fraction(cond_est, name="cond_est")
                * dot_error_bound(red_k, worst_in, accum_spec)
            )
        else:
            cert_err = effective_spec.error_bound(
                n=red_k, cond_est=cond_est, error_model="rms"
            )
    else:
        cert_err = float(cond_est * worst_in.unit_roundoff)

    if tol is not None and error_model == "worst_case" and has_red:
        budget_fact = check_precision_budget(
            tol,
            n=red_k,
            cond_est=cond_est,
            fmt_in=worst_in,
            fmt_acc=accum_spec,
            name=owner,
        )
        facts.append(budget_fact)
        if budget_fact.status is Status.REFUTED:
            rec = recommend_precision(
                tol, n=red_k, cond_est=cond_est, target=target, error_model=error_model
            )
            reason = budget_fact.provenance.get("reason", budget_fact.statement)
            violations.append(f"{reason}; recommended: {rec.name}")
            recs.append(f"use {rec.name}")
    else:
        budget_ok = (
            True
            if tol is None
            else (math.isfinite(cert_err) and cert_err <= tol)
        )
        budget_fact = _make_precision_budget_fact(
            owner=owner,
            spec=effective_spec,
            eps=tol,
            n=red_k,
            cond_est=cond_est,
            estimated_error=cert_err,
            per_box_scale=per_block_scale,
            target=target,
            passed=budget_ok,
            error_model=error_model,
            detail=f"precision:{effective_spec.name}:{target}:{error_model}",
        )
        facts.append(budget_fact)
        if not budget_ok:
            rec = recommend_precision(
                tol,  # type: ignore[arg-type]
                n=red_k,
                cond_est=cond_est,
                target=target,
                error_model=error_model,
            )
            violations.append(
                f"certified error bound {cert_err:.3e} exceeds tol={tol:.3e} "
                f"for {owner} ({effective_spec.name}, K={red_k}); "
                f"recommended: {rec.name}"
            )
            recs.append(f"use {rec.name}")

    # 4. Memory / bandwidth savings vs FP64 across floating arrays
    if arr_specs:
        avg_bpe = sum(s.bytes_per_elem for s in arr_specs.values()) / len(arr_specs)
    else:
        avg_bpe = primary_spec.bytes_per_elem
    mem_savings = 1.0 - (avg_bpe / 8.0)
    bw_ratio = 8.0 / avg_bpe if avg_bpe > 0 else 1.0

    unique_fmts = {s.storage_fmt for s in arr_specs.values()}
    storage_label = (
        next(iter(unique_fmts))
        if len(unique_fmts) == 1
        else ("mixed" if unique_fmts else primary_spec.storage_fmt)
    )
    passed = not violations
    stage_report = StagePrecisionReport(
        stage_name=owner,
        storage_fmt=storage_label,
        accum_fmt=accum_spec.storage_fmt,
        array_formats={k: v.storage_fmt for k, v in arr_specs.items()},
        reduction_length=red_k,
        has_reduction=has_red,
        peak_dynamic_range=peak_dyn,
        min_nonzero_abs=min_nz_overall,
        certified_error_bound=cert_err,
        tol=tol,
        cond_est=float(cond_est),
        error_model=error_model,
        passed=passed,
        per_block_scale=per_block_scale,
        memory_savings_vs_fp64=mem_savings,
        bandwidth_compression_ratio=bw_ratio,
        facts=tuple(facts),
        warnings=tuple(dict.fromkeys(warnings_list)),
        recommendations=tuple(dict.fromkeys(recs)),
    )
    return stage_report, violations, prop_bounds


def _select_auto_precision(
    *,
    owner: str,
    term: Any,
    target: str,
    bounds: Any,
    tol: float | None,
    accum: Any,
    sizes: Mapping[str, int],
    reduction_len: int | None,
    cond_est: float,
    per_block_scale: bool,
    error_model: Literal["worst_case", "rms"],
    allow_non_ieee: bool,
) -> tuple[PrecisionSpec, PrecisionSpec]:
    """Select the narrowest/fastest ``(storage, accum)`` passing all checks."""
    if tol is None:
        raise ValueError("precision='auto' requires an explicit tolerance tol=...")
    _check_pos_finite(tol, "tol")

    candidates: list[tuple[str, str]] = []
    if allow_non_ieee:
        candidates.extend([
            ("nvfp4_scaled", "fp32"),
            ("fp8_e4m3_scaled", "fp32"),
            ("bf16_fp32acc", "fp32"),
            ("tf32", "fp32"),
        ])
    candidates.extend([
        ("fp16_fp32acc", "fp32"),
        ("fp32", "fp32"),
        ("fp32", "fp64"),
        ("fp64", "fp64"),
    ])

    pinned_accum = get_precision_spec(accum) if accum is not None else None
    floating_names = [
        name
        for name, typ in (*term.params, *term.temporaries)
        if _is_floating_or_complex_param(typ)
    ]

    passing: list[tuple[PrecisionSpec, PrecisionSpec, float]] = []
    for s_name, a_name in candidates:
        s_spec = PRECISION_SPECS[s_name]
        a_spec = pinned_accum if pinned_accum is not None else PRECISION_SPECS[a_name]
        if a_spec.storage_bits < s_spec.storage_bits:
            continue
        arr_map = {n: s_spec for n in floating_names}
        st_rep, violations, _ = _verify_stage_precision(
            owner=owner,
            term=term,
            arr_specs=arr_map,
            primary_spec=s_spec,
            accum_spec=a_spec,
            target=target,
            bounds=bounds,
            tol=tol,
            sizes=sizes,
            reduction_len=reduction_len,
            cond_est=cond_est,
            per_block_scale=per_block_scale,
            error_model=error_model,
        )
        if not violations and st_rep.passed:
            passing.append((s_spec, a_spec, st_rep.certified_error_bound))

    if passing:
        # Prefer narrowest storage, then fastest target peak, then narrowest accum
        best_s, best_a, _ = min(
            passing,
            key=lambda item: (
                item[0].bytes_per_elem,
                -item[0].peak_multiplier(target),
                item[1].storage_bits,
            ),
        )
        return best_s, best_a

    # Fallback to fp64 so caller can raise PrecisionBudgetError or inspect report
    return PRECISION_SPECS["fp64"], (pinned_accum or PRECISION_SPECS["fp64"])


def _target_supports_native_fp16(target: str) -> bool:
    norm = target.strip().lower()
    return (
        norm == "opencl"
        or norm.startswith("opencl:")
        or norm == "cuda"
        or norm.startswith("cuda:")
    )


def transform_schedule_precision(
    schedule: Any,
    spec: Any = "fp32",
    *,
    accum: Any = None,
    bounds: Any = None,
    tol: float | None = None,
    reduction_len: int | None = None,
    cond_est: float = 1.0,
    per_block_scale: bool = False,
    strict: bool = True,
    error_model: Literal["worst_case", "rms"] = "worst_case",
    allow_non_ieee: bool = False,
) -> Any:
    """Checked ``Schedule.precision(...)`` transform with formal verification.

    Refines a ``Real`` / ``DType``-polymorphic or concrete ``Schedule`` into a
    checked precision-refined ``Schedule``, discharging dynamic-range,
    reduction-accumulator-width, and Higham error-bound obligations.
    """
    from loopty.schedule import Schedule
    from loopty.schedule.helpers import _replaying

    if not isinstance(schedule, Schedule):
        schedule = Schedule(schedule)

    source = schedule.source
    term = schedule.term
    target = schedule.target
    sizes = schedule.sizes
    owner = getattr(source, "__name__", getattr(source, "qualname", term.name))

    if isinstance(spec, str) and spec.strip().lower() == "auto":
        primary_spec, accum_spec = _select_auto_precision(
            owner=owner,
            term=term,
            target=target,
            bounds=bounds,
            tol=tol,
            accum=accum,
            sizes=sizes,
            reduction_len=reduction_len,
            cond_est=cond_est,
            per_block_scale=per_block_scale,
            error_model=error_model,
            allow_non_ieee=allow_non_ieee,
        )
        floating_names = [
            name
            for name, typ in (*term.params, *term.temporaries)
            if _is_floating_or_complex_param(typ)
        ]
        arr_specs = {name: primary_spec for name in floating_names}
    else:
        arr_specs, primary_spec, accum_spec = _resolve_array_specs(term, spec, accum)

    resolved_scale = bool(
        per_block_scale
        or primary_spec.is_block_scaled
        or (isinstance(spec, PrecisionPlan) and spec.per_box_scale)
    )
    stage_report, violations, _prop_bounds = _verify_stage_precision(
        owner=owner,
        term=term,
        arr_specs=arr_specs,
        primary_spec=primary_spec,
        accum_spec=accum_spec,
        target=target,
        bounds=bounds,
        tol=tol,
        sizes=sizes,
        reduction_len=reduction_len,
        cond_est=cond_est,
        per_block_scale=resolved_scale,
        error_model=error_model,
    )

    report = PrecisionReport(
        name=owner,
        target=target,
        stages=(stage_report,),
        tol=tol,
        passed=stage_report.passed,
        worst_error_bound=stage_report.certified_error_bound,
        peak_dynamic_range=stage_report.peak_dynamic_range,
        memory_savings_vs_fp64=stage_report.memory_savings_vs_fp64,
        bandwidth_compression_ratio=stage_report.bandwidth_compression_ratio,
        facts=stage_report.facts,
        warnings=stage_report.warnings,
        recommendations=stage_report.recommendations,
    )

    if violations and strict:
        primary_fact = stage_report.facts[-1] if stage_report.facts else None
        raise PrecisionBudgetError(
            "; ".join(violations),
            spec=primary_spec,
            estimated_error=stage_report.certified_error_bound,
            eps=tol,
            fact=primary_fact,
        )

    # Determine concrete compilation dtypes vs host-side quantization wrapper
    native_fp16 = _target_supports_native_fp16(target)
    compile_map: dict[str, type[np.generic]] = {}
    needs_runtime_quant = resolved_scale
    for name, fspec in arr_specs.items():
        sfmt = fspec.storage_fmt
        if sfmt == "fp64":
            compile_map[name] = np.float64
        elif sfmt == "fp32":
            compile_map[name] = np.float32
        elif sfmt == "fp16" and native_fp16:
            compile_map[name] = np.float16
        else:
            # Emulated narrow format on host C/Wasm (fp16/bf16/tf32/fp8/nvfp4):
            # compile compute/accum in accum_fmt and quantize storage at boundary.
            needs_runtime_quant = True
            compile_map[name] = _numpy_dtype_for_format(accum_spec.storage_fmt)

    compile_accum_dt: type[np.generic] | None = None
    if stage_report.has_reduction:
        acc_fmt = accum_spec.storage_fmt
        if acc_fmt == "fp64":
            compile_accum_dt = np.float64
        elif acc_fmt == "fp32":
            compile_accum_dt = np.float32
        elif acc_fmt == "fp16" and native_fp16:
            compile_accum_dt = np.float16
        else:
            compile_accum_dt = np.float32

    source = schedule._first_source  # the steps are taken again below
    if hasattr(source, "refine_precision"):
        unique_compile = set(compile_map.values())
        if len(unique_compile) == 1:
            refined_source = source.refine_precision(
                next(iter(unique_compile)), accum=compile_accum_dt
            )
        else:
            refined_source = source.refine_precision(
                compile_map, accum=compile_accum_dt
            )
    else:
        refined_source = source

    if refined_source is source:
        out = schedule._clone()
    else:
        out = Schedule(
            refined_source,
            target=schedule._raw_target,
            sizes=dict(schedule._sizes),
            _layouts=dict(schedule._layouts) if schedule._layouts else None,
        )
        out._made_at = schedule._made_at
        if schedule._steps:
            out = _replaying(out, schedule._steps, schedule._steps_at)
        if schedule._examples is not None:
            out = out.example(**schedule._examples)

    out._precision_report = report
    out._precision_facts = stage_report.facts
    if "_derivation_facts" in schedule.__dict__:
        out._derivation_facts = schedule.__dict__["_derivation_facts"]
    if "_derivation_report" in schedule.__dict__:
        out._derivation_report = schedule.__dict__["_derivation_report"]
    out._c_bf16_lowering = None
    if target in ("c", "c-source") and not resolved_scale:
        from loopty.backends.c_isa_simd import detect_c_bf16_linear

        out._c_bf16_lowering = detect_c_bf16_linear(term, arr_specs, accum_spec)
    if needs_runtime_quant:
        mp_meta = MixedPrecisionSchedule(
            schedule=out,
            spec=replace(
                primary_spec,
                accum_fmt=accum_spec.storage_fmt,
                accum_unit_roundoff=accum_spec.unit_roundoff,
            ),
            storage_fmt=stage_report.storage_fmt,
            accum_fmt=accum_spec.storage_fmt,
            per_block_scale=resolved_scale,
            eps=tol,
            cond_est=float(cond_est),
            n=stage_report.reduction_length,
            estimated_error=stage_report.certified_error_bound,
            budget_ok=stage_report.passed,
            is_specialized=True,
            is_direct_compiled=False,
            complex_mode=False,
            fact=stage_report.facts[-1] if stage_report.facts else None,
            target=target,
            warnings=stage_report.warnings,
        )
        out._precision_runtime = (mp_meta, dict(arr_specs))
    else:
        out._precision_runtime = None
    return out


def schedule_precision_report(schedule: Any) -> PrecisionReport:
    """Return the :class:`PrecisionReport` for ``schedule`` (existing or inferred)."""
    existing = getattr(schedule, "_precision_report", None)
    if isinstance(existing, PrecisionReport):
        return existing

    from loopty.ir.term import Reduction

    term = schedule.term
    source = schedule.source
    owner = getattr(source, "__name__", getattr(source, "qualname", term.name))
    arr_specs: dict[str, PrecisionSpec] = {}
    for name, typ in (*term.params, *term.temporaries):
        if _is_floating_or_complex_param(typ):
            dt = _compiled_param_dtype(typ)
            arr_specs[name] = get_precision_spec(dt if dt is not None else np.float64)

    stored = getattr(schedule, "_storage_metas", ())
    for meta in stored:  # bfloat16 and int8 numbers are kept in an integer dtype
        arr_specs[meta.names[0]] = meta.spec

    primary_spec = (
        min(arr_specs.values(), key=lambda s: (s.mantissa_bits, s.storage_bits))
        if arr_specs
        else PRECISION_SPECS["fp64"]
    )
    # Inspect explicit Reduction.dtype if set on term
    explicit_acc: PrecisionSpec | None = None
    for stmt in term.stmts:
        stack: list[Any] = [stmt.expr]
        while stack:
            node = stack.pop()
            if isinstance(node, Reduction):
                if node.op == "sum" and node.dtype is not None:
                    explicit_acc = get_precision_spec(node.dtype)
                stack.append(node.body)
            elif isinstance(node, tuple | list):
                stack.extend(node)
            elif is_dataclass(node) or hasattr(node, "init_arg_names"):
                from loopty.ir.description import fast_init_args

                stack.extend(fast_init_args(node))
    accum_spec = explicit_acc or _resolve_accum_spec(primary_spec, None)
    stage_report, _violations, _ = _verify_stage_precision(
        owner=owner,
        term=term,
        arr_specs=arr_specs,
        primary_spec=primary_spec,
        accum_spec=accum_spec,
        target=schedule.target,
        bounds=None,
        tol=None,
        sizes=schedule.sizes,
        reduction_len=None,
        cond_est=1.0,
        per_block_scale=False,
        error_model="worst_case",
    )
    if stored:
        stage_report = replace(
            stage_report, facts=(*stage_report.facts, *(meta.fact for meta in stored))
        )
    return PrecisionReport(
        name=owner,
        target=schedule.target,
        stages=(stage_report,),
        tol=None,
        passed=stage_report.passed,
        worst_error_bound=stage_report.certified_error_bound,
        peak_dynamic_range=stage_report.peak_dynamic_range,
        memory_savings_vs_fp64=stage_report.memory_savings_vs_fp64,
        bandwidth_compression_ratio=stage_report.bandwidth_compression_ratio,
        facts=stage_report.facts,
        warnings=stage_report.warnings,
        recommendations=stage_report.recommendations,
    )


def _match_stage_precision_spec(
    stage_name: str, spec: Any
) -> Any:
    if not isinstance(spec, Mapping):
        return spec
    if stage_name in spec:
        return spec[stage_name]
    import fnmatch

    for pat, val in spec.items():
        if pat in ("*", "default"):
            continue
        if any(ch in pat for ch in "*?[") and fnmatch.fnmatchcase(stage_name, pat):
            return val
    if "*" in spec:
        return spec["*"]
    if "default" in spec:
        return spec["default"]
    return "fp32"


def transform_pipeline_precision(
    pipeline: Any,
    spec: Any = "fp32",
    *,
    accum: Any = None,
    bounds: Any = None,
    tol: float | None = None,
    reduction_len: int | None = None,
    cond_est: float = 1.0,
    sizes: Mapping[str, int] | None = None,
    per_block_scale: bool = False,
    strict: bool = True,
    error_model: Literal["worst_case", "rms"] = "worst_case",
    allow_non_ieee: bool = False,
) -> Any:
    """Checked ``Pipeline.precision(...)`` transform with stagewise bounds."""
    from loopty.pipeline.arena import (
        BufferSpec,
        LoopStage,
        Pipeline,
        Stage,
        _binding_target,
    )
    from loopty.schedule import Schedule

    merged_sizes = {**getattr(pipeline, "size_hints", {}), **dict(sizes or {})}
    # Normalize pipeline-level buffer bounds
    all_bufs = (
        set(pipeline._buffer_dtypes)
        | set(pipeline._input_specs)
        | set(pipeline._output_specs)
        | set(pipeline._scratch_specs)
    )
    buf_bounds = _normalize_term_bounds(bounds, sorted(all_bufs))

    stage_reports: list[StagePrecisionReport] = []
    all_violations: list[str] = []
    stage_transforms: dict[int, Stage] = {}
    new_buf_dtypes: dict[str, Any] = {}

    for flat in pipeline._flat_stages:
        stage = flat.stage
        stage_name = stage.name or flat.term.name
        sched = (
            stage.schedule
            if isinstance(stage.schedule, Schedule)
            else Schedule(stage.schedule)
        )
        # Map pipeline buffer bounds -> stage parameter bounds
        stage_bounds: dict[str, tuple[float, float]] = {}
        stage_smap = pipeline._stage_size_maps.get(flat.index, {})
        stage_sizes = dict(merged_sizes)
        for k_dim, mapped in stage_smap.items():
            if mapped.isdigit():
                stage_sizes[k_dim] = int(mapped)
            elif mapped in merged_sizes:
                stage_sizes[k_dim] = int(merged_sizes[mapped])

        for pname, _ptype in flat.term.params:
            target_buf, _off, lit = _binding_target(flat.resolved_args[pname])
            if (
                target_buf is None
                and lit is not None
                and isinstance(lit, int | float | np.number)
            ):
                v = float(lit)
                stage_bounds[pname] = (v, v)
            elif target_buf in buf_bounds:
                lo, hi, min_nz = buf_bounds[target_buf]
                if min_nz is not None:
                    stage_bounds[pname] = {  # type: ignore[assignment]
                        "lo": lo,
                        "hi": hi,
                        "min_nonzero_abs": min_nz,
                    }
                else:
                    stage_bounds[pname] = (lo, hi)

        stage_spec = _match_stage_precision_spec(stage_name, spec)
        sched_with_sizes = (
            Schedule(sched, sizes=stage_sizes)
            if stage_sizes and stage_sizes != sched.sizes
            else sched
        )
        try:
            new_sched = transform_schedule_precision(
                sched_with_sizes,
                stage_spec,
                accum=accum,
                bounds=stage_bounds or None,
                tol=tol,
                reduction_len=reduction_len,
                cond_est=cond_est,
                per_block_scale=per_block_scale,
                strict=False,
                error_model=error_model,
                allow_non_ieee=allow_non_ieee,
            )
        except Exception:
            raise

        st_rep = new_sched.precision_report().stages[0]
        st_rep = replace(st_rep, stage_name=stage_name)
        stage_reports.append(st_rep)
        if not st_rep.passed:
            for f in st_rep.facts:
                if getattr(getattr(f, "status", None), "name", None) == "REFUTED":
                    reason = f.provenance.get("reason", f.statement)
                    all_violations.append(f"stage {stage_name!r}: {reason}")

        # Propagate conservative output bounds back to pipeline buffer map
        prop = _propagate_term_bounds(
            flat.term,
            _normalize_term_bounds(stage_bounds, list(st_rep.array_formats)),
            sizes=stage_sizes,
            reduction_len=reduction_len,
        )
        for pname, ptype in flat.term.params:
            target_buf, _off, lit = _binding_target(flat.resolved_args[pname])
            if target_buf is None or lit is not None:
                continue
            if pname in prop:
                buf_bounds[target_buf] = _interval_hull(
                    buf_bounds.get(target_buf), prop[pname]
                ) or prop[pname]

        # Record compiled dtypes of the transformed stage's parameters
        for pname, ptype in new_sched.term.params:
            target_buf, _off, lit = _binding_target(flat.resolved_args[pname])
            if target_buf is None or lit is not None:
                continue
            dt = _compiled_param_dtype(ptype)
            if dt is not None:
                new_buf_dtypes[target_buf] = dt

        stage_transforms[id(stage)] = Stage(
            new_sched, args=dict(stage.args), name=stage.name
        )

    all_facts = tuple(f for st in stage_reports for f in st.facts)
    all_warnings = tuple(dict.fromkeys(w for st in stage_reports for w in st.warnings))
    all_recs = tuple(
        dict.fromkeys(r for st in stage_reports for r in st.recommendations)
    )
    passed = all(st.passed for st in stage_reports)
    worst_err = max((st.certified_error_bound for st in stage_reports), default=0.0)
    peaks = [
        st.peak_dynamic_range
        for st in stage_reports
        if st.peak_dynamic_range is not None
    ]
    peak_dyn = max(peaks) if peaks else None
    avg_mem = (
        sum(st.memory_savings_vs_fp64 for st in stage_reports) / len(stage_reports)
        if stage_reports
        else 0.0
    )
    avg_bw = 1.0 / (1.0 - avg_mem) if avg_mem < 1.0 else math.inf
    target = (
        getattr(pipeline._flat_stages[0].stage.schedule, "target", "c")
        if pipeline._flat_stages
        else "c"
    )
    report = PrecisionReport(
        name=pipeline.name,
        target=target,
        stages=tuple(stage_reports),
        tol=tol,
        passed=passed,
        worst_error_bound=worst_err,
        peak_dynamic_range=peak_dyn,
        memory_savings_vs_fp64=avg_mem,
        bandwidth_compression_ratio=avg_bw,
        facts=all_facts,
        warnings=all_warnings,
        recommendations=all_recs,
    )

    if not passed and strict:
        first_refuted = next(
            (
                f
                for f in all_facts
                if getattr(getattr(f, "status", None), "name", None) == "REFUTED"
            ),
            None,
        )
        raise PrecisionBudgetError(
            "; ".join(all_violations)
            or f"pipeline {pipeline.name!r} failed precision check",
            estimated_error=worst_err,
            eps=tol,
            fact=first_refuted,
        )

    def _rebuild_nodes(
        nodes: Sequence[Stage | LoopStage],
    ) -> list[Stage | LoopStage]:
        out_nodes: list[Stage | LoopStage] = []
        for node in nodes:
            if isinstance(node, LoopStage):
                out_nodes.append(
                    LoopStage(
                        node.var,
                        node.count,
                        _rebuild_nodes(node.stages),
                        name=node.name,
                    )
                )
            else:
                out_nodes.append(stage_transforms.get(id(node), node))
        return out_nodes

    def _retype_specs(spec_map: Mapping[str, BufferSpec]) -> dict[str, BufferSpec]:
        rebuilt: dict[str, BufferSpec] = {}
        for name, bspec in spec_map.items():
            new_dt = new_buf_dtypes.get(name, bspec.dtype)
            rebuilt[name] = replace(bspec, dtype=new_dt)
        return rebuilt

    new_pipe = Pipeline(
        pipeline.name,
        _rebuild_nodes(pipeline.stages),
        inputs=_retype_specs(pipeline._input_specs),
        outputs=_retype_specs(pipeline._output_specs),
        buffers=_retype_specs(pipeline._scratch_specs),
        alignment=pipeline.alignment,
        size_hints=merged_sizes or None,
    )
    new_pipe._precision_report = report
    return new_pipe


def pipeline_precision_report(pipeline: Any) -> PrecisionReport:
    """Return the :class:`PrecisionReport` for ``pipeline`` (existing or inferred)."""
    existing = getattr(pipeline, "_precision_report", None)
    if isinstance(existing, PrecisionReport):
        return existing

    from loopty.schedule import Schedule

    stage_reports: list[StagePrecisionReport] = []
    for flat in pipeline._flat_stages:
        stage = flat.stage
        stage_name = stage.name or flat.term.name
        sched = (
            stage.schedule
            if isinstance(stage.schedule, Schedule)
            else Schedule(stage.schedule)
        )
        st_rep = schedule_precision_report(sched).stages[0]
        stage_reports.append(replace(st_rep, stage_name=stage_name))

    all_facts = tuple(f for st in stage_reports for f in st.facts)
    all_warnings = tuple(dict.fromkeys(w for st in stage_reports for w in st.warnings))
    all_recs = tuple(
        dict.fromkeys(r for st in stage_reports for r in st.recommendations)
    )
    worst_err = max((st.certified_error_bound for st in stage_reports), default=0.0)
    peaks = [
        st.peak_dynamic_range
        for st in stage_reports
        if st.peak_dynamic_range is not None
    ]
    peak_dyn = max(peaks) if peaks else None
    avg_mem = (
        sum(st.memory_savings_vs_fp64 for st in stage_reports) / len(stage_reports)
        if stage_reports
        else 0.0
    )
    avg_bw = 1.0 / (1.0 - avg_mem) if avg_mem < 1.0 else math.inf
    target = (
        getattr(pipeline._flat_stages[0].stage.schedule, "target", "c")
        if pipeline._flat_stages
        else "c"
    )
    return PrecisionReport(
        name=pipeline.name,
        target=target,
        stages=tuple(stage_reports),
        tol=None,
        passed=all(st.passed for st in stage_reports),
        worst_error_bound=worst_err,
        peak_dynamic_range=peak_dyn,
        memory_savings_vs_fp64=avg_mem,
        bandwidth_compression_ratio=avg_bw,
        facts=all_facts,
        warnings=all_warnings,
        recommendations=all_recs,
    )


# }}}


# {{{ operator conditioning, dynamic-range, and sparse-packing audit


_MAX_SVD_DIM: int = 2048


@dataclass(frozen=True)
class ConditioningReport:
    """Structured numerical-conditioning, dynamic-range, and dead-mode audit report.

    Returned by :func:`check_conditioning` and :func:`check_sparse_pack`.
    """

    name: str
    ok: bool
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    dynamic_range: float
    min_col_norm: float
    max_col_norm: float
    dead_columns: tuple[int, ...]
    dead_rows: tuple[int, ...]
    cond_2: float | None
    subnormal_risk: bool
    underflow_count: int
    recommended_equilibration: tuple[np.ndarray, np.ndarray] | None
    shape: tuple[int, ...] = ()
    dtype: str = "fp64"
    row_dynamic_range: float = 1.0
    min_row_norm: float = 0.0
    max_row_norm: float = 0.0
    entry_dynamic_range: float = 1.0
    subnormal_count: int = 0
    overflow_count: int = 0
    max_col_rel_err: float | None = None
    frobenius_rel_err: float | None = None
    facts: tuple[Any, ...] = ()
    per_table: Mapping[str, ConditioningReport] = field(default_factory=dict)

    def summary(self) -> str:
        """Render a concise human-readable conditioning audit summary."""
        status = "OK" if self.ok else "FAIL"
        lines = [
            f"ConditioningReport({self.name!r}): {status} "
            f"(shape={self.shape}, dtype={self.dtype})",
            f"  dynamic_range={self.dynamic_range:.3e} "
            f"(col_norms=[{self.min_col_norm:.3e}, {self.max_col_norm:.3e}])",
        ]
        if self.cond_2 is not None:
            lines.append(f"  cond_2={self.cond_2:.3e}")
        if self.dead_columns:
            lines.append(f"  dead_columns={list(self.dead_columns)}")
        if self.dead_rows:
            lines.append(f"  dead_rows={list(self.dead_rows)}")
        if self.max_col_rel_err is not None:
            frob_s = (
                f", frobenius_rel_err={self.frobenius_rel_err:.3e}"
                if self.frobenius_rel_err is not None
                else ""
            )
            lines.append(f"  max_col_rel_err={self.max_col_rel_err:.3e}{frob_s}")
        if self.subnormal_risk or self.underflow_count or self.overflow_count:
            lines.append(
                f"  range_hazards: subnormal_risk={self.subnormal_risk}, "
                f"subnormal_count={self.subnormal_count}, "
                f"underflow_count={self.underflow_count}, "
                f"overflow_count={self.overflow_count}"
            )
        if self.recommended_equilibration is not None:
            lines.append(
                "  recommended_equilibration: available (radix-2 row/col scales)"
            )
        for err in self.errors:
            lines.append(f"  ERROR: {err}")
        for warn in self.warnings:
            lines.append(f"  WARN: {warn}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Neutral JSON-serializable summary."""
        return {
            "name": self.name,
            "ok": self.ok,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "shape": list(self.shape),
            "dtype": self.dtype,
            "dynamic_range": _json_float(self.dynamic_range),
            "row_dynamic_range": _json_float(self.row_dynamic_range),
            "entry_dynamic_range": _json_float(self.entry_dynamic_range),
            "min_col_norm": _json_float(self.min_col_norm),
            "max_col_norm": _json_float(self.max_col_norm),
            "min_row_norm": _json_float(self.min_row_norm),
            "max_row_norm": _json_float(self.max_row_norm),
            "dead_columns": list(self.dead_columns),
            "dead_rows": list(self.dead_rows),
            "cond_2": None if self.cond_2 is None else _json_float(self.cond_2),
            "subnormal_risk": self.subnormal_risk,
            "subnormal_count": self.subnormal_count,
            "underflow_count": self.underflow_count,
            "overflow_count": self.overflow_count,
            "max_col_rel_err": (
                None
                if self.max_col_rel_err is None
                else _json_float(self.max_col_rel_err)
            ),
            "frobenius_rel_err": (
                None
                if self.frobenius_rel_err is None
                else _json_float(self.frobenius_rel_err)
            ),
            "has_recommended_equilibration": (
                self.recommended_equilibration is not None
            ),
            "per_table": {k: v.to_dict() for k, v in self.per_table.items()},
        }


def _safe_l2_norm(
    arr: np.ndarray, *, axis: int | None = None
) -> np.ndarray | float:
    """Compute L2 norm without intermediate squaring overflow or underflow.

    Scales each slice by an exact power of two derived from its maximum entry
    magnitude before squaring, then rescales by that power of two.
    """
    abs_a = np.abs(arr)
    if axis is None:
        if abs_a.size == 0:
            return 0.0
        mx = float(np.max(abs_a))
        if mx == 0.0:
            return 0.0
        if not math.isfinite(mx):
            return (
                math.nan
                if bool(np.any(np.isnan(abs_a)))
                else math.inf
            )
        _, exp = math.frexp(mx)
        scaled = np.ldexp(abs_a, -exp)
        return float(math.ldexp(float(np.sqrt(np.sum(scaled * scaled))), exp))

    if arr.shape[axis] == 0:
        out_shape = tuple(s for i, s in enumerate(arr.shape) if i != axis)
        return np.zeros(out_shape, dtype=np.float64)
    mx_arr = np.max(abs_a, axis=axis)
    out = np.zeros(mx_arr.shape, dtype=np.float64)
    nonfin = ~np.isfinite(mx_arr)
    if np.any(nonfin):
        has_nan = np.any(np.isnan(abs_a), axis=axis)
        out[nonfin] = np.where(has_nan[nonfin], math.nan, math.inf)
    nz = np.isfinite(mx_arr) & (mx_arr > 0.0)
    if np.any(nz):
        _, exp_nz = np.frexp(mx_arr[nz])
        full_exp = np.zeros(mx_arr.shape, dtype=np.int64)
        full_exp[nz] = exp_nz
        scaled = np.ldexp(abs_a, -np.expand_dims(full_exp, axis=axis))
        sq_sum = np.sum(scaled * scaled, axis=axis)
        out[nz] = np.ldexp(np.sqrt(sq_sum[nz]), exp_nz)
    return out


def _safe_axis_norms(
    arr: np.ndarray,
    *,
    axis: int,
    norm: Literal["l2", "linf", "l1"] = "l2",
) -> np.ndarray:
    """Overflow/underflow-safe vector norms along ``axis``."""
    if norm == "l2":
        res = _safe_l2_norm(arr, axis=axis)
        assert isinstance(res, np.ndarray)
        return res
    if norm == "linf":
        if arr.shape[axis] == 0:
            out_shape = tuple(s for i, s in enumerate(arr.shape) if i != axis)
            return np.zeros(out_shape, dtype=np.float64)
        return np.asarray(np.max(np.abs(arr), axis=axis), dtype=np.float64)
    if norm == "l1":
        if arr.shape[axis] == 0:
            out_shape = tuple(s for i, s in enumerate(arr.shape) if i != axis)
            return np.zeros(out_shape, dtype=np.float64)
        abs_a = np.abs(arr)
        mx_arr = np.max(abs_a, axis=axis)
        out = np.zeros(mx_arr.shape, dtype=np.float64)
        nonfin = ~np.isfinite(mx_arr)
        if np.any(nonfin):
            has_nan = np.any(np.isnan(abs_a), axis=axis)
            out[nonfin] = np.where(has_nan[nonfin], math.nan, math.inf)
        nz = np.isfinite(mx_arr) & (mx_arr > 0.0)
        if np.any(nz):
            _, exp_nz = np.frexp(mx_arr[nz])
            full_exp = np.zeros(mx_arr.shape, dtype=np.int64)
            full_exp[nz] = exp_nz
            scaled = np.ldexp(abs_a, -np.expand_dims(full_exp, axis=axis))
            s_sum = np.sum(scaled, axis=axis)
            out[nz] = np.ldexp(s_sum[nz], exp_nz)
        return out
    raise ValueError(f"unknown norm {norm!r}; expected 'l2', 'linf', or 'l1'")


def _dtype_normal_exp_bounds(dtype: np.dtype[Any]) -> tuple[int, int]:
    """Return ``(min_normal_exp, max_finite_exp)`` in base 2 for a float dtype."""
    real_dt = np.real(np.zeros(1, dtype=dtype)).dtype
    if real_dt.kind != "f":
        real_dt = np.dtype(np.float64)
    info = np.finfo(real_dt)
    min_exp = int(math.floor(math.log2(float(info.tiny))))
    max_exp = int(math.floor(math.log2(float(info.max))))
    return min_exp, max_exp


def _slice_safe_shift_bounds(
    slice_arr: np.ndarray,
    *,
    min_norm_exp: int,
    max_norm_exp: int,
) -> tuple[int, int]:
    """Return ``(k_min, k_max)`` such that ``ldexp(slice_arr, k)`` is 0-ULP exact.

    Every nonzero entry stays finite and loses no mantissa bits (no overflow and
    no new subnormal rounding; entries already subnormal cannot shift right).
    """
    abs_s = np.abs(slice_arr).ravel()
    nz = abs_s[np.isfinite(abs_s) & (abs_s > 0.0)]
    if nz.size == 0:
        return (min_norm_exp, max_norm_exp)
    mn = float(np.min(nz))
    mx = float(np.max(nz))
    lo_e = int(math.floor(math.log2(mn)))
    hi_e = int(math.ceil(math.log2(mx)))
    k_min = 0 if lo_e < min_norm_exp else (min_norm_exp - lo_e)
    k_max = max(0, max_norm_exp - hi_e)
    if k_min > k_max:
        return (0, 0)
    return (k_min, k_max)


def _ldexp_any(arr: np.ndarray, exp: Any) -> np.ndarray:
    """Apply exact power-of-two scaling ``arr * 2**exp`` for real or complex arrays."""
    if np.iscomplexobj(arr):
        re = np.ldexp(np.real(arr), exp)
        im = np.ldexp(np.imag(arr), exp)
        return (re + 1j * im).astype(arr.dtype, copy=False)
    return np.ldexp(arr, exp).astype(arr.dtype, copy=False)


def _radix2_ruiz_exponents(
    arr: np.ndarray,
    *,
    norm: Literal["l2", "linf", "l1"] = "l2",
    max_iters: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute safe power-of-2 multiplicative shift exponents ``(r_exp, c_exp)``.

    Applying ``ldexp(ldexp(arr, r_exp[:, None]), c_exp[None, :])`` balances row
    and column norms while keeping every entry finite and 0-ULP exact in
    ``arr.dtype``.
    """
    m, n = int(arr.shape[0]), int(arr.shape[1])
    r_exp = np.zeros(m, dtype=np.int64)
    c_exp = np.zeros(n, dtype=np.int64)
    if m == 0 or n == 0:
        return r_exp, c_exp

    min_norm_exp, max_norm_exp = _dtype_normal_exp_bounds(arr.dtype)
    work = np.array(arr, copy=True)

    for _ in range(max_iters):
        changed = False
        col_norms = _safe_axis_norms(work, axis=0, norm=norm)
        for j in range(n):
            cn = float(col_norms[j])
            if not math.isfinite(cn) or cn <= 0.0:
                continue
            desired = -int(round(math.log2(cn)))
            if desired == 0:
                continue
            k_min, k_max = _slice_safe_shift_bounds(
                work[:, j], min_norm_exp=min_norm_exp, max_norm_exp=max_norm_exp
            )
            step = max(k_min, min(k_max, desired))
            # Also keep total scale exponent representable in float64.
            new_c = max(-1000, min(1000, int(c_exp[j]) + step))
            step = new_c - int(c_exp[j])
            if step != 0:
                c_exp[j] = new_c
                work[:, j] = _ldexp_any(work[:, j], step)
                changed = True

        row_norms = _safe_axis_norms(work, axis=1, norm=norm)
        for i in range(m):
            rn = float(row_norms[i])
            if not math.isfinite(rn) or rn <= 0.0:
                continue
            desired = -int(round(math.log2(rn)))
            if desired == 0:
                continue
            k_min, k_max = _slice_safe_shift_bounds(
                work[i, :], min_norm_exp=min_norm_exp, max_norm_exp=max_norm_exp
            )
            step = max(k_min, min(k_max, desired))
            new_r = max(-1000, min(1000, int(r_exp[i]) + step))
            step = new_r - int(r_exp[i])
            if step != 0:
                r_exp[i] = new_r
                work[i, :] = _ldexp_any(work[i, :], step)
                changed = True

        if not changed:
            break
    return r_exp, c_exp


def _recommend_radix2_equilibration(
    arr: np.ndarray, *, max_iters: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact power-of-2 multiplicative scales ``(r, c)`` for a 2D array.

    Applying ``diag(r) @ arr @ diag(c)`` balances column and row L2 norms with
    exponent-only scaling that preserves normal mantissa bits.
    """
    r_exp, c_exp = _radix2_ruiz_exponents(arr, norm="l2", max_iters=max_iters)
    return np.ldexp(1.0, r_exp), np.ldexp(1.0, c_exp)


def _spec_for_array(arr: np.ndarray, dtype: Any | None) -> PrecisionSpec:
    """Resolve the :class:`PrecisionSpec` for ``arr`` (or explicit ``dtype``)."""
    if dtype is not None:
        return get_precision_spec(dtype)
    if arr.dtype.kind in ("f", "c"):
        real_dt = np.real(np.zeros(1, dtype=arr.dtype)).dtype
        try:
            return get_precision_spec(real_dt)
        except ValueError:
            return PRECISION_SPECS["fp64"]
    return PRECISION_SPECS["fp64"]


def _unwrap_array(obj: Any) -> np.ndarray:
    """Convert a Table, Arr, or array-like into a NumPy ndarray."""
    if hasattr(obj, "values") and isinstance(obj.values, np.ndarray):
        return obj.values
    if hasattr(obj, "numpy") and callable(obj.numpy):
        return np.asarray(obj.numpy())
    return np.asarray(obj)


def _extract_tables_from_ir(obj: Any) -> dict[str, np.ndarray] | None:
    """Extract named floating/complex constant tables from a Term/Kernel/Derivation."""
    term = None
    if type(obj).__name__ == "Term" and hasattr(obj, "tables"):
        term = obj
    elif hasattr(obj, "term") and hasattr(obj.term, "tables"):
        term = obj.term
    elif hasattr(obj, "_term") and hasattr(obj._term, "tables"):
        term = obj._term
    if term is None:
        return None
    out: dict[str, np.ndarray] = {}
    for tbl_name, tbl_val in term.tables:
        arr = _unwrap_array(tbl_val)
        if arr.dtype.kind in ("f", "c"):
            out[str(tbl_name)] = arr
    return out


def _audit_single_array(
    raw: Any,
    *,
    name: str,
    dynamic_range_warn: float,
    dynamic_range_fail: float | None,
    check_dead_columns: bool,
    check_dead_rows: bool,
    compute_svd_cond: bool,
    dtype: Any | None,
) -> ConditioningReport:
    arr = _unwrap_array(raw)
    if arr.ndim == 0:
        arr = arr.reshape((1,))
    if arr.dtype.kind not in ("f", "c", "i", "u"):
        raise TypeError(
            f"check_conditioning expects numeric array data for {name!r}, "
            f"got dtype {arr.dtype}"
        )

    spec = _spec_for_array(arr, dtype)
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )
    warnings_list: list[str] = []
    errors_list: list[str] = []

    finite_mask = np.isfinite(work)
    nonfinite_count = int(np.size(work) - np.count_nonzero(finite_mask))
    if nonfinite_count > 0:
        errors_list.append(
            f"{name}: contains {nonfinite_count} non-finite (NaN/Inf) entries"
        )

    abs_vals = np.abs(work[finite_mask]) if nonfinite_count else np.abs(work).ravel()
    nz_vals = abs_vals[abs_vals > 0.0]

    overflow_count = int(np.count_nonzero(nz_vals > spec.max_val)) + nonfinite_count
    underflow_count = int(np.count_nonzero(nz_vals < spec.min_subnormal))
    subnormal_count = int(
        np.count_nonzero((nz_vals >= spec.min_subnormal) & (nz_vals < spec.min_normal))
    )
    subnormal_risk = bool(subnormal_count > 0 or underflow_count > 0)

    if nz_vals.size > 0:
        max_abs = float(np.max(nz_vals))
        min_abs = float(np.min(nz_vals))
        entry_dyn = max_abs / min_abs if min_abs > 0.0 else math.inf
    else:
        entry_dyn = 1.0

    if overflow_count > nonfinite_count:
        errors_list.append(
            f"{name}: {overflow_count - nonfinite_count} nonzero entries exceed "
            f"{spec.name} max finite value ({spec.max_val:.3e})"
        )
    if underflow_count > 0:
        errors_list.append(
            f"{name}: {underflow_count} nonzero entries underflow below "
            f"{spec.name} min subnormal ({spec.min_subnormal:.3e}) and flush to zero"
        )
    if subnormal_count > 0:
        warnings_list.append(
            f"{name}: {subnormal_count} nonzero entries fall in the {spec.name} "
            f"subnormal range [{spec.min_subnormal:.3e}, {spec.min_normal:.3e})"
        )

    dead_columns: tuple[int, ...] = ()
    dead_rows: tuple[int, ...] = ()
    min_col_norm = 0.0
    max_col_norm = 0.0
    min_row_norm = 0.0
    max_row_norm = 0.0
    col_dyn = 1.0
    row_dyn = 1.0
    cond_2: float | None = None
    rec_eq: tuple[np.ndarray, np.ndarray] | None = None

    if work.ndim == 2:
        shape_2d: tuple[int, ...] = tuple(int(dim) for dim in work.shape)
        n_rows, n_cols = shape_2d[0], shape_2d[1]
        if n_rows > 0 and n_cols > 0:
            col_norms_raw = _safe_l2_norm(work, axis=0)
            row_norms_raw = _safe_l2_norm(work, axis=1)
            assert isinstance(col_norms_raw, np.ndarray)
            assert isinstance(row_norms_raw, np.ndarray)
            col_norms = col_norms_raw
            row_norms = row_norms_raw
            col_has_nz = np.any(work != 0, axis=0)
            row_has_nz = np.any(work != 0, axis=1)
            dead_columns = tuple(int(j) for j in range(n_cols) if not col_has_nz[j])
            dead_rows = tuple(int(i) for i in range(n_rows) if not row_has_nz[i])
        else:
            col_norms = np.zeros(n_cols, dtype=np.float64)
            row_norms = np.zeros(n_rows, dtype=np.float64)

        nz_cols = col_norms[np.isfinite(col_norms) & (col_norms > 0.0)]
        nz_rows = row_norms[np.isfinite(row_norms) & (row_norms > 0.0)]
        if nz_cols.size > 0:
            min_col_norm = float(np.min(nz_cols))
            max_col_norm = float(np.max(nz_cols))
            col_dyn = (
                max_col_norm / min_col_norm if min_col_norm > 0.0 else math.inf
            )
        if nz_rows.size > 0:
            min_row_norm = float(np.min(nz_rows))
            max_row_norm = float(np.max(nz_rows))
            row_dyn = (
                max_row_norm / min_row_norm if min_row_norm > 0.0 else math.inf
            )

        if dead_columns:
            msg_dc = (
                f"{name}: detected {len(dead_columns)} dead (all-zero) column(s) "
                f"at indices {list(dead_columns[:16])}"
                + ("..." if len(dead_columns) > 16 else "")
            )
            if check_dead_columns:
                errors_list.append(msg_dc)
            else:
                warnings_list.append(msg_dc)
        if dead_rows:
            msg_dr = (
                f"{name}: detected {len(dead_rows)} dead (all-zero) row(s) "
                f"at indices {list(dead_rows[:16])}"
                + ("..." if len(dead_rows) > 16 else "")
            )
            if check_dead_rows:
                errors_list.append(msg_dr)

        dynamic_range = col_dyn
        if dynamic_range_fail is not None and dynamic_range > dynamic_range_fail:
            errors_list.append(
                f"{name}: column-norm dynamic range {dynamic_range:.3e} "
                f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}) exceeds "
                f"fail threshold {dynamic_range_fail:.3e}; equilibrate columns "
                f"or use relative/structural sparse packing"
            )
        elif dynamic_range > dynamic_range_warn:
            warnings_list.append(
                f"{name}: column-norm dynamic range {dynamic_range:.3e} "
                f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}) exceeds "
                f"warn threshold {dynamic_range_warn:.3e}"
            )

        if dynamic_range_fail is not None and row_dyn > dynamic_range_fail:
            errors_list.append(
                f"{name}: row-norm dynamic range {row_dyn:.3e} "
                f"(min={min_row_norm:.3e}, max={max_row_norm:.3e}) exceeds "
                f"fail threshold {dynamic_range_fail:.3e}; consider row equilibration"
            )
        elif row_dyn > dynamic_range_warn:
            warnings_list.append(
                f"{name}: row-norm dynamic range {row_dyn:.3e} "
                f"(min={min_row_norm:.3e}, max={max_row_norm:.3e}) exceeds "
                f"warn threshold {dynamic_range_warn:.3e}"
            )

        if (
            compute_svd_cond
            and nonfinite_count == 0
            and n_rows > 0
            and n_cols > 0
            and max(n_rows, n_cols) <= _MAX_SVD_DIM
        ):
            svals = np.linalg.svd(work, compute_uv=False)
            if svals.size > 0:
                if svals[0] == 0.0 or svals[-1] == 0.0:
                    cond_2 = math.inf
                else:
                    cond_2 = float(svals[0] / svals[-1])
                if cond_2 > dynamic_range_warn:
                    warnings_list.append(
                        f"{name}: 2-norm condition number cond_2={cond_2:.3e} "
                        f"exceeds warn threshold {dynamic_range_warn:.3e}"
                    )

        if (
            nonfinite_count == 0
            and n_rows > 0
            and n_cols > 0
            and (
                col_dyn > dynamic_range_warn
                or row_dyn > dynamic_range_warn
                or subnormal_risk
            )
        ):
            rec_eq = _recommend_radix2_equilibration(work)
    else:
        dynamic_range = entry_dyn
        if nz_vals.size > 0:
            min_col_norm = float(np.min(nz_vals))
            max_col_norm = float(np.max(nz_vals))
        if dynamic_range_fail is not None and dynamic_range > dynamic_range_fail:
            errors_list.append(
                f"{name}: entry dynamic range {dynamic_range:.3e} exceeds "
                f"fail threshold {dynamic_range_fail:.3e}"
            )
        elif dynamic_range > dynamic_range_warn:
            warnings_list.append(
                f"{name}: entry dynamic range {dynamic_range:.3e} exceeds "
                f"warn threshold {dynamic_range_warn:.3e}"
            )

    ok = len(errors_list) == 0
    stmt = (
        f"operator {name!r} (shape={tuple(arr.shape)}, dtype={spec.name}) "
        f"conditioning check {'PASSED' if ok else 'FAILED'}: "
        f"dynamic_range={dynamic_range:.3e}, dead_cols={len(dead_columns)}, "
        f"underflow={underflow_count}"
    )
    fact = _make_exact_fact(
        kind="operator-conditioning",
        owner=name,
        detail=f"{name}:{spec.name}:{tuple(arr.shape)}",
        statement=stmt,
        passed=ok,
        provenance={
            "shape": tuple(arr.shape),
            "dtype": spec.name,
            "dynamic_range": dynamic_range,
            "row_dynamic_range": row_dyn,
            "min_col_norm": min_col_norm,
            "max_col_norm": max_col_norm,
            "dead_columns": dead_columns,
            "dead_rows": dead_rows,
            "cond_2": cond_2,
            "subnormal_risk": subnormal_risk,
            "underflow_count": underflow_count,
            "overflow_count": overflow_count,
        },
    )
    return ConditioningReport(
        name=name,
        ok=ok,
        warnings=tuple(warnings_list),
        errors=tuple(errors_list),
        dynamic_range=dynamic_range,
        min_col_norm=min_col_norm,
        max_col_norm=max_col_norm,
        dead_columns=dead_columns,
        dead_rows=dead_rows,
        cond_2=cond_2,
        subnormal_risk=subnormal_risk,
        underflow_count=underflow_count,
        recommended_equilibration=rec_eq,
        shape=tuple(arr.shape),
        dtype=spec.name,
        row_dynamic_range=row_dyn,
        min_row_norm=min_row_norm,
        max_row_norm=max_row_norm,
        entry_dynamic_range=entry_dyn,
        subnormal_count=subnormal_count,
        overflow_count=overflow_count,
        facts=(fact,),
    )


def check_conditioning(
    matrix_or_tables: Any,
    *,
    name: str = "operator",
    dynamic_range_warn: float = 1e8,
    dynamic_range_fail: float | None = None,
    check_dead_columns: bool = False,
    check_dead_rows: bool = False,
    compute_svd_cond: bool = True,
    dtype: Any | None = None,
) -> ConditioningReport:
    """Audit operator conditioning, dynamic range, dead modes, and range hazards.

    Accepts a NumPy array, :class:`~loopty.ir.table.Table`, mapping of named
    tables, or a Loopty ``Derivation`` / ``Kernel`` / ``Schedule`` / ``Term``
    (auditing all floating/complex constant tables attached to its IR).

    When ``dtype`` is ``None`` (default), each array or table is judged in its
    own floating-point format (e.g. ``fp32`` for a ``float32`` table).
    Non-finite values, overflow, and flush-to-zero underflow always fail
    (``ok=False``); dynamic range exceeding ``dynamic_range_warn`` and dead
    columns/rows are reported as warnings unless ``dynamic_range_fail`` or
    ``check_dead_columns`` / ``check_dead_rows`` is enabled.
    """
    _check_pos_finite(dynamic_range_warn, "dynamic_range_warn")
    if dynamic_range_fail is not None:
        _check_pos_finite(dynamic_range_fail, "dynamic_range_fail")
    explicit_spec = get_precision_spec(dtype) if dtype is not None else None

    tables_map: Mapping[str, Any] | None = None
    if isinstance(matrix_or_tables, Mapping):
        tables_map = matrix_or_tables
    else:
        extracted = _extract_tables_from_ir(matrix_or_tables)
        if extracted is not None:
            tables_map = extracted

    if tables_map is not None:
        if not tables_map:
            empty_dtype = explicit_spec.name if explicit_spec is not None else "fp64"
            fact = _make_exact_fact(
                kind="operator-conditioning",
                owner=name,
                detail=f"{name}:empty",
                statement=f"operator {name!r} has no floating constant tables to audit",
                passed=True,
                provenance={"table_count": 0},
            )
            return ConditioningReport(
                name=name,
                ok=True,
                warnings=(),
                errors=(),
                dynamic_range=1.0,
                min_col_norm=0.0,
                max_col_norm=0.0,
                dead_columns=(),
                dead_rows=(),
                cond_2=None,
                subnormal_risk=False,
                underflow_count=0,
                recommended_equilibration=None,
                dtype=empty_dtype,
                facts=(fact,),
                per_table={},
            )
        per_table: dict[str, ConditioningReport] = {}
        all_warnings: list[str] = []
        all_errors: list[str] = []
        all_facts: list[Any] = []
        worst_dyn = 1.0
        worst_row_dyn = 1.0
        worst_entry_dyn = 1.0
        min_cn_vals: list[float] = []
        max_cn = 0.0
        conds: list[float] = []
        sub_risk = False
        sub_count = 0
        uf_count = 0
        of_count = 0
        first_rec_eq: tuple[np.ndarray, np.ndarray] | None = None
        seen_dtypes: list[str] = []
        for tbl_name, tbl_val in tables_map.items():
            sub = _audit_single_array(
                tbl_val,
                name=str(tbl_name),
                dynamic_range_warn=dynamic_range_warn,
                dynamic_range_fail=dynamic_range_fail,
                check_dead_columns=check_dead_columns,
                check_dead_rows=check_dead_rows,
                compute_svd_cond=compute_svd_cond,
                dtype=dtype,
            )
            per_table[str(tbl_name)] = sub
            seen_dtypes.append(sub.dtype)
            all_warnings.extend(sub.warnings)
            all_errors.extend(sub.errors)
            all_facts.extend(sub.facts)
            worst_dyn = max(worst_dyn, sub.dynamic_range)
            worst_row_dyn = max(worst_row_dyn, sub.row_dynamic_range)
            worst_entry_dyn = max(worst_entry_dyn, sub.entry_dynamic_range)
            if sub.min_col_norm > 0.0:
                min_cn_vals.append(sub.min_col_norm)
            max_cn = max(max_cn, sub.max_col_norm)
            if sub.cond_2 is not None:
                conds.append(sub.cond_2)
            sub_risk = sub_risk or sub.subnormal_risk
            sub_count += sub.subnormal_count
            uf_count += sub.underflow_count
            of_count += sub.overflow_count
            if first_rec_eq is None and sub.recommended_equilibration is not None:
                first_rec_eq = sub.recommended_equilibration

        agg_dtype = (
            explicit_spec.name
            if explicit_spec is not None
            else (seen_dtypes[0] if len(set(seen_dtypes)) == 1 else "mixed")
        )
        return ConditioningReport(
            name=name,
            ok=len(all_errors) == 0,
            warnings=tuple(all_warnings),
            errors=tuple(all_errors),
            dynamic_range=worst_dyn,
            min_col_norm=min(min_cn_vals) if min_cn_vals else 0.0,
            max_col_norm=max_cn,
            dead_columns=tuple(
                col for sub in per_table.values() for col in sub.dead_columns
            ),
            dead_rows=tuple(
                row for sub in per_table.values() for row in sub.dead_rows
            ),
            cond_2=max(conds) if conds else None,
            subnormal_risk=sub_risk,
            underflow_count=uf_count,
            recommended_equilibration=first_rec_eq,
            dtype=agg_dtype,
            row_dynamic_range=worst_row_dyn,
            entry_dynamic_range=worst_entry_dyn,
            subnormal_count=sub_count,
            overflow_count=of_count,
            facts=tuple(all_facts),
            per_table=per_table,
        )

    return _audit_single_array(
        matrix_or_tables,
        name=name,
        dynamic_range_warn=dynamic_range_warn,
        dynamic_range_fail=dynamic_range_fail,
        check_dead_columns=check_dead_columns,
        check_dead_rows=check_dead_rows,
        compute_svd_cond=compute_svd_cond,
        dtype=dtype,
    )


def check_sparse_pack(
    dense: Any,
    val: Any,
    col: Any,
    *,
    nnz_per_row: Any = None,
    tol: float = 1e-14,
    name: str = "sparse_operator",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    dynamic_range_warn: float = 1e8,
    dtype: Any | None = None,
) -> ConditioningReport:
    """Verify a sparse-packed ``(val, col)`` table against its dense reference.

    Catches non-finite values, out-of-bounds column indices (including padded
    entries when ``nnz_per_row`` is omitted), silent mode truncation (dropped
    columns/rows), and per-column relative error exceeding ``tol``.
    """
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    tol_f = float(tol)

    dense_arr = _unwrap_array(dense)
    if dense_arr.ndim != 2:
        raise ValueError(
            f"check_sparse_pack expects a 2D dense matrix, got shape {dense_arr.shape}"
        )
    spec = _spec_for_array(dense_arr, dtype)
    dense_work = np.asarray(
        dense_arr, dtype=np.complex128 if np.iscomplexobj(dense_arr) else np.float64
    )
    n_rows, n_cols = int(dense_work.shape[0]), int(dense_work.shape[1])

    val_arr = _unwrap_array(val)
    col_arr = _unwrap_array(col)
    if col_arr.dtype.kind not in "iu" and col_arr.size:
        raise TypeError(f"col must hold integers, got {col_arr.dtype}")

    errors_list: list[str] = []
    warnings_list: list[str] = []

    dense_nonfin = int(np.size(dense_work) - np.count_nonzero(np.isfinite(dense_work)))
    if dense_nonfin > 0:
        errors_list.append(
            f"{name}: dense reference contains {dense_nonfin} non-finite "
            f"(NaN/Inf) entries"
        )

    hat = np.zeros_like(dense_work)
    if val_arr.ndim == 2 and col_arr.ndim == 2:
        if val_arr.shape != col_arr.shape:
            raise ValueError(
                f"val shape {val_arr.shape} does not match col shape {col_arr.shape}"
            )
        if val_arr.shape[0] != n_rows:
            raise ValueError(
                f"val row count {val_arr.shape[0]} does not match dense row count "
                f"{n_rows}"
            )
        max_nnz = int(val_arr.shape[1])
        if nnz_per_row is not None:
            nnz_arr = np.asarray(nnz_per_row, dtype=np.int64)
            if nnz_arr.shape != (n_rows,):
                raise ValueError(
                    f"nnz_per_row shape {nnz_arr.shape} != ({n_rows},)"
                )
            if np.any(nnz_arr < 0) or np.any(nnz_arr > max_nnz):
                raise ValueError(
                    f"nnz_per_row entries must lie in [0, {max_nnz}]"
                )
            mask = np.arange(max_nnz)[None, :] < nnz_arr[:, None]
        else:
            mask = np.ones((n_rows, max_nnz), dtype=bool)
        r_idx, k_idx = np.nonzero(mask)
        c_idx = np.asarray(col_arr[r_idx, k_idx], dtype=np.int64)
        v_flat = val_arr[r_idx, k_idx]
        val_nonfin = int(v_flat.size - np.count_nonzero(np.isfinite(v_flat)))
        if val_nonfin > 0:
            errors_list.append(
                f"{name}: sparse pack values contain {val_nonfin} non-finite "
                f"(NaN/Inf) entries"
            )
        oob = (c_idx < 0) | (c_idx >= n_cols)
        if np.any(oob):
            bad_cols = c_idx[oob][:8].tolist()
            errors_list.append(
                f"{name}: sparse pack contains out-of-bounds column indices "
                f"{bad_cols} for n_cols={n_cols}"
            )
        valid = (~oob) & np.isfinite(v_flat)
        if np.any(valid):
            np.add.at(hat, (r_idx[valid], c_idx[valid]), v_flat[valid])
    elif val_arr.ndim == 1 and col_arr.ndim == 1 and nnz_per_row is not None:
        nnz_arr = np.asarray(nnz_per_row, dtype=np.int64)
        if nnz_arr.shape != (n_rows,) or int(np.sum(nnz_arr)) != val_arr.size:
            raise ValueError(
                "1D sparse pack requires nnz_per_row of shape (n_rows,) summing "
                "to len(val)"
            )
        if col_arr.size != val_arr.size:
            raise ValueError(
                f"val length {val_arr.size} != col length {col_arr.size}"
            )
        val_nonfin = int(val_arr.size - np.count_nonzero(np.isfinite(val_arr)))
        if val_nonfin > 0:
            errors_list.append(
                f"{name}: sparse pack values contain {val_nonfin} non-finite "
                f"(NaN/Inf) entries"
            )
        r_idx = np.repeat(np.arange(n_rows, dtype=np.int64), nnz_arr)
        c_idx = np.asarray(col_arr, dtype=np.int64)
        oob = (c_idx < 0) | (c_idx >= n_cols)
        if np.any(oob):
            errors_list.append(
                f"{name}: sparse pack contains out-of-bounds column indices "
                f"{c_idx[oob][:8].tolist()} for n_cols={n_cols}"
            )
        valid = (~oob) & np.isfinite(val_arr)
        if np.any(valid):
            np.add.at(hat, (r_idx[valid], c_idx[valid]), val_arr[valid])
    else:
        raise ValueError(
            "check_sparse_pack expects 2D (n_rows, max_nnz) val/col arrays "
            "(or 1D val/col with nnz_per_row)"
        )

    col_norms_raw = _safe_l2_norm(dense_work, axis=0)
    row_norms_raw = _safe_l2_norm(dense_work, axis=1)
    assert isinstance(col_norms_raw, np.ndarray)
    assert isinstance(row_norms_raw, np.ndarray)
    col_norms = col_norms_raw
    row_norms = row_norms_raw

    col_has_nz = (
        np.any(dense_work != 0, axis=0)
        if n_rows > 0
        else np.zeros(n_cols, dtype=bool)
    )
    row_has_nz = (
        np.any(dense_work != 0, axis=1)
        if n_cols > 0
        else np.zeros(n_rows, dtype=bool)
    )
    hat_col_has_nz = (
        np.any(hat != 0, axis=0) if n_rows > 0 else np.zeros(n_cols, dtype=bool)
    )
    hat_row_has_nz = (
        np.any(hat != 0, axis=1) if n_cols > 0 else np.zeros(n_rows, dtype=bool)
    )

    nz_cols = col_norms[np.isfinite(col_norms) & (col_norms > 0.0)]
    nz_rows = row_norms[np.isfinite(row_norms) & (row_norms > 0.0)]
    min_col_norm = float(np.min(nz_cols)) if nz_cols.size > 0 else 0.0
    max_col_norm = float(np.max(nz_cols)) if nz_cols.size > 0 else 0.0
    col_dyn = max_col_norm / min_col_norm if min_col_norm > 0.0 else 1.0
    min_row_norm = float(np.min(nz_rows)) if nz_rows.size > 0 else 0.0
    max_row_norm = float(np.max(nz_rows)) if nz_rows.size > 0 else 0.0
    row_dyn = max_row_norm / min_row_norm if min_row_norm > 0.0 else 1.0

    dropped_cols = tuple(
        int(j) for j in range(n_cols) if col_has_nz[j] and not hat_col_has_nz[j]
    )
    dropped_rows = tuple(
        int(i) for i in range(n_rows) if row_has_nz[i] and not hat_row_has_nz[i]
    )

    diff = dense_work - hat
    diff_col_norms_raw = _safe_l2_norm(diff, axis=0)
    assert isinstance(diff_col_norms_raw, np.ndarray)
    diff_col_norms = diff_col_norms_raw

    col_rel_errs = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        if col_has_nz[j]:
            cn = float(col_norms[j])
            dn = float(diff_col_norms[j])
            if not math.isfinite(cn) or not math.isfinite(dn):
                col_rel_errs[j] = math.nan
            elif cn > 0.0:
                col_rel_errs[j] = dn / cn
            else:
                col_rel_errs[j] = 0.0 if dn == 0.0 else math.inf
        elif hat_col_has_nz[j]:
            col_rel_errs[j] = math.inf

    if n_cols > 0:
        max_col_rel_err = (
            math.nan
            if bool(np.any(np.isnan(col_rel_errs)))
            else float(np.max(col_rel_errs))
        )
    else:
        max_col_rel_err = 0.0

    frob_norm = float(_safe_l2_norm(dense_work))
    diff_frob = float(_safe_l2_norm(diff))
    if not math.isfinite(frob_norm) or not math.isfinite(diff_frob):
        frobenius_rel_err = math.nan
    elif frob_norm > 0.0:
        frobenius_rel_err = diff_frob / frob_norm
    else:
        frobenius_rel_err = 0.0 if diff_frob == 0.0 else math.inf

    if dropped_cols and not allow_dropped_columns:
        sample_info = ", ".join(
            f"col {j} (norm={col_norms[j]:.3e})" for j in dropped_cols[:8]
        )
        more = (
            f", ... (+{len(dropped_cols) - 8} more)" if len(dropped_cols) > 8 else ""
        )
        errors_list.append(
            f"{name}: sparse pack silently dropped {len(dropped_cols)} nonzero "
            f"column(s): [{sample_info}{more}]; column dynamic_range={col_dyn:.3e} "
            f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}). Use "
            f"pack_sparse_verified(..., mode='relative'|'structural') or "
            f"column equilibration."
        )
    if dropped_rows and not allow_dropped_rows:
        errors_list.append(
            f"{name}: sparse pack dropped {len(dropped_rows)} nonzero row(s): "
            f"{list(dropped_rows[:16])}"
        )

    tol_slack = tol_f * (1.0 + 1e-12)
    bad_rel_cols = tuple(
        int(j)
        for j in range(n_cols)
        if (col_has_nz[j] or hat_col_has_nz[j])
        and not (allow_dropped_columns and j in dropped_cols)
        and not (col_rel_errs[j] <= tol_slack)
    )
    if bad_rel_cols:
        errors_list.append(
            f"{name}: {len(bad_rel_cols)} column(s) exceed relative error budget "
            f"tol={tol_f:.3e} (max_col_rel_err={max_col_rel_err:.3e}, "
            f"cols={list(bad_rel_cols[:12])})"
        )

    if col_dyn > dynamic_range_warn:
        warnings_list.append(
            f"{name}: dense operator column dynamic_range={col_dyn:.3e} "
            f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}) exceeds "
            f"warn threshold {dynamic_range_warn:.3e}; consider equilibration"
        )

    fin_dense = dense_work[np.isfinite(dense_work)]
    abs_vals = np.abs(fin_dense).ravel()
    nz_vals = abs_vals[abs_vals > 0.0]
    underflow_count = int(np.count_nonzero(nz_vals < spec.min_subnormal))
    subnormal_count = int(
        np.count_nonzero((nz_vals >= spec.min_subnormal) & (nz_vals < spec.min_normal))
    )
    overflow_count = int(np.count_nonzero(nz_vals > spec.max_val)) + dense_nonfin
    subnormal_risk = bool(subnormal_count > 0 or underflow_count > 0)
    entry_dyn = (
        float(np.max(nz_vals) / np.min(nz_vals)) if nz_vals.size > 0 else 1.0
    )

    rec_eq: tuple[np.ndarray, np.ndarray] | None = None
    if (
        n_rows > 0
        and n_cols > 0
        and dense_nonfin == 0
        and (
            col_dyn > dynamic_range_warn
            or row_dyn > dynamic_range_warn
            or subnormal_risk
        )
    ):
        rec_eq = _recommend_radix2_equilibration(dense_work)

    cond_2: float | None = None
    if (
        n_rows > 0
        and n_cols > 0
        and max(n_rows, n_cols) <= _MAX_SVD_DIM
        and dense_nonfin == 0
    ):
        svals = np.linalg.svd(dense_work, compute_uv=False)
        if svals.size > 0:
            cond_2 = (
                math.inf
                if svals[0] == 0.0 or svals[-1] == 0.0
                else float(svals[0] / svals[-1])
            )

    all_dead_cols = (
        tuple(int(j) for j in range(n_cols) if not hat_col_has_nz[j])
        if n_rows > 0
        else ()
    )
    all_dead_rows = (
        tuple(int(i) for i in range(n_rows) if not hat_row_has_nz[i])
        if n_cols > 0
        else ()
    )
    ok = len(errors_list) == 0
    fact = _make_exact_fact(
        kind="sparse-pack-audit",
        owner=name,
        detail=f"{name}:tol={tol_f:.3e}",
        statement=(
            f"sparse pack of {name!r} (shape={(n_rows, n_cols)}) "
            f"{'PASSED' if ok else 'FAILED'}: max_col_rel_err={max_col_rel_err:.3e}, "
            f"dropped_columns={len(dropped_cols)}, tol={tol_f:.3e}"
        ),
        passed=ok,
        provenance={
            "shape": (n_rows, n_cols),
            "tol": tol_f,
            "max_col_rel_err": max_col_rel_err,
            "frobenius_rel_err": frobenius_rel_err,
            "dropped_columns": dropped_cols,
            "dropped_rows": dropped_rows,
            "dynamic_range": col_dyn,
        },
    )
    return ConditioningReport(
        name=name,
        ok=ok,
        warnings=tuple(warnings_list),
        errors=tuple(errors_list),
        dynamic_range=col_dyn,
        min_col_norm=min_col_norm,
        max_col_norm=max_col_norm,
        dead_columns=dropped_cols if dropped_cols else all_dead_cols,
        dead_rows=dropped_rows if dropped_rows else all_dead_rows,
        cond_2=cond_2,
        subnormal_risk=subnormal_risk,
        underflow_count=underflow_count,
        recommended_equilibration=rec_eq,
        shape=(n_rows, n_cols),
        dtype=spec.name,
        row_dynamic_range=row_dyn,
        min_row_norm=min_row_norm,
        max_row_norm=max_row_norm,
        entry_dynamic_range=entry_dyn,
        subnormal_count=subnormal_count,
        overflow_count=overflow_count,
        max_col_rel_err=max_col_rel_err,
        frobenius_rel_err=frobenius_rel_err,
        facts=(fact,),
    )


# }}}
