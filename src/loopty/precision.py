"""Mixed-precision specifications, transforms, and stage-by-stage observability.

Zero heavy top-level imports (no ``loopy``, ``islpy``, ``pyopencl``, or
``lanky`` at import time), preserving Loopty's lazy import boundary.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from loopty.roofline import _PROFILE_ALIASES, HARDWARE_PROFILES, HardwareProfile

__all__ = [
    "PRECISION_SPECS",
    "FP8ScaledBlock",
    "MixedPrecisionCompiled",
    "MixedPrecisionSchedule",
    "NVFP4Block",
    "PrecisionBudgetError",
    "PrecisionPlan",
    "PrecisionSpec",
    "PrecisionTraceReport",
    "PrecisionTracer",
    "StagePrecisionStats",
    "cast_precision",
    "check_precision_budget",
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
    "quantize_tensor",
    "recommend_precision",
    "select_minimal_precision",
    "trace_precision",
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


_FP32_VS_FP64_MULT: float = float(
    round(
        HARDWARE_PROFILES["hopper_gpu"].scalar_fp32_gflops
        / HARDWARE_PROFILES["hopper_gpu"].scalar_fp64_gflops
    )
)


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
        decided_by="loopty.precision",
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


_EXACT_ORACLE = "loopty.precision"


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
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        f32 = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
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
    from loopty.flow import statement_accesses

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
    from loopty.contract import native_storage
    from loopty.term import ArrType

    elem = ptype.dtype if isinstance(ptype, ArrType) else ptype
    dt = native_storage(elem)
    if dt is None:
        try:
            dt = np.dtype(elem)
        except TypeError:
            return False
    return dt.kind in ("f", "c")


def _compiled_param_dtype(ptype: Any) -> np.dtype | None:
    from loopty.contract import compiled_storage
    from loopty.term import ArrType

    return compiled_storage(ptype.dtype if isinstance(ptype, ArrType) else ptype)


class MixedPrecisionCompiled:
    """Compiled callable returned by :meth:`MixedPrecisionSchedule.compiled`."""

    def __init__(
        self,
        mp_schedule: MixedPrecisionSchedule,
        compiled_fn: Any,
        *,
        queue: Any = None,
    ) -> None:
        self.mp_schedule = mp_schedule
        self._compiled = compiled_fn
        self._queue = queue
        self._term = mp_schedule.schedule.source.term
        self._reads, self._writes, self._param_types = _extract_param_rw(self._term)
        self._param_order = tuple(name for name, _ in self._term.params)
        self.last_overflow_count: int = 0
        self.last_underflow_count: int = 0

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
            if isinstance(val, np.ndarray):
                if is_read:
                    q = quantize_tensor(val, spec, per_box_scale=mp.per_block_scale)
                    overflow_total += int(np.sum(np.isinf(q)))
                    underflow_total += int(np.sum((val != 0) & (q == 0)))
                    work = np.ascontiguousarray(q, dtype=want_dt)
                else:
                    work = np.empty(val.shape, dtype=want_dt)
                call_kwargs[name] = work
                if is_written:
                    writebacks.append((name, val, work))
            else:
                q_scalar = quantize_tensor(np.asarray(val), spec, per_box_scale=False)
                call_kwargs[name] = want_dt.type(q_scalar.item())

        result = self._compiled(**call_kwargs)
        for _name, caller_arr, work_arr in writebacks:
            q_out = quantize_tensor(work_arr, spec, per_box_scale=mp.per_block_scale)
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
        from loopty.executor import emit_code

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
    from loopty._pipeline.arena import (
        LoopStage,
        Stage,
        _binding_target,
        _eval_dim_expr,
        _stage_rw_params,
        _stage_term,
    )
    from loopty.term import ArrType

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
