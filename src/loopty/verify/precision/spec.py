"""Precision specifications, error-budget plans, and recommendation engine.

Zero heavy top-level imports (preserves Loopty's lazy import boundary)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from loopty.perf.roofline import HardwareProfile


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
        array_name: str | None = None,
        stage_name: str | None = None,
        effective_floor: float | None = None,
        target_tol: float | None = None,
        report: Any = None,
    ) -> None:
        super().__init__(message)
        self.spec = spec
        self.estimated_error = estimated_error
        self.eps = eps if eps is not None else target_tol
        self.fact = fact
        self.array_name = array_name
        self.stage_name = stage_name
        self.effective_floor = (
            effective_floor if effective_floor is not None else estimated_error
        )
        self.target_tol = target_tol if target_tol is not None else eps
        self.report = report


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


def _json_float(value: float) -> float | str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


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
