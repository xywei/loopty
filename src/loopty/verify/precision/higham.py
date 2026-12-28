"""Exact rational Higham roundoff and dynamic-range decision procedures.

Zero heavy top-level imports (preserves Loopty's lazy import boundary)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from .spec import (
    PRECISION_SPECS,
    PrecisionSpec,
    get_precision_spec,
)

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
