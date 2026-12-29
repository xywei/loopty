"""Piecewise interval-guarded regime stitching for special functions."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .continued_fraction import (
    continued_fraction,
    erfc_cf,
    exp1_cf,
)
from .core import (
    _EULER_GAMMA,
    _INV_SQRT_PI,
    SeriesDerivationResult,
    SeriesRefusal,
    _make_fact,
    _validate_tol,
    _verify_kernel_isl,
)

# {{{ 5. Piecewise Regime Stitching (DLMF Ch. 2-3 / NR Ch. 6 / Herbie)


@dataclass(frozen=True)
class RegimeSpec:
    """One mathematical regime on ``[lo, hi]`` with expression builder ``builder``."""

    lo: float
    hi: float
    builder: Callable[[Any], Any]
    name: str = ""

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi) or not (self.lo < self.hi):
            raise SeriesRefusal(
                f"RegimeSpec requires lo < hi, got ({self.lo!r}, {self.hi!r})"
            )


def _make_interval_guard_class() -> type:
    """Lazily construct ``IntervalGuard`` compatible with ``Schedule.fast_path``."""
    from loopty.schedule.guards import Aligned

    @dataclass(frozen=True, init=False)
    class _IntervalGuard(Aligned):
        """Runtime ``Guard`` verifying every entry lies in ``[lo, hi]``."""

        array_name: str
        lo: float
        hi: float

        def __init__(self, array_name: str, lo: float, hi: float) -> None:
            if not array_name or not array_name.isidentifier():
                raise ValueError(f"invalid array_name {array_name!r}")
            lo_f, hi_f = float(lo), float(hi)
            if not (lo_f <= hi_f):
                raise ValueError(
                    f"IntervalGuard requires lo <= hi, got ({lo_f}, {hi_f})"
                )
            object.__setattr__(self, "array_name", array_name)
            object.__setattr__(self, "lo", lo_f)
            object.__setattr__(self, "hi", hi_f)
            object.__setattr__(self, "alignment_bytes", 1)

        @property
        def is_presburger(self) -> bool:
            return False

        def referenced_params(self) -> frozenset[str]:
            return frozenset()

        def eval_runtime(self, bindings: Mapping[str, Any]) -> bool:
            if self.array_name not in bindings:
                return False
            import numpy as np

            raw = bindings[self.array_name]
            arr = raw.numpy() if hasattr(raw, "numpy") and callable(raw.numpy) else raw
            np_arr = np.asarray(arr)
            if np_arr.size == 0:
                return True
            if np.issubdtype(np_arr.dtype, np.floating) and np.isnan(np_arr).any():
                return False
            return bool(np.all((np_arr >= self.lo) & (np_arr <= self.hi)))

        def to_c_expr(self) -> None:
            return None

        def to_isl_constraints(self, params: Any = None) -> None:
            return None

        def __str__(self) -> str:
            return f"interval({self.array_name}, [{self.lo}, {self.hi}])"

    _IntervalGuard.__name__ = "IntervalGuard"
    _IntervalGuard.__qualname__ = "IntervalGuard"
    return _IntervalGuard


def IntervalGuard(array_name: str, lo: float, hi: float) -> Any:
    """Create a ``loopty.schedule.guards.Guard`` checking ``lo <= arr <= hi`` at
    runtime."""
    cls = _make_interval_guard_class()
    return cls(array_name=array_name, lo=float(lo), hi=float(hi))


def _sample_interval(lo: float, hi: float, count: int) -> list[float]:
    """Dense linear + log samples including endpoints and near-boundary points."""
    import numpy as np

    pts: list[float] = [lo, hi]
    eps = max(1e-14 * max(abs(lo), abs(hi), 1.0), 1e-300)
    if lo + eps < hi:
        pts.append(lo + eps)
    if hi - eps > lo:
        pts.append(hi - eps)
    pts.extend(np.linspace(lo, hi, max(8, count)).tolist())
    if lo > 0.0 and hi / lo > 2.0:
        pts.extend(np.geomspace(lo, hi, max(8, count)).tolist())
    return sorted(set(pts))


def _point_error(
    got: float,
    want: float,
    error_mode: Literal["rel", "abs", "mixed"],
    abs_floor: float,
) -> float:
    if not (math.isfinite(got) and math.isfinite(want)):
        return math.inf
    diff = abs(got - want)
    if error_mode == "abs":
        return diff
    if error_mode == "rel":
        denom = abs(want)
        return diff / denom if denom > 0.0 else diff
    # mixed
    return diff / max(abs(want), abs_floor)


def stitch_regimes(
    regimes: Sequence[RegimeSpec | tuple[tuple[float, float], Callable[[Any], Any]]],
    *,
    domain: tuple[float, float],
    tol: float,
    reference: Callable[[float], float],
    mode: Literal["branchless", "fast_path"] = "branchless",
    error_mode: Literal["rel", "abs", "mixed"] = "rel",
    abs_floor: float = 1e-30,
    samples_per_regime: int = 128,
    name: str = "stitched_regimes",
) -> SeriesDerivationResult:
    """Verify and stitch piecewise mathematical regimes into a Loopty ``@kernel``.

    Checks:
    1. **Complete domain coverage** — refuses cleanly via :class:`SeriesRefusal` if any
       gap exists inside ``domain = (a, b)``.
    2. **Uniform worst-case error ``<= tol``** — densely verifies every regime interior,
       endpoints, and crossover boundaries against ``reference``, refusing cleanly if
       any point exceeds ``tol``.

    Lowering modes:
    - ``mode="branchless"``: nested ``loopty.math.where`` with safe interval clamping
      (``fmin``/``fmax``) so inactive branches never hit out-of-domain singularities
      (100% SIMD/GPU friendly).
    - ``mode="fast_path"``: additionally constructs per-regime specialized ``@kernel``s
      and ``IntervalGuard``s compatible with ``Schedule.fast_path``.
    """
    if not regimes:
        raise SeriesRefusal("stitch_regimes requires at least one regime")
    tol_val = _validate_tol(tol)
    dom_lo, dom_hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(dom_lo) and math.isfinite(dom_hi) and dom_lo < dom_hi):
        raise SeriesRefusal(
            f"stitch_regimes requires finite domain lo < hi, got {domain!r}"
        )
    if mode not in ("branchless", "fast_path"):
        raise SeriesRefusal(f"mode must be 'branchless' or 'fast_path', got {mode!r}")

    normalized: list[RegimeSpec] = []
    for idx, r in enumerate(regimes):
        if isinstance(r, RegimeSpec):
            spec = RegimeSpec(
                lo=float(r.lo),
                hi=float(r.hi),
                builder=r.builder,
                name=r.name or f"regime_{idx}",
            )
        else:
            (rlo, rhi), bld = r
            spec = RegimeSpec(
                lo=float(rlo), hi=float(rhi), builder=bld, name=f"regime_{idx}"
            )
        normalized.append(spec)

    # Sort by lo, keep only regimes intersecting [dom_lo, dom_hi]
    ordered = sorted(normalized, key=lambda r: (r.lo, -r.hi))
    active = [r for r in ordered if r.hi >= dom_lo and r.lo <= dom_hi]
    if not active:
        raise SeriesRefusal(f"no regimes intersect target domain [{dom_lo}, {dom_hi}]")

    # Verify full coverage with zero gaps and build partition breakpoints
    if active[0].lo > dom_lo:
        raise SeriesRefusal(
            f"domain coverage gap at lower bound: domain starts at {dom_lo}, "
            f"earliest regime {active[0].name!r} starts at {active[0].lo}"
        )

    # Greedily select covering sequence and verify contiguous coverage
    selected: list[tuple[float, float, RegimeSpec]] = []
    cursor = dom_lo
    idx = 0
    while cursor < dom_hi and idx < len(active):
        # Among regimes starting <= cursor, pick the earliest ending one first
        best: RegimeSpec | None = None
        for cand in active:
            if cand.lo <= cursor and cand.hi > cursor:
                if best is None or cand.hi < best.hi:
                    # Keep tighter/earlier regime first so 3-regime splits stay intact
                    best = cand
        if best is None:
            # Find next regime start to report exact gap
            future = [r.lo for r in active if r.lo > cursor]
            nxt = min(future) if future else dom_hi
            raise SeriesRefusal(
                f"domain coverage gap on ({cursor}, {nxt}) inside [{dom_lo}, {dom_hi}]"
            )
        sub_hi = min(best.hi, dom_hi)
        selected.append((cursor, sub_hi, best))
        cursor = sub_hi
        idx += 1

    if cursor < dom_hi:
        raise SeriesRefusal(
            f"domain coverage gap at upper bound: covered up to {cursor}, "
            f"target domain ends at {dom_hi}"
        )

    # Build branchless clamped scalar expression
    from loopty import Arr, DType, Fin, Real, dims, kernel
    from loopty.math import fmax, fmin, where

    def _clamped_eval(
        xv: Any, sub_lo: float, sub_hi: float, bld: Callable[[Any], Any]
    ) -> Any:
        # Clamp inactive-branch argument into [sub_lo, sub_hi] to prevent NaN/Inf
        safe_x = fmin(fmax(xv, sub_lo), sub_hi)
        return bld(safe_x)

    def stitched_expr(xv: Any) -> Any:
        sub_lo_last, sub_hi_last, reg_last = selected[-1]
        expr = _clamped_eval(xv, sub_lo_last, sub_hi_last, reg_last.builder)
        for sub_lo, sub_hi, reg in reversed(selected[:-1]):
            expr = where(
                xv <= sub_hi,
                _clamped_eval(xv, sub_lo, sub_hi, reg.builder),
                expr,
            )
        return expr

    # Verify uniform worst-case error across every regime + crossover points
    worst_err = 0.0
    worst_x = dom_lo
    worst_regime = selected[0][2].name
    per_regime_errors: dict[str, float] = {}

    for sub_lo, sub_hi, reg in selected:
        reg_worst = 0.0
        pts = _sample_interval(sub_lo, sub_hi, samples_per_regime)
        for pt in pts:
            want = float(reference(pt))
            got_reg = float(reg.builder(pt))
            got_stitched = float(stitched_expr(pt))
            err = max(
                _point_error(got_reg, want, error_mode, abs_floor),
                _point_error(got_stitched, want, error_mode, abs_floor),
            )
            if err > reg_worst:
                reg_worst = err
            if err > worst_err:
                worst_err = err
                worst_x = pt
                worst_regime = reg.name
            if err > tol_val:
                raise SeriesRefusal(
                    f"regime {reg.name!r} on [{sub_lo}, {sub_hi}] "
                    f"exceeds tol={tol_val:.3e}: "
                    f"error={err:.3e} at x={pt!r} (got={got_stitched!r}, want={want!r})"
                )
        per_regime_errors[reg.name] = reg_worst

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def stitched_kernel(x: Arr[Fin[n], T], out: Arr[Fin[n], T]) -> None:
        for i in out.dom:
            out[i] = stitched_expr(x[i])

    stitched_kernel.__name__ = name

    # Optional fast_path lowering: per-regime specialized kernels + IntervalGuards
    fast_path_meta: dict[str, Any] = {}
    if mode == "fast_path":
        from loopty import Schedule
        from loopty.schedule.guards import DispatchBranch, DispatchSchedule

        guards: list[Any] = []
        regime_kernels: dict[str, Any] = {}
        branches: list[Any] = []
        for sub_lo, sub_hi, reg in selected:
            g = IntervalGuard("x", sub_lo, sub_hi)
            guards.append(g)

            def _make_reg_kernel(lo_v: float, hi_v: float, r_spec: RegimeSpec) -> Any:
                from loopty import Arr, DType, Fin, Real, dims, kernel

                (n_loc,) = dims("n")
                T_loc = DType("T", default=Real, kind="floating")

                @kernel
                def reg_k(
                    x: Arr[Fin[n_loc], T_loc], out: Arr[Fin[n_loc], T_loc]
                ) -> None:
                    for i in out.dom:
                        out[i] = _clamped_eval(x[i], lo_v, hi_v, r_spec.builder)

                reg_k.__name__ = f"{name}_{r_spec.name}"
                return reg_k

            rk = _make_reg_kernel(sub_lo, sub_hi, reg)
            regime_kernels[reg.name] = rk
            branches.append(
                DispatchBranch(
                    guard=g,
                    schedule=Schedule(rk),
                    label=reg.name,
                )
            )
        dispatch = DispatchSchedule(
            branches=tuple(branches),
            fallback=Schedule(stitched_kernel),
            name=f"{name}_dispatch",
            base_schedule=Schedule(stitched_kernel),
            verify_equivalence=False,
            require_disjoint=False,
        )
        fast_path_meta = {
            "guards": tuple(guards),
            "regime_kernels": regime_kernels,
            "dispatch": dispatch,
        }

    fact_cov = _make_fact(
        f"series:stitch:{name}:coverage",
        "regime-coverage",
        f"Regimes {[r.name for _, _, r in selected]} cover "
        f"[{dom_lo}, {dom_hi}] with zero gaps",
        status_name="decided",
        decided_by="comparison of the end points",
        provenance={
            "domain": (dom_lo, dom_hi),
            "intervals": [(lo, hi, r.name) for lo, hi, r in selected],
        },
    )
    fact_err = _make_fact(
        f"series:stitch:{name}:accuracy",
        "regime-uniform-error",
        (
            f"the largest {error_mode} error of {name} at sample points of "
            f"[{dom_lo}, {dom_hi}] is {worst_err:.3e} <= {tol_val:.3e}: an estimate "
            "of the error, and no bound"
        ),
        status_name="tested",
        decided_by="sample points",
        provenance={
            "worst_error": worst_err,
            "worst_x": worst_x,
            "worst_regime": worst_regime,
            "tol": tol_val,
            "per_regime_errors": per_regime_errors,
            "mode": mode,
        },
    )
    all_facts = _verify_kernel_isl(
        stitched_kernel, extra_facts=(fact_cov, fact_err)
    )
    return SeriesDerivationResult(
        kernel=stitched_kernel,
        tier="BOUNDED_APPROX",
        max_error_bound=worst_err,
        ledger_facts=all_facts,
        expr=stitched_expr,
        metadata={
            "mode": mode,
            "domain": (dom_lo, dom_hi),
            "tol": tol_val,
            "worst_x": worst_x,
            "worst_regime": worst_regime,
            "per_regime_errors": per_regime_errors,
            "regimes": tuple((lo, hi, r.name) for lo, hi, r in selected),
            **fast_path_meta,
        },
    )


def derive_exp1_stitched(
    *,
    domain: tuple[float, float] = (1e-6, 100.0),
    tol: float = 1e-13,
    mode: Literal["branchless", "fast_path"] = "branchless",
    name: str = "derived_exp1",
) -> SeriesDerivationResult:
    """Declaratively derive ``E_1(x)`` from 3 textbook regimes on ``[1e-6, 100]``.

    1. **Power series** near 0 (``[1e-6, 1.0]``):
       ``-gamma - log(x) + sum_{k=1}^{18} (-1)^{k+1} x^k / (k * k!)`` via Horner.
    2. **Modified Lentz CF** mid-range (``[1.0, 38.0]``):
       Even-contracted DLMF §6.9.1 continued fraction (45 contracted steps).
    3. **Optimally truncated asymptotic expansion** for large ``x`` (``[38.0, 100.0]``):
       ``(exp(-x) / x) * sum_{k=0}^{34} (-1)^k k! / x^k``.
    """
    from loopty.math import exp, let, log

    # Regime 1: Power series on [1e-6, 1.0]
    series_coeffs = tuple(
        ((-1.0) ** (k + 1)) / (k * math.factorial(k)) for k in range(1, 19)
    )

    def _series_e1(xv: Any) -> Any:
        acc: Any = series_coeffs[-1]
        for c in reversed(series_coeffs[:-1]):
            acc = let(acc * xv + c)
        return -_EULER_GAMMA - log(xv) + xv * acc

    # Regime 2: Even-contracted Modified Lentz CF on [1.0, 38.0]
    cf_res = continued_fraction(exp1_cf(), steps=48, contraction="even")
    assert cf_res.expr is not None
    _cf_e1 = cf_res.expr

    # Regime 3: Optimally truncated asymptotic expansion on [38.0, 100.0]
    # Sum_{k=0}^{34} (-1)^k k! / x^k evaluated in Horner form in inv_x = 1/x
    asymp_coeffs = tuple(((-1.0) ** k) * float(math.factorial(k)) for k in range(35))

    def _asymp_e1(xv: Any) -> Any:
        inv_x = let(1.0 / xv)
        acc: Any = asymp_coeffs[-1]
        for c in reversed(asymp_coeffs[:-1]):
            acc = let(acc * inv_x + c)
        return exp(-xv) * inv_x * acc

    from loopty.math import exp1_native

    regimes = (
        RegimeSpec(min(domain[0], 1e-6), 1.0, _series_e1, name="power_series"),
        RegimeSpec(1.0, 38.0, _cf_e1, name="modified_lentz_cf"),
        RegimeSpec(38.0, max(domain[1], 100.0), _asymp_e1, name="asymptotic_expansion"),
    )
    return stitch_regimes(
        regimes,
        domain=domain,
        tol=tol,
        reference=lambda v: float(exp1_native(v)),
        mode=mode,
        error_mode="rel",
        name=name,
    )


def derive_erfc_stitched(
    *,
    domain: tuple[float, float] = (0.0, 20.0),
    tol: float = 1e-13,
    mode: Literal["branchless", "fast_path"] = "branchless",
    name: str = "derived_erfc",
) -> SeriesDerivationResult:
    """Declaratively derive ``erfc(x)`` from 3 textbook regimes on ``[0, 20]``."""
    from loopty.math import exp, let

    # Regime 1: Power series for erf on [0, 1.5] -> erfc(x) = 1 - erf(x)
    # erf(x) = (2/sqrt(pi)) * x * sum_{k=0}^{24} (-1)^k x^{2k} / (k! (2k + 1))
    erf_coeffs = tuple(
        ((-1.0) ** k) / (math.factorial(k) * (2 * k + 1)) for k in range(25)
    )
    two_over_sqrt_pi = 2.0 * _INV_SQRT_PI

    def _series_erfc(xv: Any) -> Any:
        x2 = let(xv * xv)
        acc: Any = erf_coeffs[-1]
        for c in reversed(erf_coeffs[:-1]):
            acc = let(acc * x2 + c)
        return 1.0 - two_over_sqrt_pi * xv * acc

    # Regime 2: Even-contracted Laplace CF on [1.5, 6.5]
    cf_res = continued_fraction(erfc_cf(), steps=44, contraction="even")
    assert cf_res.expr is not None
    _cf_erfc = cf_res.expr

    # Regime 3: Optimally truncated asymptotic expansion on [6.5, 20.0]
    # erfc(x) ~ (exp(-x^2)/(sqrt(pi) x)) * sum_{k=0}^{22} (-1)^k (2k-1)!! / (2 x^2)^k
    asymp = [1.0]
    for k in range(1, 23):
        asymp.append(asymp[-1] * (-(2 * k - 1) / 2.0))
    asymp_tuple = tuple(asymp)

    def _asymp_erfc(xv: Any) -> Any:
        inv_x2 = let(1.0 / (xv * xv))
        acc: Any = asymp_tuple[-1]
        for c in reversed(asymp_tuple[:-1]):
            acc = let(acc * inv_x2 + c)
        return (_INV_SQRT_PI * exp(-xv * xv) / xv) * acc

    regimes = (
        RegimeSpec(min(domain[0], 0.0), 1.5, _series_erfc, name="power_series"),
        RegimeSpec(1.5, 6.5, _cf_erfc, name="laplace_lentz_cf"),
        RegimeSpec(6.5, max(domain[1], 20.0), _asymp_erfc, name="asymptotic_expansion"),
    )
    return stitch_regimes(
        regimes,
        domain=domain,
        tol=tol,
        reference=math.erfc,
        mode=mode,
        error_mode="rel",
        name=name,
    )
