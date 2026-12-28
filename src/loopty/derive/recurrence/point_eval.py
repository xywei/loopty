"""Per-point direction selection and adaptive recurrence evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from loopty.derive._core import DerivationRefusal

from .families import RecurrenceFamily

# ---------------------------------------------------------------------------
# 6. Per-point direction selection & RecurrenceFamily.recurrence(...) (#715)
# ---------------------------------------------------------------------------

_FP64_EPS = 2.220446049250313e-16


@dataclass(frozen=True)
class PointDirectionReport:
    """Per-point recurrence direction, depth, and error-amplification report."""

    point: float
    direction: Literal["up", "down"]
    start_depth: int
    amplification: float
    lost_digits: float
    upward_amplification: float
    downward_amplification: float
    estimated_error: float
    reason: str = ""


@dataclass(frozen=True)
class PointRecurrenceResult:
    """Evaluated recurrence values paired with per-point stability diagnostics."""

    family: str
    order: int
    points: Any
    values: Any
    reports: tuple[PointDirectionReport, ...]
    tol: float
    _is_scalar: bool = False

    @property
    def directions(self) -> tuple[Literal["up", "down"], ...]:
        """Per-point chosen directions (``"up"`` or ``"down"``)."""
        return tuple(r.direction for r in self.reports)

    @property
    def start_depths(self) -> tuple[int, ...]:
        """Per-point starting indices (``0`` for upward, ``M >= n`` for Miller)."""
        return tuple(r.start_depth for r in self.reports)

    @property
    def amplifications(self) -> Any:
        """Per-point error-amplification factors as a 1-D NumPy array."""
        import numpy as np

        return np.array([r.amplification for r in self.reports], dtype=np.float64)

    @property
    def direction(self) -> Literal["up", "down"] | tuple[Literal["up", "down"], ...]:
        """Direction for scalar ``at``, or tuple of per-point directions."""
        if self._is_scalar:
            return self.reports[0].direction
        return self.directions

    @property
    def start_depth(self) -> int | tuple[int, ...]:
        """Start depth for scalar ``at``, or tuple of per-point start depths."""
        if self._is_scalar:
            return self.reports[0].start_depth
        return self.start_depths

    @property
    def amplification(self) -> Any:
        """Amplification factor for scalar ``at``, or 1-D array per point."""
        if self._is_scalar:
            return self.reports[0].amplification
        return self.amplifications

    @property
    def lost_digits(self) -> Any:
        """Estimated lost decimal digits for scalar ``at``, or 1-D array per point."""
        if self._is_scalar:
            return self.reports[0].lost_digits
        import numpy as np

        return np.array([r.lost_digits for r in self.reports], dtype=np.float64)

    @property
    def max_amplification(self) -> float:
        """Worst amplification factor across all evaluated points."""
        return max((r.amplification for r in self.reports), default=1.0)

    @property
    def max_lost_digits(self) -> float:
        """Worst estimated lost decimal digits across all evaluated points."""
        return max((r.lost_digits for r in self.reports), default=0.0)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        import numpy as np

        arr = np.asarray(self.values, dtype=dtype)
        return arr.copy() if copy else arr

    def __getitem__(self, idx: Any) -> Any:
        return self.values[idx]

    def __len__(self) -> int:
        return len(self.values)

    def summary(self) -> str:
        """Format a readable per-point table of direction, depth, and lost digits."""
        lines = [
            f"PointRecurrenceResult({self.family}, order={self.order}, "
            f"points={len(self.reports)}, tol={self.tol:.1e})",
            f"  {'point':>12s}  {'dir':>5s}  {'depth':>6s}  {'amp':>10s}  "
            f"{'lost_digits':>11s}  {'est_err':>10s}",
        ]
        for r in self.reports:
            lines.append(
                f"  {r.point:12.6g}  {r.direction:>5s}  {r.start_depth:6d}  "
                f"{r.amplification:10.3e}  {r.lost_digits:11.2f}  "
                f"{r.estimated_error:10.3e}"
            )
        return "\n".join(lines)


def _normalize_points(at: Any) -> tuple[list[float], bool]:
    """Normalize scalar or 1-D sequence/array ``at`` into ``(points, is_scalar)``."""
    import numpy as np

    if isinstance(at, bool):
        raise TypeError("at must be a real number or 1-D sequence of real numbers")
    if isinstance(at, int | float | np.floating | np.integer):
        v = float(at)
        if not math.isfinite(v):
            raise ValueError(f"evaluation point must be finite, got {at!r}")
        return ([v], True)
    arr = np.asarray(at, dtype=np.float64)
    if arr.ndim == 0:
        v = float(arr)
        if not math.isfinite(v):
            raise ValueError(f"evaluation point must be finite, got {at!r}")
        return ([v], True)
    if arr.ndim != 1:
        raise ValueError(f"at must be scalar or 1-D sequence, got shape {arr.shape}")
    pts = [float(v) for v in arr]
    if not pts:
        raise ValueError("at must contain at least one evaluation point")
    for v in pts:
        if not math.isfinite(v):
            raise ValueError(f"evaluation points must be finite, got {v!r}")
    return (pts, False)


def _validate_order_and_tol(n: int, tol: float) -> tuple[int, float]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"order n must be a non-negative integer, got {n!r}")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(tol)
        or tol <= 0.0
    ):
        raise ValueError(f"tol must be a finite positive float, got {tol!r}")
    return (int(n), float(tol))


def _safe_lost_digits(amp: float, log10_amp: float | None = None) -> float:
    if log10_amp is not None:
        return max(0.0, float(log10_amp))
    if not math.isfinite(amp):
        return float("inf")
    return max(0.0, math.log10(max(1.0, amp)))


def _legendre_q_point(
    n: int,
    x: float,
    tol: float,
    direction: Literal["up", "down", "auto"],
) -> tuple[Any, PointDirectionReport]:
    """Per-point analysis and evaluation for Legendre ``Q_0(x), ..., Q_n(x)``."""
    import numpy as np

    ax = abs(x)
    if ax == 1.0:
        raise ValueError(f"LegendreQ has a logarithmic singularity at x={x!r}")

    if ax < 1.0:
        if direction == "down":
            raise DerivationRefusal(
                f"LegendreQ has no minimal solution on |x| < 1 (got x={x!r}); "
                "use direction='up' or direction='auto'"
            )
        vals = np.empty(n + 1, dtype=np.float64)
        q0 = math.atanh(x)
        vals[0] = q0
        if n >= 1:
            vals[1] = x * q0 - 1.0
        for k in range(2, n + 1):
            vals[k] = ((2 * k - 1) * x * vals[k - 1] - (k - 1) * vals[k - 2]) / k

        # Exact upward tangent sensitivity on oscillatory (-1, 1)
        max_abs = float(np.max(np.abs(vals))) if n >= 0 else 1.0
        scale_floor = max(1e-12 * max_abs, 1e-300)
        p_prev2, p_prev1 = 1.0, x
        d1_prev2, d1_prev1 = 0.0, 1.0
        up_amp = 1.0
        for k in range(1, n + 1):
            if k == 1:
                pk, d1k = x, 1.0
            else:
                pk = ((2 * k - 1) * x * p_prev1 - (k - 1) * p_prev2) / k
                d1k = ((2 * k - 1) * x * d1_prev1 - (k - 1) * d1_prev2) / k
                p_prev2, p_prev1 = p_prev1, pk
                d1_prev2, d1_prev1 = d1_prev1, d1k
            denom = max(abs(float(vals[k])), scale_floor)
            cand = max(abs(pk * q0), abs(d1k * (vals[1] if n >= 1 else 0.0))) / denom
            if cand > up_amp:
                up_amp = cand
        lost = _safe_lost_digits(up_amp)
        rep = PointDirectionReport(
            point=x,
            direction="up",
            start_depth=0,
            amplification=up_amp,
            lost_digits=lost,
            upward_amplification=up_amp,
            downward_amplification=up_amp,
            estimated_error=_FP64_EPS * up_amp,
            reason=(
                f"|x|={ax:g} < 1: oscillatory regime, upward Bonnet recurrence "
                "is stable"
            ),
        )
        return vals, rep

    # |x| > 1: Q_n(x) is the minimal solution; P_n(x) grows as (|x| + sqrt(x^2-1))^n
    eta = math.acosh(ax)
    xi = ax + math.sqrt((ax - 1.0) * (ax + 1.0))
    sgn = 1.0 if x > 0.0 else -1.0
    q0_abs = 0.5 * math.log1p(2.0 / (ax - 1.0))

    if n == 0:
        vals = np.array([sgn * q0_abs], dtype=np.float64)
        rep = PointDirectionReport(
            point=x,
            direction="up",
            start_depth=0,
            amplification=1.0,
            lost_digits=0.0,
            upward_amplification=1.0,
            downward_amplification=1.0,
            estimated_error=_FP64_EPS,
            reason="order n=0: closed-form Q_0(x), no recurrence steps needed",
        )
        return vals, rep

    # Adaptive per-point Miller start depth M(x, n, tol) from xi^{-2(M - n)} <= tol
    extra = max(4, int(math.ceil(-math.log(tol) / (2.0 * eta))) + 6)
    M = n + extra

    # Backward Miller ratio sweep on positive |x| > 1 (overflow/underflow-free!)
    r = 1.0 / xi
    ratios = np.empty(n + 1, dtype=np.float64)
    ratios[0] = 0.0
    for k in range(M, 0, -1):
        r = k / ((2 * k + 1) * ax - (k + 1) * r)
        if k <= n:
            ratios[k] = r

    # Accurate downward values (log-safe ratio products)
    q_down = np.empty(n + 1, dtype=np.float64)
    q_down[0] = sgn * q0_abs
    log_q = [math.log(q0_abs)]
    for k in range(1, n + 1):
        q_down[k] = q_down[k - 1] * (sgn * ratios[k])
        log_q.append(log_q[-1] + math.log(max(ratios[k], 1e-300)))

    # Exact upward amplification: dQ_k / dQ_0 == P_k(x), so
    # kappa_up(k) = |P_k(|x|) * Q_0(|x|) / Q_k(|x|)| ~ (|x| + sqrt(x^2-1))^{2k}
    # Rescale P_k dynamically so log(P_k) never overflows float64 even at large n, x.
    p_prev2, p_prev1 = 1.0, ax
    log_scale = 0.0
    max_log_up = 0.0
    for k in range(1, n + 1):
        if k == 1:
            pk = ax
        else:
            pk = ((2 * k - 1) * ax * p_prev1 - (k - 1) * p_prev2) / k
            p_prev2, p_prev1 = p_prev1, pk
            if pk > 1e150:
                p_prev2 *= 1e-150
                p_prev1 *= 1e-150
                pk *= 1e-150
                log_scale += 150.0 * math.log(10.0)
        log_pk = log_scale + math.log(max(abs(pk), 1e-300))
        log_cand = log_pk + log_q[0] - log_q[k]
        if log_cand > max_log_up:
            max_log_up = log_cand

    up_log10 = max_log_up / math.log(10.0)
    up_amp = math.exp(max_log_up) if max_log_up < 709.0 else float("inf")
    dn_amp = 1.0
    trunc_err = math.exp(-2.0 * (M - n) * eta) / max(1.0, 2.0 * M)

    chosen: Literal["up", "down"] = "down" if direction in ("auto", "down") else "up"
    if chosen == "down":
        rep = PointDirectionReport(
            point=x,
            direction="down",
            start_depth=M,
            amplification=dn_amp,
            lost_digits=0.0,
            upward_amplification=up_amp,
            downward_amplification=dn_amp,
            estimated_error=max(_FP64_EPS, trunc_err),
            reason=(
                f"|x|={ax:g} > 1: backward Miller from M={M} (extra={M - n}) avoids "
                f"{up_amp:.2e} upward amplification ({up_log10:.1f} lost digits)"
            ),
        )
        return q_down, rep

    # Caller explicitly forced direction="up" on |x| > 1
    q_up = np.empty(n + 1, dtype=np.float64)
    q_up[0] = sgn * q0_abs
    q_up[1] = x * q_up[0] - 1.0
    for k in range(2, n + 1):
        q_up[k] = ((2 * k - 1) * x * q_up[k - 1] - (k - 1) * q_up[k - 2]) / k
    rep = PointDirectionReport(
        point=x,
        direction="up",
        start_depth=0,
        amplification=up_amp,
        lost_digits=_safe_lost_digits(up_amp, up_log10),
        upward_amplification=up_amp,
        downward_amplification=dn_amp,
        estimated_error=_FP64_EPS * up_amp if math.isfinite(up_amp) else float("inf"),
        reason=(
            f"|x|={ax:g} > 1: forced upward recurrence amplifies rounding errors "
            f"by {up_amp:.2e} (~{up_log10:.1f} lost digits)"
        ),
    )
    return q_up, rep


def _spherical_bessel_i_point(
    n: int,
    x: float,
    tol: float,
    direction: Literal["up", "down", "auto"],
) -> tuple[Any, PointDirectionReport]:
    """Per-point analysis and evaluation for spherical modified Bessel ``i_n(x)``."""
    import numpy as np

    if x == 0.0:
        vals = np.zeros(n + 1, dtype=np.float64)
        vals[0] = 1.0
        rep = PointDirectionReport(
            point=x,
            direction="up",
            start_depth=0,
            amplification=1.0,
            lost_digits=0.0,
            upward_amplification=1.0,
            downward_amplification=1.0,
            estimated_error=0.0,
            reason="x=0: exact values i_0(0)=1, i_{k>0}(0)=0",
        )
        return vals, rep

    ax = abs(x)
    sgn = 1.0 if x > 0.0 else -1.0

    # Adaptive per-point Miller depth M(n, |x|, tol)
    log_err = 0.0
    m_cur = n
    target_log = math.log(tol) - 4.0
    while m_cur < n + 4 or (2 * m_cur + 1) <= 1.2 * ax or log_err > target_log:
        m_cur += 1
        ratio_step = ax / (2.0 * m_cur + 1.0)
        if ratio_step < 1.0:
            log_err += 2.0 * math.log(ratio_step)
        if m_cur > n + 20000:
            break
    M = m_cur + 4

    # Backward Miller ratio sweep: r_k = x / ((2k + 1) + x * r_{k+1})
    r = 0.0
    ratios = np.empty(n + 1, dtype=np.float64)
    ratios[0] = 0.0
    for k in range(M, 0, -1):
        r = ax / ((2 * k + 1) + ax * r)
        if k <= n:
            ratios[k] = r

    i0_abs = math.sinh(ax) / ax if ax < 700.0 else float("inf")
    vals_down = np.empty(n + 1, dtype=np.float64)
    vals_down[0] = i0_abs
    log_i0 = ax - math.log(2.0 * ax) if ax > 20.0 else math.log(math.sinh(ax) / ax)
    log_i = [log_i0]
    for k in range(1, n + 1):
        vals_down[k] = vals_down[k - 1] * (sgn * ratios[k])
        log_i.append(log_i[-1] + math.log(max(ratios[k], 1e-300)))

    # Exact upward amplification via tangent propagation of
    # i_k = i_{k-2} - ((2k-1)/x) i_{k-1}
    max_log_up = 0.0
    if n >= 1:
        # Perturbation at i_0 (g0) and at i_1 (g1)
        g0_p2, g0_p1 = 1.0, 0.0
        g1_p2, g1_p1 = 0.0, 1.0
        scale_g0 = 0.0
        scale_g1 = 0.0
        # Check cancellation in base i_1(x) = (x*cosh(x) - sinh(x))/x^2
        if ax < 1.0:
            # Direct (ax*cosh(ax) - sinh(ax))/ax^2 cancels as ~3 / ax^2
            c_i1 = abs(ax * math.cosh(ax)) / max(
                abs(ax * math.cosh(ax) - math.sinh(ax)), 1e-300
            )
            if c_i1 > 1.0:
                max_log_up = max(max_log_up, math.log(c_i1))
        for k in range(2, n + 1):
            c = (2.0 * k - 1.0) / ax
            g0_k = g0_p2 - c * g0_p1
            g1_k = g1_p2 - c * g1_p1
            g0_p2, g0_p1 = g0_p1, g0_k
            g1_p2, g1_p1 = g1_p1, g1_k
            if max(abs(g0_p1), abs(g0_p2)) > 1e150:
                g0_p2 *= 1e-150
                g0_p1 *= 1e-150
                g0_k *= 1e-150
                scale_g0 += 150.0 * math.log(10.0)
            if max(abs(g1_p1), abs(g1_p2)) > 1e150:
                g1_p2 *= 1e-150
                g1_p1 *= 1e-150
                g1_k *= 1e-150
                scale_g1 += 150.0 * math.log(10.0)
            if abs(g0_k) > 0.0:
                lg0 = scale_g0 + math.log(abs(g0_k)) + log_i[0] - log_i[k]
                if lg0 > max_log_up:
                    max_log_up = lg0
            if abs(g1_k) > 0.0:
                lg1 = scale_g1 + math.log(abs(g1_k)) + log_i[1] - log_i[k]
                if lg1 > max_log_up:
                    max_log_up = lg1

    up_log10 = max_log_up / math.log(10.0)
    up_amp = math.exp(max_log_up) if max_log_up < 709.0 else float("inf")
    dn_amp = 1.0
    trunc_err = math.exp(log_err)

    # Per-point direction selection: upward is safe when n <= x and amplification <= 10
    upward_safe = (
        n <= 1
        or (up_amp <= 10.0 and _FP64_EPS * up_amp <= tol)
    )
    if direction == "auto":
        chosen: Literal["up", "down"] = "up" if upward_safe else "down"
    else:
        chosen = direction

    if chosen == "down":
        rep = PointDirectionReport(
            point=x,
            direction="down",
            start_depth=M,
            amplification=dn_amp,
            lost_digits=0.0,
            upward_amplification=up_amp,
            downward_amplification=dn_amp,
            estimated_error=max(_FP64_EPS, trunc_err),
            reason=(
                f"x={x:g}, n={n}: backward Miller from M={M} avoids "
                f"{up_amp:.2e} upward amplification ({up_log10:.1f} lost digits)"
            ),
        )
        return vals_down, rep

    vals_up = np.empty(n + 1, dtype=np.float64)
    vals_up[0] = i0_abs
    if n >= 1:
        vals_up[1] = (x * math.cosh(x) - math.sinh(x)) / (x * x)
    for k in range(2, n + 1):
        vals_up[k] = vals_up[k - 2] - ((2 * k - 1) / x) * vals_up[k - 1]
    rep = PointDirectionReport(
        point=x,
        direction="up",
        start_depth=0,
        amplification=up_amp,
        lost_digits=_safe_lost_digits(up_amp, up_log10),
        upward_amplification=up_amp,
        downward_amplification=dn_amp,
        estimated_error=_FP64_EPS * up_amp if math.isfinite(up_amp) else float("inf"),
        reason=(
            f"x={x:g}, n={n}: upward recurrence "
            + ("is stable" if upward_safe else f"loses ~{up_log10:.1f} digits")
        ),
    )
    return vals_up, rep


def _spherical_bessel_k_point(
    n: int,
    x: float,
    tol: float,
    direction: Literal["up", "down", "auto"],
) -> tuple[Any, PointDirectionReport]:
    """Per-point analysis and evaluation for spherical modified Bessel ``k_n(x)``."""
    import numpy as np

    if x <= 0.0:
        raise ValueError(f"SphericalBesselK requires x > 0, got x={x!r}")

    vals = np.empty(n + 1, dtype=np.float64)
    k0 = (math.pi / (2.0 * x)) * math.exp(-x)
    vals[0] = k0
    if n >= 1:
        vals[1] = k0 * (1.0 + 1.0 / x)
    for k in range(2, n + 1):
        vals[k] = ((2 * k - 1) / x) * vals[k - 1] + vals[k - 2]

    # Downward recurrence k_{m-1} = k_{m+1} - ((2m+1)/x) k_m amplifies by ~k_n / k_0
    dn_amp = max(1.0, abs(float(vals[n])) / max(abs(k0), 1e-300))
    chosen: Literal["up", "down"] = "up" if direction in ("auto", "up") else "down"
    if chosen == "up":
        rep = PointDirectionReport(
            point=x,
            direction="up",
            start_depth=0,
            amplification=1.0,
            lost_digits=0.0,
            upward_amplification=1.0,
            downward_amplification=dn_amp,
            estimated_error=_FP64_EPS,
            reason=(
                f"x={x:g} > 0: all upward terms positive (dominant solution), "
                "0 lost digits"
            ),
        )
        return vals, rep

    # Forced downward: run from exact (k_n, k_{n-1}) down to 0
    vals_dn = np.empty(n + 1, dtype=np.float64)
    vals_dn[n] = vals[n]
    if n >= 1:
        vals_dn[n - 1] = vals[n - 1]
    for k in range(n - 2, -1, -1):
        vals_dn[k] = vals_dn[k + 2] - ((2 * k + 3) / x) * vals_dn[k + 1]
    dn_lost = _safe_lost_digits(dn_amp)
    rep = PointDirectionReport(
        point=x,
        direction="down",
        start_depth=n,
        amplification=dn_amp,
        lost_digits=dn_lost,
        upward_amplification=1.0,
        downward_amplification=dn_amp,
        estimated_error=_FP64_EPS * dn_amp,
        reason=(
            f"x={x:g}: forced downward SphericalBesselK amplifies rounding errors "
            f"by {dn_amp:.2e} (~{dn_lost:.1f} lost digits)"
        ),
    )
    return vals_dn, rep


def _orthogonal_poly_point(
    family: RecurrenceFamily,
    n: int,
    x: float,
    tol: float,
    direction: Literal["up", "down", "auto"],
) -> tuple[Any, PointDirectionReport]:
    """Per-point analysis & evaluation for upward-stable polynomial/trig families."""
    import numpy as np

    vals = np.empty(n + 1, dtype=np.float64)
    name = family.name
    if name == "ChebyshevT":
        vals[0] = 1.0
        if n >= 1:
            vals[1] = x
        for k in range(2, n + 1):
            vals[k] = 2.0 * x * vals[k - 1] - vals[k - 2]
        a_fn = lambda k: 2.0 * x  # noqa: E731
        b_fn = lambda k: -1.0  # noqa: E731
    elif name == "ChebyshevU":
        vals[0] = 1.0
        if n >= 1:
            vals[1] = 2.0 * x
        for k in range(2, n + 1):
            vals[k] = 2.0 * x * vals[k - 1] - vals[k - 2]
        a_fn = lambda k: 2.0 * x  # noqa: E731
        b_fn = lambda k: -1.0  # noqa: E731
    elif name == "LegendreP":
        vals[0] = 1.0
        if n >= 1:
            vals[1] = x
        for k in range(2, n + 1):
            vals[k] = ((2 * k - 1) * x * vals[k - 1] - (k - 1) * vals[k - 2]) / k
        a_fn = lambda k: ((2.0 * k - 1.0) / k) * x  # noqa: E731
        b_fn = lambda k: -((k - 1.0) / k)  # noqa: E731
    elif name == "FourierCosSin":
        cx = math.cos(x)
        vals[0] = 1.0
        if n >= 1:
            vals[1] = cx
        for k in range(2, n + 1):
            vals[k] = 2.0 * cx * vals[k - 1] - vals[k - 2]
        a_fn = lambda k: 2.0 * cx  # noqa: E731
        b_fn = lambda k: -1.0  # noqa: E731
    elif name == "MonomialPower":
        vals[0] = 1.0
        for k in range(1, n + 1):
            vals[k] = vals[k - 1] * x
        rep = PointDirectionReport(
            point=x,
            direction="up",
            start_depth=0,
            amplification=1.0,
            lost_digits=0.0,
            upward_amplification=1.0,
            downward_amplification=1.0,
            estimated_error=_FP64_EPS * max(1, n),
            reason="MonomialPower is a 1-term product recurrence (forward stable)",
        )
        return vals, rep
    elif name == "AssocLegendreP":
        vals[0] = math.sqrt(0.5)
        if n >= 1:
            vals[1] = math.sqrt(1.5) * x
        for k in range(2, n + 1):
            a_k = math.sqrt((4.0 * k * k - 1.0) / (k * k))
            b_k = math.sqrt(
                ((2.0 * k + 1.0) * ((k - 1.0) ** 2))
                / ((2.0 * k - 3.0) * (k * k))
            )
            vals[k] = a_k * x * vals[k - 1] - b_k * vals[k - 2]
        a_fn = lambda k: math.sqrt((4.0 * k * k - 1.0) / (k * k)) * x  # noqa: E731
        b_fn = lambda k: -math.sqrt(  # noqa: E731
            ((2.0 * k + 1.0) * ((k - 1.0) ** 2)) / ((2.0 * k - 3.0) * (k * k))
        )
    else:
        raise ValueError(
            f"per-point recurrence analysis is not implemented for family {name!r}"
        )

    # Exact upward sensitivity on the 2-term recurrence
    ax = abs(x)
    oscillatory = name == "FourierCosSin" or ax <= 1.0
    max_abs = float(np.max(np.abs(vals)))
    scale_floor = max(1e-12 * max_abs, 1e-300) if oscillatory else 1e-300
    g0_p2, g0_p1 = 1.0, 0.0
    g1_p2, g1_p1 = 0.0, 1.0
    up_amp = 1.0
    for k in range(2, n + 1):
        ak, bk = a_fn(k), b_fn(k)
        g0_k = ak * g0_p1 + bk * g0_p2
        g1_k = ak * g1_p1 + bk * g1_p2
        g0_p2, g0_p1 = g0_p1, g0_k
        g1_p2, g1_p1 = g1_p1, g1_k
        denom = max(abs(float(vals[k])), scale_floor)
        cand = (
            max(abs(g0_k * vals[0]), abs(g1_k * (vals[1] if n >= 1 else 0.0)))
            / denom
        )
        if cand > up_amp:
            up_amp = cand

    if not oscillatory and n >= 1:
        eta = math.acosh(ax)
        dn_amp = (
            math.exp(min(709.0, 2.0 * n * eta))
            if 2.0 * n * eta < 709.0
            else float("inf")
        )
    else:
        dn_amp = up_amp

    chosen: Literal["up", "down"] = "up" if direction in ("auto", "up") else "down"
    if chosen == "up":
        lost = _safe_lost_digits(up_amp)
        rep = PointDirectionReport(
            point=x,
            direction="up",
            start_depth=0,
            amplification=up_amp,
            lost_digits=lost,
            upward_amplification=up_amp,
            downward_amplification=dn_amp,
            estimated_error=_FP64_EPS * up_amp,
            reason=(
                f"{name} at x={x:g}: upward recurrence is "
                + ("oscillatory-stable" if oscillatory else "dominant-solution stable")
            ),
        )
        return vals, rep

    # Forced downward from exact (vals[n], vals[n-1])
    vals_dn = np.empty(n + 1, dtype=np.float64)
    vals_dn[n] = vals[n]
    if n >= 1:
        vals_dn[n - 1] = vals[n - 1]
    for k in range(n - 2, -1, -1):
        # vals[k + 2] = a(k+2) * vals[k + 1] + b(k+2) * vals[k]
        ak = a_fn(k + 2)
        bk = b_fn(k + 2)
        vals_dn[k] = (vals_dn[k + 2] - ak * vals_dn[k + 1]) / bk
    dn_lost = _safe_lost_digits(dn_amp)
    rep = PointDirectionReport(
        point=x,
        direction="down",
        start_depth=n,
        amplification=dn_amp,
        lost_digits=dn_lost,
        upward_amplification=up_amp,
        downward_amplification=dn_amp,
        estimated_error=_FP64_EPS * dn_amp if math.isfinite(dn_amp) else float("inf"),
        reason=f"{name} at x={x:g}: forced downward recurrence",
    )
    return vals_dn, rep


def _eval_family_point(
    family: RecurrenceFamily,
    n: int,
    x: float,
    tol: float,
    direction: Literal["up", "down", "auto"],
) -> tuple[Any, PointDirectionReport]:
    if family.name == "LegendreQ":
        return _legendre_q_point(n, x, tol, direction)
    if family.name == "SphericalBesselI":
        return _spherical_bessel_i_point(n, x, tol, direction)
    if family.name == "SphericalBesselK":
        return _spherical_bessel_k_point(n, x, tol, direction)
    return _orthogonal_poly_point(family, n, x, tol, direction)


def analyze_point_direction(
    family: RecurrenceFamily,
    n: int,
    at: Any,
    *,
    tol: float = 1e-15,
) -> PointDirectionReport | tuple[PointDirectionReport, ...]:
    """Select recurrence direction, start depth, and lost-digits report per point.

    Supports :data:`LegendreQ`, :data:`SphericalBesselI`,
    :data:`SphericalBesselK`, :data:`ChebyshevT`, :data:`ChebyshevU`,
    :data:`LegendreP`, :data:`AssocLegendreP`, :data:`FourierCosSin`, and
    :data:`MonomialPower`.
    """
    if not isinstance(family, RecurrenceFamily):
        raise TypeError(f"expected RecurrenceFamily, got {family!r}")
    n_val, tol_val = _validate_order_and_tol(n, tol)
    pts, is_scalar = _normalize_points(at)
    reports = tuple(
        _eval_family_point(family, n_val, x, tol_val, "auto")[1] for x in pts
    )
    return reports[0] if is_scalar else reports


def _eval_family_recurrence(
    family: RecurrenceFamily,
    n: int,
    *,
    at: Any,
    tol: float = 1e-15,
    direction: Literal["up", "down", "auto"] = "auto",
) -> PointRecurrenceResult:
    import numpy as np

    if direction not in ("up", "down", "auto"):
        raise ValueError(
            f"direction must be 'up', 'down', or 'auto', got {direction!r}"
        )
    n_val, tol_val = _validate_order_and_tol(n, tol)
    pts, is_scalar = _normalize_points(at)
    rows: list[Any] = []
    reports: list[PointDirectionReport] = []
    for x in pts:
        vals, rep = _eval_family_point(family, n_val, x, tol_val, direction)
        rows.append(vals)
        reports.append(rep)
    pts_arr = np.array(pts, dtype=np.float64)
    values = rows[0] if is_scalar else np.stack(rows, axis=0)
    return PointRecurrenceResult(
        family=family.name,
        order=n_val,
        points=pts_arr,
        values=values,
        reports=tuple(reports),
        tol=tol_val,
        _is_scalar=is_scalar,
    )
