"""Dual-interval L_inf certification, rounding bounds, and Chebyshev builders."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from loopty.derive.accuracy import (
    _make_call,
    _make_mul,
    _typed_const,
)

from .intervals import (
    ApproximationCertificationError,
    DualInterval,
    Interval,
    _frac_to_float_down,
    _frac_to_float_up,
    _inv_sqrt_2_iv,
    _inv_sqrt_2pi_iv,
    _iv_atan,
    _iv_cbrt,
    _iv_cos,
    _iv_erf,
    _iv_erfcx,
    _iv_exp,
    _iv_gelu,
    _iv_log,
    _iv_sigmoid,
    _iv_sin,
    _iv_sqrt,
    _iv_tanh,
    _lanky_interval_mod,
    _round_fraction_out,
    _scalar_erfcx,
    _scalar_gelu,
    _scalar_sigmoid,
    _to_fraction,
    _two_over_sqrt_pi_iv,
)


def _builtin_dual(
    func_name: str,
) -> tuple[Callable[[float], float], Callable[[Interval], DualInterval]]:
    """Return ``(scalar_fn, jet2_interval_fn)`` for a supported built-in function."""

    def _exp_d(iv: Interval) -> DualInterval:
        v = _iv_exp(iv)
        return DualInterval(v, v, v)

    def _log_d(iv: Interval) -> DualInterval:
        inv = Interval.point(1) / iv
        return DualInterval(_iv_log(iv), inv, -(inv.sqr()))

    def _sin_d(iv: Interval) -> DualInterval:
        s = _iv_sin(iv)
        return DualInterval(s, _iv_cos(iv), -s)

    def _cos_d(iv: Interval) -> DualInterval:
        c = _iv_cos(iv)
        return DualInterval(c, -_iv_sin(iv), -c)

    def _tanh_d(iv: Interval) -> DualInterval:
        t = _iv_tanh(iv)
        sech2 = Interval.point(1) - t.sqr()
        return DualInterval(t, sech2, Interval.point(-2) * t * sech2)

    def _sigmoid_d(iv: Interval) -> DualInterval:
        s = _iv_sigmoid(iv)
        ds = s * (Interval.point(1) - s)
        d2s = ds * (Interval.point(1) - Interval.point(2) * s)
        return DualInterval(s, ds, d2s)

    def _gelu_d(iv: Interval) -> DualInterval:
        v = _iv_gelu(iv)
        half = Interval.point(Fraction(1, 2))
        cdf = half * (Interval.point(1) + _iv_erf(iv * _inv_sqrt_2_iv()))
        pdf = _inv_sqrt_2pi_iv() * _iv_exp((-half) * iv.sqr())
        d1 = cdf + iv * pdf
        d2 = pdf * (Interval.point(2) - iv.sqr())
        return DualInterval(v, d1, d2)

    def _erf_d(iv: Interval) -> DualInterval:
        d1 = _two_over_sqrt_pi_iv() * _iv_exp(-iv.sqr())
        d2 = Interval.point(-2) * iv * d1
        return DualInterval(_iv_erf(iv), d1, d2)

    def _atan_d(iv: Interval) -> DualInterval:
        den = Interval.point(1) + iv.sqr()
        d1 = Interval.point(1) / den
        d2 = Interval.point(-2) * iv / den.sqr()
        return DualInterval(_iv_atan(iv), d1, d2)

    def _erfcx_d(iv: Interval) -> DualInterval:
        v = _iv_erfcx(iv)
        d1 = Interval.point(2) * iv * v - _two_over_sqrt_pi_iv()
        d2 = Interval.point(2) * (v + iv * d1)
        return DualInterval(v, d1, d2)

    def _rcp_d(iv: Interval) -> DualInterval:
        if iv._lo <= 0 <= iv._hi:
            raise ApproximationCertificationError(f"rcp domain contains 0: {iv}")
        inv = Interval.point(1) / iv
        inv2 = inv.sqr()
        return DualInterval(inv, -inv2, Interval.point(2) * inv2 * inv)

    def _rsqrt_d(iv: Interval) -> DualInterval:
        if iv._lo <= 0:
            raise ApproximationCertificationError(f"rsqrt domain must be > 0: {iv}")
        s = _iv_sqrt(iv)
        inv_s = Interval.point(1) / s
        d1 = Interval.point(Fraction(-1, 2)) * inv_s / iv
        d2 = Interval.point(Fraction(3, 4)) * inv_s / iv.sqr()
        return DualInterval(inv_s, d1, d2)

    def _cbrt_d(iv: Interval) -> DualInterval:
        if iv._lo <= 0 <= iv._hi:
            raise ApproximationCertificationError(
                f"cbrt derivative is unbounded at 0; domain must exclude 0, got {iv}"
            )
        c = _iv_cbrt(iv)
        d1 = Interval.point(Fraction(1, 3)) / c.sqr()
        d2 = Interval.point(Fraction(-2, 9)) / (c.sqr() * iv)
        return DualInterval(c, d1, d2)

    table: dict[
        str, tuple[Callable[[float], float], Callable[[Interval], DualInterval]]
    ] = {
        "exp": (math.exp, _exp_d),
        "log": (math.log, _log_d),
        "sin": (math.sin, _sin_d),
        "cos": (math.cos, _cos_d),
        "tanh": (math.tanh, _tanh_d),
        "sigmoid": (_scalar_sigmoid, _sigmoid_d),
        "gelu": (_scalar_gelu, _gelu_d),
        "erf": (math.erf, _erf_d),
        "atan": (math.atan, _atan_d),
        "erfcx": (_scalar_erfcx, _erfcx_d),
        "rcp": (lambda x: 1.0 / x, _rcp_d),
        "rsqrt": (lambda x: 1.0 / math.sqrt(x), _rsqrt_d),
        "cbrt": (math.cbrt, _cbrt_d),
    }
    if func_name not in table:
        raise ApproximationCertificationError(
            f"unknown built-in function {func_name!r}; expected one of {sorted(table)}"
        )
    return table[func_name]


def _eval_poly_dual(
    coeffs: Sequence[float | int | Fraction],
    x: DualInterval,
    shift: float | int | Fraction = 0.0,
) -> DualInterval:
    """Horner evaluation of ``sum_k coeffs[k] * (x - shift)^k`` in DualInterval."""
    shift_q = _to_fraction(shift)
    c_last = _to_fraction(coeffs[-1])
    if len(coeffs) == 1:
        return DualInterval.const(c_last)
    # Fast exact Horner jet path when x is the independent variable (x' == 1, x'' == 0):
    # evaluates (P, P', P''/2) in 3 interval multiplies per degree instead of 7.
    if (
        x.deriv._lo == 1
        and x.deriv._hi == 1
        and x.d2._lo == 0
        and x.d2._hi == 0
    ):
        t = x.val - shift_q if shift_q != 0 else x.val
        v = Interval._raw(c_last, c_last)
        d1: Interval | None = None
        h2: Interval | None = None
        for c in reversed(coeffs[:-1]):
            cq = _to_fraction(c)
            if d1 is not None:
                h2 = d1 if h2 is None else h2 * t + d1
            d1 = v if d1 is None else d1 * t + v
            v = v * t + cq
        zero_iv = Interval._raw(Fraction(0), Fraction(0))
        d1_iv = zero_iv if d1 is None else d1
        d2_iv = zero_iv if h2 is None else h2 + h2
        return DualInterval(v, d1_iv, d2_iv)

    t_dual = x - shift_q if shift_q != 0 else x
    acc = DualInterval.const(c_last)
    for c in reversed(coeffs[:-1]):
        acc = acc * t_dual + _to_fraction(c)
    return acc


def _certify_max_error_exact(
    exact_dual_fn: Callable[[Interval], DualInterval],
    approx_dual_fn: Callable[[DualInterval], DualInterval],
    domain: tuple[float | int | Fraction, float | int | Fraction],
    *,
    tol: float | int | Fraction | None = None,
    initial_subdivisions: int = 128,
    max_subdivisions: int = 8192,
) -> tuple[Fraction, tuple[Fraction, Fraction]]:
    """Exact ``Fraction`` 2nd-order Taylor-Form adaptive interval certification."""
    try:
        lo_q = _to_fraction(domain[0])
        hi_q = _to_fraction(domain[1])
    except (TypeError, ValueError) as exc:
        raise ApproximationCertificationError(
            f"domain must be finite (lo, hi) with lo < hi, got {domain!r}"
        ) from exc
    if lo_q >= hi_q:
        raise ApproximationCertificationError(
            f"domain must be finite (lo, hi) with lo < hi, got {domain!r}"
        )

    tol_q = _to_fraction(tol) if tol is not None else None
    half = Fraction(1, 2)
    tight_ratio = Fraction(101, 100)
    floor_q = Fraction(1, 10**15)

    def _bound_cell(a: Fraction, b: Fraction) -> tuple[Fraction, Fraction]:
        iv = Interval(a, b)
        m = iv.mid_exact
        h = iv.rad_exact
        m_iv = Interval.point(m)
        ex_m = exact_dual_fn(m_iv)
        ap_m = approx_dual_fn(DualInterval.var(m_iv))
        e_mid = ex_m.val - ap_m.val
        e_d1_mid = ex_m.deriv - ap_m.deriv
        ex_iv = exact_dual_fn(iv)
        ap_iv = approx_dual_fn(DualInterval.var(iv))
        e_d2_iv = ex_iv.d2 - ap_iv.d2
        # 2nd-order Taylor Form (exact Lagrange remainder):
        # e(x) in e(m) + e'(m) * [-h, h] + 1/2 * e''(I) * [0, h^2]
        h2 = h * h
        enclosure = (
            e_mid
            + e_d1_mid * Interval(-h, h)
            + Interval.point(half) * e_d2_iv * Interval(0, h2)
        )
        return enclosure.max_abs_exact, e_mid.max_abs_exact

    # Max-heap via negated upper bound: (-upper_q, lower_mid_q, a_q, b_q)
    heap: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    span = hi_q - lo_q
    max_mid_err = Fraction(0)
    for i in range(initial_subdivisions):
        a = lo_q + span * i / initial_subdivisions
        b = (
            hi_q
            if i == initial_subdivisions - 1
            else lo_q + span * (i + 1) / initial_subdivisions
        )
        ub, lb = _bound_cell(a, b)
        if lb > max_mid_err:
            max_mid_err = lb
        heapq.heappush(heap, (-ub, lb, a, b))

    splits = initial_subdivisions
    while splits < max_subdivisions:
        neg_ub, lb, a, b = heap[0]
        ub = -neg_ub
        if tol_q is not None and ub <= tol_q:
            break
        if tol_q is not None and max_mid_err > tol_q:
            break
        if ub <= max(tight_ratio * max_mid_err, floor_q):
            break
        if b - a <= floor_q * max(Fraction(1), abs(a), abs(b)):
            break
        heapq.heappop(heap)
        m = (a + b) * half
        for sa, sb in ((a, m), (m, b)):
            sub_ub, sub_lb = _bound_cell(sa, sb)
            if sub_lb > max_mid_err:
                max_mid_err = sub_lb
            heapq.heappush(heap, (-sub_ub, sub_lb, sa, sb))
        splits += 1

    neg_worst, _, wa, wb = heap[0]
    return -neg_worst, (wa, wb)


def certify_max_error(
    exact_dual_fn: Callable[[Interval], DualInterval],
    approx_dual_fn: Callable[[DualInterval], DualInterval],
    domain: tuple[float, float],
    *,
    tol: float | None = None,
    initial_subdivisions: int = 128,
    max_subdivisions: int = 8192,
) -> tuple[float, tuple[float, float]]:
    """Sound 2nd-order Taylor-Form interval certification of ``||f - f_tilde||_inf``.

    Returns ``(upper_bound, worst_subinterval)``. Every subinterval is bounded by
    exact 128-bit outward-rounded rational interval arithmetic delegated to
    ``lanky.intervals.Interval``, so ``upper_bound`` rigorously bounds
    ``sup_{x in [lo, hi]} |f(x) - f_tilde(x)|`` in exact arithmetic with zero
    dependence on float64 libm ULPs where ``exact_dual_fn`` encloses ``f``.
    """
    worst_q, (wa, wb) = _certify_max_error_exact(
        exact_dual_fn,
        approx_dual_fn,
        domain,
        tol=tol,
        initial_subdivisions=initial_subdivisions,
        max_subdivisions=max_subdivisions,
    )
    return _frac_to_float_up(worst_q), (_frac_to_float_down(wa), _frac_to_float_up(wb))


@dataclass(frozen=True)
class _FallbackRoundingCertificate:
    """Exact-``Fraction`` fallback mirroring ``lanky.intervals.RoundingCertificate``."""

    scheme: str
    bound: Fraction
    domain: tuple[Fraction, Fraction]
    degree: int
    depth: int
    ulp: Fraction
    fma: bool
    step_eps: Fraction
    pieces: int

    def total_error(self, approx_bound: Any) -> Fraction:
        approx = _to_fraction(approx_bound)
        if approx < 0:
            raise ValueError(f"approx_bound must be nonnegative, got {approx_bound!r}")
        return approx + self.bound


def _fallback_horner_piece_bound(
    coeffs: tuple[Fraction, ...], box: Interval, eps: Fraction
) -> Fraction:
    n = len(coeffs) - 1
    if n == 0:
        return Fraction(0)
    h_iv = Interval.point(coeffs[n])
    sizes: list[Fraction] = [Fraction(0)] * n
    for k in range(n - 1, -1, -1):
        prod_iv = box * h_iv
        size_k = _round_fraction_out(abs(coeffs[k]) + prod_iv.max_abs_exact, True)
        sizes[k] = size_k
        rad_k = _round_fraction_out(eps * size_k, True)
        sum_iv = Interval(coeffs[k] + prod_iv._lo, coeffs[k] + prod_iv._hi)
        h_iv = Interval(
            _round_fraction_out(sum_iv._lo - rad_k, False),
            _round_fraction_out(sum_iv._hi + rad_k, True),
        )
    x_max = box.max_abs_exact
    x_pow = Fraction(1)
    total = Fraction(0)
    for k in range(n):
        total = _round_fraction_out(
            total + _round_fraction_out(x_pow * sizes[k], True), True
        )
        if k + 1 < n:
            x_pow = _round_fraction_out(x_pow * x_max, True)
    return _round_fraction_out(eps * total, True)


def _fallback_estrin_piece_bound(
    coeffs: tuple[Fraction, ...], box: Interval, ulp: Fraction, eps: Fraction
) -> tuple[Fraction, int]:
    n_coeffs = len(coeffs)
    if n_coeffs <= 1:
        return Fraction(0), 0
    depth = (n_coeffs - 1).bit_length()
    width = 1 << depth
    exact_pows: list[Interval] = [box]
    rounded_pows: list[Interval] = [box]
    eta: list[Fraction] = [Fraction(0)]
    for level in range(depth - 1):
        x_prev = exact_pows[level]
        xh_prev = rounded_pows[level]
        x_next = x_prev.sqr()
        xh_sq = xh_prev.sqr()
        xh_max = xh_prev.max_abs_exact
        x_max = x_prev.max_abs_exact
        sq_rad = _round_fraction_out(
            ulp * _round_fraction_out(xh_max * xh_max, True), True
        )
        xh_next = Interval(
            _round_fraction_out(xh_sq._lo - sq_rad, False),
            _round_fraction_out(xh_sq._hi + sq_rad, True),
        )
        eta_next = _round_fraction_out(
            sq_rad
            + _round_fraction_out(
                eta[level] * _round_fraction_out(xh_max + x_max, True), True
            ),
            True,
        )
        exact_pows.append(x_next)
        rounded_pows.append(xh_next)
        eta.append(eta_next)

    q_boxes = [
        Interval.point(coeffs[i]) if i < n_coeffs else Interval.point(0)
        for i in range(width)
    ]
    e_bounds = [Fraction(0)] * width
    active = [i < n_coeffs for i in range(width)]

    for level in range(depth):
        half = len(q_boxes) >> 1
        x_abs = exact_pows[level].max_abs_exact
        xh_box = rounded_pows[level]
        eta_l = eta[level]
        next_q: list[Interval] = []
        next_e: list[Fraction] = []
        next_active: list[bool] = []
        for j in range(half):
            left_idx, right_idx = 2 * j, 2 * j + 1
            if not active[right_idx]:
                next_q.append(q_boxes[left_idx])
                next_e.append(e_bounds[left_idx])
                next_active.append(active[left_idx])
                continue
            q_left = q_boxes[left_idx]
            q_right = q_boxes[right_idx]
            prod_iv = xh_box * q_right
            size_lj = _round_fraction_out(
                q_left.max_abs_exact + prod_iv.max_abs_exact, True
            )
            step_err = _round_fraction_out(eps * size_lj, True)
            sum_iv = q_left + prod_iv
            next_q.append(
                Interval(
                    _round_fraction_out(sum_iv._lo - step_err, False),
                    _round_fraction_out(sum_iv._hi + step_err, True),
                )
            )
            e_next = _round_fraction_out(
                step_err
                + e_bounds[left_idx]
                + _round_fraction_out(x_abs * e_bounds[right_idx], True)
                + _round_fraction_out(eta_l * q_right.max_abs_exact, True),
                True,
            )
            next_e.append(e_next)
            next_active.append(True)
        q_boxes, e_bounds, active = next_q, next_e, next_active

    return e_bounds[0], depth


def certify_polynomial_rounding(
    coeffs: Sequence[float | int | Fraction],
    domain: tuple[float | int | Fraction, float | int | Fraction],
    approx_bound: float | int | Fraction = 0,
    *,
    scheme: Literal["horner", "estrin"] = "horner",
    u: float | int | Fraction | None = None,
    fma: bool = True,
    pieces: int = 16,
) -> tuple[Any, Fraction, str]:
    """Certify Horner or Estrin floating-point rounding error via ``lanky.intervals``.

    Delegates directly to ``lanky.intervals.certify_polynomial_approximation``
    (available in ``lanky>=0.12.1``), falling back cleanly to an exact-``Fraction``
    implementation backed by ``lanky.intervals.Interval`` when running on an older
    ``lanky`` release.

    Returns ``(certificate, total_error_exact, backend_label)``.
    """
    if scheme not in ("horner", "estrin"):
        raise ValueError(f"scheme must be 'horner' or 'estrin', got {scheme!r}")
    coeffs_q = tuple(_to_fraction(c) for c in coeffs)
    lo_q, hi_q = _to_fraction(domain[0]), _to_fraction(domain[1])
    approx_q = _to_fraction(approx_bound)
    ulp_q = Fraction(1, 1 << 53) if u is None else _to_fraction(u)

    li = _lanky_interval_mod()
    certify_fn = getattr(li, "certify_polynomial_approximation", None)
    if callable(certify_fn):
        cert, total_err = certify_fn(
            coeffs_q,
            (lo_q, hi_q),
            approx_q,
            scheme=scheme,
            u=ulp_q,
            fma=fma,
            pieces=pieces,
        )
        return cert, total_err, "lanky.intervals"

    # Graceful exact-Fraction fallback for lanky < 0.12.1
    eps = ulp_q if fma else (1 + ulp_q) * (1 + ulp_q) - 1
    if pieces == 1 or lo_q == hi_q:
        subs = [Interval(lo_q, hi_q)]
    else:
        step = (hi_q - lo_q) / pieces
        subs = [
            Interval(
                lo_q + i * step,
                hi_q if i == pieces - 1 else lo_q + (i + 1) * step,
            )
            for i in range(pieces)
        ]
    worst = Fraction(0)
    depth = len(coeffs_q) - 1
    for sub in subs:
        if scheme == "horner":
            b = _fallback_horner_piece_bound(coeffs_q, sub, eps)
        else:
            b, depth = _fallback_estrin_piece_bound(coeffs_q, sub, ulp_q, eps)
        if b > worst:
            worst = b
    cert = _FallbackRoundingCertificate(
        scheme=scheme,
        bound=worst,
        domain=(lo_q, hi_q),
        degree=len(coeffs_q) - 1,
        depth=depth,
        ulp=ulp_q,
        fma=fma,
        step_eps=eps,
        pieces=pieces,
    )
    return cert, cert.total_error(approx_q), "lanky.intervals (fallback)"


def _chebyshev_poly_fit(
    scalar_fn: Callable[[float], float],
    domain: tuple[float, float],
    degree: int,
) -> tuple[np.ndarray, float]:
    """Compute shifted monomial coeffs of degree-``degree`` Chebyshev/Remez fit."""
    lo, hi = float(domain[0]), float(domain[1])
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)

    # Chebyshev nodes of the first kind mapped to [lo, hi]
    k = np.arange(degree + 1, dtype=np.float64)
    theta = (2.0 * k + 1.0) * math.pi / (2.0 * (degree + 1))
    u_nodes = np.cos(theta)
    x_nodes = mid + half * u_nodes
    y_nodes = np.array([scalar_fn(float(x)) for x in x_nodes], dtype=np.float64)

    # Chebyshev coefficients c_j via DCT
    cheb_c = np.zeros(degree + 1, dtype=np.float64)
    for j in range(degree + 1):
        cheb_c[j] = (2.0 / (degree + 1)) * float(np.sum(y_nodes * np.cos(j * theta)))
    cheb_c[0] *= 0.5

    # Convert Chebyshev basis T_j(u) on u in [-1, 1] to monomial basis in t = x - mid
    # T_0(u) = 1, T_1(u) = u, T_j(u) = 2*u*T_{j-1}(u) - T_{j-2}(u)
    t_prev2 = np.zeros(degree + 1, dtype=np.float64)
    t_prev1 = np.zeros(degree + 1, dtype=np.float64)
    t_prev2[0] = 1.0
    mono_u = cheb_c[0] * t_prev2
    if degree >= 1:
        t_prev1[1] = 1.0
        mono_u = mono_u + cheb_c[1] * t_prev1
    for j in range(2, degree + 1):
        t_cur = np.zeros(degree + 1, dtype=np.float64)
        t_cur[1:] = 2.0 * t_prev1[:-1]
        t_cur -= t_prev2
        mono_u = mono_u + cheb_c[j] * t_cur
        t_prev2, t_prev1 = t_prev1, t_cur

    # 1-2 Remez exchange refinement iterations to push toward exact minimax
    grid_u = np.cos(np.linspace(0.0, math.pi, max(64, 16 * (degree + 2))))
    grid_x = mid + half * grid_u
    grid_y = np.array([scalar_fn(float(x)) for x in grid_x], dtype=np.float64)
    # Initial reference points: Chebyshev extrema cos(k*pi/(degree+1))
    ref_u = np.cos(np.linspace(math.pi, 0.0, degree + 2))
    best_mono_u = mono_u.copy()
    best_err = float(np.max(np.abs(grid_y - np.polyval(best_mono_u[::-1], grid_u))))

    for _ in range(4):
        ref_x = mid + half * ref_u
        ref_y = np.array([scalar_fn(float(x)) for x in ref_x], dtype=np.float64)
        # Solve Vandermonde + alternating error E: sum c_j u_i^j + (-1)^i E = f(x_i)
        mat = np.empty((degree + 2, degree + 2), dtype=np.float64)
        for j in range(degree + 1):
            mat[:, j] = ref_u**j
        mat[:, degree + 1] = (-1.0) ** np.arange(degree + 2)
        try:
            sol = np.linalg.solve(mat, ref_y)
        except np.linalg.LinAlgError:
            break
        cand_u = sol[: degree + 1]
        if not np.all(np.isfinite(cand_u)):
            break
        errs = grid_y - np.polyval(cand_u[::-1], grid_u)
        cand_max = float(np.max(np.abs(errs)))
        if cand_max < best_err:
            best_err = cand_max
            best_mono_u = cand_u.copy()
        # Find local extrema of errs for next exchange
        new_ref = list(ref_u)
        worst_idx = int(np.argmax(np.abs(errs)))
        worst_u = float(grid_u[worst_idx])
        # Insert worst_u replacing neighbor with same error sign
        pos = int(np.searchsorted(new_ref, worst_u))
        if 0 < pos < len(new_ref):
            # Pick side with matching sign of residual
            e_worst = float(errs[worst_idx])
            e_left = scalar_fn(float(mid + half * new_ref[pos - 1])) - float(
                np.polyval(cand_u[::-1], new_ref[pos - 1])
            )
            if e_worst * e_left >= 0.0:
                new_ref[pos - 1] = worst_u
            else:
                new_ref[pos] = worst_u
        elif pos == 0:
            new_ref[0] = worst_u
        else:
            new_ref[-1] = worst_u
        if len(set(new_ref)) == degree + 2:
            ref_u = np.array(sorted(new_ref), dtype=np.float64)
        else:
            break

    # Scale from u = (x - mid) / half to t = x - mid: c_k_t = c_k_u / half^k
    inv_half = 1.0 / half
    coeffs_t = np.array(
        [float(best_mono_u[k] * (inv_half**k)) for k in range(degree + 1)],
        dtype=np.float64,
    )
    return coeffs_t, mid


def _build_poly_expr_horner(
    coeffs: Sequence[float],
    t_expr: Any,
    dtype: Any,
) -> Any:
    """Build FMA-chained Horner evaluation ``c_0 + t*(c_1 + t*(...))``."""
    acc: Any = _typed_const(float(coeffs[-1]), dtype)
    for c in reversed(coeffs[:-1]):
        acc = _make_call("fma", t_expr, acc, _typed_const(float(c), dtype))
    return acc


def _build_poly_expr_estrin(
    coeffs: Sequence[float],
    t_expr: Any,
    dtype: Any,
) -> tuple[list[tuple[str, Any]], Any]:
    """Build Estrin tree polynomial evaluation returning ``(power_defs, expr)``.

    ``power_defs`` is a list of ``(name, expr)`` pairs for ``t^2, t^4, t^8, ...``
    so each even power is evaluated once and shared across all tree levels.
    """
    n = len(coeffs)
    if n == 1:
        return [], _typed_const(float(coeffs[0]), dtype)
    if n == 2:
        return [], _make_call(
            "fma",
            t_expr,
            _typed_const(float(coeffs[1]), dtype),
            _typed_const(float(coeffs[0]), dtype),
        )

    level: list[Any] = [_typed_const(float(c), dtype) for c in coeffs]
    powers: list[Any] = [t_expr]
    power_defs: list[tuple[str, Any]] = []
    step = 0
    while len(level) > 1:
        p = powers[step]
        nxt: list[Any] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(_make_call("fma", p, level[i + 1], level[i]))
            else:
                nxt.append(level[i])
        level = nxt
        if len(level) > 1:
            p_next = _make_mul(p, p)
            power_defs.append((f"_estrin_p{1 << (step + 1)}", p_next))
            powers.append(p_next)
        step += 1
    return power_defs, level[0]


#: How many points stand in for a domain, for a callable without an enclosure.
_SAMPLES = 4097

#: Where an error bound comes from: loopty's own enclosure of a built-in function,
#: an ``interval_func`` that the caller gives, or samples. With each, the name of the
#: number in the provenance and what found it.
_BOUND_FROM = {
    "enclosed": ("certified_max_error", "lanky.intervals"),
    "given": ("claimed_max_error", "the caller's interval_func"),
    "sampled": ("estimated_max_error", "samples"),
}


def _bound_from(func: Any, dual_fn: Any) -> str:
    """Which of :data:`_BOUND_FROM` the bound for ``func`` is."""
    if dual_fn is None:
        return "sampled"
    return "enclosed" if isinstance(func, str) else "given"


def _error_fact(
    name: str,
    term: Any,
    what: str,
    bound: float,
    domain: tuple[float, float],
    *,
    source: str,
    exact_bound: Fraction | None = None,
) -> Any:
    """The fact of an error bound, which is as good as its ``source``.

    Exact 128-bit outward-rounded rational interval arithmetic (``lanky.intervals``)
    decides it for a built-in function. With an enclosure that the caller gives, the
    bound is ``assumed``, as the word of a caller's verifier is.
    """
    from lanky.ledger import Fact, Status

    lo, hi = domain
    where = f"on [{lo}, {hi}], in exact arithmetic"
    given: dict[str, Any] = {}
    status, decided_by = Status.DECIDED, "interval arithmetic"
    if source == "sampled":
        status, decided_by = Status.TESTED, f"{_SAMPLES} samples"
        words = (
            f"{what} is off by about {bound:.3e} {where}: estimated from {_SAMPLES} "
            "samples, which is no bound"
        )
    elif source == "given":
        status, decided_by = Status.ASSUMED, None
        given["reason"] = "the enclosure came with the function, and nothing checks it"
        words = (
            f"{what} is off by at most {bound:.3e} {where}, only if the interval_func "
            f"encloses the function: assumed, {given['reason']}"
        )
    else:
        given["certification_backend"] = "lanky.intervals"
        if exact_bound is not None:
            given["exact_bound_fraction"] = exact_bound
        words = (
            f"{what} is off by at most {bound:.3e} {where}, certified by exact "
            "outward-rounded rational interval arithmetic (lanky.intervals)"
        )
    return Fact(
        id=f"derive-bound:{name}:{term.name}",
        kind="derive-bound",
        statement=f"{words}. Rounding in the kernel is not counted",
        status=status,
        decided_by=decided_by,
        provenance={
            ("certified_bound" if source == "enclosed" else _BOUND_FROM[source][0]): (
                bound
            ),
            "domain": domain,
            **given,
        },
        where=term.where or "<derive>",
        owner=term.name,
    )


def _drawn_inside(
    arg: Any, domain: tuple[float, float]
) -> Callable[[dict[str, Any]], None]:
    """Draws the array or number that ``arg`` reads again, inside ``domain``."""
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    node = arg.aggregate if isinstance(arg, SUBSCRIPT_TYPES) else arg
    name = node.name if isinstance(node, VAR_TYPES) else None

    def adjust(given: dict[str, Any]) -> None:
        value = given.get(name) if name is not None else None
        if value is None:
            return
        rng = np.random.default_rng(0)
        lo, hi = domain
        cells = value.numpy() if hasattr(value, "numpy") else value
        if isinstance(cells, np.ndarray):
            cells[...] = lo + (hi - lo) * rng.random(cells.shape)
        elif isinstance(cells, float | np.floating):
            given[name] = type(cells)(lo + (hi - lo) * rng.random())

    return adjust
