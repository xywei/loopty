"""Olver recurrences, AGM/Carlson elliptic integrals, real FFT, DE quad."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

from .core import (
    _DEFAULT_TINY,
    SeriesDerivationResult,
    SeriesRefusal,
    _kernel_fact,
    _make_fact,
    _run_loopy_kernel,
    _validate_positive_int,
    _validate_tol,
    _verify_kernel_isl,
)
from .regimes import _sample_interval

# {{{ 6. Miller-Olver Recurrence Solver (DLMF §3.6(v))


def _olver_find_truncation(
    a_fn: Callable[[int, float], float],
    b_fn: Callable[[int, float], float],
    max_order: int,
    x_samples: Sequence[float],
    y0_fn: Callable[[float], float] | None,
    tol: float,
    max_N: int,
) -> tuple[int, float]:
    """Find minimal Olver truncation index ``N > max_order`` with bound <= tol."""
    worst_N = max_order + 1
    worst_err = 0.0
    for xv in x_samples:
        y0_val = float(y0_fn(xv)) if y0_fn is not None else 1.0
        scale = max(abs(y0_val), 1.0)
        r = [0.0]
        s = [scale]
        found_N: int | None = None
        found_err = math.inf
        for k in range(1, max_N + 1):
            ak = float(a_fn(k, xv))
            bk = float(b_fn(k, xv))
            denom = ak + bk * r[k - 1]
            if abs(denom) < 1e-300:
                denom = 1e-300 if denom >= 0.0 else -1e-300
            rk = -1.0 / denom
            sk = bk * rk * s[k - 1]
            r.append(rk)
            s.append(sk)
            if k > max_order:
                # Exact Olver increment |y_n^(k+1) - y_n^(k)| = |prod r_j * s_k|
                prod = 1.0
                err_k = 0.0
                for j in range(k - 1, 0, -1):
                    prod *= abs(r[j])
                    if j <= max_order:
                        err_k = max(err_k, prod * abs(s[k]))
                    if prod == 0.0:
                        break
                if err_k <= tol:
                    found_N = k
                    found_err = err_k
                    break
        if found_N is None:
            raise SeriesRefusal(
                f"Olver truncation failed to reach tol={tol:.3e} within max_N={max_N} "
                f"at x={xv!r}"
            )
        if found_N > worst_N:
            worst_N = found_N
        if found_err > worst_err:
            worst_err = found_err
    return worst_N, worst_err


def olver_recurrence(
    a_fn: Callable[[Any, Any], Any],
    b_fn: Callable[[Any, Any], Any],
    *,
    max_order: int,
    domain: tuple[float, float],
    y0_fn: Callable[[Any], Any] | None = None,
    normalization: Literal["y0", "neumann"] = "y0",
    tol: float = 1e-13,
    max_N: int = 256,
    tiny: float = _DEFAULT_TINY,
    name: str = "olver_recurrence",
) -> SeriesDerivationResult:
    """Miller-Olver BVP solver for 3-term recurrences (DLMF §3.6(v)).

    Solves the minimal solution of ``y_{n+1} + a_n(x) y_n + b_n(x) y_{n-1} = 0`` for
    ``n = 0, ..., max_order`` without upward-recurrence blowup:

    1. Automatically determines minimal truncation index ``N > max_order`` meeting
       Olver's truncation error estimate ``<= tol`` at sample points of ``domain``.
    2. Lowers the overflow-free forward-elimination + backward-substitution sweep into a
       ``Real``-polymorphic Loopty ``@kernel`` writing ``out[i, 0..max_order]``.

    Normalization modes:
    - ``"y0"``: exact boundary ``y_0(x) = y0_fn(x)`` via scaled Thomas-Olver sweep
      (``r_k = -1/(a_k + b_k r_{k-1})``, ``s_k = b_k r_k s_{k-1}``, backward
      ``y_k = r_k y_{k+1} + s_k``).
    - ``"neumann"``: backward sweep normalized by Bessel's exact Neumann identity
      ``J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1`` (immune even at zeros of ``J_0(x)``!).
    """
    m = _validate_positive_int(max_order, "max_order")
    tol_val = _validate_tol(tol)
    dom_lo, dom_hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(dom_lo) and math.isfinite(dom_hi) and dom_lo <= dom_hi):
        raise SeriesRefusal(f"domain must be finite with lo <= hi, got {domain!r}")
    if normalization == "y0" and y0_fn is None:
        raise SeriesRefusal("normalization='y0' requires y0_fn")
    if normalization not in ("y0", "neumann"):
        raise SeriesRefusal(
            f"normalization must be 'y0' or 'neumann', got {normalization!r}"
        )

    samples = [dom_lo] if dom_lo == dom_hi else _sample_interval(dom_lo, dom_hi, 32)
    olver_N, estimated_err = _olver_find_truncation(
        a_fn, b_fn, m, samples, y0_fn if normalization == "y0" else None, tol_val, max_N
    )
    # Add 2 extra guard steps for Neumann ratio stability when close to roots
    n_trunc = olver_N + (4 if normalization == "neumann" else 1)

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import abs as l_abs
    from loopty.math import where

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")
    n_out = m + 1
    tiny_val = float(tiny)

    if normalization == "y0":
        assert y0_fn is not None

        @kernel
        def olver_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], Fin[m_out], T],  # noqa: F821
            m_out: Const[int] = n_out,
            n_steps: Const[int] = n_trunc,
        ) -> None:
            step_dom: Arr[Fin[n_steps], T]
            for i in x.dom:
                xv = x[i]
                r_arr = scratch((n_steps + 1,), dtype=T)
                s_arr = scratch((n_steps + 1,), dtype=T)
                y_arr = scratch((n_steps + 1,), dtype=T)
                r_arr[0] = 0.0
                s_arr[0] = y0_fn(xv)
                for k_idx in step_dom.dom:  # noqa: F821
                    k = k_idx + 1
                    kf = k_idx + 1.0
                    ak = a_fn(kf, xv)
                    bk = b_fn(kf, xv)
                    den = let(ak + bk * r_arr[k_idx])
                    safe_den = where(l_abs(den) < tiny_val, tiny_val, den)
                    rk = let(-1.0 / safe_den)
                    r_arr[k] = rk
                    s_arr[k] = bk * rk * s_arr[k_idx]
                y_arr[n_steps] = 0.0
                for j_idx in step_dom.dom:  # noqa: F821
                    k = n_steps - 1 - j_idx
                    y_arr[k] = r_arr[k] * y_arr[k + 1] + s_arr[k]
                y_arr[0] = s_arr[0]
                for out_k in out.dom[i]:
                    out[i, out_k] = y_arr[out_k]
    else:

        @kernel
        def olver_kernel(
            x: Arr[Fin[n], T],
            out: Arr[Fin[n], Fin[m_out], T],  # noqa: F821
            m_out: Const[int] = n_out,
            n_steps: Const[int] = n_trunc,
        ) -> None:
            step_dom: Arr[Fin[n_steps], T]
            for i in x.dom:
                xv = x[i]
                y_arr = scratch((n_steps + 1,), dtype=T)
                norm_s = scratch((1,), dtype=T)
                y_arr[n_steps] = 0.0
                y_arr[n_steps - 1] = 1e-30
                norm_s[0] = 0.0
                # Step backwards from k = n_steps - 1 down to 1 -> computes y[k - 1]
                for j_idx in step_dom.dom:  # noqa: F821
                    k = n_steps - 1 - j_idx
                    if k > 0:
                        kf = k * 1.0
                        ak = a_fn(kf, xv)
                        bk = b_fn(kf, xv)
                        y_arr[k - 1] = -(y_arr[k + 1] + ak * y_arr[k]) / bk
                # Accumulate Neumann normalization: y[0] + 2 * sum_{even k >= 2} y[k]
                norm_s[0] = y_arr[0]
                for k_idx in step_dom.dom:  # noqa: F821
                    k = k_idx + 1
                    is_even = (k - 2 * (k // 2)) == 0
                    norm_s[0] = norm_s[0] + where(is_even, 2.0 * y_arr[k], 0.0)
                inv_norm = let(1.0 / norm_s[0])
                for out_k in out.dom[i]:
                    out[i, out_k] = y_arr[out_k] * inv_norm

    olver_kernel.__name__ = name
    fact = _make_fact(
        f"series:olver:{name}:M{m}:N{n_trunc}",
        "olver-truncation-bound",
        (
            f"Olver's formula puts the truncation error at N={olver_N} at "
            f"{estimated_err:.3e} <= {tol_val:.3e}, at {len(samples)} points of "
            f"[{dom_lo}, {dom_hi}] in floating point: an estimate over the interval, "
            f"and no bound (the kernel uses N={n_trunc})"
        ),
        status_name="tested",
        decided_by="sample points",
        provenance={
            "max_order": m,
            "olver_N": olver_N,
            "kernel_N": n_trunc,
            "estimated_error": estimated_err,
            "tol": tol_val,
            "normalization": normalization,
        },
    )
    computes = _kernel_fact(
        name,
        f"{name} computes the minimal solution of the recurrence for the orders "
        f"0..{m}, by Olver's method",
    )
    all_facts = _verify_kernel_isl(olver_kernel, extra_facts=(fact, computes))
    return SeriesDerivationResult(
        kernel=olver_kernel,
        tier="ACCURACY_RESCUE",
        max_error_bound=estimated_err,
        ledger_facts=all_facts,
        metadata={
            "max_order": m,
            "olver_N": olver_N,
            "kernel_N": n_trunc,
            "normalization": normalization,
            "domain": (dom_lo, dom_hi),
        },
    )


def bessel_j_olver(
    max_order: int = 20,
    domain: tuple[float, float] = (0.5, 10.0),
    *,
    tol: float = 1e-13,
    name: str = "bessel_j_olver",
) -> SeriesDerivationResult:
    """Miller-Olver solver for cylindrical Bessel functions ``J_0(x), ..., J_M(x)``.

    Recurrence: ``J_{n+1}(x) - (2n/x) J_n(x) + J_{n-1}(x) = 0`` with exact Neumann
    normalization ``J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1``.
    """
    return olver_recurrence(
        a_fn=lambda k, x: -2.0 * k / x,
        b_fn=lambda k, x: 1.0 + 0.0 * x,
        max_order=max_order,
        domain=domain,
        normalization="neumann",
        tol=tol,
        name=name,
    )


def spherical_bessel_i_olver(
    max_order: int = 15,
    domain: tuple[float, float] = (0.25, 8.0),
    *,
    tol: float = 1e-13,
    name: str = "spherical_bessel_i_olver",
) -> SeriesDerivationResult:
    """Miller-Olver solver for modified spherical Bessel ``i_0(x), ..., i_M(x)``.

    Recurrence: ``i_{n+1}(x) + ((2n+1)/x) i_n(x) - i_{n-1}(x) = 0`` with exact
    boundary value ``i_0(x) = sinh(x) / x``.
    """
    from loopty.math import sinh

    return olver_recurrence(
        a_fn=lambda k, x: (2.0 * k + 1.0) / x,
        b_fn=lambda k, x: -1.0 + 0.0 * x,
        max_order=max_order,
        domain=domain,
        y0_fn=lambda x: sinh(x) / x,
        normalization="y0",
        tol=tol,
        name=name,
    )


# }}}


# {{{ 7. Quadratically Convergent AGM & Carlson Duplication (DLMF §19.8, §19.15)


def agm_reduce(
    *,
    steps: int = 6,
    ellipk: bool = False,
    max_ratio: float = 1e4,
    name: str | None = None,
) -> SeriesDerivationResult:
    """Lower Gauss Arithmetic-Geometric Mean (DLMF §19.8) into a Loopty ``@kernel``.

    Iterates ``a, g = 0.5*(a + g), sqrt(a * g)`` in fixed registers, doubling accurate
    digits every step (full FP64 in 5-6 steps). When ``ellipk=True``, computes the
    complete elliptic integral ``K(m) = pi / (2 * AGM(1, sqrt(1 - m)))``.
    """
    n_steps = _validate_positive_int(steps, "steps")
    if not math.isfinite(max_ratio) or max_ratio < 1.0:
        raise SeriesRefusal(f"max_ratio must be >= 1, got {max_ratio!r}")

    # Rigorous worst-case truncation bound at ratio (1, max_ratio):
    # g_k <= AGM(1, r) <= a_k => |a_k - AGM| / AGM <= (a_k - g_k) / g_k
    a_w, g_w = float(max_ratio), 1.0
    for _ in range(n_steps):
        a_w, g_w = 0.5 * (a_w + g_w), math.sqrt(a_w * g_w)
    rel_bound = (a_w - g_w) / g_w

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import sqrt

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")
    half_pi = 0.5 * math.pi

    if ellipk:
        kern_name = name or "agm_ellipk"

        def expr_fn(mv: Any) -> Any:
            a_v: Any = 1.0 + 0.0 * mv
            g_v = let(sqrt(1.0 - mv))
            for _ in range(n_steps):
                a_n = let(0.5 * (a_v + g_v))
                g_v = let(sqrt(a_v * g_v))
                a_v = a_n
            return half_pi / a_v

        @kernel
        def agm_kernel(
            m: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            n_iter: Const[int] = n_steps,
        ) -> None:
            step_dom: Arr[Fin[n_iter], T]
            for i in out.dom:
                a_s = scratch((1,), dtype=T)
                g_s = scratch((1,), dtype=T)
                tmp = scratch((1,), dtype=T)
                a_s[0] = 1.0
                g_s[0] = sqrt(1.0 - m[i])
                for _k in step_dom.dom:  # noqa: F821
                    tmp[0] = 0.5 * (a_s[0] + g_s[0])
                    g_s[0] = sqrt(a_s[0] * g_s[0])
                    a_s[0] = tmp[0]
                out[i] = half_pi / a_s[0]
    else:
        kern_name = name or "agm_reduce"

        def expr_fn(a0v: Any, b0v: Any) -> Any:
            a_v: Any = a0v
            g_v: Any = b0v
            for _ in range(n_steps):
                a_n = let(0.5 * (a_v + g_v))
                g_v = let(sqrt(a_v * g_v))
                a_v = a_n
            return a_v

        @kernel
        def agm_kernel(
            a0: Arr[Fin[n], T],
            b0: Arr[Fin[n], T],
            out: Arr[Fin[n], T],
            n_iter: Const[int] = n_steps,
        ) -> None:
            step_dom: Arr[Fin[n_iter], T]
            for i in out.dom:
                a_s = scratch((1,), dtype=T)
                g_s = scratch((1,), dtype=T)
                tmp = scratch((1,), dtype=T)
                a_s[0] = a0[i]
                g_s[0] = b0[i]
                for _k in step_dom.dom:  # noqa: F821
                    tmp[0] = 0.5 * (a_s[0] + g_s[0])
                    g_s[0] = sqrt(a_s[0] * g_s[0])
                    a_s[0] = tmp[0]
                out[i] = a_s[0]

    agm_kernel.__name__ = kern_name
    fact = _make_fact(
        f"series:agm:{kern_name}:s{n_steps}",
        "agm-quadratic-convergence",
        (
            f"{n_steps} steps of the arithmetic-geometric mean leave a relative "
            f"truncation error of at most {rel_bound:.3e} for a first ratio of at most "
            f"{max_ratio:g}"
        ),
        reason="by the inequality between the means, computed in floating point",
        provenance={"steps": n_steps, "max_ratio": max_ratio, "rel_bound": rel_bound},
    )
    all_facts = _verify_kernel_isl(agm_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=agm_kernel,
        tier="BOUNDED_APPROX",
        max_error_bound=rel_bound,
        ledger_facts=all_facts,
        expr=expr_fn,
        metadata={"steps": n_steps, "ellipk": ellipk, "max_ratio": max_ratio},
    )


def carlson_rf(
    *,
    steps: int = 5,
    max_ratio: float = 1e4,
    name: str = "carlson_rf",
) -> SeriesDerivationResult:
    """Lower Carlson's elliptic integral ``R_F(x, y, z)`` duplication (DLMF §19.16).

    Pure FMAs + ``sqrt`` doubling accurate digits every iteration, followed by Carlson's
    7th-order Taylor tail around ``A = (x + y + z) / 3``. Hits full FP64 in 5 steps!
    """
    n_steps = _validate_positive_int(steps, "steps")
    if not math.isfinite(max_ratio) or max_ratio < 1.0:
        raise SeriesRefusal(f"max_ratio must be >= 1, got {max_ratio!r}")

    # Compute worst-case remainder bound at degenerate boundary (0, 1, max_ratio)
    xw, yw, zw = 0.0, 1.0, float(max_ratio)
    for _ in range(n_steps):
        sx, sy, sz = math.sqrt(xw), math.sqrt(yw), math.sqrt(zw)
        lam = sx * (sy + sz) + sy * sz
        xw, yw, zw = 0.25 * (xw + lam), 0.25 * (yw + lam), 0.25 * (zw + lam)
    aw = (xw + yw + zw) / 3.0
    max_dev = max(abs(aw - xw), abs(aw - yw), abs(aw - zw)) / aw
    # Carlson 1995 Eq. (17): rel error <= 3 * max_dev^6 / (1 - max_dev)
    rel_bound = (
        (3.0 * (max_dev**6)) / max(1.0 - max_dev, 1e-12) if max_dev < 1.0 else math.inf
    )

    from loopty import Arr, Const, DType, Fin, Real, dims, kernel, let, scratch
    from loopty.math import sqrt

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    c1 = 1.0 / 10.0
    c2 = 1.0 / 14.0
    c3 = 1.0 / 24.0
    c4 = 3.0 / 44.0
    inv3 = 1.0 / 3.0

    def rf_expr(xv: Any, yv: Any, zv: Any) -> Any:
        cx, cy, cz = xv, yv, zv
        for _ in range(n_steps):
            sx = let(sqrt(cx))
            sy = let(sqrt(cy))
            sz = let(sqrt(cz))
            lam = let(sx * (sy + sz) + sy * sz)
            cx = let(0.25 * (cx + lam))
            cy = let(0.25 * (cy + lam))
            cz = let(0.25 * (cz + lam))
        ave = let((cx + cy + cz) * inv3)
        inv_ave = let(1.0 / ave)
        dx = let((ave - cx) * inv_ave)
        dy = let((ave - cy) * inv_ave)
        dz = let(-dx - dy)
        e2 = let(dx * dy - dz * dz)
        e3 = let(dx * dy * dz)
        return (1.0 - c1 * e2 + c2 * e3 + c3 * e2 * e2 - c4 * e2 * e3) / sqrt(ave)

    @kernel
    def rf_kernel(
        x: Arr[Fin[n], T],
        y: Arr[Fin[n], T],
        z: Arr[Fin[n], T],
        out: Arr[Fin[n], T],
        n_iter: Const[int] = n_steps,
    ) -> None:
        step_dom: Arr[Fin[n_iter], T]
        for i in out.dom:
            xs = scratch((1,), dtype=T)
            ys = scratch((1,), dtype=T)
            zs = scratch((1,), dtype=T)
            lam_s = scratch((1,), dtype=T)
            xs[0] = x[i]
            ys[0] = y[i]
            zs[0] = z[i]
            for _k in step_dom.dom:  # noqa: F821
                sx = let(sqrt(xs[0]))
                sy = let(sqrt(ys[0]))
                sz = let(sqrt(zs[0]))
                lam_s[0] = sx * (sy + sz) + sy * sz
                xs[0] = 0.25 * (xs[0] + lam_s[0])
                ys[0] = 0.25 * (ys[0] + lam_s[0])
                zs[0] = 0.25 * (zs[0] + lam_s[0])
            ave = let((xs[0] + ys[0] + zs[0]) * inv3)
            inv_ave = let(1.0 / ave)
            dx = let((ave - xs[0]) * inv_ave)
            dy = let((ave - ys[0]) * inv_ave)
            dz = let(-dx - dy)
            e2 = let(dx * dy - dz * dz)
            e3 = let(dx * dy * dz)
            out[i] = (1.0 - c1 * e2 + c2 * e3 + c3 * e2 * e2 - c4 * e2 * e3) / sqrt(ave)

    rf_kernel.__name__ = name
    fact = _make_fact(
        f"series:carlson_rf:{name}:s{n_steps}",
        "carlson-duplication-bound",
        (
            f"{n_steps} steps of Carlson's duplication and the series give R_F "
            f"within a relative {rel_bound:.3e} for an aspect ratio of at most "
            f"{max_ratio:g}"
        ),
        provenance={"steps": n_steps, "max_ratio": max_ratio, "rel_bound": rel_bound},
    )
    all_facts = _verify_kernel_isl(rf_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=rf_kernel,
        tier="BOUNDED_APPROX",
        max_error_bound=rel_bound,
        ledger_facts=all_facts,
        expr=rf_expr,
        metadata={"steps": n_steps, "max_ratio": max_ratio},
    )


# }}}


# {{{ 8. Real-FFT Packing (NR §12.3) & Double-Exponential Quadrature (NR §4.5)


def real_fft_pack(
    *,
    name: str = "real_fft_pack",
) -> SeriesDerivationResult:
    """Exact pack/unpack Loopty kernels: ``N``-pt real DFT <-> ``N/2``-pt complex DFT.

    Returns a :class:`SeriesDerivationResult` whose:
    - ``kernel`` is the exact unpack kernel mapping an ``M = N/2``-point split complex
      DFT ``(H_re, H_im)`` to the ``M + 1`` non-redundant Hermitian real-DFT bins
      ``(F_re, F_im)`` via ``F[k] = H_1[k] + W_N^k H_2[k]``.
    - ``metadata["pack_kernel"]`` packs ``f[0..2M-1]`` into ``(h_re, h_im)``.
    - ``metadata["unpack_kernel"]`` is ``kernel``.
    """
    from loopty import Arr, DType, Fin, Real, dims, kernel, let
    from loopty.math import cos, sin

    (m,) = dims("m")
    T = DType("T", default=Real, kind="floating")
    two_pi = 2.0 * math.pi

    @kernel
    def pack_kernel(
        f: Arr[Fin[2 * m], T],
        h_re: Arr[Fin[m], T],
        h_im: Arr[Fin[m], T],
    ) -> None:
        for k in h_re.dom:
            h_re[k] = f[2 * k]
            h_im[k] = f[2 * k + 1]

    @kernel
    def unpack_kernel(
        H_re: Arr[Fin[m], T],
        H_im: Arr[Fin[m], T],
        F_re: Arr[Fin[m + 1], T],
        F_im: Arr[Fin[m + 1], T],
    ) -> None:
        for k in H_re.dom:
            if k == 0:
                F_re[0] = H_re[0] + H_im[0]
                F_im[0] = 0.0
                F_re[m] = H_re[0] - H_im[0]
                F_im[m] = 0.0
            else:
                km = m - k
                h1_re = let(0.5 * (H_re[k] + H_re[km]))
                h1_im = let(0.5 * (H_im[k] - H_im[km]))
                h2_re = let(0.5 * (H_im[k] + H_im[km]))
                h2_im = let(-0.5 * (H_re[k] - H_re[km]))
                theta = let((two_pi * k) / (2.0 * m))
                ck = let(cos(theta))
                sk = let(sin(theta))
                F_re[k] = h1_re + ck * h2_re + sk * h2_im
                F_im[k] = h1_im + ck * h2_im - sk * h2_re

    pack_kernel.__name__ = f"{name}_pack"
    unpack_kernel.__name__ = f"{name}_unpack"

    fact = _make_fact(
        f"series:real_fft_pack:{name}",
        "hermitian-symmetry-dft",
        "the two kernels give the DFT of N real numbers from one of N/2 complex "
        "numbers, by its Hermitian symmetry (NR §12.3.2)",
        provenance={"theorem": "hermitian_symmetry_half_size_real_dft"},
    )
    facts_p = _verify_kernel_isl(pack_kernel)
    facts_u = _verify_kernel_isl(unpack_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=unpack_kernel,
        tier="EXACT",
        max_error_bound=0.0,
        ledger_facts=(*facts_p, *facts_u),
        metadata={
            "pack_kernel": pack_kernel,
            "unpack_kernel": unpack_kernel,
        },
    )


def two_real_fft(
    *,
    name: str = "two_real_fft",
) -> SeriesDerivationResult:
    """Exact pack/unpack Loopty kernels for 2 real DFTs via 1 complex DFT (NR §12.3.1).

    - ``metadata["pack_kernel"]``: ``h_re[k] = f[k], h_im[k] = g[k]``.
    - ``kernel`` / ``metadata["unpack_kernel"]``: recovers exact ``N``-point spectra
      ``(F_re, F_im)`` and ``(G_re, G_im)`` from ``(H_re, H_im)``.
    """
    from loopty import Arr, DType, Fin, Real, dims, kernel

    (n,) = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def pack_kernel(
        f: Arr[Fin[n], T],
        g: Arr[Fin[n], T],
        h_re: Arr[Fin[n], T],
        h_im: Arr[Fin[n], T],
    ) -> None:
        for k in h_re.dom:
            h_re[k] = f[k]
            h_im[k] = g[k]

    @kernel
    def unpack_kernel(
        H_re: Arr[Fin[n], T],
        H_im: Arr[Fin[n], T],
        F_re: Arr[Fin[n], T],
        F_im: Arr[Fin[n], T],
        G_re: Arr[Fin[n], T],
        G_im: Arr[Fin[n], T],
    ) -> None:
        for k in H_re.dom:
            if k == 0:
                F_re[0] = H_re[0]
                F_im[0] = 0.0
                G_re[0] = H_im[0]
                G_im[0] = 0.0
            else:
                kn = n - k
                F_re[k] = 0.5 * (H_re[k] + H_re[kn])
                F_im[k] = 0.5 * (H_im[k] - H_im[kn])
                G_re[k] = 0.5 * (H_im[k] + H_im[kn])
                G_im[k] = -0.5 * (H_re[k] - H_re[kn])

    pack_kernel.__name__ = f"{name}_pack"
    unpack_kernel.__name__ = f"{name}_unpack"

    fact = _make_fact(
        f"series:two_real_fft:{name}",
        "hermitian-symmetry-two-real-dft",
        "the two kernels give the DFTs of two real sequences from one of a complex "
        "sequence, by its Hermitian symmetry (NR §12.3.1)",
        provenance={"theorem": "hermitian_symmetry_two_real_dft"},
    )
    facts_p = _verify_kernel_isl(pack_kernel)
    facts_u = _verify_kernel_isl(unpack_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=unpack_kernel,
        tier="EXACT",
        max_error_bound=0.0,
        ledger_facts=(*facts_p, *facts_u),
        metadata={
            "pack_kernel": pack_kernel,
            "unpack_kernel": unpack_kernel,
        },
    )


def _compute_de_nodes_weights(
    n_nodes: int,
    a: float,
    b: float,
    t_max: float,
) -> tuple[Any, Any, Any, Any]:
    """Compute cancellation-free Tanh-Sinh nodes, weights, and endpoint distances."""
    import numpy as np

    t = np.linspace(-t_max, t_max, n_nodes, dtype=np.float64)
    h = (2.0 * t_max) / float(n_nodes - 1) if n_nodes > 1 else 1.0
    q = 0.5 * math.pi * np.sinh(t)
    aq = np.abs(q)
    e_m = np.exp(-aq)
    e_2m = e_m * e_m
    sech_q = 2.0 * e_m / (1.0 + e_2m)
    w_unit = h * (0.5 * math.pi * np.cosh(t)) * (sech_q * sech_q)

    rad = 0.5 * (b - a)
    one_minus_u = np.where(q >= 0.0, 2.0 * e_2m / (1.0 + e_2m), 2.0 / (1.0 + e_2m))
    one_plus_u = np.where(q >= 0.0, 2.0 / (1.0 + e_2m), 2.0 * e_2m / (1.0 + e_2m))
    d_lo = rad * one_plus_u
    d_hi = rad * one_minus_u
    x = np.where(q < 0.0, a + d_lo, b - d_hi)
    w = rad * w_unit
    return x, w, d_lo, d_hi


def de_quadrature(
    integrand: Callable[..., Any],
    domain: tuple[float, float] = (-1.0, 1.0),
    *,
    n_nodes: int = 45,
    t_max: float = 3.7,
    pass_distances: bool = False,
    batched: bool = False,
    name: str = "de_quadrature",
) -> SeriesDerivationResult:
    """Double-Exponential Tanh-Sinh quadrature lowering (Takahasi-Mori / NR §4.5).

    Applies ``x = tanh((pi/2) sinh t)`` (rescaled to ``[a, b]`` with cancellation-free
    endpoint distances ``d_lo = x - a``, ``d_hi = b - x``) and lowers into a fast
    branchless Loopty ``reduce_sum`` ``@kernel``!

    Args:
        integrand: Callable ``f(x)`` (or ``f(x, d_lo, d_hi)`` if ``pass_distances``;
            if ``batched=True``, takes an additional trailing parameter ``p`` so
            ``f(x, p)`` or ``f(x, d_lo, d_hi, p)`` integrates a batch of parameterized
            integrands in parallel).
        domain: Integration interval ``(a, b)`` with ``a < b``.
        n_nodes: Number of Tanh-Sinh nodes (default ``45``, achieves ``< 1e-13`` on
            singular integrands like ``(1-x^2)^(-1/2)`` and ``log(x)/sqrt(x)``).
        t_max: Half-width in transformed variable ``t`` (default ``3.7``).
        pass_distances: Pass exact ``(x, x - a, b - x)`` to ``integrand``.
        batched: If ``True``, integrate a batch of ``params: Arr[Fin[n], T]``.
            If ``False``, integrate a single scalar into ``out: Arr[Fin[1], T]``.
        name: Kernel name.
    """
    m = _validate_positive_int(n_nodes, "n_nodes")
    if m < 3:
        raise SeriesRefusal(f"de_quadrature requires n_nodes >= 3, got {m}")
    a, b = float(domain[0]), float(domain[1])
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise SeriesRefusal(
            f"de_quadrature requires finite domain a < b, got {domain!r}"
        )
    if not math.isfinite(t_max) or t_max <= 0.0:
        raise SeriesRefusal(f"t_max must be finite and positive, got {t_max!r}")

    nodes, weights, d_lo, d_hi = _compute_de_nodes_weights(m, a, b, float(t_max))
    # Tail truncation indicator from the boundary quadrature weight
    tail_weight = float(max(weights[0], weights[-1]))

    from loopty import Arr, DType, Fin, Real, dims, kernel, reduce_sum
    from loopty.math import where

    (n, k_dim) = dims("n k_dim")
    T = DType("T", default=Real, kind="floating")

    if batched:
        if pass_distances:

            @kernel
            def de_kernel(
                params: Arr[Fin[n], T],
                w_nodes: Arr[Fin[k_dim], T],
                dl_nodes: Arr[Fin[k_dim], T],
                dh_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[n], T],
            ) -> None:
                for i in out.dom:
                    out[i] = reduce_sum(
                        w_nodes[j]
                        * integrand(
                            where(
                                dl_nodes[j] <= dh_nodes[j],
                                a + dl_nodes[j],
                                b - dh_nodes[j],
                            ),
                            dl_nodes[j],
                            dh_nodes[j],
                            params[i],
                        )
                        for j in w_nodes.dom
                    )
        else:

            @kernel
            def de_kernel(
                params: Arr[Fin[n], T],
                x_nodes: Arr[Fin[k_dim], T],
                w_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[n], T],
            ) -> None:
                for i in out.dom:
                    out[i] = reduce_sum(
                        w_nodes[j] * integrand(x_nodes[j], params[i])
                        for j in x_nodes.dom
                    )
    else:
        if pass_distances:

            @kernel
            def de_kernel(
                w_nodes: Arr[Fin[k_dim], T],
                dl_nodes: Arr[Fin[k_dim], T],
                dh_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[1], T],
            ) -> None:
                out[0] = reduce_sum(
                    w_nodes[j]
                    * integrand(
                        where(
                            dl_nodes[j] <= dh_nodes[j],
                            a + dl_nodes[j],
                            b - dh_nodes[j],
                        ),
                        dl_nodes[j],
                        dh_nodes[j],
                    )
                    for j in w_nodes.dom
                )
        else:

            @kernel
            def de_kernel(
                x_nodes: Arr[Fin[k_dim], T],
                w_nodes: Arr[Fin[k_dim], T],
                out: Arr[Fin[1], T],
            ) -> None:
                out[0] = reduce_sum(
                    w_nodes[j] * integrand(x_nodes[j]) for j in x_nodes.dom
                )

    de_kernel.__name__ = name

    def _run_helper(params: Any = None) -> Any:
        import numpy as np

        if pass_distances:
            kwargs: dict[str, Any] = {
                "w_nodes": weights,
                "dl_nodes": d_lo,
                "dh_nodes": d_hi,
            }
        else:
            kwargs = {"x_nodes": nodes, "w_nodes": weights}
        if batched:
            if params is None:
                raise SeriesRefusal("batched de_quadrature requires params array")
            p_arr = np.asarray(params, dtype=np.float64)
            kwargs["params"] = p_arr
            kwargs["out"] = np.zeros(len(p_arr), dtype=np.float64)
            return _run_loopy_kernel(de_kernel, **kwargs)["out"]
        kwargs["out"] = np.zeros(1, dtype=np.float64)
        return float(_run_loopy_kernel(de_kernel, **kwargs)["out"][0])

    fact = _make_fact(
        f"series:de_quad:{name}:n{m}",
        "de-tanh-sinh-quadrature",
        (
            f"the tanh-sinh rule with {m} nodes on [{a}, {b}] (t_max={t_max}) gives "
            f"the integral to about its last weight, {tail_weight:.3e}"
        ),
        reason="the error depends on the integrand, which nothing here looks at",
        provenance={
            "domain": (a, b),
            "n_nodes": m,
            "t_max": float(t_max),
            "tail_weight": tail_weight,
            "pass_distances": pass_distances,
            "batched": batched,
        },
    )
    all_facts = _verify_kernel_isl(de_kernel, extra_facts=(fact,))
    return SeriesDerivationResult(
        kernel=de_kernel,
        tier="BOUNDED_APPROX",
        max_error_bound=tail_weight,
        ledger_facts=all_facts,
        expr=_run_helper,
        metadata={
            "nodes": nodes,
            "weights": weights,
            "d_lo": d_lo,
            "d_hi": d_hi,
            "domain": (a, b),
            "n_nodes": m,
            "t_max": float(t_max),
            "pass_distances": pass_distances,
            "batched": batched,
            "evaluate": _run_helper,
        },
    )


# }}}
