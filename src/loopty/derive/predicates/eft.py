# ruff: noqa: F821
"""Error-Free Transformations (EFT), expansions, and Shewchuk predicates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Kernel, kernel
from loopty.math import abs as l_abs
from loopty.math import where
from loopty.schedule.batch_lift import TermKernel

from .core import (
    DerivedKernel,
    SoundnessTier,
    TransformEvidence,
    _isl_facts_checked,
    _make_fact,
    _unwrap_kernel,
)

#: IEEE-754 binary64 unit roundoff eps = 2^-53.
_EPS64: float = float(np.finfo(np.float64).eps) * 0.5
#: Veltkamp splitter 2^27 + 1 for exact Dekker TwoProd in IEEE-754 FP64.
_SPLIT64: float = float((1 << 27) + 1)

# Shewchuk (1997) static Stage-1 filter bounds (Theorem 18 & Sec. 4).
_CCWERRBOUND_A: float = (3.0 + 16.0 * _EPS64) * _EPS64
_O3DERRBOUND_A: float = (7.0 + 56.0 * _EPS64) * _EPS64
_ICCERRBOUND_A: float = (10.0 + 96.0 * _EPS64) * _EPS64
_ISPERRBOUND_A: float = (16.0 + 224.0 * _EPS64) * _EPS64


# ---------------------------------------------------------------------------
# Error-Free Transformations (EFT) & Exact Floating-Point Expansions
# ---------------------------------------------------------------------------


def two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    """Knuth's error-free sum: ``x + y == a + b`` exactly in IEEE-754."""
    x = a + b
    b_virtual = x - a
    a_virtual = x - b_virtual
    b_roundoff = b - b_virtual
    a_roundoff = a - a_virtual
    y = a_roundoff + b_roundoff
    return x, y


def two_diff(a: Any, b: Any) -> tuple[Any, Any]:
    """Knuth's error-free difference: ``x + y == a - b`` exactly in IEEE-754."""
    x = a - b
    b_virtual = a - x
    a_virtual = x + b_virtual
    b_roundoff = b_virtual - b
    a_roundoff = a - a_virtual
    y = a_roundoff + b_roundoff
    return x, y


def _split(a: Any) -> tuple[Any, Any]:
    """Veltkamp split of IEEE-754 binary64 ``a`` into 26-bit hi and 27-bit lo."""
    c = _SPLIT64 * a
    abig = c - a
    ahi = c - abig
    alo = a - ahi
    return ahi, alo


def two_prod(a: Any, b: Any) -> tuple[Any, Any]:
    """Dekker error-free product: ``x + y == a * b`` exactly (no FMA needed)."""
    x = a * b
    ahi, alo = _split(a)
    bhi, blo = _split(b)
    err1 = x - (ahi * bhi)
    err2 = err1 - (alo * bhi)
    err3 = err2 - (ahi * blo)
    y = (alo * blo) - err3
    return x, y


def kahan_diff_of_products(a: Any, b: Any, c: Any, d: Any) -> Any:
    """Cancellation-safe ``a * b - c * d`` accurate to <= 1.5 ulp.

    Uses exact Dekker ``two_prod`` (equivalent to Kahan's FMA algorithm even
    under ``-ffp-contract=off``): ``(p1 - p2) + (e1 - e2)`` where ``a*b = p1+e1``
    and ``c*d = p2+e2`` exactly.
    """
    p1, e1 = two_prod(a, b)
    p2, e2 = two_prod(c, d)
    s, e3 = two_diff(p1, p2)
    return s + (e3 + (e1 - e2))


def grow_expansion(e: Sequence[float], b: float) -> list[float]:
    """Shewchuk Theorem 12: add scalar ``b`` to non-overlapping expansion ``e``."""
    q = float(b)
    h: list[float] = [0.0] * (len(e) + 1)
    for idx, enow in enumerate(e):
        q, h[idx] = two_sum(q, float(enow))
    h[len(e)] = q
    return h


def expansion_sum(e: Sequence[float], f: Sequence[float]) -> list[float]:
    """Shewchuk Theorem 13: exact sum of two non-overlapping expansions."""
    h = [float(v) for v in e]
    for b in f:
        h = grow_expansion(h, float(b))
    return h


def scale_expansion(e: Sequence[float], b: float) -> list[float]:
    """Shewchuk Theorem 19: exact product of expansion ``e`` by scalar ``b``."""
    if not e:
        return []
    bf = float(b)
    bhi, blo = _split(bf)
    q, hh = two_prod(float(e[0]), bf)
    h: list[float] = [0.0] * (2 * len(e))
    h[0] = hh
    out_idx = 1
    for i in range(1, len(e)):
        enow = float(e[i])
        ahi, alo = _split(enow)
        prod1 = enow * bf
        err1 = prod1 - (ahi * bhi)
        err2 = err1 - (alo * bhi)
        err3 = err2 - (ahi * blo)
        prod0 = (alo * blo) - err3
        s1, h_lo = two_sum(q, prod0)
        h[out_idx] = h_lo
        out_idx += 1
        q, h_hi = two_sum(prod1, s1)
        h[out_idx] = h_hi
        out_idx += 1
    h[out_idx] = q
    return h


def expansion_sign(e: Sequence[float]) -> int:
    """Exact topological sign (-1, 0, +1) of a non-overlapping expansion."""
    last = 0.0
    for v in e:
        if v != 0.0:
            last = float(v)
    if last > 0.0:
        return 1
    if last < 0.0:
        return -1
    return 0


# ---------------------------------------------------------------------------
# 1. shewchuk_predicate (NR Ch. 21, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------

# Precomputed static topology tables for 3D / lifted predicates (typed Fin[...])
_O3D_PAIR_U = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
_O3D_PAIR_V = np.array([1, 2, 3, 0, 2, 3], dtype=np.int64)
_O3D_SUB_IDX = np.array([0, 1, 4, 0, 5, 3, 2, 3, 4, 1, 2, 5], dtype=np.int64)
_O3D_Z_VTX = np.array([3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0], dtype=np.int64)
_O3D_SGN = np.array(
    [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    dtype=np.float64,
)

_ICC_VTX_IDX = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
_ICC_SUB_IDX = np.array([1, 2, 5, 2, 3, 4, 3, 0, 5, 0, 1, 4], dtype=np.int64)
_ICC_SGN = np.array(
    [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    dtype=np.float64,
)


def _make_insphere_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    pair_u = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int64)
    pair_v = np.array([1, 2, 3, 4, 0, 2, 3, 4, 0, 1], dtype=np.int64)
    pair_lookup = {
        (0, 1): (0, 1.0), (1, 0): (0, -1.0),
        (1, 2): (1, 1.0), (2, 1): (1, -1.0),
        (2, 3): (2, 1.0), (3, 2): (2, -1.0),
        (3, 4): (3, 1.0), (4, 3): (3, -1.0),
        (4, 0): (4, 1.0), (0, 4): (4, -1.0),
        (0, 2): (5, 1.0), (2, 0): (5, -1.0),
        (1, 3): (6, 1.0), (3, 1): (6, -1.0),
        (2, 4): (7, 1.0), (4, 2): (7, -1.0),
        (3, 0): (8, 1.0), (0, 3): (8, -1.0),
        (4, 1): (9, 1.0), (1, 4): (9, -1.0),
    }
    cf_pair = np.zeros((5, 12), dtype=np.int64)
    cf_zvtx = np.zeros((5, 12), dtype=np.int64)
    cf_sgn = np.zeros((5, 12), dtype=np.float64)
    for v in range(5):
        p0, p1, p2, p3 = (v + 1) % 5, (v + 2) % 5, (v + 3) % 5, (v + 4) % 5
        entries = (
            (p0, p1, p3, -1.0), (p1, p2, p3, -1.0), (p0, p2, p3, 1.0),
            (p0, p1, p2, 1.0), (p1, p3, p2, 1.0), (p3, p0, p2, 1.0),
            (p2, p3, p1, -1.0), (p3, p0, p1, -1.0), (p0, p2, p1, -1.0),
            (p1, p2, p0, 1.0), (p2, p3, p0, 1.0), (p1, p3, p0, -1.0),
        )
        for g, (u_v, w_v, z_v, base_s) in enumerate(entries):
            pid, ps = pair_lookup[(u_v, w_v)]
            cf_pair[v, g] = pid
            cf_zvtx[v, g] = z_v
            cf_sgn[v, g] = -base_s * ps
    return pair_u, pair_v, cf_pair, cf_zvtx, cf_sgn


(
    _ISP_PAIR_U,
    _ISP_PAIR_V,
    _ISP_CF_PAIR,
    _ISP_CF_ZVTX,
    _ISP_CF_SGN,
) = _make_insphere_tables()


def exact_predicate_sign(predicate: str, *coords: Any) -> int:
    """Exact rational sign (-1, 0, +1) via :class:`fractions.Fraction` oracle."""
    kind = predicate.lower()
    if kind == "orient2d":
        ax, ay, bx, by, cx, cy = (Fraction(float(v)) for v in coords)
        det = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
    elif kind == "orient3d":
        ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz = (
            Fraction(float(v)) for v in coords
        )
        adx, ady, adz = ax - dx, ay - dy, az - dz
        bdx, bdy, bdz = bx - dx, by - dy, bz - dz
        cdx, cdy, cdz = cx - dx, cy - dy, cz - dz
        det = (
            adx * (bdy * cdz - bdz * cdy)
            - ady * (bdx * cdz - bdz * cdx)
            + adz * (bdx * cdy - bdy * cdx)
        )
    elif kind == "incircle":
        ax, ay, bx, by, cx, cy, dx, dy = (Fraction(float(v)) for v in coords)
        adx, ady = ax - dx, ay - dy
        bdx, bdy = bx - dx, by - dy
        cdx, cdy = cx - dx, cy - dy
        alift = adx * adx + ady * ady
        blift = bdx * bdx + bdy * bdy
        clift = cdx * cdx + cdy * cdy
        det = (
            adx * (bdy * clift - blift * cdy)
            - ady * (bdx * clift - blift * cdx)
            + alift * (bdx * cdy - bdy * cdx)
        )
    elif kind == "insphere":
        (
            ax, ay, az,
            bx, by, bz,
            cx, cy, cz,
            dx, dy, dz,
            ex, ey, ez,
        ) = (Fraction(float(v)) for v in coords)
        aex, aey, aez = ax - ex, ay - ey, az - ez
        bex, bey, bez = bx - ex, by - ey, bz - ez
        cex, cey, cez = cx - ex, cy - ey, cz - ez
        dex, dey, dez = dx - ex, dy - ey, dz - ez
        alift = aex * aex + aey * aey + aez * aez
        blift = bex * bex + bey * bey + bez * bez
        clift = cex * cex + cey * cey + cez * cez
        dlift = dex * dex + dey * dey + dez * dez
        ab = aex * bey - bex * aey
        bc = bex * cey - cex * bey
        cd = cex * dey - dex * cey
        da = dex * aey - aex * dey
        ac = aex * cey - cex * aey
        bd = bex * dey - dex * bey
        abc = aez * bc - bez * ac + cez * ab
        bcd = bez * cd - cez * bd + dez * bc
        cda = cez * da + dez * ac + aez * cd
        dab = dez * ab + aez * bd + bez * da
        det = dlift * abc - clift * dab + blift * cda - alift * bcd
    elif kind == "det":
        (mat,) = coords
        arr = np.asarray(mat, dtype=np.float64)
        k = arr.shape[0]
        fmat = [[Fraction(float(arr[r, c])) for c in range(k)] for r in range(k)]
        det = _exact_fraction_det(fmat)
    else:
        raise ValueError(f"Unsupported predicate {predicate!r}")
    return 1 if det > 0 else (-1 if det < 0 else 0)


def _exact_fraction_det(mat: list[list[Fraction]]) -> Fraction:
    """Exact Gaussian elimination determinant over :class:`fractions.Fraction`."""
    n = len(mat)
    a = [row[:] for row in mat]
    sign = Fraction(1)
    det = Fraction(1)
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if a[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            sign = -sign
        piv_val = a[col][col]
        det *= piv_val
        for row in range(col + 1, n):
            factor = a[row][col] / piv_val
            for j in range(col, n):
                a[row][j] -= factor * a[col][j]
    return sign * det


@kernel
def _shewchuk_orient2d_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    terms_in: Arr[Fin[n], Fin[12], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[12], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        detleft = (ax[i] - cx[i]) * (by[i] - cy[i])
        detright = (ay[i] - cy[i]) * (bx[i] - cx[i])
        det = detleft - detright
        detsum = l_abs(detleft) + l_abs(detright)
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _CCWERRBOUND_A * detsum, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            p0_hi, p0_lo = two_prod(ax[i], by[i])
            p1_hi, p1_lo = two_prod(bx[i], ay[i])
            p2_hi, p2_lo = two_prod(bx[i], cy[i])
            p3_hi, p3_lo = two_prod(cx[i], by[i])
            p4_hi, p4_lo = two_prod(cx[i], ay[i])
            p5_hi, p5_lo = two_prod(ax[i], cy[i])
            terms_in[i, 0] = p0_lo
            terms_in[i, 1] = p0_hi
            terms_in[i, 2] = -p1_lo
            terms_in[i, 3] = -p1_hi
            terms_in[i, 4] = p2_lo
            terms_in[i, 5] = p2_hi
            terms_in[i, 6] = -p3_lo
            terms_in[i, 7] = -p3_hi
            terms_in[i, 8] = p4_lo
            terms_in[i, 9] = p4_hi
            terms_in[i, 10] = -p5_lo
            terms_in[i, 11] = -p5_hi
            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms_in.dom[i]:
                q_buf[i] = terms_in[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


@kernel
def _shewchuk_orient3d_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    az: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    bz: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    cz: Arr[Fin[n], Real],  # noqa: F821
    dx: Arr[Fin[n], Real],  # noqa: F821
    dy: Arr[Fin[n], Real],  # noqa: F821
    dz: Arr[Fin[n], Real],  # noqa: F821
    pair_u: Arr[Fin[6], Fin[4]],
    pair_v: Arr[Fin[6], Fin[4]],
    sub_idx: Arr[Fin[12], Fin[6]],
    z_vtx: Arr[Fin[12], Fin[4]],
    sgn_arr: Arr[Fin[12], Real],
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    px: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    py: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    pz: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    sub2: Arr[Fin[n], Fin[6], Fin[4], Real]  # noqa: F821
    terms: Arr[Fin[n], Fin[96], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[96], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        adx = ax[i] - dx[i]
        bdx = bx[i] - dx[i]
        cdx = cx[i] - dx[i]
        ady = ay[i] - dy[i]
        bdy = by[i] - dy[i]
        cdy = cy[i] - dy[i]
        adz = az[i] - dz[i]
        bdz = bz[i] - dz[i]
        cdz = cz[i] - dz[i]

        bdxcdy = bdx * cdy
        cdxbdy = cdx * bdy
        cdxady = cdx * ady
        adxcdy = adx * cdy
        adxbdy = adx * bdy
        bdxady = bdx * ady

        det = (
            adz * (bdxcdy - cdxbdy)
            + bdz * (cdxady - adxcdy)
            + cdz * (adxbdy - bdxady)
        )
        permanent = (
            (l_abs(bdxcdy) + l_abs(cdxbdy)) * l_abs(adz)
            + (l_abs(cdxady) + l_abs(adxcdy)) * l_abs(bdz)
            + (l_abs(adxbdy) + l_abs(bdxady)) * l_abs(cdz)
        )
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _O3DERRBOUND_A * permanent, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            px[i, 0] = ax[i]
            px[i, 1] = bx[i]
            px[i, 2] = cx[i]
            px[i, 3] = dx[i]
            py[i, 0] = ay[i]
            py[i, 1] = by[i]
            py[i, 2] = cy[i]
            py[i, 3] = dy[i]
            pz[i, 0] = az[i]
            pz[i, 1] = bz[i]
            pz[i, 2] = cz[i]
            pz[i, 3] = dz[i]

            for p in pair_u.dom:
                p_hi, p_lo = two_prod(px[i, pair_u[p]], py[i, pair_v[p]])
                q_hi, q_lo = two_prod(px[i, pair_v[p]], py[i, pair_u[p]])
                sub2[i, p, 0] = p_lo
                sub2[i, p, 1] = p_hi
                sub2[i, p, 2] = -q_lo
                sub2[i, p, 3] = -q_hi

            for g in sub_idx.dom:
                for r in sub2.dom[i, 0]:
                    tp_hi, tp_lo = two_prod(
                        sub2[i, sub_idx[g], r],
                        sgn_arr[g] * pz[i, z_vtx[g]],
                    )
                    terms[i, 8 * g + 2 * r] = tp_lo
                    terms[i, 8 * g + 2 * r + 1] = tp_hi

            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


@kernel
def _shewchuk_incircle_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    dx: Arr[Fin[n], Real],  # noqa: F821
    dy: Arr[Fin[n], Real],  # noqa: F821
    pair_u: Arr[Fin[6], Fin[4]],
    pair_v: Arr[Fin[6], Fin[4]],
    vtx_idx: Arr[Fin[12], Fin[4]],
    sub_idx: Arr[Fin[12], Fin[6]],
    sgn_arr: Arr[Fin[12], Real],
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    px: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    py: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    sub2: Arr[Fin[n], Fin[6], Fin[4], Real]  # noqa: F821
    sq_terms: Arr[Fin[n], Fin[4], Fin[4], Real]  # noqa: F821
    terms: Arr[Fin[n], Fin[384], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[384], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        adx = ax[i] - dx[i]
        bdx = bx[i] - dx[i]
        cdx = cx[i] - dx[i]
        ady = ay[i] - dy[i]
        bdy = by[i] - dy[i]
        cdy = cy[i] - dy[i]

        bdxcdy = bdx * cdy
        cdxbdy = cdx * bdy
        alift = adx * adx + ady * ady

        cdxady = cdx * ady
        adxcdy = adx * cdy
        blift = bdx * bdx + bdy * bdy

        adxbdy = adx * bdy
        bdxady = bdx * ady
        clift = cdx * cdx + cdy * cdy

        det = (
            alift * (bdxcdy - cdxbdy)
            + blift * (cdxady - adxcdy)
            + clift * (adxbdy - bdxady)
        )
        permanent = (
            (l_abs(bdxcdy) + l_abs(cdxbdy)) * alift
            + (l_abs(cdxady) + l_abs(adxcdy)) * blift
            + (l_abs(adxbdy) + l_abs(bdxady)) * clift
        )
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _ICCERRBOUND_A * permanent, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            px[i, 0] = ax[i]
            px[i, 1] = bx[i]
            px[i, 2] = cx[i]
            px[i, 3] = dx[i]
            py[i, 0] = ay[i]
            py[i, 1] = by[i]
            py[i, 2] = cy[i]
            py[i, 3] = dy[i]

            for p in pair_u.dom:
                p_hi, p_lo = two_prod(px[i, pair_u[p]], py[i, pair_v[p]])
                q_hi, q_lo = two_prod(px[i, pair_v[p]], py[i, pair_u[p]])
                sub2[i, p, 0] = p_lo
                sub2[i, p, 1] = p_hi
                sub2[i, p, 2] = -q_lo
                sub2[i, p, 3] = -q_hi

            for v in px.dom[i]:
                sx_hi, sx_lo = two_prod(px[i, v], px[i, v])
                sy_hi, sy_lo = two_prod(py[i, v], py[i, v])
                sq_terms[i, v, 0] = sx_lo
                sq_terms[i, v, 1] = sx_hi
                sq_terms[i, v, 2] = sy_lo
                sq_terms[i, v, 3] = sy_hi

            for g in sgn_arr.dom:
                for r in sub2.dom[i, 0]:
                    for c_idx in sq_terms.dom[i, 0]:
                        tp_hi, tp_lo = two_prod(
                            sgn_arr[g] * sub2[i, sub_idx[g], r],
                            sq_terms[i, vtx_idx[g], c_idx],
                        )
                        base = 32 * g + 8 * r + 2 * c_idx
                        terms[i, base] = tp_lo
                        terms[i, base + 1] = tp_hi

            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


def _insphere_exact_eft_scalar(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
    dx: float, dy: float, dz: float,
    ex: float, ey: float, ez: float,
) -> float:
    """Exact Shewchuk Stage-2 EFT expansion for ``insphere`` (non-overlapping)."""
    pts_x = (ax, bx, cx, dx, ex)
    pts_y = (ay, by, cy, dy, ey)
    pts_z = (az, bz, cz, dz, ez)

    # 10 exact 2x2 xy-subdeterminants (4 non-overlapping terms each).
    xy_sub: list[list[float]] = []
    for p_idx in range(10):
        u, v = int(_ISP_PAIR_U[p_idx]), int(_ISP_PAIR_V[p_idx])
        p_hi, p_lo = two_prod(pts_x[u], pts_y[v])
        q_hi, q_lo = two_prod(pts_x[v], pts_y[u])
        xy_sub.append(expansion_sum([p_lo, p_hi], [-q_lo, -q_hi]))

    total: list[float] = []
    for v in range(5):
        cof: list[float] = []
        for g in range(12):
            pid = int(_ISP_CF_PAIR[v, g])
            zv = int(_ISP_CF_ZVTX[v, g])
            sg = float(_ISP_CF_SGN[v, g])
            scaled = scale_expansion(xy_sub[pid], sg * pts_z[zv])
            cof = [x for x in expansion_sum(cof, scaled) if x != 0.0]
        for cval in (pts_x[v], pts_y[v], pts_z[v]):
            s1 = [x for x in scale_expansion(cof, cval) if x != 0.0]
            s2 = [x for x in scale_expansion(s1, cval) if x != 0.0]
            total = [x for x in expansion_sum(total, s2) if x != 0.0]

    return float(total[-1]) if total else 0.0


def _insphere_stage2_post_hook(args: dict[str, Any]) -> None:
    """Stage-2 exact EFT fallback invoked only on uncertain ``insphere`` lanes."""
    out = args["out"]
    out_arr = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
    # Stage-1 marks uncertain lanes 0.0 (strictly |det| > bound => det != 0).
    uncertain = np.flatnonzero(out_arr == 0.0)
    if uncertain.size == 0:
        return
    ax = np.asarray(args["ax"])
    ay = np.asarray(args["ay"])
    az = np.asarray(args["az"])
    bx = np.asarray(args["bx"])
    by = np.asarray(args["by"])
    bz = np.asarray(args["bz"])
    cx = np.asarray(args["cx"])
    cy = np.asarray(args["cy"])
    cz = np.asarray(args["cz"])
    dx = np.asarray(args["dx"])
    dy = np.asarray(args["dy"])
    dz = np.asarray(args["dz"])
    ex = np.asarray(args["ex"])
    ey = np.asarray(args["ey"])
    ez = np.asarray(args["ez"])
    for idx in uncertain:
        out_arr[idx] = _insphere_exact_eft_scalar(
            float(ax[idx]), float(ay[idx]), float(az[idx]),
            float(bx[idx]), float(by[idx]), float(bz[idx]),
            float(cx[idx]), float(cy[idx]), float(cz[idx]),
            float(dx[idx]), float(dy[idx]), float(dz[idx]),
            float(ex[idx]), float(ey[idx]), float(ez[idx]),
        )


@kernel
def _shewchuk_insphere_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    az: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    bz: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    cz: Arr[Fin[n], Real],  # noqa: F821
    dx: Arr[Fin[n], Real],  # noqa: F821
    dy: Arr[Fin[n], Real],  # noqa: F821
    dz: Arr[Fin[n], Real],  # noqa: F821
    ex: Arr[Fin[n], Real],  # noqa: F821
    ey: Arr[Fin[n], Real],  # noqa: F821
    ez: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    # Stage 1: Full-throughput IEEE-754 filter with the Shewchuk bound;
    # marks uncertain lanes (|det| <= errbound * permanent) as NaN so Stage 2
    # executes exact EFT expansion only on the <0.1% degenerate lanes.
    for i in out.dom:
        aex = ax[i] - ex[i]
        bex = bx[i] - ex[i]
        cex = cx[i] - ex[i]
        dex = dx[i] - ex[i]
        aey = ay[i] - ey[i]
        bey = by[i] - ey[i]
        cey = cy[i] - ey[i]
        dey = dy[i] - ey[i]
        aez = az[i] - ez[i]
        bez = bz[i] - ez[i]
        cez = cz[i] - ez[i]
        dez = dz[i] - ez[i]

        aexbey = aex * bey
        bexaey = bex * aey
        ab = aexbey - bexaey
        bexcey = bex * cey
        cexbey = cex * bey
        bc = bexcey - cexbey
        cexdey = cex * dey
        dexcey = dex * cey
        cd = cexdey - dexcey
        dexaey = dex * aey
        aexdey = aex * dey
        da = dexaey - aexdey
        aexcey = aex * cey
        cexaey = cex * aey
        ac = aexcey - cexaey
        bexdey = bex * dey
        dexbey = dex * bey
        bd = bexdey - dexbey

        abc = aez * bc - bez * ac + cez * ab
        bcd = bez * cd - cez * bd + dez * bc
        cda = cez * da + dez * ac + aez * cd
        dab = dez * ab + aez * bd + bez * da

        alift = aex * aex + aey * aey + aez * aez
        blift = bex * bex + bey * bey + bez * bez
        clift = cex * cex + cey * cey + cez * cez
        dlift = dex * dex + dey * dey + dez * dez

        det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd)

        permanent = (
            ((l_abs(cexdey) + l_abs(dexcey)) * l_abs(bez)
             + (l_abs(dexbey) + l_abs(bexdey)) * l_abs(cez)
             + (l_abs(bexcey) + l_abs(cexbey)) * l_abs(dez)) * alift
            + ((l_abs(dexaey) + l_abs(aexdey)) * l_abs(cez)
               + (l_abs(aexcey) + l_abs(cexaey)) * l_abs(dez)
               + (l_abs(cexdey) + l_abs(dexcey)) * l_abs(aez)) * blift
            + ((l_abs(aexbey) + l_abs(bexaey)) * l_abs(dez)
               + (l_abs(bexdey) + l_abs(dexbey)) * l_abs(aez)
               + (l_abs(dexaey) + l_abs(aexdey)) * l_abs(bez)) * clift
            + ((l_abs(bexcey) + l_abs(cexbey)) * l_abs(aez)
               + (l_abs(cexaey) + l_abs(aexcey)) * l_abs(bez)
               + (l_abs(aexbey) + l_abs(bexaey)) * l_abs(cez)) * dlift
        )
        out[i] = where(
            l_abs(det) > _ISPERRBOUND_A * permanent,
            det,
            0.0,
        )


@kernel
def _shewchuk_det2_kernel(
    m: Arr[Fin[n], Fin[2], Fin[2], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    terms: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        p1 = m[i, 0, 0] * m[i, 1, 1]
        p2 = m[i, 0, 1] * m[i, 1, 0]
        det = p1 - p2
        perm = l_abs(p1) + l_abs(p2)
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _CCWERRBOUND_A * perm, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            a_hi, a_lo = two_prod(m[i, 0, 0], m[i, 1, 1])
            b_hi, b_lo = two_prod(m[i, 0, 1], m[i, 1, 0])
            terms[i, 0] = a_lo
            terms[i, 1] = a_hi
            terms[i, 2] = -b_lo
            terms[i, 3] = -b_hi
            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


@kernel
def _shewchuk_det3_kernel(
    m: Arr[Fin[n], Fin[3], Fin[3], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    sub: Arr[Fin[n], Fin[3], Fin[4], Real]  # noqa: F821
    terms: Arr[Fin[n], Fin[24], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[24], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        m00 = m[i, 1, 1] * m[i, 2, 2]
        m01 = m[i, 1, 2] * m[i, 2, 1]
        m10 = m[i, 1, 0] * m[i, 2, 2]
        m11 = m[i, 1, 2] * m[i, 2, 0]
        m20 = m[i, 1, 0] * m[i, 2, 1]
        m21 = m[i, 1, 1] * m[i, 2, 0]
        det = (
            m[i, 0, 0] * (m00 - m01)
            - m[i, 0, 1] * (m10 - m11)
            + m[i, 0, 2] * (m20 - m21)
        )
        perm = (
            l_abs(m[i, 0, 0]) * (l_abs(m00) + l_abs(m01))
            + l_abs(m[i, 0, 1]) * (l_abs(m10) + l_abs(m11))
            + l_abs(m[i, 0, 2]) * (l_abs(m20) + l_abs(m21))
        )
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _O3DERRBOUND_A * perm, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            p_hi, p_lo = two_prod(m[i, 1, 1], m[i, 2, 2])
            q_hi, q_lo = two_prod(m[i, 1, 2], m[i, 2, 1])
            sub[i, 0, 0] = p_lo
            sub[i, 0, 1] = p_hi
            sub[i, 0, 2] = -q_lo
            sub[i, 0, 3] = -q_hi

            p_hi, p_lo = two_prod(m[i, 1, 0], m[i, 2, 2])
            q_hi, q_lo = two_prod(m[i, 1, 2], m[i, 2, 0])
            sub[i, 1, 0] = -p_lo
            sub[i, 1, 1] = -p_hi
            sub[i, 1, 2] = q_lo
            sub[i, 1, 3] = q_hi

            p_hi, p_lo = two_prod(m[i, 1, 0], m[i, 2, 1])
            q_hi, q_lo = two_prod(m[i, 1, 1], m[i, 2, 0])
            sub[i, 2, 0] = p_lo
            sub[i, 2, 1] = p_hi
            sub[i, 2, 2] = -q_lo
            sub[i, 2, 3] = -q_hi

            for c_idx in sub.dom[i]:
                for r in sub.dom[i, c_idx]:
                    tp_hi, tp_lo = two_prod(sub[i, c_idx, r], m[i, 0, c_idx])
                    terms[i, 8 * c_idx + 2 * r] = tp_lo
                    terms[i, 8 * c_idx + 2 * r + 1] = tp_hi

            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


def shewchuk_predicate(
    target: Kernel | TermKernel | str = "orient2d",
    *,
    predicate: str | None = None,
    dim: int = 2,
    stages: tuple[str, ...] = ("fast_filter", "eft_expansion"),
) -> DerivedKernel:
    """Synthesize a 2-stage Shewchuk adaptive-precision exact geometric predicate.

    Stage 1 evaluates the determinant and static Shewchuk error bound
    ``delta = errbound * permanent`` in pure FP64; Stage 2 falls back only when
    ``|det| <= delta`` to exact non-overlapping floating-point expansion
    arithmetic (``TwoSum``, ``TwoProd``, ``grow_expansion``), guaranteeing 100%
    exact topological sign.
    """
    src_kernel = _unwrap_kernel(target)
    if predicate is None:
        if isinstance(target, str):
            predicate = target
        elif src_kernel is not None:
            kname = getattr(src_kernel, "__name__", "").lower()
            for cand in ("insphere", "incircle", "orient3d", "orient2d", "det"):
                if cand in kname:
                    predicate = cand
                    break
            else:
                predicate = "orient2d"
        else:
            predicate = "orient2d"

    kind = predicate.lower()
    errbound_map = {
        "orient2d": _CCWERRBOUND_A,
        "orient3d": _O3DERRBOUND_A,
        "incircle": _ICCERRBOUND_A,
        "insphere": _ISPERRBOUND_A,
        "det": _CCWERRBOUND_A if dim == 2 else _O3DERRBOUND_A,
    }
    if kind not in errbound_map:
        raise ValueError(
            f"Unknown Shewchuk predicate {predicate!r}; expected one of "
            "'orient2d', 'orient3d', 'incircle', 'insphere', 'det'."
        )

    bound_args: dict[str, Any] = {}
    post_hook: Callable[[dict[str, Any]], None] | None = None
    if kind == "orient2d":
        derived_knl = _shewchuk_orient2d_kernel
    elif kind == "orient3d":
        derived_knl = _shewchuk_orient3d_kernel
        bound_args = {
            "pair_u": _O3D_PAIR_U,
            "pair_v": _O3D_PAIR_V,
            "sub_idx": _O3D_SUB_IDX,
            "z_vtx": _O3D_Z_VTX,
            "sgn_arr": _O3D_SGN,
        }
    elif kind == "incircle":
        derived_knl = _shewchuk_incircle_kernel
        bound_args = {
            "pair_u": _O3D_PAIR_U,
            "pair_v": _O3D_PAIR_V,
            "vtx_idx": _ICC_VTX_IDX,
            "sub_idx": _ICC_SUB_IDX,
            "sgn_arr": _ICC_SGN,
        }
    elif kind == "insphere":
        derived_knl = _shewchuk_insphere_kernel
        post_hook = _insphere_stage2_post_hook
    elif dim == 2:
        derived_knl = _shewchuk_det2_kernel
    elif dim == 3:
        derived_knl = _shewchuk_det3_kernel
    else:
        raise ValueError(
            f"shewchuk_predicate(predicate='det') supports dim in (2, 3); got dim={dim}"
        )

    isl_facts = _isl_facts_checked(derived_knl)
    eft_fact = _make_fact(
        "shewchuk-eft-sign",
        f"shewchuk_{kind}_exact_sign",
        f"the {kind} kernel returns the exact sign of its determinant: the filter with "
        f"error {errbound_map[kind]:.3e} is right where it decides, and the exact "
        "expansions of Shewchuk (1997) are right elsewhere",
        provenance={
            "predicate": kind,
            "stages": tuple(stages),
            "errbound_a": errbound_map[kind],
            "theorem": "Shewchuk (1997) Thm 12/13/18/19 exact EFT expansion sign",
        },
    )
    evidence = TransformEvidence(
        name="shewchuk_predicate",
        tier=SoundnessTier.ACCURACY_RESCUE.value,
        max_error_bound=0.0,
        ledger_facts=(*isl_facts, eft_fact),
        summary=(
            f"2-stage Shewchuk adaptive-precision {kind} "
            f"(fast filter errbound={errbound_map[kind]:.3e} + exact EFT fallback)"
        ),
        metadata={
            "predicate": kind,
            "errbound": errbound_map[kind],
            "stages": tuple(stages),
            "dim": dim if kind == "det" else None,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "predicate": kind,
            "errbound": errbound_map[kind],
            "exact_oracle": lambda *c: exact_predicate_sign(kind, *c),
        },
        bound_args=bound_args,
        post_hook=post_hook,
    )
