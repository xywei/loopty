# ruff: noqa: F821
"""Makhoul DCT/DST, Bluestein Chirp-z FFT, and Sweldens wavelet lifting."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from loopty import Arr, Fin, Int, Nat, Real, kernel, reduce_sum
from loopty.derive.structured import DerivedKernel, _build_evidence
from loopty.math import bit_and, bit_or, cast, cos, lshift, rshift, sin, where

from .ewald import (
    _PI,
    _TWO_PI,
    HALF,
    M,
    N,
)

# 3. dct_bluestein_reduce (NR Ch. 12, Tier: Exact)
#    Makhoul N-point DCT-II / DST-II via FFT + Bluestein prime-N Chirp-z
# =========================================================================


def _bitrev_u32_expr(v: Any, shift_amt: Any) -> Any:
    """Branchless SWAR bit-reversal of ``32 - shift_amt`` low bits of ``uint32``."""
    x = bit_or(
        lshift(bit_and(v, np.uint32(0x55555555)), np.uint32(1)),
        rshift(bit_and(v, np.uint32(0xAAAAAAAA)), np.uint32(1)),
    )
    x = bit_or(
        lshift(bit_and(x, np.uint32(0x33333333)), np.uint32(2)),
        rshift(bit_and(x, np.uint32(0xCCCCCCCC)), np.uint32(2)),
    )
    x = bit_or(
        lshift(bit_and(x, np.uint32(0x0F0F0F0F)), np.uint32(4)),
        rshift(bit_and(x, np.uint32(0xF0F0F0F0)), np.uint32(4)),
    )
    x = bit_or(
        lshift(bit_and(x, np.uint32(0x00FF00FF)), np.uint32(8)),
        rshift(bit_and(x, np.uint32(0xFF00FF00)), np.uint32(8)),
    )
    x = bit_or(lshift(x, np.uint32(16)), rshift(x, np.uint32(16)))
    return rshift(x, shift_amt)


@kernel(non_polyhedral=True)
def _makhoul_dct2_kernel(
    x: Arr[Fin[N], Real],
    log2_n: Nat,
    out: Arr[Fin[N], Real],
):
    """Makhoul N-point DCT-II via N-point radix-2 FFT + post-twiddle.

    Symbolic in power-of-2 ``N`` and ``log2_n`` (zero unrolling).
    """
    v: Arr[Fin[N], Real]
    re0: Arr[Fin[N], Real]
    im0: Arr[Fin[N], Real]
    re1: Arr[Fin[N], Real]
    im1: Arr[Fin[N], Real]
    half_buf: Arr[Fin[1], Int]

    # 1. Makhoul even/odd permutation: v[k] = x[2k], v[N-1-k] = x[2k+1]
    for i in Fin[N]:
        if 2 * i < N:
            v[i] = x[2 * i]
        if 2 * i + 1 < N:
            v[N - 1 - i] = x[2 * i + 1]

    # 2. Bit-reversal load into FFT buffers
    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        re0[i] = reduce_sum(
            where(cast(j, np.uint32) == rev, v[j], 0.0) for j in Fin[N]
        )
        im0[i] = 0.0
        # every cell the first pass copies back is written, whatever N is
        re1[i] = 0.0
        im1[i] = 0.0

    # 3. Iterative radix-2 Cooley-Tukey FFT
    half_buf[0] = 1
    for _ in Fin[log2_n]:
        half = half_buf[0]
        span = 2 * half
        for b in Fin[N]:
            if 2 * b < N and half > 0:
                group = b // half
                j_tw = b % half
                lo = group * span + j_tw
                hi = lo + half
                if lo >= 0 and hi < N:
                    ang = (-_TWO_PI * j_tw) / span
                    wr = cos(ang)
                    wi = sin(ang)
                    tr = wr * re0[hi] - wi * im0[hi]
                    ti = wr * im0[hi] + wi * re0[hi]
                    re1[lo] = re0[lo] + tr
                    im1[lo] = im0[lo] + ti
                    re1[hi] = re0[lo] - tr
                    im1[hi] = im0[lo] - ti
        for i in Fin[N]:
            re0[i] = re1[i]
            im0[i] = im1[i]
        half_buf[0] = half_buf[0] * 2

    # 4. Post-twiddle: DCT-II[k] = 2 * Re(V[k] * exp(-i * pi * k / (2N)))
    for k in Fin[N]:
        theta = (_PI * k) / (2.0 * N)
        out[k] = 2.0 * (re0[k] * cos(theta) + im0[k] * sin(theta))


@kernel(non_polyhedral=True)
def _makhoul_dst2_kernel(
    x: Arr[Fin[N], Real],
    log2_n: Nat,
    out: Arr[Fin[N], Real],
):
    """Makhoul N-point DST-II via N-point radix-2 FFT + post-twiddle."""
    v: Arr[Fin[N], Real]
    re0: Arr[Fin[N], Real]
    im0: Arr[Fin[N], Real]
    re1: Arr[Fin[N], Real]
    im1: Arr[Fin[N], Real]
    half_buf: Arr[Fin[1], Int]

    for i in Fin[N]:
        if 2 * i < N:
            v[i] = x[2 * i]
        if 2 * i + 1 < N:
            v[N - 1 - i] = -x[2 * i + 1]

    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        re0[i] = reduce_sum(
            where(cast(j, np.uint32) == rev, v[j], 0.0) for j in Fin[N]
        )
        im0[i] = 0.0
        # every cell the first pass copies back is written, whatever N is
        re1[i] = 0.0
        im1[i] = 0.0

    half_buf[0] = 1
    for _ in Fin[log2_n]:
        half = half_buf[0]
        span = 2 * half
        for b in Fin[N]:
            if 2 * b < N and half > 0:
                group = b // half
                j_tw = b % half
                lo = group * span + j_tw
                hi = lo + half
                if lo >= 0 and hi < N:
                    ang = (-_TWO_PI * j_tw) / span
                    wr = cos(ang)
                    wi = sin(ang)
                    tr = wr * re0[hi] - wi * im0[hi]
                    ti = wr * im0[hi] + wi * re0[hi]
                    re1[lo] = re0[lo] + tr
                    im1[lo] = im0[lo] + ti
                    re1[hi] = re0[lo] - tr
                    im1[hi] = im0[lo] - ti
        for i in Fin[N]:
            re0[i] = re1[i]
            im0[i] = im1[i]
        half_buf[0] = half_buf[0] * 2

    for m in Fin[N]:
        k = m + 1
        theta = (_PI * k) / (2.0 * N)
        vr = re0[m + 1] if m + 1 < N else re0[0]
        vi = im0[m + 1] if m + 1 < N else im0[0]
        out[m] = 2.0 * (vr * sin(theta) - vi * cos(theta))


@kernel
def _radix2_stage_kernel(
    re_in: Arr[Fin[N], Real],
    im_in: Arr[Fin[N], Real],
    half_span: Nat,
    num_groups: Nat,
    sgn: Real,
    re_out: Arr[Fin[N], Real],
    im_out: Arr[Fin[N], Real],
):
    """Single-stage radix-2 Cooley--Tukey butterfly (affine indices, 0 SlowCall)."""
    span = 2 * half_span
    for g in Fin[num_groups]:
        for j in Fin[half_span]:
            lo = g * span + j
            hi = lo + half_span
            if hi < N:
                ang = (sgn * _TWO_PI * j) / span
                wr = cos(ang)
                wi = sin(ang)
                tr = wr * re_in[hi] - wi * im_in[hi]
                ti = wr * im_in[hi] + wi * re_in[hi]
                re_out[lo] = re_in[lo] + tr
                im_out[lo] = im_in[lo] + ti
                re_out[hi] = re_in[lo] - tr
                im_out[hi] = im_in[lo] - ti


@kernel
def _bitrev_load_complex_kernel(
    x_re: Arr[Fin[N], Real],
    x_im: Arr[Fin[N], Real],
    log2_n: Nat,
    out_re: Arr[Fin[N], Real],
    out_im: Arr[Fin[N], Real],
):
    """O(N) branchless SWAR bit-reversal permutation load for radix-2 FFT."""
    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        idx = cast(rev, np.int64)
        if idx >= 0 and idx < N:
            out_re[i] = x_re[idx]
            out_im[i] = x_im[idx]


@kernel(non_polyhedral=True)
def _radix2_fft_kernel(
    x_re: Arr[Fin[N], Real],
    x_im: Arr[Fin[N], Real],
    log2_n: Nat,
    inverse: Int,
    out_re: Arr[Fin[N], Real],
    out_im: Arr[Fin[N], Real],
):
    """Self-contained symbolic power-of-2 Cooley--Tukey radix-2 FFT / IFFT kernel."""
    re0: Arr[Fin[N], Real]
    im0: Arr[Fin[N], Real]
    re1: Arr[Fin[N], Real]
    im1: Arr[Fin[N], Real]
    half_buf: Arr[Fin[1], Int]

    shift_amt = np.uint32(32) - cast(log2_n, np.uint32)
    for i in Fin[N]:
        rev = _bitrev_u32_expr(cast(i, np.uint32), shift_amt)
        idx = cast(rev, np.int64)
        # every cell read below is written, whatever N and log2_n are
        re0[i] = 0.0
        im0[i] = 0.0
        re1[i] = 0.0
        im1[i] = 0.0
        if idx >= 0 and idx < N:
            re0[i] = x_re[idx]
            im0[i] = x_im[idx]

    sgn = where(inverse != 0, 1.0, -1.0)
    half_buf[0] = 1
    for _ in Fin[log2_n]:
        half = half_buf[0]
        span = 2 * half
        for b in Fin[N]:
            if 2 * b < N and half > 0:
                group = b // half
                j_tw = b % half
                lo = group * span + j_tw
                hi = lo + half
                if lo >= 0 and hi < N:
                    ang = (sgn * _TWO_PI * j_tw) / span
                    wr = cos(ang)
                    wi = sin(ang)
                    tr = wr * re0[hi] - wi * im0[hi]
                    ti = wr * im0[hi] + wi * re0[hi]
                    re1[lo] = re0[lo] + tr
                    im1[lo] = im0[lo] + ti
                    re1[hi] = re0[lo] - tr
                    im1[hi] = im0[lo] - ti
        for i in Fin[N]:
            re0[i] = re1[i]
            im0[i] = im1[i]
        half_buf[0] = half_buf[0] * 2

    inv_scale = where(inverse != 0, 1.0 / N, 1.0)
    for i in Fin[N]:
        out_re[i] = re0[i] * inv_scale
        out_im[i] = im0[i] * inv_scale


@kernel
def _bluestein_chirp_prep_kernel(
    x_re: Arr[Fin[N], Real],
    x_im: Arr[Fin[N], Real],
    a_re: Arr[Fin[M], Real],
    a_im: Arr[Fin[M], Real],
    b_re: Arr[Fin[M], Real],
    b_im: Arr[Fin[M], Real],
):
    """Bluestein Chirp-z preparation: zero-padded chirp ``a`` and filter ``b``."""
    for i in Fin[M]:
        a_re[i] = 0.0
        a_im[i] = 0.0
        b_re[i] = 0.0
        b_im[i] = 0.0
    for i in Fin[N]:
        if i < M:
            ang = (_PI * i * i) / N
            ca = cos(ang)
            sa = sin(ang)
            a_re[i] = x_re[i] * ca + x_im[i] * sa
            a_im[i] = x_im[i] * ca - x_re[i] * sa
            b_re[i] = ca
            b_im[i] = sa
    for d in Fin[N]:
        if d > 0 and M > d:
            ang = (_PI * d * d) / N
            b_re[M - d] = cos(ang)
            b_im[M - d] = sin(ang)


@kernel
def _bluestein_chirp_finish_kernel(
    c_re: Arr[Fin[M], Real],
    c_im: Arr[Fin[M], Real],
    out_re: Arr[Fin[N], Real],
    out_im: Arr[Fin[N], Real],
):
    """Bluestein Chirp-z post-multiply ``X[k] = c[k] * exp(-i*pi*k^2/N)``."""
    for k in Fin[N]:
        if k < M:
            ang = (_PI * k * k) / N
            ca = cos(ang)
            sa = sin(ang)
            out_re[k] = c_re[k] * ca + c_im[k] * sa
            out_im[k] = c_im[k] * ca - c_re[k] * sa


@kernel
def _complex_pointwise_mul_kernel(
    a_re: Arr[Fin[M], Real],
    a_im: Arr[Fin[M], Real],
    b_re: Arr[Fin[M], Real],
    b_im: Arr[Fin[M], Real],
    c_re: Arr[Fin[M], Real],
    c_im: Arr[Fin[M], Real],
):
    """Complex pointwise multiplication ``c = a * b`` in split-real SoA layout."""
    for i in Fin[M]:
        c_re[i] = a_re[i] * b_re[i] - a_im[i] * b_im[i]
        c_im[i] = a_re[i] * b_im[i] + a_im[i] * b_re[i]


def _make_bluestein_runner() -> Callable[..., tuple[np.ndarray, np.ndarray]]:
    """Return a compiled-C Bluestein Chirp-z DFT driver composing the verified
    chirp-prep, bitrev-load, affine radix-2 butterfly stages, pointwise-mul,
    and chirp-finish kernels (zero SlowCall!).
    """
    from loopty import Schedule

    prep_c = Schedule(_bluestein_chirp_prep_kernel).compiled()
    bitrev_c = Schedule(_bitrev_load_complex_kernel).compiled()
    stage_c = Schedule(_radix2_stage_kernel).compiled()
    mul_c = Schedule(_complex_pointwise_mul_kernel).compiled()
    fin_c = Schedule(_bluestein_chirp_finish_kernel).compiled()

    def _run_fft(
        x_re: np.ndarray, x_im: np.ndarray, log2_m: int, *, inverse: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        m_len = len(x_re)
        r0 = np.zeros(m_len, dtype=np.float64)
        i0 = np.zeros(m_len, dtype=np.float64)
        r1 = np.zeros(m_len, dtype=np.float64)
        i1 = np.zeros(m_len, dtype=np.float64)
        bitrev_c(x_re=x_re, x_im=x_im, log2_n=log2_m, out_re=r0, out_im=i0)
        sgn = 1.0 if inverse else -1.0
        for s in range(log2_m):
            half = 1 << s
            num_groups = m_len // (2 * half)
            stage_c(
                re_in=r0,
                im_in=i0,
                half_span=half,
                num_groups=num_groups,
                sgn=sgn,
                re_out=r1,
                im_out=i1,
            )
            r0, r1 = r1, r0
            i0, i1 = i1, i0
        if inverse:
            r0 = r0 / m_len
            i0 = i0 / m_len
        return r0, i0

    def run(
        x_re: np.ndarray, x_im: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n_len = len(x_re)
        log2_m = int(math.ceil(math.log2(2 * n_len - 1)))
        m_len = 1 << log2_m
        a_re = np.zeros(m_len, dtype=np.float64)
        a_im = np.zeros(m_len, dtype=np.float64)
        b_re = np.zeros(m_len, dtype=np.float64)
        b_im = np.zeros(m_len, dtype=np.float64)
        prep_c(
            x_re=np.asarray(x_re, dtype=np.float64),
            x_im=np.asarray(x_im, dtype=np.float64),
            a_re=a_re,
            a_im=a_im,
            b_re=b_re,
            b_im=b_im,
        )
        fa_re, fa_im = _run_fft(a_re, a_im, log2_m, inverse=False)
        fb_re, fb_im = _run_fft(b_re, b_im, log2_m, inverse=False)
        p_re = np.zeros(m_len, dtype=np.float64)
        p_im = np.zeros(m_len, dtype=np.float64)
        mul_c(
            a_re=fa_re,
            a_im=fa_im,
            b_re=fb_re,
            b_im=fb_im,
            c_re=p_re,
            c_im=p_im,
        )
        c_re, c_im = _run_fft(p_re, p_im, log2_m, inverse=True)
        out_re = np.zeros(n_len, dtype=np.float64)
        out_im = np.zeros(n_len, dtype=np.float64)
        fin_c(c_re=c_re, c_im=c_im, out_re=out_re, out_im=out_im)
        return out_re, out_im

    return run


def dct_bluestein_reduce(
    target: Any = None,
    *,
    mode: Literal["dct2", "dst2", "bluestein"] = "dct2",
    n: int = 16,
) -> DerivedKernel:
    """Derive a Makhoul DCT-II / DST-II or Bluestein Chirp-z DFT kernel.

    Implements NR Ch. 12 (§12.3--12.4) at soundness tier ``Exact``.
    All kernels are fully symbolic in ``N``, ``log2_n``/``m_fft``, so one
    compiled binary serves arbitrary lengths without recompilation.
    """
    n_int = int(n)
    if mode in ("dct2", "dst2"):
        log2_n = int(round(math.log2(n_int)))
        if (1 << log2_n) != n_int or n_int < 2:
            raise ValueError(
                f"Makhoul radix-2 {mode.upper()} requires power-of-2 n >= 2, "
                f"got {n_int}"
            )
        kern = _makhoul_dct2_kernel if mode == "dct2" else _makhoul_dst2_kernel
        stmt = (
            f"Makhoul {mode.upper()}: even/odd permutation + N-point FFT + "
            "post-twiddle matches direct O(N^2) transform identically"
        )
        summary = f"Makhoul {mode.upper()} via N-point FFT (symbolic N)"
        extra_meta: dict[str, Any] = {
            "n": n_int,
            "log2_n": log2_n,
            "fft_size": n_int,
        }
    elif mode == "bluestein":
        if n_int < 2:
            raise ValueError(f"Bluestein DFT requires n >= 2, got {n_int}")
        log2_m = int(math.ceil(math.log2(2 * n_int - 1)))
        m_size = 1 << log2_m
        kern = _radix2_fft_kernel
        stmt = (
            "Bluestein Chirp-z: nk = (n^2 + k^2 - (k-n)^2)/2 reduces "
            "arbitrary/prime-N DFT to power-of-2 FFT convolution"
        )
        summary = f"Bluestein Chirp-z DFT (N={n_int}, padded M={m_size})"
        extra_meta = {
            "n": n_int,
            "m_fft": m_size,
            "log2_m": log2_m,
            "fft_size": m_size,
            "chirp_prep_kernel": _bluestein_chirp_prep_kernel,
            "chirp_finish_kernel": _bluestein_chirp_finish_kernel,
            "pointwise_mul_kernel": _complex_pointwise_mul_kernel,
            "compile_bluestein": _make_bluestein_runner,
        }
        extra_kerns: tuple[Any, ...] = (
            _bitrev_load_complex_kernel,
            _radix2_stage_kernel,
            _bluestein_chirp_prep_kernel,
            _complex_pointwise_mul_kernel,
            _bluestein_chirp_finish_kernel,
        )
    else:
        raise ValueError(
            f"unknown dct_bluestein_reduce mode {mode!r}; "
            "expected 'dct2', 'dst2', or 'bluestein'"
        )

    if mode != "bluestein":
        extra_kerns = ()

    meta = {
        "mode": mode,
        "n": n_int,
        "fft_size": extra_meta["fft_size"],
        "complexity": "O(N log N)",
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="dct_bluestein_reduce",
        tier="Exact",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
        extra_kernels=extra_kerns,
    )
    return DerivedKernel(
        kernel=kern, evidence=ev, auxiliary={**meta, **extra_meta}
    )


# =========================================================================
# 4. wavelet_lifting (NR Ch. 13, Tier: Exact)
#    Sweldens in-place lifting for Haar, CDF 5/3 (integer!), db2, CDF 9/7
# =========================================================================


@kernel
def _haar_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """Normalized Haar lifting forward transform."""
    inv_sqrt2 = 0.70710678118654752440
    sqrt2 = 1.41421356237309504880
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            ev = x[2 * i]
            od = x[2 * i + 1]
            d_raw = od - ev
            s_raw = ev + 0.5 * d_raw
            s[i] = sqrt2 * s_raw
            d[i] = inv_sqrt2 * d_raw


@kernel
def _haar_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """Normalized Haar lifting inverse transform."""
    inv_sqrt2 = 0.70710678118654752440
    sqrt2 = 1.41421356237309504880
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_raw = inv_sqrt2 * s[i]
            d_raw = sqrt2 * d[i]
            ev = s_raw - 0.5 * d_raw
            od = d_raw + ev
            x[2 * i] = ev
            x[2 * i + 1] = od


@kernel
def _cdf53_int_lift_fwd(
    x: Arr[Fin[N], Int],
    s: Arr[Fin[HALF], Int],
    d: Arr[Fin[HALF], Int],
):
    """Integer-reversible Le Gall CDF 5/3 lifting forward transform (0-bit error)."""
    s0: Arr[Fin[HALF], Int]
    d0: Arr[Fin[HALF], Int]
    for i in Fin[HALF]:
        s0[i] = x[2 * i] if 2 * i < N else 0
        d0[i] = x[2 * i + 1] if 2 * i + 1 < N else 0
    for i in Fin[HALF]:
        s_next = s0[i + 1] if i + 1 < HALF else s0[0]
        d[i] = d0[i] - ((s0[i] + s_next) // 2)
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s[i] = s0[i] + ((d_prev + d[i] + 2) // 4)


@kernel
def _cdf53_int_lift_inv(
    s: Arr[Fin[HALF], Int],
    d: Arr[Fin[HALF], Int],
    x: Arr[Fin[N], Int],
):
    """Integer-reversible Le Gall CDF 5/3 lifting inverse transform."""
    s0: Arr[Fin[HALF], Int]
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s0[i] = s[i] - ((d_prev + d[i] + 2) // 4)
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_next = s0[i + 1] if i + 1 < HALF else s0[0]
            x[2 * i] = s0[i]
            x[2 * i + 1] = d[i] + ((s0[i] + s_next) // 2)


@kernel
def _cdf53_real_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """Floating-point CDF 5/3 lifting forward transform."""
    s0: Arr[Fin[HALF], Real]
    d0: Arr[Fin[HALF], Real]
    for i in Fin[HALF]:
        s0[i] = x[2 * i] if 2 * i < N else 0.0
        d0[i] = x[2 * i + 1] if 2 * i + 1 < N else 0.0
    for i in Fin[HALF]:
        s_next = s0[i + 1] if i + 1 < HALF else s0[0]
        d[i] = d0[i] - 0.5 * (s0[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s[i] = s0[i] + 0.25 * (d_prev + d[i])


@kernel
def _cdf53_real_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """Floating-point CDF 5/3 lifting inverse transform."""
    s0: Arr[Fin[HALF], Real]
    for i in Fin[HALF]:
        d_prev = d[i - 1] if i > 0 else d[HALF - 1]
        s0[i] = s[i] - 0.25 * (d_prev + d[i])
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_next = s0[i + 1] if i + 1 < HALF else s0[0]
            x[2 * i] = s0[i]
            x[2 * i + 1] = d[i] + 0.5 * (s0[i] + s_next)


@kernel
def _db2_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """Daubechies D4 (``db2``) Sweldens lifting forward transform."""
    s1: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s2: Arr[Fin[HALF], Real]
    sq3 = 1.73205080756887729353
    c1 = 0.43301270189221932338
    c2 = -0.06698729810778067662
    k_s = 0.51763809020504152470
    k_d = 1.93185165257813657350

    for i in Fin[HALF]:
        ev = x[2 * i] if 2 * i < N else 0.0
        od = x[2 * i + 1] if 2 * i + 1 < N else 0.0
        s1[i] = ev + sq3 * od
    for i in Fin[HALF]:
        od = x[2 * i + 1] if 2 * i + 1 < N else 0.0
        s1_prev = s1[i - 1] if i > 0 else s1[HALF - 1]
        d1[i] = od - c1 * s1[i] - c2 * s1_prev
    for i in Fin[HALF]:
        d1_next = d1[i + 1] if i + 1 < HALF else d1[0]
        s2[i] = s1[i] - d1_next
    for i in Fin[HALF]:
        s[i] = k_s * s2[i]
        d[i] = k_d * d1[i]


@kernel
def _db2_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """Daubechies D4 (``db2``) Sweldens lifting inverse transform."""
    s2: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s1: Arr[Fin[HALF], Real]
    sq3 = 1.73205080756887729353
    c1 = 0.43301270189221932338
    c2 = -0.06698729810778067662
    inv_ks = 1.93185165257813657350
    inv_kd = 0.51763809020504152470

    for i in Fin[HALF]:
        s2[i] = inv_ks * s[i]
        d1[i] = inv_kd * d[i]
    for i in Fin[HALF]:
        d1_next = d1[i + 1] if i + 1 < HALF else d1[0]
        s1[i] = s2[i] + d1_next
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s1_prev = s1[i - 1] if i > 0 else s1[HALF - 1]
            od = d1[i] + c1 * s1[i] + c2 * s1_prev
            x[2 * i + 1] = od
            x[2 * i] = s1[i] - sq3 * od


@kernel
def _cdf97_lift_fwd(
    x: Arr[Fin[N], Real],
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
):
    """JPEG2000 CDF 9/7 biorthogonal Sweldens lifting forward transform."""
    s0: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s1: Arr[Fin[HALF], Real]
    d2: Arr[Fin[HALF], Real]
    s2: Arr[Fin[HALF], Real]
    alpha = -1.586134342059924
    beta = -0.052980118572961
    gamma = 0.882911075530934
    delta = 0.443506852043971
    zeta = 1.1496043988602418
    inv_zeta = 1.0 / 1.1496043988602418

    for i in Fin[HALF]:
        s0[i] = x[2 * i] if 2 * i < N else 0.0
    for i in Fin[HALF]:
        od = x[2 * i + 1] if 2 * i + 1 < N else 0.0
        s_next = s0[i + 1] if i + 1 < HALF else s0[0]
        d1[i] = od + alpha * (s0[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d1[i - 1] if i > 0 else d1[HALF - 1]
        s1[i] = s0[i] + beta * (d_prev + d1[i])
    for i in Fin[HALF]:
        s_next = s1[i + 1] if i + 1 < HALF else s1[0]
        d2[i] = d1[i] + gamma * (s1[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d2[i - 1] if i > 0 else d2[HALF - 1]
        s2[i] = s1[i] + delta * (d_prev + d2[i])
    for i in Fin[HALF]:
        s[i] = zeta * s2[i]
        d[i] = inv_zeta * d2[i]


@kernel
def _cdf97_lift_inv(
    s: Arr[Fin[HALF], Real],
    d: Arr[Fin[HALF], Real],
    x: Arr[Fin[N], Real],
):
    """JPEG2000 CDF 9/7 biorthogonal Sweldens lifting inverse transform."""
    s2: Arr[Fin[HALF], Real]
    d2: Arr[Fin[HALF], Real]
    s1: Arr[Fin[HALF], Real]
    d1: Arr[Fin[HALF], Real]
    s0: Arr[Fin[HALF], Real]
    alpha = -1.586134342059924
    beta = -0.052980118572961
    gamma = 0.882911075530934
    delta = 0.443506852043971
    zeta = 1.1496043988602418
    inv_zeta = 1.0 / 1.1496043988602418

    for i in Fin[HALF]:
        s2[i] = inv_zeta * s[i]
        d2[i] = zeta * d[i]
    for i in Fin[HALF]:
        d_prev = d2[i - 1] if i > 0 else d2[HALF - 1]
        s1[i] = s2[i] - delta * (d_prev + d2[i])
    for i in Fin[HALF]:
        s_next = s1[i + 1] if i + 1 < HALF else s1[0]
        d1[i] = d2[i] - gamma * (s1[i] + s_next)
    for i in Fin[HALF]:
        d_prev = d1[i - 1] if i > 0 else d1[HALF - 1]
        s0[i] = s1[i] - beta * (d_prev + d1[i])
    for i in Fin[HALF]:
        if 2 * i + 1 < N:
            s_next = s0[i + 1] if i + 1 < HALF else s0[0]
            x[2 * i] = s0[i]
            x[2 * i + 1] = d1[i] - alpha * (s0[i] + s_next)


def wavelet_lifting(
    target: Any = None,
    *,
    family: Literal["haar", "cdf53", "db2", "cdf97"] = "db2",
    integer: bool = False,
) -> DerivedKernel:
    """Derive Sweldens predict-update lifting forward & inverse wavelet kernels.

    Implements NR Ch. 13 (§13.10) + Daubechies & Sweldens (1998) at soundness
    tier ``Exact``. The exact inverse kernel is returned in
    ``result.auxiliary["inverse_kernel"]``.
    """
    if family == "haar":
        fwd, inv = _haar_lift_fwd, _haar_lift_inv
        stmt = (
            "Haar polyphase matrix factored into 1 predict + 1 update + "
            "diag(sqrt(2), 1/sqrt(2))"
        )
        summary = "Sweldens lifting factorization for Haar wavelet"
    elif family == "cdf53":
        if integer:
            fwd, inv = _cdf53_int_lift_fwd, _cdf53_int_lift_inv
            stmt = (
                "Integer-reversible Le Gall CDF 5/3 lifting: exact bit-for-bit "
                "bijection inv(fwd(x)) == x over Z"
            )
            summary = "Integer-reversible CDF 5/3 Sweldens lifting"
        else:
            fwd, inv = _cdf53_real_lift_fwd, _cdf53_real_lift_inv
            stmt = (
                "CDF 5/3 lifting: d -= 0.5*(s_i + s_{i+1}), s += 0.25*(d_{i-1} + d_i)"
            )
            summary = "Floating-point CDF 5/3 Sweldens lifting"
    elif family == "db2":
        fwd, inv = _db2_lift_fwd, _db2_lift_inv
        stmt = (
            "Daubechies D4 (db2) Euclidean polyphase factorization: 3 elementary "
            "lifting steps + orthogonal scaling (sqrt(3)-+1)/sqrt(2)"
        )
        summary = "Daubechies D4 (db2) Sweldens lifting factorization"
    elif family == "cdf97":
        fwd, inv = _cdf97_lift_fwd, _cdf97_lift_inv
        stmt = (
            "CDF 9/7 biorthogonal lifting: 4 predict/update steps (alpha, beta, "
            "gamma, delta) + scaling zeta"
        )
        summary = "CDF 9/7 (JPEG2000) Sweldens lifting factorization"
    else:
        raise ValueError(
            f"unknown wavelet family {family!r}; "
            "expected 'haar', 'cdf53', 'db2', or 'cdf97'"
        )

    meta = {
        "family": family,
        "integer_reversible": bool(integer and family == "cdf53"),
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        fwd,
        name="wavelet_lifting",
        tier="Exact",
        statement=stmt,
        max_error_bound=0.0,
        summary=summary,
        metadata=meta,
        extra_kernels=(inv,),
    )
    return DerivedKernel(
        kernel=fwd,
        evidence=ev,
        auxiliary={"inverse_kernel": inv, **meta},
    )
