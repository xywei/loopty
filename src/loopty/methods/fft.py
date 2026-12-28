"""Verified discrete transforms: Walsh-Hadamard (FWHT), radix-2 FFT, DFT, and DCT-II.

Every kernel is declared symbolically over ``Fin[...]`` domains with ``0 REFUTED``
ISL obligations, checked C schedule presets, and NumPy/exact parity references.
Module import is strictly lazy and loads neither ``loopy`` nor ``islpy``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    dct_ii_1d: Any
    dft_1d: Any
    fwht_stage: Any
    radix2_fft_stage: Any

__all__ = [
    "METHODS",
    "dct_ii_1d",
    "dft_1d",
    "fft_1d",
    "fwht_stage",
    "make_dct_ii_1d_kernel",
    "make_dft_1d_kernel",
    "make_fft_kernels",
    "make_fwht_stage_kernel",
    "make_radix2_fft_stage_kernel",
    "radix2_fft_stage",
    "register_methods",
    "walsh_hadamard",
]

_KERNEL_NAMES: frozenset[str] = frozenset(
    {"fwht_stage", "radix2_fft_stage", "dft_1d", "dct_ii_1d"}
)


@lru_cache(maxsize=1)
def make_fft_kernels() -> dict[str, Any]:
    """Lazily define and cache the discrete-transform ``@kernel`` specs."""
    from loopty import Arr, Fin, Real, dims, kernel, reduce_sum
    from loopty.math import cos, sin

    nb, h, n = dims("nb h n")

    @kernel
    def fwht_stage(
        x: Arr[Fin[nb], Fin[2], Fin[h], Real],
        out: Arr[Fin[nb], Fin[2], Fin[h], Real],
    ):
        """Single Walsh-Hadamard butterfly stage over ``(nb, 2, h)`` blocks."""
        for b in Fin[nb]:
            for k in Fin[h]:
                out[b, 0, k] = x[b, 0, k] + x[b, 1, k]
                out[b, 1, k] = x[b, 0, k] - x[b, 1, k]

    @kernel
    def radix2_fft_stage(
        xr: Arr[Fin[nb], Fin[2], Fin[h], Real],
        xi: Arr[Fin[nb], Fin[2], Fin[h], Real],
        wr: Arr[Fin[h], Real],
        wi: Arr[Fin[h], Real],
        outr: Arr[Fin[nb], Fin[2], Fin[h], Real],
        outi: Arr[Fin[nb], Fin[2], Fin[h], Real],
    ):
        """Cooley-Tukey radix-2 butterfly stage in split real/imaginary layout."""
        for b in Fin[nb]:
            for k in Fin[h]:
                tr = wr[k] * xr[b, 1, k] - wi[k] * xi[b, 1, k]
                ti = wr[k] * xi[b, 1, k] + wi[k] * xr[b, 1, k]
                outr[b, 0, k] = xr[b, 0, k] + tr
                outi[b, 0, k] = xi[b, 0, k] + ti
                outr[b, 1, k] = xr[b, 0, k] - tr
                outi[b, 1, k] = xi[b, 0, k] - ti

    @kernel
    def dft_1d(
        xr: Arr[Fin[n], Real],
        xi: Arr[Fin[n], Real],
        angle_step: Real,
        outr: Arr[Fin[n], Real],
        outi: Arr[Fin[n], Real],
    ):
        """Direct 1D Discrete Fourier Transform with ``angle_step = +/- 2*pi/n``."""
        for k in Fin[n]:
            outr[k] = reduce_sum(
                xr[j] * cos(angle_step * k * j) - xi[j] * sin(angle_step * k * j)
                for j in Fin[n]
            )
            outi[k] = reduce_sum(
                xr[j] * sin(angle_step * k * j) + xi[j] * cos(angle_step * k * j)
                for j in Fin[n]
            )

    @kernel
    def dct_ii_1d(
        x: Arr[Fin[n], Real],
        angle_step: Real,
        out: Arr[Fin[n], Real],
    ):
        """Type-II Discrete Cosine Transform with ``angle_step = pi/n``."""
        for k in Fin[n]:
            out[k] = 2.0 * reduce_sum(
                x[j] * cos(angle_step * (j + 0.5) * k) for j in Fin[n]
            )

    return {
        "fwht_stage": fwht_stage,
        "radix2_fft_stage": radix2_fft_stage,
        "dft_1d": dft_1d,
        "dct_ii_1d": dct_ii_1d,
    }


def make_fwht_stage_kernel() -> Any:
    """Return the cached declarative ``fwht_stage`` ``@kernel``."""
    return make_fft_kernels()["fwht_stage"]


def make_radix2_fft_stage_kernel() -> Any:
    """Return the cached declarative ``radix2_fft_stage`` ``@kernel``."""
    return make_fft_kernels()["radix2_fft_stage"]


def make_dft_1d_kernel() -> Any:
    """Return the cached declarative ``dft_1d`` ``@kernel``."""
    return make_fft_kernels()["dft_1d"]


def make_dct_ii_1d_kernel() -> Any:
    """Return the cached declarative ``dct_ii_1d`` ``@kernel``."""
    return make_fft_kernels()["dct_ii_1d"]


def _schedule_plain(factory: Any) -> Any:
    def _build(target: str = "c", **opts: Any) -> Any:
        from loopty import Schedule

        return Schedule(factory(), target=target, **opts)

    return _build


def _schedule_fft_bundle(target: str = "c", **opts: Any) -> dict[str, Any]:
    from loopty import Schedule

    knls = make_fft_kernels()
    return {
        name: Schedule(knls[name], target=target, **opts)
        for name in ("radix2_fft_stage", "dft_1d")
    }


@lru_cache(maxsize=16)
def _compiled_fft_kernel(name: str, target: str = "c") -> Any:
    knl = make_fft_kernels()[name]
    if target == "native":
        return knl
    from loopty import Schedule

    return Schedule(knl, target=target).compile()


def _bit_reverse_indices(n: int) -> list[int]:
    bits = n.bit_length() - 1
    out = [0] * n
    for i in range(n):
        rev = 0
        val = i
        for _ in range(bits):
            rev = (rev << 1) | (val & 1)
            val >>= 1
        out[i] = rev
    return out


def walsh_hadamard(
    x: Any,
    *,
    normalize: bool = False,
    target: str = "c",
) -> Any:
    """Compute the 1D Fast Walsh-Hadamard Transform using compiled Loopty stages.

    Parameters
    ----------
    x:
        1D real input vector whose length ``n`` is a power of two (``n >= 1``).
    normalize:
        If True, divide by ``sqrt(n)`` so the transform is orthogonal/involutory.
    target:
        Compilation target (default ``"c"``; ``"native"`` runs the Python oracle).
    """
    import numpy as np

    cur = np.ascontiguousarray(x, dtype=np.float64).copy()
    if cur.ndim != 1:
        raise ValueError(f"walsh_hadamard expects a 1D array, got shape {cur.shape}")
    n = cur.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(
            f"walsh_hadamard requires a positive power-of-two length, got {n}"
        )

    stage_op = _compiled_fft_kernel("fwht_stage", target)
    buf = np.empty_like(cur)
    h = 1
    while h < n:
        nb = n // (2 * h)
        x_view = cur.reshape(nb, 2, h)
        out_view = buf.reshape(nb, 2, h)
        if target == "native":
            from loopty import Arr

            out_arr = Arr.from_numpy(out_view)
            stage_op(x=Arr.from_numpy(x_view), out=out_arr)
            buf[:] = out_arr.numpy().reshape(n)
        else:
            stage_op(x=x_view, out=out_view)
        cur, buf = buf, cur
        h *= 2

    if normalize:
        cur = cur / math.sqrt(n)
    return cur


def _ref_walsh_hadamard(x: Any, *, normalize: bool = False) -> Any:
    import numpy as np

    cur = np.asarray(x, dtype=np.float64).copy()
    n = cur.shape[0]
    h = 1
    while h < n:
        cur = cur.reshape(-1, 2, h)
        a = cur[:, 0, :].copy()
        b = cur[:, 1, :].copy()
        cur[:, 0, :] = a + b
        cur[:, 1, :] = a - b
        cur = cur.reshape(n)
        h *= 2
    if normalize:
        cur = cur / math.sqrt(n)
    return cur


def _run_dft_1d(x: Any, *, inverse: bool = False, target: str = "c") -> Any:
    import numpy as np

    x_c = np.asarray(x, dtype=np.complex128)
    if x_c.ndim != 1:
        raise ValueError(f"dft_1d expects a 1D array, got shape {x_c.shape}")
    n = x_c.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.complex128)

    xr = np.ascontiguousarray(x_c.real, dtype=np.float64)
    xi = np.ascontiguousarray(x_c.imag, dtype=np.float64)
    outr = np.zeros(n, dtype=np.float64)
    outi = np.zeros(n, dtype=np.float64)
    angle_step = (2.0 * math.pi / n) if inverse else (-2.0 * math.pi / n)

    op = _compiled_fft_kernel("dft_1d", target)
    if target == "native":
        from loopty import Arr

        or_arr = Arr.from_numpy(outr)
        oi_arr = Arr.from_numpy(outi)
        op(
            xr=Arr.from_numpy(xr),
            xi=Arr.from_numpy(xi),
            angle_step=float(angle_step),
            outr=or_arr,
            outi=oi_arr,
        )
        outr = or_arr.numpy()
        outi = oi_arr.numpy()
    else:
        op(xr=xr, xi=xi, angle_step=float(angle_step), outr=outr, outi=outi)

    res = outr + 1j * outi
    if inverse:
        res = res / n
    return res


def fft_1d(x: Any, *, inverse: bool = False, target: str = "c") -> Any:
    """Compute the 1D FFT using compiled Cooley-Tukey radix-2 butterfly stages.

    Uses ``O(n log n)`` compiled :data:`radix2_fft_stage` stages whenever ``n``
    is a power of two, and falls back to the compiled :data:`dft_1d` kernel for
    arbitrary non-power-of-two lengths.
    """
    import numpy as np

    x_c = np.asarray(x, dtype=np.complex128)
    if x_c.ndim != 1:
        raise ValueError(f"fft_1d expects a 1D array, got shape {x_c.shape}")
    n = x_c.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.complex128)
    if (n & (n - 1)) != 0:
        return _run_dft_1d(x_c, inverse=inverse, target=target)
    if n == 1:
        return x_c.copy()

    perm = _bit_reverse_indices(n)
    xr = np.ascontiguousarray(x_c.real[perm], dtype=np.float64)
    xi = np.ascontiguousarray(x_c.imag[perm], dtype=np.float64)
    outr = np.empty(n, dtype=np.float64)
    outi = np.empty(n, dtype=np.float64)

    sign = 1.0 if inverse else -1.0
    stage_op = _compiled_fft_kernel("radix2_fft_stage", target)

    h = 1
    while h < n:
        nb = n // (2 * h)
        angles = sign * (math.pi / h) * np.arange(h, dtype=np.float64)
        wr = np.ascontiguousarray(np.cos(angles), dtype=np.float64)
        wi = np.ascontiguousarray(np.sin(angles), dtype=np.float64)
        xr_v = xr.reshape(nb, 2, h)
        xi_v = xi.reshape(nb, 2, h)
        or_v = outr.reshape(nb, 2, h)
        oi_v = outi.reshape(nb, 2, h)
        if target == "native":
            from loopty import Arr

            or_arr = Arr.from_numpy(or_v)
            oi_arr = Arr.from_numpy(oi_v)
            stage_op(
                xr=Arr.from_numpy(xr_v),
                xi=Arr.from_numpy(xi_v),
                wr=Arr.from_numpy(wr),
                wi=Arr.from_numpy(wi),
                outr=or_arr,
                outi=oi_arr,
            )
            outr[:] = or_arr.numpy().reshape(n)
            outi[:] = oi_arr.numpy().reshape(n)
        else:
            stage_op(xr=xr_v, xi=xi_v, wr=wr, wi=wi, outr=or_v, outi=oi_v)
        xr, outr = outr, xr
        xi, outi = outi, xi
        h *= 2

    res = xr + 1j * xi
    if inverse:
        res = res / n
    return res


def _ref_fft_1d(x: Any, *, inverse: bool = False) -> Any:
    import numpy as np

    arr = np.asarray(x, dtype=np.complex128)
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.complex128)
    return np.fft.ifft(arr) if inverse else np.fft.fft(arr)


def _run_dct_ii_1d(x: Any, *, ortho: bool = False, target: str = "c") -> Any:
    import numpy as np

    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"dct_ii_1d expects a 1D array, got shape {x_arr.shape}")
    n = x_arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    angle_step = math.pi / n
    op = _compiled_fft_kernel("dct_ii_1d", target)
    if target == "native":
        from loopty import Arr

        out_arr = Arr.from_numpy(out)
        op(x=Arr.from_numpy(x_arr), angle_step=float(angle_step), out=out_arr)
        out = out_arr.numpy()
    else:
        op(x=x_arr, angle_step=float(angle_step), out=out)

    if ortho:
        out = out.copy()
        out[0] *= 1.0 / math.sqrt(4.0 * n)
        if n > 1:
            out[1:] *= 1.0 / math.sqrt(2.0 * n)
    return out


def _ref_dct_ii_1d(x: Any, *, ortho: bool = False) -> Any:
    import numpy as np

    x_arr = np.asarray(x, dtype=np.float64)
    n = x_arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)[:, np.newaxis]
    j = np.arange(n, dtype=np.float64)[np.newaxis, :]
    out = 2.0 * (np.cos(math.pi * (j + 0.5) * k / n) @ x_arr)
    if ortho:
        out[0] *= 1.0 / math.sqrt(4.0 * n)
        if n > 1:
            out[1:] *= 1.0 / math.sqrt(2.0 * n)
    return out


METHODS: dict[str, Method] = {
    "walsh_hadamard": Method(
        name="walsh_hadamard",
        domain="fft",
        summary=(
            "Fast Walsh-Hadamard Transform (FWHT) via compiled butterfly stages."
        ),
        kernel=make_fwht_stage_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.algebra.walsh_hadamard",
            lanky_fallbacks=(
                "lanky.algebra.walsh_hadamard_butterfly",
                "lanky.known.sum_exchange",
            ),
            preconditions=(
                "x is a 1D real vector of positive power-of-two length n = 2^d",
            ),
            invariants=(
                "H_d H_d^T = n I_n (or orthogonal/involutory when normalized)",
                "exact parity transform matching lanky.algebra.walsh_hadamard",
            ),
        ),
        reference=_ref_walsh_hadamard,
        schedule_builder=_schedule_plain(make_fwht_stage_kernel),
        complexity="O(n log2 n) additions/subtractions, O(n) memory",
        runner=walsh_hadamard,
    ),
    "fft_1d": Method(
        name="fft_1d",
        domain="fft",
        summary=(
            "1D FFT via compiled Cooley-Tukey radix-2 butterfly stages."
        ),
        kernel=lambda: {
            "radix2_fft_stage": make_radix2_fft_stage_kernel(),
            "dft_1d": make_dft_1d_kernel(),
        },
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_exchange",
            preconditions=(
                "x is a 1D real or complex array of length n",
            ),
            invariants=(
                "agrees with the exact DFT X[k] = sum_j x[j] exp(-2 pi i k j / n)",
                "Parseval identity: sum_k |X[k]|^2 = n * sum_j |x[j]|^2",
                "fft_1d(fft_1d(x), inverse=True) == x",
            ),
        ),
        reference=_ref_fft_1d,
        schedule_builder=_schedule_fft_bundle,
        complexity="O(5 n log2 n) flops for power-of-two n; O(n^2) fallback otherwise",
        runner=fft_1d,
    ),
    "dft_1d": Method(
        name="dft_1d",
        domain="fft",
        summary="Direct 1D Discrete Fourier Transform in split real/imaginary layout.",
        kernel=make_dft_1d_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_exchange",
            preconditions=("x is a 1D real or complex array of arbitrary length n",),
            invariants=(
                "X[k] = sum_{j=0}^{n-1} x[j] exp(-2 pi i k j / n)",
                "Parseval identity: sum_k |X[k]|^2 = n * sum_j |x[j]|^2",
            ),
        ),
        reference=_ref_fft_1d,
        schedule_builder=_schedule_plain(make_dft_1d_kernel),
        complexity="O(n^2) flops, O(n) memory",
        runner=_run_dft_1d,
    ),
    "dct_ii_1d": Method(
        name="dct_ii_1d",
        domain="fft",
        summary="1D Type-II Discrete Cosine Transform (DCT-II).",
        kernel=make_dct_ii_1d_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_exchange",
            preconditions=("x is a 1D real array of length n",),
            invariants=(
                "Y[k] = 2 * sum_{j=0}^{n-1} x[j] cos(pi (j + 1/2) k / n)",
                "orthonormal when ortho=True: ||Y||_2 == ||x||_2",
            ),
        ),
        reference=_ref_dct_ii_1d,
        schedule_builder=_schedule_plain(make_dct_ii_1d_kernel),
        complexity="O(n^2) flops, O(n) memory",
        runner=_run_dct_ii_1d,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all discrete-transform methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name in _KERNEL_NAMES:
        knl = make_fft_kernels()[name]
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
