# SPDX-License-Identifier: MIT
"""Compiled LIR and batched BLAS-3/OpenMP executors for 3D tensor sweeps."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import (
    Any,
    Literal,
)

from loopty.ir.lir import (
    LIRKernel,
    emit_c,
)

from .builder import _validate_q
from .parity import make_tensor_sweep_3d_kernel

_BLAS_OMP_C_TEMPLATE = r"""
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef void (*loopty_dgemm_fn)(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha,
    const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta,
    double *c, const int *ldc
);

/* Row-major C(m x n) = alpha * A(m x k) @ B(k x n) + beta * C
 * via column-major Fortran dgemm: C^T(n x m) = B^T(n x k) @ A^T(k x m). */
static inline void rm_dgemm(
    loopty_dgemm_fn dgemm,
    int trans_a, int trans_b,
    int m, int n, int k,
    double alpha,
    const double *A, int lda,
    const double *B, int ldb,
    double beta,
    double *C, int ldc
) {
    char ta = trans_b ? 'T' : 'N';
    char tb = trans_a ? 'T' : 'N';
    dgemm(&ta, &tb, &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc);
}

void loopty_blas_sweep_3d_q{Q}(
    loopty_dgemm_fn dgemm,
    const double * __restrict__ F,
    const double * __restrict__ Tx,
    const double * __restrict__ Ty,
    const double * __restrict__ Tz,
    const double * __restrict__ w,
    double * __restrict__ U,
    int64_t B,
    int64_t M
) {
    const int q = {Q};
    const int q2 = {Q2};
    const int q3 = {Q3};
    const double one = 1.0;
    const double zero = 0.0;
{OMP_PRAGMA}
    for (int64_t b = 0; b < B; ++b) {
        double A[{Q3}];
        double C[{Q3}];
        double u_loc[{Q3}];
        const double *Fb = F + b * q3;
        double *Ub = U + b * q3;
        for (int idx = 0; idx < q3; ++idx) u_loc[idx] = 0.0;

        for (int64_t m = 0; m < M; ++m) {
            const double *Txm = Tx + m * q2;
            const double *Tym = Ty + m * q2;
            const double *Tzm = Tz + m * q2;
            const double wm = w[m];

            /* Stage 1: A(q^2, q) = Fb(q^2, q) @ Tzm^T(q, q) */
            rm_dgemm(dgemm, 0, 1, q2, q, q, one, Fb, q, Tzm, q, zero, A, q);

            /* Stage 2: for r in 0..q: C[r](q, q) = Tym(q, q) @ A[r](q, q) */
            for (int r = 0; r < q; ++r) {
                rm_dgemm(
                    dgemm, 0, 0, q, q, q, one,
                    Tym, q, A + r * q2, q, zero, C + r * q2, q
                );
            }

            /* Stage 3: u_loc(q, q^2) += wm * Txm(q, q) @ C(q, q^2) */
            rm_dgemm(dgemm, 0, 0, q, q2, q, wm, Txm, q, C, q2, one, u_loc, q2);
        }

        for (int idx = 0; idx < q3; ++idx) Ub[idx] += u_loc[idx];
    }
}

void loopty_blas_sweep_3d_parity_q{Q}(
    loopty_dgemm_fn dgemm,
    const double * __restrict__ F,
    const double * __restrict__ Tx,
    const double * __restrict__ Ty,
    const double * __restrict__ Tz,
    const double * __restrict__ w,
    double * __restrict__ U,
    int64_t B,
    int64_t M
) {
    const int q = {Q};
    const int q2 = {Q2};
    const int q3 = {Q3};
    const int h = {H};
    const int q_e = {QE};
    const int q_o = {QO};
    const double one = 1.0;
    const double zero = 0.0;
{OMP_PRAGMA}
    for (int64_t b = 0; b < B; ++b) {
        double f_hat[{Q3}];
        double A[{Q3}];
        double C[{Q3}];
        double u_hat[{Q3}];
        double tze[{QE2}], tzo[{QO2}], tye[{QE2}], tyo[{QO2}], txe[{QE2}], txo[{QO2}];
        const double *Fb = F + b * q3;
        double *Ub = U + b * q3;
        for (int idx = 0; idx < q3; ++idx) u_hat[idx] = 0.0;

        /* Forward 3D parity butterfly: z -> y -> x */
        for (int r = 0; r < q; ++r) {
            for (int s = 0; s < q; ++s) {
                const int rs = r * q + s;
                const double *src = Fb + rs * q;
                double *dst = A + rs * q;
                for (int t = 0; t < h; ++t) {
                    const double v0 = src[t], v1 = src[q - 1 - t];
                    dst[t] = v0 + v1;
                    dst[q_e + t] = v0 - v1;
                }
                if (q & 1) dst[h] = src[h];
            }
        }
        for (int r = 0; r < q; ++r) {
            for (int s = 0; s < h; ++s) {
                const double *a0 = A + (r * q + s) * q;
                const double *a1 = A + (r * q + (q - 1 - s)) * q;
                double *ce = C + (r * q + s) * q;
                double *co = C + (r * q + q_e + s) * q;
                for (int p = 0; p < q; ++p) {
                    ce[p] = a0[p] + a1[p];
                    co[p] = a0[p] - a1[p];
                }
            }
            if (q & 1) {
                const double *am = A + (r * q + h) * q;
                double *cm = C + (r * q + h) * q;
                for (int p = 0; p < q; ++p) cm[p] = am[p];
            }
        }
        for (int r = 0; r < h; ++r) {
            const double *c0 = C + r * q2;
            const double *c1 = C + (q - 1 - r) * q2;
            double *fe = f_hat + r * q2;
            double *fo = f_hat + (q_e + r) * q2;
            for (int sp = 0; sp < q2; ++sp) {
                fe[sp] = c0[sp] + c1[sp];
                fo[sp] = c0[sp] - c1[sp];
            }
        }
        if (q & 1) {
            const double *cm = C + h * q2;
            double *fm = f_hat + h * q2;
            for (int sp = 0; sp < q2; ++sp) fm[sp] = cm[sp];
        }

        for (int64_t m = 0; m < M; ++m) {
            const double *Txm = Tx + m * q2;
            const double *Tym = Ty + m * q2;
            const double *Tzm = Tz + m * q2;
            const double wm = w[m];
            const double hwm = 0.5 * wm;

            for (int i = 0; i < q_e; ++i) {
                for (int j = 0; j < h; ++j) {
                    const int jm = q - 1 - j;
                    tze[i * q_e + j] = 0.5 * (Tzm[i * q + j] + Tzm[i * q + jm]);
                    tye[i * q_e + j] = 0.5 * (Tym[i * q + j] + Tym[i * q + jm]);
                    txe[i * q_e + j] = hwm * (Txm[i * q + j] + Txm[i * q + jm]);
                }
                if (q & 1) {
                    tze[i * q_e + h] = Tzm[i * q + h];
                    tye[i * q_e + h] = Tym[i * q + h];
                    txe[i * q_e + h] = wm * Txm[i * q + h];
                }
            }
            for (int i = 0; i < q_o; ++i) {
                for (int j = 0; j < q_o; ++j) {
                    const int jm = q - 1 - j;
                    tzo[i * q_o + j] = 0.5 * (Tzm[i * q + j] - Tzm[i * q + jm]);
                    tyo[i * q_o + j] = 0.5 * (Tym[i * q + j] - Tym[i * q + jm]);
                    txo[i * q_o + j] = hwm * (Txm[i * q + j] - Txm[i * q + jm]);
                }
            }

            /* Stage 1 (z): strided sub-blocks of f_hat -> A */
            rm_dgemm(dgemm, 0, 1, q2, q_e, q_e, one, f_hat, q, tze, q_e, zero, A, q);
            rm_dgemm(
                dgemm, 0, 1, q2, q_o, q_o, one,
                f_hat + q_e, q, tzo, q_o, zero, A + q_e, q
            );

            /* Stage 2 (y): full width q */
            for (int r = 0; r < q; ++r) {
                rm_dgemm(
                    dgemm, 0, 0, q_e, q, q_e, one,
                    tye, q_e, A + r * q2, q, zero, C + r * q2, q
                );
                rm_dgemm(
                    dgemm, 0, 0, q_o, q, q_o, one,
                    tyo, q_o, A + r * q2 + q_e * q, q,
                    zero, C + r * q2 + q_e * q, q
                );
            }

            /* Stage 3 (x): full width q^2 */
            rm_dgemm(dgemm, 0, 0, q_e, q2, q_e, one, txe, q_e, C, q2, one, u_hat, q2);
            rm_dgemm(
                dgemm, 0, 0, q_o, q2, q_o, one,
                txo, q_o, C + q_e * q2, q2, one, u_hat + q_e * q2, q2
            );
        }

        /* Inverse 3D parity butterfly: x -> y -> z + accumulate into Ub */
        for (int i = 0; i < h; ++i) {
            const double *ue = u_hat + i * q2;
            const double *uo = u_hat + (q_e + i) * q2;
            double *c0 = C + i * q2;
            double *c1 = C + (q - 1 - i) * q2;
            for (int jk = 0; jk < q2; ++jk) {
                c0[jk] = ue[jk] + uo[jk];
                c1[jk] = ue[jk] - uo[jk];
            }
        }
        if (q & 1) {
            const double *um = u_hat + h * q2;
            double *cm = C + h * q2;
            for (int jk = 0; jk < q2; ++jk) cm[jk] = um[jk];
        }
        for (int i = 0; i < q; ++i) {
            for (int j = 0; j < h; ++j) {
                const double *ce = C + (i * q + j) * q;
                const double *co = C + (i * q + q_e + j) * q;
                double *a0 = A + (i * q + j) * q;
                double *a1 = A + (i * q + (q - 1 - j)) * q;
                for (int k = 0; k < q; ++k) {
                    a0[k] = ce[k] + co[k];
                    a1[k] = ce[k] - co[k];
                }
            }
            if (q & 1) {
                const double *cm = C + (i * q + h) * q;
                double *am = A + (i * q + h) * q;
                for (int k = 0; k < q; ++k) am[k] = cm[k];
            }
        }
        for (int i = 0; i < q; ++i) {
            for (int j = 0; j < q; ++j) {
                const int ij = i * q + j;
                const double *src = A + ij * q;
                double *dst = Ub + ij * q;
                for (int k = 0; k < h; ++k) {
                    const double ze = src[k], zo = src[q_e + k];
                    dst[k] += ze + zo;
                    dst[q - 1 - k] += ze - zo;
                }
                if (q & 1) dst[h] += src[h];
            }
        }
    }
}
"""


def _extract_scipy_dgemm_ptr() -> int | None:
    """Return the C function pointer to Fortran ``dgemm_`` from SciPy if available."""
    try:
        import scipy.linalg.cython_blas as cblas
    except Exception:
        return None
    cap = cblas.__pyx_capi__.get("dgemm")
    if cap is None:
        return None
    pycap_get = ctypes.pythonapi.PyCapsule_GetPointer
    pycap_get.restype = ctypes.c_void_p
    pycap_get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pycap_name = ctypes.pythonapi.PyCapsule_GetName
    pycap_name.restype = ctypes.c_char_p
    pycap_name.argtypes = [ctypes.py_object]
    cname = pycap_name(cap)
    ptr = pycap_get(cap, cname)
    return int(ptr) if ptr else None


def _try_set_openblas_single_thread() -> tuple[Any, int] | None:
    """Best-effort pin OpenBLAS to 1 internal thread when running inside OpenMP."""
    for lib_name in ("libopenblas.so", "libopenblas.so.0", "libopenblas.dylib"):
        try:
            lib = ctypes.CDLL(lib_name)
            get_fn = getattr(lib, "openblas_get_num_threads", None)
            set_fn = getattr(lib, "openblas_set_num_threads", None)
            if get_fn is not None and set_fn is not None:
                get_fn.restype = ctypes.c_int
                set_fn.argtypes = [ctypes.c_int]
                prev = int(get_fn())
                set_fn(1)
                return (set_fn, prev)
        except OSError:
            continue
    return None


@lru_cache(maxsize=32)
def _compile_blas_omp_driver(
    q: int, *, parallel_boxes: bool, openmp: bool
) -> tuple[ctypes.CDLL, str] | None:
    """Compile the thin OpenMP BLAS-3 ``dgemm`` driver if a C compiler is available."""
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        return None

    h = q // 2
    q_e = (q + 1) // 2
    q_o = h
    omp_pragma = (
        "#ifdef _OPENMP\n#pragma omp parallel for schedule(static)\n#endif"
        if (parallel_boxes and openmp)
        else ""
    )
    src = (
        _BLAS_OMP_C_TEMPLATE.replace("{Q}", str(q))
        .replace("{Q2}", str(q * q))
        .replace("{Q3}", str(q * q * q))
        .replace("{H}", str(h))
        .replace("{QE}", str(q_e))
        .replace("{QO}", str(q_o))
        .replace("{QE2}", str(max(1, q_e * q_e)))
        .replace("{QO2}", str(max(1, q_o * q_o)))
        .replace("{OMP_PRAGMA}", omp_pragma)
    )
    from loopty.backends.disk_cache import compiler_identity, private_dir
    from loopty.backends.native_c import host_cpu_fingerprint

    openmp_flags = ["-fopenmp"] if parallel_boxes and openmp else []
    made_by = (compiler_identity(cc), host_cpu_fingerprint(), openmp_flags)
    key = hashlib.sha256(f"{made_by}:{src}".encode()).hexdigest()[:24]
    cache_dir = private_dir("blas_sweep")
    so_path = cache_dir / f"libblas_sweep_q{q}_{key}.so"
    if not so_path.is_file():
        with tempfile.TemporaryDirectory(prefix=".tmp_", dir=cache_dir) as stage:
            c_path = Path(stage) / f"blas_sweep_q{q}.c"
            built = Path(stage) / so_path.name
            c_path.write_text(src, encoding="utf-8")
            common = ["-O3", "-std=c99", "-shared", "-fPIC"]
            # again without the flags that not every toolchain takes
            for more in (["-march=native", *openmp_flags], []):
                cmd = [cc, *common, *more, str(c_path), "-o", str(built), "-lm"]
                if not subprocess.run(cmd, capture_output=True, check=False).returncode:
                    break
            else:
                return None
            os.replace(built, so_path)

    cdll = ctypes.CDLL(str(so_path))
    argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    for sym in (f"loopty_blas_sweep_3d_q{q}", f"loopty_blas_sweep_3d_parity_q{q}"):
        fn = getattr(cdll, sym)
        fn.argtypes = argtypes
        fn.restype = None
    return cdll, str(so_path)


def _numpy_blas_sweep(
    F: Any,
    Tx: Any,
    Ty: Any,
    Tz: Any,
    w: Any,
    U: Any,
    *,
    parity_fold: bool,
) -> Any:
    """Fallback batched BLAS-3 sweep using NumPy's BLAS-backed ``matmul``."""
    import numpy as np

    B, q, _, _ = F.shape
    M = w.shape[0]
    q2 = q * q
    # Chunk over B so intermediate (chunk, q, q, q) stays L2/L3-resident.
    chunk = max(1, min(B, max(1, (262144 // max(q * q * q, 1)))))

    if not parity_fold:
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            nb = b1 - b0
            Fb = F[b0:b1]
            u_acc = np.zeros((nb, q, q, q), dtype=np.float64)
            Fb_2d = Fb.reshape(nb * q2, q)
            for m in range(M):
                # Stage 1: (nb*q^2, q) @ (q, q) -> (nb, q, q, q)
                A = (Fb_2d @ Tz[m].T).reshape(nb, q, q, q)
                # Stage 2: (nb, q, q, q): Ty[m] @ A along axis 2
                # Transpose to (nb, r, k, s) -> (nb*q^2, q) @ Ty[m].T -> (nb, r, k, j)
                C = (
                    np.ascontiguousarray(A.transpose(0, 1, 3, 2)).reshape(nb * q2, q)
                    @ Ty[m].T
                ).reshape(nb, q, q, q)
                # Stage 3: transpose to (nb, j, k, r) -> (nb*q^2, q) @ (w*Tx)^T
                u_acc += (
                    (
                        np.ascontiguousarray(C.transpose(0, 3, 2, 1)).reshape(
                            nb * q2, q
                        )
                        @ (w[m] * Tx[m]).T
                    )
                    .reshape(nb, q, q, q)
                    .transpose(0, 3, 1, 2)
                )
            U[b0:b1] += u_acc
        return U

    # Parity-folded fallback via NumPy BLAS
    h = q // 2
    q_e = (q + 1) // 2
    is_odd = (q % 2) == 1

    def _fold_op(T: Any) -> tuple[Any, Any]:
        Te = np.empty((q_e, q_e), dtype=np.float64)
        To = np.empty((h, h), dtype=np.float64)
        Te[:, :h] = 0.5 * (T[:q_e, :h] + T[:q_e, q - 1 : q - 1 - h : -1])
        if is_odd:
            Te[:, h] = T[:q_e, h]
        To[:, :] = 0.5 * (T[:h, :h] - T[:h, q - 1 : q - 1 - h : -1])
        return Te, To

    def _fold_axis(arr: Any, axis: int) -> Any:
        out = np.empty_like(arr)
        sl_f = [slice(None)] * arr.ndim
        sl_b = [slice(None)] * arr.ndim
        sl_e = [slice(None)] * arr.ndim
        sl_o = [slice(None)] * arr.ndim
        sl_f[axis] = slice(0, h)
        sl_b[axis] = slice(q - 1, q - 1 - h, -1)
        sl_e[axis] = slice(0, h)
        sl_o[axis] = slice(q_e, q_e + h)
        out[tuple(sl_e)] = arr[tuple(sl_f)] + arr[tuple(sl_b)]
        out[tuple(sl_o)] = arr[tuple(sl_f)] - arr[tuple(sl_b)]
        if is_odd:
            sl_m = [slice(None)] * arr.ndim
            sl_m[axis] = h
            out[tuple(sl_m)] = arr[tuple(sl_m)]
        return out

    def _unfold_axis(arr: Any, axis: int) -> Any:
        out = np.empty_like(arr)
        sl_f = [slice(None)] * arr.ndim
        sl_b = [slice(None)] * arr.ndim
        sl_e = [slice(None)] * arr.ndim
        sl_o = [slice(None)] * arr.ndim
        sl_f[axis] = slice(0, h)
        sl_b[axis] = slice(q - 1, q - 1 - h, -1)
        sl_e[axis] = slice(0, h)
        sl_o[axis] = slice(q_e, q_e + h)
        out[tuple(sl_f)] = arr[tuple(sl_e)] + arr[tuple(sl_o)]
        out[tuple(sl_b)] = arr[tuple(sl_e)] - arr[tuple(sl_o)]
        if is_odd:
            sl_m = [slice(None)] * arr.ndim
            sl_m[axis] = h
            out[tuple(sl_m)] = arr[tuple(sl_m)]
        return out

    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        nb = b1 - b0
        Fh = _fold_axis(_fold_axis(_fold_axis(F[b0:b1], 3), 2), 1)
        Uh = np.zeros((nb, q, q, q), dtype=np.float64)
        for m in range(M):
            Txe, Txo = _fold_op(Tx[m])
            Tye, Tyo = _fold_op(Ty[m])
            Tze, Tzo = _fold_op(Tz[m])
            A = np.empty((nb, q, q, q), dtype=np.float64)
            A[:, :, :, :q_e] = Fh[:, :, :, :q_e] @ Tze.T
            A[:, :, :, q_e:] = Fh[:, :, :, q_e:] @ Tzo.T
            C = np.empty((nb, q, q, q), dtype=np.float64)
            C[:, :, :q_e, :] = np.matmul(Tye, A[:, :, :q_e, :])
            C[:, :, q_e:, :] = np.matmul(Tyo, A[:, :, q_e:, :])
            Uh[:, :q_e, :, :] += np.matmul(
                w[m] * Txe, C[:, :q_e, :, :].reshape(nb, q_e, q2)
            ).reshape(nb, q_e, q, q)
            Uh[:, q_e:, :, :] += np.matmul(
                w[m] * Txo, C[:, q_e:, :, :].reshape(nb, h, q2)
            ).reshape(nb, h, q, q)
        U[b0:b1] += _unfold_axis(_unfold_axis(_unfold_axis(Uh, 1), 2), 3)
    return U


def _default_lir_cflags() -> tuple[str, ...]:
    """Return compiler-aware FMA/SLP flags for outer-product LIR register tiles.

    GCC's loop vectorizer otherwise tries to vectorize short power-of-2
    reduction loops (``k < 8`` or ``k < 16``) horizontally across ``k`` with
    strided transposes, preventing clean SLP ``vfmadd231pd`` emission across
    ``optimize_lir()``'s hoisted register accumulators.
    """
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or ""
    flags: list[str] = ["-ffp-contract=fast", "-fno-math-errno"]
    if cc:
        try:
            ver = subprocess.run(
                [cc, "--version"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            ).stdout.lower()
            if "gcc" in ver or "free software foundation" in ver:
                if "clang" not in ver:
                    flags.extend(
                        [
                            "-fno-tree-loop-vectorize",
                            "--param",
                            "max-completely-peel-times=1",
                        ]
                    )
        except OSError:
            pass
    return tuple(flags)


class TensorSweep3DExecutor:
    """Compiled executor for batched 3D separable tensor contractions.

    Supports both:

    - ``backend="lir"`` (default): compiles :func:`make_tensor_sweep_3d_kernel`
      via :func:`~loopty.backends.aot.build_library` and executes the resulting
      zero-dependency C99+OpenMP shared library through
      :class:`~loopty.backends.aot.AOTLibrary`.
    - ``backend="blas"``: executes the same 3-stage contraction (with or without
      exact 3D parity folding) via batched BLAS-3 ``dgemm`` (using SciPy's
      ``cython_blas`` ``dgemm`` pointer inside OpenMP with single-threaded
      OpenBLAS per thread, falling back cleanly to NumPy BLAS ``matmul``).
    """

    def __init__(
        self,
        q: int,
        *,
        backend: Literal["lir", "blas"] = "lir",
        parity_fold: bool = False,
        parallel_boxes: bool = True,
        openmp: bool = True,
        verify_readback: bool = True,
        build_dir: str | Path | None = None,
        extra_flags: Sequence[str] = (),
    ) -> None:
        self.q = _validate_q(q)
        if backend not in ("lir", "blas"):
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'lir' or 'blas'"
            )
        self.backend: Literal["lir", "blas"] = backend
        self.parity_fold = bool(parity_fold)
        self.parallel_boxes = bool(parallel_boxes)
        self.openmp = bool(openmp)

        self._kernel = make_tensor_sweep_3d_kernel(
            self.q,
            parity_fold=self.parity_fold,
            parallel_boxes=self.parallel_boxes,
        )
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._artifact: Any = None
        self._library: Any = None
        self._handle: Any = None
        self._blas_cdll: ctypes.CDLL | None = None
        self._blas_fn: Any = None
        self._dgemm_ptr: int | None = None

        if self.backend == "lir":
            from loopty.backends.aot import AOTLibrary, build_library

            if build_dir is None:
                self._tmpdir = tempfile.TemporaryDirectory(
                    prefix=f"loopty_tsweep_q{self.q}_"
                )
                out_dir = Path(self._tmpdir.name)
            else:
                out_dir = Path(build_dir)
            lib_name = (
                f"tsweep_3d_q{self.q}_{'parity' if self.parity_fold else 'std'}"
            )
            eff_flags = (
                tuple(extra_flags) if extra_flags else _default_lir_cflags()
            )
            self._artifact = build_library(
                self._kernel,
                out_dir,
                name=lib_name,
                openmp=self.openmp and self.parallel_boxes,
                opt_level=3,
                march_native=True,
                verify_readback=verify_readback,
                build_shared=True,
                build_static=False,
                extra_flags=eff_flags,
            )
            assert self._artifact.shared_lib_path is not None
            self._library = AOTLibrary.load(self._artifact.shared_lib_path)
            self._handle = self._library[self._kernel.name]
        else:
            dgemm_ptr = _extract_scipy_dgemm_ptr()
            if dgemm_ptr is not None:
                compiled = _compile_blas_omp_driver(
                    self.q,
                    parallel_boxes=self.parallel_boxes,
                    openmp=self.openmp,
                )
                if compiled is not None:
                    self._blas_cdll, _ = compiled
                    sym = (
                        f"loopty_blas_sweep_3d_parity_q{self.q}"
                        if self.parity_fold
                        else f"loopty_blas_sweep_3d_q{self.q}"
                    )
                    self._blas_fn = getattr(self._blas_cdll, sym)
                    self._dgemm_ptr = dgemm_ptr

    @property
    def kernel(self) -> LIRKernel:
        """Underlying :class:`~loopty.ir.lir.LIRKernel`."""
        return self._kernel

    @property
    def c_source(self) -> str:
        """Emitted standalone C99 source for the LIR kernel."""
        return emit_c(
            self._kernel,
            openmp=self.openmp and self.parallel_boxes,
        )

    @property
    def artifact(self) -> Any:
        """Built ``AOTBuildArtifact`` (when ``backend='lir'``)."""
        return self._artifact

    @property
    def library(self) -> Any:
        """Loaded :class:`~loopty.backends.aot.AOTLibrary` (for ``backend='lir'``)."""
        return self._library

    @property
    def blas_mode(self) -> str:
        """Describe the active BLAS execution mode (for diagnostics/benchmarks)."""
        if self.backend == "lir":
            return "lir"
        return "openmp_cython_dgemm" if self._blas_fn is not None else "numpy_matmul"

    def close(self) -> None:
        """Release any temporary AOT build directory created by this executor."""
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> TensorSweep3DExecutor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(
        self,
        F: Any,
        Tx: Any,
        Ty: Any,
        Tz: Any,
        w: Any,
        out: Any | None = None,
    ) -> Any:
        """Execute ``U += sum_m w[m] (Tx[m] x Ty[m] x Tz[m]) F`` and return ``U``."""
        import numpy as np

        F_arr = np.ascontiguousarray(F, dtype=np.float64)
        Tx_arr = np.ascontiguousarray(Tx, dtype=np.float64)
        Ty_arr = np.ascontiguousarray(Ty, dtype=np.float64)
        Tz_arr = np.ascontiguousarray(Tz, dtype=np.float64)
        w_arr = np.ascontiguousarray(w, dtype=np.float64)

        q = self.q
        if F_arr.ndim != 4 or F_arr.shape[1:] != (q, q, q):
            raise ValueError(
                f"Expected F shape (B, {q}, {q}, {q}), got {F_arr.shape}"
            )
        B = int(F_arr.shape[0])
        if w_arr.ndim != 1:
            raise ValueError(f"Expected 1D w shape (M,), got {w_arr.shape}")
        M = int(w_arr.shape[0])
        expected_t = (M, q, q)
        for tname, tarr in (("Tx", Tx_arr), ("Ty", Ty_arr), ("Tz", Tz_arr)):
            if tarr.shape != expected_t:
                raise ValueError(
                    f"Expected {tname} shape {expected_t}, got {tarr.shape}"
                )

        if out is None:
            U_arr = np.zeros((B, q, q, q), dtype=np.float64)
        else:
            if not isinstance(out, np.ndarray):
                raise TypeError(
                    f"out must be a numpy.ndarray, got {type(out).__name__}"
                )
            if out.shape != (B, q, q, q) or out.dtype != np.float64:
                raise ValueError(
                    f"Expected out shape {(B, q, q, q)} with float64 dtype, "
                    f"got shape={out.shape}, dtype={out.dtype}"
                )
            if not out.flags.c_contiguous:
                raise ValueError("out array must be C-contiguous")
            U_arr = out

        if B == 0 or M == 0:
            return U_arr

        if self.backend == "lir":
            self._handle(
                F=F_arr,
                Tx=Tx_arr,
                Ty=Ty_arr,
                Tz=Tz_arr,
                w=w_arr,
                U=U_arr,
                B=B,
                M=M,
            )
            return U_arr

        if self._blas_fn is not None and self._dgemm_ptr is not None:
            prev_omp_env = os.environ.get("OPENBLAS_NUM_THREADS")
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            restore_openblas = _try_set_openblas_single_thread()
            try:
                self._blas_fn(
                    ctypes.c_void_p(self._dgemm_ptr),
                    ctypes.c_void_p(int(F_arr.ctypes.data)),
                    ctypes.c_void_p(int(Tx_arr.ctypes.data)),
                    ctypes.c_void_p(int(Ty_arr.ctypes.data)),
                    ctypes.c_void_p(int(Tz_arr.ctypes.data)),
                    ctypes.c_void_p(int(w_arr.ctypes.data)),
                    ctypes.c_void_p(int(U_arr.ctypes.data)),
                    ctypes.c_int64(B),
                    ctypes.c_int64(M),
                )
            finally:
                if restore_openblas is not None:
                    set_fn, prev_nt = restore_openblas
                    set_fn(prev_nt)
                if prev_omp_env is None:
                    os.environ.pop("OPENBLAS_NUM_THREADS", None)
                else:
                    os.environ["OPENBLAS_NUM_THREADS"] = prev_omp_env
            return U_arr

        return _numpy_blas_sweep(
            F_arr,
            Tx_arr,
            Ty_arr,
            Tz_arr,
            w_arr,
            U_arr,
            parity_fold=self.parity_fold,
        )

    apply = __call__


@lru_cache(maxsize=32)
def _cached_executor(
    q: int,
    backend: Literal["lir", "blas"],
    parity_fold: bool,
    parallel_boxes: bool,
) -> TensorSweep3DExecutor:
    return TensorSweep3DExecutor(
        q,
        backend=backend,
        parity_fold=parity_fold,
        parallel_boxes=parallel_boxes,
    )


def tensor_contract_3d(
    F: Any,
    Tx: Any,
    Ty: Any,
    Tz: Any,
    w: Any,
    out: Any | None = None,
    *,
    backend: Literal["lir", "blas"] = "lir",
    parity_fold: bool = False,
    parallel_boxes: bool = True,
) -> Any:
    """Evaluate batched 3D separable tensor contraction using a cached executor.

    Computes
    ``U[b,i,j,k] += sum_m w[m] sum_{r,s,t} Tx[m,i,r] Ty[m,j,s] Tz[m,k,t] F[b,r,s,t]``.
    """
    import numpy as np

    F_arr = np.asarray(F)
    if (
        F_arr.ndim != 4
        or F_arr.shape[1] != F_arr.shape[2]
        or F_arr.shape[2] != F_arr.shape[3]
    ):
        raise ValueError(
            f"Expected F shape (B, q, q, q) with cubic boxes, got {F_arr.shape}"
        )
    q = int(F_arr.shape[1])
    ex = _cached_executor(q, backend, bool(parity_fold), bool(parallel_boxes))
    return ex(F_arr, Tx, Ty, Tz, w, out=out)
