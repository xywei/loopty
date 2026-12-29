# SPDX-License-Identifier: MIT
"""High-throughput batched 3D separable tensor contraction sweep.

Evaluates the 3-stage separable tensor contraction accumulated over ``M`` terms
and ``B`` 3D boxes of order ``q``:

.. math::

    U[b, i, j, k] \\mathrel{+}= \\sum_{m=0}^{M-1} w_m
        \\sum_{r, s, t = 0}^{q-1}
        T_x[m, i, r] \\, T_y[m, j, s] \\, T_z[m, k, t] \\, F[b, r, s, t]

using a 3-stage factorization (``6 B M q^4`` standard FLOPs):

1. ``A[r, s, k] = sum_t F[b, r, s, t] * T_z[m, k, t]``
2. ``C[r, j, k] = sum_s T_y[m, j, s] * A[r, s, k]``
3. ``U[b, i, j, k] += sum_r (w_m * T_x[m, i, r]) * C[r, j, k]``

When the 1D operators are centrosymmetric
(``T[m, q - 1 - i, q - 1 - r] == T[m, i, r]``), setting ``parity_fold=True``
applies the exact 3D even/odd Kronecker parity factorization

.. math::

    T_x \\otimes T_y \\otimes T_z
    = (P_x^{-1} \\otimes P_y^{-1} \\otimes P_z^{-1})
      \\big(\\mathrm{diag}(T_x^+, T_x^-)
            \\otimes \\mathrm{diag}(T_y^+, T_y^-)
            \\otimes \\mathrm{diag}(T_z^+, T_z^-)\\big)
      (P_x \\otimes P_y \\otimes P_z),

factoring the 3D forward and inverse butterflies **outside** the ``m`` loop and
cutting all three contraction stages to ``3 B M q^4`` FLOPs (exact ``2x`` FLOP
reduction with machine-precision equivalence).

Backends supported by :class:`TensorSweep3DExecutor`:

- ``backend="lir"``: zero-dependency Loopty LIR C99+OpenMP backend optimized
  with :func:`~loopty.ir.lir.optimize_lir` (2D register-accumulator FMA
  hoisting, thread-private L1/L2-resident ``q^3`` scratch tiles, compiled via
  :func:`~loopty.backends.aot.build_library`).
- ``backend="blas"``: batched BLAS-3 ``dgemm`` backend using SciPy/OpenBLAS
  ``dgemm`` (executing single-threaded BLAS per OpenMP thread over boxes when
  ``scipy.linalg.cython_blas`` is available, with automatic fallback to
  NumPy's BLAS-backed ``matmul``).

Design invariants:
- **Zero ``loopy`` imports** (eager or lazy).
- **Zero eager ``islpy`` / ``scipy`` imports**.
"""

from __future__ import annotations

from .builder import (  # noqa: F401
    _build_standard_sweep_body,
    _c_f64,
    _c_i64,
    _choose_register_tile,
    _emit_tiled_gemm_2d,
    _fadd,
    _fmul,
    _fsub,
    _iadd,
    _imul,
    _isub,
    _validate_q,
)
from .executor import (  # noqa: F401
    _BLAS_OMP_C_TEMPLATE,
    TensorSweep3DExecutor,
    _cached_executor,
    _compile_blas_omp_driver,
    _default_lir_cflags,
    _extract_scipy_dgemm_ptr,
    _numpy_blas_sweep,
    _try_set_openblas_single_thread,
    tensor_contract_3d,
)
from .parity import (  # noqa: F401
    _build_parity_folded_sweep_body,
    make_tensor_sweep_3d_kernel,
)

__all__ = [
    "TensorSweep3DExecutor",
    "make_tensor_sweep_3d_kernel",
    "tensor_contract_3d",
]
