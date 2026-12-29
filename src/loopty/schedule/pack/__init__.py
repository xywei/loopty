"""Checked BLIS-style panel packing and register-blocked C microkernel lowering.

Provides:
- :class:`PanelPackSpec` and :class:`PackProof`: formal ISL bijection, bounds,
  and tail-disjointness proofs for packing 2D matrix/tensor panels into
  contiguous, cache-line-aligned micro-strips (``[ceil(NC/NR), KC, NR]`` for B
  and ``[ceil(MC/MR), KC, MR]`` for A).
- :func:`verify_panel_packing_isl` and :func:`verify_packing_map`: Presburger
  verification that refuses non-bijective, colliding, or out-of-bounds packing
  specifications with :class:`~loopty.schedule.IllegalCast` and an ISL
  counterexample witness.
- :func:`apply_panel_pack`: checked ``Schedule.pack(array, tile=..., scope=...)``
  entry point that emits a TCB-gated, NUMA-friendly OpenMP BLIS 5-loop C99
  microkernel with 64-byte aligned panels, explicit ``k_unroll``, software
  prefetching (``__builtin_prefetch``), and 32-ZMM AVX-512 / AVX2 / NEON
  vector accumulators.
"""

from __future__ import annotations

from .apply import (
    _detect_gemm_structure as _detect_gemm_structure,
)
from .apply import (
    _resolve_array_name as _resolve_array_name,
)
from .apply import (
    _resolve_scope_inames as _resolve_scope_inames,
)
from .apply import (
    _resolve_tile_tuple as _resolve_tile_tuple,
)
from .apply import (
    apply_panel_pack,
)
from .codegen import (
    _build_blis_packed_tu as _build_blis_packed_tu,
)
from .codegen import (
    _c_dim_expr as _c_dim_expr,
)
from .codegen import (
    _default_micro_tile as _default_micro_tile,
)
from .codegen import (
    _detect_host_simd_bits as _detect_host_simd_bits,
)
from .codegen import (
    _emit_blis_driver_c as _emit_blis_driver_c,
)
from .codegen import (
    _emit_blis_microkernel_c as _emit_blis_microkernel_c,
)
from .codegen import (
    _emit_tls_buffer_c as _emit_tls_buffer_c,
)
from .verify import (
    _VALID_OMP_SCHEDULES as _VALID_OMP_SCHEDULES,
)
from .verify import (
    PackProof,
    PanelPackSpec,
    verify_packing_map,
    verify_panel_packing_isl,
)
from .verify import (
    _check_positive_int as _check_positive_int,
)
from .verify import (
    _GemmSpec as _GemmSpec,
)
from .verify import (
    _isl_sample_str as _isl_sample_str,
)

__all__ = [
    "PackProof",
    "PanelPackSpec",
    "apply_panel_pack",
    "verify_packing_map",
    "verify_panel_packing_isl",
]
