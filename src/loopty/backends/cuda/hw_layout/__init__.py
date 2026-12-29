"""Formal verification primitives for GPU hardware layouts and async TMA rings.

Pure-Python decision procedures (zero dependencies beyond :mod:`lanky.ledger`):
1. CuTe-style XOR shared-memory swizzles (:class:`SwizzleSpec`,
   :func:`check_swizzle_bijection`, :func:`analyze_bank_conflicts`,
   :func:`recommend_swizzle`).
2. Warp/warpgroup MMA fragment partitions (:class:`FragmentLayout`,
   :func:`verify_mma_fragment_partition`, :func:`lane_coords`, :func:`owner_of`).
3. Warp-specialized async TMA / ``mbarrier`` circular ring protocols
   (:class:`WarpGroupRingSpec`, :func:`verify_tma_ring_protocol`).
"""

from __future__ import annotations

from .common import (  # noqa: F401
    DECIDED_BY,
    _is_power_of_two,
    _log2_exact,
    _make_fact,
    _validate_int,
    _validate_nonneg_int,
    _validate_pos_int,
)
from .fragments import (  # noqa: F401
    DMMA_M8N8K4_F64,
    MMA_LAYOUTS,
    MMA_M16N8K16_F16,
    WGMMA_M64N64K16_F16,
    WGMMA_M64N128K16_F16,
    FragmentLayout,
    FragmentPartitionProof,
    _build_dmma_m8n8k4_f64,
    _build_mma_m16n8k16_f16,
    _build_wgmma_m64nNk16_f16,
    _operand_table,
    _quad_a_coords,
    _verify_grid_bijection,
    dmma_m8n8k4_f64,
    lane_coords,
    mma_m16n8k16_f16,
    owner_of,
    verify_mma_fragment_partition,
    wgmma_m64n64k16_f16,
    wgmma_m64n128k16_f16,
)
from .ring import (  # noqa: F401
    RingProtocolProof,
    WarpGroupRingSpec,
    _reconstruct_trace,
    _RingState,
    _set_idx,
    verify_tma_ring_protocol,
)
from .swizzle import (  # noqa: F401
    BankConflictReport,
    SwizzleProof,
    SwizzleSpec,
    _check_finite_closure,
    _find_non_involution_witness,
    _record_wave_conflicts,
    analyze_bank_conflicts,
    check_swizzle_bijection,
    recommend_swizzle,
)

__all__ = [
    "DECIDED_BY",
    "DMMA_M8N8K4_F64",
    "MMA_LAYOUTS",
    "MMA_M16N8K16_F16",
    "WGMMA_M64N64K16_F16",
    "WGMMA_M64N128K16_F16",
    "BankConflictReport",
    "FragmentLayout",
    "FragmentPartitionProof",
    "RingProtocolProof",
    "SwizzleProof",
    "SwizzleSpec",
    "WarpGroupRingSpec",
    "analyze_bank_conflicts",
    "check_swizzle_bijection",
    "dmma_m8n8k4_f64",
    "lane_coords",
    "mma_m16n8k16_f16",
    "owner_of",
    "recommend_swizzle",
    "verify_mma_fragment_partition",
    "verify_tma_ring_protocol",
    "wgmma_m64n64k16_f16",
    "wgmma_m64n128k16_f16",
]
