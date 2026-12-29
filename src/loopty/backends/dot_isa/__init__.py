"""ISA-aware widening integer dot-product IR detection, proofs, and lowering."""

from __future__ import annotations

from .detect import (
    DetectedDot as DetectedDot,
)
from .detect import (
    _collect_term_reductions as _collect_term_reductions,
)
from .detect import (
    _const_acc_bits as _const_acc_bits,
)
from .detect import (
    _detect_batch_row_iname as _detect_batch_row_iname,
)
from .detect import (
    _int_const as _int_const,
)
from .detect import (
    _isl_iname_extent as _isl_iname_extent,
)
from .detect import (
    _linear_offset_in as _linear_offset_in,
)
from .detect import (
    _parse_product_pair as _parse_product_pair,
)
from .detect import (
    _ParsedFactor as _ParsedFactor,
)
from .detect import (
    _unwrap_factor as _unwrap_factor,
)
from .detect import (
    detect_widening_dots as detect_widening_dots,
)
from .emitters import (
    _AVX2_HSUM_HELPER as _AVX2_HSUM_HELPER,
)
from .emitters import (
    _default_helper_name as _default_helper_name,
)
from .emitters import (
    _emit_arm_neon as _emit_arm_neon,
)
from .emitters import (
    _emit_cuda_dp4a as _emit_cuda_dp4a,
)
from .emitters import (
    _emit_wasm_relaxed_simd as _emit_wasm_relaxed_simd,
)
from .emitters import (
    _emit_wasm_simd128 as _emit_wasm_simd128,
)
from .emitters import (
    _emit_x86_avx2 as _emit_x86_avx2,
)
from .emitters import (
    _emit_x86_avx512_vnni as _emit_x86_avx512_vnni,
)
from .emitters import (
    _emit_x86_avx_vnni as _emit_x86_avx_vnni,
)
from .emitters import (
    emit_isa_dot_helper as emit_isa_dot_helper,
)
from .lowering import (
    WideningDotLowering as WideningDotLowering,
)
from .lowering import (
    _default_isa_for_source as _default_isa_for_source,
)
from .lowering import (
    lower_widening_dot as lower_widening_dot,
)
from .spec import (
    _ISA_ALIASES as _ISA_ALIASES,
)
from .spec import (
    _U7_REQUIRED_ISAS as _U7_REQUIRED_ISAS,
)
from .spec import (
    SUPPORTED_ISAS as SUPPORTED_ISAS,
)
from .spec import (
    DotSpec as DotSpec,
)
from .spec import (
    _assert_obligations_decided as _assert_obligations_decided,
)
from .spec import (
    _normalize_isa as _normalize_isa,
)
from .spec import (
    _worst_product_extremes as _worst_product_extremes,
)
from .spec import (
    check_dot_obligations as check_dot_obligations,
)
from .spec import (
    longest_sum as longest_sum,
)
from .spec import (
    range_for_type as range_for_type,
)

__all__ = [
    "SUPPORTED_ISAS",
    "DetectedDot",
    "DotSpec",
    "WideningDotLowering",
    "check_dot_obligations",
    "detect_widening_dots",
    "emit_isa_dot_helper",
    "longest_sum",
    "lower_widening_dot",
    "range_for_type",
]
