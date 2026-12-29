"""Structured Loopty IR (Term) recognition for WebAssembly SIMD128 lowerings.

Recognizes dense GELU, tanh, per-row int8 quantization, LayerNorm+quantization,
and int8-embedding+LayerNorm+quantization kernels directly from the Loopty
:class:`~loopty.ir.term.Term` before C code is emitted (#921).
"""

from __future__ import annotations

from .emit import (  # noqa: F401
    _C_PARAM_NAME_RE,
    _C_SIG_RE,
    _extract_c_param_names,
    _row_ptr,
    emit_recognized_wasm_body,
    replace_c_function_body,
)
from .exprs import (  # noqa: F401
    _GELU_CUBIC_COEFF,
    _GELU_SQRT_2_OVER_PI,
    WasmLoweringMatch,
    _arr_shape_1d,
    _arr_shape_2d,
    _as_float,
    _call_name,
    _dim_str,
    _flatten_prod,
    _flatten_sum,
    _is_close,
    _is_dense_term,
    _is_neg_of,
    _is_one,
    _is_scalar_f32,
    _is_sub_1d,
    _is_sub_2d,
    _is_zero,
    _match_abs,
    _match_clamp_127,
    _match_cube,
    _match_diff,
    _match_gelu_expr,
    _same_expr,
    _subscript_parts,
    _unwrap_cast,
    _var_name,
)
from .matchers import (  # noqa: F401
    _match_layernorm_body,
    _match_quant_tail,
    _try_elementwise_gelu_or_tanh,
    _try_embedding_layernorm_quant,
    _try_gelu_quant_row,
    _try_layernorm_quant,
    _try_quant_row_i8,
    recognize_wasm_lowering,
)

__all__ = [
    "WasmLoweringMatch",
    "emit_recognized_wasm_body",
    "recognize_wasm_lowering",
    "replace_c_function_body",
]
