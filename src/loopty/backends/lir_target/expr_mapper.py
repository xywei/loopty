# SPDX-License-Identifier: MIT
"""Direct ``pymbolic`` / ``loopy`` expression to :class:`~loopty.ir.lir.LIRExpr` mapper.

Translates every expression node encountered during ``loopy.generate_code_v2``
directly into strongly typed :mod:`loopty.ir.lir` expression AST nodes with
zero C string intermediate formatting and automatic type promotion so
:func:`~loopty.ir.lir.verify_lir` always passes cleanly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pymbolic.primitives as p
from pymbolic.mapper import Mapper

from loopty.ir.lir import (
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    AddressSpace,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRLoad,
    LIRSelect,
    LIRType,
    LIRUnary,
    LIRVar,
)

if TYPE_CHECKING:
    from loopy.codegen import CodeGenerationState
    from loopy.types import LoopyType

__all__ = [
    "ExpressionToLIRExprMapper",
    "coerce_expr",
    "is_standard_c_contiguous",
    "loopy_aspace_to_lir",
    "loopy_dtype_to_lir",
    "promote_binary_exprs",
    "promote_lir_types",
]


# ---------------------------------------------------------------------------
# Type & Address-Space Conversion Helpers
# ---------------------------------------------------------------------------

_NP_KIND_SIZE_TO_LIR: dict[tuple[str, int], LIRType] = {
    ("b", 1): BOOL,
    ("i", 1): I8,
    ("i", 2): I16,
    ("i", 4): I32,
    ("i", 8): I64,
    ("u", 1): U8,
    ("u", 2): U16,
    ("u", 4): U32,
    ("u", 8): U64,
    ("f", 2): F32,
    ("f", 4): F32,
    ("f", 8): F64,
    ("c", 8): C64,
    ("c", 16): C128,
}

_LIR_SCALAR_TO_NP: dict[str, np.dtype[Any]] = {
    "bool": np.dtype(np.bool_),
    "i8": np.dtype(np.int8),
    "i16": np.dtype(np.int16),
    "i32": np.dtype(np.int32),
    "i64": np.dtype(np.int64),
    "u8": np.dtype(np.uint8),
    "u16": np.dtype(np.uint16),
    "u32": np.dtype(np.uint32),
    "u64": np.dtype(np.uint64),
    "f32": np.dtype(np.float32),
    "f64": np.dtype(np.float64),
    "complex64": np.dtype(np.complex64),
    "complex128": np.dtype(np.complex128),
}

_CMATH_F32_TO_BASE: dict[str, str] = {
    "fabsf": "abs",
    "fabs": "abs",
    "sinf": "sin",
    "cosf": "cos",
    "tanf": "tan",
    "asinf": "asin",
    "acosf": "acos",
    "atanf": "atan",
    "atan2f": "atan2",
    "sinhf": "sinh",
    "coshf": "cosh",
    "tanhf": "tanh",
    "asinhf": "asinh",
    "acoshf": "acosh",
    "atanhf": "atanh",
    "expf": "exp",
    "exp2f": "exp2",
    "expm1f": "expm1",
    "logf": "log",
    "log2f": "log2",
    "log10f": "log10",
    "log1pf": "log1p",
    "sqrtf": "sqrt",
    "cbrtf": "cbrt",
    "ceilf": "ceil",
    "floorf": "floor",
    "rintf": "rint",
    "loopty_rint": "rint",
    "erff": "erf",
    "erfcf": "erfc",
    "fminf": "fmin",
    "fmaxf": "fmax",
    "hypotf": "hypot",
    "fmaf": "fma",
    "powf": "pow",
    "copysignf": "copysign",
}


def loopy_dtype_to_lir(dtype: Any) -> LIRType:
    """Convert a ``loopy`` :class:`LoopyType` / NumPy dtype to :class:`LIRType`."""
    if isinstance(dtype, LIRType):
        return dtype
    # Unwrap AtomicType if present.
    if hasattr(dtype, "dtype") and not isinstance(dtype, np.dtype):
        inner = dtype.dtype
        if inner is not dtype:
            return loopy_dtype_to_lir(inner)
    if hasattr(dtype, "numpy_dtype"):
        np_dt = np.dtype(dtype.numpy_dtype)
    elif isinstance(dtype, np.dtype):
        np_dt = dtype
    else:
        return LIRType.from_dtype(dtype)
    key = (np_dt.kind, np_dt.itemsize)
    if key in _NP_KIND_SIZE_TO_LIR:
        return _NP_KIND_SIZE_TO_LIR[key]
    return LIRType.from_dtype(np_dt)


def loopy_aspace_to_lir(aspace: Any) -> AddressSpace:
    """Convert a ``loopy.AddressSpace`` value to :class:`loopty.ir.lir.AddressSpace`."""
    if isinstance(aspace, AddressSpace):
        return aspace
    from loopy.kernel.data import AddressSpace as LpAddressSpace

    if aspace == LpAddressSpace.GLOBAL:
        return AddressSpace.GLOBAL
    if aspace == LpAddressSpace.LOCAL:
        return AddressSpace.SHARED
    if aspace == LpAddressSpace.PRIVATE:
        return AddressSpace.PRIVATE
    return AddressSpace.GLOBAL


def promote_lir_types(a: LIRType, b: LIRType) -> LIRType:
    """Compute the exact NumPy common :class:`LIRType` for binary operations."""
    if a.scalar == b.scalar:
        return a if a.lanes >= b.lanes else b
    na = _LIR_SCALAR_TO_NP.get(a.scalar)
    nb = _LIR_SCALAR_TO_NP.get(b.scalar)
    if na is not None and nb is not None:
        common = loopy_dtype_to_lir(np.result_type(na, nb))
        lanes = max(a.lanes, b.lanes)
        return common.with_lanes(lanes) if lanes > 1 else common
    return a


def coerce_expr(expr: LIRExpr, target: LIRType) -> LIRExpr:
    """Cast ``expr`` to ``target`` (constant-folding :class:`LIRConst` when safe)."""
    if expr.dtype.scalar == target.scalar:
        return expr
    if isinstance(expr, LIRConst):
        val = expr.value
        if target.is_bool:
            return LIRConst(bool(val), BOOL)
        if target.is_complex:
            if isinstance(val, (int, float, complex)) and not isinstance(val, bool):
                return LIRConst(complex(val), target)
        elif target.is_float:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return LIRConst(float(val), target)
        elif target.is_int:
            if isinstance(val, int) and not isinstance(val, bool):
                return LIRConst(int(val), target)
    return LIRCast(expr, target)


def promote_binary_exprs(
    left: LIRExpr,
    right: LIRExpr,
    *,
    allow_real_complex_mix: bool = False,
) -> tuple[LIRExpr, LIRExpr, LIRType]:
    """Promote ``(left, right)`` to matching scalar types for :class:`LIRBinary`."""
    if left.dtype.scalar == right.dtype.scalar:
        return left, right, left.dtype
    if allow_real_complex_mix and (left.dtype.is_complex != right.dtype.is_complex):
        c_ty = left.dtype if left.dtype.is_complex else right.dtype
        comp_ty = c_ty.component_type
        if left.dtype.is_complex:
            return left, coerce_expr(right, comp_ty), c_ty
        return coerce_expr(left, comp_ty), right, c_ty
    common = promote_lir_types(left.dtype, right.dtype)
    return coerce_expr(left, common), coerce_expr(right, common), common


def is_standard_c_contiguous(ary: Any) -> bool:
    """Return True if a ``loopy`` array has zero offset and standard C strides."""
    from loopy.kernel.array import FixedStrideArrayDimTag
    from loopy.kernel.data import auto
    from pymbolic import expand

    if getattr(ary, "base_storage", None):
        return False
    offset = getattr(ary, "offset", 0)
    if offset not in (0, None, ""):
        return False
    shape = getattr(ary, "shape", None)
    if not isinstance(shape, tuple) or len(shape) == 0:
        return False
    if any(dim is None or dim is auto for dim in shape):
        return False
    dim_tags = getattr(ary, "dim_tags", None)
    if not isinstance(dim_tags, tuple) or len(dim_tags) != len(shape):
        return False
    if not all(isinstance(dt, FixedStrideArrayDimTag) for dt in dim_tags):
        return False

    # Verify strides match row-major product of trailing dimensions.
    running: Any = 1
    for dim, dtag in reversed(list(zip(shape, dim_tags))):
        stride = dtag.stride
        if stride is auto:
            return False
        try:
            diff = expand(stride - running)
        except Exception:
            return False
        if diff != 0:
            return False
        running = expand(running * dim)
    return True


def _type_context_to_lir(type_context: str | None, fallback: LIRType) -> LIRType:
    if type_context == "f":
        return F32
    if type_context == "d":
        return F64
    if type_context == "i":
        return fallback if fallback.is_int else I64
    if type_context == "b":
        return BOOL
    return fallback


# ---------------------------------------------------------------------------
# ExpressionToLIRExprMapper
# ---------------------------------------------------------------------------


class ExpressionToLIRExprMapper(Mapper[LIRExpr, [str | None]]):
    """Map ``pymbolic`` / ``loopy`` expressions directly to :class:`LIRExpr`."""

    def __init__(
        self,
        codegen_state: CodeGenerationState,
        type_inf_mapper: Any | None = None,
        *,
        index_lir_type: LIRType | None = None,
    ) -> None:
        super().__init__()
        self.codegen_state = codegen_state
        self.kernel = codegen_state.kernel
        if type_inf_mapper is None:
            from loopy.type_inference import TypeReader

            type_inf_mapper = TypeReader(
                self.kernel, self.codegen_state.callables_table
            )
        self.type_inf_mapper = type_inf_mapper
        self.index_lir_type = (
            index_lir_type
            if index_lir_type is not None
            else loopy_dtype_to_lir(self.kernel.index_dtype)
        )

    def infer_type(self, expr: Any) -> LoopyType:
        """Infer ``loopy`` type of ``expr`` (required by ``loopy`` callables)."""
        result = self.type_inf_mapper(expr)
        self.codegen_state.seen_dtypes.add(result)
        return result

    def _safe_infer_lir_type(self, expr: Any, fallback: LIRType) -> LIRType:
        try:
            return loopy_dtype_to_lir(self.infer_type(expr))
        except Exception:
            return fallback

    def rec(
        self,
        expr: Any,
        type_context: str | None = None,
        needed_dtype: Any | None = None,
    ) -> LIRExpr:
        if isinstance(
            expr,
            (
                LIRConst,
                LIRVar,
                LIRUnary,
                LIRBinary,
                LIRSelect,
                LIRLoad,
                LIRCall,
                LIRCast,
            ),
        ):
            res: LIRExpr = expr
        else:
            res = super().rec(expr, type_context)
        if needed_dtype is not None:
            res = coerce_expr(res, loopy_dtype_to_lir(needed_dtype))
        return res

    def __call__(
        self,
        expr: Any,
        prec: int | None = None,
        type_context: str | None = None,
        needed_dtype: Any | None = None,
    ) -> LIRExpr:
        del prec  # LIR AST is structured; precedence is irrelevant.
        return self.rec(expr, type_context=type_context, needed_dtype=needed_dtype)

    # {{{ constants & NaN

    def map_constant(self, expr: Any, type_context: str | None = None) -> LIRExpr:
        if isinstance(expr, (bool, np.bool_)):
            return LIRConst(bool(expr), BOOL)
        if isinstance(expr, (complex, np.complexfloating)):
            dt = C64 if isinstance(expr, np.complex64) or type_context == "f" else C128
            return LIRConst(complex(expr), dt)
        if isinstance(expr, np.generic):
            dt = loopy_dtype_to_lir(expr.dtype)
            if dt.is_float:
                return LIRConst(float(expr), dt)
            if dt.is_int:
                return LIRConst(int(expr), dt)
            return LIRConst(expr.item(), dt)
        if isinstance(expr, float):
            if math.isnan(expr) or math.isinf(expr):
                dt = F32 if type_context == "f" else F64
                return LIRConst(float(expr), dt)
            dt = F32 if type_context == "f" else F64
            return LIRConst(float(expr), dt)
        if isinstance(expr, int):
            if type_context == "f":
                return LIRConst(float(expr), F32)
            if type_context == "d":
                return LIRConst(float(expr), F64)
            return LIRConst(int(expr), self.index_lir_type)
        raise TypeError(f"Unsupported constant in LIRTarget: {expr!r} ({type(expr)})")

    def map_nan(self, expr: p.NaN, type_context: str | None = None) -> LIRExpr:
        if expr.data_type is not None:
            dt = loopy_dtype_to_lir(np.dtype(expr.data_type))
            if dt.is_complex:
                return LIRConst(complex(float("nan"), 1.0), dt)
            return LIRConst(float("nan"), dt)
        dt = F32 if type_context == "f" else F64
        return LIRConst(float("nan"), dt)

    # }}}

    # {{{ variables & subscripts

    def _find_array(self, name: str) -> Any:
        if name in self.kernel.arg_dict:
            return self.kernel.arg_dict[name]
        if name in self.kernel.temporary_variables:
            return self.kernel.temporary_variables[name]
        raise KeyError(
            f"Unknown subscripted variable {name!r} in kernel {self.kernel.name!r}"
        )

    def map_variable(
        self, expr: p.Variable, type_context: str | None = None
    ) -> LIRExpr:
        from loopy.kernel.array import ArrayBase
        from loopy.kernel.data import ConstantArg, TemporaryVariable

        name = expr.name
        if name in self.codegen_state.var_subst_map:
            return self.rec(self.codegen_state.var_subst_map[name], type_context)

        if name in self.kernel.all_inames():
            return LIRVar(name, self.index_lir_type)

        if name in self.kernel.arg_dict:
            arg = self.kernel.arg_dict[name]
            dt = loopy_dtype_to_lir(arg.dtype)
            if isinstance(arg, ArrayBase):
                aspace = (
                    AddressSpace.CONSTANT
                    if isinstance(arg, ConstantArg)
                    else loopy_aspace_to_lir(arg.address_space)
                )
                if arg.shape == ():
                    return LIRLoad(
                        name, (LIRConst(0, self.index_lir_type),), dt, aspace
                    )
                # Buffer name referenced directly (e.g. inside SubArrayRef handling).
                return LIRVar(name, dt)
            return LIRVar(name, dt)

        if name in self.kernel.temporary_variables:
            tv: TemporaryVariable = self.kernel.temporary_variables[name]
            dt = loopy_dtype_to_lir(tv.dtype)
            if tv.shape == () and not tv.base_storage:
                return LIRVar(name, dt)
            aspace = loopy_aspace_to_lir(tv.address_space)
            return LIRLoad(name, (LIRConst(0, self.index_lir_type),), dt, aspace)

        mangled = self.kernel.mangle_symbol(self.codegen_state.ast_builder, name)
        if mangled is not None:
            sym_dtype, c_name = mangled
            lir_dt = loopy_dtype_to_lir(sym_dtype)
            if c_name == "NAN":
                return LIRConst(float("nan"), lir_dt)
            if c_name == "INT_MAX":
                return LIRConst((1 << 31) - 1, I32)
            if c_name == "INT_MIN":
                return LIRConst(-(1 << 31), I32)
            return LIRVar(c_name, lir_dt)

        fallback = _type_context_to_lir(type_context, self.index_lir_type)
        return LIRVar(name, self._safe_infer_lir_type(expr, fallback))

    def map_tagged_variable(
        self, expr: Any, type_context: str | None = None
    ) -> LIRExpr:
        return self.map_variable(p.Variable(expr.name), type_context)

    def map_subscript_parts(
        self, expr: p.Subscript | Any
    ) -> tuple[str, tuple[LIRExpr, ...], LIRType, AddressSpace]:
        """Decompose a subscript into ``(buffer_name, indices, elem_dtype, aspace)``."""
        from loopy.kernel.array import get_access_info
        from loopy.kernel.data import ConstantArg, TemporaryVariable
        from loopy.symbolic import (
            ExpressionToAffineConversionError,
            LinearSubscript,
            simplify_using_aff,
        )
        from pymbolic import evaluate
        from pymbolic.mapper import UnsupportedExpressionError

        def _safe_simplify_aff(idx_expr: Any) -> Any:
            try:
                return simplify_using_aff(self.kernel, idx_expr)
            except (UnsupportedExpressionError, ExpressionToAffineConversionError):
                return idx_expr

        if isinstance(expr, LinearSubscript):
            name = expr.aggregate.name
            ary = self._find_array(name)
            dt = loopy_dtype_to_lir(ary.dtype)
            aspace = (
                AddressSpace.CONSTANT
                if isinstance(ary, ConstantArg)
                else loopy_aspace_to_lir(ary.address_space)
            )
            offset = p.Variable(ary.offset) if getattr(ary, "offset", 0) else 0
            idx_expr = self.rec(offset + expr.index, "i", self.index_lir_type)
            return name, (idx_expr,), dt, aspace

        assert isinstance(expr, p.Subscript)
        name = expr.aggregate.name
        ary = self._find_array(name)
        dt = loopy_dtype_to_lir(ary.dtype)
        aspace = (
            AddressSpace.CONSTANT
            if isinstance(ary, ConstantArg)
            else loopy_aspace_to_lir(ary.address_space)
        )

        # Scalar temp accessed with empty index tuple (rare) -> scalar var/store.
        if (
            isinstance(ary, TemporaryVariable)
            and ary.shape == ()
            and not ary.base_storage
        ):
            return name, (), dt, aspace

        index_tuple = tuple(_safe_simplify_aff(idx) for idx in expr.index_tuple)

        if is_standard_c_contiguous(ary):
            lir_indices = tuple(
                self.rec(idx, "i", self.index_lir_type) for idx in index_tuple
            )
            return name, lir_indices, dt, aspace

        # Non-C-contiguous / offset / base_storage -> exact 1D linearized index.
        access_info = get_access_info(
            self.kernel,
            ary,
            index_tuple,
            lambda e: evaluate(e, self.codegen_state.var_subst_map),
            self.codegen_state.vectorization_info,
        )
        buf_name = access_info.array_name
        if not access_info.subscripts:
            if isinstance(ary, TemporaryVariable) and not ary.base_storage:
                return buf_name, (), dt, aspace
            return buf_name, (LIRConst(0, self.index_lir_type),), dt, aspace

        (lin_sub,) = access_info.subscripts
        simplified = _safe_simplify_aff(lin_sub)
        lin_idx = self.rec(simplified, "i", self.index_lir_type)
        return buf_name, (lin_idx,), dt, aspace

    def map_subscript(
        self, expr: p.Subscript, type_context: str | None = None
    ) -> LIRExpr:
        buf_name, indices, dt, aspace = self.map_subscript_parts(expr)
        if not indices:
            return LIRVar(buf_name, dt)
        return LIRLoad(buf_name, indices, dt, aspace)

    def map_linear_subscript(
        self, expr: Any, type_context: str | None = None
    ) -> LIRExpr:
        buf_name, indices, dt, aspace = self.map_subscript_parts(expr)
        return LIRLoad(buf_name, indices, dt, aspace)

    # }}}

    # {{{ arithmetic & algebra

    def _try_match_int_abs(
        self, expr: p.Sum, type_context: str | None
    ) -> LIRExpr | None:
        """Fold ``(x ^ (x >> bits)) + (-1) * (x >> bits)`` back into ``LIRCall('abs')``.

        ``loopty.backends.exprs.lowerer._absolute`` lowers signed-integer
        ``abs(x)`` to that branchless shift-xor idiom for Loopy C, which has
        signed overflow UB on ``INT_MIN`` and hides ``abs`` from L3 readback.
        LIR lowers ``LIRCall('abs', (x,), dt)`` directly to UB-free
        ``loopty_abs_i{8,16,32,64}``.
        """
        if len(expr.children) != 2:
            return None
        c0, c1 = expr.children
        xor_node = None
        neg_node = None
        if isinstance(c0, p.BitwiseXor) and isinstance(c1, p.Product):
            xor_node, neg_node = c0, c1
        elif isinstance(c1, p.BitwiseXor) and isinstance(c0, p.Product):
            xor_node, neg_node = c1, c0
        else:
            return None
        if len(xor_node.children) != 2 or len(neg_node.children) != 2:
            return None
        # Extract the negated shift operand from Product((-1, sign)).
        n0, n1 = neg_node.children
        is_neg1 = lambda v: (  # noqa: E731
            isinstance(v, (int, np.integer))
            and not isinstance(v, (bool, np.bool_))
            and int(v) == -1
        )
        if is_neg1(n0):
            sign_expr = n1
        elif is_neg1(n1):
            sign_expr = n0
        else:
            return None
        if not isinstance(sign_expr, p.RightShift):
            return None
        sh = sign_expr.shift
        if not (
            isinstance(sh, (int, np.integer)) and not isinstance(sh, (bool, np.bool_))
        ):
            return None
        sh_val = int(sh)
        if sh_val not in (7, 15, 31, 63):
            return None
        x0, x1 = xor_node.children
        if x0 == sign_expr and x1 == sign_expr.shiftee:
            target = x1
        elif x1 == sign_expr and x0 == sign_expr.shiftee:
            target = x0
        else:
            return None
        mapped = self.rec(target, type_context)
        if not (mapped.dtype.is_int and mapped.dtype.is_signed):
            return None
        min_shift = {"i8": 7, "i16": 15, "i32": 31, "i64": 63}.get(mapped.dtype.scalar)
        if min_shift is None or sh_val < min_shift:
            return None
        return LIRCall("abs", (mapped,), mapped.dtype)

    _SUB64_INT_SCALARS: frozenset[str] = frozenset({"i8", "i16", "i32", "u8", "u16"})

    def _map_nary_children(
        self, raw_children: Sequence[Any], type_context: str | None
    ) -> list[LIRExpr]:
        """Map n-ary ``Sum``/``Product`` children without gratuitous I64 widening.

        Plain Python ``int`` literals in ``int32`` range default to ``int32`` in
        C99 (matching Loopy and ``read_back``); when paired solely with sub-64-bit
        integers (``i8``/``i16``/``i32``/``u8``/``u16``), keep them ``I32`` rather
        than widening the whole expression to ``I64``.
        """
        is_small_py_int = [
            isinstance(ch, int)
            and not isinstance(ch, (bool, np.generic))
            and -(1 << 31) <= ch < (1 << 31)
            for ch in raw_children
        ]
        mapped = [self.rec(ch, type_context) for ch in raw_children]
        if any(is_small_py_int) and not all(is_small_py_int):
            non_lit_dtypes = [
                m.dtype
                for m, is_lit in zip(mapped, is_small_py_int, strict=True)
                if not is_lit
            ]
            if all(dt.scalar in self._SUB64_INT_SCALARS for dt in non_lit_dtypes):
                mapped = [
                    LIRConst(int(raw), I32) if is_lit else m
                    for raw, m, is_lit in zip(
                        raw_children, mapped, is_small_py_int, strict=True
                    )
                ]
        return mapped

    def map_sum(self, expr: p.Sum, type_context: str | None = None) -> LIRExpr:
        folded_abs = self._try_match_int_abs(expr, type_context)
        if folded_abs is not None:
            return folded_abs
        children = self._map_nary_children(expr.children, type_context)
        if not children:
            return LIRConst(0, _type_context_to_lir(type_context, self.index_lir_type))
        acc = children[0]
        for ch in children[1:]:
            lhs, rhs, dt = promote_binary_exprs(acc, ch, allow_real_complex_mix=True)
            acc = LIRBinary("+", lhs, rhs, dt)
        return acc

    def map_product(self, expr: p.Product, type_context: str | None = None) -> LIRExpr:
        # Clean unary negation for (-1) * x.
        if (
            len(expr.children) == 2
            and isinstance(expr.children[0], (int, float, np.integer, np.floating))
            and not isinstance(expr.children[0], (bool, np.bool_))
            and expr.children[0] == -1
        ):
            inner = self.rec(expr.children[1], type_context)
            return LIRUnary("-", inner, inner.dtype)

        children = self._map_nary_children(expr.children, type_context)
        if not children:
            return LIRConst(1, _type_context_to_lir(type_context, self.index_lir_type))
        acc = children[0]
        for ch in children[1:]:
            lhs, rhs, dt = promote_binary_exprs(acc, ch, allow_real_complex_mix=True)
            acc = LIRBinary("*", lhs, rhs, dt)
        return acc

    def map_quotient(
        self, expr: p.Quotient, type_context: str | None = None
    ) -> LIRExpr:
        num = self.rec(expr.numerator, type_context)
        den = self.rec(expr.denominator, type_context)
        if num.dtype.is_int and den.dtype.is_int:
            if type_context == "f":
                num = coerce_expr(num, F32)
                den = coerce_expr(den, F32)
            else:
                num = coerce_expr(num, F64)
                den = coerce_expr(den, F64)
        lhs, rhs, dt = promote_binary_exprs(num, den, allow_real_complex_mix=True)
        return LIRBinary("/", lhs, rhs, dt)

    def map_floor_div(
        self, expr: p.FloorDiv, type_context: str | None = None
    ) -> LIRExpr:
        num = self.rec(expr.numerator, "i")
        den = self.rec(expr.denominator, "i")
        lhs, rhs, dt = promote_binary_exprs(num, den)
        return LIRBinary("//", lhs, rhs, dt)

    def map_remainder(
        self, expr: p.Remainder, type_context: str | None = None
    ) -> LIRExpr:
        num = self.rec(expr.numerator, "i")
        den = self.rec(expr.denominator, "i")
        lhs, rhs, dt = promote_binary_exprs(num, den)
        return LIRBinary("%", lhs, rhs, dt)

    def map_power(self, expr: p.Power, type_context: str | None = None) -> LIRExpr:
        base = self.rec(expr.base, type_context)
        if isinstance(expr.exponent, (int, np.integer)) and not isinstance(
            expr.exponent, (bool, np.bool_)
        ):
            k = int(expr.exponent)
            if k == 0:
                return coerce_expr(LIRConst(1, I64), base.dtype)
            if k == 1:
                return base
            if k == 2:
                return LIRBinary("*", base, base, base.dtype)
            if k == 3:
                return LIRBinary(
                    "*", LIRBinary("*", base, base, base.dtype), base, base.dtype
                )
        exp = self.rec(expr.exponent, type_context)
        target_dt = (
            base.dtype
            if base.dtype.is_float
            else (exp.dtype if exp.dtype.is_float else F64)
        )
        return LIRBinary(
            "pow",
            coerce_expr(base, target_dt),
            coerce_expr(exp, target_dt),
            target_dt,
        )

    def map_min(self, expr: p.Min, type_context: str | None = None) -> LIRExpr:
        children = [self.rec(ch, type_context) for ch in expr.children]
        acc = children[0]
        for ch in children[1:]:
            lhs, rhs, dt = promote_binary_exprs(acc, ch)
            acc = LIRBinary("min", lhs, rhs, dt)
        return acc

    def map_max(self, expr: p.Max, type_context: str | None = None) -> LIRExpr:
        children = [self.rec(ch, type_context) for ch in expr.children]
        acc = children[0]
        for ch in children[1:]:
            lhs, rhs, dt = promote_binary_exprs(acc, ch)
            acc = LIRBinary("max", lhs, rhs, dt)
        return acc

    # }}}

    # {{{ comparisons, logic, conditionals, casts

    def map_comparison(
        self, expr: p.Comparison, type_context: str | None = None
    ) -> LIRExpr:
        # Comparison operands are numeric/comparable values, never coerced by an
        # enclosing boolean type_context ("b").
        inner_tc = None if type_context == "b" else type_context
        lhs_raw = self.rec(expr.left, inner_tc)
        rhs_raw = self.rec(expr.right, inner_tc)
        lhs, rhs, _ = promote_binary_exprs(lhs_raw, rhs_raw)
        return LIRBinary(expr.operator, lhs, rhs, BOOL)

    def map_logical_not(
        self, expr: p.LogicalNot, type_context: str | None = None
    ) -> LIRExpr:
        child = coerce_expr(self.rec(expr.child, "b"), BOOL)
        return LIRUnary("!", child, BOOL)

    def map_logical_and(
        self, expr: p.LogicalAnd, type_context: str | None = None
    ) -> LIRExpr:
        children = [coerce_expr(self.rec(ch, "b"), BOOL) for ch in expr.children]
        if not children:
            return LIRConst(True, BOOL)
        acc = children[0]
        for ch in children[1:]:
            acc = LIRBinary("&&", acc, ch, BOOL)
        return acc

    def map_logical_or(
        self, expr: p.LogicalOr, type_context: str | None = None
    ) -> LIRExpr:
        children = [coerce_expr(self.rec(ch, "b"), BOOL) for ch in expr.children]
        if not children:
            return LIRConst(False, BOOL)
        acc = children[0]
        for ch in children[1:]:
            acc = LIRBinary("||", acc, ch, BOOL)
        return acc

    def map_bitwise_not(
        self, expr: p.BitwiseNot, type_context: str | None = None
    ) -> LIRExpr:
        child = self.rec(expr.child, "i")
        return LIRUnary("~", child, child.dtype)

    def _map_bitwise_nary(
        self, op: str, children: Sequence[Any], type_context: str | None = None
    ) -> LIRExpr:
        mapped = [self.rec(ch, "i") for ch in children]
        acc = mapped[0]
        for ch in mapped[1:]:
            lhs, rhs, dt = promote_binary_exprs(acc, ch)
            acc = LIRBinary(op, lhs, rhs, dt)
        return acc

    def map_bitwise_and(
        self, expr: p.BitwiseAnd, type_context: str | None = None
    ) -> LIRExpr:
        return self._map_bitwise_nary("&", expr.children, type_context)

    def map_bitwise_or(
        self, expr: p.BitwiseOr, type_context: str | None = None
    ) -> LIRExpr:
        return self._map_bitwise_nary("|", expr.children, type_context)

    def map_bitwise_xor(
        self, expr: p.BitwiseXor, type_context: str | None = None
    ) -> LIRExpr:
        return self._map_bitwise_nary("^", expr.children, type_context)

    def _map_shift(
        self, op: str, raw_shiftee: Any, raw_shift: Any
    ) -> LIRExpr:
        shiftee = self.rec(raw_shiftee, "i")
        shift = self.rec(raw_shift, "i")
        # Weak Python int literals (NEP 50) do not widen a typed integer operand.
        weak_lhs = isinstance(raw_shiftee, int) and not isinstance(
            raw_shiftee, (bool, np.generic)
        )
        weak_rhs = isinstance(raw_shift, int) and not isinstance(
            raw_shift, (bool, np.generic)
        )
        if weak_rhs and not weak_lhs:
            return LIRBinary(op, shiftee, shift, shiftee.dtype)
        if weak_lhs and not weak_rhs and shift.dtype.is_int:
            return LIRBinary(
                op, coerce_expr(shiftee, shift.dtype), shift, shift.dtype
            )
        common = promote_lir_types(shiftee.dtype, shift.dtype)
        if common.is_int:
            return LIRBinary(
                op,
                coerce_expr(shiftee, common),
                coerce_expr(shift, common),
                common,
            )
        return LIRBinary(op, shiftee, shift, shiftee.dtype)

    def map_left_shift(
        self, expr: p.LeftShift, type_context: str | None = None
    ) -> LIRExpr:
        return self._map_shift("<<", expr.shiftee, expr.shift)

    def map_right_shift(
        self, expr: p.RightShift, type_context: str | None = None
    ) -> LIRExpr:
        return self._map_shift(">>", expr.shiftee, expr.shift)

    def map_if(self, expr: p.If, type_context: str | None = None) -> LIRExpr:
        cond = coerce_expr(self.rec(expr.condition, "b"), BOOL)
        then_raw = self.rec(expr.then, type_context)
        else_raw = self.rec(expr.else_, type_context)
        then_val, else_val, res_dt = promote_binary_exprs(then_raw, else_raw)
        return LIRSelect(cond, then_val, else_val, res_dt)

    def map_type_cast(self, expr: Any, type_context: str | None = None) -> LIRExpr:
        target_dt = loopy_dtype_to_lir(expr.type)
        inner = self.rec(expr.child, type_context)
        return coerce_expr(inner, target_dt)

    # }}}

    # {{{ function & intrinsic calls

    def map_call(self, expr: p.Call, type_context: str | None = None) -> LIRExpr:
        from loopy.expression import dtype_to_type_context

        func_name = expr.function.name
        clbl = self.codegen_state.callables_table.get(func_name)
        if clbl is not None:
            arg_id_to_dtype = getattr(clbl, "arg_id_to_dtype", None) or {}
            name_in_target = getattr(clbl, "name_in_target", None) or clbl.name
            ret_lp_dt = arg_id_to_dtype.get(-1)
            ret_dt = (
                loopy_dtype_to_lir(ret_lp_dt)
                if ret_lp_dt is not None
                else self._safe_infer_lir_type(expr, F64)
            )

            lir_args: list[LIRExpr] = []
            for idx, par in enumerate(expr.parameters):
                tgt_lp_dt = arg_id_to_dtype.get(idx)
                if tgt_lp_dt is not None:
                    tc = dtype_to_type_context(self.kernel.target, tgt_lp_dt)
                    lir_args.append(self.rec(par, tc, tgt_lp_dt))
                else:
                    lir_args.append(self.rec(par, type_context))

            # Map loopy/loopty arithmetic & bitwise helpers to native LIRBinary.
            if name_in_target.startswith("lpy_max") and len(lir_args) == 2:
                lhs, rhs, dt = promote_binary_exprs(lir_args[0], lir_args[1])
                return coerce_expr(LIRBinary("max", lhs, rhs, dt), ret_dt)
            if name_in_target.startswith("lpy_min") and len(lir_args) == 2:
                lhs, rhs, dt = promote_binary_exprs(lir_args[0], lir_args[1])
                return coerce_expr(LIRBinary("min", lhs, rhs, dt), ret_dt)
            if name_in_target.startswith("loopty_rshift_") and len(lir_args) == 2:
                shiftee = coerce_expr(lir_args[0], ret_dt)
                return LIRBinary(">>", shiftee, lir_args[1], ret_dt)
            if name_in_target.startswith("loopty_lshift_") and len(lir_args) == 2:
                shiftee = coerce_expr(lir_args[0], ret_dt)
                return LIRBinary("<<", shiftee, lir_args[1], ret_dt)
            if name_in_target.startswith("loopty_floor_div_") and len(lir_args) == 2:
                lhs = coerce_expr(lir_args[0], ret_dt)
                rhs = coerce_expr(lir_args[1], ret_dt)
                return LIRBinary("//", lhs, rhs, ret_dt)
            if name_in_target.startswith("loopty_mod_") and len(lir_args) == 2:
                lhs = coerce_expr(lir_args[0], ret_dt)
                rhs = coerce_expr(lir_args[1], ret_dt)
                return LIRBinary("%", lhs, rhs, ret_dt)
            if name_in_target.startswith("loopty_popcount") and len(lir_args) == 1:
                canon_pc = (
                    "popcount64"
                    if name_in_target.startswith("loopty_popcount64")
                    else (
                        "popcount32"
                        if name_in_target.startswith("loopty_popcount32")
                        else "popcount"
                    )
                )
                return LIRCall(canon_pc, (lir_args[0],), I32)
            if name_in_target.startswith("loopty_clz") and len(lir_args) == 1:
                canon_cz = (
                    "clz64"
                    if name_in_target.startswith("loopty_clz64")
                    else (
                        "clz32"
                        if name_in_target.startswith("loopty_clz32")
                        else "clz"
                    )
                )
                return LIRCall(canon_cz, (lir_args[0],), I32)

            # Normalize CMath f32-suffixed names to LIRCall canonical names
            # (emit_c appends 'f' for F32 automatically).
            if name_in_target in _CMATH_F32_TO_BASE:
                canon = _CMATH_F32_TO_BASE[name_in_target]
                if canon == "pow" and len(lir_args) == 2:
                    lhs, rhs, dt = promote_binary_exprs(lir_args[0], lir_args[1])
                    return coerce_expr(LIRBinary("pow", lhs, rhs, dt), ret_dt)
                return LIRCall(canon, tuple(lir_args), ret_dt)

            # Preserve custom mangled intrinsic / LIR callee symbol verbatim!
            return LIRCall(name_in_target, tuple(lir_args), ret_dt)

        # Fallback for direct unresolved call.
        lir_args = [self.rec(par, type_context) for par in expr.parameters]
        ret_dt = self._safe_infer_lir_type(expr, F64)
        return LIRCall(func_name, tuple(lir_args), ret_dt)

    # }}}
