# SPDX-License-Identifier: MIT
"""Expression lowering and type coercion mixin for ``_ASTToLIRLowerer``."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I32,
    I64,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRForeignCall,
    LIRKernel,
    LIRKernelCall,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRType,
    LIRUnary,
    LIRVar,
)

if TYPE_CHECKING:
    from .detect import LIRLoweredKernel
    from .types import _BufMeta


class _ExprLoweringMixin:
    """Expression lowering and type coercion methods mixed into ``_ASTToLIRLowerer``."""

    if TYPE_CHECKING:
        ns: dict[str, Any]
        const_values: dict[str, Any]
        _present_optional_arrays: frozenset[str]
        vars_scope: dict[str, LIRType]
        bufs_scope: dict[str, _BufMeta]

        def _fresh(self, stem: str) -> str: ...
        def _resolve_callee_kernel(self, func_expr: ast.AST) -> Any | None: ...
        def _lower_callee(
            self,
            callee: Any,
            *,
            out_param: tuple[str, LIRType, tuple[LIRExpr, ...]] | None = None,
        ) -> LIRLoweredKernel: ...
        def _bind_callee_args(
            self,
            callee: Any,
            callee_lir: LIRKernel,
            call_node: ast.Call,
            pre: list[LIRStmt],
            *,
            extra_out_buf: str | None = None,
        ) -> tuple[LIRExpr | str, ...]: ...

    def _eval_static_const(self, node: ast.AST) -> tuple[bool, Any]:
        """Evaluate ``node`` at lowering time using ``Const`` / ``Optional[Arr]``."""
        if not self.const_values and not self._present_optional_arrays:
            return False, None
        return self._eval_static_expr(node)

    def _eval_static_expr(self, node: ast.AST) -> tuple[bool, Any]:
        if isinstance(node, ast.Constant):
            return True, node.value
        if isinstance(node, ast.Name):
            if node.id in self.const_values:
                return True, self.const_values[node.id]
            return False, None
        if isinstance(node, ast.UnaryOp):
            ok, val = self._eval_static_expr(node.operand)
            if not ok:
                return False, None
            if isinstance(node.op, ast.Not):
                return True, not val
            if isinstance(node.op, ast.USub):
                return True, -val
            if isinstance(node.op, ast.UAdd):
                return True, +val
            return False, None
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                all_const = True
                last: Any = True
                for v in node.values:
                    ok, val = self._eval_static_expr(v)
                    if ok:
                        if not val:
                            return True, False
                        last = val
                    else:
                        all_const = False
                return (True, bool(last)) if all_const else (False, None)
            if isinstance(node.op, ast.Or):
                all_const = True
                last = False
                for v in node.values:
                    ok, val = self._eval_static_expr(v)
                    if ok:
                        if val:
                            return True, True
                        last = val
                    else:
                        all_const = False
                return (True, bool(last)) if all_const else (False, None)
            return False, None
        if isinstance(node, ast.BinOp):
            ok_l, lv = self._eval_static_expr(node.left)
            ok_r, rv = self._eval_static_expr(node.right)
            if not (ok_l and ok_r):
                return False, None
            if isinstance(node.op, ast.Add):
                return True, lv + rv
            if isinstance(node.op, ast.Sub):
                return True, lv - rv
            if isinstance(node.op, ast.Mult):
                return True, lv * rv
            if isinstance(node.op, ast.FloorDiv) and rv != 0:
                return True, lv // rv
            if isinstance(node.op, ast.Mod) and rv != 0:
                return True, lv % rv
            return False, None
        if isinstance(node, ast.Compare):
            # Support `w is None` / `w is not None` for Optional[Arr[...]] params.
            if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
                is_not = isinstance(node.ops[0], ast.IsNot)
                left_n, right_n = node.left, node.comparators[0]
                if (
                    isinstance(left_n, ast.Name)
                    and isinstance(right_n, ast.Constant)
                    and right_n.value is None
                ):
                    if left_n.id in self._present_optional_arrays:
                        return True, is_not
                    if left_n.id in self.const_values:
                        is_none = self.const_values[left_n.id] is None
                        return True, (not is_none) if is_not else is_none
                if (
                    isinstance(right_n, ast.Name)
                    and isinstance(left_n, ast.Constant)
                    and left_n.value is None
                ):
                    if right_n.id in self._present_optional_arrays:
                        return True, is_not
                    if right_n.id in self.const_values:
                        is_none = self.const_values[right_n.id] is None
                        return True, (not is_none) if is_not else is_none
            ok_l, lv = self._eval_static_expr(node.left)
            if not ok_l:
                return False, None
            cur = lv
            for op, comp in zip(node.ops, node.comparators, strict=True):
                ok_r, rv = self._eval_static_expr(comp)
                if not ok_r:
                    return False, None
                if isinstance(op, ast.Is):
                    res = cur is rv
                elif isinstance(op, ast.IsNot):
                    res = cur is not rv
                elif isinstance(op, ast.Eq):
                    res = cur == rv
                elif isinstance(op, ast.NotEq):
                    res = cur != rv
                elif isinstance(op, ast.Lt):
                    res = cur < rv
                elif isinstance(op, ast.LtE):
                    res = cur <= rv
                elif isinstance(op, ast.Gt):
                    res = cur > rv
                elif isinstance(op, ast.GtE):
                    res = cur >= rv
                elif isinstance(op, ast.In):
                    res = cur in rv
                elif isinstance(op, ast.NotIn):
                    res = cur not in rv
                else:
                    return False, None
                if not res:
                    return True, False
                cur = rv
            return True, True
        return False, None

    # -------------------------------------------------------------------
    # Expression Lowering
    # -------------------------------------------------------------------

    def _lower_indices(
        self, slice_node: ast.AST, pre: list[LIRStmt]
    ) -> tuple[LIRExpr, ...]:
        if isinstance(slice_node, ast.Tuple):
            return tuple(
                self._coerce_int(self._lower_expr(elt, pre)) for elt in slice_node.elts
            )
        return (self._coerce_int(self._lower_expr(slice_node, pre)),)

    def _lower_expr(self, node: ast.AST, pre: list[LIRStmt]) -> LIRExpr:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return LIRConst(v, BOOL)
            if isinstance(v, int):
                return LIRConst(v, I64)
            if isinstance(v, float):
                return LIRConst(v, F64)
            if isinstance(v, complex):
                return LIRConst(v, C128)
            raise ValueError(f"Unsupported constant literal {v!r} in @kernel")

        if isinstance(node, ast.Name):
            if node.id in self.vars_scope:
                return LIRVar(node.id, self.vars_scope[node.id])
            if node.id in self.ns:
                val = self.ns[node.id]
                if isinstance(val, bool):
                    return LIRConst(val, BOOL)
                if isinstance(val, int):
                    return LIRConst(val, I64)
                if isinstance(val, float):
                    return LIRConst(val, F64)
                if isinstance(val, complex):
                    return LIRConst(val, C128)
                dim_name = getattr(val, "name", None)
                if isinstance(dim_name, str) and dim_name in self.vars_scope:
                    return LIRVar(dim_name, self.vars_scope[dim_name])
            raise ValueError(f"Undefined variable {node.id!r} in @kernel")

        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in self.bufs_scope
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
            and not isinstance(node.slice.value, bool)
        ):
            bmeta = self.bufs_scope[node.value.value.id]
            ax = node.slice.value
            if -len(bmeta.shape) <= ax < len(bmeta.shape):
                return bmeta.shape[ax]
            raise ValueError(
                f"Axis {ax} out of range for buffer {node.value.value.id!r} "
                f"of rank {len(bmeta.shape)}"
            )

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            bname = node.value.id
            bmeta = self.bufs_scope.get(bname)
            if bmeta is None:
                raise ValueError(f"Subscript of undefined buffer {bname!r}")
            indices = self._lower_indices(node.slice, pre)
            return LIRLoad(
                buffer=bname,
                indices=indices,
                dtype=bmeta.dtype,
                address_space=bmeta.address_space,
            )

        if isinstance(node, ast.Attribute):
            if (
                node.attr == "size"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "dom"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in self.bufs_scope
            ):
                bmeta = self.bufs_scope[node.value.value.id]
                if len(bmeta.shape) == 1:
                    return bmeta.shape[0]
                raise ValueError(
                    f"{node.value.value.id}.dom.size requires a 1D buffer; "
                    f"use {node.value.value.id}.shape[axis] for "
                    f"rank-{len(bmeta.shape)} buffers"
                )
            if node.attr in ("real", "imag"):
                inner = self._lower_expr(node.value, pre)
                if inner.dtype.is_complex:
                    return LIRUnary(node.attr, inner, inner.dtype.component_type)
                return inner if node.attr == "real" else LIRConst(0.0, inner.dtype)
            # Captured module constant like `math.pi` or `np.pi`.
            if isinstance(node.value, ast.Name) and node.value.id in self.ns:
                val = getattr(self.ns[node.value.id], node.attr, None)
                if isinstance(val, (int, float, complex, bool)):
                    return self._lower_expr(ast.Constant(value=val), pre)
            raise ValueError(f"Unsupported attribute access: {ast.dump(node)}")

        if isinstance(node, ast.UnaryOp):
            operand = self._lower_expr(node.operand, pre)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return LIRUnary("-", operand, operand.dtype)
            if isinstance(node.op, ast.Not):
                return LIRUnary("!", self._coerce_bool(operand), BOOL)
            raise ValueError(f"Unsupported unary op: {type(node.op)}")

        if isinstance(node, ast.BinOp):
            return self._lower_binop(node, pre)

        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            op = "&&" if is_and else "||"
            eval_const = getattr(self, "_eval_static_const", None)
            kept: list[ast.expr] = []
            for v in node.values:
                if callable(eval_const):
                    ok, val = eval_const(v)
                    if ok:
                        bval = bool(val)
                        if is_and and not bval:
                            return LIRConst(False, BOOL)
                        if (not is_and) and bval:
                            return LIRConst(True, BOOL)
                        continue
                kept.append(v)
            if not kept:
                return LIRConst(is_and, BOOL)
            acc = self._coerce_bool(self._lower_expr(kept[0], pre))
            for v in kept[1:]:
                rhs_b = self._coerce_bool(self._lower_expr(v, pre))
                acc = LIRBinary(op, acc, rhs_b, BOOL)
            return acc

        if isinstance(node, ast.Compare):
            return self._lower_compare(node, pre)

        if isinstance(node, ast.IfExp):
            eval_const = getattr(self, "_eval_static_const", None)
            if callable(eval_const):
                ok, val = eval_const(node.test)
                if ok:
                    return self._lower_expr(
                        node.body if bool(val) else node.orelse, pre
                    )
            cond = self._coerce_bool(self._lower_expr(node.test, pre))
            tval = self._lower_expr(node.body, pre)
            eval_ = self._lower_expr(node.orelse, pre)
            common = self._promote_type(tval.dtype, eval_.dtype)
            return LIRSelect(
                cond,
                self._coerce_to(tval, common),
                self._coerce_to(eval_, common),
                common,
            )

        if isinstance(node, ast.Call):
            return self._lower_call_expr(node, pre)

        raise ValueError(
            f"Unsupported expression in @kernel LIR lowering: {ast.dump(node)}"
        )

    def _lower_binop(self, node: ast.BinOp, pre: list[LIRStmt]) -> LIRExpr:
        left = self._lower_expr(node.left, pre)
        right = self._lower_expr(node.right, pre)

        if isinstance(node.op, ast.Pow):
            if isinstance(right, LIRConst) and right.dtype.is_int and right.value == 2:
                return LIRBinary("*", left, left, left.dtype)
            dt = self._promote_float_type(left.dtype, right.dtype)
            return LIRCall(
                "pow",
                (self._coerce_to(left, dt), self._coerce_to(right, dt)),
                dt,
            )

        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
            ast.LShift: "<<",
            ast.RShift: ">>",
        }
        op = op_map.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported binary op: {type(node.op)}")

        if op == "/":
            if left.dtype.is_complex or right.dtype.is_complex:
                common = self._promote_binop_type(
                    left, right, node.left, node.right
                )
                return LIRBinary(
                    "/",
                    self._coerce_for_complex_op(left, common),
                    self._coerce_for_complex_op(right, common),
                    common,
                )
            dt = self._promote_float_type(left.dtype, right.dtype)
            return LIRBinary(
                "/", self._coerce_to(left, dt), self._coerce_to(right, dt), dt
            )

        common = self._promote_binop_type(left, right, node.left, node.right)
        if op in ("<<", ">>"):
            if not common.is_int:
                raise TypeError(
                    f"Bitwise shift {op!r} requires integer operands, "
                    f"got {left.dtype.scalar} and {right.dtype.scalar}"
                )
            return LIRBinary(
                op,
                self._coerce_to(left, common),
                self._coerce_to(right, common),
                common,
            )
        if op in ("//", "%"):
            if common.is_complex:
                raise TypeError(
                    f"Operator {op!r} is unsupported for complex operands"
                )
            return LIRBinary(
                op,
                self._coerce_to(left, common),
                self._coerce_to(right, common),
                common,
            )
        if common.is_complex:
            return LIRBinary(
                op,
                self._coerce_for_complex_op(left, common),
                self._coerce_for_complex_op(right, common),
                common,
            )
        return LIRBinary(
            op,
            self._coerce_to(left, common),
            self._coerce_to(right, common),
            common,
        )

    def _lower_compare(self, node: ast.Compare, pre: list[LIRStmt]) -> LIRExpr:
        cmp_map = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        cur_left = self._lower_expr(node.left, pre)
        clauses: list[LIRExpr] = []
        for op_node, comp_node in zip(node.ops, node.comparators, strict=True):
            op = cmp_map.get(type(op_node))
            if op is None:
                raise ValueError(f"Unsupported comparison op: {type(op_node)}")
            cur_right = self._lower_expr(comp_node, pre)
            common = self._promote_type(cur_left.dtype, cur_right.dtype)
            clauses.append(
                LIRBinary(
                    op,
                    self._coerce_to(cur_left, common),
                    self._coerce_to(cur_right, common),
                    BOOL,
                )
            )
            cur_left = cur_right
        acc = clauses[0]
        for cl in clauses[1:]:
            acc = LIRBinary("&&", acc, cl, BOOL)
        return acc

    def _lower_call_expr(self, node: ast.Call, pre: list[LIRStmt]) -> LIRExpr:
        # 1. Method call `z.conjugate()`
        if isinstance(node.func, ast.Attribute) and node.func.attr == "conjugate":
            val = self._lower_expr(node.func.value, pre)
            if val.dtype.is_complex:
                return LIRUnary("conj", val, val.dtype)
            return val

        # 2. Sub-`@kernel` scalar-returning call (inner-loop subroutine!).
        callee = self._resolve_callee_kernel(node.func)
        if callee is not None:
            lowered = self._lower_callee(callee)
            if lowered.kernel.return_type is None:
                raise ValueError(
                    f"Sub-kernel {callee.__name__!r} has no return value and cannot "
                    "be used inside an expression"
                )
            call_args = self._bind_callee_args(callee, lowered.kernel, node, pre)
            res_var = self._fresh(f"call_{lowered.kernel.name}")
            ret_dt = lowered.kernel.return_type
            pre.append(
                LIRKernelCall(
                    callee=lowered.kernel.name,
                    args=call_args,
                    result=res_var,
                    result_dtype=ret_dt,
                )
            )
            self.vars_scope[res_var] = ret_dt
            return LIRVar(res_var, ret_dt)

        # 2b. Scalar-returning `@loopty.foreign` call.
        ffunc = self._resolve_foreign_func(node.func)
        if ffunc is not None:
            if ffunc.return_type is None:
                raise ValueError(
                    f"Foreign function {ffunc.name!r} has void return type and "
                    "cannot be used inside an expression"
                )
            fargs = self._bind_foreign_args(ffunc, node, pre)
            res_var = self._fresh(f"ffi_{ffunc.name}")
            ret_dt = ffunc.return_type
            pre.append(
                LIRForeignCall(
                    spec=ffunc,
                    args=fargs,
                    result=res_var,
                    result_dtype=ret_dt,
                )
            )
            self.vars_scope[res_var] = ret_dt
            return LIRVar(res_var, ret_dt)

        # 3. Builtin / math / numpy / CSR intrinsics.
        fname: str | None = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = node.func.attr

        if fname == "csr_find":
            return self._lower_csr_find_call(node, pre)

        args = [self._lower_expr(a, pre) for a in node.args]

        # Generic DType scalar constructor/cast `T(0)` / `T(expr)`.
        if (
            isinstance(node.func, ast.Name)
            and fname in getattr(self, "type_bindings", {})
            and len(args) == 1
        ):
            from .types import _sort_to_lir_type

            target_dt = _sort_to_lir_type(self.type_bindings[fname])
            return self._coerce_to(args[0], target_dt)

        if fname in ("float", "float64"):
            return self._coerce_to(args[0], F64)
        if fname == "float32":
            return self._coerce_to(args[0], F32)
        if fname in ("int", "int64"):
            return self._coerce_to(args[0], I64)
        if fname == "int32":
            return self._coerce_to(args[0], I32)
        if fname in ("complex", "cmplx", "complex128"):
            re_e = self._coerce_to(args[0], F64)
            im_e = (
                self._coerce_to(args[1], F64)
                if len(args) > 1
                else LIRConst(0.0, F64)
            )
            return LIRCall("cmplx", (re_e, im_e), C128)
        if fname == "complex64":
            re_e = self._coerce_to(args[0], F32)
            im_e = (
                self._coerce_to(args[1], F32)
                if len(args) > 1
                else LIRConst(0.0, F32)
            )
            return LIRCall("cmplx", (re_e, im_e), C64)
        if fname == "conj":
            return (
                LIRUnary("conj", args[0], args[0].dtype)
                if args[0].dtype.is_complex
                else args[0]
            )
        if fname in ("real", "creal"):
            return (
                LIRUnary("real", args[0], args[0].dtype.component_type)
                if args[0].dtype.is_complex
                else args[0]
            )
        if fname in ("imag", "cimag"):
            return (
                LIRUnary("imag", args[0], args[0].dtype.component_type)
                if args[0].dtype.is_complex
                else LIRConst(0.0, args[0].dtype)
            )
        if fname in ("abs", "fabs", "cabs"):
            if args[0].dtype.is_complex:
                return LIRUnary("cabs", args[0], args[0].dtype.component_type)
            return LIRCall("abs", (args[0],), args[0].dtype)
        if fname in ("exp", "cexp"):
            if args[0].dtype.is_complex:
                return LIRUnary("cexp", args[0], args[0].dtype)
            dt = F32 if args[0].dtype == F32 else F64
            return LIRCall("exp", (self._coerce_to(args[0], dt),), dt)
        if fname == "cexp_i":
            dt = C64 if args[0].dtype in (F32, C64) else C128
            return LIRUnary("cexp_i", args[0], dt)
        if fname in ("lshift", "rshift") and len(args) == 2:
            op = "<<" if fname == "lshift" else ">>"
            common = self._promote_binop_type(
                args[0], args[1], node.args[0], node.args[1]
            )
            if not common.is_int:
                raise TypeError(
                    f"{fname}() requires integer operands, "
                    f"got {args[0].dtype.scalar} and {args[1].dtype.scalar}"
                )
            return LIRBinary(
                op,
                self._coerce_to(args[0], common),
                self._coerce_to(args[1], common),
                common,
            )
        if fname in ("min", "max") and len(args) == 2:
            common = self._promote_binop_type(
                args[0], args[1], node.args[0], node.args[1]
            )
            return LIRBinary(
                fname,
                self._coerce_to(args[0], common),
                self._coerce_to(args[1], common),
                common,
            )
        if fname in (
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "atan2",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "sqrt",
            "cbrt",
            "exp2",
            "expm1",
            "log",
            "log2",
            "log10",
            "log1p",
            "erf",
            "erfc",
            "floor",
            "ceil",
            "fmin",
            "fmax",
            "fma",
            "hypot",
            "copysign",
            "pow",
        ):
            dt = (
                F32
                if all(a.dtype == F32 for a in args) and args
                else F64
            )
            return LIRCall(fname, tuple(self._coerce_to(a, dt) for a in args), dt)

        raise ValueError(
            f"Unsupported function call {fname!r} in @kernel LIR lowering"
        )

    # -------------------------------------------------------------------
    # Type Coercion Helpers
    # -------------------------------------------------------------------

    def _promote_type(self, a: LIRType, b: LIRType) -> LIRType:
        """Promote two typed LIR operands using exact NumPy ``np.result_type``."""
        import numpy as np

        if a == b:
            return a
        scalar_to_np = {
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
        na = scalar_to_np.get(a.scalar)
        nb = scalar_to_np.get(b.scalar)
        if na is not None and nb is not None:
            return LIRType.from_dtype(np.result_type(na, nb))
        return a

    def _weak_literal_fits(self, ast_node: ast.AST, target: LIRType) -> bool:
        """Return True if ``ast_node`` is a weak Python literal fitting ``target``."""
        if not isinstance(ast_node, ast.Constant):
            return False
        v = ast_node.value
        if type(v) is int:
            if target.is_float or target.is_complex:
                return True
            if target.is_int:
                bits = target.byte_width * 8
                lo = -(1 << (bits - 1)) if target.is_signed else 0
                hi = (1 << (bits - 1)) - 1 if target.is_signed else (1 << bits) - 1
                return lo <= v <= hi
        if type(v) is float and (target.is_float or target.is_complex):
            return True
        if type(v) is complex and target.is_complex:
            return True
        return False

    def _promote_binop_type(
        self,
        left: LIRExpr,
        right: LIRExpr,
        left_ast: ast.AST,
        right_ast: ast.AST,
    ) -> LIRType:
        """Promote binary operands via NEP 50 weak-literals + ``np.result_type``."""
        if left.dtype == right.dtype:
            return left.dtype
        left_weak = isinstance(left_ast, ast.Constant) and type(left_ast.value) in (
            int,
            float,
            complex,
        )
        right_weak = isinstance(right_ast, ast.Constant) and type(right_ast.value) in (
            int,
            float,
            complex,
        )
        if right_weak and not left_weak and self._weak_literal_fits(
            right_ast, left.dtype
        ):
            return left.dtype
        if left_weak and not right_weak and self._weak_literal_fits(
            left_ast, right.dtype
        ):
            return right.dtype
        return self._promote_type(left.dtype, right.dtype)

    def _promote_float_type(self, a: LIRType, b: LIRType) -> LIRType:
        if a == F32 and b == F32:
            return F32
        return F64

    def _coerce_int(self, expr: LIRExpr) -> LIRExpr:
        if expr.dtype == I64:
            return expr
        if isinstance(expr, LIRConst) and isinstance(expr.value, int):
            return LIRConst(int(expr.value), I64)
        return LIRCast(expr, I64)

    def _coerce_bool(self, expr: LIRExpr) -> LIRExpr:
        if expr.dtype == BOOL:
            return expr
        return LIRBinary("!=", expr, LIRConst(0, expr.dtype), BOOL)

    def _coerce_for_complex_op(self, expr: LIRExpr, target: LIRType) -> LIRExpr:
        if expr.dtype == target:
            return expr
        comp = target.component_type
        if expr.dtype == comp:
            return expr
        if expr.dtype.is_complex:
            # Cast complex64 <-> complex128 via component casts.
            re_e = LIRCast(LIRUnary("real", expr, expr.dtype.component_type), comp)
            im_e = LIRCast(LIRUnary("imag", expr, expr.dtype.component_type), comp)
            return LIRCall("cmplx", (re_e, im_e), target)
        return self._coerce_to(expr, comp)

    def _coerce_to(self, expr: LIRExpr, target: LIRType) -> LIRExpr:
        if expr.dtype == target:
            return expr
        if isinstance(expr, LIRConst):
            if target.is_complex and isinstance(expr.value, (int, float, complex)):
                return LIRConst(complex(expr.value), target)
            if target.is_float and isinstance(expr.value, (int, float)):
                return LIRConst(float(expr.value), target)
            if target.is_int and isinstance(expr.value, (int, float)):
                return LIRConst(int(expr.value), target)
            if target.is_bool:
                return LIRConst(bool(expr.value), target)
        if target.is_complex:
            comp = target.component_type
            if expr.dtype.is_complex:
                re_e = LIRCast(LIRUnary("real", expr, expr.dtype.component_type), comp)
                im_e = LIRCast(LIRUnary("imag", expr, expr.dtype.component_type), comp)
                return LIRCall("cmplx", (re_e, im_e), target)
            return LIRCall(
                "cmplx",
                (self._coerce_to(expr, comp), LIRConst(0.0, comp)),
                target,
            )
        return LIRCast(expr, target)
