# SPDX-License-Identifier: MIT
"""Sub-``@kernel`` call and array-allocation lowering mixin for ``_ASTToLIRLowerer``."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    F64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBufferSlice,
    LIRConst,
    LIRExpr,
    LIRForeignCall,
    LIRKernel,
    LIRKernelCall,
    LIRStmt,
    LIRType,
    LIRVar,
)

from .types import _axis_expr_to_lir, _BufMeta, _sort_to_lir_type

if TYPE_CHECKING:
    from .detect import LIRLoweredKernel


class _CallLoweringMixin:
    """Sub-kernel call and array-allocation lowering methods."""

    if TYPE_CHECKING:
        ns: dict[str, Any]
        vars_scope: dict[str, LIRType]
        bufs_scope: dict[str, _BufMeta]
        callees: dict[str, LIRKernel]
        stage_callees: list[tuple[str, str]]
        body_local_names: list[str]

        def _lower_expr(self, node: ast.AST, pre: list[LIRStmt]) -> LIRExpr: ...
        def _coerce_int(self, expr: LIRExpr) -> LIRExpr: ...
        def _coerce_to(self, expr: LIRExpr, target: LIRType) -> LIRExpr: ...

    # -------------------------------------------------------------------
    # Foreign FFI Call Lowering (@loopty.foreign -> LIRForeignCall)
    # -------------------------------------------------------------------

    def _lower_foreign_buffer_arg(
        self,
        node: ast.AST,
        pre: list[LIRStmt],
        fname: str,
        pname: str,
    ) -> str | LIRBufferSlice:
        if isinstance(node, ast.Name) and node.id in self.bufs_scope:
            return node.id
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            bname = node.value.id
            if bname not in self.bufs_scope:
                raise ValueError(
                    f"Foreign call {fname!r} buffer arg {pname!r} references "
                    f"undefined buffer {bname!r}"
                )
            sl = node.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            leading: list[LIRExpr] = []
            saw_slice = False
            for elt in elts:
                if isinstance(elt, ast.Slice):
                    if (
                        elt.lower is not None
                        or elt.upper is not None
                        or elt.step is not None
                    ):
                        raise ValueError(
                            f"Foreign call {fname!r} buffer arg {pname!r}: only "
                            "full trailing `:` slices are supported"
                        )
                    saw_slice = True
                else:
                    if saw_slice:
                        raise ValueError(
                            f"Foreign call {fname!r} buffer arg {pname!r}: "
                            "non-contiguous slice after `:` is not supported"
                        )
                    leading.append(self._coerce_int(self._lower_expr(elt, pre)))
            return LIRBufferSlice(buffer=bname, indices=tuple(leading))
        raise ValueError(
            f"Foreign call {fname!r} buffer parameter {pname!r} requires a buffer "
            f"name or leading-axis slice, got {ast.dump(node)}"
        )

    def _bind_foreign_args(
        self,
        ffunc: Any,
        call_node: ast.Call,
        pre: list[LIRStmt],
    ) -> tuple[LIRExpr | str | bytes | LIRBufferSlice, ...]:
        param_names = [p.name for p in ffunc.params]
        bound_ast: dict[str, ast.AST] = {}
        for pos, arg in enumerate(call_node.args):
            if pos < len(param_names):
                bound_ast[param_names[pos]] = arg
        for kw in call_node.keywords:
            if kw.arg is not None:
                bound_ast[kw.arg] = kw.value

        out_args: list[LIRExpr | str | bytes | LIRBufferSlice] = []
        for fparam in ffunc.params:
            if fparam.name not in bound_ast:
                raise ValueError(
                    f"Foreign call {ffunc.name!r} missing required argument "
                    f"{fparam.name!r}"
                )
            anode = bound_ast[fparam.name]
            if fparam.is_buffer:
                out_args.append(
                    self._lower_foreign_buffer_arg(anode, pre, ffunc.name, fparam.name)
                )
            elif fparam.is_char:
                if (
                    isinstance(anode, ast.Constant)
                    and isinstance(anode.value, str)
                    and len(anode.value) == 1
                ):
                    out_args.append(anode.value.encode("ascii"))
                elif (
                    isinstance(anode, ast.Constant)
                    and isinstance(anode.value, bytes)
                    and len(anode.value) == 1
                ):
                    out_args.append(anode.value)
                else:
                    out_args.append(self._coerce_int(self._lower_expr(anode, pre)))
            else:
                val = self._lower_expr(anode, pre)
                out_args.append(self._coerce_to(val, fparam.dtype))
        return tuple(out_args)

    def _lower_foreign_call_stmt(
        self,
        ffunc: Any,
        call_node: ast.Call,
        *,
        result: str | None = None,
    ) -> list[LIRStmt]:
        pre: list[LIRStmt] = []
        fargs = self._bind_foreign_args(ffunc, call_node, pre)
        stmt = LIRForeignCall(
            spec=ffunc,
            args=fargs,
            result=result,
            result_dtype=ffunc.return_type if result is not None else None,
        )
        return [*pre, stmt]

    # -------------------------------------------------------------------
    # Sub-@kernel Call Lowering
    # -------------------------------------------------------------------

    def _callee_returns_array(self, callee: Any) -> bool:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        ret = getattr(callee, "annotations", {}).get("return")
        return isinstance(ret, (ArrSpec, ArrType))

    def _lower_callee(
        self,
        callee: Any,
        *,
        out_param: tuple[str, LIRType, tuple[LIRExpr, ...]] | None = None,
    ) -> LIRLoweredKernel:
        from .detect import LIRLoweredKernel
        from .lowerer import lower_kernel_ast_to_lir

        if isinstance(callee, LIRKernel):
            self.callees[callee.name] = callee
            return LIRLoweredKernel(kernel=callee)

        # Void/out-parameter polyhedral @kernel callees (using reduce_sum, Where,
        # etc.) lower cleanly through Term -> lower_term_to_lir. Scalar- or
        # array-returning callees (term.result is not None) must lower via
        # lower_kernel_ast_to_lir so their return_type is preserved.
        if (
            out_param is None
            and not getattr(callee, "non_polyhedral", False)
            and hasattr(callee, "term")
        ):
            try:
                from loopty.ir.lir import lower_term_to_lir

                callee_term = callee.term
                if callee_term.result is None:
                    lir_knl = lower_term_to_lir(callee_term)
                    self.callees[lir_knl.name] = lir_knl
                    return LIRLoweredKernel(kernel=lir_knl)
            except Exception:  # noqa: BLE001
                pass

        if out_param is None:
            cached = getattr(callee, "_lir_lowered_cache", None)
            if isinstance(cached, LIRLoweredKernel):
                lowered = cached
            else:
                lowered = lower_kernel_ast_to_lir(callee)
                if hasattr(callee, "_lir_lowered_cache"):
                    callee._lir_lowered_cache = lowered
        else:
            lowered = lower_kernel_ast_to_lir(
                callee, out_param_for_array_return=out_param
            )
        for sub in lowered.callees:
            self.callees.setdefault(sub.name, sub)
        self.callees[lowered.kernel.name] = lowered.kernel
        return lowered

    @staticmethod
    def _callee_const_param_names(callee: Any) -> set[str]:
        """Return parameter names bound/specialized away as ``Const[...]``."""
        from loopty.ir.specialize import ConstSpec

        const_names: set[str] = set()
        raw_consts = getattr(callee, "_const_values", None)
        if isinstance(raw_consts, Mapping):
            const_names.update(raw_consts.keys())
        eff_const_fn = getattr(callee, "_effective_const_values", None)
        if callable(eff_const_fn):
            try:
                const_names.update(eff_const_fn().keys())
            except Exception:  # noqa: BLE001
                pass
        raw_anns = getattr(callee, "annotations", None)
        if isinstance(raw_anns, Mapping):
            for pname, ann in raw_anns.items():
                if isinstance(ann, ConstSpec):
                    const_names.add(pname)
        return const_names

    @classmethod
    def _callee_py_param_names(
        cls, callee: Any, n_pos_args: int | None = None
    ) -> list[str]:
        """Return positional param names of ``callee``, omitting ``Const`` params."""
        if isinstance(callee, LIRKernel):
            return [p.name for p in callee.params]
        sig = inspect.signature(callee.fn)
        all_names = list(sig.parameters.keys())
        const_names = cls._callee_const_param_names(callee)
        if not const_names:
            return all_names
        non_const_names = [nm for nm in all_names if nm not in const_names]
        if (
            n_pos_args is not None
            and len(non_const_names) < n_pos_args <= len(all_names)
        ):
            return all_names
        return non_const_names

    def _bind_callee_args(
        self,
        callee: Any,
        callee_lir: LIRKernel,
        call_node: ast.Call,
        pre: list[LIRStmt],
        *,
        extra_out_buf: str | None = None,
    ) -> tuple[LIRExpr | str | LIRBufferSlice, ...]:
        py_param_names = self._callee_py_param_names(callee, len(call_node.args))
        bound_ast: dict[str, ast.AST] = {}
        for pos, arg in enumerate(call_node.args):
            if pos < len(py_param_names):
                bound_ast[py_param_names[pos]] = arg
        for kw in call_node.keywords:
            if kw.arg is not None:
                bound_ast[kw.arg] = kw.value

        # Collect passed buffer shapes to infer implicit size parameters.
        inferred_sizes: dict[str, LIRExpr] = {}
        passed_bufs: dict[str, _BufMeta] = {}
        for p in callee_lir.params:
            if not p.is_buffer:
                continue
            if p.name in bound_ast and isinstance(bound_ast[p.name], ast.Name):
                bname = bound_ast[p.name].id
                if bname in self.bufs_scope:
                    passed_bufs[p.name] = self.bufs_scope[bname]
                    for ax, dim_expr in enumerate(p.shape):
                        if (
                            isinstance(dim_expr, LIRVar)
                            and ax < len(self.bufs_scope[bname].shape)
                        ):
                            inferred_sizes.setdefault(
                                dim_expr.name, self.bufs_scope[bname].shape[ax]
                            )

        args_out: list[LIRExpr | str | LIRBufferSlice] = []
        for p in callee_lir.params:
            if extra_out_buf is not None and p.name == "__out":
                args_out.append(extra_out_buf)
                continue
            if p.is_buffer:
                node = bound_ast.get(p.name)
                if node is None:
                    raise ValueError(
                        f"Sub-kernel {callee_lir.name!r} missing buffer "
                        f"argument {p.name!r}"
                    )
                args_out.append(
                    self._lower_foreign_buffer_arg(node, pre, callee_lir.name, p.name)
                )
            else:
                if p.name in bound_ast:
                    expr = self._coerce_to(
                        self._lower_expr(bound_ast[p.name], pre), p.dtype
                    )
                    args_out.append(expr)
                elif p.name in inferred_sizes:
                    args_out.append(self._coerce_to(inferred_sizes[p.name], p.dtype))
                elif p.name in self.vars_scope:
                    var_e = LIRVar(p.name, self.vars_scope[p.name])
                    args_out.append(self._coerce_to(var_e, p.dtype))
                else:
                    raise ValueError(
                        f"Sub-kernel {callee_lir.name!r} missing argument {p.name!r}"
                    )
        return tuple(args_out)

    def _lower_void_subkernel_call(
        self,
        callee: Any,
        call_node: ast.Call,
        *,
        top_level: bool,
    ) -> list[LIRStmt]:
        lowered = self._lower_callee(callee)
        pre: list[LIRStmt] = []
        call_args = self._bind_callee_args(callee, lowered.kernel, call_node, pre)
        call_stmt = LIRKernelCall(
            callee=lowered.kernel.name,
            args=call_args,
            is_outlined_region=False,
        )
        if top_level:
            stage_name = self._unique_stage_name(lowered.kernel.name)
            self.stage_callees.append((stage_name, lowered.kernel.name))
            return [
                *pre,
                LIRAffineRegion(
                    name=stage_name,
                    body=(call_stmt,),
                    anchor_kind="callee",
                ),
            ]
        return [*pre, call_stmt]

    def _lower_array_returning_call(
        self,
        target_name: str,
        callee: Any,
        call_node: ast.Call,
        *,
        top_level: bool,
    ) -> list[LIRStmt]:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        ret_ann = getattr(callee, "annotations", {}).get("return")
        assert isinstance(ret_ann, (ArrSpec, ArrType))
        ret_dt = _sort_to_lir_type(ret_ann.dtype)
        ret_size_refs: set[str] = set()
        ret_shape_callee = tuple(
            _axis_expr_to_lir(ax, ret_size_refs) for ax in ret_ann.axes
        )
        lowered = self._lower_callee(
            callee, out_param=("__out", ret_dt, ret_shape_callee)
        )
        pre: list[LIRStmt] = []

        # Map callee shape vars to caller expressions via passed arguments.
        py_params = self._callee_py_param_names(callee, len(call_node.args))
        callee_arg_types = dict(getattr(callee, "arg_types", {}))
        subst_map: dict[str, LIRExpr] = {}
        bound_shape_args: list[tuple[str, ast.AST]] = [
            (py_params[pos], arg)
            for pos, arg in enumerate(call_node.args)
            if pos < len(py_params)
        ]
        bound_shape_args.extend(
            (kw.arg, kw.value) for kw in call_node.keywords if kw.arg is not None
        )
        for pname, arg in bound_shape_args:
            if isinstance(arg, ast.Name) and arg.id in self.bufs_scope:
                caller_shape = self.bufs_scope[arg.id].shape
                ctyp = callee_arg_types.get(pname)
                if isinstance(ctyp, (ArrType, ArrSpec)):
                    for ax, cax in enumerate(ctyp.axes):
                        sv: set[str] = set()
                        cexpr = _axis_expr_to_lir(cax, sv)
                        if isinstance(cexpr, LIRVar) and ax < len(caller_shape):
                            subst_map[cexpr.name] = caller_shape[ax]
            else:
                subst_map[pname] = self._coerce_int(self._lower_expr(arg, pre))

        caller_shape = tuple(
            subst_map.get(d.name, d) if isinstance(d, LIRVar) else d
            for d in ret_shape_callee
        )

        out_stmts: list[LIRStmt] = list(pre)
        if target_name not in self.bufs_scope:
            self.bufs_scope[target_name] = _BufMeta(
                name=target_name,
                dtype=ret_dt,
                shape=caller_shape,
                address_space=AddressSpace.PRIVATE,
                readonly=False,
            )
            self.body_local_names.append(target_name)
            out_stmts.append(
                LIRAlloc(
                    name=target_name,
                    dtype=ret_dt,
                    shape=caller_shape,
                    address_space=AddressSpace.PRIVATE,
                )
            )

        call_args = self._bind_callee_args(
            callee, lowered.kernel, call_node, out_stmts, extra_out_buf=target_name
        )
        call_stmt = LIRKernelCall(
            callee=lowered.kernel.name,
            args=call_args,
            is_outlined_region=False,
        )
        if top_level:
            stage_name = self._unique_stage_name(lowered.kernel.name)
            self.stage_callees.append((stage_name, lowered.kernel.name))
            out_stmts.append(
                LIRAffineRegion(
                    name=stage_name,
                    body=(call_stmt,),
                    anchor_kind="callee",
                )
            )
        else:
            out_stmts.append(call_stmt)
        return out_stmts

    def _unique_stage_name(self, base: str) -> str:
        existing = {s for s, _ in self.stage_callees}
        if base not in existing:
            return base
        idx = 2
        while f"{base}_{idx}" in existing:
            idx += 1
        return f"{base}_{idx}"

    def _lower_scratch_dim(self, dim_node: ast.AST, pre: list[LIRStmt]) -> LIRExpr:
        """Lower one dimension entry in ``local_scratch`` (``n`` or ``Fin[n]``)."""
        if (
            isinstance(dim_node, ast.Subscript)
            and isinstance(dim_node.value, ast.Name)
            and dim_node.value.id == "Fin"
        ):
            return self._coerce_int(self._lower_expr(dim_node.slice, pre))
        return self._coerce_int(self._lower_expr(dim_node, pre))

    def _try_lower_array_alloc(
        self, name: str, value: ast.AST, pre: list[LIRStmt]
    ) -> LIRAlloc | None:
        if not isinstance(value, ast.Call):
            return None
        # Support thread-private `local_scratch(shape, dtype=..., init=...)`
        # (and `loopty.local_scratch(...)` / `scratch(...)`).
        callee_name: str | None = None
        if isinstance(value.func, ast.Name):
            callee_name = value.func.id
        elif isinstance(value.func, ast.Attribute):
            callee_name = value.func.attr

        if callee_name in ("local_scratch", "scratch"):
            if not value.args:
                return None
            shape_node = value.args[0]
            if isinstance(shape_node, (ast.Tuple, ast.List)):
                shape = tuple(
                    self._lower_scratch_dim(e, pre) for e in shape_node.elts
                )
            else:
                shape = (self._lower_scratch_dim(shape_node, pre),)
            dtype = F64
            if len(value.args) >= 2:
                dtype = self._resolve_dtype_ast(value.args[1])
            init_kw_present = False
            init_kw_node: ast.AST | None = None
            for kw in value.keywords:
                if kw.arg == "dtype":
                    dtype = self._resolve_dtype_ast(kw.value)
                elif kw.arg == "init":
                    init_kw_present = True
                    init_kw_node = kw.value
            init_val: LIRExpr | None = None
            if init_kw_present:
                if not (
                    isinstance(init_kw_node, ast.Constant)
                    and init_kw_node.value is None
                ):
                    assert init_kw_node is not None
                    init_val = self._coerce_to(
                        self._lower_expr(init_kw_node, pre), dtype
                    )
            else:
                if dtype.is_complex:
                    init_val = LIRConst(0j, dtype)
                elif dtype.is_int:
                    init_val = LIRConst(0, dtype)
                elif dtype.is_bool:
                    init_val = LIRConst(False, dtype)
                else:
                    init_val = LIRConst(0.0, dtype)
            self.bufs_scope[name] = _BufMeta(
                name=name,
                dtype=dtype,
                shape=shape,
                address_space=AddressSpace.PRIVATE,
                readonly=False,
            )
            self.body_local_names.append(name)
            return LIRAlloc(
                name=name,
                dtype=dtype,
                shape=shape,
                address_space=AddressSpace.PRIVATE,
                init=init_val,
            )

        if not isinstance(value.func, ast.Attribute):
            return None
        attr = value.func.attr
        if attr not in ("zeros", "empty", "zeros_like"):
            return None
        if attr == "zeros_like" and len(value.args) == 1 and isinstance(
            value.args[0], ast.Name
        ):
            src = self.bufs_scope.get(value.args[0].id)
            if src is None:
                return None
            shape = src.shape
            dtype = src.dtype
        elif attr in ("zeros", "empty") and value.args:
            shape_node = value.args[0]
            if isinstance(shape_node, (ast.Tuple, ast.List)):
                shape = tuple(
                    self._coerce_int(self._lower_expr(e, pre))
                    for e in shape_node.elts
                )
            else:
                shape = (self._coerce_int(self._lower_expr(shape_node, pre)),)
            dtype = F64
            for kw in value.keywords:
                if kw.arg == "dtype":
                    dtype = self._resolve_dtype_ast(kw.value)
        else:
            return None

        init_val = None
        if attr in ("zeros", "zeros_like"):
            if dtype.is_complex:
                init_val = LIRConst(0j, dtype)
            elif dtype.is_int:
                init_val = LIRConst(0, dtype)
            elif dtype.is_bool:
                init_val = LIRConst(False, dtype)
            else:
                init_val = LIRConst(0.0, dtype)

        self.bufs_scope[name] = _BufMeta(
            name=name,
            dtype=dtype,
            shape=shape,
            address_space=AddressSpace.PRIVATE,
            readonly=False,
        )
        self.body_local_names.append(name)
        return LIRAlloc(
            name=name,
            dtype=dtype,
            shape=shape,
            address_space=AddressSpace.PRIVATE,
            init=init_val,
        )

    def _resolve_dtype_ast(self, node: ast.AST) -> LIRType:
        if isinstance(node, ast.Name):
            if node.id in self.ns:
                val = self.ns[node.id]
                if (
                    getattr(val, "default", None) is not None
                    and type(val).__name__ == "DType"
                ):
                    tb = getattr(self, "type_bindings", {})
                    val = tb.get(val.name, val.default)
                return _sort_to_lir_type(val)
            builtins_map = {
                "float": float,
                "complex": complex,
                "int": int,
                "bool": bool,
                "Real": float,
                "Complex": complex,
                "Int": int,
                "Nat": int,
                "Bool": bool,
            }
            if node.id in builtins_map:
                return _sort_to_lir_type(builtins_map[node.id])
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = self.ns.get(node.value.id)
            if base is not None and hasattr(base, node.attr):
                return _sort_to_lir_type(getattr(base, node.attr))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return LIRType.from_dtype(node.value)
        return F64
