# SPDX-License-Identifier: MIT
"""Stateful Python AST-to-LIR lowerer and entry point."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from loopty.ir.anchors import SourceAnchors, is_region_with_stmt
from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
    LIRWhile,
    verify_lir,
)

from .calls import _CallLoweringMixin
from .detect import (
    LIRLoweredKernel,
    _get_func_ast_and_anchors,
    _resolve_closure_and_globals,
)
from .exprs import _ExprLoweringMixin
from .types import _axis_expr_to_lir, _BufMeta, _sort_to_lir_type


class _ASTToLIRLowerer(_ExprLoweringMixin, _CallLoweringMixin):
    """Stateful AST walker lowering one ``@kernel`` into an ``LIRKernel``."""

    def __init__(
        self,
        kernel_obj: Any,
        func_node: ast.FunctionDef,
        anchors: SourceAnchors,
        *,
        out_param_for_array_return: tuple[str, LIRType, tuple[LIRExpr, ...]]
        | None = None,
    ) -> None:
        self.kernel_obj = kernel_obj
        self.fn = getattr(kernel_obj, "fn", kernel_obj)
        self.func_node = func_node
        self.anchors = anchors
        self.ns = _resolve_closure_and_globals(self.fn)
        extra_locals = getattr(kernel_obj, "_annotation_locals", None)
        if isinstance(extra_locals, Mapping):
            self.ns.update(extra_locals)
        self.const_values: dict[str, Any] = {}
        eff_const_fn = getattr(kernel_obj, "_effective_const_values", None)
        if callable(eff_const_fn):
            self.const_values = dict(eff_const_fn())
            self.ns.update(self.const_values)
        self.out_param_for_array_return = out_param_for_array_return

        self.vars_scope: dict[str, LIRType] = {}
        self.bufs_scope: dict[str, _BufMeta] = {}
        self.scalar_allocs: set[str] = set()
        self.mutable_scalars: set[str] = set()
        self.callees: dict[str, LIRKernel] = {}
        self.stage_callees: list[tuple[str, str]] = []
        self.body_local_names: list[str] = []
        self._tmp_counter = 0
        self.return_type: LIRType | None = None
        self.returns_array: bool = False
        self.array_return_spec: tuple[LIRType, tuple[LIRExpr, ...]] | None = None

    def _fresh(self, stem: str) -> str:
        while True:
            cand = f"__{stem}_{self._tmp_counter}"
            self._tmp_counter += 1
            if (
                cand not in self.vars_scope
                and cand not in self.bufs_scope
                and cand not in self.scalar_allocs
            ):
                return cand

    def _eval_static_const(self, node: ast.AST) -> tuple[bool, Any]:
        """Evaluate ``node`` at lowering time if it uses only ``Const`` values."""
        if not self.const_values:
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
                last: Any = True
                for v in node.values:
                    ok, val = self._eval_static_expr(v)
                    if not ok:
                        return False, None
                    last = val
                    if not val:
                        return True, val
                return True, last
            if isinstance(node.op, ast.Or):
                last = False
                for v in node.values:
                    ok, val = self._eval_static_expr(v)
                    if not ok:
                        return False, None
                    last = val
                    if val:
                        return True, val
                return True, last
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
            ok_l, lv = self._eval_static_expr(node.left)
            if not ok_l:
                return False, None
            cur = lv
            for op, comp in zip(node.ops, node.comparators, strict=True):
                ok_r, rv = self._eval_static_expr(comp)
                if not ok_r:
                    return False, None
                if isinstance(op, ast.Eq):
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

    def _collect_mutated_buffers(
        self, stmts: Sequence[ast.stmt]
    ) -> set[str]:
        """Conservatively collect buffer names written anywhere in ``stmts``."""
        written: set[str] = set()

        def _scan(node: ast.AST) -> None:
            if isinstance(node, ast.If):
                ok, val = self._eval_static_const(node.test)
                if ok:
                    for sub in node.body if bool(val) else node.orelse:
                        _scan(sub)
                    return
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(
                        tgt.value, ast.Name
                    ):
                        written.add(tgt.value.id)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Subscript) and isinstance(
                    node.target.value, ast.Name
                ):
                    written.add(node.target.value.id)
            elif isinstance(node, ast.Call):
                callee = self._resolve_callee_kernel(node.func)
                if callee is not None:
                    # Any buffer passed to a mutable param of callee is written.
                    callee_written = self._callee_written_params(callee)
                    callee_sig = inspect.signature(callee.fn)
                    param_names = list(callee_sig.parameters.keys())
                    for pos, arg in enumerate(node.args):
                        if (
                            isinstance(arg, ast.Name)
                            and pos < len(param_names)
                            and param_names[pos] in callee_written
                        ):
                            written.add(arg.id)
                    for kw in node.keywords:
                        if (
                            kw.arg in callee_written
                            and isinstance(kw.value, ast.Name)
                        ):
                            written.add(kw.value.id)
                else:
                    ffunc = self._resolve_foreign_func(node.func)
                    if ffunc is not None:
                        wset = set(ffunc.all_writes)
                        pnames = [p.name for p in ffunc.params]
                        for pos, arg in enumerate(node.args):
                            if pos < len(pnames) and pnames[pos] in wset:
                                bnm = self._extract_buffer_arg_name(arg)
                                if bnm is not None:
                                    written.add(bnm)
                        for kw in node.keywords:
                            if kw.arg in wset:
                                bnm = self._extract_buffer_arg_name(kw.value)
                                if bnm is not None:
                                    written.add(bnm)
            for child in ast.iter_child_nodes(node):
                _scan(child)

        for st in stmts:
            _scan(st)
        return written

    def _callee_written_params(self, callee: Any) -> set[str]:
        parsed = _get_func_ast_and_anchors(callee)
        if parsed is None:
            return set(getattr(callee, "arg_types", {}).keys())
        fnode, _, _ = parsed
        written: set[str] = set()
        for node in ast.walk(fnode):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(
                        tgt.value, ast.Name
                    ):
                        written.add(tgt.value.id)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Subscript) and isinstance(
                    node.target.value, ast.Name
                ):
                    written.add(node.target.value.id)
        return written

    def _collect_mutable_scalars(
        self, stmts: Sequence[ast.stmt], param_scalars: set[str]
    ) -> set[str]:
        """Identify scalar locals that are reassigned or conditionally/loop-assigned."""
        assign_counts: dict[str, int] = {p: 1 for p in param_scalars}
        mutable: set[str] = set()

        def _record_target(tgt: ast.AST, in_cf: bool) -> None:
            if isinstance(tgt, ast.Name):
                name = tgt.id
                assign_counts[name] = assign_counts.get(name, 0) + 1
                if in_cf or assign_counts[name] > 1:
                    mutable.add(name)
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                for elt in tgt.elts:
                    _record_target(elt, in_cf)

        def _walk(block: Sequence[ast.stmt], in_cf: bool) -> None:
            for st in block:
                if isinstance(st, ast.Assign):
                    for tgt in st.targets:
                        _record_target(tgt, in_cf)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name):
                        mutable.add(st.target.id)
                        assign_counts[st.target.id] = (
                            assign_counts.get(st.target.id, 0) + 1
                        )
                elif isinstance(st, ast.AnnAssign) and st.value is not None:
                    _record_target(st.target, in_cf)
                elif isinstance(st, ast.For):
                    _walk(st.body, in_cf=True)
                    if st.orelse:
                        _walk(st.orelse, in_cf=True)
                elif isinstance(st, ast.While):
                    _walk(st.body, in_cf=True)
                    if st.orelse:
                        _walk(st.orelse, in_cf=True)
                elif isinstance(st, ast.If):
                    ok, val = self._eval_static_const(st.test)
                    if ok:
                        _walk(st.body if bool(val) else st.orelse, in_cf=in_cf)
                    else:
                        _walk(st.body, in_cf=True)
                        if st.orelse:
                            _walk(st.orelse, in_cf=True)
                elif isinstance(st, ast.With):
                    _walk(st.body, in_cf=in_cf)

        _walk(stmts, in_cf=False)
        return mutable

    @staticmethod
    def _extract_buffer_arg_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id
        return None

    def _resolve_foreign_func(self, func_expr: ast.AST) -> Any | None:
        """If ``func_expr`` refers to a ``ForeignFunc`` (or ``.call``), return it."""
        from loopty.ir.foreign import ForeignFunc

        obj: Any = None
        if isinstance(func_expr, ast.Name):
            obj = self.ns.get(func_expr.id)
        elif isinstance(func_expr, ast.Attribute):
            if func_expr.attr == "call":
                inner = self._resolve_foreign_func(func_expr.value)
                if inner is not None:
                    return inner
            if isinstance(func_expr.value, ast.Name):
                base = self.ns.get(func_expr.value.id)
                if base is not None:
                    obj = getattr(base, func_expr.attr, None)
        return obj if isinstance(obj, ForeignFunc) else None

    def _resolve_callee_kernel(self, func_expr: ast.AST) -> Any | None:
        """If ``func_expr`` refers to a Loopty ``Kernel``, return it."""
        obj: Any = None
        if isinstance(func_expr, ast.Name):
            obj = self.ns.get(func_expr.id)
        elif isinstance(func_expr, ast.Attribute) and isinstance(
            func_expr.value, ast.Name
        ):
            base = self.ns.get(func_expr.value.id)
            if base is not None:
                obj = getattr(base, func_expr.attr, None)
        if obj is not None and type(obj).__name__ == "Kernel" and hasattr(obj, "fn"):
            return obj
        return None

    def lower(self) -> LIRLoweredKernel:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        raw_anns = dict(getattr(self.kernel_obj, "annotations", {}))
        if getattr(self.kernel_obj, "non_polyhedral", False):
            arg_types = dict(raw_anns)
        else:
            arg_types = dict(getattr(self.kernel_obj, "arg_types", {}))
        written_bufs = self._collect_mutated_buffers(self.func_node.body)

        # Check return annotation.
        ret_ann = raw_anns.get("return")
        if ret_ann is not None:
            if isinstance(ret_ann, (ArrSpec, ArrType)):
                self.returns_array = True
                ret_scalar_refs: set[str] = set()
                ret_axes = tuple(
                    _axis_expr_to_lir(ax, ret_scalar_refs)
                    for ax in getattr(ret_ann, "axes", ())
                )
                ret_dt = _sort_to_lir_type(ret_ann.dtype)
                self.array_return_spec = (ret_dt, ret_axes)
            else:
                try:
                    self.return_type = _sort_to_lir_type(ret_ann)
                except Exception:  # noqa: BLE001
                    self.return_type = None

        # Build LIRParams from kernel signature + inferred shape size params.
        sig = inspect.signature(self.fn)
        lir_params: list[LIRParam] = []
        referenced_size_vars: set[str] = set()
        declared_param_names: set[str] = set()
        param_scalars: set[str] = set()

        from loopty.ir.specialize import ConstSpec

        for pname in sig.parameters:
            if pname in self.const_values or isinstance(
                raw_anns.get(pname), ConstSpec
            ):
                continue
            declared_param_names.add(pname)
            typ = arg_types.get(pname, raw_anns.get(pname))
            if isinstance(typ, (ArrType, ArrSpec)):
                dt = _sort_to_lir_type(typ.dtype)
                shape = tuple(
                    _axis_expr_to_lir(ax, referenced_size_vars) for ax in typ.axes
                )
                ro = pname not in written_bufs
                p = LIRParam(
                    name=pname,
                    dtype=dt,
                    shape=shape,
                    address_space=AddressSpace.GLOBAL,
                    readonly=ro,
                    layout=getattr(typ, "order", None),
                )
                lir_params.append(p)
                self.bufs_scope[pname] = _BufMeta(
                    name=pname,
                    dtype=dt,
                    shape=shape,
                    address_space=AddressSpace.GLOBAL,
                    readonly=ro,
                )
            else:
                dt = _sort_to_lir_type(typ) if typ is not None else F64
                p = LIRParam(name=pname, dtype=dt, shape=())
                lir_params.append(p)
                self.vars_scope[pname] = dt
                param_scalars.add(pname)

        # Add optional output buffer param when lowering an array-returning callee.
        if self.out_param_for_array_return is not None:
            oname, odt, oshape = self.out_param_for_array_return
            p = LIRParam(
                name=oname,
                dtype=odt,
                shape=oshape,
                address_space=AddressSpace.GLOBAL,
                readonly=False,
            )
            lir_params.append(p)
            self.bufs_scope[oname] = _BufMeta(
                name=oname,
                dtype=odt,
                shape=oshape,
                address_space=AddressSpace.GLOBAL,
                readonly=False,
            )
            self.return_type = None

        # Collect body-local `name: Arr[...]` declarations.
        body_anns: dict[str, Any] = {}
        try:
            body_anns = dict(getattr(self.kernel_obj, "local_types", {}))
        except Exception:  # noqa: BLE001
            try:
                body_anns = dict(getattr(self.kernel_obj, "body_annotations", {}))
            except Exception:  # noqa: BLE001
                body_anns = {}

        body_local_allocs: list[LIRStmt] = []
        for lname, ltyp in body_anns.items():
            if isinstance(ltyp, (ArrType, ArrSpec)):
                dt = _sort_to_lir_type(ltyp.dtype)
                shape = tuple(
                    _axis_expr_to_lir(ax, referenced_size_vars) for ax in ltyp.axes
                )
                self.bufs_scope[lname] = _BufMeta(
                    name=lname,
                    dtype=dt,
                    shape=shape,
                    address_space=AddressSpace.PRIVATE,
                    readonly=False,
                )
                self.body_local_names.append(lname)
                body_local_allocs.append(
                    LIRAlloc(
                        name=lname,
                        dtype=dt,
                        shape=shape,
                        address_space=AddressSpace.PRIVATE,
                    )
                )

        # Append any implicit size symbols referenced in shapes but not declared.
        for sname in sorted(referenced_size_vars):
            if sname not in declared_param_names and sname not in self.vars_scope:
                lir_params.append(LIRParam(name=sname, dtype=I64, shape=()))
                self.vars_scope[sname] = I64
                param_scalars.add(sname)

        self.mutable_scalars = self._collect_mutable_scalars(
            self.func_node.body, param_scalars
        )
        # Never mark array-buffer names as mutable scalars.
        self.mutable_scalars -= set(self.bufs_scope)

        # If function returns a real/int/bool scalar, allocate `__return__`.
        preamble: list[LIRStmt] = list(body_local_allocs)
        if self.return_type is not None and not self.return_type.is_complex:
            zero_val: Any = (
                False
                if self.return_type.is_bool
                else (0 if self.return_type.is_int else 0.0)
            )
            preamble.append(
                LIRAlloc(
                    name="__return__",
                    dtype=self.return_type,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=LIRConst(zero_val, self.return_type),
                )
            )
            self.vars_scope["__return__"] = self.return_type
            self.scalar_allocs.add("__return__")

        body_stmts = self._lower_block(self.func_node.body, top_level=True)

        kname = getattr(self.kernel_obj, "__name__", self.func_node.name)
        knl = LIRKernel(
            name=kname,
            params=tuple(lir_params),
            body=(*preamble, *body_stmts),
            return_type=self.return_type,
        )
        errors = verify_lir(knl)
        if errors:
            raise ValueError(
                f"Unified @kernel LIR lowering for {kname!r} failed verify_lir: "
                + "; ".join(errors)
            )
        return LIRLoweredKernel(
            kernel=knl,
            callees=tuple(self.callees.values()),
            anchors=self.anchors,
            stage_callees=tuple(self.stage_callees),
            body_locals=tuple(self.body_local_names),
        )

    # -------------------------------------------------------------------
    # Statement Lowering
    # -------------------------------------------------------------------

    def _lower_block(
        self, stmts: Sequence[ast.stmt], *, top_level: bool = False
    ) -> tuple[LIRStmt, ...]:
        out: list[LIRStmt] = []
        for stmt in stmts:
            labels = self.anchors.labels_for_stmt(stmt)
            lowered = self._lower_stmt(stmt, top_level=top_level)
            if not lowered:
                continue
            if labels:
                # Attach Fortran-77 `# @label: name` anchors outermost-first.
                wrapped: tuple[LIRStmt, ...] = tuple(lowered)
                for lbl in reversed(labels):
                    wrapped = (
                        LIRAffineRegion(
                            name=lbl,
                            body=wrapped,
                            anchor_kind="label",
                        ),
                    )
                out.extend(wrapped)
            else:
                out.extend(lowered)
        return tuple(out)

    def _lower_stmt(
        self, stmt: ast.stmt, *, top_level: bool = False
    ) -> list[LIRStmt]:
        # Ignore docstrings and `pass`.
        if isinstance(stmt, ast.Pass):
            return []
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            return []

        # Bare type annotation `tmp: Arr[...]` (already allocated in preamble).
        if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            return []

        # Scoped `with region("name"):` block.
        rname = is_region_with_stmt(stmt)
        if rname is not None:
            assert isinstance(stmt, ast.With)
            inner = self._lower_block(stmt.body, top_level=top_level)
            if not inner:
                return []
            return [
                LIRAffineRegion(
                    name=rname,
                    body=inner,
                    anchor_kind="region",
                )
            ]

        if isinstance(stmt, ast.For):
            return [self._lower_for(stmt)]

        if isinstance(stmt, ast.While):
            return [self._lower_while(stmt)]

        if isinstance(stmt, ast.If):
            return self._lower_if(stmt)

        if isinstance(stmt, ast.Assign):
            return self._lower_assign(stmt, top_level=top_level)

        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            return self._lower_assign(
                ast.Assign(targets=[stmt.target], value=stmt.value),
                top_level=top_level,
            )

        if isinstance(stmt, ast.AugAssign):
            return self._lower_aug_assign(stmt)

        if isinstance(stmt, ast.Expr):
            return self._lower_expr_stmt(stmt.value, top_level=top_level)

        if isinstance(stmt, ast.Return):
            return self._lower_return(stmt)

        raise ValueError(
            f"Unsupported statement in @kernel LIR lowering: "
            f"{type(stmt).__name__} (line {getattr(stmt, 'lineno', '?')})"
        )

    def _lower_for(self, stmt: ast.For) -> LIRFor:
        if not isinstance(stmt.target, ast.Name):
            raise ValueError(
                f"Expected simple loop variable in for-loop (line {stmt.lineno})"
            )
        var = stmt.target.id
        pre: list[LIRStmt] = []
        start, stop, step = self._parse_for_bounds(stmt.iter, pre)
        if pre:
            raise ValueError(
                f"Loop bounds for {var!r} cannot require side-effecting calls"
            )
        saved_var = self.vars_scope.get(var)
        self.vars_scope[var] = I64
        try:
            body = self._lower_block(stmt.body, top_level=False)
        finally:
            if saved_var is None:
                self.vars_scope.pop(var, None)
            else:
                self.vars_scope[var] = saved_var
        return LIRFor(var=var, start=start, stop=stop, step=step, body=body)

    def _parse_for_bounds(
        self, iter_expr: ast.AST, pre: list[LIRStmt]
    ) -> tuple[LIRExpr, LIRExpr, LIRExpr]:
        # `Fin[n]` -> 0 .. n
        if (
            isinstance(iter_expr, ast.Subscript)
            and isinstance(iter_expr.value, ast.Name)
            and iter_expr.value.id == "Fin"
        ):
            stop = self._coerce_int(self._lower_expr(iter_expr.slice, pre))
            return LIRConst(0, I64), stop, LIRConst(1, I64)

        # `range(stop)` / `range(start, stop)` / `range(start, stop, step)`
        if (
            isinstance(iter_expr, ast.Call)
            and isinstance(iter_expr.func, ast.Name)
            and iter_expr.func.id == "range"
        ):
            args = [self._coerce_int(self._lower_expr(a, pre)) for a in iter_expr.args]
            if len(args) == 1:
                return LIRConst(0, I64), args[0], LIRConst(1, I64)
            if len(args) == 2:
                return args[0], args[1], LIRConst(1, I64)
            if len(args) == 3:
                return args[0], args[1], args[2]

        raise ValueError(
            f"Unsupported for-loop iterator {ast.dump(iter_expr)}; "
            "expected Fin[N] or range(...)"
        )

    def _lower_while(self, stmt: ast.While) -> LIRWhile:
        pre: list[LIRStmt] = []
        cond = self._coerce_bool(self._lower_expr(stmt.test, pre))
        if pre:
            raise ValueError("while condition cannot contain sub-kernel calls")
        body = self._lower_block(stmt.body, top_level=False)
        return LIRWhile(cond=cond, body=body)

    def _lower_if(self, stmt: ast.If) -> list[LIRStmt]:
        ok, val = self._eval_static_const(stmt.test)
        if ok:
            branch = stmt.body if bool(val) else stmt.orelse
            return list(self._lower_block(branch, top_level=False)) if branch else []
        pre: list[LIRStmt] = []
        cond = self._coerce_bool(self._lower_expr(stmt.test, pre))
        then_body = self._lower_block(stmt.body, top_level=False)
        else_body = (
            self._lower_block(stmt.orelse, top_level=False) if stmt.orelse else ()
        )
        return [*pre, LIRIf(cond=cond, then_body=then_body, else_body=else_body)]

    def _lower_assign(
        self, stmt: ast.Assign, *, top_level: bool = False
    ) -> list[LIRStmt]:
        if len(stmt.targets) != 1:
            raise ValueError("Chained assignments `a = b = ...` are not supported")
        target = stmt.targets[0]
        pre: list[LIRStmt] = []

        # 1. Buffer element write: `out[i] = val` or `out[i, j] = val`
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            bname = target.value.id
            bmeta = self.bufs_scope.get(bname)
            if bmeta is None:
                raise ValueError(f"Assignment to undefined buffer {bname!r}")
            indices = self._lower_indices(target.slice, pre)
            val = self._coerce_to(self._lower_expr(stmt.value, pre), bmeta.dtype)
            return [
                *pre,
                LIRStore(
                    buffer=bname,
                    indices=indices,
                    value=val,
                    address_space=bmeta.address_space,
                ),
            ]

        # 2. Tuple simultaneous update: `p0, p1 = p1, p2` (scalar-carry recurrence!)
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(
            stmt.value, (ast.Tuple, ast.List)
        ):
            if len(target.elts) != len(stmt.value.elts):
                raise ValueError("Mismatched tuple unpacking assignment lengths")
            vals = [self._lower_expr(e, pre) for e in stmt.value.elts]
            # Evaluate all RHS values into immutable LIRLets first so swaps work.
            tmp_vars: list[LIRExpr] = []
            stmts_out: list[LIRStmt] = list(pre)
            for idx_e, v in enumerate(vals):
                tname = self._fresh(f"swap_{idx_e}")
                stmts_out.append(LIRLet(tname, v, v.dtype))
                self.vars_scope[tname] = v.dtype
                tmp_vars.append(LIRVar(tname, v.dtype))
            for elt, tv in zip(target.elts, tmp_vars, strict=True):
                if not isinstance(elt, ast.Name):
                    raise ValueError("Tuple unpacking only supports scalar targets")
                stmts_out.extend(self._bind_scalar(elt.id, tv))
            return stmts_out

        # 3. Single Name target: array allocation, whole-array callee call, or scalar!
        if isinstance(target, ast.Name):
            name = target.id
            # 3a. `tmp = Arr.zeros(...)` / `np.zeros(...)` / `np.zeros_like(x)`
            alloc_res = self._try_lower_array_alloc(name, stmt.value, pre)
            if alloc_res is not None:
                return [*pre, alloc_res]

            # 3b. `tmp = sub_kernel(...)` where `sub_kernel` returns an array!
            if isinstance(stmt.value, ast.Call):
                callee = self._resolve_callee_kernel(stmt.value.func)
                if callee is not None and self._callee_returns_array(callee):
                    return self._lower_array_returning_call(
                        name, callee, stmt.value, top_level=top_level
                    )

            # 3c. Scalar binding / mutation.
            val = self._lower_expr(stmt.value, pre)
            return [*pre, *self._bind_scalar(name, val)]

        raise ValueError(f"Unsupported assignment target: {ast.dump(target)}")

    def _bind_scalar(self, name: str, val: LIRExpr) -> list[LIRStmt]:
        if name in self.scalar_allocs:
            declared = self.vars_scope[name]
            coerced = self._coerce_to(val, declared)
            return [
                LIRStore(
                    buffer=name,
                    indices=(),
                    value=coerced,
                    address_space=AddressSpace.PRIVATE,
                )
            ]
        if name in self.mutable_scalars:
            self.vars_scope[name] = val.dtype
            self.scalar_allocs.add(name)
            return [
                LIRAlloc(
                    name=name,
                    dtype=val.dtype,
                    shape=(),
                    address_space=AddressSpace.PRIVATE,
                    init=val,
                )
            ]
        self.vars_scope[name] = val.dtype
        return [LIRLet(name=name, value=val, dtype=val.dtype)]

    def _lower_aug_assign(self, stmt: ast.AugAssign) -> list[LIRStmt]:
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
        }
        op = op_map.get(type(stmt.op))
        if op is None:
            raise ValueError(f"Unsupported augmented assignment op: {type(stmt.op)}")
        pre: list[LIRStmt] = []
        if isinstance(stmt.target, ast.Subscript) and isinstance(
            stmt.target.value, ast.Name
        ):
            bname = stmt.target.value.id
            bmeta = self.bufs_scope.get(bname)
            if bmeta is None:
                raise ValueError(f"Augmented assignment to undefined buffer {bname!r}")
            indices = self._lower_indices(stmt.target.slice, pre)
            val = self._coerce_to(self._lower_expr(stmt.value, pre), bmeta.dtype)
            return [
                *pre,
                LIRStore(
                    buffer=bname,
                    indices=indices,
                    value=val,
                    address_space=bmeta.address_space,
                    op=op,
                ),
            ]
        if isinstance(stmt.target, ast.Name):
            sname = stmt.target.id
            if sname not in self.scalar_allocs:
                raise ValueError(
                    f"Augmented assignment to immutable/undefined scalar {sname!r}"
                )
            s_ty = self.vars_scope[sname]
            val = self._coerce_to(self._lower_expr(stmt.value, pre), s_ty)
            return [
                *pre,
                LIRStore(
                    buffer=sname,
                    indices=(),
                    value=val,
                    address_space=AddressSpace.PRIVATE,
                    op=op,
                ),
            ]
        raise ValueError(
            f"Unsupported augmented assignment target: {ast.dump(stmt.target)}"
        )

    def _lower_expr_stmt(
        self, expr: ast.AST, *, top_level: bool = False
    ) -> list[LIRStmt]:
        if isinstance(expr, ast.Call):
            # Ignore `require(...)` runtime size assertions in LIR body.
            if isinstance(expr.func, ast.Name) and expr.func.id == "require":
                return []
            callee = self._resolve_callee_kernel(expr.func)
            if callee is not None:
                return self._lower_void_subkernel_call(
                    callee, expr, top_level=top_level
                )
            ffunc = self._resolve_foreign_func(expr.func)
            if ffunc is not None:
                return self._lower_foreign_call_stmt(ffunc, expr)
        raise ValueError(
            f"Unsupported standalone expression statement: {ast.dump(expr)}"
        )

    def _lower_return(self, stmt: ast.Return) -> list[LIRStmt]:
        if stmt.value is None:
            return []
        if self.out_param_for_array_return is not None:
            # Array-returning callee lowered with out-param: if returning the
            # local buffer name that was already written, copy if needed.
            oname, odt, oshape = self.out_param_for_array_return
            if isinstance(stmt.value, ast.Name) and stmt.value.id == oname:
                return []
            if isinstance(stmt.value, ast.Name) and stmt.value.id in self.bufs_scope:
                src = stmt.value.id
                src_meta = self.bufs_scope[src]
                # Emit elementwise copy loop from `src` into `oname`.
                ivars = [self._fresh(f"ret_{ax}") for ax in range(len(oshape))]
                idx_exprs = tuple(LIRVar(v, I64) for v in ivars)
                body: tuple[LIRStmt, ...] = (
                    LIRStore(
                        buffer=oname,
                        indices=idx_exprs,
                        value=self._coerce_to(
                            LIRLoad(
                                src,
                                idx_exprs,
                                src_meta.dtype,
                                src_meta.address_space,
                            ),
                            odt,
                        ),
                        address_space=AddressSpace.GLOBAL,
                    ),
                )
                for v, dim in reversed(list(zip(ivars, oshape, strict=True))):
                    body = (LIRFor(var=v, start=0, stop=dim, step=1, body=body),)
                return list(body)
        if self.return_type is None:
            return []
        pre: list[LIRStmt] = []
        val = self._coerce_to(self._lower_expr(stmt.value, pre), self.return_type)
        return [
            *pre,
            LIRStore(
                buffer="__return__",
                indices=(),
                value=val,
                address_space=AddressSpace.PRIVATE,
            ),
        ]


def lower_kernel_ast_to_lir(
    kernel_obj: Any,
    *,
    out_param_for_array_return: tuple[str, LIRType, tuple[LIRExpr, ...]] | None = None,
) -> LIRLoweredKernel:
    """Lower a ``@kernel`` function directly from Python AST to internal LIR."""
    parsed = _get_func_ast_and_anchors(kernel_obj)
    if parsed is None:
        kname = getattr(kernel_obj, "__name__", kernel_obj)
        raise ValueError(f"Cannot read Python source for @kernel {kname!r}")
    func_node, anchors, _src = parsed
    lowerer = _ASTToLIRLowerer(
        kernel_obj,
        func_node,
        anchors,
        out_param_for_array_return=out_param_for_array_return,
    )
    return lowerer.lower()
