# SPDX-License-Identifier: MIT
"""Bidirectional bridge lifting strictly affine LIR regions to Term and Schedule."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    _eval_const_int,
    is_affine_expr,
    is_affine_region,
    verify_lir,
)

from .analysis import _expr_linear_form, _expr_vars_and_bufs, _subst_expr
from .regions import _synthesize_standalone_kernel_from_region
from .types import LIRLiftError

if TYPE_CHECKING:
    from loopty.ir.term import Term


def _lir_type_to_lanky_sort(ty: LIRType, *, is_size: bool = False) -> Any:
    """Map an :class:`LIRType` to the corresponding lanky/numpy sort."""
    lanky_prelude = importlib.import_module("lanky.prelude")
    np = importlib.import_module("numpy")

    if ty.scalar == "f64":
        return lanky_prelude.Real
    if ty.scalar == "f32":
        return np.float32
    if ty.scalar == "i64":
        return lanky_prelude.Nat if is_size else lanky_prelude.Int
    if ty.scalar == "i32":
        return np.int32
    if ty.scalar == "u64":
        return np.uint64
    if ty.scalar == "u32":
        return np.uint32
    if ty.scalar == "bool":
        return lanky_prelude.Bool
    raise LIRLiftError(
        f"Unsupported LIRType {ty!r} during lift_region_to_schedule; "
        "use optimize_lir() or specialize_region_with_loopy() instead."
    )


def _lir_expr_to_pymbolic(
    expr: LIRExpr,
    *,
    let_env: Mapping[str, Any] = (),
    index_mode: bool = False,
) -> Any:
    """Translate an :class:`LIRExpr` into a pymbolic/lanky expression."""
    lanky_terms = importlib.import_module("lanky.terms")
    term_mod = importlib.import_module("loopty.ir.term")

    env = dict(let_env) if let_env else {}

    def _conv(node: LIRExpr, idx_ctx: bool) -> Any:
        if isinstance(node, LIRConst):
            if node.dtype.is_bool:
                return bool(node.value)
            if node.dtype.is_int:
                return int(node.value)
            return float(node.value)
        if isinstance(node, LIRVar):
            if node.name in env:
                return env[node.name]
            return lanky_terms.Var(node.name)
        if isinstance(node, LIRUnary):
            op_val = _conv(node.operand, idx_ctx)
            if node.op == "-":
                return -op_val if idx_ctx else lanky_terms.Product((-1, op_val))
            if node.op == "!":
                return lanky_terms.LogicalNot(op_val)
            raise LIRLiftError(
                f"Unsupported unary op {node.op!r} in lift_region_to_schedule; "
                "use optimize_lir() or specialize_region_with_loopy()."
            )
        if isinstance(node, LIRBinary):
            lv = _conv(node.left, idx_ctx)
            rv = _conv(node.right, idx_ctx)
            op = node.op
            if op == "+":
                return (lv + rv) if idx_ctx else lanky_terms.Add((lv, rv))
            if op == "-":
                return (lv - rv) if idx_ctx else term_mod.Difference((lv, rv))
            if op == "*":
                return (lv * rv) if idx_ctx else lanky_terms.Product((lv, rv))
            if op == "/":
                return lanky_terms.Quotient(lv, rv)
            if op == "//":
                return lanky_terms.FloorDiv(lv, rv)
            if op == "%":
                return lanky_terms.Remainder(lv, rv)
            if op == "pow":
                return lanky_terms.Power(lv, rv)
            if op in ("==", "!=", "<", "<=", ">", ">="):
                return lanky_terms.Comparison(lv, op, rv)
            if op == "&&":
                return lanky_terms.LogicalAnd((lv, rv))
            if op == "||":
                return lanky_terms.LogicalOr((lv, rv))
            if op in ("min", "max"):
                return lanky_terms.Call(lanky_terms.Var(op), (lv, rv))
            raise LIRLiftError(
                f"Unsupported binary op {op!r} in lift_region_to_schedule; "
                "use optimize_lir() or specialize_region_with_loopy()."
            )
        if isinstance(node, LIRSelect):
            from loopty.ir.expr import Select

            return Select(
                _conv(node.cond, False),
                _conv(node.then_val, idx_ctx),
                _conv(node.else_val, idx_ctx),
            )
        if isinstance(node, LIRLoad):
            if not node.indices:
                if node.buffer in env:
                    return env[node.buffer]
                return lanky_terms.Var(node.buffer)
            idxs = tuple(_conv(i, True) for i in node.indices)
            sub_idx = idxs[0] if len(idxs) == 1 else idxs
            return lanky_terms.Subscript(lanky_terms.Var(node.buffer), sub_idx)
        if isinstance(node, LIRCall):
            args = tuple(_conv(a, False) for a in node.args)
            return lanky_terms.Call(lanky_terms.Var(node.func), args)
        if isinstance(node, LIRCast):
            return _conv(node.expr, idx_ctx)
        raise LIRLiftError(
            f"Unsupported expression {type(node).__name__} in lift_region_to_schedule; "
            "use optimize_lir() or specialize_region_with_loopy()."
        )

    return _conv(expr, index_mode)


def _lir_affine_to_isl_str(expr: LIRExpr) -> str:
    """Format a strictly affine integer :class:`LIRExpr` as an ISL constraint string."""
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            return str(int(expr.value))
        raise LIRLiftError(
            f"Non-integer constant {expr!r} in affine loop bound/condition."
        )
    if isinstance(expr, LIRVar):
        return expr.name
    if isinstance(expr, LIRUnary) and expr.op == "-":
        return f"(-({_lir_affine_to_isl_str(expr.operand)}))"
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _lir_affine_to_isl_str(expr.expr)
    if isinstance(expr, LIRBinary):
        if expr.op in ("+", "-"):
            lhs_s = _lir_affine_to_isl_str(expr.left)
            rhs_s = _lir_affine_to_isl_str(expr.right)
            return f"({lhs_s} {expr.op} {rhs_s})"
        if expr.op == "*":
            lc = _eval_const_int(expr.left)
            rc = _eval_const_int(expr.right)
            if lc is not None:
                return f"({lc} * ({_lir_affine_to_isl_str(expr.right)}))"
            if rc is not None:
                return f"(({_lir_affine_to_isl_str(expr.left)}) * {rc})"
        if expr.op == "//":
            rc = _eval_const_int(expr.right)
            if rc is not None and rc > 0:
                return f"floor(({_lir_affine_to_isl_str(expr.left)}) / {rc})"
        if expr.op == "%":
            rc = _eval_const_int(expr.right)
            if rc is not None and rc > 0:
                return f"(({_lir_affine_to_isl_str(expr.left)}) mod {rc})"
        if expr.op in ("min", "max"):
            lhs_s = _lir_affine_to_isl_str(expr.left)
            rhs_s = _lir_affine_to_isl_str(expr.right)
            return f"{expr.op}({lhs_s}, {rhs_s})"
    raise LIRLiftError(
        f"Non-affine integer expression {expr!r} cannot be lifted to ISL domain; "
        "use optimize_lir() or specialize_region_with_loopy()."
    )


def _lir_cond_to_isl_str(cond: LIRExpr, *, negate: bool = False) -> str:
    """Format an affine boolean :class:`LIRExpr` as an ISL condition string."""
    if isinstance(cond, LIRUnary) and cond.op == "!":
        return _lir_cond_to_isl_str(cond.operand, negate=not negate)
    if isinstance(cond, LIRBinary):
        if cond.op == "&&":
            if not negate:
                return (
                    f"({_lir_cond_to_isl_str(cond.left)} and "
                    f"{_lir_cond_to_isl_str(cond.right)})"
                )
            return (
                f"({_lir_cond_to_isl_str(cond.left, negate=True)} or "
                f"{_lir_cond_to_isl_str(cond.right, negate=True)})"
            )
        if cond.op == "||":
            if not negate:
                return (
                    f"({_lir_cond_to_isl_str(cond.left)} or "
                    f"{_lir_cond_to_isl_str(cond.right)})"
                )
            return (
                f"({_lir_cond_to_isl_str(cond.left, negate=True)} and "
                f"{_lir_cond_to_isl_str(cond.right, negate=True)})"
            )
        flip = {
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
            "==": "!=",
            "!=": "==",
        }
        if cond.op in flip:
            op = flip[cond.op] if negate else cond.op
            lhs = _lir_affine_to_isl_str(cond.left)
            rhs = _lir_affine_to_isl_str(cond.right)
            if op == "==":
                return f"({lhs} = {rhs})"
            if op == "!=":
                return f"({lhs} < {rhs} or {lhs} > {rhs})"
            return f"({lhs} {op} {rhs})"
    raise LIRLiftError(
        f"Condition {cond!r} is not an affine ISL constraint; "
        "use optimize_lir() or specialize_region_with_loopy()."
    )


def _extract_reduction_loop_chain(
    loop: LIRFor,
    acc_name: str,
    acc_dtype: LIRType,
    outer_let_env: Mapping[str, Any],
) -> tuple[list[tuple[str, LIRExpr, LIRExpr]], str, Any] | None:
    """Match a canonical reduction loop nest accumulating into scalar ``acc_name``."""
    loops: list[tuple[str, LIRExpr, LIRExpr]] = []
    cur: LIRFor = loop
    local_lets = dict(outer_let_env)

    while True:
        step_val = _eval_const_int(cur.step)
        if step_val != 1:
            return None
        loops.append((cur.var, cur.start, cur.stop))

        # Peel leading LIRLets inside the loop body.
        idx = 0
        while idx < len(cur.body) and isinstance(cur.body[idx], LIRLet):
            lt = cur.body[idx]
            assert isinstance(lt, LIRLet)
            local_lets[lt.name] = _lir_expr_to_pymbolic(
                lt.value, let_env=local_lets, index_mode=False
            )
            idx += 1

        remaining = cur.body[idx:]
        if len(remaining) != 1:
            return None
        only = remaining[0]
        if isinstance(only, LIRFor):
            cur = only
            continue
        if (
            isinstance(only, LIRStore)
            and only.buffer == acc_name
            and not only.indices
            and only.op == "+"
        ):
            body_expr = _lir_expr_to_pymbolic(
                only.value, let_env=local_lets, index_mode=False
            )
            return loops, "sum", body_expr
        return None


def _make_lifted_schedule(term: Term, *, target: str = "c") -> Any:
    """Build a real :class:`loopty.schedule.Schedule` with handle accessors."""
    sched_mod = importlib.import_module("loopty.schedule")
    handles_mod = importlib.import_module("loopty.ir.handles")

    base_cls = sched_mod.Schedule
    loop_cls = handles_mod.Loop
    array_cls = handles_mod.Array

    class _LiftedSchedule(base_cls):  # type: ignore[misc, valid-type]
        """Real :class:`Schedule` preserving loop/array handles across clones."""

        def _clone(self) -> Any:
            other = object.__new__(type(self))
            other.__dict__.update(self.__dict__)
            other._storage_binding = object()
            other._launch_cache = None
            other._host_launch_cache = None
            other._workgroup_plan = None
            other._waivers = dict(getattr(self, "_waivers", ()))
            return other

        def loop(self, name: str) -> Any:
            """Return the :class:`~loopty.ir.handles.Loop` handle for loop ``name``."""
            for b in self._term.binders:
                if b.binder == name or b.name == name:
                    return loop_cls(self._handles, b)
            # Check loops created by split/tile/affine transforms.
            if name in getattr(self, "_order", ()):
                return loop_cls(self._handles, None, (), name)
            raise AttributeError(
                f"Lifted Schedule {self._term.name!r} has no loop named {name!r}; "
                f"available: {[b.binder for b in self._term.binders]}"
            )

        def array(self, name: str) -> Any:
            """Return the :class:`~loopty.ir.handles.Array` handle for ``name``."""
            arr_names = set(self._handles.root_arrays)
            if name in arr_names:
                return array_cls(self._handles, (), name)
            raise AttributeError(
                f"Lifted Schedule {self._term.name!r} has no array named {name!r}; "
                f"available: {sorted(arr_names)}"
            )

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                pass
            # Resolve source loop binders and array names directly on sched!
            term_obj = self.__dict__.get("_term")
            handles_obj = self.__dict__.get("_handles")
            if term_obj is not None and handles_obj is not None:
                for b in term_obj.binders:
                    if b.binder == name or b.name == name:
                        return loop_cls(handles_obj, b)
                if name in handles_obj.root_arrays:
                    return array_cls(handles_obj, (), name)
            raise AttributeError(
                f"'Schedule' for lifted region {getattr(term_obj, 'name', '')!r} "
                f"has no attribute {name!r}"
            )

    return _LiftedSchedule(term, target=target)


def _lift_lir_kernel_to_term(kernel: LIRKernel) -> Term:
    """Lift a strictly affine :class:`LIRKernel` into a Loopty :class:`Term`."""
    isl = importlib.import_module("islpy")
    lanky_terms = importlib.import_module("lanky.terms")
    term_mod = importlib.import_module("loopty.ir.term")

    errs = verify_lir(kernel)
    if errs:
        raise LIRLiftError(
            f"Cannot lift invalid LIRKernel {kernel.name!r}: " + "; ".join(errs)
        )

    scalar_params = {p.name: p.dtype for p in kernel.params if not p.is_buffer}
    int_params = {nm for nm, dt in scalar_params.items() if dt.is_int}
    if not is_affine_region(kernel.body, affine_vars=int_params):
        raise LIRLiftError(
            f"Region/kernel {kernel.name!r} is not strictly quasi-affine and "
            "cannot be lifted to a Loopty Schedule; use optimize_lir() or "
            "specialize_region_with_loopy()."
        )

    # Identify scalar params that act as non-negative array sizes or loop extents.
    size_param_names: set[str] = set()
    for p in kernel.params:
        if p.is_buffer:
            for dim in p.shape:
                dvars, _ = _expr_vars_and_bufs(dim)
                size_param_names.update(dvars & int_params)

    # Build Term.params preserving exact names, dtypes, shapes, and symbolic params.
    term_params: list[tuple[str, Any]] = []
    buf_dtypes: dict[str, LIRType] = {}
    for p in kernel.params:
        if p.is_buffer:
            buf_dtypes[p.name] = p.dtype
            axes = tuple(_lir_expr_to_pymbolic(dim, index_mode=True) for dim in p.shape)
            elem_sort = _lir_type_to_lanky_sort(p.dtype)
            arr_ty = term_mod.ArrType(
                axes=axes,
                dtype=elem_sort,
                ragged=(False,) * len(axes),
            )
            term_params.append((p.name, arr_ty))
        else:
            sort = _lir_type_to_lanky_sort(p.dtype, is_size=p.name in size_param_names)
            term_params.append((p.name, sort))

    all_isl_params = sorted(int_params)
    param_header = f"[{', '.join(all_isl_params)}] -> " if all_isl_params else ""
    base_constraints: list[str] = [f"{s} >= 0" for s in sorted(size_param_names)]

    # Infer in-bounds ISL constraints for scalar-parameter buffer indices
    # (e.g. enclosing CSR `row` in `y[row, j]` or chunk base `p_chunk` in
    # `vals[p_chunk + dp]`) so S2 bounds checking decides every access cleanly.
    buf_shapes_map: dict[str, tuple[LIRExpr, ...]] = {
        p.name: p.shape for p in kernel.params if p.is_buffer
    }

    def _collect_param_index_bounds(
        block: Sequence[LIRStmt],
        loop_bounds: dict[str, tuple[LIRExpr, LIRExpr]],
        local_lets: dict[str, LIRExpr],
    ) -> None:
        lets = dict(local_lets)

        def _expand_lir(e: LIRExpr) -> LIRExpr:
            cur = e
            for _ in range(len(lets) + 1):
                vs, _ = _expr_vars_and_bufs(cur)
                sub = {v: lets[v] for v in vs if v in lets}
                if not sub:
                    break
                cur = _subst_expr(cur, sub)
            return cur

        def _check_access(buf: str, indices: Sequence[LIRExpr]) -> None:
            shape = buf_shapes_map.get(buf)
            if shape is None or len(shape) != len(indices):
                return
            for ax_expr, dim_expr in zip(indices, shape, strict=True):
                exp = _expand_lir(ax_expr)
                vs, bs = _expr_vars_and_bufs(exp)
                if bs:
                    continue
                used_params = vs & int_params
                used_loops = vs & set(loop_bounds)
                if not used_params:
                    continue
                if not is_affine_expr(
                    exp, int_params | set(loop_bounds), allow_piecewise=False
                ):
                    continue
                if not is_affine_expr(dim_expr, int_params, allow_piecewise=False):
                    continue
                dim_s = _lir_affine_to_isl_str(dim_expr)
                if not used_loops:
                    # Pure parameter index (e.g. `row` in `y[row, j]`): 0 <= exp < dim.
                    exp_s = _lir_affine_to_isl_str(exp)
                    c_lo = f"0 <= {exp_s}"
                    c_hi = f"{exp_s} < {dim_s}"
                    if c_lo not in base_constraints:
                        base_constraints.append(c_lo)
                    if c_hi not in base_constraints:
                        base_constraints.append(c_hi)
                elif len(used_loops) == 1:
                    lv = next(iter(used_loops))
                    lo_b, hi_b = loop_bounds[lv]
                    lf = _expr_linear_form(exp, lv, int_params)
                    if lf is not None and lf[0] > 0:
                        lo_expr = _subst_expr(exp, {lv: lo_b})
                        hi_expr = _subst_expr(exp, {lv: hi_b})
                        if is_affine_expr(
                            lo_expr, int_params, allow_piecewise=False
                        ) and is_affine_expr(
                            hi_expr, int_params, allow_piecewise=False
                        ):
                            c_lo = f"0 <= {_lir_affine_to_isl_str(lo_expr)}"
                            # For coeff == 1 and lv < hi_b, exp(hi_b) <= dim.
                            if lf[0] == 1:
                                c_hi = f"{_lir_affine_to_isl_str(hi_expr)} <= {dim_s}"
                            else:
                                last_lv = LIRBinary("-", hi_b, LIRConst(1, I64), I64)
                                last_exp = _subst_expr(exp, {lv: last_lv})
                                c_hi = f"{_lir_affine_to_isl_str(last_exp)} < {dim_s}"
                            if c_lo not in base_constraints:
                                base_constraints.append(c_lo)
                            if c_hi not in base_constraints:
                                base_constraints.append(c_hi)

        def _walk_e(e: LIRExpr) -> None:
            if isinstance(e, LIRLoad) and e.indices:
                _check_access(e.buffer, e.indices)
                for ix in e.indices:
                    _walk_e(ix)
            elif isinstance(e, LIRUnary):
                _walk_e(e.operand)
            elif isinstance(e, LIRBinary):
                _walk_e(e.left)
                _walk_e(e.right)
            elif isinstance(e, LIRSelect):
                _walk_e(e.cond)
                _walk_e(e.then_val)
                _walk_e(e.else_val)
            elif isinstance(e, LIRCall):
                for a in e.args:
                    _walk_e(a)
            elif isinstance(e, LIRCast):
                _walk_e(e.expr)

        for s in block:
            if isinstance(s, LIRLet):
                _walk_e(s.value)
                lets[s.name] = s.value
            elif isinstance(s, LIRStore):
                if s.indices:
                    _check_access(s.buffer, s.indices)
                    for ix in s.indices:
                        _walk_e(ix)
                _walk_e(s.value)
            elif isinstance(s, LIRFor):
                _walk_e(s.start)
                _walk_e(s.stop)
                nb = dict(loop_bounds)
                nb[s.var] = (s.start, s.stop)
                _collect_param_index_bounds(s.body, nb, lets)
            elif isinstance(s, LIRIf):
                _walk_e(s.cond)
                _collect_param_index_bounds(s.then_body, loop_bounds, lets)
                _collect_param_index_bounds(s.else_body, loop_bounds, lets)
            elif isinstance(s, LIRAffineRegion):
                _collect_param_index_bounds(s.body, loop_bounds, lets)

    _collect_param_index_bounds(kernel.body, {}, {})

    stmts_out: list[Any] = []
    binders_seen: dict[str, Any] = {}
    temporaries: list[tuple[str, Any]] = []
    scoped_temps: list[Any] = []
    stmt_counter = 0

    def _register_binder(name: str, *, is_sum: bool = False) -> None:
        if name not in binders_seen:
            binders_seen[name] = term_mod.Binder(
                name=name, binder=name, where=f"<lir:{kernel.name}>", sum=is_sum
            )

    def _make_isl_set(
        inames: tuple[str, ...],
        constraints: Sequence[str],
    ) -> Any:
        dims_str = ", ".join(inames)
        all_c = [*base_constraints, *constraints]
        cond_str = f" : {' and '.join(all_c)}" if all_c else ""
        spec = f"{param_header}{{ [{dims_str}]{cond_str} }}"
        try:
            return isl.Set(spec)
        except Exception as exc:
            raise LIRLiftError(
                f"Failed to construct ISL domain {spec!r} for region "
                f"{kernel.name!r}: {exc}; use optimize_lir() or "
                "specialize_region_with_loopy()."
            ) from exc

    def _next_stmt_id() -> str:
        nonlocal stmt_counter
        sid = f"S{stmt_counter}"
        stmt_counter += 1
        return sid

    def _lift_block(
        block: Sequence[LIRStmt],
        inames: tuple[str, ...],
        constraints: tuple[str, ...],
        order_prefix: tuple[int, ...],
        let_env: dict[str, Any],
    ) -> None:
        local_lets = dict(let_env)
        pos = 0
        idx = 0
        n = len(block)

        while idx < n:
            stmt = block[idx]

            if isinstance(stmt, LIRAffineRegion):
                _lift_block(
                    stmt.body,
                    inames,
                    constraints,
                    (*order_prefix, pos),
                    local_lets,
                )
                pos += 1
                idx += 1
                continue

            if isinstance(stmt, LIRLet):
                local_lets[stmt.name] = _lir_expr_to_pymbolic(
                    stmt.value, let_env=local_lets, index_mode=False
                )
                idx += 1
                continue

            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    if stmt.init is not None:
                        raise LIRLiftError(
                            f"Initialized local buffer alloc {stmt.name!r} inside "
                            f"region {kernel.name!r} is not supported by "
                            "lift_region_to_schedule; use optimize_lir() or "
                            "specialize_region_with_loopy()."
                        )
                    axes = tuple(
                        _lir_expr_to_pymbolic(d, let_env=local_lets, index_mode=True)
                        for d in stmt.shape
                    )
                    arr_ty = term_mod.ArrType(
                        axes=axes,
                        dtype=_lir_type_to_lanky_sort(stmt.dtype),
                        ragged=(False,) * len(axes),
                    )
                    buf_dtypes[stmt.name] = stmt.dtype
                    temporaries.append((stmt.name, arr_ty))
                    if inames:
                        mem = (
                            "local"
                            if stmt.address_space is AddressSpace.SHARED
                            else "private"
                        )
                        scoped_temps.append(
                            term_mod.ScopedTemp(
                                name=stmt.name, typ=arr_ty, scope=inames, memory=mem
                            )
                        )
                    idx += 1
                    continue

                # Scalar LIRAlloc: must match canonical reduction accumulator pattern
                # (init=0.0 -> reduction LIRFor(s) -> consuming LIRStore/LIRLet).
                if (
                    stmt.init is not None
                    and isinstance(stmt.init, LIRConst)
                    and float(stmt.init.value) == 0.0
                    and idx + 1 < n
                    and isinstance(block[idx + 1], LIRFor)
                ):
                    red_loop = block[idx + 1]
                    assert isinstance(red_loop, LIRFor)
                    matched = _extract_reduction_loop_chain(
                        red_loop, stmt.name, stmt.dtype, local_lets
                    )
                    if matched is not None:
                        red_loops, red_op, red_body = matched
                        red_inames = tuple(v for v, _, _ in red_loops)
                        red_constraints = list(constraints)
                        for rv, rstart, rstop in red_loops:
                            _register_binder(rv, is_sum=True)
                            red_constraints.append(
                                f"{_lir_affine_to_isl_str(rstart)} <= {rv}"
                            )
                            red_constraints.append(
                                f"{rv} < {_lir_affine_to_isl_str(rstop)}"
                            )
                        red_dom = _make_isl_set((*inames, *red_inames), red_constraints)
                        exactness = "approx" if stmt.dtype.is_float else "exact"
                        red_obj = term_mod.Reduction(
                            op=red_op,
                            inames=red_inames,
                            domain=red_dom,
                            body=red_body,
                            exactness=exactness,
                        )
                        local_lets[stmt.name] = red_obj
                        idx += 2
                        continue

                raise LIRLiftError(
                    f"Mutable scalar allocation {stmt.name!r} in region "
                    f"{kernel.name!r} does not match a canonical reduction pattern; "
                    "use optimize_lir() or specialize_region_with_loopy()."
                )

            if isinstance(stmt, LIRFor):
                step_val = _eval_const_int(stmt.step)
                if step_val != 1:
                    raise LIRLiftError(
                        f"Loop {stmt.var!r} has non-unit step {stmt.step!r}, which "
                        "cannot be lifted directly to Schedule; use optimize_lir() "
                        "or specialize_region_with_loopy()."
                    )
                _register_binder(stmt.var, is_sum=False)
                lo_s = _lir_affine_to_isl_str(stmt.start)
                hi_s = _lir_affine_to_isl_str(stmt.stop)
                new_constraints = (
                    *constraints,
                    f"{lo_s} <= {stmt.var}",
                    f"{stmt.var} < {hi_s}",
                )
                _lift_block(
                    stmt.body,
                    (*inames, stmt.var),
                    new_constraints,
                    (*order_prefix, pos),
                    local_lets,
                )
                pos += 1
                idx += 1
                continue

            if isinstance(stmt, LIRIf):
                then_c = _lir_cond_to_isl_str(stmt.cond, negate=False)
                _lift_block(
                    stmt.then_body,
                    inames,
                    (*constraints, then_c),
                    (*order_prefix, pos),
                    local_lets,
                )
                pos += 1
                if stmt.else_body:
                    else_c = _lir_cond_to_isl_str(stmt.cond, negate=True)
                    _lift_block(
                        stmt.else_body,
                        inames,
                        (*constraints, else_c),
                        (*order_prefix, pos),
                        local_lets,
                    )
                    pos += 1
                idx += 1
                continue

            if isinstance(stmt, LIRStore):
                if not stmt.indices:
                    raise LIRLiftError(
                        f"Scalar store to {stmt.buffer!r} inside region "
                        f"{kernel.name!r} cannot be lifted to Schedule; use "
                        "optimize_lir() or specialize_region_with_loopy()."
                    )
                if not inames:
                    raise LIRLiftError(
                        f"Top-level scalar/non-loop store to {stmt.buffer!r} in "
                        f"region {kernel.name!r} has no enclosing affine loop; "
                        "use optimize_lir() or specialize_region_with_loopy()."
                    )
                idx_exprs = tuple(
                    _lir_expr_to_pymbolic(i, let_env=local_lets, index_mode=True)
                    for i in stmt.indices
                )
                rhs_expr = _lir_expr_to_pymbolic(
                    stmt.value, let_env=local_lets, index_mode=False
                )
                sub_idx = idx_exprs[0] if len(idx_exprs) == 1 else idx_exprs
                lhs_sub = lanky_terms.Subscript(lanky_terms.Var(stmt.buffer), sub_idx)
                b_dtype = buf_dtypes.get(stmt.buffer, stmt.value.dtype)
                exact = "approx" if b_dtype.is_float else "exact"

                if stmt.op is None:
                    kind = "assign"
                    expr = rhs_expr
                    stmt_exactness = None
                elif stmt.op == "+":
                    kind = "accumulate"
                    expr = lanky_terms.Add((lhs_sub, rhs_expr))
                    stmt_exactness = exact
                elif stmt.op == "-":
                    kind = "accumulate"
                    expr = term_mod.Difference((lhs_sub, rhs_expr))
                    stmt_exactness = exact
                elif stmt.op == "*":
                    kind = "assign"
                    expr = lanky_terms.Product((lhs_sub, rhs_expr))
                    stmt_exactness = None
                elif stmt.op == "/":
                    kind = "assign"
                    expr = lanky_terms.Quotient(lhs_sub, rhs_expr)
                    stmt_exactness = None
                else:
                    raise LIRLiftError(
                        f"Unsupported store operator {stmt.op!r} in region "
                        f"{kernel.name!r}; use optimize_lir() or "
                        "specialize_region_with_loopy()."
                    )

                dom = _make_isl_set(inames, constraints)
                stmt_order = (*order_prefix, pos)
                # Ensure order length equals len(inames) + 1.
                if len(stmt_order) < len(inames) + 1:
                    stmt_order = (
                        *stmt_order,
                        *(0,) * (len(inames) + 1 - len(stmt_order)),
                    )
                elif len(stmt_order) > len(inames) + 1:
                    stmt_order = stmt_order[: len(inames) + 1]

                stmts_out.append(
                    term_mod.Stmt(
                        id=_next_stmt_id(),
                        inames=inames,
                        domain=dom,
                        assignee=term_mod.Access(stmt.buffer, idx_exprs),
                        expr=expr,
                        kind=kind,
                        guard=None,
                        where=f"<lir:{kernel.name}>",
                        order=stmt_order,
                        exactness=stmt_exactness,
                        spelled=inames,
                    )
                )
                pos += 1
                idx += 1
                continue

            raise LIRLiftError(
                f"Unsupported statement {type(stmt).__name__} in region "
                f"{kernel.name!r}; use optimize_lir() or "
                "specialize_region_with_loopy()."
            )

    _lift_block(kernel.body, (), (), (), {})

    if not stmts_out:
        raise LIRLiftError(
            f"Region {kernel.name!r} contains no liftable affine array stores; "
            "use optimize_lir() or specialize_region_with_loopy()."
        )

    return term_mod.Term(
        name=kernel.name,
        params=tuple(term_params),
        sizes=(),
        stmts=tuple(stmts_out),
        post=None,
        temporaries=tuple(temporaries),
        scoped_temporaries=tuple(scoped_temps),
        binders=tuple(binders_seen.values()),
    )


def lift_region_to_schedule(
    region: LIRAffineRegion | LIRKernel,
    *,
    enclosing_kernel: LIRKernel | None = None,
    name: str | None = None,
    target: str = "c",
) -> Any:
    """Lift a canonical affine ``LIRAffineRegion`` or ``LIRKernel`` to a ``Schedule``.

    Preserves array names, dtypes, shapes, and symbolic parameters in the lifted
    :class:`~loopty.ir.term.Term` and returns a real :class:`~loopty.schedule.Schedule`
    supporting ``.tile(...)``, ``.split(...)``, ``.interchange(...)``,
    ``.vectorize(...)``, ``.unroll(...)``, ``.cache_private(...)``, S2 ISL checks,
    and optional ``.certify()`` L2 Lean certification.

    Raises :class:`LIRLiftError` (never silently dropping semantics) when the
    region contains unsupported constructs, directing callers to
    :func:`~loopty.ir.lir.optimize_lir` or
    :func:`~loopty.backends.loopy_outline.specialize_region_with_loopy`.
    """
    if isinstance(region, LIRAffineRegion):
        sub_kernel, _ = _synthesize_standalone_kernel_from_region(
            region, enclosing_kernel=enclosing_kernel, name=name
        )
    elif isinstance(region, LIRKernel):
        sub_kernel = replace(region, name=name) if name is not None else region
    else:
        raise LIRLiftError(
            "lift_region_to_schedule expects an LIRAffineRegion or LIRKernel, "
            f"got {type(region).__name__}"
        )

    term = _lift_lir_kernel_to_term(sub_kernel)
    return _make_lifted_schedule(term, target=target)
