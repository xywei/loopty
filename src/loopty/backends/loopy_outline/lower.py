# SPDX-License-Identifier: MIT
"""Lazy LIR-to-Loopy translation and affine-region specialization."""

from __future__ import annotations

from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from typing import Any

from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRBarrier,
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
    is_affine_expr,
    is_affine_region,
    verify_lir,
)

from .discover import (
    _analyze_stmts_io,
    _collect_expr_refs,
)
from .types import (
    OutlinedRegion,
    SpecializedLoopyRegion,
)


def _lir_type_to_numpy(dtype: LIRType) -> Any:
    import numpy as np

    mapping = {
        "f32": np.float32,
        "f64": np.float64,
        "i8": np.int8,
        "i16": np.int16,
        "i32": np.int32,
        "i64": np.int64,
        "u8": np.uint8,
        "u16": np.uint16,
        "u32": np.uint32,
        "u64": np.uint64,
        "bool": np.bool_,
    }
    return np.dtype(mapping[dtype.scalar])


def _resolve_loopy_target(target: str | Any) -> tuple[str, Any]:
    import loopy as lp

    if not isinstance(target, str):
        tname = type(target).__name__.lower()
        return tname, target
    key = target.strip().lower()
    if key in ("c", "c-source"):
        return "c", lp.CTarget()
    if key == "opencl":
        return "opencl", lp.OpenCLTarget()
    if key == "cuda":
        return "cuda", lp.CudaTarget()
    raise ValueError(
        f"Unsupported loopy target {target!r}; expected 'c', 'opencl', 'cuda', "
        "or a loopy Target instance"
    )


def _lir_expr_to_isl_str(
    expr: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
) -> str:
    """Format a strictly quasi-affine integer :class:`LIRExpr` as ISL text."""
    if isinstance(expr, LIRConst):
        return str(int(expr.value))
    if isinstance(expr, LIRVar):
        if expr.name in affine_aliases:
            return _lir_expr_to_isl_str(
                affine_aliases[expr.name], var_remap, affine_aliases
            )
        return var_remap.get(expr.name, expr.name)
    if isinstance(expr, LIRCast):
        return _lir_expr_to_isl_str(expr.expr, var_remap, affine_aliases)
    if isinstance(expr, LIRUnary) and expr.op == "-":
        inner = _lir_expr_to_isl_str(expr.operand, var_remap, affine_aliases)
        return f"(-({inner}))"
    if isinstance(expr, LIRBinary):
        lhs = _lir_expr_to_isl_str(expr.left, var_remap, affine_aliases)
        rhs = _lir_expr_to_isl_str(expr.right, var_remap, affine_aliases)
        if expr.op in ("+", "-", "*"):
            return f"({lhs} {expr.op} {rhs})"
        if expr.op == "//":
            return f"floor(({lhs}) / ({rhs}))"
        if expr.op == "%":
            return f"(({lhs}) mod ({rhs}))"
    raise ValueError(f"Expression {expr!r} is not representable as an ISL affine expr")


def _decompose_lower_bound(
    var_name: str,
    bound: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
) -> list[str]:
    """Emit ISL constraints for ``var_name >= bound``, splitting ``max(...)``."""
    if isinstance(bound, LIRBinary) and bound.op == "max":
        return _decompose_lower_bound(
            var_name, bound.left, var_remap, affine_aliases
        ) + _decompose_lower_bound(var_name, bound.right, var_remap, affine_aliases)
    b_str = _lir_expr_to_isl_str(bound, var_remap, affine_aliases)
    return [f"{b_str} <= {var_name}"]


def _decompose_upper_bound(
    var_name: str,
    bound: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
) -> list[str]:
    """Emit ISL constraints for ``var_name < bound``, splitting ``min(...)``."""
    if isinstance(bound, LIRBinary) and bound.op == "min":
        return _decompose_upper_bound(
            var_name, bound.left, var_remap, affine_aliases
        ) + _decompose_upper_bound(var_name, bound.right, var_remap, affine_aliases)
    b_str = _lir_expr_to_isl_str(bound, var_remap, affine_aliases)
    return [f"{var_name} < {b_str}"]


def _lir_expr_to_pymbolic(
    expr: LIRExpr,
    var_remap: Mapping[str, str],
    affine_aliases: Mapping[str, LIRExpr],
    *,
    inline_aliases: bool = False,
) -> Any:
    """Convert an :class:`LIRExpr` into a ``pymbolic`` expression for ``loopy``."""
    import loopy as lp
    import pymbolic.primitives as prim

    if isinstance(expr, LIRConst):
        if expr.dtype.is_bool:
            return bool(expr.value)
        if expr.dtype.is_float:
            return float(expr.value)
        return int(expr.value)

    if isinstance(expr, LIRVar):
        if inline_aliases and expr.name in affine_aliases:
            return _lir_expr_to_pymbolic(
                affine_aliases[expr.name],
                var_remap,
                affine_aliases,
                inline_aliases=True,
            )
        return prim.Variable(var_remap.get(expr.name, expr.name))

    if isinstance(expr, LIRUnary):
        inner = _lir_expr_to_pymbolic(
            expr.operand, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        if expr.op == "-":
            return -inner
        if expr.op == "!":
            return prim.LogicalNot(inner)
        if expr.op == "~":
            return prim.BitwiseNot(inner)
        raise ValueError(f"Unsupported unary op {expr.op!r} in lir_to_loopy")

    if isinstance(expr, LIRBinary):
        lhs = _lir_expr_to_pymbolic(
            expr.left, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        rhs = _lir_expr_to_pymbolic(
            expr.right, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        op = expr.op
        if op == "+":
            return lhs + rhs
        if op == "-":
            return lhs - rhs
        if op == "*":
            return lhs * rhs
        if op == "/":
            return prim.Quotient(lhs, rhs)
        if op == "//":
            return prim.FloorDiv(lhs, rhs)
        if op == "%":
            return prim.Remainder(lhs, rhs)
        if op == "pow":
            return prim.Power(lhs, rhs)
        if op == "min":
            return prim.Min((lhs, rhs))
        if op == "max":
            return prim.Max((lhs, rhs))
        if op in ("==", "!=", "<", "<=", ">", ">="):
            return prim.Comparison(lhs, op, rhs)
        if op == "&&":
            return prim.LogicalAnd((lhs, rhs))
        if op == "||":
            return prim.LogicalOr((lhs, rhs))
        raise ValueError(f"Unsupported binary op {op!r} in lir_to_loopy")

    if isinstance(expr, LIRSelect):
        return prim.If(
            _lir_expr_to_pymbolic(
                expr.cond, var_remap, affine_aliases, inline_aliases=inline_aliases
            ),
            _lir_expr_to_pymbolic(
                expr.then_val,
                var_remap,
                affine_aliases,
                inline_aliases=inline_aliases,
            ),
            _lir_expr_to_pymbolic(
                expr.else_val,
                var_remap,
                affine_aliases,
                inline_aliases=inline_aliases,
            ),
        )

    if isinstance(expr, LIRLoad):
        if not expr.indices:
            return prim.Variable(var_remap.get(expr.buffer, expr.buffer))
        # Inline affine aliases inside subscripts so loopy keeps exact affine access!
        idxs = tuple(
            _lir_expr_to_pymbolic(
                idx, var_remap, affine_aliases, inline_aliases=True
            )
            for idx in expr.indices
        )
        return prim.Subscript(prim.Variable(expr.buffer), idxs)

    if isinstance(expr, LIRCall):
        args_p = tuple(
            _lir_expr_to_pymbolic(
                a, var_remap, affine_aliases, inline_aliases=inline_aliases
            )
            for a in expr.args
        )
        return prim.Call(prim.Variable(expr.func), args_p)

    if isinstance(expr, LIRCast):
        inner = _lir_expr_to_pymbolic(
            expr.expr, var_remap, affine_aliases, inline_aliases=inline_aliases
        )
        return lp.TypeCast(_lir_type_to_numpy(expr.dtype), inner)

    raise TypeError(f"Unsupported LIRExpr in lir_to_loopy: {type(expr).__name__}")


def _extract_emitted_c_arg_order(cgr: Any) -> tuple[str, ...]:
    """Extract exact parameter names emitted by ``loopy`` from its codegen AST."""
    if not getattr(cgr, "device_programs", None):
        return ()

    def _decl_name(decl: Any) -> str:
        cur = decl
        while hasattr(cur, "subdecl"):
            cur = cur.subdecl
        return str(cur.name)

    dp = cgr.device_programs[0]
    ast_node = getattr(dp, "ast", None)
    if ast_node is None or not hasattr(ast_node, "contents"):
        return ()
    for item in ast_node.contents:
        if hasattr(item, "fdecl"):
            fd = item.fdecl
            while not hasattr(fd, "arg_decls") and hasattr(fd, "subdecl"):
                fd = fd.subdecl
            if hasattr(fd, "arg_decls"):
                return tuple(_decl_name(d) for d in fd.arg_decls)
    return ()


def _subst_lir_var_simple(expr: LIRExpr, var: str, repl: LIRExpr) -> LIRExpr:
    """Substitute ``LIRVar(var)`` with ``repl`` inside a pure affine ``LIRExpr``."""
    if isinstance(expr, LIRVar):
        return repl if expr.name == var else expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op, _subst_lir_var_simple(expr.operand, var, repl), expr.dtype
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _subst_lir_var_simple(expr.left, var, repl),
            _subst_lir_var_simple(expr.right, var, repl),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_subst_lir_var_simple(expr.expr, var, repl), expr.dtype)
    return expr


def _collect_param_index_assumptions(
    lir_kernel: LIRKernel,
    int_params: set[str],
) -> tuple[list[str], set[str]]:
    """Infer ISL parameter-bound assumptions for parameter-indexed subscripts.

    When an affine region is outlined from an enclosing CSR, chunked-ragged, or
    ``LIRWhile`` loop, outer indices such as ``row``, ``p``, ``p_chunk``, or
    ``node`` become scalar ``ValueArg``s indexing buffer parameters like
    ``vals[p, bi, bj]`` or ``vals[p_chunk + dp]``. Emitting the corresponding
    parameter range assumptions (``0 <= p < nnz``, ``0 <= p_chunk`` and
    ``p_chunk + 3 < nnz``) allows ``loopy``'s static bounds checker (including
    on ``loopy`` main / ``namedisl``) to establish in-bounds accesses cleanly.
    """
    buf_shapes: dict[str, tuple[LIRExpr, ...]] = {
        p.name: p.shape for p in lir_kernel.params if p.is_buffer
    }
    clauses: list[str] = []
    seen_clauses: set[str] = set()
    used_params: set[str] = set()

    def _add_clause(clause: str, params_used: set[str]) -> None:
        if clause not in seen_clauses:
            seen_clauses.add(clause)
            clauses.append(clause)
            used_params.update(params_used)

    def _note_access(
        buf_name: str,
        indices: Sequence[LIRExpr],
        loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]],
    ) -> None:
        shape = buf_shapes.get(buf_name)
        if shape is None or len(indices) != len(shape):
            return
        all_affine = int_params | set(loop_bounds)
        for idx_expr, dim_expr in zip(indices, shape, strict=True):
            if not is_affine_expr(dim_expr, int_params, allow_piecewise=False):
                continue
            dvars: set[str] = set()
            _collect_expr_refs(dim_expr, dvars, set())
            dim_isl = _lir_expr_to_isl_str(dim_expr, {}, {})

            if is_affine_expr(idx_expr, int_params, allow_piecewise=False):
                ivars: set[str] = set()
                _collect_expr_refs(idx_expr, ivars, set())
                if not ivars:
                    continue
                idx_isl = _lir_expr_to_isl_str(idx_expr, {}, {})
                _add_clause(
                    f"0 <= {idx_isl} and {idx_isl} < {dim_isl}",
                    ivars | dvars,
                )
            elif is_affine_expr(idx_expr, all_affine, allow_piecewise=False):
                ivars = set()
                _collect_expr_refs(idx_expr, ivars, set())
                used_p = ivars & int_params
                used_l = ivars & set(loop_bounds)
                if not used_p or len(used_l) != 1:
                    continue
                lv = next(iter(used_l))
                lo_b, hi_b = loop_bounds[lv]
                if not is_affine_expr(
                    lo_b, int_params, allow_piecewise=False
                ) or not is_affine_expr(hi_b, int_params, allow_piecewise=False):
                    continue
                one = LIRConst(1, LIRType("i64"))
                hi_last = LIRBinary("-", hi_b, one, LIRType("i64"))
                lo_e = _subst_lir_var_simple(idx_expr, lv, lo_b)
                hi_e = _subst_lir_var_simple(idx_expr, lv, hi_last)
                if not is_affine_expr(
                    lo_e, int_params, allow_piecewise=False
                ) or not is_affine_expr(hi_e, int_params, allow_piecewise=False):
                    continue
                p_all = set(dvars)
                _collect_expr_refs(lo_e, p_all, set())
                _collect_expr_refs(hi_e, p_all, set())
                lo_isl = _lir_expr_to_isl_str(lo_e, {}, {})
                hi_isl = _lir_expr_to_isl_str(hi_e, {}, {})
                _add_clause(
                    f"0 <= {lo_isl} and {lo_isl} < {dim_isl} "
                    f"and 0 <= {hi_isl} and {hi_isl} < {dim_isl}",
                    p_all & int_params,
                )

    def _walk_expr(
        expr: LIRExpr, loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]]
    ) -> None:
        if isinstance(expr, LIRUnary):
            _walk_expr(expr.operand, loop_bounds)
        elif isinstance(expr, LIRBinary):
            _walk_expr(expr.left, loop_bounds)
            _walk_expr(expr.right, loop_bounds)
        elif isinstance(expr, LIRSelect):
            _walk_expr(expr.cond, loop_bounds)
            _walk_expr(expr.then_val, loop_bounds)
            _walk_expr(expr.else_val, loop_bounds)
        elif isinstance(expr, LIRLoad):
            _note_access(expr.buffer, expr.indices, loop_bounds)
            for idx in expr.indices:
                _walk_expr(idx, loop_bounds)
        elif isinstance(expr, LIRCall):
            for arg in expr.args:
                _walk_expr(arg, loop_bounds)
        elif isinstance(expr, LIRCast):
            _walk_expr(expr.expr, loop_bounds)

    def _walk_stmts(
        stmts: Sequence[LIRStmt], loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]]
    ) -> None:
        for s in stmts:
            if isinstance(s, LIRAlloc):
                if s.init is not None:
                    _walk_expr(s.init, loop_bounds)
            elif isinstance(s, LIRLet):
                _walk_expr(s.value, loop_bounds)
            elif isinstance(s, LIRStore):
                if s.indices:
                    _note_access(s.buffer, s.indices, loop_bounds)
                    for idx in s.indices:
                        _walk_expr(idx, loop_bounds)
                _walk_expr(s.value, loop_bounds)
            elif isinstance(s, LIRFor):
                next_bounds = dict(loop_bounds)
                next_bounds[s.var] = (s.start, s.stop)
                _walk_stmts(s.body, next_bounds)
            elif isinstance(s, LIRIf):
                _walk_expr(s.cond, loop_bounds)
                _walk_stmts(s.then_body, loop_bounds)
                _walk_stmts(s.else_body, loop_bounds)
            elif isinstance(s, LIRAffineRegion):
                _walk_stmts(s.body, loop_bounds)

    _walk_stmts(lir_kernel.body, {})
    return clauses, used_params


def lir_to_loopy(
    lir_kernel: LIRKernel,
    *,
    target: str | Any = "c",
) -> Any:
    """Translate a strictly affine :class:`LIRKernel` to a ``loopy.TranslationUnit``.

    Imports ``loopy`` and ``pymbolic`` lazily on invocation. Raises
    :class:`ValueError` if ``lir_kernel`` fails :func:`verify_lir` or is not
    strictly quasi-affine.
    """
    import loopy as lp
    import pymbolic.primitives as prim

    errors = verify_lir(lir_kernel)
    if errors:
        raise ValueError(
            f"Cannot lower invalid LIRKernel {lir_kernel.name!r} to loopy: "
            + "; ".join(errors)
        )

    int_params = {
        p.name for p in lir_kernel.params if not p.is_buffer and p.dtype.is_int
    }
    if not is_affine_region(lir_kernel.body, affine_vars=int_params):
        raise ValueError(
            f"LIRKernel {lir_kernel.name!r} is not strictly quasi-affine and "
            "cannot be lowered to LoopyBackend directly; outline affine "
            "sub-regions first with find_affine_regions() / outline_affine_region()."
        )

    _tname, lp_target = _resolve_loopy_target(target)

    # Determine which buffer parameters are read / written.
    _lv, bufs_read, bufs_written, _osw, _td, _lvs, _hl = _analyze_stmts_io(
        lir_kernel.body
    )

    kernel_data: list[Any] = []
    used_names: set[str] = set()
    scalar_alloc_names: set[str] = set()

    for p in lir_kernel.params:
        used_names.add(p.name)
        np_dt = _lir_type_to_numpy(p.dtype)
        if p.is_buffer:
            shape_pym = tuple(
                _lir_expr_to_pymbolic(dim, {}, {}, inline_aliases=True)
                for dim in p.shape
            )
            is_out = (p.name in bufs_written) and (not p.readonly)
            is_in = (p.name in bufs_read) or (not is_out)
            kernel_data.append(
                lp.GlobalArg(
                    p.name,
                    dtype=np_dt,
                    shape=shape_pym,
                    is_input=is_in,
                    is_output=is_out,
                )
            )
        else:
            kernel_data.append(lp.ValueArg(p.name, dtype=np_dt))

    domains: list[str] = []
    instructions: list[Any] = []
    used_inames: set[str] = set()
    insn_counter = 0

    def _fresh_insn_id(prefix: str = "insn") -> str:
        nonlocal insn_counter
        iid = f"{prefix}_{insn_counter}"
        insn_counter += 1
        return iid

    def _alloc_iname(base: str) -> str:
        if base not in used_inames and base not in used_names:
            used_inames.add(base)
            return base
        k = 1
        while f"{base}_{k}" in used_inames or f"{base}_{k}" in used_names:
            k += 1
        chosen = f"{base}_{k}"
        used_inames.add(chosen)
        return chosen

    def _alloc_temp_name(base: str) -> str:
        if base not in used_names and base not in used_inames:
            used_names.add(base)
            return base
        k = 1
        while f"{base}_{k}" in used_names or f"{base}_{k}" in used_inames:
            k += 1
        chosen = f"{base}_{k}"
        used_names.add(chosen)
        return chosen

    def _emit_stmts(
        stmts: Sequence[LIRStmt],
        inames: tuple[str, ...],
        constraints: tuple[str, ...],
        predicates: frozenset[Any],
        var_remap: dict[str, str],
        affine_aliases: dict[str, LIRExpr],
        prev_ids: list[str],
    ) -> list[str]:
        cur_prev = list(prev_ids)
        local_remap = dict(var_remap)
        local_aliases = dict(affine_aliases)
        local_int_vars = set(int_params) | set(inames) | set(local_aliases)

        for stmt in stmts:
            if isinstance(stmt, LIRAffineRegion):
                cur_prev = _emit_stmts(
                    stmt.body,
                    inames,
                    constraints,
                    predicates,
                    local_remap,
                    local_aliases,
                    cur_prev,
                )

            elif isinstance(stmt, LIRAlloc):
                tname = _alloc_temp_name(stmt.name)
                local_remap[stmt.name] = tname
                np_dt = _lir_type_to_numpy(stmt.dtype)
                lp_aspace = (
                    lp.AddressSpace.LOCAL
                    if stmt.address_space is AddressSpace.SHARED
                    else lp.AddressSpace.PRIVATE
                )
                if not stmt.is_buffer:
                    scalar_alloc_names.add(tname)
                    kernel_data.append(
                        lp.TemporaryVariable(
                            tname,
                            dtype=np_dt,
                            shape=(),
                            address_space=lp_aspace,
                        )
                    )
                    if stmt.init is not None:
                        iid = _fresh_insn_id(f"init_{tname}")
                        instructions.append(
                            lp.Assignment(
                                prim.Variable(tname),
                                _lir_expr_to_pymbolic(
                                    stmt.init, local_remap, local_aliases
                                ),
                                id=iid,
                                within_inames=frozenset(inames),
                                predicates=predicates,
                                depends_on=frozenset(cur_prev),
                            )
                        )
                        cur_prev = [iid]
                else:
                    shape_pym = tuple(
                        _lir_expr_to_pymbolic(
                            d, local_remap, local_aliases, inline_aliases=True
                        )
                        for d in stmt.shape
                    )
                    kernel_data.append(
                        lp.TemporaryVariable(
                            tname,
                            dtype=np_dt,
                            shape=shape_pym,
                            address_space=lp_aspace,
                        )
                    )
                    if stmt.init is not None:
                        init_inames: list[str] = []
                        init_constraints = list(constraints)
                        for ax, dim in enumerate(stmt.shape):
                            iname = _alloc_iname(f"__init_{tname}_{ax}")
                            init_inames.append(iname)
                            dim_isl = _lir_expr_to_isl_str(
                                dim, local_remap, local_aliases
                            )
                            init_constraints.append(f"0 <= {iname} < {dim_isl}")
                        all_init_inames = (*inames, *init_inames)
                        dom_str = (
                            f"{{ [{', '.join(all_init_inames)}] : "
                            f"{' and '.join(init_constraints)} }}"
                        )
                        domains.append(dom_str)
                        iid = _fresh_insn_id(f"init_{tname}")
                        instructions.append(
                            lp.Assignment(
                                prim.Subscript(
                                    prim.Variable(tname),
                                    tuple(prim.Variable(n) for n in init_inames),
                                ),
                                _lir_expr_to_pymbolic(
                                    stmt.init, local_remap, local_aliases
                                ),
                                id=iid,
                                within_inames=frozenset(all_init_inames),
                                predicates=predicates,
                                depends_on=frozenset(cur_prev),
                            )
                        )
                        cur_prev = [iid]

            elif isinstance(stmt, LIRLet):
                # Track pure affine integer lets as inlined aliases for subscripts.
                if is_affine_expr(
                    stmt.value, local_int_vars, allow_piecewise=False
                ):
                    local_aliases[stmt.name] = stmt.value
                    local_int_vars.add(stmt.name)
                tname = _alloc_temp_name(stmt.name)
                local_remap[stmt.name] = tname
                np_dt = _lir_type_to_numpy(stmt.resolved_dtype)
                kernel_data.append(
                    lp.TemporaryVariable(
                        tname,
                        dtype=np_dt,
                        shape=(),
                        address_space=lp.AddressSpace.PRIVATE,
                    )
                )
                iid = _fresh_insn_id(f"let_{tname}")
                instructions.append(
                    lp.Assignment(
                        prim.Variable(tname),
                        _lir_expr_to_pymbolic(
                            stmt.value, local_remap, local_aliases
                        ),
                        id=iid,
                        within_inames=frozenset(inames),
                        predicates=predicates,
                        depends_on=frozenset(cur_prev),
                    )
                )
                cur_prev = [iid]

            elif isinstance(stmt, LIRStore):
                target_buf = local_remap.get(stmt.buffer, stmt.buffer)
                if not stmt.indices:
                    lhs: Any = prim.Variable(target_buf)
                else:
                    idxs = tuple(
                        _lir_expr_to_pymbolic(
                            idx, local_remap, local_aliases, inline_aliases=True
                        )
                        for idx in stmt.indices
                    )
                    lhs = prim.Subscript(prim.Variable(target_buf), idxs)
                val_p = _lir_expr_to_pymbolic(
                    stmt.value, local_remap, local_aliases
                )
                if stmt.op is None:
                    rhs = val_p
                elif stmt.op == "+":
                    rhs = lhs + val_p
                elif stmt.op == "-":
                    rhs = lhs - val_p
                elif stmt.op == "*":
                    rhs = lhs * val_p
                elif stmt.op == "/":
                    rhs = prim.Quotient(lhs, val_p)
                else:
                    raise ValueError(f"Unsupported store op {stmt.op!r}")
                iid = _fresh_insn_id("store")
                instructions.append(
                    lp.Assignment(
                        lhs,
                        rhs,
                        id=iid,
                        within_inames=frozenset(inames),
                        predicates=predicates,
                        depends_on=frozenset(cur_prev),
                    )
                )
                cur_prev = [iid]

            elif isinstance(stmt, LIRFor):
                lp_iname = _alloc_iname(stmt.var)
                loop_remap = dict(local_remap)
                loop_remap[stmt.var] = lp_iname

                lb_cs = _decompose_lower_bound(
                    lp_iname, stmt.start, local_remap, local_aliases
                )
                ub_cs = _decompose_upper_bound(
                    lp_iname, stmt.stop, local_remap, local_aliases
                )
                step_cs: list[str] = []
                if isinstance(stmt.step, LIRConst) and int(stmt.step.value) > 1:
                    s_val = int(stmt.step.value)
                    start_isl = _lir_expr_to_isl_str(
                        stmt.start, local_remap, local_aliases
                    )
                    step_cs.append(f"({lp_iname} - ({start_isl})) % {s_val} = 0")

                new_inames = (*inames, lp_iname)
                new_constraints = (*constraints, *lb_cs, *ub_cs, *step_cs)

                before_count = len(instructions)
                cur_prev = _emit_stmts(
                    stmt.body,
                    new_inames,
                    new_constraints,
                    predicates,
                    loop_remap,
                    local_aliases,
                    cur_prev,
                )
                if len(instructions) > before_count:
                    dom_str = (
                        f"{{ [{', '.join(new_inames)}] : "
                        f"{' and '.join(new_constraints)} }}"
                    )
                    if dom_str not in domains:
                        domains.append(dom_str)

            elif isinstance(stmt, LIRIf):
                cond_p = _lir_expr_to_pymbolic(
                    stmt.cond, local_remap, local_aliases, inline_aliases=True
                )
                then_prev = _emit_stmts(
                    stmt.then_body,
                    inames,
                    constraints,
                    predicates | {cond_p},
                    local_remap,
                    local_aliases,
                    cur_prev,
                )
                if stmt.else_body:
                    else_prev = _emit_stmts(
                        stmt.else_body,
                        inames,
                        constraints,
                        predicates | {prim.LogicalNot(cond_p)},
                        local_remap,
                        local_aliases,
                        cur_prev,
                    )
                    cur_prev = list(dict.fromkeys([*then_prev, *else_prev]))
                else:
                    cur_prev = then_prev

            elif isinstance(stmt, LIRBarrier):
                iid = _fresh_insn_id("barrier")
                instructions.append(
                    lp.BarrierInstruction(
                        id=iid,
                        synchronization_kind=(
                            "local"
                            if stmt.scope is AddressSpace.SHARED
                            else "global"
                        ),
                        within_inames=frozenset(inames),
                        depends_on=frozenset(cur_prev),
                    )
                )
                cur_prev = [iid]

            else:
                raise ValueError(
                    f"Unsupported statement {type(stmt).__name__} in lir_to_loopy"
                )

        return cur_prev

    _emit_stmts(lir_kernel.body, (), (), frozenset(), {}, {}, [])

    # Prune prefix domains subsumed by deeper child domains with identical prefix.
    pruned_domains: list[str] = []
    if not domains:
        pruned_domains = ["{ : }"]
    else:
        # Keep every distinct domain leaf (loopy accepts domain forests directly).
        # Drop any shorter domain whose iname set is a strict subset of a later
        # domain that already includes all of its constraints.
        seen_sets: list[tuple[frozenset[str], str]] = []
        for dom in domains:
            head = dom.split(":", 1)[0]
            bracket = head[head.find("[") + 1 : head.find("]")]
            in_set = frozenset(x.strip() for x in bracket.split(",") if x.strip())
            seen_sets.append((in_set, dom))
        for idx, (in_set, dom) in enumerate(seen_sets):
            subsumed = False
            for jdx, (other_set, other_dom) in enumerate(seen_sets):
                if idx != jdx and in_set < other_set:
                    # Check all constraints in dom appear in other_dom.
                    c_part = dom.split(":", 1)[1].rstrip(" }").strip()
                    if c_part in other_dom:
                        subsumed = True
                        break
            if not subsumed:
                pruned_domains.append(dom)

    tunit = lp.make_kernel(
        pruned_domains,
        instructions,
        kernel_data,
        name=lir_kernel.name,
        target=lp_target,
        lang_version=(2018, 2),
    )
    assumption_clauses, assumption_params = _collect_param_index_assumptions(
        lir_kernel, int_params
    )
    if assumption_clauses:
        import islpy as isl

        from loopty.verify.named import to_named_set

        param_list = ", ".join(sorted(assumption_params))
        bset = isl.BasicSet(
            f"[{param_list}] -> {{ : {' and '.join(assumption_clauses)} }}"
        )
        tunit = lp.assume(tunit, to_named_set(bset))
    return tunit


def _apply_loopy_transform(tunit: Any, transform: Any) -> tuple[Any, str]:
    """Apply a callable or declarative tuple transform to a ``loopy`` tunit."""
    import loopy as lp

    if callable(transform):
        label = getattr(transform, "__name__", repr(transform))
        return transform(tunit), label
    if isinstance(transform, tuple) and transform and isinstance(transform[0], str):
        op_name = transform[0]
        fn = getattr(lp, op_name, None)
        if not callable(fn):
            raise ValueError(f"Unknown loopy transform {op_name!r}")
        if len(transform) >= 2 and isinstance(transform[-1], Mapping):
            pos_args = transform[1:-1]
            kw_args = dict(transform[-1])
        else:
            pos_args = transform[1:]
            kw_args = {}
        return fn(tunit, *pos_args, **kw_args), f"loopy.{op_name}"
    raise TypeError(
        "Each transform must be a callable(tunit) -> tunit or a tuple "
        f"(loopy_fn_name, *args[, kwargs_dict]); got {transform!r}"
    )


def specialize_region_with_loopy(
    outlined_region: OutlinedRegion | LIRKernel,
    *,
    transforms: Sequence[Callable[[Any], Any] | tuple[Any, ...]] = (),
    target: str | Any = "c",
) -> SpecializedLoopyRegion:
    """Translate an outlined affine region to ``loopy``, transform, and emit code.

    Accepts either an :class:`OutlinedRegion` or a standalone affine
    :class:`LIRKernel`. Lazily imports ``loopy`` only when invoked.
    """
    import loopy as lp

    lir_kernel = (
        outlined_region.kernel
        if isinstance(outlined_region, OutlinedRegion)
        else outlined_region
    )
    target_name, lp_target = _resolve_loopy_target(target)
    tunit = lir_to_loopy(lir_kernel, target=lp_target)

    applied: list[str] = []
    for tf in transforms:
        tunit, label = _apply_loopy_transform(tunit, tf)
        applied.append(label)

    cgr = lp.generate_code_v2(tunit)
    code = cgr.device_code()
    arg_order = _extract_emitted_c_arg_order(cgr)
    if not arg_order:
        arg_order = tuple(a.name for a in tunit.default_entrypoint.args)

    return SpecializedLoopyRegion(
        name=lir_kernel.name,
        lir_kernel=lir_kernel,
        loopy_tunit=tunit,
        loopy_kernel=tunit.default_entrypoint,
        target=target_name,
        code=code,
        arg_order=arg_order,
        transforms_applied=tuple(applied),
    )
