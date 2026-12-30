# SPDX-License-Identifier: MIT
"""Structural quasi-affine region predicates and affine LIR expression builders."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from loopty.ir.lir.nodes import (
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
)
from loopty.ir.lir.types import (
    _CMP_BINARY_OPS,
    _LOGIC_BINARY_OPS,
    BOOL,
    I64,
)


def _eval_const_int(expr: LIRExpr) -> int | None:
    """Evaluate a constant integer LIR expression if purely constant."""
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            return int(expr.value)
        return None
    if isinstance(expr, LIRUnary) and expr.op == "-":
        val = _eval_const_int(expr.operand)
        return None if val is None else -val
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _eval_const_int(expr.expr)
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        lv = _eval_const_int(expr.left)
        rv = _eval_const_int(expr.right)
        if lv is None or rv is None:
            return None
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "//" and rv != 0:
            return lv // rv
        if expr.op == "%" and rv != 0:
            return lv % rv
        if expr.op == "min":
            return min(lv, rv)
        if expr.op == "max":
            return max(lv, rv)
    return None


def is_affine_expr(
    expr: LIRExpr,
    affine_vars: Collection[str],
    *,
    allow_piecewise: bool = True,
) -> bool:
    """Return True if ``expr`` is a strictly quasi-affine integer expression.

    Quasi-affine expressions permit integer constants, variables in
    ``affine_vars``, unary negation, ``+``/``-``, multiplication where at least
    one factor is a compile-time integer constant, floor-division ``//`` and
    modulo ``%`` by a positive compile-time integer constant, integer casts,
    and (when ``allow_piecewise=True``) ``min``/``max`` of quasi-affine terms.
    Indirect memory loads (:class:`LIRLoad`), non-linear products ``i * j``,
    function calls, and non-affine variables return ``False``.
    """
    allowed = (
        affine_vars
        if isinstance(affine_vars, (set, frozenset))
        else set(affine_vars)
    )

    def _check(node: LIRExpr) -> bool:
        if isinstance(node, LIRConst):
            return node.dtype.is_int and not isinstance(node.value, bool)
        if isinstance(node, LIRVar):
            return node.dtype.is_int and node.name in allowed
        if isinstance(node, LIRUnary):
            return node.op == "-" and node.dtype.is_int and _check(node.operand)
        if isinstance(node, LIRCast):
            return node.dtype.is_int and _check(node.expr)
        if isinstance(node, LIRBinary):
            if not node.dtype.is_int:
                return False
            if node.op in ("+", "-"):
                return _check(node.left) and _check(node.right)
            if node.op == "*":
                lc = _eval_const_int(node.left)
                rc = _eval_const_int(node.right)
                if lc is not None:
                    return _check(node.right)
                if rc is not None:
                    return _check(node.left)
                return False
            if node.op in ("//", "%"):
                rc = _eval_const_int(node.right)
                return rc is not None and rc > 0 and _check(node.left)
            if node.op in ("min", "max"):
                return allow_piecewise and _check(node.left) and _check(node.right)
            return False
        return False

    return _check(expr)


def _is_affine_cond(expr: LIRExpr, affine_vars: set[str]) -> bool:
    """Return True if ``expr`` is a boolean combination of quasi-affine comparisons."""
    if isinstance(expr, LIRConst):
        return expr.dtype.is_bool
    if isinstance(expr, LIRUnary):
        return expr.op == "!" and _is_affine_cond(expr.operand, affine_vars)
    if isinstance(expr, LIRBinary):
        if expr.op in _LOGIC_BINARY_OPS:
            return _is_affine_cond(expr.left, affine_vars) and _is_affine_cond(
                expr.right, affine_vars
            )
        if expr.op in _CMP_BINARY_OPS:
            return is_affine_expr(
                expr.left, affine_vars, allow_piecewise=True
            ) and is_affine_expr(expr.right, affine_vars, allow_piecewise=True)
    return False


def _expr_has_only_affine_loads(expr: LIRExpr, affine_vars: set[str]) -> bool:
    """Return True if every :class:`LIRLoad` inside ``expr`` uses affine indices."""
    if isinstance(expr, (LIRConst, LIRVar)):
        return True
    if isinstance(expr, LIRUnary):
        return _expr_has_only_affine_loads(expr.operand, affine_vars)
    if isinstance(expr, LIRBinary):
        return _expr_has_only_affine_loads(
            expr.left, affine_vars
        ) and _expr_has_only_affine_loads(expr.right, affine_vars)
    if isinstance(expr, LIRSelect):
        return (
            _expr_has_only_affine_loads(expr.cond, affine_vars)
            and _expr_has_only_affine_loads(expr.then_val, affine_vars)
            and _expr_has_only_affine_loads(expr.else_val, affine_vars)
        )
    if isinstance(expr, LIRLoad):
        return all(
            is_affine_expr(idx, affine_vars, allow_piecewise=False)
            for idx in expr.indices
        )
    if isinstance(expr, LIRCall):
        return all(
            _expr_has_only_affine_loads(arg, affine_vars) for arg in expr.args
        )
    if isinstance(expr, LIRCast):
        return _expr_has_only_affine_loads(expr.expr, affine_vars)
    return False


def is_affine_region(
    stmts: Sequence[LIRStmt],
    *,
    affine_vars: Collection[str] = (),
    mutated_scalars: Collection[str] = (),
) -> bool:
    """Return True if ``stmts`` forms a strictly quasi-affine LIR sub-region.

    Rejects :class:`LIRWhile`, :class:`LIRKernelCall`, non-affine loop bounds
    or non-constant loop strides, data-dependent :class:`LIRIf` conditions,
    indirect buffer subscripts (e.g. ``A[row_ptr[i]]``), and any index or bound
    referencing a scalar mutated within the region.
    """
    mutated: set[str] = set(mutated_scalars)

    def _collect_mutated_scalars(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, LIRStore) and not s.indices:
                mutated.add(s.buffer)
            elif isinstance(s, LIRFor):
                _collect_mutated_scalars(s.body)
            elif isinstance(s, LIRWhile):
                _collect_mutated_scalars(s.body)
            elif isinstance(s, LIRIf):
                _collect_mutated_scalars(s.then_body)
                _collect_mutated_scalars(s.else_body)
            elif isinstance(s, LIRAffineRegion):
                _collect_mutated_scalars(s.body)

    _collect_mutated_scalars(stmts)

    def _check_block(block: Sequence[LIRStmt], cur_affine: set[str]) -> bool:
        local_affine = set(cur_affine) - mutated
        for s in block:
            if isinstance(s, (LIRWhile, LIRKernelCall, LIRForeignCall)):
                return False
            if isinstance(s, LIRAlloc):
                if not all(
                    is_affine_expr(dim, local_affine, allow_piecewise=False)
                    for dim in s.shape
                ):
                    return False
                if s.init is not None and not _expr_has_only_affine_loads(
                    s.init, local_affine
                ):
                    return False
                if not s.is_buffer:
                    # Mutable scalar alloc cannot appear as an affine index var.
                    local_affine.discard(s.name)
            elif isinstance(s, LIRLet):
                if not _expr_has_only_affine_loads(s.value, local_affine):
                    return False
                if (
                    s.name not in mutated
                    and is_affine_expr(s.value, local_affine, allow_piecewise=False)
                ):
                    local_affine.add(s.name)
                else:
                    local_affine.discard(s.name)
            elif isinstance(s, LIRStore):
                if not all(
                    is_affine_expr(idx, local_affine, allow_piecewise=False)
                    for idx in s.indices
                ):
                    return False
                if not _expr_has_only_affine_loads(s.value, local_affine):
                    return False
            elif isinstance(s, LIRAtomic):
                if not all(
                    is_affine_expr(idx, local_affine, allow_piecewise=False)
                    for idx in s.indices
                ):
                    return False
                if not _expr_has_only_affine_loads(s.value, local_affine):
                    return False
            elif isinstance(s, LIRFor):
                step_val = _eval_const_int(s.step)
                if step_val is None or step_val <= 0:
                    return False
                if not is_affine_expr(
                    s.start, local_affine, allow_piecewise=True
                ) or not is_affine_expr(s.stop, local_affine, allow_piecewise=True):
                    return False
                body_affine = set(local_affine)
                if s.var not in mutated:
                    body_affine.add(s.var)
                if not _check_block(s.body, body_affine):
                    return False
            elif isinstance(s, LIRIf):
                if not _is_affine_cond(s.cond, local_affine):
                    return False
                if not _check_block(s.then_body, local_affine):
                    return False
                if s.else_body and not _check_block(s.else_body, local_affine):
                    return False
            elif isinstance(s, LIRAffineRegion):
                if not _check_block(s.body, local_affine):
                    return False
            elif isinstance(s, LIRBarrier):
                continue
            else:
                return False
        return True

    return _check_block(stmts, set(affine_vars))


def _build_affine_expr(
    cst: int,
    terms: Sequence[tuple[int, str]],
) -> LIRExpr:
    """Build a simplified ``i64`` LIR expression for ``cst + sum(c * name)``."""
    pos_parts: list[LIRExpr] = []
    neg_parts: list[LIRExpr] = []

    for coeff, name in terms:
        if coeff == 0:
            continue
        var = LIRVar(name, I64)
        if coeff == 1:
            pos_parts.append(var)
        elif coeff == -1:
            neg_parts.append(var)
        elif coeff > 0:
            pos_parts.append(LIRBinary("*", LIRConst(coeff, I64), var, I64))
        else:
            neg_parts.append(LIRBinary("*", LIRConst(-coeff, I64), var, I64))

    if cst > 0:
        pos_parts.append(LIRConst(cst, I64))
    elif cst < 0:
        neg_parts.append(LIRConst(-cst, I64))

    if not pos_parts and not neg_parts:
        return LIRConst(0, I64)

    expr: LIRExpr | None = None
    for part in pos_parts:
        expr = part if expr is None else LIRBinary("+", expr, part, I64)

    if expr is None:
        first = neg_parts[0]
        if isinstance(first, LIRConst):
            expr = LIRConst(-int(first.value), I64)
        else:
            expr = LIRUnary("-", first, I64)
        for part in neg_parts[1:]:
            expr = LIRBinary("-", expr, part, I64)
    else:
        for part in neg_parts:
            expr = LIRBinary("-", expr, part, I64)

    return expr


def _conjoin(conds: Sequence[LIRExpr]) -> LIRExpr | None:
    if not conds:
        return None
    acc = conds[0]
    for c in conds[1:]:
        acc = LIRBinary("&&", acc, c, BOOL)
    return acc


def _const_trip_upper(start: LIRExpr, stop: LIRExpr) -> int | None:
    """Infer a small positive upper bound on ``stop - start`` when obvious."""
    if isinstance(start, LIRConst) and not isinstance(start.value, bool):
        lo = int(start.value)
        if isinstance(stop, LIRConst) and not isinstance(stop.value, bool):
            hi = int(stop.value)
            return hi - lo if hi > lo else None
        if isinstance(stop, LIRBinary) and stop.op == "min":
            for branch in (stop.left, stop.right):
                if isinstance(branch, LIRConst) and not isinstance(branch.value, bool):
                    hi = int(branch.value)
                    if hi > lo:
                        return hi - lo
    return None


def _collect_expr_var_names(expr: LIRExpr) -> set[str]:
    """Return every scalar variable name referenced inside ``expr``."""
    found: set[str] = set()

    def _walk(node: LIRExpr) -> None:
        if isinstance(node, LIRVar):
            found.add(node.name)
        elif isinstance(node, LIRUnary):
            _walk(node.operand)
        elif isinstance(node, LIRBinary):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, LIRSelect):
            _walk(node.cond)
            _walk(node.then_val)
            _walk(node.else_val)
        elif isinstance(node, LIRLoad):
            for idx in node.indices:
                _walk(idx)
        elif isinstance(node, LIRCall):
            for arg in node.args:
                _walk(arg)
        elif isinstance(node, LIRCast):
            _walk(node.expr)

    _walk(expr)
    return found


def _resolve_lets_in_expr(
    expr: LIRExpr,
    let_defs: Mapping[str, LIRExpr],
    *,
    _depth: int = 0,
    _seen: frozenset[str] = frozenset(),
) -> LIRExpr:
    """Expand immutable ``LIRLet`` bindings inside an integer index expression."""
    if not let_defs or _depth >= 16:
        return expr
    if isinstance(expr, LIRVar):
        if expr.name in let_defs and expr.name not in _seen:
            return _resolve_lets_in_expr(
                let_defs[expr.name],
                let_defs,
                _depth=_depth + 1,
                _seen=_seen | {expr.name},
            )
        return expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op,
            _resolve_lets_in_expr(
                expr.operand, let_defs, _depth=_depth + 1, _seen=_seen
            ),
            expr.dtype,
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _resolve_lets_in_expr(expr.left, let_defs, _depth=_depth + 1, _seen=_seen),
            _resolve_lets_in_expr(expr.right, let_defs, _depth=_depth + 1, _seen=_seen),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(
            _resolve_lets_in_expr(expr.expr, let_defs, _depth=_depth + 1, _seen=_seen),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _resolve_lets_in_expr(expr.cond, let_defs, _depth=_depth + 1, _seen=_seen),
            _resolve_lets_in_expr(
                expr.then_val, let_defs, _depth=_depth + 1, _seen=_seen
            ),
            _resolve_lets_in_expr(
                expr.else_val, let_defs, _depth=_depth + 1, _seen=_seen
            ),
            expr.dtype,
        )
    return expr


def _unwrap_int_cast(expr: LIRExpr) -> LIRExpr:
    while isinstance(expr, LIRCast) and expr.dtype.is_int:
        expr = expr.expr
    return expr


def _split_additive_terms(expr: LIRExpr, sign: int = 1) -> list[tuple[int, LIRExpr]]:
    """Flatten nested ``+`` / ``-`` into ``[(+1/-1, term), ...]``."""
    node = _unwrap_int_cast(expr)
    if isinstance(node, LIRUnary) and node.op == "-":
        return _split_additive_terms(node.operand, -sign)
    if isinstance(node, LIRBinary) and node.op == "+":
        return _split_additive_terms(node.left, sign) + _split_additive_terms(
            node.right, sign
        )
    if isinstance(node, LIRBinary) and node.op == "-":
        return _split_additive_terms(node.left, sign) + _split_additive_terms(
            node.right, -sign
        )
    return [(sign, node)]


def _expr_bounded_by_stride(
    rem: LIRExpr,
    stride: LIRExpr,
    loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]],
) -> bool:
    """Return True if ``0 <= rem < stride`` is structurally guaranteed."""
    rem = _unwrap_int_cast(rem)
    stride = _unwrap_int_cast(stride)
    stride_c = _eval_const_int(stride)
    rem_c = _eval_const_int(rem)
    if rem_c is not None and stride_c is not None:
        return 0 <= rem_c < stride_c
    if isinstance(rem, LIRVar) and rem.name in loop_bounds:
        lo, hi = loop_bounds[rem.name]
        lo_c = _eval_const_int(lo)
        if lo_c is None or lo_c < 0:
            return False
        hi_u = _unwrap_int_cast(hi)
        if hi_u == stride:
            return True
        if isinstance(hi_u, LIRBinary) and hi_u.op == "min":
            if (
                _unwrap_int_cast(hi_u.left) == stride
                or _unwrap_int_cast(hi_u.right) == stride
            ):
                return True
            if stride_c is not None:
                for br in (hi_u.left, hi_u.right):
                    brc = _eval_const_int(br)
                    if brc is not None and brc <= stride_c:
                        return True
        hi_c = _eval_const_int(hi_u)
        if hi_c is not None and stride_c is not None and hi_c <= stride_c:
            return True
    return False


def _is_expr_disjoint_in_var(
    expr: LIRExpr,
    p_var: str,
    outer_vars: Collection[str],
    loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]] = {},
    let_defs: Mapping[str, LIRExpr] = {},
) -> bool:
    """Return True if integer index ``expr`` is provably injective in ``p_var``.

    Proves two sound classes of cross-thread disjointness:
    1. Direct affine: ``a * p_var + c`` with nonzero constant ``a`` (or a
       positive enclosing loop extent ``S``) and ``c`` depending only on
       ``outer_vars`` (invariant in ``p_var`` and all inner loops).
    2. Flattened/tiled stride: ``S * q + rem`` where ``q`` is recursively
       disjoint in ``p_var``, ``S`` is loop-invariant in ``outer_vars``, and
       ``0 <= rem < S`` is structurally guaranteed by enclosing ``loop_bounds``
       (e.g. ``4 * io + ii`` for ``0 <= ii < 4``, or ``(p * N1 + j1) * N2 + j2``).
    """
    outer_set = (
        outer_vars
        if isinstance(outer_vars, (set, frozenset))
        else frozenset(outer_vars)
    )
    resolved = _resolve_lets_in_expr(expr, let_defs)

    # Loop upper bounds with start >= 0 are guaranteed > 0 whenever the loop body runs.
    positive_extents: list[LIRExpr] = []
    for _lv, (lo, hi) in loop_bounds.items():
        lo_c = _eval_const_int(lo)
        if lo_c is not None and lo_c >= 0:
            positive_extents.append(_unwrap_int_cast(hi))

    def _is_proved_nonzero_inv(factor: LIRExpr) -> bool:
        f = _unwrap_int_cast(factor)
        fc = _eval_const_int(f)
        if fc is not None:
            return fc != 0
        if not (_collect_expr_var_names(f) <= outer_set):
            return False
        return any(f == pe for pe in positive_extents)

    def _check(node: LIRExpr) -> bool:
        terms = _split_additive_terms(node)
        dep_terms: list[tuple[int, LIRExpr]] = []
        for sgn, t in terms:
            tvars = _collect_expr_var_names(t)
            if not (tvars <= outer_set):
                dep_terms.append((sgn, t))
        if not dep_terms:
            return False

        # Partition into terms referencing p_var vs inner-only terms.
        p_terms: list[tuple[int, LIRExpr]] = []
        inner_terms: list[tuple[int, LIRExpr]] = []
        for sgn, t in dep_terms:
            if p_var in _collect_expr_var_names(t):
                p_terms.append((sgn, t))
            else:
                inner_terms.append((sgn, t))
        if not p_terms:
            return False

        # Case 1: Purely affine in p_var (no inner loop variables).
        if not inner_terms:
            const_coeff = 0
            symbolic_terms: list[tuple[int, LIRExpr]] = []
            all_const_linear = True
            for sgn, t in p_terms:
                tu = _unwrap_int_cast(t)
                if isinstance(tu, LIRVar) and tu.name == p_var:
                    const_coeff += sgn
                elif isinstance(tu, LIRBinary) and tu.op == "*":
                    lu = _unwrap_int_cast(tu.left)
                    ru = _unwrap_int_cast(tu.right)
                    lc = _eval_const_int(lu)
                    rc = _eval_const_int(ru)
                    if lc is not None and isinstance(ru, LIRVar) and ru.name == p_var:
                        const_coeff += sgn * lc
                    elif rc is not None and isinstance(lu, LIRVar) and lu.name == p_var:
                        const_coeff += sgn * rc
                    elif (
                        isinstance(ru, LIRVar)
                        and ru.name == p_var
                        and _is_proved_nonzero_inv(lu)
                    ):
                        all_const_linear = False
                        symbolic_terms.append((sgn, lu))
                    elif (
                        isinstance(lu, LIRVar)
                        and lu.name == p_var
                        and _is_proved_nonzero_inv(ru)
                    ):
                        all_const_linear = False
                        symbolic_terms.append((sgn, ru))
                    elif lc is not None and lc != 0 and _check(ru):
                        all_const_linear = False
                        symbolic_terms.append((sgn, lu))
                    elif rc is not None and rc != 0 and _check(lu):
                        all_const_linear = False
                        symbolic_terms.append((sgn, ru))
                    else:
                        return False
                else:
                    return False
            if all_const_linear:
                return const_coeff != 0
            return len(symbolic_terms) == 1 and const_coeff == 0

        # Case 2: Flattened / tiled stride `S * q + rem` with `0 <= rem < S`.
        if len(p_terms) == 1 and len(inner_terms) == 1:
            p_sgn, p_t = p_terms[0]
            in_sgn, in_t = inner_terms[0]
            del p_sgn
            if in_sgn != 1:
                return False
            pu = _unwrap_int_cast(p_t)
            if isinstance(pu, LIRBinary) and pu.op == "*":
                lu = _unwrap_int_cast(pu.left)
                ru = _unwrap_int_cast(pu.right)
                # Try left as stride S, right as q
                if (
                    _collect_expr_var_names(lu) <= outer_set
                    and _expr_bounded_by_stride(in_t, lu, loop_bounds)
                    and _check(ru)
                ):
                    return True
                # Try right as stride S, left as q
                if (
                    _collect_expr_var_names(ru) <= outer_set
                    and _expr_bounded_by_stride(in_t, ru, loop_bounds)
                    and _check(lu)
                ):
                    return True
        return False

    return _check(resolved)
