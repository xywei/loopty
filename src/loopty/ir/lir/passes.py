# SPDX-License-Identifier: MIT
"""Generic LIR AST passes: affine algebra, full-tile specialization, and promotion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from loopty.ir.lir.affine import (
    _build_affine_expr,
    _collect_expr_var_names,
    _conjoin,
    _const_trip_upper,
    _is_expr_disjoint_in_var,
    _resolve_lets_in_expr,
)
from loopty.ir.lir.nodes import (
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRBreak,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRContinue,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
    _contains_loop_or_sync,
)
from loopty.ir.lir.types import (
    BOOL,
    I64,
    AddressSpace,
    LIRType,
)


def _expr_vars(expr: LIRExpr) -> set[str]:
    """Return every scalar variable name referenced by ``expr``."""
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


def _expr_loads(expr: LIRExpr) -> set[str]:
    """Return every buffer name loaded inside ``expr``."""
    found: set[str] = set()

    def _walk(node: LIRExpr) -> None:
        if isinstance(node, LIRLoad):
            found.add(node.buffer)
            for idx in node.indices:
                _walk(idx)
        elif isinstance(node, LIRUnary):
            _walk(node.operand)
        elif isinstance(node, LIRBinary):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, LIRSelect):
            _walk(node.cond)
            _walk(node.then_val)
            _walk(node.else_val)
        elif isinstance(node, LIRCall):
            for arg in node.args:
                _walk(arg)
        elif isinstance(node, LIRCast):
            _walk(node.expr)

    _walk(expr)
    return found


def _const_i64(expr: LIRExpr) -> int | None:
    if (
        isinstance(expr, LIRConst)
        and expr.dtype.is_int
        and not isinstance(expr.value, bool)
    ):
        return int(expr.value)
    return None


def _simplify_arith(expr: LIRExpr) -> LIRExpr:
    """Fold trivial integer constant identities in an ``LIRExpr``."""
    if isinstance(expr, LIRUnary) and expr.op == "-" and expr.dtype.is_int:
        v = _const_i64(expr.operand)
        if v is not None:
            return LIRConst(-v, expr.dtype)
        return expr
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        lv = _const_i64(expr.left)
        rv = _const_i64(expr.right)
        if expr.op == "+":
            if lv is not None and rv is not None:
                return LIRConst(lv + rv, expr.dtype)
            if lv == 0:
                return expr.right
            if rv == 0:
                return expr.left
            if (
                rv is not None
                and isinstance(expr.left, LIRBinary)
                and expr.left.op == "+"
            ):
                inner_rv = _const_i64(expr.left.right)
                if inner_rv is not None:
                    return _simplify_arith(
                        LIRBinary(
                            "+",
                            expr.left.left,
                            LIRConst(inner_rv + rv, expr.dtype),
                            expr.dtype,
                        )
                    )
        elif expr.op == "-":
            if lv is not None and rv is not None:
                return LIRConst(lv - rv, expr.dtype)
            if rv == 0:
                return expr.left
            if lv == 0:
                return _simplify_arith(LIRUnary("-", expr.right, expr.dtype))
        elif expr.op == "*":
            if lv is not None and rv is not None:
                return LIRConst(lv * rv, expr.dtype)
            if lv == 0 or rv == 0:
                return LIRConst(0, expr.dtype)
            if lv == 1:
                return expr.right
            if rv == 1:
                return expr.left
    return expr


def _subst_expr(expr: LIRExpr, env: Mapping[str, LIRExpr]) -> LIRExpr:
    """Substitute scalar variables in ``expr`` according to ``env``."""
    if isinstance(expr, LIRConst):
        return expr
    if isinstance(expr, LIRVar):
        return env.get(expr.name, expr)
    if isinstance(expr, LIRUnary):
        return _simplify_arith(
            LIRUnary(expr.op, _subst_expr(expr.operand, env), expr.dtype)
        )
    if isinstance(expr, LIRBinary):
        return _simplify_arith(
            LIRBinary(
                expr.op,
                _subst_expr(expr.left, env),
                _subst_expr(expr.right, env),
                expr.dtype,
            )
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _subst_expr(expr.cond, env),
            _subst_expr(expr.then_val, env),
            _subst_expr(expr.else_val, env),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_subst_expr(i, env) for i in expr.indices),
            expr.dtype,
            expr.address_space,
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func, tuple(_subst_expr(a, env) for a in expr.args), expr.dtype
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_subst_expr(expr.expr, env), expr.dtype)
    return expr


def _affine_linear_form(expr: LIRExpr) -> tuple[int, dict[str, int]] | None:
    """Represent an integer affine ``LIRExpr`` as ``(const, {var: coeff})``."""
    if isinstance(expr, LIRConst) and expr.dtype.is_int and not isinstance(
        expr.value, bool
    ):
        return int(expr.value), {}
    if isinstance(expr, LIRVar) and expr.dtype.is_int:
        return 0, {expr.name: 1}
    if isinstance(expr, LIRUnary) and expr.op == "-" and expr.dtype.is_int:
        sub = _affine_linear_form(expr.operand)
        if sub is None:
            return None
        return -sub[0], {k: -v for k, v in sub[1].items() if v != 0}
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        if expr.op in ("+", "-"):
            lf = _affine_linear_form(expr.left)
            rf = _affine_linear_form(expr.right)
            if lf is None or rf is None:
                return None
            sign = 1 if expr.op == "+" else -1
            cst = lf[0] + sign * rf[0]
            terms = dict(lf[1])
            for k, v in rf[1].items():
                nv = terms.get(k, 0) + sign * v
                if nv == 0:
                    terms.pop(k, None)
                else:
                    terms[k] = nv
            return cst, terms
        if expr.op == "*":
            lf = _affine_linear_form(expr.left)
            rf = _affine_linear_form(expr.right)
            if lf is None or rf is None:
                return None
            if not lf[1]:
                c = lf[0]
                return c * rf[0], {k: c * v for k, v in rf[1].items() if c * v != 0}
            if not rf[1]:
                c = rf[0]
                return c * lf[0], {k: c * v for k, v in lf[1].items() if c * v != 0}
            return None
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _affine_linear_form(expr.expr)
    return None


def _simplify_affine_diff(lhs: LIRExpr, rhs: LIRExpr) -> LIRExpr:
    """Compute a simplified ``i64`` expression for ``lhs - rhs``."""
    lf = _affine_linear_form(lhs)
    rf = _affine_linear_form(rhs)
    if lf is not None and rf is not None:
        cst = lf[0] - rf[0]
        terms = dict(lf[1])
        for k, v in rf[1].items():
            nv = terms.get(k, 0) - v
            if nv == 0:
                terms.pop(k, None)
            else:
                terms[k] = nv
        ordered = [(c, nm) for nm, c in sorted(terms.items()) if c != 0]
        return _build_affine_expr(cst, ordered)
    return _simplify_arith(LIRBinary("-", lhs, rhs, I64))


def _split_min_const_bound(stop: LIRExpr) -> tuple[LIRExpr, int] | None:
    """Match ``min(C, expr)`` or ``min(expr, C)`` with ``2 <= C <= 64``."""
    if not (isinstance(stop, LIRBinary) and stop.op == "min" and stop.dtype.is_int):
        return None
    lv = _const_i64(stop.left)
    rv = _const_i64(stop.right)
    if lv is not None and rv is None and 2 <= lv <= 64:
        return stop.right, lv
    if rv is not None and lv is None and 2 <= rv <= 64:
        return stop.left, rv
    return None


def _count_stmts(stmts: Sequence[LIRStmt]) -> int:
    total = 0
    for s in stmts:
        total += 1
        if isinstance(s, (LIRFor, LIRWhile, LIRAffineRegion)):
            total += _count_stmts(s.body)
        elif isinstance(s, LIRIf):
            total += _count_stmts(s.then_body) + _count_stmts(s.else_body)
    return total


def _all_inner_loops_small_tile(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if every nested ``LIRFor`` is a small tagged/leaf tile."""
    for s in stmts:
        if isinstance(s, LIRFor):
            if s.parallel:
                return False
            upper = _const_trip_upper(s.start, s.stop)
            if upper is None or upper > 32:
                return False
            is_leaf = not _contains_loop_or_sync(s.body)
            is_tagged = (s.unroll is not None and s.unroll > 1) or s.vector_lanes > 1
            if not (is_leaf or is_tagged):
                return False
            if not _all_inner_loops_small_tile(s.body):
                return False
        elif isinstance(s, LIRIf):
            if not (
                _all_inner_loops_small_tile(s.then_body)
                and _all_inner_loops_small_tile(s.else_body)
            ):
                return False
        elif isinstance(s, LIRAffineRegion):
            if not _all_inner_loops_small_tile(s.body):
                return False
        elif isinstance(
            s,
            (
                LIRWhile,
                LIRKernelCall,
                LIRForeignCall,
                LIRBarrier,
                LIRAtomic,
                LIRBreak,
                LIRContinue,
                LIRReturn,
            ),
        ):
            return False
    return True


def _specialize_full_tiles(kernel: LIRKernel) -> LIRKernel:
    """Generically specialize interior full-tile loops with ``min(C, bound)`` stops.

    For any compact non-parallel loop ``L`` whose body consists solely of small
    bounded tile loops (``<= 64``) with ``min(C, bound_expr)`` stops where
    ``bound_expr`` is invariant across ``L``, emits:

        if (bound_expr >= C && ...) {
            /* fast path: exact constant tile stops C */
        } else {
            /* boundary fallback: original dynamic min(C, bound_expr) */
        }
    """

    def _collect_invar_bounds(
        stmts: Sequence[LIRStmt],
        forbidden: set[str],
        out: list[tuple[LIRExpr, int]],
    ) -> None:
        local_forb = set(forbidden)
        for s in stmts:
            if isinstance(s, LIRAlloc):
                local_forb.add(s.name)
            elif isinstance(s, LIRLet):
                local_forb.add(s.name)
            elif isinstance(s, LIRFor):
                if _const_i64(s.start) == 0 and _const_i64(s.step) == 1:
                    matched = _split_min_const_bound(s.stop)
                    if matched is not None:
                        bound_expr, cst = matched
                        if _expr_vars(bound_expr).isdisjoint(local_forb):
                            if (bound_expr, cst) not in out:
                                out.append((bound_expr, cst))
                inner_forb = local_forb | {s.var}
                _collect_invar_bounds(s.body, inner_forb, out)
            elif isinstance(s, LIRIf):
                _collect_invar_bounds(s.then_body, local_forb, out)
                _collect_invar_bounds(s.else_body, local_forb, out)

    def _replace_bounds(
        stmts: Sequence[LIRStmt],
        known: set[tuple[LIRExpr, int]],
    ) -> tuple[LIRStmt, ...]:
        res: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRFor):
                new_stop = s.stop
                if _const_i64(s.start) == 0 and _const_i64(s.step) == 1:
                    matched = _split_min_const_bound(s.stop)
                    if matched is not None and matched in known:
                        new_stop = LIRConst(matched[1], s.stop.dtype)
                res.append(
                    LIRFor(
                        var=s.var,
                        start=s.start,
                        stop=new_stop,
                        step=s.step,
                        body=_replace_bounds(s.body, known),
                        parallel=s.parallel,
                        unroll=s.unroll,
                        vector_lanes=s.vector_lanes,
                    )
                )
            elif isinstance(s, LIRIf):
                res.append(
                    LIRIf(
                        s.cond,
                        _replace_bounds(s.then_body, known),
                        _replace_bounds(s.else_body, known),
                        uniform=s.uniform,
                    )
                )
            else:
                res.append(s)
        return tuple(res)

    def _transform_block(stmts: Sequence[LIRStmt]) -> tuple[LIRStmt, ...]:
        out: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRFor):
                if (
                    not s.parallel
                    and _count_stmts(s.body) <= 32
                    and _all_inner_loops_small_tile(s.body)
                ):
                    bounds: list[tuple[LIRExpr, int]] = []
                    _collect_invar_bounds(s.body, {s.var}, bounds)
                    if bounds:
                        conds = [
                            LIRBinary(">=", b_expr, LIRConst(cst, b_expr.dtype), BOOL)
                            for b_expr, cst in bounds
                        ]
                        cond = _conjoin(conds)
                        assert cond is not None
                        fast_loop = LIRFor(
                            var=s.var,
                            start=s.start,
                            stop=s.stop,
                            step=s.step,
                            body=_replace_bounds(s.body, set(bounds)),
                            parallel=s.parallel,
                            unroll=s.unroll,
                            vector_lanes=s.vector_lanes,
                        )
                        out.append(LIRIf(cond, (fast_loop,), (s,), uniform=False))
                        continue
                out.append(
                    LIRFor(
                        var=s.var,
                        start=s.start,
                        stop=s.stop,
                        step=s.step,
                        body=_transform_block(s.body),
                        parallel=s.parallel,
                        unroll=s.unroll,
                        vector_lanes=s.vector_lanes,
                    )
                )
            elif isinstance(s, LIRIf):
                out.append(
                    LIRIf(
                        s.cond,
                        _transform_block(s.then_body),
                        _transform_block(s.else_body),
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRWhile):
                out.append(
                    LIRWhile(
                        cond=s.cond,
                        body=_transform_block(s.body),
                        max_iters=s.max_iters,
                        name=s.name,
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRAffineRegion):
                out.append(
                    LIRAffineRegion(
                        name=s.name,
                        body=_transform_block(s.body),
                        inputs=s.inputs,
                        outputs=s.outputs,
                        params=s.params,
                    )
                )
            else:
                out.append(s)
        return tuple(out)

    return LIRKernel(
        name=kernel.name,
        params=kernel.params,
        body=_transform_block(kernel.body),
        return_type=kernel.return_type,
    )


def _indices_injective_2d(
    indices: Sequence[LIRExpr],
    i_var: str,
    mr: int,
    j_var: str,
    nr: int,
) -> bool:
    """Return True if ``(i_var, j_var) in [0..mr) x [0..nr)`` maps injectively."""
    forms = [_affine_linear_form(idx) for idx in indices]
    i_only_axes: list[int] = []
    j_only_axes: list[int] = []
    for ax, form in enumerate(forms):
        if form is None:
            continue
        ci = form[1].get(i_var, 0)
        cj = form[1].get(j_var, 0)
        if ci != 0 and cj == 0:
            i_only_axes.append(ax)
        elif cj != 0 and ci == 0:
            j_only_axes.append(ax)
    if i_only_axes and j_only_axes:
        return True
    # Also support 1D flattened indexing: ci * i_var + cj * j_var without overlap.
    for form in forms:
        if form is None:
            continue
        ci = abs(form[1].get(i_var, 0))
        cj = abs(form[1].get(j_var, 0))
        if ci > 0 and cj > 0 and (ci >= nr * cj or cj >= mr * ci):
            return True
    return False


def _promote_register_accumulators(kernel: LIRKernel) -> LIRKernel:
    """Generically hoist 2D constant-bound register-tile accumulators out of reductions.

    Matches ANY non-parallel reduction loop ``L_k`` wrapping a constant-bound 2D
    inner nest ``L_i`` (``unroll > 1``, ``2 <= MR <= 12``) -> ``L_j``
    (``vector_lanes > 1`` or ``unroll > 1``, ``2 <= NR <= 16``, ``MR * NR <= 64``)
    that accumulates into an injective, ``L_k``-invariant slice of a non-aliased
    ``restrict`` buffer parameter or ``PRIVATE`` allocation:

        buf[idx(i, j)] = buf[idx(i, j)] <+|*> contrib(k, i, j)

    Rewrites into pure LIR nodes:
    1. Hoisted scalar register accumulators ``__reg_<id>_<r>_<c>`` loaded once
       before ``L_k`` (preserving exact IEEE-754 evaluation order per cell).
    2. Inside ``L_k``: hoists ``i``-invariant loads once per column ``c``, hoists
       ``j``-invariant loads once per row ``r``, and emits scalar compound updates
       (enabling compiler SLP AVX2/NEON ``vfmadd231pd`` vectorization with zero
       register spills).
    3. Single writeback to ``buf[idx(r, c)]`` after ``L_k``.
    """
    # Buffers known to be non-aliased with other buffers in the kernel.
    top_bufs: dict[str, tuple[LIRType, AddressSpace]] = {}
    for p in kernel.params:
        if (
            p.is_buffer
            and not p.readonly
            and p.address_space is not AddressSpace.CONSTANT
        ):
            top_bufs[p.name] = (p.dtype, p.address_space)

    tag_counter = 0

    def _next_tag() -> int:
        nonlocal tag_counter
        cur = tag_counter
        tag_counter += 1
        return cur

    def _classify_loads(
        expr: LIRExpr, i_var: str, j_var: str
    ) -> tuple[list[LIRLoad], list[LIRLoad], list[LIRLoad]]:
        """Partition distinct ``LIRLoad`` nodes by dependence on ``(i_var, j_var)``."""
        invar: list[LIRLoad] = []
        j_only: list[LIRLoad] = []
        i_only: list[LIRLoad] = []

        def _walk(node: LIRExpr) -> None:
            if isinstance(node, LIRLoad):
                vs = _expr_vars(node)
                has_i = i_var in vs
                has_j = j_var in vs
                if not has_i and not has_j:
                    if node not in invar:
                        invar.append(node)
                elif has_j and not has_i:
                    if node not in j_only:
                        j_only.append(node)
                elif has_i and not has_j:
                    if node not in i_only:
                        i_only.append(node)
                return
            if isinstance(node, LIRUnary):
                _walk(node.operand)
            elif isinstance(node, LIRBinary):
                _walk(node.left)
                _walk(node.right)
            elif isinstance(node, LIRSelect):
                _walk(node.cond)
                _walk(node.then_val)
                _walk(node.else_val)
            elif isinstance(node, LIRCall):
                for a in node.args:
                    _walk(a)
            elif isinstance(node, LIRCast):
                _walk(node.expr)

        _walk(expr)
        return invar, j_only, i_only

    def _replace_loads(
        expr: LIRExpr, load_map: Mapping[LIRLoad, LIRVar]
    ) -> LIRExpr:
        if isinstance(expr, LIRLoad):
            return load_map.get(expr, expr)
        if isinstance(expr, LIRUnary):
            return LIRUnary(expr.op, _replace_loads(expr.operand, load_map), expr.dtype)
        if isinstance(expr, LIRBinary):
            return LIRBinary(
                expr.op,
                _replace_loads(expr.left, load_map),
                _replace_loads(expr.right, load_map),
                expr.dtype,
            )
        if isinstance(expr, LIRSelect):
            return LIRSelect(
                _replace_loads(expr.cond, load_map),
                _replace_loads(expr.then_val, load_map),
                _replace_loads(expr.else_val, load_map),
                expr.dtype,
            )
        if isinstance(expr, LIRCall):
            return LIRCall(
                expr.func,
                tuple(_replace_loads(a, load_map) for a in expr.args),
                expr.dtype,
            )
        if isinstance(expr, LIRCast):
            return LIRCast(_replace_loads(expr.expr, load_map), expr.dtype)
        return expr

    def _try_promote_loop(
        loop: LIRFor,
        bufs: Mapping[str, tuple[LIRType, AddressSpace]],
    ) -> tuple[LIRStmt, ...] | None:
        if loop.parallel or len(loop.body) != 1:
            return None
        li = loop.body[0]
        if not isinstance(li, LIRFor) or li.parallel or len(li.body) != 1:
            return None
        if _const_i64(li.start) != 0 or _const_i64(li.step) != 1:
            return None
        mr = _const_i64(li.stop)
        if mr is None or not (2 <= mr <= 12):
            return None
        if li.unroll is None or li.unroll <= 1:
            return None

        lj = li.body[0]
        if not isinstance(lj, LIRFor) or lj.parallel or not lj.body:
            return None
        if _const_i64(lj.start) != 0 or _const_i64(lj.step) != 1:
            return None
        nr = _const_i64(lj.stop)
        if nr is None or not (2 <= nr <= 16) or mr * nr > 64:
            return None
        if lj.vector_lanes <= 1 and (lj.unroll is None or lj.unroll <= 1):
            return None

        # Inner body: optional pure LIRLet bindings followed by one LIRStore.
        let_env: dict[str, LIRExpr] = {}
        for pre in lj.body[:-1]:
            if not isinstance(pre, LIRLet):
                return None
            let_env[pre.name] = _subst_expr(pre.value, let_env)
        st = lj.body[-1]
        if not isinstance(st, LIRStore) or not st.indices:
            return None
        if st.buffer not in bufs:
            return None
        buf_ty, buf_space = bufs[st.buffer]
        if st.address_space is not buf_space:
            return None

        st_indices = tuple(_subst_expr(idx, let_env) for idx in st.indices)
        st_value = _subst_expr(st.value, let_env)

        acc_op: str | None = None
        contrib: LIRExpr | None = None
        expected_load = LIRLoad(st.buffer, st_indices, buf_ty, buf_space)
        if st.op in ("+", "*"):
            acc_op = st.op
            contrib = st_value
        elif (
            st.op is None
            and isinstance(st_value, LIRBinary)
            and st_value.op in ("+", "*")
        ):
            if st_value.left == expected_load:
                acc_op = st_value.op
                contrib = st_value.right
            elif st_value.right == expected_load:
                acc_op = st_value.op
                contrib = st_value.left
        if acc_op is None or contrib is None:
            return None

        # Safety checks:
        # 1) Target buffer must not be loaded elsewhere inside contrib.
        if st.buffer in _expr_loads(contrib):
            return None
        # 2) Target indices must be invariant in the reduction loop variable.
        for idx in st_indices:
            if loop.var in _expr_vars(idx):
                return None
        # 3) Distinct (i_var, j_var) cells must map to distinct buffer locations.
        if not _indices_injective_2d(st_indices, li.var, mr, lj.var, nr):
            return None

        tag = _next_tag()

        # 1) Hoisted scalar register accumulators initialized from buf before loop.
        pre_allocs: list[LIRStmt] = []
        reg_names: list[list[str]] = []
        cell_indices: list[list[tuple[LIRExpr, ...]]] = []
        li_dt = li.start.dtype
        lj_dt = lj.start.dtype
        for r in range(mr):
            row_regs: list[str] = []
            row_idxs: list[tuple[LIRExpr, ...]] = []
            for c in range(nr):
                env_rc = {li.var: LIRConst(r, li_dt), lj.var: LIRConst(c, lj_dt)}
                idx_rc = tuple(_subst_expr(idx, env_rc) for idx in st_indices)
                rname = f"__reg_{tag}_{r}_{c}"
                row_regs.append(rname)
                row_idxs.append(idx_rc)
                pre_allocs.append(
                    LIRAlloc(
                        name=rname,
                        dtype=buf_ty,
                        shape=(),
                        address_space=AddressSpace.PRIVATE,
                        init=LIRLoad(st.buffer, idx_rc, buf_ty, buf_space),
                    )
                )
            reg_names.append(row_regs)
            cell_indices.append(row_idxs)

        # 2) Inside reduction loop: hoist loop-invariant, j-only (shared across
        #    rows), and i-only (shared across columns) loads as immutable LIRLets.
        invar_loads, j_loads, i_loads = _classify_loads(contrib, li.var, lj.var)
        k_body: list[LIRStmt] = []

        invar_map: dict[LIRLoad, LIRVar] = {}
        for l_idx, ld in enumerate(invar_loads):
            lname = f"__inv_{tag}_{l_idx}"
            k_body.append(LIRLet(lname, ld, ld.dtype))
            invar_map[ld] = LIRVar(lname, ld.dtype)

        j_maps: list[dict[LIRLoad, LIRVar]] = [dict(invar_map) for _ in range(nr)]
        for l_idx, ld in enumerate(j_loads):
            for c in range(nr):
                lname = f"__sh_{tag}_{l_idx}_{c}"
                ld_c = _subst_expr(ld, {lj.var: LIRConst(c, lj_dt)})
                k_body.append(LIRLet(lname, ld_c, ld.dtype))
                j_maps[c][ld] = LIRVar(lname, ld.dtype)

        for r in range(mr):
            row_map: dict[LIRLoad, LIRVar] = {}
            for l_idx, ld in enumerate(i_loads):
                lname = f"__row_{tag}_{l_idx}_{r}"
                ld_r = _subst_expr(ld, {li.var: LIRConst(r, li_dt)})
                k_body.append(LIRLet(lname, ld_r, ld.dtype))
                row_map[ld] = LIRVar(lname, ld.dtype)

            for c in range(nr):
                combined_map = {**j_maps[c], **row_map}
                expr_rc = _replace_loads(contrib, combined_map)
                expr_rc = _subst_expr(
                    expr_rc, {li.var: LIRConst(r, li_dt), lj.var: LIRConst(c, lj_dt)}
                )
                k_body.append(
                    LIRStore(
                        buffer=reg_names[r][c],
                        indices=(),
                        value=expr_rc,
                        address_space=AddressSpace.PRIVATE,
                        op=acc_op,
                    )
                )

        promoted_loop = LIRFor(
            var=loop.var,
            start=loop.start,
            stop=loop.stop,
            step=loop.step,
            body=tuple(k_body),
            parallel=False,
            unroll=loop.unroll,
            vector_lanes=1,
        )

        # 3) Write back register accumulators once after the reduction loop.
        post_stores: list[LIRStmt] = []
        for r in range(mr):
            for c in range(nr):
                post_stores.append(
                    LIRStore(
                        buffer=st.buffer,
                        indices=cell_indices[r][c],
                        value=LIRVar(reg_names[r][c], buf_ty),
                        address_space=buf_space,
                    )
                )

        return (*pre_allocs, promoted_loop, *post_stores)

    def _transform_block(
        stmts: Sequence[LIRStmt],
        bufs: Mapping[str, tuple[LIRType, AddressSpace]],
    ) -> tuple[LIRStmt, ...]:
        local_bufs = dict(bufs)
        out: list[LIRStmt] = []
        for s in stmts:
            if isinstance(s, LIRAlloc):
                if s.is_buffer and s.address_space is AddressSpace.PRIVATE:
                    local_bufs[s.name] = (s.dtype, s.address_space)
                out.append(s)
            elif isinstance(s, LIRFor):
                promoted = _try_promote_loop(s, local_bufs)
                if promoted is not None:
                    out.extend(promoted)
                else:
                    out.append(
                        LIRFor(
                            var=s.var,
                            start=s.start,
                            stop=s.stop,
                            step=s.step,
                            body=_transform_block(s.body, local_bufs),
                            parallel=s.parallel,
                            unroll=s.unroll,
                            vector_lanes=s.vector_lanes,
                        )
                    )
            elif isinstance(s, LIRIf):
                out.append(
                    LIRIf(
                        s.cond,
                        _transform_block(s.then_body, local_bufs),
                        _transform_block(s.else_body, local_bufs),
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRWhile):
                out.append(
                    LIRWhile(
                        cond=s.cond,
                        body=_transform_block(s.body, local_bufs),
                        max_iters=s.max_iters,
                        name=s.name,
                        uniform=s.uniform,
                    )
                )
            elif isinstance(s, LIRAffineRegion):
                out.append(
                    LIRAffineRegion(
                        name=s.name,
                        body=_transform_block(s.body, local_bufs),
                        inputs=s.inputs,
                        outputs=s.outputs,
                        params=s.params,
                    )
                )
            else:
                out.append(s)
        return tuple(out)

    return LIRKernel(
        name=kernel.name,
        params=kernel.params,
        body=_transform_block(kernel.body, top_bufs),
        return_type=kernel.return_type,
    )


def optimize_lir(kernel: LIRKernel) -> LIRKernel:
    """Apply generic, semantics-preserving LIR optimizations.

    1. :func:`_specialize_full_tiles`: hoists loop-invariant ``min(C, bound)``
       checks out of compact tile nests so interior tiles use constant bounds.
    2. :func:`_promote_register_accumulators`: promotes 2D constant-bound
       unrolled/SIMD reduction tiles to hoisted scalar register accumulators
       with shared-load hoisting and single post-reduction writeback.
    """
    opt = _specialize_full_tiles(kernel)
    opt = _promote_register_accumulators(opt)
    return opt


def _stmt_expr_refs(expr: LIRExpr, refs: set[str]) -> None:
    if isinstance(expr, LIRVar):
        refs.add(expr.name)
    elif isinstance(expr, LIRLoad):
        refs.add(expr.buffer)
        for ix in expr.indices:
            _stmt_expr_refs(ix, refs)
    elif isinstance(expr, LIRUnary):
        _stmt_expr_refs(expr.operand, refs)
    elif isinstance(expr, LIRBinary):
        _stmt_expr_refs(expr.left, refs)
        _stmt_expr_refs(expr.right, refs)
    elif isinstance(expr, LIRSelect):
        _stmt_expr_refs(expr.cond, refs)
        _stmt_expr_refs(expr.then_val, refs)
        _stmt_expr_refs(expr.else_val, refs)
    elif isinstance(expr, LIRCall):
        for a in expr.args:
            _stmt_expr_refs(a, refs)
    elif isinstance(expr, LIRCast):
        _stmt_expr_refs(expr.expr, refs)


def _collect_all_refs(stmts: Sequence[LIRStmt]) -> set[str]:
    """Collect every variable and buffer name referenced anywhere in ``stmts``."""
    refs: set[str] = set()

    def walk(body: Sequence[LIRStmt]) -> None:
        for st in body:
            if isinstance(st, LIRAlloc):
                for s in st.shape:
                    _stmt_expr_refs(s, refs)
                if st.init is not None:
                    _stmt_expr_refs(st.init, refs)
            elif isinstance(st, LIRLet):
                _stmt_expr_refs(st.value, refs)
            elif isinstance(st, LIRStore):
                refs.add(st.buffer)
                for ix in st.indices:
                    _stmt_expr_refs(ix, refs)
                _stmt_expr_refs(st.value, refs)
            elif isinstance(st, LIRAtomic):
                refs.add(st.buffer)
                for ix in st.indices:
                    _stmt_expr_refs(ix, refs)
                _stmt_expr_refs(st.value, refs)
            elif isinstance(st, LIRFor):
                _stmt_expr_refs(st.start, refs)
                _stmt_expr_refs(st.stop, refs)
                _stmt_expr_refs(st.step, refs)
                walk(st.body)
            elif isinstance(st, LIRIf):
                _stmt_expr_refs(st.cond, refs)
                walk(st.then_body)
                walk(st.else_body)
            elif isinstance(st, LIRWhile):
                _stmt_expr_refs(st.cond, refs)
                if st.max_iters is not None:
                    _stmt_expr_refs(st.max_iters, refs)
                walk(st.body)
            elif isinstance(st, LIRKernelCall):
                for a in st.args:
                    if isinstance(a, str):
                        refs.add(a)
                    elif isinstance(a, LIRBufferSlice):
                        refs.add(a.buffer)
                        _stmt_expr_refs(a.offset, refs)
                        for ix in a.indices:
                            _stmt_expr_refs(ix, refs)
                        for ex in a.extent:
                            _stmt_expr_refs(ex, refs)
                    else:
                        _stmt_expr_refs(a, refs)
            elif isinstance(st, LIRForeignCall):
                for a in st.args:
                    if isinstance(a, str):
                        refs.add(a)
                    elif isinstance(a, LIRBufferSlice):
                        refs.add(a.buffer)
                        _stmt_expr_refs(a.offset, refs)
                        for ix in a.indices:
                            _stmt_expr_refs(ix, refs)
                        for ex in a.extent:
                            _stmt_expr_refs(ex, refs)
                    elif not isinstance(a, bytes):
                        _stmt_expr_refs(a, refs)
            elif isinstance(st, LIRAffineRegion):
                refs.update(st.inputs)
                refs.update(st.outputs)
                refs.update(st.params)
                walk(st.body)
            elif isinstance(st, LIRReturn):
                if st.value is not None:
                    _stmt_expr_refs(st.value, refs)

    walk(stmts)
    return refs


def _parallel_loop_has_non_disjoint_write(
    loop: LIRFor,
    alloc: LIRAlloc,
    outer_vars: frozenset[str],
    outer_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]],
    outer_lets: Mapping[str, LIRExpr],
) -> bool:
    """Return True if ``loop.body`` writes ``alloc`` non-disjointly across threads."""
    p_var = loop.var
    init_bounds = dict(outer_bounds)
    init_bounds[p_var] = (
        _resolve_lets_in_expr(loop.start, outer_lets),
        _resolve_lets_in_expr(loop.stop, outer_lets),
    )
    init_lets = dict(outer_lets)
    init_lets.pop(p_var, None)

    def walk(
        body: Sequence[LIRStmt],
        bounds: dict[str, tuple[LIRExpr, LIRExpr]],
        lets: dict[str, LIRExpr],
    ) -> bool:
        cur_lets = dict(lets)
        for st in body:
            if isinstance(st, LIRAlloc):
                if st.name == alloc.name:
                    # Shadowed in this block; stop inspecting further uses here.
                    return False
                if not st.is_buffer:
                    cur_lets.pop(st.name, None)
            elif isinstance(st, LIRLet):
                if st.resolved_dtype.is_int:
                    cur_lets[st.name] = st.value
                else:
                    cur_lets.pop(st.name, None)
            elif isinstance(st, LIRStore):
                if st.buffer != alloc.name:
                    continue
                if not alloc.is_buffer or not st.indices:
                    return True
                if not any(
                    _is_expr_disjoint_in_var(ix, p_var, outer_vars, bounds, cur_lets)
                    for ix in st.indices
                ):
                    return True
            elif isinstance(st, LIRForeignCall):
                for fparam, arg in zip(st.spec.params, st.args, strict=False):
                    if not fparam.is_buffer or not fparam.is_written:
                        continue
                    if isinstance(arg, str) and arg == alloc.name:
                        return True
                    if isinstance(arg, LIRBufferSlice) and arg.buffer == alloc.name:
                        disjoint_sl = any(
                            _is_expr_disjoint_in_var(
                                ix, p_var, outer_vars, bounds, cur_lets
                            )
                            for ix in arg.indices
                        ) or (
                            not arg.indices
                            and _is_expr_disjoint_in_var(
                                arg.offset, p_var, outer_vars, bounds, cur_lets
                            )
                        )
                        if not disjoint_sl:
                            return True
            elif isinstance(st, LIRKernelCall):
                for arg in st.args:
                    if isinstance(arg, str) and arg == alloc.name:
                        return True
                    if isinstance(arg, LIRBufferSlice) and arg.buffer == alloc.name:
                        disjoint_sl = any(
                            _is_expr_disjoint_in_var(
                                ix, p_var, outer_vars, bounds, cur_lets
                            )
                            for ix in arg.indices
                        )
                        if not disjoint_sl:
                            return True
            elif isinstance(st, LIRFor):
                if st.var == p_var:
                    continue
                sub_bounds = dict(bounds)
                sub_bounds[st.var] = (
                    _resolve_lets_in_expr(st.start, cur_lets),
                    _resolve_lets_in_expr(st.stop, cur_lets),
                )
                sub_lets = dict(cur_lets)
                sub_lets.pop(st.var, None)
                if walk(st.body, sub_bounds, sub_lets):
                    return True
            elif isinstance(st, LIRIf):
                if walk(st.then_body, bounds, cur_lets):
                    return True
                if st.else_body and walk(st.else_body, bounds, cur_lets):
                    return True
            elif isinstance(st, LIRWhile):
                if walk(st.body, bounds, cur_lets):
                    return True
            elif isinstance(st, LIRAffineRegion):
                if walk(st.body, bounds, cur_lets):
                    return True
        return False

    return walk(loop.body, init_bounds, init_lets)


def _scalar_no_upward_exposed_read(
    stmts: Sequence[LIRStmt], name: str, *, written: bool = False
) -> bool:
    """Return True if scalar ``name`` is never read before being overwritten."""
    is_written = written
    for st in stmts:
        if isinstance(st, LIRStore) and st.buffer == name and not st.indices:
            if not is_written:
                if st.op is not None or name in _collect_expr_var_names(st.value):
                    return False
            is_written = True
            continue
        if isinstance(st, LIRFor):
            hdr_refs: set[str] = set()
            _stmt_expr_refs(st.start, hdr_refs)
            _stmt_expr_refs(st.stop, hdr_refs)
            _stmt_expr_refs(st.step, hdr_refs)
            if not is_written and name in hdr_refs:
                return False
            if not _scalar_no_upward_exposed_read(st.body, name, written=is_written):
                return False
        elif isinstance(st, LIRIf):
            cond_refs: set[str] = set()
            _stmt_expr_refs(st.cond, cond_refs)
            if not is_written and name in cond_refs:
                return False
            if not _scalar_no_upward_exposed_read(
                st.then_body, name, written=is_written
            ):
                return False
            if st.else_body and not _scalar_no_upward_exposed_read(
                st.else_body, name, written=is_written
            ):
                return False
        elif isinstance(st, LIRWhile):
            cond_refs = set()
            _stmt_expr_refs(st.cond, cond_refs)
            if st.max_iters is not None:
                _stmt_expr_refs(st.max_iters, cond_refs)
            if not is_written and name in cond_refs:
                return False
            if not _scalar_no_upward_exposed_read(st.body, name, written=is_written):
                return False
        elif isinstance(st, LIRAffineRegion):
            if not _scalar_no_upward_exposed_read(st.body, name, written=is_written):
                return False
        elif not is_written and name in _collect_all_refs((st,)):
            return False
    return True


def sink_private_allocs_into_parallel_loops(
    stmts: tuple[LIRStmt, ...],
    *,
    outer_vars: frozenset[str] = frozenset(),
    loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]] | None = None,
    let_defs: Mapping[str, LIRExpr] | None = None,
) -> tuple[LIRStmt, ...]:
    """Recursively sink ``PRIVATE`` ``LIRAlloc``s into parallel ``LIRFor`` bodies.

    In C99 + OpenMP, a local scratch buffer or scalar accumulator declared
    *outside* ``#pragma omp parallel for`` (including hoisted above an enclosing
    sequential loop or ISL domain ``LIRIf`` guard) is shared across worker
    threads unless indexed disjointly by the parallel loop variable.

    This pass recursively sinks any ``PRIVATE`` ``LIRAlloc`` whose references
    all occur strictly inside the body (or bodies) of topmost nested
    ``LIRFor(parallel=True)`` loop(s), where every such parallel loop performs
    an unsynchronized non-disjoint write to the allocation and no variable used
    in the allocation's shape/initializer is shadowed along the path.
    """
    base_bounds: dict[str, tuple[LIRExpr, LIRExpr]] = (
        dict(loop_bounds) if loop_bounds else {}
    )
    base_lets: dict[str, LIRExpr] = dict(let_defs) if let_defs else {}

    # Track scope variables declared sequentially at this block level.
    alloc_candidates: list[
        tuple[int, LIRAlloc, frozenset[str], dict[str, LIRExpr]]
    ] = []
    running_vars = set(outer_vars)
    running_lets = dict(base_lets)
    for idx, st in enumerate(stmts):
        if isinstance(st, LIRAlloc):
            if st.address_space is AddressSpace.PRIVATE:
                alloc_candidates.append(
                    (idx, st, frozenset(running_vars), dict(running_lets))
                )
            if not st.is_buffer:
                running_vars.add(st.name)
                running_lets.pop(st.name, None)
        elif isinstance(st, LIRLet):
            running_vars.add(st.name)
            if st.resolved_dtype.is_int:
                running_lets[st.name] = st.value
            else:
                running_lets.pop(st.name, None)

    sunk_indices: set[int] = set()
    # Map id(target_parallel_LIRFor) -> list of LIRAllocs to prepend to its body.
    sunk_into_loop: dict[int, list[LIRAlloc]] = {}

    for a_idx, alloc, _vars_at_alloc, lets_at_alloc in alloc_candidates:
        alloc_dep_vars: set[str] = set()
        for dim_e in alloc.shape:
            alloc_dep_vars.update(_collect_expr_var_names(dim_e))
        if alloc.init is not None:
            alloc_dep_vars.update(_collect_expr_var_names(alloc.init))

        outside_use = False
        cannot_sink = False
        # Track unique topmost parallel loops that reference alloc.name.
        target_loops: list[
            tuple[
                LIRFor,
                frozenset[str],
                dict[str, tuple[LIRExpr, LIRExpr]],
                dict[str, LIRExpr],
            ]
        ] = []

        def inspect_tail(
            body: Sequence[LIRStmt],
            cur_vars: set[str],
            cur_bounds: dict[str, tuple[LIRExpr, LIRExpr]],
            cur_lets: dict[str, LIRExpr],
            shadowed: set[str],
        ) -> None:
            nonlocal outside_use, cannot_sink
            blk_vars = set(cur_vars)
            blk_lets = dict(cur_lets)
            blk_shadowed = set(shadowed)
            for st in body:
                if outside_use or cannot_sink:
                    return
                if isinstance(st, LIRFor):
                    hdr_refs: set[str] = set()
                    _stmt_expr_refs(st.start, hdr_refs)
                    _stmt_expr_refs(st.stop, hdr_refs)
                    _stmt_expr_refs(st.step, hdr_refs)
                    if alloc.name in hdr_refs:
                        outside_use = True
                        return
                    if st.parallel:
                        body_refs = _collect_all_refs(st.body)
                        if alloc.name in body_refs:
                            if alloc_dep_vars & (blk_shadowed | {st.var}):
                                cannot_sink = True
                                return
                            target_loops.append(
                                (
                                    st,
                                    frozenset(blk_vars),
                                    dict(cur_bounds),
                                    dict(blk_lets),
                                )
                            )
                    else:
                        sub_vars = set(blk_vars) | {st.var}
                        sub_bounds = dict(cur_bounds)
                        sub_bounds[st.var] = (
                            _resolve_lets_in_expr(st.start, blk_lets),
                            _resolve_lets_in_expr(st.stop, blk_lets),
                        )
                        sub_lets = dict(blk_lets)
                        sub_lets.pop(st.var, None)
                        inspect_tail(
                            st.body,
                            sub_vars,
                            sub_bounds,
                            sub_lets,
                            blk_shadowed | {st.var},
                        )
                elif isinstance(st, LIRIf):
                    cond_refs: set[str] = set()
                    _stmt_expr_refs(st.cond, cond_refs)
                    if alloc.name in cond_refs:
                        outside_use = True
                        return
                    inspect_tail(
                        st.then_body, blk_vars, cur_bounds, blk_lets, blk_shadowed
                    )
                    if st.else_body:
                        inspect_tail(
                            st.else_body, blk_vars, cur_bounds, blk_lets, blk_shadowed
                        )
                elif isinstance(st, LIRWhile):
                    cond_refs = set()
                    _stmt_expr_refs(st.cond, cond_refs)
                    if st.max_iters is not None:
                        _stmt_expr_refs(st.max_iters, cond_refs)
                    if alloc.name in cond_refs:
                        outside_use = True
                        return
                    inspect_tail(st.body, blk_vars, cur_bounds, blk_lets, blk_shadowed)
                elif isinstance(st, LIRAffineRegion):
                    if (
                        alloc.name in st.inputs
                        or alloc.name in st.outputs
                        or alloc.name in st.params
                    ):
                        outside_use = True
                        return
                    inspect_tail(st.body, blk_vars, cur_bounds, blk_lets, blk_shadowed)
                else:
                    if alloc.name in _collect_all_refs((st,)):
                        outside_use = True
                        return
                    if isinstance(st, LIRLet):
                        blk_vars.add(st.name)
                        blk_shadowed.add(st.name)
                        if st.resolved_dtype.is_int:
                            blk_lets[st.name] = st.value
                        else:
                            blk_lets.pop(st.name, None)
                    elif isinstance(st, LIRAlloc):
                        if not st.is_buffer:
                            blk_vars.add(st.name)
                            blk_lets.pop(st.name, None)
                        blk_shadowed.add(st.name)

        # Also ensure no earlier statement before a_idx references alloc.name.
        if alloc.name in _collect_all_refs(stmts[:a_idx]):
            continue

        inspect_tail(
            stmts[a_idx + 1 :],
            set(_vars_at_alloc),
            base_bounds,
            lets_at_alloc,
            set(),
        )
        if cannot_sink or not target_loops:
            continue

        if all(
            _parallel_loop_has_non_disjoint_write(
                par_loop, alloc, par_outer_vars, par_bounds, par_lets
            )
            for par_loop, par_outer_vars, par_bounds, par_lets in target_loops
        ):
            if not outside_use:
                sunk_indices.add(a_idx)
                for par_loop, _ov, _ob, _ol in target_loops:
                    sunk_into_loop.setdefault(id(par_loop), []).append(alloc)
            elif (
                not alloc.is_buffer
                and alloc.init is None
                and _scalar_no_upward_exposed_read(stmts[a_idx + 1 :], alloc.name)
            ):
                # Keep outer alloc for sequential uses (e.g. peeled tail loops)
                # and privatize a shadowed copy inside each parallel loop.
                for par_loop, _ov, _ob, _ol in target_loops:
                    sunk_into_loop.setdefault(id(par_loop), []).append(alloc)

    def inject_and_recurse(
        body: Sequence[LIRStmt],
        cur_vars: set[str],
        cur_bounds: dict[str, tuple[LIRExpr, LIRExpr]],
        cur_lets: dict[str, LIRExpr],
        *,
        drop_indices: set[int] = set(),
    ) -> tuple[LIRStmt, ...]:
        blk_vars = set(cur_vars)
        blk_lets = dict(cur_lets)
        out: list[LIRStmt] = []
        for idx, st in enumerate(body):
            if idx in drop_indices:
                continue
            if isinstance(st, LIRFor):
                injected = sunk_into_loop.get(id(st))
                inner_body = ((*injected, *st.body) if injected else st.body)
                sub_vars = set(blk_vars) | {st.var}
                sub_bounds = dict(cur_bounds)
                sub_bounds[st.var] = (
                    _resolve_lets_in_expr(st.start, blk_lets),
                    _resolve_lets_in_expr(st.stop, blk_lets),
                )
                sub_lets = dict(blk_lets)
                sub_lets.pop(st.var, None)
                if injected or not sunk_into_loop:
                    # Target loop (no outer injections pending): recurse via top pass.
                    new_inner = sink_private_allocs_into_parallel_loops(
                        inner_body,
                        outer_vars=frozenset(sub_vars),
                        loop_bounds=sub_bounds,
                        let_defs=sub_lets,
                    )
                else:
                    # Inject allocs sunk from this level into nested parallel loops,
                    # then run the pass on the updated body.
                    pre_inner = inject_and_recurse(
                        inner_body, sub_vars, sub_bounds, sub_lets
                    )
                    new_inner = sink_private_allocs_into_parallel_loops(
                        pre_inner,
                        outer_vars=frozenset(sub_vars),
                        loop_bounds=sub_bounds,
                        let_defs=sub_lets,
                    )
                out.append(replace(st, body=new_inner))
            elif isinstance(st, LIRIf):
                pre_then = (
                    inject_and_recurse(st.then_body, blk_vars, cur_bounds, blk_lets)
                    if sunk_into_loop
                    else st.then_body
                )
                new_then = sink_private_allocs_into_parallel_loops(
                    pre_then,
                    outer_vars=frozenset(blk_vars),
                    loop_bounds=cur_bounds,
                    let_defs=blk_lets,
                )
                new_else: tuple[LIRStmt, ...] = ()
                if st.else_body:
                    pre_else = (
                        inject_and_recurse(st.else_body, blk_vars, cur_bounds, blk_lets)
                        if sunk_into_loop
                        else st.else_body
                    )
                    new_else = sink_private_allocs_into_parallel_loops(
                        pre_else,
                        outer_vars=frozenset(blk_vars),
                        loop_bounds=cur_bounds,
                        let_defs=blk_lets,
                    )
                out.append(replace(st, then_body=new_then, else_body=new_else))
            elif isinstance(st, LIRWhile):
                pre_body = (
                    inject_and_recurse(st.body, blk_vars, cur_bounds, blk_lets)
                    if sunk_into_loop
                    else st.body
                )
                new_body = sink_private_allocs_into_parallel_loops(
                    pre_body,
                    outer_vars=frozenset(blk_vars),
                    loop_bounds=cur_bounds,
                    let_defs=blk_lets,
                )
                out.append(replace(st, body=new_body))
            elif isinstance(st, LIRAffineRegion):
                pre_body = (
                    inject_and_recurse(st.body, blk_vars, cur_bounds, blk_lets)
                    if sunk_into_loop
                    else st.body
                )
                new_body = sink_private_allocs_into_parallel_loops(
                    pre_body,
                    outer_vars=frozenset(blk_vars),
                    loop_bounds=cur_bounds,
                    let_defs=blk_lets,
                )
                out.append(replace(st, body=new_body))
            else:
                out.append(st)
                if isinstance(st, LIRLet):
                    blk_vars.add(st.name)
                    if st.resolved_dtype.is_int:
                        blk_lets[st.name] = st.value
                    else:
                        blk_lets.pop(st.name, None)
                elif isinstance(st, LIRAlloc) and not st.is_buffer:
                    blk_vars.add(st.name)
                    blk_lets.pop(st.name, None)
        return tuple(out)

    return inject_and_recurse(
        stmts,
        set(outer_vars),
        base_bounds,
        base_lets,
        drop_indices=sunk_indices,
    )
