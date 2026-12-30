# SPDX-License-Identifier: MIT
"""Sound cross-iteration dependence checks for LIR loop fission and fusion.

Pure-LIR, zero-``loopy``, zero-``islpy`` exact affine dependence verifier for
splitting a loop body ``[A; B]`` into ``loop(A); loop(B)`` (``fission``) and
merging adjacent loops ``loop(A); loop(B)`` into ``loop(A; B)`` (``fuse``).

Mathematical duality
--------------------
For a loop ``for v = start; v < stop; v += step`` with iteration order
``v_1 <_iter v_2``:

* **Fission** ``loop(A; B) -> loop(A); loop(B)`` reverses the execution order
  of every pair ``(b(v_1), a(v_2))`` with ``v_1 <_iter v_2`` (originally
  ``b(v_1) < a(v_2)``, after fission ``a(v_2) <' b(v_1)``).
* **Fusion** ``loop(A); loop(B) -> loop(A; B)`` reverses the execution order
  of every pair ``(a(v_2), b(v_1))`` with ``v_1 <_iter v_2`` (originally
  ``a(v_2) < b(v_1)``, after fusion ``b(v_1) <' a(v_2)``).

Hence **both** transforms preserve memory semantics iff no conflicting pair of
accesses ``(a in A, b in B)`` on the same buffer can address the same element
at iterations ``v_1 <_iter v_2`` — across ALL THREE dependence classes:

1. ``W_B <-> R_A`` (backward RAW in fission / WAR in fusion),
2. ``W_A <-> W_B`` (output WAW in both fission and fusion),
3. ``W_A <-> R_B`` (carried anti-dependence WAR in fission / RAW in fusion).

Whenever index expressions are non-affine, opaque (calls/foreign calls),
rank-mismatched, or have unknown step direction with non-zero offset, the
checker conservatively reports a possible dependence so unsafe transforms are
always refused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from loopty.ir.lir import (
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRBufferSlice,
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
    _eval_const_int,
)

from .analysis import _expr_vars_and_bufs, _subst_expr

# Canonical polynomial over loop-invariant integer variables:
# maps sorted tuple of variable names (empty tuple ``()`` for constant) -> coeff.
_InvPoly = dict[tuple[str, ...], int]


@dataclass
class _BufferAccesses:
    """All reads and writes to one outer buffer inside a statement block.

    An entry of ``None`` represents an opaque access (e.g. kernel/foreign call)
    that may touch any element of the buffer.
    """

    reads: list[tuple[LIRExpr, ...] | None] = field(default_factory=list)
    writes: list[tuple[LIRExpr, ...] | None] = field(default_factory=list)


def _collect_mutated_scalars(stmts: Sequence[LIRStmt]) -> set[str]:
    """Return every scalar variable written via ``LIRStore`` inside ``stmts``."""
    mutated: set[str] = set()

    def _walk(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, LIRStore) and not s.indices:
                mutated.add(s.buffer)
            elif isinstance(s, (LIRFor, LIRWhile, LIRAffineRegion)):
                _walk(s.body)
            elif isinstance(s, LIRIf):
                _walk(s.then_body)
                if s.else_body:
                    _walk(s.else_body)

    _walk(stmts)
    return mutated


def _expr_is_pure_int(expr: LIRExpr, impure_vars: set[str]) -> bool:
    """True if ``expr`` has no loads, calls, or references to ``impure_vars``."""
    if isinstance(expr, LIRConst):
        return expr.dtype.is_int and not isinstance(expr.value, bool)
    if isinstance(expr, LIRVar):
        return expr.dtype.is_int and expr.name not in impure_vars
    if isinstance(expr, LIRUnary):
        return expr.dtype.is_int and _expr_is_pure_int(expr.operand, impure_vars)
    if isinstance(expr, LIRCast):
        return expr.dtype.is_int and _expr_is_pure_int(expr.expr, impure_vars)
    if isinstance(expr, LIRBinary):
        return (
            expr.dtype.is_int
            and _expr_is_pure_int(expr.left, impure_vars)
            and _expr_is_pure_int(expr.right, impure_vars)
        )
    if isinstance(expr, (LIRLoad, LIRCall, LIRSelect)):
        return False
    return False


def _collect_buffer_accesses(
    stmts: Sequence[LIRStmt],
    *,
    outer_mutated_scalars: set[str],
) -> dict[str, _BufferAccesses]:
    """Collect outer-buffer accesses in ``stmts``, expanding pure ``LIRLet``s."""
    accesses: dict[str, _BufferAccesses] = {}
    all_mutated_scalars = outer_mutated_scalars | _collect_mutated_scalars(stmts)

    def _entry(buf: str) -> _BufferAccesses:
        ent = accesses.get(buf)
        if ent is None:
            ent = _BufferAccesses()
            accesses[buf] = ent
        return ent

    def _expand(expr: LIRExpr, env: Mapping[str, LIRExpr]) -> LIRExpr:
        return _subst_expr(expr, env) if env else expr

    def _scan_expr_loads(
        expr: LIRExpr,
        local_bufs: set[str],
        env: Mapping[str, LIRExpr],
    ) -> None:
        if isinstance(expr, LIRLoad):
            for idx in expr.indices:
                _scan_expr_loads(idx, local_bufs, env)
            if expr.buffer not in local_bufs:
                expanded = tuple(_expand(idx, env) for idx in expr.indices)
                _entry(expr.buffer).reads.append(expanded)
        elif isinstance(expr, LIRUnary):
            _scan_expr_loads(expr.operand, local_bufs, env)
        elif isinstance(expr, LIRBinary):
            _scan_expr_loads(expr.left, local_bufs, env)
            _scan_expr_loads(expr.right, local_bufs, env)
        elif isinstance(expr, LIRSelect):
            _scan_expr_loads(expr.cond, local_bufs, env)
            _scan_expr_loads(expr.then_val, local_bufs, env)
            _scan_expr_loads(expr.else_val, local_bufs, env)
        elif isinstance(expr, LIRCall):
            for arg in expr.args:
                _scan_expr_loads(arg, local_bufs, env)
        elif isinstance(expr, LIRCast):
            _scan_expr_loads(expr.expr, local_bufs, env)

    def _walk(
        block: Sequence[LIRStmt],
        local_bufs: set[str],
        bound_scalars: set[str],
        env: dict[str, LIRExpr],
        impure_vars: set[str],
    ) -> None:
        lbufs = set(local_bufs)
        lscalars = set(bound_scalars)
        lenv = dict(env)
        limpure = set(impure_vars)

        for stmt in block:
            if isinstance(stmt, LIRAlloc):
                for dim in stmt.shape:
                    _scan_expr_loads(dim, lbufs, lenv)
                if stmt.init is not None:
                    _scan_expr_loads(stmt.init, lbufs, lenv)
                lbufs.add(stmt.name)
                if not stmt.is_buffer:
                    lscalars.add(stmt.name)
                    lenv.pop(stmt.name, None)
                    limpure.add(stmt.name)

            elif isinstance(stmt, LIRLet):
                _scan_expr_loads(stmt.value, lbufs, lenv)
                expanded_val = _expand(stmt.value, lenv)
                if _expr_is_pure_int(expanded_val, limpure):
                    lenv[stmt.name] = expanded_val
                    limpure.discard(stmt.name)
                else:
                    lenv.pop(stmt.name, None)
                    limpure.add(stmt.name)

            elif isinstance(stmt, LIRStore):
                for idx in stmt.indices:
                    _scan_expr_loads(idx, lbufs, lenv)
                _scan_expr_loads(stmt.value, lbufs, lenv)
                if stmt.indices and stmt.buffer not in lbufs:
                    expanded = tuple(_expand(idx, lenv) for idx in stmt.indices)
                    ent = _entry(stmt.buffer)
                    ent.writes.append(expanded)
                    if stmt.op is not None:
                        ent.reads.append(expanded)

            elif isinstance(stmt, LIRAtomic):
                for idx in stmt.indices:
                    _scan_expr_loads(idx, lbufs, lenv)
                _scan_expr_loads(stmt.value, lbufs, lenv)
                if stmt.buffer not in lbufs:
                    expanded = tuple(_expand(idx, lenv) for idx in stmt.indices)
                    ent = _entry(stmt.buffer)
                    ent.reads.append(expanded)
                    ent.writes.append(expanded)
                if stmt.result_var is not None:
                    lenv.pop(stmt.result_var, None)
                    limpure.add(stmt.result_var)

            elif isinstance(stmt, LIRFor):
                _scan_expr_loads(stmt.start, lbufs, lenv)
                _scan_expr_loads(stmt.stop, lbufs, lenv)
                _scan_expr_loads(stmt.step, lbufs, lenv)
                inner_env = dict(lenv)
                inner_env.pop(stmt.var, None)
                inner_impure = limpure | {stmt.var}
                _walk(stmt.body, lbufs, lscalars, inner_env, inner_impure)

            elif isinstance(stmt, LIRWhile):
                _scan_expr_loads(stmt.cond, lbufs, lenv)
                if stmt.max_iters is not None:
                    _scan_expr_loads(stmt.max_iters, lbufs, lenv)
                _walk(stmt.body, lbufs, lscalars, lenv, limpure)

            elif isinstance(stmt, LIRIf):
                _scan_expr_loads(stmt.cond, lbufs, lenv)
                _walk(stmt.then_body, lbufs, lscalars, lenv, limpure)
                if stmt.else_body:
                    _walk(stmt.else_body, lbufs, lscalars, lenv, limpure)

            elif isinstance(stmt, LIRKernelCall):
                for arg in stmt.args:
                    if isinstance(arg, str):
                        if arg not in lbufs and arg not in lscalars:
                            ent = _entry(arg)
                            ent.reads.append(None)
                            ent.writes.append(None)
                    else:
                        _scan_expr_loads(arg, lbufs, lenv)
                if stmt.result is not None:
                    lenv.pop(stmt.result, None)
                    limpure.add(stmt.result)

            elif isinstance(stmt, LIRForeignCall):
                for fparam, arg in zip(stmt.spec.params, stmt.args, strict=False):
                    if fparam.is_buffer:
                        bname: str | None = None
                        if isinstance(arg, str):
                            bname = arg
                        elif isinstance(arg, LIRBufferSlice):
                            bname = arg.buffer
                            _scan_expr_loads(arg.offset, lbufs, lenv)
                            for ix in arg.indices:
                                _scan_expr_loads(ix, lbufs, lenv)
                            for ex in arg.extent:
                                _scan_expr_loads(ex, lbufs, lenv)
                        if bname is not None and bname not in lbufs:
                            ent = _entry(bname)
                            if fparam.is_read:
                                ent.reads.append(None)
                            if fparam.is_written:
                                ent.writes.append(None)
                    elif not isinstance(arg, (str, bytes, LIRBufferSlice)):
                        _scan_expr_loads(arg, lbufs, lenv)
                if stmt.result is not None:
                    lenv.pop(stmt.result, None)
                    limpure.add(stmt.result)

            elif isinstance(stmt, LIRAffineRegion):
                _walk(stmt.body, lbufs, lscalars, lenv, limpure)

    _walk(stmts, set(), set(), {}, set(all_mutated_scalars))
    return accesses


def _poly_add(a: _InvPoly, b: _InvPoly, sign: int = 1) -> _InvPoly:
    out = dict(a)
    for mon, coeff in b.items():
        val = out.get(mon, 0) + sign * coeff
        if val == 0:
            out.pop(mon, None)
        else:
            out[mon] = val
    return out


def _poly_scale(a: _InvPoly, factor: int) -> _InvPoly:
    if factor == 0:
        return {}
    return {mon: coeff * factor for mon, coeff in a.items()}


def _poly_mul(a: _InvPoly, b: _InvPoly) -> _InvPoly:
    out: _InvPoly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            mon = tuple(sorted((*ma, *mb)))
            val = out.get(mon, 0) + ca * cb
            if val == 0:
                out.pop(mon, None)
            else:
                out[mon] = val
    return out


def _linear_form_in_var(
    expr: LIRExpr,
    loop_var: str,
    invariant_vars: set[str],
) -> tuple[int, _InvPoly] | None:
    """Decompose ``expr == coeff * loop_var + poly(invariant_vars)`` if exact.

    Returns ``None`` if ``expr`` contains non-affine operations (loads,
    division, modulo, selects, calls), inner loop variables, mutated scalars,
    or products of ``loop_var`` with non-constant terms.
    """
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            val = int(expr.value)
            return (0, {(): val} if val != 0 else {})
        return None
    if isinstance(expr, LIRVar):
        if expr.name == loop_var:
            return (1, {})
        if expr.name in invariant_vars:
            return (0, {(expr.name,): 1})
        return None
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _linear_form_in_var(expr.expr, loop_var, invariant_vars)
    if isinstance(expr, LIRUnary) and expr.op == "-" and expr.dtype.is_int:
        inner = _linear_form_in_var(expr.operand, loop_var, invariant_vars)
        if inner is None:
            return None
        return (-inner[0], _poly_scale(inner[1], -1))
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        if expr.op == "+":
            lf = _linear_form_in_var(expr.left, loop_var, invariant_vars)
            rf = _linear_form_in_var(expr.right, loop_var, invariant_vars)
            if lf is None or rf is None:
                return None
            return (lf[0] + rf[0], _poly_add(lf[1], rf[1], +1))
        if expr.op == "-":
            lf = _linear_form_in_var(expr.left, loop_var, invariant_vars)
            rf = _linear_form_in_var(expr.right, loop_var, invariant_vars)
            if lf is None or rf is None:
                return None
            return (lf[0] - rf[0], _poly_add(lf[1], rf[1], -1))
        if expr.op == "*":
            lf = _linear_form_in_var(expr.left, loop_var, invariant_vars)
            rf = _linear_form_in_var(expr.right, loop_var, invariant_vars)
            if lf is None or rf is None:
                return None
            lc, lp = lf
            rc, rp = rf
            # Constant * anything
            if lc == 0 and all(m == () for m in lp):
                k = lp.get((), 0)
                return (k * rc, _poly_scale(rp, k))
            if rc == 0 and all(m == () for m in rp):
                k = rp.get((), 0)
                return (lc * k, _poly_scale(lp, k))
            # Invariant * invariant (e.g. stride * row + i)
            if lc == 0 and rc == 0:
                return (0, _poly_mul(lp, rp))
            return None
    return None


def _loop_trip_count(loop: LIRFor) -> int | None:
    """Return exact constant trip count of ``loop``, or ``None`` if symbolic."""
    start = _eval_const_int(loop.start)
    stop = _eval_const_int(loop.stop)
    step = _eval_const_int(loop.step)
    if start is None or stop is None or step is None or step == 0:
        return None
    if step > 0:
        return max(0, (stop - start + step - 1) // step)
    return max(0, (start - stop + (-step) - 1) // (-step))


def _pair_proved_no_reversed_conflict(
    idx_a: tuple[LIRExpr, ...] | None,
    idx_b: tuple[LIRExpr, ...] | None,
    *,
    loop_var: str,
    step_val: int | None,
    trip_count: int | None,
    invariant_vars: set[str],
) -> bool:
    """True iff ``idx_b(v_1) != idx_a(v_2)`` for all ``v_1 <_iter v_2``."""
    if trip_count is not None and trip_count <= 1:
        return True
    if idx_a is None or idx_b is None:
        return False
    if len(idx_a) != len(idx_b):
        return False

    for ea, eb in zip(idx_a, idx_b, strict=True):
        fa = _linear_form_in_var(ea, loop_var, invariant_vars)
        fb = _linear_form_in_var(eb, loop_var, invariant_vars)
        if fa is None or fb is None:
            continue
        ca, pa = fa
        cb, pb = fb
        ka = pa.get((), 0)
        kb = pb.get((), 0)
        ra = {m: c for m, c in pa.items() if m != ()}
        rb = {m: c for m, c in pb.items() if m != ()}
        if ca != cb or ra != rb:
            continue
        if ca == 0:
            # Both constant/invariant in loop_var with identical residual:
            # disjoint iff their constant offsets differ.
            if ka != kb:
                return True
            continue
        # ca == cb != 0 and ra == rb:
        # idx_b(v_1) == idx_a(v_2)  <=>  ca * (v_2 - v_1) == kb - ka.
        diff = kb - ka
        if step_val is None:
            # Unknown step sign: safe only when diff == 0 (since v_1 != v_2).
            if diff == 0:
                return True
            continue
        if step_val == 0:
            continue
        # v_2 - v_1 = t * step_val with integer t >= 1, so (ca * step_val) * t == diff.
        m = ca * step_val
        if m > 0:
            if diff < m or (diff % m) != 0:
                return True
            t = diff // m
            if trip_count is not None and t >= trip_count:
                return True
        else:
            if diff > m or (diff % (-m)) != 0:
                return True
            t = diff // m
            if trip_count is not None and t >= trip_count:
                return True

    return False


def _conflicting_buffers(
    list_a_map: Mapping[str, Sequence[tuple[LIRExpr, ...] | None]],
    list_b_map: Mapping[str, Sequence[tuple[LIRExpr, ...] | None]],
    *,
    loop_var: str,
    step_val: int | None,
    trip_count: int | None,
    invariant_vars: set[str],
) -> list[str]:
    """Return sorted buffer names where ``(a in A, b in B)`` may conflict."""
    bad: list[str] = []
    for bname in sorted(set(list_a_map) & set(list_b_map)):
        alist = list_a_map[bname]
        blist = list_b_map[bname]
        if not alist or not blist:
            continue
        conflict = False
        for idx_a in alist:
            for idx_b in blist:
                if not _pair_proved_no_reversed_conflict(
                    idx_a,
                    idx_b,
                    loop_var=loop_var,
                    step_val=step_val,
                    trip_count=trip_count,
                    invariant_vars=invariant_vars,
                ):
                    conflict = True
                    break
            if conflict:
                break
        if conflict:
            bad.append(bname)
    return bad


def check_split_merge_array_dependences(
    part1: Sequence[LIRStmt],
    part2: Sequence[LIRStmt],
    loop: LIRFor,
    *,
    invariant_vars: set[str],
    outer_mutated_scalars: set[str],
) -> tuple[list[str], list[str], list[str]]:
    """Check all 3 dependence classes between ``part1`` (A) and ``part2`` (B).

    Returns ``(w2_r1_buffers, w1_w2_buffers, w1_r2_buffers)`` where:
    - ``w2_r1_buffers``: ``R_A <-> W_B`` (backward RAW in fission / WAR in fusion)
    - ``w1_w2_buffers``: ``W_A <-> W_B`` (output WAW in both)
    - ``w1_r2_buffers``: ``W_A <-> R_B`` (carried WAR in fission / RAW in fusion)
    """
    acc1 = _collect_buffer_accesses(part1, outer_mutated_scalars=outer_mutated_scalars)
    acc2 = _collect_buffer_accesses(part2, outer_mutated_scalars=outer_mutated_scalars)

    reads1 = {b: a.reads for b, a in acc1.items() if a.reads}
    writes1 = {b: a.writes for b, a in acc1.items() if a.writes}
    reads2 = {b: a.reads for b, a in acc2.items() if a.reads}
    writes2 = {b: a.writes for b, a in acc2.items() if a.writes}

    step_val = _eval_const_int(loop.step)
    trip_count = _loop_trip_count(loop)
    inv = invariant_vars - {loop.var} - outer_mutated_scalars

    w2_r1 = _conflicting_buffers(
        reads1,
        writes2,
        loop_var=loop.var,
        step_val=step_val,
        trip_count=trip_count,
        invariant_vars=inv,
    )
    w1_w2 = _conflicting_buffers(
        writes1,
        writes2,
        loop_var=loop.var,
        step_val=step_val,
        trip_count=trip_count,
        invariant_vars=inv,
    )
    w1_r2 = _conflicting_buffers(
        writes1,
        reads2,
        loop_var=loop.var,
        step_val=step_val,
        trip_count=trip_count,
        invariant_vars=inv,
    )
    return w2_r1, w1_w2, w1_r2


def loop_bound_vars_and_bufs(loop: LIRFor) -> tuple[set[str], set[str]]:
    """Return ``(vars_read, bufs_read)`` across ``loop``'s start, stop, and step."""
    bvars: set[str] = set()
    bbufs: set[str] = set()
    for be in (loop.start, loop.stop, loop.step):
        ev, eb = _expr_vars_and_bufs(be)
        bvars.update(ev)
        bbufs.update(eb)
    return bvars, bbufs
