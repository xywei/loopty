# SPDX-License-Identifier: MIT
"""IR-level slice and scalar-guard planning for distributed MPI reductions.

Determines from the kernel ``Term`` IR:
1. The exact LHS slice of each reduced output written by each statement
   (``"ALL"``, a single coordinate tuple ``(k,)``, a rectangular Python
   ``slice`` tuple, or an exact static ISL boolean mask) so untouched cells of
   ``y`` are NEVER touched or communicated across MPI ranks.
2. Whether each statement has a runtime guard (domain/parameter guard like
   ``if x.dom.size > 0`` or loop-invariant scalar guard like ``if a > 5`` /
   ``if flag[0] > 0.0``), evaluating it directly to a single 1-byte scalar
   ``active`` flag per guarded statement — zero per-element written-mask
   arrays, zero value-guessing sentinels, zero extra C kernel builds, and zero
   value collisions (immune to ``-1``, ``0``, ``INT_MIN``, ``NaN``, ``-0.0``,
   and ``~y``).
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class ReducedStmtPlan:
    """IR-derived reduction slice and scalar active flag for one statement."""

    #: ``"ALL"``, a single-element index tuple ``(k, ...)``, a tuple of Python
    #: ``slice`` objects, or a static ``np.ndarray`` boolean mask.
    target: Any
    #: Shape of the reduced slice (``()`` for a single scalar cell).
    target_shape: tuple[int, ...]
    #: True if this statement requires a 1-byte scalar ``active`` allreduce.
    needs_active_bit: bool
    #: Whether this rank is locally active for this statement.
    local_active: bool


@dataclass(frozen=True)
class ReducedOutputPlan:
    """Complete IR-derived reduction plan for one reduced output buffer."""

    #: Per-statement plans (empty tuple means output is never written).
    stmts: tuple[ReducedStmtPlan, ...]
    #: True if all writes can be executed via exact IR slicing + scalar bits;
    #: False if the output has a non-analyzable/raw-callable dynamic write.
    exact: bool = True
    #: Reason why ``exact`` is False (used for strict-soundness refusal).
    reason: str = ""


def _eval_const_index(expr: Any, sizes: Mapping[str, int]) -> int | None:
    """Evaluate a constant/size-only subscript expression to an int, or ``None``."""
    from loopty.ir.expr import ADD_TYPES, PRODUCT_TYPES, VAR_TYPES

    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return int(expr)
    if isinstance(expr, VAR_TYPES):
        val = sizes.get(expr.name)
        return int(val) if val is not None else None
    if isinstance(expr, ADD_TYPES):
        total = 0
        for ch in expr.children:
            v = _eval_const_index(ch, sizes)
            if v is None:
                return None
            total += v
        return total
    if isinstance(expr, PRODUCT_TYPES):
        prod = 1
        for ch in expr.children:
            v = _eval_const_index(ch, sizes)
            if v is None:
                return None
            prod *= v
        return prod
    return None


def _eval_scalar_expr(
    expr: Any,
    sizes: Mapping[str, int],
    fixed: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> tuple[bool, Any]:
    """Evaluate a pure loop-invariant scalar expression -> ``(ok, value)``."""
    import numpy as np

    from loopty.ir.expr import (
        ADD_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access

    if isinstance(expr, (bool, int, float, np.generic)):
        return True, expr
    if isinstance(expr, VAR_TYPES):
        nm = expr.name
        if nm in fixed:
            return True, fixed[nm]
        if nm in sizes:
            return True, sizes[nm]
        if nm in inputs and not isinstance(inputs[nm], np.ndarray):
            return True, inputs[nm]
        return False, None
    if isinstance(expr, Access):
        arr = inputs.get(expr.array)
        if not isinstance(arr, np.ndarray):
            return False, None
        coords: list[int] = []
        for ix in expr.indices:
            ok, v = _eval_scalar_expr(ix, sizes, fixed, inputs)
            if not ok or isinstance(v, (bool, np.bool_)):
                return False, None
            coords.append(int(v))
        try:
            return True, arr[tuple(coords)]
        except IndexError:
            return False, None
    if isinstance(expr, SUBSCRIPT_TYPES):
        agg = expr.aggregate
        if not isinstance(agg, VAR_TYPES):
            return False, None
        arr = inputs.get(agg.name)
        if not isinstance(arr, np.ndarray):
            return False, None
        raw_idx = expr.index
        idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
        coords = []
        for ix in idx_tuple:
            ok, v = _eval_scalar_expr(ix, sizes, fixed, inputs)
            if not ok or isinstance(v, (bool, np.bool_)):
                return False, None
            coords.append(int(v))
        try:
            return True, arr[tuple(coords)]
        except IndexError:
            return False, None
    if isinstance(expr, COMPARISON_TYPES):
        ok_l, lv = _eval_scalar_expr(expr.left, sizes, fixed, inputs)
        ok_r, rv = _eval_scalar_expr(expr.right, sizes, fixed, inputs)
        if not (ok_l and ok_r):
            return False, None
        cmp_ops = {
            "<": operator.lt,
            "<=": operator.le,
            ">": operator.gt,
            ">=": operator.ge,
            "==": operator.eq,
            "!=": operator.ne,
        }
        fn = cmp_ops.get(expr.operator)
        if fn is None:
            return False, None
        return True, bool(fn(lv, rv))
    if isinstance(expr, LOGICAL_AND_TYPES):
        for ch in expr.children:
            ok, v = _eval_scalar_expr(ch, sizes, fixed, inputs)
            if not ok:
                return False, None
            if not bool(v):
                return True, False
        return True, True
    if isinstance(expr, LOGICAL_OR_TYPES):
        for ch in expr.children:
            ok, v = _eval_scalar_expr(ch, sizes, fixed, inputs)
            if not ok:
                return False, None
            if bool(v):
                return True, True
        return True, False
    if isinstance(expr, LOGICAL_NOT_TYPES):
        ok, v = _eval_scalar_expr(expr.child, sizes, fixed, inputs)
        return (True, not bool(v)) if ok else (False, None)
    if isinstance(expr, ADD_TYPES):
        acc: Any = 0
        for ch in expr.children:
            ok, v = _eval_scalar_expr(ch, sizes, fixed, inputs)
            if not ok:
                return False, None
            acc = acc + v
        return True, acc
    if isinstance(expr, PRODUCT_TYPES):
        acc = 1
        for ch in expr.children:
            ok, v = _eval_scalar_expr(ch, sizes, fixed, inputs)
            if not ok:
                return False, None
            acc = acc * v
        return True, acc
    if isinstance(expr, QUOTIENT_TYPES):
        ok_n, nv = _eval_scalar_expr(expr.numerator, sizes, fixed, inputs)
        ok_d, dv = _eval_scalar_expr(expr.denominator, sizes, fixed, inputs)
        return (True, nv / dv) if (ok_n and ok_d) else (False, None)
    if isinstance(expr, FLOORDIV_TYPES):
        ok_n, nv = _eval_scalar_expr(expr.numerator, sizes, fixed, inputs)
        ok_d, dv = _eval_scalar_expr(expr.denominator, sizes, fixed, inputs)
        return (True, nv // dv) if (ok_n and ok_d) else (False, None)
    if isinstance(expr, REMAINDER_TYPES):
        ok_n, nv = _eval_scalar_expr(expr.numerator, sizes, fixed, inputs)
        ok_d, dv = _eval_scalar_expr(expr.denominator, sizes, fixed, inputs)
        return (True, nv % dv) if (ok_n and ok_d) else (False, None)
    if isinstance(expr, IF_TYPES):
        ok_c, cv = _eval_scalar_expr(expr.condition, sizes, fixed, inputs)
        if not ok_c:
            return False, None
        branch = expr.then if bool(cv) else expr.else_
        return _eval_scalar_expr(branch, sizes, fixed, inputs)
    return False, None


def _guard_is_affinely_implied(
    guard: Any,
    specialized_dom: Any,
    inames: tuple[str, ...],
    sizes: Mapping[str, int],
) -> bool:
    """Return True if an iname guard is purely affine and implied by ``dom``."""
    import islpy as isl

    from loopty.ir import flow
    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
        SUBSCRIPT_TYPES,
    )
    from loopty.ir.term import Access

    def _to_isl_conds(node: Any) -> list[str] | None:
        if isinstance(node, LOGICAL_AND_TYPES):
            out: list[str] = []
            for ch in node.children:
                sub = _to_isl_conds(ch)
                if sub is None:
                    return None
                out.extend(sub)
            return out
        if isinstance(node, COMPARISON_TYPES):
            op = "=" if node.operator == "==" else node.operator
            if op not in ("<", "<=", ">", ">=", "="):
                return None
            # Reject any array read inside the guard.
            stack: list[Any] = [node.left, node.right]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (Access, SUBSCRIPT_TYPES)):
                    return None
                if hasattr(cur, "children") and callable(cur.children):
                    kids = cur.children()
                    if isinstance(kids, (tuple, list)):
                        stack.extend(kids)
            try:
                lt = flow.expr_text(node.left, None, None)
                rt = flow.expr_text(node.right, None, None)
            except flow.NonAffine:
                return None
            return [f"({lt}) {op} ({rt})"]
        return None

    conds = _to_isl_conds(guard)
    if not conds:
        return False
    iname_set = set(inames)
    params = sorted(
        {
            nm
            for c in conds
            for nm in flow.free_names(c)
            if nm not in iname_set
        }
    )
    eqs = [f"{pn} = {int(sizes[pn])}" for pn in params if pn in sizes]
    if len(eqs) != len(params):
        return False
    p_hdr = f"[{', '.join(params)}] -> " if params else ""
    d_hdr = f"[{', '.join(inames)}]"
    try:
        g_set = isl.Set(f"{p_hdr}{{ {d_hdr} : {' and '.join([*conds, *eqs])} }}")
        g_set = g_set.project_out(isl.dim_type.param, 0, g_set.dim(isl.dim_type.param))
        return bool(specialized_dom.is_subset(g_set))
    except Exception:  # noqa: BLE001
        return False


def _specialize_dom(
    dom: Any,
    inames: tuple[str, ...],
    param_vals: Mapping[str, int],
) -> Any:
    """Intersect ``dom`` with ``p = param_vals[p]`` and project out all params."""
    import islpy as isl

    if hasattr(dom, "as_isl"):
        dom = dom.as_isl()
    n_p = dom.dim(isl.dim_type.param)
    p_names = [dom.get_dim_name(isl.dim_type.param, k) for k in range(n_p)]
    eqs = [
        f"{pn} = {int(param_vals[pn])}"
        for pn in p_names
        if pn and pn in param_vals
    ]
    if eqs:
        p_hdr = f"[{', '.join(p for p in p_names if p)}] -> "
        d_hdr = f"[{', '.join(inames)}]"
        dom = dom.intersect(isl.Set(f"{p_hdr}{{ {d_hdr} : {' and '.join(eqs)} }}"))
    return dom.project_out(isl.dim_type.param, 0, dom.dim(isl.dim_type.param))


def _target_from_isl_domain(
    td: Any,
    inames: tuple[str, ...],
    shape: tuple[int, ...],
) -> tuple[Any, tuple[int, ...]] | None:
    """Extract ``(target, target_shape)`` from a 0-param ISL domain over ``inames``."""
    import islpy as isl
    import numpy as np

    if td.is_empty():
        return None
    d_hdr = f"[{', '.join(inames)}]"
    box_c = " and ".join(
        f"0 <= {v} < {int(sz)}" for v, sz in zip(inames, shape, strict=True)
    )
    full_box = isl.Set(f"{{ {d_hdr} : {box_c} }}")
    if td.is_equal(full_box):
        return "ALL", shape

    # Check if td is a single axis-aligned rectangular slice (0 extra memory!).
    slices: list[slice] = []
    rect_conds: list[str] = []
    rect_shape: list[int] = []
    is_rect = True
    for d, (v, sz) in enumerate(zip(inames, shape, strict=True)):
        lo_v = td.dim_min_val(d)
        hi_v = td.dim_max_val(d)
        if not (lo_v.is_int() and hi_v.is_int()):
            is_rect = False
            break
        lo = int(lo_v.to_python())
        hi = int(hi_v.to_python())
        if lo < 0 or hi >= sz or lo > hi:
            is_rect = False
            break
        slices.append(slice(lo, hi + 1))
        rect_conds.append(f"{lo} <= {v} <= {hi}")
        rect_shape.append(hi - lo + 1)
    if is_rect:
        rect = isl.Set(f"{{ {d_hdr} : {' and '.join(rect_conds)} }}")
        if td.is_equal(rect):
            return tuple(slices), tuple(rect_shape)

    # General affine polyhedron on small output: static boolean mask from ISL.
    if int(np.prod(shape)) <= 65_536:
        mask = np.zeros(shape, dtype=bool)
        td.foreach_point(
            lambda pt, _m=mask, _nd=len(shape): _m.__setitem__(
                tuple(
                    int(pt.get_coordinate_val(isl.dim_type.set, d).to_python())
                    for d in range(_nd)
                ),
                True,
            )
        )
        return mask, (int(mask.sum()),)
    return None


def plan_reduced_output(
    schedule: Any,
    oname: str,
    shape: tuple[int, ...],
    *,
    local_sizes: Mapping[str, int],
    global_sizes: Mapping[str, int],
    fixed: Mapping[str, Any],
    inputs: Mapping[str, Any],
    empty_rank: bool,
) -> ReducedOutputPlan:
    """Build an IR-derived reduction plan for reduced output ``oname``.

    The target slice structure (number of statements, each statement's
    ``target``, ``target_shape``, and ``needs_active_bit``) is computed using
    rank-invariant output/global sizes so ALL ranks (including empty ranks)
    execute identical MPI collective sequences without deadlock.
    """
    from loopty.ir.description import variables_in
    from loopty.ir.expr import VAR_TYPES

    term = getattr(schedule, "_term", None)
    if term is None or not hasattr(term, "stmts"):
        return ReducedOutputPlan(stmts=(), exact=False, reason="no kernel Term IR")

    stmts = [s for s in term.stmts if s.assignee.array == oname]
    if not stmts:
        return ReducedOutputPlan(stmts=(), exact=True)

    # Identify output-shape parameter sizes (identical on all ranks, never
    # dependent on a rank's local distributed-input length).
    out_param_sizes: dict[str, int] = {}
    params_map = dict(getattr(term, "params", ()))
    o_type = params_map.get(oname)
    if o_type is not None and hasattr(o_type, "axes"):
        for ax_i, ext in enumerate(o_type.axes):
            if isinstance(ext, VAR_TYPES) and ax_i < len(shape):
                out_param_sizes[ext.name] = int(shape[ax_i])

    # Identify which size parameters vary across ranks (distributed input dims).
    varying_params = {
        k
        for k, lv in local_sizes.items()
        if k in global_sizes and global_sizes[k] != lv
    }
    # Even on 1 rank where local == global, any parameter belonging to a
    # distributed input may be 0 on empty ranks on multi-rank runs.
    rank_inv_sizes = {
        k: v
        for k, v in global_sizes.items()
        if k in out_param_sizes or k not in varying_params
    }
    rank_inv_sizes.update(out_param_sizes)

    planned: list[ReducedStmtPlan] = []
    for s in stmts:
        idxs = tuple(s.assignee.indices)
        if len(idxs) != len(shape):
            return ReducedOutputPlan(
                stmts=(),
                exact=False,
                reason=f"statement {s.id!r} index rank mismatch on {oname!r}",
            )

        # 1. Determine rank-invariant target slice on `oname`.
        if not s.inames:
            coords: list[int] = []
            for ax_i, ix in enumerate(idxs):
                c = _eval_const_index(ix, rank_inv_sizes)
                if c is None or c < 0 or c >= shape[ax_i]:
                    return ReducedOutputPlan(
                        stmts=(),
                        exact=False,
                        reason=(
                            f"statement {s.id!r} writes non-constant index on "
                            f"reduced output {oname!r}"
                        ),
                    )
                coords.append(c)
            target: Any = tuple(coords)
            target_shape: tuple[int, ...] = ()
        elif (
            len(s.inames) == len(shape)
            and all(isinstance(ix, VAR_TYPES) for ix in idxs)
            and tuple(ix.name for ix in idxs) == tuple(s.inames)
        ):
            try:
                td_inv = _specialize_dom(s.domain, tuple(s.inames), out_param_sizes)
                resolved = _target_from_isl_domain(td_inv, tuple(s.inames), shape)
            except Exception:  # noqa: BLE001
                resolved = None
            if resolved is None:
                return ReducedOutputPlan(
                    stmts=(),
                    exact=False,
                    reason=(
                        f"statement {s.id!r} domain on {oname!r} could not be "
                        "resolved to a static target slice"
                    ),
                )
            target, target_shape = resolved
        else:
            return ReducedOutputPlan(
                stmts=(),
                exact=False,
                reason=(
                    f"statement {s.id!r} uses non-direct write subscript on "
                    f"reduced output {oname!r}"
                ),
            )

        # 2. Determine whether statement has a runtime/domain guard and
        #    evaluate this rank's scalar `local_active` bit directly!
        has_guard = s.guard is not None or bool(getattr(s, "path", ()))
        if not has_guard:
            planned.append(
                ReducedStmtPlan(
                    target=target,
                    target_shape=target_shape,
                    needs_active_bit=False,
                    local_active=not empty_rank,
                )
            )
            continue

        # Check if guard depends on statement loop variables (`s.inames`).
        guard_vars = variables_in(s.guard) if s.guard is not None else set()
        iname_set = set(s.inames)
        if s.guard is not None and (guard_vars & iname_set):
            # Affine loop-index guard (e.g. `if j >= 1:`): check if already
            # fully encoded in the specialized ISL domain!
            try:
                td_inv = _specialize_dom(s.domain, tuple(s.inames), out_param_sizes)
                implied = _guard_is_affinely_implied(
                    s.guard, td_inv, tuple(s.inames), out_param_sizes
                )
            except Exception:  # noqa: BLE001
                implied = False
            if not implied:
                return ReducedOutputPlan(
                    stmts=(),
                    exact=False,
                    reason=(
                        f"statement {s.id!r} has a per-element data-dependent "
                        f"guard on reduced output {oname!r}"
                    ),
                )
            # Check if any outer domain constraint (e.g. `n > 0`) still gates
            # the whole loop on this rank.
            dom_local = (
                None
                if empty_rank
                else _specialize_dom(s.domain, tuple(s.inames), local_sizes)
            )
            has_outer_param_guard = bool(
                any(
                    (variables_in(cond) - iname_set) - set(out_param_sizes)
                    for cond, _d in getattr(s, "path", ())
                )
            )
            local_active = (
                False if dom_local is None else not bool(dom_local.is_empty())
            )
            planned.append(
                ReducedStmtPlan(
                    target=target,
                    target_shape=target_shape,
                    needs_active_bit=has_outer_param_guard,
                    local_active=local_active,
                )
            )
            continue

        # Loop-invariant / scalar guard (e.g. `if x.dom.size > 0:`,
        # `if a > 5:`, `if flag[0] > 0.0:`): evaluate directly to 1 scalar bit!
        if empty_rank:
            local_active = False
        else:
            dom_local = _specialize_dom(s.domain, tuple(s.inames), local_sizes)
            if dom_local.is_empty():
                local_active = False
            elif s.guard is None:
                local_active = True
            else:
                ok_g, val_g = _eval_scalar_expr(s.guard, local_sizes, fixed, inputs)
                if not ok_g:
                    return ReducedOutputPlan(
                        stmts=(),
                        exact=False,
                        reason=(
                            f"statement {s.id!r} guard could not be statically "
                            f"evaluated on reduced output {oname!r}"
                        ),
                    )
                local_active = bool(val_g)

        planned.append(
            ReducedStmtPlan(
                target=target,
                target_shape=target_shape,
                needs_active_bit=True,
                local_active=local_active,
            )
        )

    return ReducedOutputPlan(stmts=tuple(planned), exact=True)


def flip_all_bits(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous copy of ``arr`` with every bit inverted."""
    import numpy as np

    flipped = np.ascontiguousarray(arr).copy()
    if flipped.dtype == np.bool_:
        flipped[:] = ~flipped
    elif flipped.nbytes > 0:
        flipped.view(np.uint8)[:] ^= np.uint8(0xFF)
    return flipped


def bytes_differ_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise boolean mask of cells whose raw byte patterns differ."""
    import numpy as np

    if a.size == 0:
        return np.zeros(a.shape, dtype=bool)
    if a.dtype == np.bool_:
        return np.asarray(a != b, dtype=bool)
    ab = np.ascontiguousarray(a).view(np.uint8).reshape((*a.shape, -1))
    bb = np.ascontiguousarray(b).view(np.uint8).reshape((*b.shape, -1))
    return np.asarray((ab != bb).any(axis=-1), dtype=bool)
