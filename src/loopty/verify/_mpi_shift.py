"""Static window-shift & global-size invariance verification for MPI distribution.

``DistributedMPISchedule`` and ``HaloExchangeND`` run the unchanged local kernel
on each rank's padded subdomain window ``[delta, delta + n_win)`` of length
``n_win <= N``, mapping global index ``I`` to local index ``i_loc = I - delta``
and global axis extent ``N`` to local extent ``n_win``.

For multi-rank execution to agree with single-rank execution, every statement
must be **window-shift and size invariant** along every divided axis:

1. **No divided loop index or divided axis extent as a value** (outside
   distributed-axis subscripts already verified by the halo check): e.g.
   ``y[i] = x[i] * i``, ``y[i] = x[i] / y.dom.size``, ``y[i] = table[i]``,
   or ``y[i, j] = x[i, i]`` (when axis 1 is not divided) are refuted.
2. **Exact ISL window-shift invariance of domains, guards, and reductions**:
   every statement domain/guard (and every ``Select`` condition or inner
   ``Reduction`` domain) must evaluate identically on the global domain
   ``(I, N)`` and on every valid rank window ``(i_loc, n_win)`` consistent
   with declared halo ``(h_lo, h_hi)`` (and optional ``halo_offset_arg``).
   For example, ``if i >= 1:`` is refuted for ``halo=(0, 0)`` (because rank 1
   re-triggers ``i_loc == 0``), while ``if i >= 1:`` is proved invariant for
   ``halo=(1, 0)`` and clamped 5-point stencils are proved invariant for
   ``halo=(2, 2)``.
3. **Exact interior shift-invariance for periodic halos**: under
   ``periodic=True``, every rank with ``P > 1`` receives wrapped ghosts of
   width ``(h_lo, h_hi)`` and executes the interior region
   ``[h_lo, n_win - h_hi)``; any guard, value, or reduction that varies across
   interior positions is refuted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ShiftInvarianceViolation",
    "check_mpi_shift_invariance",
]


@dataclass(frozen=True)
class ShiftInvarianceViolation:
    """Concrete witness that a kernel is not shift/size-invariant across MPI ranks."""

    axis: int
    stmt_id: str
    kind: str
    expr_text: str
    witness: str


def _render(expr: Any) -> str:
    from lanky.terms import render

    return str(render(expr))


def _extract_array_access(node: Any) -> tuple[str, tuple[Any, ...]] | None:
    """Return ``(array_name, indices_tuple)`` for ``Access`` or ``Subscript``."""
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access

    if isinstance(node, Access):
        return node.array, tuple(node.indices)
    if isinstance(node, SUBSCRIPT_TYPES):
        agg = node.aggregate
        if isinstance(agg, VAR_TYPES):
            idx = node.index
            indices = idx if isinstance(idx, tuple) else (idx,)
            return agg.name, indices
    return None


def _expr_has_access(expr: Any) -> bool:
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    stack = [expr]
    while stack:
        node = stack.pop()
        if _extract_array_access(node) is not None or isinstance(node, Reduction):
            return True
        if isinstance(node, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(node))
        elif isinstance(node, (tuple, list)):
            stack.extend(node)
    return False


def _isl_param_names(isl: Any, isl_set: Any) -> list[str]:
    out: list[str] = []
    for k in range(isl_set.dim(isl.dim_type.param)):
        nm = isl_set.get_dim_name(isl.dim_type.param, k)
        if nm:
            out.append(nm)
    return out


def _isl_set_dim_names(isl: Any, isl_set: Any) -> list[str]:
    out: list[str] = []
    for k in range(isl_set.dim(isl.dim_type.set)):
        nm = isl_set.get_dim_name(isl.dim_type.set, k)
        out.append(nm or f"d{k}")
    return out


def _try_affine_text(
    expr: Any,
    reflected_names: set[str],
    rename: Mapping[str, str] | None = None,
) -> str | None:
    from loopty.ir import flow
    from loopty.ir.description import variables_in

    if _expr_has_access(expr):
        return None
    if variables_in(expr) & reflected_names:
        return None
    try:
        return flow.expr_text(expr, rename, None)
    except flow.NonAffine:
        return None


def _guard_to_isl_set(
    isl: Any,
    guard: Any,
    base_dom: Any,
    inames: Sequence[str],
    reflected_names: set[str],
) -> tuple[Any, bool]:
    """Convert ``guard`` into an ``isl.Set`` subset of ``base_dom``.

    Returns ``(result_set, is_exact)``. When ``guard`` contains data-dependent
    or non-affine comparisons, returns ``(overapprox_set, False)``.
    """
    from loopty.ir import flow
    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
    )

    if guard is None or guard is True:
        return base_dom, True
    if guard is False:
        return isl.Set.empty(base_dom.get_space()), True

    if isinstance(guard, LOGICAL_AND_TYPES):
        cur = base_dom
        exact = True
        for child in guard.children:
            cset, cex = _guard_to_isl_set(isl, child, cur, inames, reflected_names)
            cur, cset = isl.align_two(cur, cset)
            cur = cur.intersect(cset)
            exact = exact and cex
        return cur, exact

    if isinstance(guard, LOGICAL_OR_TYPES):
        cur = isl.Set.empty(base_dom.get_space())
        exact = True
        for child in guard.children:
            cset, cex = _guard_to_isl_set(isl, child, base_dom, inames, reflected_names)
            if not cex:
                return base_dom, False
            cur, cset = isl.align_two(cur, cset)
            cur = cur.union(cset)
        return cur.coalesce(), exact

    if isinstance(guard, LOGICAL_NOT_TYPES):
        cset, cex = _guard_to_isl_set(
            isl, guard.child, base_dom, inames, reflected_names
        )
        if not cex:
            return base_dom, False
        dom_a, cset_a = isl.align_two(base_dom, cset)
        return dom_a.subtract(cset_a).coalesce(), True

    if isinstance(guard, COMPARISON_TYPES):
        l_txt = _try_affine_text(guard.left, reflected_names)
        r_txt = _try_affine_text(guard.right, reflected_names)
        if l_txt is None or r_txt is None:
            return base_dom, False
        op = guard.operator
        if op == "==":
            cond = f"({l_txt}) = ({r_txt})"
        elif op == "!=":
            cond = f"(({l_txt}) < ({r_txt}) or ({l_txt}) > ({r_txt}))"
        elif op in ("<", "<=", ">", ">="):
            cond = f"({l_txt}) {op} ({r_txt})"
        else:
            return base_dom, False
        iname_set = set(inames)
        params = sorted(
            set(_isl_param_names(isl, base_dom))
            | ((flow.free_names(l_txt) | flow.free_names(r_txt)) - iname_set)
        )
        p_hdr = f"[{', '.join(params)}] -> " if params else ""
        s_hdr = f"[{', '.join(inames)}]"
        try:
            cmp_set = isl.Set(f"{p_hdr}{{ {s_hdr} : {cond} }}")
        except Exception:  # noqa: BLE001
            return base_dom, False
        dom_a, cmp_a = isl.align_two(base_dom, cmp_set)
        return dom_a.intersect(cmp_a), True

    return base_dom, False


def _collect_pure_affine_subguards(guard: Any, reflected_names: set[str]) -> list[Any]:
    """Extract maximal purely quasi-affine sub-predicates from a mixed guard."""
    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
    )

    if guard is None or isinstance(guard, bool):
        return []
    if isinstance(guard, COMPARISON_TYPES):
        if (
            _try_affine_text(guard.left, reflected_names) is not None
            and _try_affine_text(guard.right, reflected_names) is not None
        ):
            return [guard]
        return []
    if isinstance(guard, (LOGICAL_AND_TYPES, LOGICAL_OR_TYPES)):
        out: list[Any] = []
        for child in guard.children:
            out.extend(_collect_pure_affine_subguards(child, reflected_names))
        return out
    if isinstance(guard, LOGICAL_NOT_TYPES):
        return _collect_pure_affine_subguards(guard.child, reflected_names)
    return []


def _lift_params_to_set_dims(
    isl: Any,
    s: Any,
    params_to_lift: Sequence[str],
) -> tuple[Any, list[str]]:
    """Move each parameter in ``params_to_lift`` present in ``s`` to set dims."""
    cur = s
    lifted: list[str] = []
    for pname in params_to_lift:
        pos = cur.find_dim_by_name(isl.dim_type.param, pname)
        if pos >= 0:
            n_set = cur.dim(isl.dim_type.set)
            cur = cur.move_dims(isl.dim_type.set, n_set, isl.dim_type.param, pos, 1)
            cur = cur.set_dim_name(isl.dim_type.set, n_set, pname)
            lifted.append(pname)
    return cur, lifted


def _window_shift_mismatch(
    isl: Any,
    eff_dom: Any,
    *,
    i_var: str | None,
    size_vars: Sequence[str],
    halo: tuple[int, int],
    periodic: bool,
    halo_offset_arg: str | None,
    out_size_vars: set[str],
    in_size_vars: set[str],
    assumptions: Sequence[Any] = (),
) -> tuple[bool, str]:
    """Check whether ``eff_dom`` is invariant under MPI local-window shifting.

    Returns ``(is_invariant, witness_message)``.
    """
    from loopty.ir import flow

    if eff_dom.is_empty():
        return True, ""

    orig_params = _isl_param_names(isl, eff_dom)
    orig_dims = _isl_set_dim_names(isl, eff_dom)

    relevant_sizes = [v for v in size_vars if v in orig_params]
    has_ivar = i_var is not None and i_var in orig_dims
    has_off = halo_offset_arg is not None and halo_offset_arg in orig_params

    # If the domain mentions neither the divided loop iname nor any divided
    # axis extent nor the halo_offset_arg, it is trivially shift-invariant.
    if not has_ivar and not relevant_sizes and not has_off:
        return True, ""

    h_lo, h_hi = halo
    off_list = [halo_offset_arg] if has_off else []
    params_to_lift = list(dict.fromkeys([*relevant_sizes, *off_list]))
    lifted_dom, lifted_names = _lift_params_to_set_dims(isl, eff_dom, params_to_lift)
    other_params = [p for p in orig_params if p not in lifted_names]
    other_dims = [d for d in orig_dims if d != i_var]

    # Build joint space:
    #   params: [*other_params, __mpi_N, __mpi_delta, ...]
    #   set dims: [*other_dims, __mpi_I, __mpi_iloc]
    if halo_offset_arg is not None:
        win_params = [
            "__mpi_N",
            "__mpi_delta",
            "__mpi_nloc",
            "__mpi_padlo",
            "__mpi_padhi",
        ]
        all_params = [*other_params, *win_params]
        p_hdr = f"[{', '.join(all_params)}] -> "
        joint_dims = [*other_dims, "__mpi_I", "__mpi_iloc"]
        j_hdr = f"[{', '.join(joint_dims)}]"

        if periodic:
            pad_cond = f"__mpi_padlo = {h_lo} and __mpi_padhi = {h_hi}"
        else:
            pad_lo_cond = (
                f"((__mpi_delta <= {h_lo} and __mpi_padlo = __mpi_delta) "
                f"or (__mpi_delta > {h_lo} and __mpi_padlo = {h_lo}))"
            )
            rem = "(__mpi_N - __mpi_delta - __mpi_nloc)"
            pad_hi_cond = (
                f"(({rem} <= {h_hi} and __mpi_padhi = {rem}) "
                f"or ({rem} > {h_hi} and __mpi_padhi = {h_hi}))"
            )
            pad_cond = f"{pad_lo_cond} and {pad_hi_cond}"

        win_cond = (
            "__mpi_N >= 1 and __mpi_delta >= 0 and __mpi_nloc >= 1 "
            "and __mpi_delta + __mpi_nloc <= __mpi_N "
            "and 0 <= __mpi_iloc < __mpi_nloc "
            "and __mpi_I = __mpi_delta + __mpi_iloc "
            f"and {pad_cond}"
        )
        if periodic:
            win_cond += (
                f" and __mpi_I >= {h_lo} and __mpi_I + {h_hi} < __mpi_N"
            )

        g_targets: list[str] = []
        l_targets: list[str] = []
        for d in orig_dims:
            if d == i_var:
                g_targets.append("__mpi_I")
                l_targets.append("__mpi_iloc")
            else:
                g_targets.append(d)
                l_targets.append(d)
        for nm in lifted_names:
            if nm == halo_offset_arg:
                g_targets.append("0")
                l_targets.append("__mpi_padlo")
            elif nm in in_size_vars and nm not in out_size_vars:
                g_targets.append("__mpi_N")
                l_targets.append("__mpi_nloc + __mpi_padlo + __mpi_padhi")
            else:
                g_targets.append("__mpi_N")
                l_targets.append("__mpi_nloc")
    else:
        win_params = ["__mpi_N", "__mpi_delta", "__mpi_nwin"]
        all_params = [*other_params, *win_params]
        p_hdr = f"[{', '.join(all_params)}] -> "
        joint_dims = [*other_dims, "__mpi_I", "__mpi_iloc"]
        j_hdr = f"[{', '.join(joint_dims)}]"

        if periodic:
            # On P > 1 with periodic=True, every owned point sits inside the
            # halo-padded interior [h_lo, n_win - h_hi). Compare against
            # global interior points [h_lo, N - h_hi); boundary points are
            # verified separately for periodic wrap equivalence.
            win_cond = (
                "__mpi_N >= 1 and __mpi_delta >= 0 and __mpi_nwin >= 1 "
                "and __mpi_delta + __mpi_nwin <= __mpi_N "
                "and 0 <= __mpi_iloc < __mpi_nwin "
                "and __mpi_I = __mpi_delta + __mpi_iloc "
                f"and __mpi_I >= {h_lo} and __mpi_I + {h_hi} < __mpi_N "
                f"and __mpi_iloc >= {h_lo} and __mpi_iloc + {h_hi} < __mpi_nwin"
            )
        else:
            win_cond = (
                "__mpi_N >= 1 and __mpi_delta >= 0 and __mpi_nwin >= 1 "
                "and __mpi_delta + __mpi_nwin <= __mpi_N "
                "and 0 <= __mpi_iloc < __mpi_nwin "
                "and __mpi_I = __mpi_delta + __mpi_iloc "
                f"and (__mpi_delta = 0 or __mpi_iloc >= {h_lo}) "
                f"and (__mpi_delta + __mpi_nwin = __mpi_N "
                f"or __mpi_iloc + {h_hi} < __mpi_nwin)"
            )

        g_targets = []
        l_targets = []
        for d in orig_dims:
            if d == i_var:
                g_targets.append("__mpi_I")
                l_targets.append("__mpi_iloc")
            else:
                g_targets.append(d)
                l_targets.append(d)
        for _nm in lifted_names:
            g_targets.append("__mpi_N")
            l_targets.append("__mpi_nwin")

    # Apply any Schedule.assume(...) constraints on non-divided parameters.
    w_set = isl.Set(f"{p_hdr}{{ {j_hdr} : {win_cond} }}")
    if assumptions:
        try:
            w_set = flow.assume_sizes(w_set, assumptions)
        except Exception:  # noqa: BLE001
            pass

    target_dims = [*orig_dims, *lifted_names]
    # Use distinct range dim names to avoid clashes with joint_dims.
    r_dims = [f"__r_{k}" for k in range(len(target_dims))]
    r_hdr = f"[{', '.join(r_dims)}]"
    g_eqs_r = " and ".join(
        f"{rd} = ({gt})" for rd, gt in zip(r_dims, g_targets, strict=True)
    )
    l_eqs_r = " and ".join(
        f"{rd} = ({lt})" for rd, lt in zip(r_dims, l_targets, strict=True)
    )

    map_g = isl.Map(f"{p_hdr}{{ {j_hdr} -> {r_hdr} : {g_eqs_r} }}")
    map_l = isl.Map(f"{p_hdr}{{ {j_hdr} -> {r_hdr} : {l_eqs_r} }}")

    # Rename lifted_dom's set dims to r_dims and clear tuple name so
    # apply(map.reverse()) matches the anonymous range tuple space of map_g/map_l.
    lifted_r = lifted_dom.reset_tuple_id()
    for k, rd in enumerate(r_dims):
        lifted_r = lifted_r.set_dim_name(isl.dim_type.set, k, rd)

    map_g_rev = map_g.reverse().align_params(lifted_r.get_space())
    lifted_g = lifted_r.align_params(map_g_rev.get_space())
    g_in = lifted_g.apply(map_g_rev)
    w_a, g_in_a = isl.align_two(w_set, g_in)
    g_set = w_a.intersect(g_in_a)

    map_l_rev = map_l.reverse().align_params(lifted_r.get_space())
    lifted_l = lifted_r.align_params(map_l_rev.get_space())
    l_in = lifted_l.apply(map_l_rev)
    w_b, l_in_b = isl.align_two(w_set, l_in)
    l_set = w_b.intersect(l_in_b)

    g_al, l_al = isl.align_two(g_set, l_set)
    mismatch = g_al.subtract(l_al).union(l_al.subtract(g_al))
    if mismatch.is_empty():
        return True, ""

    pt = mismatch.sample_point()
    p_vals: dict[str, int] = {}
    for k in range(mismatch.dim(isl.dim_type.param)):
        nm = mismatch.get_dim_name(isl.dim_type.param, k)
        if nm:
            p_vals[nm] = int(pt.get_coordinate_val(isl.dim_type.param, k).to_python())
    c_vals: dict[str, int] = {}
    for k in range(mismatch.dim(isl.dim_type.set)):
        nm = mismatch.get_dim_name(isl.dim_type.set, k)
        if nm:
            c_vals[nm] = int(pt.get_coordinate_val(isl.dim_type.set, k).to_python())

    n_val = p_vals.get("__mpi_N")
    delta_val = p_vals.get("__mpi_delta")
    nwin_val = p_vals.get("__mpi_nwin", p_vals.get("__mpi_nloc"))
    i_glob = c_vals.get("__mpi_I")
    i_loc = c_vals.get("__mpi_iloc")
    in_g = not g_al.intersect(isl.Set.from_point(pt)).is_empty()
    behavior = (
        "executes globally but is skipped on local window"
        if in_g
        else "is skipped globally but executes on local window"
    )
    witness = (
        f"at global N={n_val}, index={i_glob} vs local window "
        f"[{delta_val}, {(delta_val or 0) + (nwin_val or 0)}) "
        f"(local index={i_loc}, local size={nwin_val}): statement {behavior}"
    )
    return False, witness


def _reduction_covered_axes(
    isl: Any,
    node: Any,
    candidate_axes: Sequence[int],
    divided_sizes_per_axis: Mapping[int, set[str]],
    dist_arrays_per_axis: Mapping[int, set[str]],
) -> dict[int, str]:
    """Return ``{axis: binder}`` for divided axes reduced over by ``node``."""
    from loopty.ir.description import fast_init_args, variables_in
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    if not candidate_axes or not node.inames:
        return {}

    dom = node.domain
    n_set = dom.dim(isl.dim_type.set)
    n_param = dom.dim(isl.dim_type.param)
    param_names = [dom.get_dim_name(isl.dim_type.param, k) for k in range(n_param)]

    # Determine which parameter names actually constrain each reduction binder.
    binder_params: dict[str, set[str]] = {}
    for v in node.inames:
        v_idx = dom.find_dim_by_name(isl.dim_type.set, v)
        if v_idx < 0:
            binder_params[v] = set()
            continue
        dom_v = dom
        if v_idx + 1 < n_set:
            dom_v = dom_v.project_out(isl.dim_type.set, v_idx + 1, n_set - v_idx - 1)
        if v_idx > 0:
            dom_v = dom_v.project_out(isl.dim_type.set, 0, v_idx)
        involved: set[str] = set()
        for k, pname in enumerate(param_names):
            if pname and dom_v.involves_dims(isl.dim_type.param, k, 1):
                involved.add(pname)
        binder_params[v] = involved

    # Collect which divided axes each binder indexes in distributed array reads
    # inside node.body (without descending into nested Reductions).
    cand_set = set(candidate_axes)
    binder_set = set(node.inames)
    body_axis_hints: dict[str, list[int]] = {v: [] for v in node.inames}
    stack: list[Any] = [node.body]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (int, float, bool, str, Reduction)):
            continue
        acc = _extract_array_access(cur)
        if acc is not None:
            arr_name, acc_indices = acc
            for d, idx_expr in enumerate(acc_indices):
                if d in cand_set and arr_name in dist_arrays_per_axis[d]:
                    for v in variables_in(idx_expr) & binder_set:
                        if d not in body_axis_hints[v]:
                            body_axis_hints[v].append(d)
                stack.append(idx_expr)
            continue
        if isinstance(cur, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(cur))
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)

    # Eligible (ax, v) pairs: binder v must be bounded by a divided size of ax.
    eligible: dict[int, list[str]] = {}
    for ax in candidate_axes:
        sz = divided_sizes_per_axis[ax]
        eligible[ax] = [v for v in node.inames if binder_params[v] & sz]

    covered: dict[int, str] = {}
    used_binders: set[str] = set()
    # Pass 1: assign binders that directly index a distributed array along ax.
    for ax in candidate_axes:
        for v in eligible[ax]:
            if v not in used_binders and ax in body_axis_hints[v]:
                covered[ax] = v
                used_binders.add(v)
                break
    # Pass 2: assign any remaining eligible binders in order.
    for ax in candidate_axes:
        if ax in covered:
            continue
        for v in eligible[ax]:
            if v not in used_binders:
                covered[ax] = v
                used_binders.add(v)
                break
    return covered


def _is_rank_invariant_expr(
    isl: Any,
    expr: Any,
    *,
    axes: Sequence[int],
    dist_arrays_per_axis: Mapping[int, set[str]],
    divided_sizes_per_axis: Mapping[int, set[str]],
    div_inames: Mapping[str, int],
    size_var_to_axis: Mapping[str, int],
    reduced_outputs: set[str],
) -> bool:
    """Return True iff ``expr`` evaluates to the same scalar value on every rank."""
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES, VAR_TYPES
    from loopty.ir.term import Reduction

    if expr is None or isinstance(expr, (int, float, bool, str)):
        return True
    if isinstance(expr, Reduction):
        red_params = set(_isl_param_names(isl, expr.domain))
        for ax in axes:
            if red_params & divided_sizes_per_axis[ax]:
                return False
        if expr.clause is not None and not _is_rank_invariant_expr(
            isl,
            expr.clause,
            axes=axes,
            dist_arrays_per_axis=dist_arrays_per_axis,
            divided_sizes_per_axis=divided_sizes_per_axis,
            div_inames=div_inames,
            size_var_to_axis=size_var_to_axis,
            reduced_outputs=reduced_outputs,
        ):
            return False
        return _is_rank_invariant_expr(
            isl,
            expr.body,
            axes=axes,
            dist_arrays_per_axis=dist_arrays_per_axis,
            divided_sizes_per_axis=divided_sizes_per_axis,
            div_inames=div_inames,
            size_var_to_axis=size_var_to_axis,
            reduced_outputs=reduced_outputs,
        )
    acc = _extract_array_access(expr)
    if acc is not None:
        arr_name, acc_indices = acc
        if arr_name in reduced_outputs:
            return False
        if any(arr_name in dist_arrays_per_axis[ax] for ax in axes):
            return False
        return all(
            _is_rank_invariant_expr(
                isl,
                idx_e,
                axes=axes,
                dist_arrays_per_axis=dist_arrays_per_axis,
                divided_sizes_per_axis=divided_sizes_per_axis,
                div_inames=div_inames,
                size_var_to_axis=size_var_to_axis,
                reduced_outputs=reduced_outputs,
            )
            for idx_e in acc_indices
        )
    if isinstance(expr, VAR_TYPES):
        return expr.name not in div_inames and expr.name not in size_var_to_axis
    if isinstance(expr, EXPR_NODE_TYPES):
        return all(
            _is_rank_invariant_expr(
                isl,
                arg,
                axes=axes,
                dist_arrays_per_axis=dist_arrays_per_axis,
                divided_sizes_per_axis=divided_sizes_per_axis,
                div_inames=div_inames,
                size_var_to_axis=size_var_to_axis,
                reduced_outputs=reduced_outputs,
            )
            for arg in fast_init_args(expr)
        )
    if isinstance(expr, (tuple, list)):
        return all(
            _is_rank_invariant_expr(
                isl,
                item,
                axes=axes,
                dist_arrays_per_axis=dist_arrays_per_axis,
                divided_sizes_per_axis=divided_sizes_per_axis,
                div_inames=div_inames,
                size_var_to_axis=size_var_to_axis,
                reduced_outputs=reduced_outputs,
            )
            for item in expr
        )
    return False


def _has_divided_reduction(
    isl: Any,
    expr: Any,
    *,
    axes: Sequence[int],
    divided_sizes_per_axis: Mapping[int, set[str]],
    dist_arrays_per_axis: Mapping[int, set[str]],
) -> bool:
    """Return True if ``expr`` contains any ``Reduction`` over a divided axis."""
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (int, float, bool, str)):
            continue
        if isinstance(cur, Reduction):
            red_params = set(_isl_param_names(isl, cur.domain))
            if any(red_params & divided_sizes_per_axis[ax] for ax in axes):
                return True
            if _reduction_covered_axes(
                isl, cur, axes, divided_sizes_per_axis, dist_arrays_per_axis
            ):
                return True
            stack.append(cur.body)
            if cur.clause is not None:
                stack.append(cur.clause)
            continue
        if isinstance(cur, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(cur))
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)
    return False


def _is_integer_arr_type(arr_type: Any) -> bool:
    """Return True if ``arr_type`` (or scalar sort) has an exact integer dtype."""
    if arr_type is None:
        return False
    dtype = getattr(arr_type, "dtype", arr_type)
    if dtype is None:
        return False
    if hasattr(dtype, "bound"):  # FinType
        return True
    name = getattr(dtype, "name", None)
    if isinstance(name, str):
        return name in ("Int", "Nat", "Bool") or name.startswith(
            ("Int", "UInt", "int", "uint")
        )
    kind = getattr(dtype, "kind", None)
    return kind in ("i", "u", "b")


def _expr_is_exact_integer(expr: Any, all_arrays: Mapping[str, Any]) -> bool:
    """Return True iff ``expr`` produces an exact integer (no float truncation)."""
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    if isinstance(expr, bool | int):
        return True
    if isinstance(expr, float | complex):
        return False
    if isinstance(expr, QUOTIENT_TYPES):
        return False
    if isinstance(expr, Reduction):
        return _expr_is_exact_integer(expr.body, all_arrays)
    acc = _extract_array_access(expr)
    if acc is not None:
        return _is_integer_arr_type(all_arrays.get(acc[0]))
    if isinstance(expr, VAR_TYPES):
        typ = all_arrays.get(expr.name)
        if typ is None:
            return True
        return _is_integer_arr_type(typ)
    if isinstance(expr, (ADD_TYPES, PRODUCT_TYPES)):
        return all(_expr_is_exact_integer(c, all_arrays) for c in expr.children)
    if isinstance(expr, (FLOORDIV_TYPES, REMAINDER_TYPES)):
        return _expr_is_exact_integer(
            getattr(expr, "numerator", None), all_arrays
        ) and _expr_is_exact_integer(getattr(expr, "denominator", None), all_arrays)
    if isinstance(expr, IF_TYPES):
        return _expr_is_exact_integer(
            getattr(expr, "then", None), all_arrays
        ) and _expr_is_exact_integer(getattr(expr, "else_", None), all_arrays)
    return False


def _reads_any_array(expr: Any, target_arrays: set[str]) -> str | None:
    """Return the first array name in ``target_arrays`` read anywhere in ``expr``."""
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    if not target_arrays:
        return None
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (int, float, bool, str)):
            continue
        acc = _extract_array_access(cur)
        if acc is not None:
            arr_name, acc_indices = acc
            if arr_name in target_arrays:
                return arr_name
            stack.extend(acc_indices)
            continue
        if isinstance(cur, Reduction):
            stack.append(cur.body)
            if cur.clause is not None:
                stack.append(cur.clause)
            continue
        if isinstance(cur, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(cur))
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)
    return None


def _check_reduce_op_homomorphic(
    isl: Any,
    expr: Any,
    *,
    op: str,
    remaining_axes: tuple[int, ...],
    axes: tuple[int, ...],
    dist_arrays_per_axis: Mapping[int, set[str]],
    divided_sizes_per_axis: Mapping[int, set[str]],
    div_inames: Mapping[str, int],
    size_var_to_axis: Mapping[str, int],
    reduced_outputs: set[str],
    output_is_int: bool = False,
    all_arrays: Mapping[str, Any] = (),  # type: ignore[assignment]
) -> tuple[bool, str]:
    """Verify that ``expr`` is rank-homomorphic under MPI allreduce ``op``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
    )
    from loopty.ir.term import Reduction

    arrays_map: Mapping[str, Any] = (
        all_arrays if isinstance(all_arrays, Mapping) else {}
    )

    def _is_inv(node: Any, cur_div: Mapping[str, int]) -> bool:
        return _is_rank_invariant_expr(
            isl,
            node,
            axes=axes,
            dist_arrays_per_axis=dist_arrays_per_axis,
            divided_sizes_per_axis=divided_sizes_per_axis,
            div_inames=cur_div,
            size_var_to_axis=size_var_to_axis,
            reduced_outputs=reduced_outputs,
        )

    def _rec(
        node: Any, rem_axes: tuple[int, ...], cur_div: Mapping[str, int]
    ) -> tuple[bool, str]:
        if isinstance(node, Reduction):
            if node.op != op:
                return (
                    False,
                    f"reduction operator `{node.op}` in `{_render(node)}` does not "
                    f"match distribute_mpi reduce_op={op!r} (combining partial "
                    f"`{node.op}` results with `{op}` depends on the number of ranks)",
                )
            covered = _reduction_covered_axes(
                isl, node, rem_axes, divided_sizes_per_axis, dist_arrays_per_axis
            )
            if not covered:
                return (
                    False,
                    f"reduction `{_render(node)}` does not reduce over divided "
                    f"axis {rem_axes} (each rank would evaluate the full "
                    f"reduction and combine duplicates across ranks)",
                )
            still_needed = tuple(ax for ax in rem_axes if ax not in covered)
            if still_needed:
                inner_div = {**cur_div, **{v: ax for ax, v in covered.items()}}
                return _rec(node.body, still_needed, inner_div)
            if _has_divided_reduction(
                isl,
                node.body,
                axes=axes,
                divided_sizes_per_axis=divided_sizes_per_axis,
                dist_arrays_per_axis=dist_arrays_per_axis,
            ) or (
                node.clause is not None
                and _has_divided_reduction(
                    isl,
                    node.clause,
                    axes=axes,
                    divided_sizes_per_axis=divided_sizes_per_axis,
                    dist_arrays_per_axis=dist_arrays_per_axis,
                )
            ):
                return (
                    False,
                    f"nested reduction over divided axis inside `{_render(node)}` "
                    f"is not rank-invariant for reduce_op={op!r}",
                )
            hit = _reads_any_array(node.body, reduced_outputs) or (
                _reads_any_array(node.clause, reduced_outputs)
                if node.clause is not None
                else None
            )
            if hit is not None:
                return (
                    False,
                    f"reduction `{_render(node)}` reads reduced output `{hit}` "
                    f"before the MPI allreduce({op!r}) barrier (each rank holds "
                    f"only its local partial value of `{hit}`)",
                )
            if output_is_int and not _expr_is_exact_integer(node.body, arrays_map):
                return (
                    False,
                    f"reduction `{_render(node)}` stores a non-integer value into "
                    f"an integer reduced output (per-rank truncation before "
                    f"allreduce({op!r}) depends on rank count)",
                )
            return True, ""

        if isinstance(node, IF_TYPES):
            cond = getattr(node, "condition", None)
            if not _is_inv(cond, cur_div):
                return (
                    False,
                    f"conditional `{_render(node)}` is not rank-invariant for "
                    f"reduce_op={op!r}",
                )
            ok_t, msg_t = _rec(getattr(node, "then", None), rem_axes, cur_div)
            if not ok_t:
                return False, msg_t
            return _rec(getattr(node, "else_", None), rem_axes, cur_div)

        if op == "sum":
            if isinstance(node, ADD_TYPES):
                for child in node.children:
                    ok_c, msg_c = _rec(child, rem_axes, cur_div)
                    if not ok_c:
                        return (
                            False,
                            f"additive term `{_render(child)}` in `{_render(node)}` "
                            "is not a homomorphic sum reduction across ranks "
                            f"({msg_c})",
                        )
                return True, ""

            if isinstance(node, PRODUCT_TYPES):
                inv_factors = [c for c in node.children if _is_inv(c, cur_div)]
                non_inv = [c for c in node.children if not _is_inv(c, cur_div)]
                if len(non_inv) != 1:
                    return (
                        False,
                        f"product `{_render(node)}` is not linear/homomorphic for "
                        "reduce_op='sum' (multiplying reductions or distributed "
                        "values depends on the number of ranks)",
                    )
                if output_is_int and not all(
                    _expr_is_exact_integer(c, arrays_map) for c in inv_factors
                ):
                    return (
                        False,
                        f"product `{_render(node)}` scales an integer reduced "
                        "output by a non-integer factor (per-rank truncation "
                        "before allreduce('sum') depends on rank count)",
                    )
                return _rec(non_inv[0], rem_axes, cur_div)

            if isinstance(node, (FLOORDIV_TYPES, REMAINDER_TYPES)):
                op_label = (
                    "floor division (`//`)"
                    if isinstance(node, FLOORDIV_TYPES)
                    else "remainder (`%`)"
                )
                return (
                    False,
                    f"{op_label} `{_render(node)}` is not linear/homomorphic for "
                    "reduce_op='sum' (applying integer floor division or modulo "
                    "on each rank before allreduce('sum') depends on rank count)",
                )

            if isinstance(node, QUOTIENT_TYPES):
                if output_is_int:
                    return (
                        False,
                        f"division `{_render(node)}` into an integer reduced "
                        "output truncates per-rank partial sums before "
                        "allreduce('sum') and depends on rank count",
                    )
                num = getattr(node, "numerator", None)
                den = getattr(node, "denominator", None)
                if not _is_inv(den, cur_div):
                    return (
                        False,
                        f"division `{_render(node)}` has rank-dependent "
                        "denominator and is not homomorphic for reduce_op='sum'",
                    )
                return _rec(num, rem_axes, cur_div)

        return (
            False,
            f"expression `{_render(node)}` is not a direct homomorphic `{op}` "
            f"reduction over divided axis {rem_axes} (evaluating non-homomorphic "
            f"wrappers on each rank before allreduce({op!r}) depends on rank count)",
        )

    return _rec(expr, remaining_axes, div_inames)


def check_mpi_shift_invariance(
    term: Any,
    schedule: Any,
    axes: tuple[int, ...],
    halos: tuple[tuple[int, int], ...],
    periodics: tuple[bool, ...],
    *,
    dist_in: set[str],
    written_arrays: set[str],
    distributed_outputs: set[str] | None,
    halo_offset_arg: str | None,
    reduce_op: str | None,
    reflected_names: set[str],
) -> list[ShiftInvarianceViolation]:
    """Verify that ``term`` is shift- and size-invariant along every divided axis."""
    import islpy as isl

    from loopty.ir.description import fast_init_args, variables_in
    from loopty.ir.expr import EXPR_NODE_TYPES, IF_TYPES, VAR_TYPES
    from loopty.ir.term import ArrType, Reduction
    from loopty.verify.mpi_halo import (
        _apply_assumptions,
        _is_reduced_output,
        _resolve_owned_expr,
    )

    violations: list[ShiftInvarianceViolation] = []
    if not axes:
        return violations

    params_map = dict(term.params)
    temp_map = dict(getattr(term, "temporaries", ()))
    all_arrays = {**params_map, **temp_map}
    axes_set = set(axes)
    assumptions = tuple(getattr(schedule, "_assumptions", None) or ())

    # 1. Classify distributed arrays and divided-axis extent symbols per axis.
    dist_arrays_per_axis: dict[int, set[str]] = {ax: set() for ax in axes}
    divided_sizes_per_axis: dict[int, set[str]] = {ax: set() for ax in axes}
    out_size_vars_per_axis: dict[int, set[str]] = {ax: set() for ax in axes}
    in_size_vars_per_axis: dict[int, set[str]] = {ax: set() for ax in axes}

    for ax in axes:
        for nm in dist_in:
            typ = params_map.get(nm)
            if isinstance(typ, ArrType) and ax < typ.ndim:
                dist_arrays_per_axis[ax].add(nm)
                svars = variables_in(typ.axes[ax])
                divided_sizes_per_axis[ax].update(svars)
                in_size_vars_per_axis[ax].update(svars)
        for nm in written_arrays:
            typ = params_map.get(nm)
            if (
                isinstance(typ, ArrType)
                and ax < typ.ndim
                and not _is_reduced_output(
                    nm, typ, axes, distributed_outputs, reduce_op
                )
            ):
                dist_arrays_per_axis[ax].add(nm)
                svars = variables_in(typ.axes[ax])
                divided_sizes_per_axis[ax].update(svars)
                out_size_vars_per_axis[ax].update(svars)
        # Temporaries whose axis extent uses a divided size are window-local too.
        for nm, typ in temp_map.items():
            if isinstance(typ, ArrType) and ax < typ.ndim:
                if variables_in(typ.axes[ax]) & divided_sizes_per_axis[ax]:
                    dist_arrays_per_axis[ax].add(nm)

    size_var_to_axis: dict[str, int] = {}
    for ax in axes:
        for sv in divided_sizes_per_axis[ax]:
            size_var_to_axis.setdefault(sv, ax)

    norm_reduce_op = (
        reduce_op.strip().lower() if isinstance(reduce_op, str) else reduce_op
    )
    reduced_outputs: set[str] = {
        nm
        for nm in written_arrays
        if nm in params_map
        and _is_reduced_output(
            nm, params_map.get(nm), axes, distributed_outputs, norm_reduce_op
        )
    }

    # 2. Check each statement for value uses + domain/guard/reduction shift invariance.
    partial_arrays: set[str] = set(reduced_outputs)
    for stmt in term.stmts:
        reported_non_hom = False
        out_arr = stmt.assignee.array
        out_is_int = _is_integer_arr_type(all_arrays.get(out_arr))
        if norm_reduce_op is not None and out_arr in reduced_outputs:
            ok_red, red_reason = _check_reduce_op_homomorphic(
                isl,
                stmt.expr,
                op=norm_reduce_op,
                remaining_axes=axes,
                axes=axes,
                dist_arrays_per_axis=dist_arrays_per_axis,
                divided_sizes_per_axis=divided_sizes_per_axis,
                div_inames={},
                size_var_to_axis=size_var_to_axis,
                reduced_outputs=partial_arrays,
                output_is_int=out_is_int,
                all_arrays=all_arrays,
            )
            if not ok_red:
                reported_non_hom = True
                violations.append(
                    ShiftInvarianceViolation(
                        axis=axes[0],
                        stmt_id=stmt.id,
                        kind="non_homomorphic_reduction",
                        expr_text=_render(stmt.expr),
                        witness=red_reason,
                    )
                )
        if norm_reduce_op is not None and partial_arrays and not reported_non_hom:
            read_hit = (
                _reads_any_array(stmt.expr, partial_arrays)
                or _reads_any_array(stmt.guard, partial_arrays)
                or _reads_any_array(getattr(stmt, "lets", ()), partial_arrays)
                or _reads_any_array(stmt.assignee.indices, partial_arrays)
            )
            if read_hit is not None:
                violations.append(
                    ShiftInvarianceViolation(
                        axis=axes[0],
                        stmt_id=stmt.id,
                        kind="non_homomorphic_reduction",
                        expr_text=_render(stmt.expr),
                        witness=(
                            f"statement reads reduced output `{read_hit}` before "
                            f"the MPI allreduce({norm_reduce_op!r}) barrier (each "
                            f"rank holds only its local partial value of `{read_hit}`)"
                        ),
                    )
                )
        if (
            norm_reduce_op is not None
            and out_arr in temp_map
            and not any(out_arr in dist_arrays_per_axis[ax] for ax in axes)
            and (
                _has_divided_reduction(
                    isl,
                    stmt.expr,
                    axes=axes,
                    divided_sizes_per_axis=divided_sizes_per_axis,
                    dist_arrays_per_axis=dist_arrays_per_axis,
                )
                or _reads_any_array(stmt.expr, partial_arrays) is not None
            )
        ):
            partial_arrays.add(out_arr)
        stmt_div_inames: dict[str, int] = {}
        for ax in axes:
            owned = _resolve_owned_expr(
                stmt,
                ax,
                axes,
                acc_inames=stmt.inames,
                params_map=params_map,
                all_arrays=all_arrays,
                distributed_outputs=distributed_outputs,
                reduce_op=reduce_op,
                arr_type=None,
            )
            if owned is not None:
                for v in variables_in(owned) & set(stmt.inames):
                    stmt_div_inames.setdefault(v, ax)

        # Compute effective domain (domain intersected with assumptions & affine guard).
        base_dom = _apply_assumptions(stmt.domain, schedule)
        eff_dom, guard_exact = _guard_to_isl_set(
            isl, stmt.guard, base_dom, stmt.inames, reflected_names
        )

        def _scan_expr(
            node: Any,
            div_inames: Mapping[str, int],
            cur_inames: Sequence[str],
            cur_dom: Any,
            *,
            stmt_id: str = stmt.id,
        ) -> None:
            if node is None or isinstance(node, (int, float, bool, str)):
                return
            acc = _extract_array_access(node)
            if acc is not None:
                arr_name, acc_indices = acc
                for d, idx_expr in enumerate(acc_indices):
                    if d in axes_set and arr_name in dist_arrays_per_axis[d]:
                        # Distributed-axis subscript: verified by halo check.
                        continue
                    _scan_expr(
                        idx_expr, div_inames, cur_inames, cur_dom, stmt_id=stmt_id
                    )
                return
            if isinstance(node, Reduction):
                red_inames_full = (*cur_inames, *node.inames)
                inner_div = dict(div_inames)
                red_axis_var: dict[int, str] = {}
                if reduce_op is not None:
                    for ax in axes:
                        ro = _resolve_owned_expr(
                            stmt,
                            ax,
                            axes,
                            acc_inames=red_inames_full,
                            params_map=params_map,
                            all_arrays=all_arrays,
                            distributed_outputs=distributed_outputs,
                            reduce_op=reduce_op,
                            arr_type=None,
                        )
                        if ro is not None:
                            for v in variables_in(ro) & set(node.inames):
                                inner_div[v] = ax
                                red_axis_var[ax] = v

                red_dom = _apply_assumptions(node.domain, schedule)
                if node.clause is not None:
                    red_dom, clause_exact = _guard_to_isl_set(
                        isl, node.clause, red_dom, red_inames_full, reflected_names
                    )
                    if not clause_exact:
                        _scan_expr(
                            node.clause,
                            inner_div,
                            red_inames_full,
                            red_dom,
                            stmt_id=stmt_id,
                        )

                # Check reduction domain shift-invariance along each divided axis.
                for ax_pos, ax in enumerate(axes):
                    ivar_for_ax = red_axis_var.get(ax)
                    if ivar_for_ax is None:
                        for v_nm, v_ax in div_inames.items():
                            if v_ax == ax:
                                ivar_for_ax = v_nm
                                break
                    ok, wit = _window_shift_mismatch(
                        isl,
                        red_dom,
                        i_var=ivar_for_ax,
                        size_vars=sorted(divided_sizes_per_axis[ax]),
                        halo=halos[ax_pos],
                        periodic=periodics[ax_pos],
                        halo_offset_arg=halo_offset_arg if len(axes) == 1 else None,
                        out_size_vars=out_size_vars_per_axis[ax],
                        in_size_vars=in_size_vars_per_axis[ax],
                        assumptions=assumptions,
                    )
                    if not ok:
                        violations.append(
                            ShiftInvarianceViolation(
                                axis=ax,
                                stmt_id=stmt_id,
                                kind="reduction_domain",
                                expr_text=_render(node),
                                witness=(
                                    f"reduction domain depends on global axis-{ax} "
                                    f"index/size ({wit})"
                                ),
                            )
                        )

                _scan_expr(
                    node.body, inner_div, red_inames_full, red_dom, stmt_id=stmt_id
                )
                return
            if isinstance(node, IF_TYPES):
                cond = getattr(node, "condition", None)
                then_b = getattr(node, "then", None)
                else_b = getattr(node, "else_", None)
                # If condition is purely affine, check its window-shift invariance;
                # otherwise scan it for non-subscript uses of divided index/size.
                cset, cex = _guard_to_isl_set(
                    isl, cond, cur_dom, cur_inames, reflected_names
                )
                if cex:
                    for ax_pos, ax in enumerate(axes):
                        ivar_ax = next(
                            (v for v, a in div_inames.items() if a == ax), None
                        )
                        ok, wit = _window_shift_mismatch(
                            isl,
                            cset,
                            i_var=ivar_ax,
                            size_vars=sorted(divided_sizes_per_axis[ax]),
                            halo=halos[ax_pos],
                            periodic=periodics[ax_pos],
                            halo_offset_arg=halo_offset_arg if len(axes) == 1 else None,
                            out_size_vars=out_size_vars_per_axis[ax],
                            in_size_vars=in_size_vars_per_axis[ax],
                            assumptions=assumptions,
                        )
                        if not ok:
                            violations.append(
                                ShiftInvarianceViolation(
                                    axis=ax,
                                    stmt_id=stmt_id,
                                    kind="guard_not_shift_invariant",
                                    expr_text=_render(cond),
                                    witness=(
                                        f"branch condition `{_render(cond)}` is not "
                                        f"shift-invariant along axis {ax} ({wit})"
                                    ),
                                )
                            )
                else:
                    _scan_expr(cond, div_inames, cur_inames, cur_dom, stmt_id=stmt_id)
                _scan_expr(then_b, div_inames, cur_inames, cur_dom, stmt_id=stmt_id)
                _scan_expr(else_b, div_inames, cur_inames, cur_dom, stmt_id=stmt_id)
                return
            if isinstance(node, VAR_TYPES):
                if node.name in div_inames:
                    ax = div_inames[node.name]
                    violations.append(
                        ShiftInvarianceViolation(
                            axis=ax,
                            stmt_id=stmt_id,
                            kind="index_value",
                            expr_text=_render(stmt.expr),
                            witness=(
                                f"uses divided axis-{ax} loop index `{node.name}` as a "
                                "value (each MPI rank runs with local 0-based indices, "
                                "so multi-rank results would differ from 1-rank)"
                            ),
                        )
                    )
                elif node.name in size_var_to_axis:
                    ax = size_var_to_axis[node.name]
                    violations.append(
                        ShiftInvarianceViolation(
                            axis=ax,
                            stmt_id=stmt_id,
                            kind="size_value",
                            expr_text=_render(stmt.expr),
                            witness=(
                                f"uses divided axis-{ax} extent `{node.name}` as a "
                                "value (each MPI rank sees only its local subdomain "
                                "extent, so multi-rank results differ from 1-rank)"
                            ),
                        )
                    )
                return
            if isinstance(node, EXPR_NODE_TYPES):
                for arg in fast_init_args(node):
                    _scan_expr(arg, div_inames, cur_inames, cur_dom, stmt_id=stmt_id)
            elif isinstance(node, (tuple, list)):
                for item in node:
                    _scan_expr(item, div_inames, cur_inames, cur_dom, stmt_id=stmt_id)

        # 2a. Scan RHS value expression, lets, and non-distributed assignee subscripts.
        _scan_expr(stmt.expr, stmt_div_inames, stmt.inames, eff_dom)
        for let_e in getattr(stmt, "lets", ()):
            _scan_expr(let_e, stmt_div_inames, stmt.inames, eff_dom)
        w_arr = stmt.assignee.array
        for d, idx_expr in enumerate(stmt.assignee.indices):
            if d in axes_set and w_arr in dist_arrays_per_axis[d]:
                continue
            _scan_expr(idx_expr, stmt_div_inames, stmt.inames, eff_dom)

        # 2b. If guard contained non-affine / data-dependent sub-expressions,
        # scan them for value uses of divided index/size AND check any purely
        # affine sub-predicates via ISL window-shift invariance.
        if stmt.guard is not None and not guard_exact:
            _scan_expr(stmt.guard, stmt_div_inames, stmt.inames, base_dom)
            for sub_g in _collect_pure_affine_subguards(stmt.guard, reflected_names):
                sub_set, sub_ex = _guard_to_isl_set(
                    isl, sub_g, base_dom, stmt.inames, reflected_names
                )
                if sub_ex:
                    for ax_pos, ax in enumerate(axes):
                        ivar_ax = next(
                            (v for v, a in stmt_div_inames.items() if a == ax), None
                        )
                        ok, wit = _window_shift_mismatch(
                            isl,
                            sub_set,
                            i_var=ivar_ax,
                            size_vars=sorted(divided_sizes_per_axis[ax]),
                            halo=halos[ax_pos],
                            periodic=periodics[ax_pos],
                            halo_offset_arg=halo_offset_arg if len(axes) == 1 else None,
                            out_size_vars=out_size_vars_per_axis[ax],
                            in_size_vars=in_size_vars_per_axis[ax],
                            assumptions=assumptions,
                        )
                        if not ok:
                            violations.append(
                                ShiftInvarianceViolation(
                                    axis=ax,
                                    stmt_id=stmt.id,
                                    kind="guard_not_shift_invariant",
                                    expr_text=_render(sub_g),
                                    witness=(
                                        f"guard `{_render(sub_g)}` is not "
                                        f"shift-invariant along axis {ax} "
                                        f"with halo {halos[ax_pos]} ({wit})"
                                    ),
                                )
                            )

        # 2c. Exact ISL window-shift invariance of statement's effective domain!
        for ax_pos, ax in enumerate(axes):
            ivar_ax = next((v for v, a in stmt_div_inames.items() if a == ax), None)
            ok, wit = _window_shift_mismatch(
                isl,
                eff_dom,
                i_var=ivar_ax,
                size_vars=sorted(divided_sizes_per_axis[ax]),
                halo=halos[ax_pos],
                periodic=periodics[ax_pos],
                halo_offset_arg=halo_offset_arg if len(axes) == 1 else None,
                out_size_vars=out_size_vars_per_axis[ax],
                in_size_vars=in_size_vars_per_axis[ax],
                assumptions=assumptions,
            )
            if not ok:
                guard_desc = (
                    _render(stmt.guard) if stmt.guard is not None else str(eff_dom)
                )
                violations.append(
                    ShiftInvarianceViolation(
                        axis=ax,
                        stmt_id=stmt.id,
                        kind="guard_not_shift_invariant",
                        expr_text=guard_desc,
                        witness=(
                            f"guard/domain `{guard_desc}` is not shift-invariant "
                            f"along axis {ax} with halo {halos[ax_pos]} ({wit})"
                        ),
                    )
                )

    # Deduplicate identical violations while preserving order.
    seen: set[tuple[int, str, str, str]] = set()
    unique: list[ShiftInvarianceViolation] = []
    for v in violations:
        key = (v.axis, v.stmt_id, v.kind, v.witness)
        if key not in seen:
            seen.add(key)
            unique.append(v)
    return unique
