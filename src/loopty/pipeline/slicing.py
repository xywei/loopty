"""ISL backward demand slicing for :class:`~loopty.pipeline.arena.Pipeline`.

Internal implementation module for :mod:`loopty.pipeline`. Public symbols are
re-exported by :mod:`loopty.pipeline`.
"""

from __future__ import annotations

import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status, fact_id

from loopty.ir import idx
from loopty.ir.expr import (
    CALL_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    POWER_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.pipeline.arena import (
    IndexView,
    LoopStage,
    Pipeline,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
    _binding_target,
    _sizes_at,
    _stage_rw_params,
    _stage_term,
)
from loopty.pipeline.expr import eval_dim_expr

__all__ = ["SliceReport"]


@dataclass(frozen=True)
class SliceReport:
    """ISL backward demand-slicing report and formal equivalence certificate."""

    output_demand: dict[str, dict[str, tuple[int, int]]]
    pruned_stages: tuple[str, ...]
    peeled_loops: tuple[str, ...]
    preserved_stages: tuple[str, ...]
    stage_reductions: dict[str, float]
    flop_reduction_ratio: float
    facts: tuple[Fact, ...]

    @property
    def verified(self) -> bool:
        return bool(self.facts) and all(f.status is Status.DECIDED for f in self.facts)

    def summary(self) -> str:
        pct = 100.0 * self.flop_reduction_ratio
        peeled = (
            f", peeled=[{', '.join(self.peeled_loops)}]" if self.peeled_loops else ""
        )
        return (
            f"SliceReport(pruned={len(self.pruned_stages)}, "
            f"preserved={len(self.preserved_stages)}{peeled}, "
            f"flop_reduction={pct:.1f}%, verified={self.verified})"
        )


def _isl_param_prefix(params: Sequence[str]) -> str:
    return f"[{', '.join(params)}] -> " if params else ""


def _shape_dim_to_isl(expr: Any, size_map: Mapping[str, str]) -> str | None:
    if isinstance(expr, numbers.Integral) and not isinstance(expr, bool):
        return str(int(expr))
    if isinstance(expr, str):
        return size_map.get(expr, expr)
    if isinstance(expr, VAR_TYPES):
        return size_map.get(expr.name, expr.name)
    try:
        rendered = idx.isl_expr(expr)
    except Exception:  # noqa: BLE001
        return None
    for k, v in size_map.items():
        if k != v and k in rendered:
            rendered = re.sub(rf"\b{re.escape(k)}\b", v, rendered)
    return rendered


def _full_buffer_isl_set(
    shape: tuple[Any, ...],
    params: Sequence[str],
    size_map: Mapping[str, str] | None = None,
) -> isl.Set:
    smap = size_map or {}
    rank = len(shape)
    if rank == 0:
        return isl.Set(f"{_isl_param_prefix(params)}{{ [] }}")
    coords = [f"_c{i}" for i in range(rank)]
    conds: list[str] = []
    for i, dim_expr in enumerate(shape):
        conds.append(f"0 <= _c{i}")
        dim_s = _shape_dim_to_isl(dim_expr, smap)
        if dim_s is not None:
            conds.append(f"_c{i} < {dim_s}")
    return isl.Set(
        f"{_isl_param_prefix(params)}{{ [{', '.join(coords)}] : "
        f"{' and '.join(conds)} }}"
    )


def _empty_buffer_isl_set(rank: int, params: Sequence[str]) -> isl.Set:
    coords = ", ".join(f"_c{i}" for i in range(rank))
    return isl.Set(f"{_isl_param_prefix(params)}{{ [{coords}] : 1 = 0 }}")


def _align_sets(a: isl.Set, b: isl.Set) -> tuple[isl.Set, isl.Set]:
    a2 = a.align_params(b.get_space())
    return a2, b.align_params(a2.get_space())


def _union_demands(a: isl.Set | None, b: isl.Set) -> isl.Set:
    if a is None:
        return b
    a2, b2 = _align_sets(a, b)
    return a2.union(b2).coalesce()


def _intersect_prefix_dom(
    outer_dom: isl.Set, n_outer: int, target_dom: isl.Set
) -> isl.Set:
    n_total = target_dom.dim(isl.dim_type.set)
    n_extra = n_total - n_outer
    if n_extra < 0:
        return target_dom
    ext = outer_dom
    if n_extra > 0:
        ext = ext.insert_dims(isl.dim_type.set, n_outer, n_extra)
        tnames = list(target_dom.get_var_names(isl.dim_type.set))
        for d_i in range(n_total):
            ext = ext.set_dim_name(isl.dim_type.set, d_i, tnames[d_i])
    ext_a, tgt_a = _align_sets(ext, target_dom)
    return tgt_a.intersect(ext_a).coalesce()


def _resolve_demand_axis(
    pipeline: Pipeline, buf_name: str, axis_key: str | int
) -> int:
    shape = pipeline._buffer_shapes.get(buf_name, ())
    rank = len(shape)
    if isinstance(axis_key, int) and not isinstance(axis_key, bool):
        if 0 <= axis_key < rank:
            return axis_key
        raise ValueError(
            f"axis index {axis_key} out of range for buffer {buf_name!r} (rank {rank})"
        )
    key = str(axis_key).strip()
    key_lo = key.lower()
    for i, dim_expr in enumerate(shape):
        dname = dim_expr.name if isinstance(dim_expr, VAR_TYPES) else str(dim_expr)
        if dname == key or dname.lower() == key_lo:
            return i
    for flat in pipeline._flat_stages:
        if buf_name not in flat.written_buffers:
            continue
        bound_params = {
            pn
            for pn, binding in flat.resolved_args.items()
            if _binding_target(binding)[0] == buf_name
        }
        for stmt in flat.term.stmts:
            if stmt.assignee.array not in bound_params:
                continue
            for i, sub_expr in enumerate(stmt.assignee.indices):
                sname = (
                    sub_expr.name
                    if isinstance(sub_expr, VAR_TYPES)
                    else getattr(sub_expr, "name", str(sub_expr))
                )
                if sname == key or sname.lower() == key_lo:
                    return i
    if rank >= 1 and key_lo in ("t", "seq", "token", "row", "b", "batch"):
        return 0
    raise ValueError(
        f"cannot resolve demand axis {axis_key!r} on buffer {buf_name!r} "
        f"with shape {shape!r}"
    )


def _build_access_map(
    domain: isl.Set,
    inames: Sequence[str],
    indices: Sequence[Any],
    arr_shape: tuple[Any, ...],
    stage_size_map: Mapping[str, str],
    global_params: Sequence[str],
) -> isl.Map:
    dom_params = list(domain.get_var_names(isl.dim_type.param))
    mapped_dom = domain
    if stage_size_map:
        ctx = mapped_dom.get_ctx()
        to_fix: list[tuple[int, str]] = []
        for d_idx, pname in enumerate(dom_params):
            mapped = stage_size_map.get(pname, pname)
            if mapped != pname and mapped.isidentifier():
                if mapped not in dom_params:
                    mapped_dom = mapped_dom.set_dim_name(
                        isl.dim_type.param, d_idx, mapped
                    )
            elif mapped.isdigit():
                to_fix.append((d_idx, mapped))
        for d_idx, num_s in reversed(to_fix):
            mapped_dom = mapped_dom.fix_val(
                isl.dim_type.param, d_idx, isl.Val.read_from_str(ctx, num_s)
            ).project_out(isl.dim_type.param, d_idx, 1)

    all_params = list(dict.fromkeys([
        *global_params, *mapped_dom.get_var_names(isl.dim_type.param)
    ]))
    in_vars = ", ".join(inames)
    out_vars = ", ".join(f"_c{i}" for i in range(len(indices)))
    conds: list[str] = []
    for i, idx_expr in enumerate(indices):
        affine_s: str | None = None
        try:
            affine_s = idx.isl_expr(idx_expr)
            for k, v in stage_size_map.items():
                if k != v and k not in inames and k in affine_s:
                    affine_s = re.sub(rf"\b{re.escape(k)}\b", v, affine_s)
        except Exception:  # noqa: BLE001
            affine_s = None
        if affine_s is not None:
            conds.append(f"_c{i} = ({affine_s})")
        else:
            conds.append(f"0 <= _c{i}")
            if i < len(arr_shape):
                dim_s = _shape_dim_to_isl(arr_shape[i], stage_size_map)
                if dim_s is not None:
                    conds.append(f"_c{i} < {dim_s}")

    cond_str = " and ".join(conds) if conds else "1 = 1"
    raw_map = isl.Map(
        f"{_isl_param_prefix(all_params)}{{ [{in_vars}] -> [{out_vars}] : {cond_str} }}"
    )
    dom_aligned = mapped_dom.align_params(raw_map.get_space())
    return raw_map.align_params(dom_aligned.get_space()).intersect_domain(
        dom_aligned
    ).coalesce()


def _rename_domain_to_stage_params(
    dom: isl.Set, orig_domain: isl.Set, stage_size_map: Mapping[str, str]
) -> tuple[isl.Set, bool]:
    orig_param_set = set(orig_domain.get_var_names(isl.dim_type.param))
    rev_map: dict[str, str] = {}
    concrete_eqs: list[str] = []
    for stage_p, canon_p in stage_size_map.items():
        if stage_p not in orig_param_set:
            continue
        if canon_p != stage_p and canon_p.isidentifier():
            rev_map[canon_p] = stage_p
        elif canon_p.isdigit():
            concrete_eqs.append(f"{stage_p} = {canon_p}")

    cur = dom
    if rev_map:
        cur_params = list(cur.get_var_names(isl.dim_type.param))
        for d_idx, pname in enumerate(cur_params):
            target = rev_map.get(pname)
            if target is not None and target not in cur_params:
                cur = cur.set_dim_name(isl.dim_type.param, d_idx, target)
    cur_params = list(cur.get_var_names(isl.dim_type.param))
    for d_idx in range(len(cur_params) - 1, -1, -1):
        if cur_params[d_idx] not in orig_param_set:
            cur = cur.project_out(isl.dim_type.param, d_idx, 1)
    cur, orig_aligned = _align_sets(cur, orig_domain)
    raw_needed = orig_aligned.intersect(cur).coalesce()

    if concrete_eqs:
        inames = list(orig_aligned.get_var_names(isl.dim_type.set))
        p_list = list(orig_aligned.get_var_names(isl.dim_type.param))
        eq_ctx = isl.Set(
            f"{_isl_param_prefix(p_list)}{{ [{', '.join(inames)}] : "
            f"{' and '.join(concrete_eqs)} }}"
        ).align_params(orig_aligned.get_space())
        base_under = orig_aligned.intersect(eq_ctx).coalesce()
        needed_under = raw_needed.intersect(eq_ctx).coalesce()
        if base_under.is_subset(needed_under):
            return orig_domain, False
        if needed_under.is_empty():
            return raw_needed.intersect(orig_aligned.complement()), True
        needed_stage = orig_aligned.intersect(
            needed_under.gist(base_under).coalesce()
        ).coalesce()
    else:
        if orig_aligned.is_subset(raw_needed):
            return orig_domain, False
        needed_stage = raw_needed

    if not needed_stage.is_empty() and len(needed_stage.get_basic_sets()) > 1:
        hull = isl.Set.from_basic_set(needed_stage.simple_hull())
        needed_stage = orig_aligned.intersect(hull).coalesce()
        if orig_aligned.is_subset(needed_stage):
            return orig_domain, False
    return needed_stage, True


def _narrow_expr_reductions(
    expr: Any, stmt_inames: tuple[str, ...], needed_dom: isl.Set
) -> Any:
    from loopty.ir.term import Reduction

    n_outer = len(stmt_inames)

    def _visit(node: Any) -> Any:
        if node is None:
            return None
        if isinstance(node, Reduction):
            new_rdom = _intersect_prefix_dom(needed_dom, n_outer, node.domain)
            new_outer = node.outer
            if new_outer is not None and new_outer.dim(isl.dim_type.set) == n_outer:
                o_a, n_a = _align_sets(new_outer, needed_dom)
                new_outer = o_a.intersect(n_a).coalesce()
            return dc_replace(
                node, domain=new_rdom, outer=new_outer, body=_visit(node.body)
            )
        kids = getattr(node, "children", None)
        if isinstance(kids, tuple):
            new_c = tuple(_visit(c) for c in kids)
            return (
                type(node)(new_c)
                if any(a is not b for a, b in zip(new_c, kids, strict=True))
                else node
            )
        if isinstance(node, CALL_TYPES):
            new_p = tuple(_visit(p) for p in node.parameters)
            if any(a is not b for a, b in zip(new_p, node.parameters, strict=True)):
                from lanky.ir import Call

                return Call(node.function, new_p)
            return node
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            n, d = _visit(node.numerator), _visit(node.denominator)
            if n is not node.numerator or d is not node.denominator:
                return type(node)(n, d)
            return node
        if isinstance(node, POWER_TYPES):
            b, e = _visit(node.base), _visit(node.exponent)
            if b is not node.base or e is not node.exponent:
                from lanky.ir import Power

                return Power(b, e)
            return node
        if isinstance(node, IF_TYPES):
            c, t, e = _visit(node.condition), _visit(node.then), _visit(node.else_)
            if c is not node.condition or t is not node.then or e is not node.else_:
                from loopty.ir.expr import Select

                return Select(c, t, e)
        return node

    return _visit(expr)


def _estimate_domain_points(
    dom: isl.Set, hints: Mapping[str, int], *, default_sym: int = 16
) -> float:
    if dom.is_empty():
        return 0.0
    s, ctx = dom, dom.get_ctx()
    for p_idx, pname in enumerate(s.get_var_names(isl.dim_type.param)):
        s = s.fix_val(
            isl.dim_type.param,
            p_idx,
            isl.Val.read_from_str(ctx, str(int(hints.get(pname, default_sym)))),
        )
    if s.is_empty():
        return 0.0
    total = 1.0
    for d in range(s.dim(isl.dim_type.set)):
        lo_v, hi_v = s.dim_min_val(d), s.dim_max_val(d)
        if lo_v.is_int() and hi_v.is_int():
            total *= float(max(0, int(hi_v.to_python()) - int(lo_v.to_python()) + 1))
        else:
            total *= float(default_sym)
    return total


def _estimate_term_work(
    term: Any, hints: Mapping[str, int], stage_size_map: Mapping[str, str]
) -> float:
    from loopty.ir.term import Reduction

    eff_hints = {**hints, **_sizes_at(stage_size_map, hints)}
    total = 0.0
    for stmt in term.stmts:
        pts = _estimate_domain_points(stmt.domain, eff_hints)
        if pts <= 0.0:
            continue
        red_vol = 0.0
        stack = [stmt.expr]
        while stack:
            cur = stack.pop()
            if cur is None or isinstance(cur, int | float | bool | str):
                continue
            if isinstance(cur, Reduction):
                red_vol += _estimate_domain_points(cur.domain, eff_hints)
            elif isinstance(kids := getattr(cur, "children", None), tuple):
                stack.extend(kids)
            elif callable(kids):
                stack.extend(kids())
            elif isinstance(cur, CALL_TYPES):
                stack.extend(cur.parameters)
            elif isinstance(cur, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
                stack.extend((cur.numerator, cur.denominator))
        total += red_vol if red_vol > 0.0 else pts
    return total


def _try_eval_const_int(expr: str) -> int | None:
    try:
        return eval_dim_expr(expr, {})
    except ValueError:
        return None


def _matching_leading_dims(
    src_shape: tuple[Any, ...],
    dst_shape: tuple[Any, ...],
    src_size_map: Mapping[str, str],
    dst_size_map: Mapping[str, str],
) -> int:
    k = 0
    for s_ax, d_ax in zip(src_shape, dst_shape, strict=False):
        s_s = _shape_dim_to_isl(s_ax, src_size_map)
        d_s = _shape_dim_to_isl(d_ax, dst_size_map)
        if s_s is not None and d_s is not None and s_s == d_s:
            k += 1
        else:
            break
    return k


def _transport_demand_across_reshape(
    dem_set: isl.Set,
    src_shape: tuple[Any, ...],
    dst_shape: tuple[Any, ...],
    global_params: Sequence[str],
    *,
    src_size_map: Mapping[str, str] = (),  # type: ignore[assignment]
    dst_size_map: Mapping[str, str] = (),  # type: ignore[assignment]
    force_prefix_k: int | None = None,
) -> isl.Set:
    dst_rank = len(dst_shape)
    if dem_set.is_empty():
        return _empty_buffer_isl_set(dst_rank, global_params)
    s_map = dict(src_size_map) if src_size_map else {}
    d_map = dict(dst_size_map) if dst_size_map else {}
    k = (
        force_prefix_k
        if force_prefix_k is not None
        else _matching_leading_dims(src_shape, dst_shape, s_map, d_map)
    )
    full_dst = _full_buffer_isl_set(dst_shape, global_params, d_map)
    src_rank = dem_set.dim(isl.dim_type.set)
    if k <= 0 or k > src_rank or k > dst_rank:
        return full_dst
    proj = (
        dem_set.project_out(isl.dim_type.set, k, src_rank - k)
        if src_rank > k
        else dem_set
    )
    lifted = (
        proj.insert_dims(isl.dim_type.set, k, dst_rank - k) if dst_rank > k else proj
    )
    for d_i in range(dst_rank):
        lifted = lifted.set_dim_name(isl.dim_type.set, d_i, f"_c{d_i}")
    lifted_a, full_a = _align_sets(lifted, full_dst)
    return full_a.intersect(lifted_a).coalesce()


def _substitute_loop_var_in_stage(stage: Stage, var: str, replacement: str) -> Stage:
    pat = re.compile(rf"\b{re.escape(var)}\b")

    def _sub_expr(text: str) -> int | str:
        new_s = pat.sub(f"({replacement})", text)
        const_v = _try_eval_const_int(new_s)
        return const_v if (const_v is not None and const_v >= 0) else new_s

    new_args: dict[str, Any] = {}
    for pname, val in stage.args.items():
        if isinstance(val, SliceRef):
            new_off = pat.sub(f"({replacement})", str(val.offset))
            new_args[pname] = SliceRef(val.buffer, new_off)
        elif (
            isinstance(val, IndexView)
            and isinstance(val.index, str)
            and pat.search(val.index)
        ):
            new_args[pname] = IndexView(val.buffer, _sub_expr(val.index))
        elif (
            isinstance(val, SubView)
            and isinstance(val.offset, str)
            and pat.search(val.offset)
        ):
            new_args[pname] = SubView(val.buffer, _sub_expr(val.offset), val.shape)
        elif isinstance(val, str) and pat.search(val):
            new_args[pname] = _sub_expr(val)
        else:
            new_args[pname] = val
    return Stage(stage.schedule, args=new_args, name=stage.name)


def _substitute_loop_var_in_nodes(
    nodes: Sequence[Stage | LoopStage], var: str, replacement: str
) -> tuple[Stage | LoopStage, ...]:
    return tuple(
        LoopStage(
            n.var, n.count, _substitute_loop_var_in_nodes(n.stages, var, replacement),
            name=n.name,
        )
        if isinstance(n, LoopStage)
        else _substitute_loop_var_in_stage(n, var, replacement)
        for n in nodes
    )


def _reads_a_dropped_value(term: Any, narrowed: Sequence[Any]) -> bool:
    """Whether an instance that is left reads what one that is gone had stored.

    The statements are cut back from the last to the first, which does not see
    a value that a loop carries from a later statement to an earlier one, or
    from one instance of a statement to the next.
    """
    from loopty.ir.flow import holds_over, statement_accesses
    from loopty.schedule.nest import settled_nest_of

    nest = settled_nest_of(term)
    left = {stmt.id: stmt.domain for stmt in narrowed}
    runs = None
    for stmt in term.stmts:
        here = nest.embed(stmt.id).intersect_domain(left[stmt.id]).range()
        runs = here if runs is None else runs.union(here)
    # Of a store that may not happen, the one before it may be the one read.
    unsure = {
        stmt.assignee.array
        for stmt in term.stmts
        if not holds_over(stmt.guard, stmt.inames, stmt.domain)
    }
    reads = [dep.relation.reverse() for dep in nest.deps
             if dep.kind == "raw" and dep.array in unsure]
    for stmt in term.stmts:
        for access in statement_accesses(stmt, term):
            if access[2] != "write" and access[0] not in unsure:
                flow = nest.flow(stmt, access)
                if flow is not None:
                    reads.append(flow)
    return any(
        not flow.intersect_domain(runs).range().is_subset(runs) for flow in reads
    )


def _slice_single_stage(
    stage: Stage,
    demands: dict[str, isl.Set],
    *,
    stage_size_map: Mapping[str, str],
    buffer_shapes: Mapping[str, tuple[Any, ...]],
    global_params: Sequence[str],
    hints: Mapping[str, int],
    slice_tag: str,
    whole: bool = False,
) -> tuple[Stage, dict[str, isl.Set], bool, bool, float, float]:
    """``stage`` with the instances the demands need, or all of them (``whole``)."""
    from loopty.ir.flow import holds_over, statement_accesses
    from loopty.ir.term import ArrType
    from loopty.schedule import Schedule

    term = _stage_term(stage)
    param_to_buf: dict[str, tuple[str, bool, bool, int | None]] = {}
    for pname, ptype in term.params:
        if not isinstance(ptype, ArrType):
            continue
        binding = stage.args.get(pname, pname)
        target, off, lit = _binding_target(binding)
        if target is None or lit is not None:
            continue
        has_off = (off is not None) or (
            isinstance(binding, SubView) and binding.shape is not None
        )
        idx_const: int | None = None
        if isinstance(binding, IndexView):
            if isinstance(binding.index, int) and not isinstance(binding.index, bool):
                idx_const = int(binding.index)
            elif isinstance(binding.index, str):
                idx_const = _try_eval_const_int(binding.index)
        param_to_buf[pname] = (
            target, has_off, isinstance(binding, ReshapeView), idx_const
        )

    orig_work = _estimate_term_work(term, hints, stage_size_map)
    new_demands = dict(demands)
    local_temp_names = {tname for tname, _ in term.temporaries}
    local_temp_demands: dict[str, isl.Set] = {}
    new_stmts_rev: list[Any] = []
    any_narrowed, all_equiv = False, True

    for stmt in reversed(term.stmts):
        assignee_arr = stmt.assignee.array
        arr_type = term.array_types.get(assignee_arr)
        arr_shape = tuple(arr_type.axes) if isinstance(arr_type, ArrType) else ()
        is_local = assignee_arr in local_temp_names
        is_reshape = False
        pipe_buf: str | None = None
        has_offset = False

        if is_local:
            dem = local_temp_demands.get(assignee_arr) or _empty_buffer_isl_set(
                len(stmt.assignee.indices), global_params
            )
        elif assignee_arr in param_to_buf:
            pipe_buf, has_offset, is_reshape, _ = param_to_buf[assignee_arr]
            if has_offset:
                dem = _full_buffer_isl_set(arr_shape, global_params, stage_size_map)
            else:
                dem_raw = new_demands.get(pipe_buf)
                if dem_raw is None:
                    dem = _empty_buffer_isl_set(
                        len(stmt.assignee.indices), global_params
                    )
                elif is_reshape or dem_raw.dim(isl.dim_type.set) != len(arr_shape):
                    dem = _transport_demand_across_reshape(
                        dem_raw, buffer_shapes.get(pipe_buf, ()), arr_shape,
                        global_params, src_size_map={}, dst_size_map=stage_size_map,
                    )
                else:
                    dem = dem_raw
        else:
            dem = _full_buffer_isl_set(arr_shape, global_params, stage_size_map)

        w_map = _build_access_map(
            stmt.domain, stmt.inames, stmt.assignee.indices,
            arr_shape, stage_size_map, global_params,
        )
        dem_aligned = dem.align_params(w_map.get_space())
        w_aligned = w_map.align_params(dem_aligned.get_space())
        w_demanded = w_aligned.intersect_range(dem_aligned)
        needed_canon = (w_aligned if whole else w_demanded).domain().coalesce()
        needed_stage, stmt_narrowed = _rename_domain_to_stage_params(
            needed_canon, stmt.domain, stage_size_map
        )
        w_narrow = w_aligned.intersect_domain(
            needed_canon.align_params(w_aligned.get_space())
        )
        if not w_narrow.intersect_range(dem_aligned).is_equal(w_demanded):
            all_equiv = False

        if stmt_narrowed:
            any_narrowed = True
            new_loop_dom = None
            if stmt.loop_domain is not None:
                a_ld, a_ns = _align_sets(stmt.loop_domain, needed_stage)
                new_loop_dom = a_ld.intersect(a_ns).coalesce()
            new_stmt = dc_replace(
                stmt, domain=needed_stage, loop_domain=new_loop_dom,
                expr=_narrow_expr_reductions(stmt.expr, stmt.inames, needed_stage),
            )
        else:
            new_stmt = stmt
        new_stmts_rev.append(new_stmt)

        stores = stmt.kind == "assign" and holds_over(
            stmt.guard, stmt.inames, stmt.domain
        )
        if pipe_buf is not None and not has_offset and stores:
            w_range = w_narrow.range().coalesce()
            buf_shape_w = buffer_shapes.get(pipe_buf, arr_shape)
            written_buf_cells: isl.Set | None = None
            if is_reshape or w_range.dim(isl.dim_type.set) != len(buf_shape_w):
                k_lead = _matching_leading_dims(
                    arr_shape, buf_shape_w, stage_size_map, {}
                )
                if k_lead > 0 and not w_range.is_empty():
                    full_slice = _transport_demand_across_reshape(
                        w_range, arr_shape, arr_shape, global_params,
                        src_size_map=stage_size_map, dst_size_map=stage_size_map,
                        force_prefix_k=k_lead,
                    )
                    fs_a, wr_a = _align_sets(full_slice, w_range)
                    if fs_a.is_subset(wr_a):
                        written_buf_cells = _transport_demand_across_reshape(
                            w_range, arr_shape, buf_shape_w, global_params,
                            src_size_map=stage_size_map, dst_size_map={},
                            force_prefix_k=k_lead,
                        )
            else:
                written_buf_cells = w_range
            if written_buf_cells is not None and not set(
                written_buf_cells.get_var_names(isl.dim_type.param)
            ) <= set(global_params):
                written_buf_cells = None
            if written_buf_cells is not None and pipe_buf in new_demands:
                a_p, a_w = _align_sets(new_demands[pipe_buf], written_buf_cells)
                rem = a_p.subtract(a_w).coalesce()
                if rem.is_empty():
                    new_demands.pop(pipe_buf, None)
                else:
                    new_demands[pipe_buf] = rem
        elif is_local and stores and assignee_arr in local_temp_demands:
            a_c, a_w = _align_sets(local_temp_demands[assignee_arr], w_narrow.range())
            local_temp_demands[assignee_arr] = a_c.subtract(a_w).coalesce()

        if needed_stage.is_empty():
            continue
        for acc_arr, acc_indices, acc_kind, acc_inames, acc_dom in statement_accesses(
            stmt, term
        ):
            if acc_kind == "write":
                continue
            r_type = term.array_types.get(acc_arr)
            r_shape = tuple(r_type.axes) if isinstance(r_type, ArrType) else ()
            restricted_dom = _intersect_prefix_dom(
                needed_stage, len(stmt.inames), acc_dom
            )
            r_cells = _build_access_map(
                restricted_dom, acc_inames, acc_indices, r_shape,
                stage_size_map, global_params,
            ).range().coalesce()

            if acc_arr in local_temp_names:
                local_temp_demands[acc_arr] = _union_demands(
                    local_temp_demands.get(acc_arr), r_cells
                )
            elif acc_arr in param_to_buf:
                r_buf, r_off, r_reshape, r_idx_const = param_to_buf[acc_arr]
                r_buf_shape = buffer_shapes.get(r_buf, r_shape)
                if (
                    r_idx_const is not None
                    and r_cells.dim(isl.dim_type.set) + 1 == len(r_buf_shape)
                ):
                    if r_cells.is_empty():
                        r_buf_cells = _empty_buffer_isl_set(
                            len(r_buf_shape), global_params
                        )
                    else:
                        lifted = r_cells.insert_dims(isl.dim_type.set, 0, 1)
                        lifted = lifted.fix_val(
                            isl.dim_type.set, 0,
                            isl.Val.read_from_str(lifted.get_ctx(), str(r_idx_const)),
                        )
                        for d_i in range(len(r_buf_shape)):
                            lifted = lifted.set_dim_name(
                                isl.dim_type.set, d_i, f"_c{d_i}"
                            )
                        l_a, f_a = _align_sets(
                            lifted, _full_buffer_isl_set(r_buf_shape, global_params)
                        )
                        r_buf_cells = f_a.intersect(l_a).coalesce()
                elif r_off:
                    r_buf_cells = _full_buffer_isl_set(r_buf_shape, global_params)
                elif r_reshape or r_cells.dim(isl.dim_type.set) != len(r_buf_shape):
                    r_buf_cells = _transport_demand_across_reshape(
                        r_cells, r_shape, r_buf_shape, global_params,
                        src_size_map=stage_size_map, dst_size_map={},
                    )
                else:
                    r_buf_cells = r_cells
                r_buf_cells = _stated_over(r_buf_cells, global_params)
                if not r_buf_cells.is_empty():
                    new_demands[r_buf] = _union_demands(
                        new_demands.get(r_buf), r_buf_cells
                    )

    if not any_narrowed:
        return stage, new_demands, False, all_equiv, orig_work, orig_work
    if _reads_a_dropped_value(term, new_stmts_rev):
        return _slice_single_stage(
            stage, demands, stage_size_map=stage_size_map,
            buffer_shapes=buffer_shapes, global_params=global_params, hints=hints,
            slice_tag=slice_tag, whole=True,
        )
    new_term = dc_replace(
        term, name=f"{term.name}_{slice_tag}", stmts=tuple(reversed(new_stmts_rev))
    )
    new_work = _estimate_term_work(new_term, hints, stage_size_map)
    new_stage = Stage(
        Schedule(new_term, target=getattr(stage.schedule, "target", "c")),
        args=dict(stage.args), name=stage.name or term.name,
    )
    return new_stage, new_demands, True, all_equiv, orig_work, new_work


def _demands_subset(sub: Mapping[str, isl.Set], sup: Mapping[str, isl.Set]) -> bool:
    for buf, s_set in sub.items():
        if s_set.is_empty():
            continue
        p_set = sup.get(buf)
        if p_set is None:
            return False
        a_s, a_p = _align_sets(s_set, p_set)
        if not a_s.is_subset(a_p):
            return False
    return True


def _written_buffers(nodes: Sequence[Stage | LoopStage]) -> set[str]:
    out: set[str] = set()
    for node in nodes:
        if isinstance(node, LoopStage):
            out |= _written_buffers(node.stages)
            continue
        for pname in _stage_rw_params(_stage_term(node))[1]:
            target, _, _ = _binding_target(node.args.get(pname, pname))
            if target is not None:
                out.add(target)
    return out


def _stated_over(cells: isl.Set, params: Sequence[str]) -> isl.Set:
    """``cells`` for any value of its parameters outside ``params``.

    A stage's own scalars are such parameters. Another stage may have a scalar of
    the same name and another value.
    """
    for name in cells.get_var_names(isl.dim_type.param):
        if name not in params:
            at = cells.find_dim_by_name(isl.dim_type.param, name)
            cells = cells.project_out(isl.dim_type.param, at, 1)
    return cells.coalesce()


def _prune_dead_slices(
    pipeline: Pipeline,
    output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
    *,
    size_hints: Mapping[str, int] | None = None,
) -> tuple[Pipeline, SliceReport]:
    """Core ISL backward demand-slicing driver for :class:`Pipeline`."""
    hints = {**pipeline.size_hints, **(size_hints or {})}
    global_params = list(pipeline.size_params)
    normalized_demand: dict[str, dict[str, tuple[int, int]]] = {}
    demands: dict[str, isl.Set] = {
        out_name: _full_buffer_isl_set(
            pipeline._buffer_shapes.get(out_name, ()), global_params
        )
        for out_name in pipeline.outputs
    }

    for buf_name, axis_map in output_demand.items():
        if buf_name not in pipeline._buffer_shapes:
            raise ValueError(
                f"output_demand references unknown pipeline buffer {buf_name!r}"
            )
        shape = pipeline._buffer_shapes[buf_name]
        base_set = _full_buffer_isl_set(shape, global_params)
        norm_axes: dict[str, tuple[int, int]] = {}
        coords = ", ".join(f"_c{i}" for i in range(len(shape)))
        for ax_key, spec_val in axis_map.items():
            ax_idx = _resolve_demand_axis(pipeline, buf_name, ax_key)
            if isinstance(spec_val, int) and not isinstance(spec_val, bool):
                lo, hi = int(spec_val), int(spec_val) + 1
            elif (
                isinstance(spec_val, tuple | list)
                and len(spec_val) == 2
                and all(
                    isinstance(v, int) and not isinstance(v, bool) for v in spec_val
                )
            ):
                lo, hi = int(spec_val[0]), int(spec_val[1])
            else:
                raise ValueError(
                    f"invalid slice spec {spec_val!r} for {buf_name}[{ax_key!r}]; "
                    "expected int or (lo, hi)"
                )
            if lo < 0 or hi <= lo:
                raise ValueError(
                    f"invalid slice bounds ({lo}, {hi}) for {buf_name}[{ax_key!r}]"
                )
            norm_axes[str(ax_key)] = (lo, hi)
            slice_set = isl.Set(
                f"{_isl_param_prefix(global_params)}{{ [{coords}] : "
                f"{lo} <= _c{ax_idx} < {hi} }}"
            )
            base_set, slice_set = _align_sets(base_set, slice_set)
            base_set = base_set.intersect(slice_set).coalesce()
        normalized_demand[buf_name] = norm_axes
        demands[buf_name] = base_set

    stage_smap_by_id = {
        id(flat.stage): pipeline._stage_size_maps[flat.index]
        for flat in pipeline._flat_stages
    }

    def _same_sizes(
        nodes: Sequence[Stage | LoopStage], copies: Sequence[Stage | LoopStage]
    ) -> None:
        for one, other in zip(nodes, copies, strict=True):
            if isinstance(one, LoopStage) and isinstance(other, LoopStage):
                _same_sizes(one.stages, other.stages)
            else:
                stage_smap_by_id[id(other)] = stage_smap_by_id.get(id(one), {})

    pruned_stages: list[str] = []
    preserved_stages: list[str] = []
    peeled_loops: list[str] = []
    stage_reductions: dict[str, float] = {}
    total_orig_work = total_new_work = 0.0
    all_verified = True
    slice_counter = [0]

    def _round_needs(
        nodes: Sequence[Stage | LoopStage], after: dict[str, isl.Set]
    ) -> dict[str, isl.Set]:
        """What ``nodes`` need for ``after``, at any value of the loop variables."""
        for node in reversed(nodes):
            if isinstance(node, LoopStage):
                after = _loop_needs(node.stages, node.count, after)
                continue
            _, after, *_ = _slice_single_stage(
                node, after, stage_size_map=stage_smap_by_id.get(id(node), {}),
                buffer_shapes=pipeline._buffer_shapes, global_params=global_params,
                hints=hints, slice_tag="needs",
            )
        return after

    def _joined(
        one: Mapping[str, isl.Set], other: Mapping[str, isl.Set]
    ) -> dict[str, isl.Set]:
        out = dict(one)
        for name, cells in other.items():
            out[name] = _union_demands(out.get(name), cells)
        return out

    def _loop_needs(
        nodes: Sequence[Stage | LoopStage],
        count: int | str,
        after: dict[str, isl.Set],
    ) -> dict[str, isl.Set]:
        """What ``count`` rounds of ``nodes`` need for ``after``.

        A round has to leave what the rounds after it need, so this is a set that
        one more round does not make larger.
        """
        if isinstance(count, int) and count <= 0:
            return after
        needed = after
        for attempt in range(6):
            before = _round_needs(nodes, needed)
            if _demands_subset(before, needed):
                break
            needed = _joined(needed, before)
            if attempt == 4:
                needed = {
                    name: _full_buffer_isl_set(
                        pipeline._buffer_shapes[name], global_params
                    )
                    for name in needed
                }
        else:
            before = _round_needs(nodes, needed)
        # a count that is not a number may be zero
        return before if isinstance(count, int) else _joined(before, after)

    def _walk_seq(
        nodes: Sequence[Stage | LoopStage],
        cur_demands: dict[str, isl.Set],
        *,
        multiplier: float = 1.0,
    ) -> tuple[list[Stage | LoopStage], dict[str, isl.Set]]:
        nonlocal total_orig_work, total_new_work, all_verified
        out_rev: list[Stage | LoopStage] = []
        d = dict(cur_demands)

        for node in reversed(nodes):
            if isinstance(node, LoopStage):
                loop_count = (
                    int(node.count)
                    if isinstance(node.count, int)
                    else int(hints.get(str(node.count), 4))
                )
                if isinstance(node.count, int) and loop_count <= 0:
                    out_rev.append(node)
                    continue
                last_expr = (
                    str(node.count - 1)
                    if isinstance(node.count, int)
                    else f"{node.count} - 1"
                )
                peeled_body = _substitute_loop_var_in_nodes(
                    node.stages, node.var, last_expr
                )
                _same_sizes(node.stages, peeled_body)
                snap_pruned, snap_orig, snap_new = (
                    len(pruned_stages), total_orig_work, total_new_work
                )
                peeled_nodes, d_before_last = _walk_seq(
                    peeled_body, d, multiplier=multiplier
                )
                if len(pruned_stages) == snap_pruned:
                    iter_work = total_orig_work - snap_orig
                    rem = max(0, loop_count - 1)
                    total_orig_work += iter_work * rem
                    total_new_work += iter_work * rem
                    out_rev.append(node)
                    d = _loop_needs(node.stages, node.count, d)
                    continue

                loop_written = _written_buffers(node.stages)
                d_round = _round_needs(node.stages, d)
                if _demands_subset(
                    {b: s for b, s in d_round.items() if b in loop_written}, d
                ):
                    pruned_stages[snap_pruned:] = []
                    total_orig_work, total_new_work = snap_orig, snap_new
                    narrowed_body, d_all = _walk_seq(
                        node.stages, d, multiplier=multiplier * loop_count
                    )
                    out_rev.append(
                        LoopStage(node.var, node.count, narrowed_body, name=node.name)
                    )
                    d = d_all if isinstance(node.count, int) else _joined(d_all, d)
                    continue

                peeled_loops.append(node.name or f"loop:{node.var}")
                if isinstance(node.count, int):
                    out_rev.extend(reversed(peeled_nodes))
                else:
                    # The last round exists only if there is a round at all.
                    out_rev.append(
                        LoopStage(
                            f"{node.var}_last", f"({node.count} > 0)", peeled_nodes,
                            name=node.name,
                        )
                    )
                    d_before_last = _joined(d_before_last, d)
                iter_orig = total_orig_work - snap_orig
                if isinstance(node.count, int):
                    if node.count > 1:
                        out_rev.append(
                            LoopStage(
                                node.var, node.count - 1, node.stages, name=node.name
                            )
                        )
                        total_orig_work += iter_orig * (node.count - 1)
                        total_new_work += iter_orig * (node.count - 1)
                else:
                    out_rev.append(
                        LoopStage(
                            node.var, f"{node.count} - 1", node.stages, name=node.name
                        )
                    )
                    rem = max(0, loop_count - 1)
                    total_orig_work += iter_orig * rem
                    total_new_work += iter_orig * rem

                before_last = (
                    node.count - 1
                    if isinstance(node.count, int)
                    else f"{node.count} - 1"
                )
                d = _loop_needs(node.stages, before_last, d_before_last)
                continue

            tag = f"s{slice_counter[0]}"
            slice_counter[0] += 1
            new_stage, d_next, was_pruned, eq_ok, ow, nw = _slice_single_stage(
                node, d, stage_size_map=stage_smap_by_id.get(id(node), {}),
                buffer_shapes=pipeline._buffer_shapes, global_params=global_params,
                hints=hints, slice_tag=tag,
            )
            all_verified = all_verified and eq_ok
            total_orig_work += ow * multiplier
            total_new_work += nw * multiplier
            lbl = node.name or _stage_term(node).name
            if was_pruned:
                pruned_stages.append(lbl)
                stage_reductions[lbl] = (1.0 - nw / ow) if ow > 0.0 else 0.0
            else:
                preserved_stages.append(lbl)
                stage_reductions.setdefault(lbl, 0.0)
            out_rev.append(new_stage)
            d = d_next

        out_rev.reverse()
        return out_rev, d

    new_stages, _ = _walk_seq(pipeline.stages, demands)
    pruned_pipeline = Pipeline(
        f"{pipeline.name}_sliced", new_stages,
        inputs=dict(pipeline._input_specs), outputs=dict(pipeline._output_specs),
        buffers=dict(pipeline._scratch_specs), alignment=pipeline.alignment,
        size_hints=dict(hints),
    )
    flop_red = (
        max(0.0, min(1.0, 1.0 - total_new_work / total_orig_work))
        if total_orig_work > 0.0
        else 0.0
    )
    demand_desc = ", ".join(
        f"{buf}[{', '.join(f'{ax}={lo}:{hi}' for ax, (lo, hi) in axes.items())}]"
        for buf, axes in normalized_demand.items()
    )
    pruned_t = tuple(reversed(pruned_stages))
    peeled_t = tuple(reversed(peeled_loops))
    preserved_t = tuple(reversed(preserved_stages))
    fact = Fact(
        id=fact_id("demand-slice", pipeline.name, detail=demand_desc or "full"),
        kind="demand-slice",
        statement=(
            f"pipeline {pipeline.name!r} backward demand slice on {demand_desc} "
            f"preserves exact output equivalence on every demanded cell "
            f"(pruned {len(pruned_stages)} stage(s), "
            f"FLOP reduction {100.0 * flop_red:.1f}%)"
        ),
        term=None,
        status=Status.DECIDED if all_verified else Status.REFUTED,
        decided_by="isl",
        provenance={
            "pipeline": pipeline.name, "output_demand": normalized_demand,
            "pruned_stages": list(pruned_t), "peeled_loops": list(peeled_t),
            "preserved_stages": list(preserved_t), "flop_reduction_ratio": flop_red,
            "orig_work": total_orig_work, "pruned_work": total_new_work,
        },
        owner=pipeline.name,
    )
    return pruned_pipeline, SliceReport(
        output_demand=normalized_demand, pruned_stages=pruned_t,
        peeled_loops=peeled_t, preserved_stages=preserved_t,
        stage_reductions=stage_reductions, flop_reduction_ratio=flop_red,
        facts=(fact,),
    )
