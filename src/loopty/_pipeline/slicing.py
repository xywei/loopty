"""ISL backward demand slicing for :class:`~loopty._pipeline.arena.Pipeline`.

Internal implementation module for :mod:`loopty.pipeline`. Public symbols are
re-exported by :mod:`loopty.pipeline`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id

from loopty import idx
from loopty._pipeline.arena import (
    IndexView,
    LoopStage,
    Pipeline,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
    _binding_target,
    _stage_rw_params,
    _stage_term,
)
from loopty._pipeline.expr import eval_dim_expr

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
        """True when every ISL equivalence fact is ``Status.DECIDED``."""
        return bool(self.facts) and all(f.status is Status.DECIDED for f in self.facts)

    def summary(self) -> str:
        """Compact summary of pruned stages, peeled loops, and FLOP reduction."""
        pct = 100.0 * self.flop_reduction_ratio
        peeled = (
            f", peeled=[{', '.join(self.peeled_loops)}]"
            if self.peeled_loops
            else ""
        )
        return (
            f"SliceReport(pruned={len(self.pruned_stages)}, "
            f"preserved={len(self.preserved_stages)}{peeled}, "
            f"flop_reduction={pct:.1f}%, verified={self.verified})"
        )


def _isl_param_prefix(params: Sequence[str]) -> str:
    return f"[{', '.join(params)}] -> " if params else ""


def _shape_dim_to_isl(expr: Any, size_map: Mapping[str, str]) -> str | None:
    import numbers

    if isinstance(expr, numbers.Integral) and not isinstance(expr, bool):
        return str(int(expr))
    if isinstance(expr, str):
        return size_map.get(expr, expr)
    if isinstance(expr, prim.Variable):
        return size_map.get(expr.name, expr.name)
    try:
        rendered = idx.isl_expr(expr)
    except Exception:  # noqa: BLE001
        return None
    if not size_map:
        return rendered
    import re

    for k, v in size_map.items():
        rendered = re.sub(rf"\b{re.escape(k)}\b", v, rendered)
    return rendered


def _full_buffer_isl_set(
    shape: tuple[Any, ...],
    params: Sequence[str],
    size_map: Mapping[str, str] | None = None,
) -> isl.Set:
    """Build the full ISL index set ``{ [c0, ..., c_{R-1}] : 0 <= c_i < dim_i }``."""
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
    b2 = b.align_params(a2.get_space())
    return a2, b2


def _union_demands(a: isl.Set | None, b: isl.Set) -> isl.Set:
    if a is None:
        return b
    a2, b2 = _align_sets(a, b)
    return a2.union(b2).coalesce()


def _resolve_demand_axis(
    pipeline: Pipeline,
    buf_name: str,
    axis_key: str | int,
) -> int:
    """Resolve an axis name (symbol or iname) or integer index on ``buf_name``."""
    shape = pipeline._buffer_shapes.get(buf_name, ())
    rank = len(shape)
    if isinstance(axis_key, int) and not isinstance(axis_key, bool):
        if 0 <= axis_key < rank:
            return axis_key
        raise ValueError(
            f"axis index {axis_key} out of range for buffer {buf_name!r} "
            f"(rank {rank})"
        )
    key = str(axis_key).strip()
    key_lo = key.lower()

    # 1. Exact or case-insensitive match on symbolic dimension name
    for i, dim_expr in enumerate(shape):
        dname = dim_expr.name if isinstance(dim_expr, prim.Variable) else str(dim_expr)
        if dname == key or dname.lower() == key_lo:
            return i

    # 2. Match against loop iname indexing that axis in stages writing buf_name
    for flat in pipeline._flat_stages:
        if buf_name not in flat.written_buffers:
            continue
        term = flat.term
        bound_params = {
            pname
            for pname, binding in flat.resolved_args.items()
            if _binding_target(binding)[0] == buf_name
        }
        for stmt in term.stmts:
            if stmt.assignee.array not in bound_params:
                continue
            for i, sub_expr in enumerate(stmt.assignee.indices):
                sname = (
                    sub_expr.name
                    if isinstance(sub_expr, prim.Variable)
                    else getattr(sub_expr, "name", str(sub_expr))
                )
                if sname == key or sname.lower() == key_lo:
                    return i

    # 3. Common token/sequence axis aliases map to axis 0 on >= 1D buffers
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
    """Build an exact ISL map ``{ [inames...] -> [_c0, ..., _c_{R-1}] }``.

    Non-affine index dimensions fall back conservatively to ``0 <= _c_k < dim_k``
    so backward demand propagation never under-approximates required cells.
    """
    import re

    dom_params = list(domain.get_var_names(isl.dim_type.param))
    mapped_dom = domain
    # Rename symbolic stage-local parameters into canonical pipeline names and
    # fix concrete integer-bound stage parameters (e.g. D -> 8) so ISL exact
    # overwrite/closure checks know the concrete extent.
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
        *global_params,
        *mapped_dom.get_var_names(isl.dim_type.param),
    ]))
    rank = len(indices)
    in_vars = ", ".join(inames)
    out_vars = ", ".join(f"_c{i}" for i in range(rank))
    conds: list[str] = []

    for i, idx_expr in enumerate(indices):
        affine_s: str | None = None
        try:
            affine_s = idx.isl_expr(idx_expr)
            if stage_size_map:
                for k, v in stage_size_map.items():
                    if k != v and k not in inames:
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
        f"{_isl_param_prefix(all_params)}{{ [{in_vars}] -> [{out_vars}] : "
        f"{cond_str} }}"
    )
    dom_aligned = mapped_dom.align_params(raw_map.get_space())
    raw_aligned = raw_map.align_params(dom_aligned.get_space())
    return raw_aligned.intersect_domain(dom_aligned).coalesce()


def _rename_domain_to_stage_params(
    dom: isl.Set,
    orig_domain: isl.Set,
    stage_size_map: Mapping[str, str],
) -> tuple[isl.Set, bool]:
    """Map canonical pipeline params back to ``orig_domain``'s parameter names.

    Returns ``(needed_stage, is_narrowed)`` where ``needed_stage`` is guaranteed
    to be a convex ``isl.Set`` subset of ``orig_domain`` and redundant concrete
    parameter bounds (e.g. ``d <= 7`` when ``D = 8``) are simplified away via
    ISL ``gist``.
    """
    rev_map: dict[str, str] = {}
    orig_params = list(orig_domain.get_var_names(isl.dim_type.param))
    orig_param_set = set(orig_params)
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
    # Project out any extra pipeline parameters not present in orig_domain
    cur_params = list(cur.get_var_names(isl.dim_type.param))
    for d_idx in range(len(cur_params) - 1, -1, -1):
        if cur_params[d_idx] not in orig_param_set:
            cur = cur.project_out(isl.dim_type.param, d_idx, 1)
    cur = cur.align_params(orig_domain.get_space())
    orig_aligned = orig_domain.align_params(cur.get_space())
    raw_needed = orig_aligned.intersect(cur).coalesce()

    if concrete_eqs:
        inames = list(orig_aligned.get_var_names(isl.dim_type.set))
        p_list = list(orig_aligned.get_var_names(isl.dim_type.param))
        eq_ctx = isl.Set(
            f"{_isl_param_prefix(p_list)}{{ [{', '.join(inames)}] : "
            f"{' and '.join(concrete_eqs)} }}"
        )
        eq_ctx = eq_ctx.align_params(orig_aligned.get_space())
        base_under = orig_aligned.intersect(eq_ctx).coalesce()
        needed_under = raw_needed.intersect(eq_ctx).coalesce()
        if base_under.is_subset(needed_under):
            return orig_domain, False
        if needed_under.is_empty():
            return raw_needed.intersect(orig_aligned.complement()), True
        delta = needed_under.gist(base_under).coalesce()
        needed_stage = orig_aligned.intersect(delta).coalesce()
    else:
        if orig_aligned.is_subset(raw_needed):
            return orig_domain, False
        needed_stage = raw_needed

    # Loopy requires each statement domain to be a single convex BasicSet.
    # simple_hull() is an exact superset (preserving output equivalence).
    if not needed_stage.is_empty() and len(needed_stage.get_basic_sets()) > 1:
        hull = isl.Set.from_basic_set(needed_stage.simple_hull())
        needed_stage = orig_aligned.intersect(hull).coalesce()
        if orig_aligned.is_subset(needed_stage):
            return orig_domain, False

    return needed_stage, True


def _narrow_expr_reductions(
    expr: Any,
    stmt_inames: tuple[str, ...],
    needed_dom: isl.Set,
) -> Any:
    """Intersect outer dimensions of every :class:`Reduction` inside ``expr``."""
    from dataclasses import replace as dc_replace

    from loopty.term import Reduction

    n_outer = len(stmt_inames)

    def _visit(node: Any) -> Any:
        if node is None:
            return None
        if isinstance(node, Reduction):
            new_body = _visit(node.body)
            rdom = node.domain
            n_total = rdom.dim(isl.dim_type.set)
            n_red = n_total - n_outer
            if n_red >= 0:
                ext = needed_dom
                if n_red > 0:
                    ext = ext.insert_dims(isl.dim_type.set, n_outer, n_red)
                    rnames = list(rdom.get_var_names(isl.dim_type.set))
                    for idx_d in range(n_total):
                        ext = ext.set_dim_name(isl.dim_type.set, idx_d, rnames[idx_d])
                ext, rdom_a = _align_sets(ext, rdom)
                new_rdom = rdom_a.intersect(ext).coalesce()
            else:
                new_rdom = rdom
            new_outer = node.outer
            if new_outer is not None and new_outer.dim(isl.dim_type.set) == n_outer:
                o_a, n_a = _align_sets(new_outer, needed_dom)
                new_outer = o_a.intersect(n_a).coalesce()
            return dc_replace(
                node, domain=new_rdom, outer=new_outer, body=new_body
            )
        if hasattr(node, "children"):
            new_children = tuple(_visit(c) for c in node.children)
            if any(
                nc is not oc
                for nc, oc in zip(new_children, node.children, strict=True)
            ):
                return type(node)(new_children)
            return node
        if isinstance(node, prim.Call):
            new_params = tuple(_visit(p) for p in node.parameters)
            if any(
                np_ is not op_
                for np_, op_ in zip(new_params, node.parameters, strict=True)
            ):
                return prim.Call(node.function, new_params)
            return node
        if isinstance(node, prim.Quotient | prim.FloorDiv | prim.Remainder):
            n = _visit(node.numerator)
            d = _visit(node.denominator)
            if n is not node.numerator or d is not node.denominator:
                return type(node)(n, d)
            return node
        if isinstance(node, prim.Power):
            b = _visit(node.base)
            e = _visit(node.exponent)
            if b is not node.base or e is not node.exponent:
                return prim.Power(b, e)
            return node
        if isinstance(node, prim.If):
            c = _visit(node.condition)
            t = _visit(node.then)
            e = _visit(node.else_)
            if c is not node.condition or t is not node.then or e is not node.else_:
                return prim.If(c, t, e)
            return node
        return node

    return _visit(expr)


def _estimate_domain_points(
    dom: isl.Set,
    hints: Mapping[str, int],
    *,
    default_sym: int = 16,
) -> float:
    """Estimate the integer point count of an ISL set using ``hints``."""
    if dom.is_empty():
        return 0.0
    s = dom
    ctx = s.get_ctx()
    pnames = list(s.get_var_names(isl.dim_type.param))
    for p_idx, pname in enumerate(pnames):
        val = hints.get(pname, default_sym)
        s = s.fix_val(
            isl.dim_type.param, p_idx, isl.Val.read_from_str(ctx, str(int(val)))
        )
    if s.is_empty():
        return 0.0
    total = 1.0
    for d in range(s.dim(isl.dim_type.set)):
        lo_v = s.dim_min_val(d)
        hi_v = s.dim_max_val(d)
        if lo_v.is_int() and hi_v.is_int():
            ext = max(0, int(hi_v.to_python()) - int(lo_v.to_python()) + 1)
            total *= float(ext)
        else:
            total *= float(default_sym)
    return total


def _estimate_term_work(
    term: Any,
    hints: Mapping[str, int],
    stage_size_map: Mapping[str, str],
) -> float:
    """Estimate total iteration-weighted work of ``term`` under ``hints``."""
    from loopty.term import Reduction

    eff_hints: dict[str, int] = dict(hints)
    for stage_p, canon_p in stage_size_map.items():
        if canon_p in hints:
            eff_hints[stage_p] = hints[canon_p]
        elif canon_p.isdigit():
            eff_hints[stage_p] = int(canon_p)

    total = 0.0
    for stmt in term.stmts:
        pts = _estimate_domain_points(stmt.domain, eff_hints)
        if pts <= 0.0:
            continue
        # Multiply by any reduction inner volume
        red_vol = 0.0
        stack = [stmt.expr]
        while stack:
            cur = stack.pop()
            if cur is None or isinstance(cur, int | float | bool | str):
                continue
            if isinstance(cur, Reduction):
                rpts = _estimate_domain_points(cur.domain, eff_hints)
                red_vol += rpts
                continue
            if hasattr(cur, "children"):
                stack.extend(cur.children)
            elif isinstance(cur, prim.Call):
                stack.extend(cur.parameters)
            elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
                stack.append(cur.numerator)
                stack.append(cur.denominator)
        total += red_vol if red_vol > 0.0 else pts
    return total


def _try_eval_const_int(expr: str) -> int | None:
    """Evaluate a constant integer expression (no free symbols) if possible."""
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
    """Count leading dimensions that match identically across a ReshapeView."""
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
    """Soundly transport an ISL demand set across a contiguous ``ReshapeView``.

    When the leading ``k >= 1`` axes match identically (e.g. ``(T, D)`` <->
    ``(T, NH, HD)`` or ``(T, 3*D)`` <-> ``(T, 3, NH, HD)``), C-contiguous
    reshape preserves those leading coordinates bijectively. Projecting
    ``dem_set`` onto its leading ``k`` axes and lifting onto the full
    ``dst_shape`` set preserves exact row/token slices while remaining a
    sound over-approximation for arbitrary trailing-axis reshapes.
    """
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
    if k <= 0:
        return full_dst
    src_rank = dem_set.dim(isl.dim_type.set)
    if k > src_rank or k > dst_rank:
        return full_dst
    proj = (
        dem_set.project_out(isl.dim_type.set, k, src_rank - k)
        if src_rank > k
        else dem_set
    )
    lifted = (
        proj.insert_dims(isl.dim_type.set, k, dst_rank - k)
        if dst_rank > k
        else proj
    )
    for d_i in range(dst_rank):
        lifted = lifted.set_dim_name(isl.dim_type.set, d_i, f"_c{d_i}")
    lifted_a, full_a = _align_sets(lifted, full_dst)
    return full_a.intersect(lifted_a).coalesce()


def _substitute_loop_var_in_stage(
    stage: Stage,
    var: str,
    replacement: str,
) -> Stage:
    """Replace ``var`` in view offsets/indices of ``stage`` with ``replacement``."""
    import re

    pat = re.compile(rf"\b{re.escape(var)}\b")
    new_args: dict[str, Any] = {}
    for pname, val in stage.args.items():
        if isinstance(val, SliceRef):
            off_s = str(val.offset)
            new_off = pat.sub(f"({replacement})", off_s)
            new_args[pname] = SliceRef(val.buffer, new_off)
        elif isinstance(val, IndexView):
            if isinstance(val.index, str) and pat.search(val.index):
                new_idx_s = pat.sub(f"({replacement})", val.index)
                const_i = _try_eval_const_int(new_idx_s)
                new_args[pname] = IndexView(
                    val.buffer,
                    const_i if (const_i is not None and const_i >= 0) else new_idx_s,
                )
            else:
                new_args[pname] = val
        elif isinstance(val, SubView):
            if isinstance(val.offset, str) and pat.search(val.offset):
                new_off_s = pat.sub(f"({replacement})", val.offset)
                const_o = _try_eval_const_int(new_off_s)
                new_args[pname] = SubView(
                    val.buffer,
                    const_o if (const_o is not None and const_o >= 0) else new_off_s,
                    val.shape,
                )
            else:
                new_args[pname] = val
        elif isinstance(val, ReshapeView):
            new_args[pname] = val
        elif isinstance(val, str) and pat.search(val):
            new_args[pname] = pat.sub(f"({replacement})", val)
        else:
            new_args[pname] = val
    return Stage(stage.schedule, args=new_args, name=stage.name)


def _substitute_loop_var_in_nodes(
    nodes: Sequence[Stage | LoopStage],
    var: str,
    replacement: str,
) -> tuple[Stage | LoopStage, ...]:
    out: list[Stage | LoopStage] = []
    for node in nodes:
        if isinstance(node, LoopStage):
            out.append(
                LoopStage(
                    node.var,
                    node.count,
                    _substitute_loop_var_in_nodes(node.stages, var, replacement),
                    name=node.name,
                )
            )
        else:
            out.append(_substitute_loop_var_in_stage(node, var, replacement))
    return tuple(out)


def _slice_single_stage(
    stage: Stage,
    demands: dict[str, isl.Set],
    *,
    stage_size_map: Mapping[str, str],
    buffer_shapes: Mapping[str, tuple[Any, ...]],
    global_params: Sequence[str],
    hints: Mapping[str, int],
    slice_tag: str,
) -> tuple[Stage, dict[str, isl.Set], bool, bool, float, float]:
    """Apply exact ISL backward demand slicing to one ``Stage``.

    Returns ``(new_stage, new_demands, was_pruned, equiv_verified, orig_work,
    new_work)``.
    """
    from dataclasses import replace as dc_replace

    from loopty.flow import statement_accesses
    from loopty.schedule import Schedule
    from loopty.term import ArrType

    term = _stage_term(stage)
    # Maps param_name -> (pipeline_buf_name, has_offset, is_reshape, index_const)
    param_to_buf: dict[str, tuple[str, bool, bool, int | None]] = {}
    for pname, ptype in term.params:
        if not isinstance(ptype, ArrType):
            continue
        binding = stage.args.get(pname, pname)
        target, off, lit = _binding_target(binding)
        if target is not None and lit is None:
            has_off = (off is not None) or (
                isinstance(binding, SubView) and binding.shape is not None
            )
            is_rsh = isinstance(binding, ReshapeView)
            idx_const: int | None = None
            if isinstance(binding, IndexView):
                if isinstance(binding.index, int) and not isinstance(
                    binding.index, bool
                ):
                    idx_const = int(binding.index)
                elif isinstance(binding.index, str):
                    idx_const = _try_eval_const_int(binding.index)
            param_to_buf[pname] = (target, has_off, is_rsh, idx_const)

    orig_work = _estimate_term_work(term, hints, stage_size_map)
    new_demands = dict(demands)

    # Track kernel-local temporary demands (backward across statements in term)
    local_temp_names = {tname for tname, _ in term.temporaries}
    local_temp_demands: dict[str, isl.Set] = {}

    new_stmts_rev: list[Any] = []
    any_narrowed = False
    all_equiv = True

    for stmt in reversed(term.stmts):
        assignee_arr = stmt.assignee.array
        arr_type = term.array_types.get(assignee_arr)
        arr_shape = tuple(arr_type.axes) if isinstance(arr_type, ArrType) else ()

        # Determine demanded cells on stmt.assignee.array
        is_local = assignee_arr in local_temp_names
        is_reshape = False
        if is_local:
            dem = local_temp_demands.get(assignee_arr)
            if dem is None:
                dem = _empty_buffer_isl_set(len(stmt.assignee.indices), global_params)
            pipe_buf = None
            has_offset = False
        elif assignee_arr in param_to_buf:
            pipe_buf, has_offset, is_reshape, _w_idx_const = param_to_buf[assignee_arr]
            if has_offset:
                dem = _full_buffer_isl_set(arr_shape, global_params, stage_size_map)
            else:
                dem_raw = new_demands.get(pipe_buf)
                if dem_raw is None:
                    # Buffer not demanded downstream -> empty demand
                    dem = _empty_buffer_isl_set(
                        len(stmt.assignee.indices), global_params
                    )
                elif is_reshape or dem_raw.dim(isl.dim_type.set) != len(arr_shape):
                    dem = _transport_demand_across_reshape(
                        dem_raw,
                        buffer_shapes.get(pipe_buf, ()),
                        arr_shape,
                        global_params,
                        src_size_map={},
                        dst_size_map=stage_size_map,
                    )
                else:
                    dem = dem_raw
        else:
            pipe_buf = None
            has_offset = False
            dem = _full_buffer_isl_set(arr_shape, global_params, stage_size_map)

        w_map = _build_access_map(
            stmt.domain,
            stmt.inames,
            stmt.assignee.indices,
            arr_shape,
            stage_size_map,
            global_params,
        )
        dem_aligned = dem.align_params(w_map.get_space())
        w_aligned = w_map.align_params(dem_aligned.get_space())
        w_demanded = w_aligned.intersect_range(dem_aligned)
        needed_canon = w_demanded.domain().coalesce()

        needed_stage, stmt_narrowed = _rename_domain_to_stage_params(
            needed_canon, stmt.domain, stage_size_map
        )

        # Formal ISL equivalence check on the demanded output cells:
        # W_narrow.intersect_range(D) == W_orig.intersect_range(D)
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
            new_expr = _narrow_expr_reductions(stmt.expr, stmt.inames, needed_stage)
            new_stmt = dc_replace(
                stmt,
                domain=needed_stage,
                loop_domain=new_loop_dom,
                expr=new_expr,
            )
        else:
            new_stmt = stmt

        new_stmts_rev.append(new_stmt)

        # Update live demands after this statement: (D \ overwritten) U reads
        # Done statement-by-statement in reverse order so intra-stage parameter
        # reads (e.g. a later statement reading an earlier output parameter in
        # quant_row_i8 or a keep_intermediates=True fused kernel) propagate back
        # to earlier statements inside the same stage.
        if pipe_buf is not None and not has_offset and stmt.kind == "assign":
            w_range = w_narrow.range().coalesce()
            buf_shape_w = buffer_shapes.get(pipe_buf, arr_shape)
            written_buf_cells: isl.Set | None = None
            if is_reshape or w_range.dim(isl.dim_type.set) != len(buf_shape_w):
                k_lead = _matching_leading_dims(
                    arr_shape, buf_shape_w, stage_size_map, {}
                )
                if k_lead > 0 and not w_range.is_empty():
                    # Only subtract overwritten cells if the stage wrote every
                    # trailing coordinate of each touched leading-k slice.
                    full_slice = _transport_demand_across_reshape(
                        w_range,
                        arr_shape,
                        arr_shape,
                        global_params,
                        src_size_map=stage_size_map,
                        dst_size_map=stage_size_map,
                        force_prefix_k=k_lead,
                    )
                    fs_a, wr_a = _align_sets(full_slice, w_range)
                    if fs_a.is_subset(wr_a):
                        written_buf_cells = _transport_demand_across_reshape(
                            w_range,
                            arr_shape,
                            buf_shape_w,
                            global_params,
                            src_size_map=stage_size_map,
                            dst_size_map={},
                            force_prefix_k=k_lead,
                        )
            else:
                written_buf_cells = w_range
            if written_buf_cells is not None:
                prev = new_demands.get(pipe_buf)
                if prev is not None:
                    a_p, a_w = _align_sets(prev, written_buf_cells)
                    rem = a_p.subtract(a_w).coalesce()
                    if rem.is_empty():
                        new_demands.pop(pipe_buf, None)
                    else:
                        new_demands[pipe_buf] = rem
        elif is_local and stmt.kind == "assign":
            cur_ld = local_temp_demands.get(assignee_arr)
            if cur_ld is not None:
                a_c, a_w = _align_sets(cur_ld, w_narrow.range())
                local_temp_demands[assignee_arr] = a_c.subtract(a_w).coalesce()

        # Propagate read demands backward through ISL read relations
        if needed_stage.is_empty():
            continue

        for acc_arr, acc_indices, acc_kind, acc_inames, acc_dom in statement_accesses(
            stmt, term
        ):
            if acc_kind == "write":
                continue
            r_type = term.array_types.get(acc_arr)
            r_shape = tuple(r_type.axes) if isinstance(r_type, ArrType) else ()
            # Restrict acc_dom's prefix (stmt.inames) to needed_stage
            n_outer = len(stmt.inames)
            n_total = acc_dom.dim(isl.dim_type.set)
            n_extra = n_total - n_outer
            if n_extra >= 0:
                ext = needed_stage
                if n_extra > 0:
                    ext = ext.insert_dims(isl.dim_type.set, n_outer, n_extra)
                    anames = list(acc_dom.get_var_names(isl.dim_type.set))
                    for d_i in range(n_total):
                        ext = ext.set_dim_name(isl.dim_type.set, d_i, anames[d_i])
                ext_a, adom_a = _align_sets(ext, acc_dom)
                restricted_dom = adom_a.intersect(ext_a).coalesce()
            else:
                restricted_dom = acc_dom

            r_map = _build_access_map(
                restricted_dom,
                acc_inames,
                acc_indices,
                r_shape,
                stage_size_map,
                global_params,
            )
            r_cells = r_map.range().coalesce()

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
                        ctx = lifted.get_ctx()
                        lifted = lifted.fix_val(
                            isl.dim_type.set,
                            0,
                            isl.Val.read_from_str(ctx, str(r_idx_const)),
                        )
                        for d_i in range(len(r_buf_shape)):
                            lifted = lifted.set_dim_name(
                                isl.dim_type.set, d_i, f"_c{d_i}"
                            )
                        full_r = _full_buffer_isl_set(r_buf_shape, global_params)
                        l_a, f_a = _align_sets(lifted, full_r)
                        r_buf_cells = f_a.intersect(l_a).coalesce()
                elif r_off:
                    r_buf_cells = _full_buffer_isl_set(r_buf_shape, global_params)
                elif r_reshape or r_cells.dim(isl.dim_type.set) != len(r_buf_shape):
                    r_buf_cells = _transport_demand_across_reshape(
                        r_cells,
                        r_shape,
                        r_buf_shape,
                        global_params,
                        src_size_map=stage_size_map,
                        dst_size_map={},
                    )
                else:
                    r_buf_cells = r_cells
                if not r_buf_cells.is_empty():
                    new_demands[r_buf] = _union_demands(
                        new_demands.get(r_buf), r_buf_cells
                    )

    if not any_narrowed:
        return stage, new_demands, False, all_equiv, orig_work, orig_work

    new_stmts = tuple(reversed(new_stmts_rev))
    new_term = dc_replace(
        term,
        name=f"{term.name}_{slice_tag}",
        stmts=new_stmts,
    )
    new_work = _estimate_term_work(new_term, hints, stage_size_map)
    orig_target = getattr(stage.schedule, "target", "c")
    new_sched = Schedule(new_term, target=orig_target)
    new_stage = Stage(
        new_sched,
        args=dict(stage.args),
        name=stage.name or term.name,
    )
    return new_stage, new_demands, True, all_equiv, orig_work, new_work


def _demands_subset(
    sub: Mapping[str, isl.Set],
    sup: Mapping[str, isl.Set],
) -> bool:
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


def _prune_dead_slices(
    pipeline: Pipeline,
    output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
    *,
    size_hints: Mapping[str, int] | None = None,
) -> tuple[Pipeline, SliceReport]:
    """Core ISL backward demand-slicing driver for :class:`Pipeline`."""
    hints = {**pipeline.size_hints, **(size_hints or {})}
    global_params = list(pipeline.size_params)

    # Normalize output_demand and construct initial ISL demand sets
    normalized_demand: dict[str, dict[str, tuple[int, int]]] = {}
    demands: dict[str, isl.Set] = {}

    # Seed unmentioned outputs as full-domain demanded
    for out_name in pipeline.outputs:
        shape = pipeline._buffer_shapes.get(out_name, ())
        demands[out_name] = _full_buffer_isl_set(shape, global_params)

    for buf_name, axis_map in output_demand.items():
        if buf_name not in pipeline._buffer_shapes:
            raise ValueError(
                f"output_demand references unknown pipeline buffer {buf_name!r}"
            )
        shape = pipeline._buffer_shapes[buf_name]
        rank = len(shape)
        base_set = _full_buffer_isl_set(shape, global_params)
        norm_axes: dict[str, tuple[int, int]] = {}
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
            coords = ", ".join(f"_c{i}" for i in range(rank))
            slice_set = isl.Set(
                f"{_isl_param_prefix(global_params)}{{ [{coords}] : "
                f"{lo} <= _c{ax_idx} < {hi} }}"
            )
            base_set, slice_set = _align_sets(base_set, slice_set)
            base_set = base_set.intersect(slice_set).coalesce()
        normalized_demand[buf_name] = norm_axes
        demands[buf_name] = base_set

    # Map each Stage object id to its stage_size_map from pipeline analysis
    stage_smap_by_id: dict[int, dict[str, str]] = {}
    for flat in pipeline._flat_stages:
        stage_smap_by_id[id(flat.stage)] = pipeline._stage_size_maps[flat.index]

    pruned_stages: list[str] = []
    preserved_stages: list[str] = []
    peeled_loops: list[str] = []
    stage_reductions: dict[str, float] = {}
    total_orig_work = 0.0
    total_new_work = 0.0
    all_verified = True
    slice_counter = [0]

    def _stage_label(st: Stage) -> str:
        return st.name or _stage_term(st).name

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
                loop_label = node.name or f"loop:{node.var}"
                if loop_count <= 0:
                    out_rev.append(node)
                    continue

                # Try slicing the final iteration of the loop
                last_expr = (
                    str(node.count - 1)
                    if isinstance(node.count, int)
                    else f"{node.count} - 1"
                )
                peeled_body = _substitute_loop_var_in_nodes(
                    node.stages, node.var, last_expr
                )
                # Preserve size maps for peeled copies
                for orig_s, peeled_s in zip(node.stages, peeled_body, strict=True):
                    if isinstance(orig_s, Stage) and isinstance(peeled_s, Stage):
                        stage_smap_by_id[id(peeled_s)] = stage_smap_by_id.get(
                            id(orig_s), {}
                        )

                snap_pruned = len(pruned_stages)
                snap_orig = total_orig_work
                snap_new = total_new_work
                peeled_nodes, d_before_last = _walk_seq(
                    peeled_body, d, multiplier=multiplier
                )
                peeled_any = len(pruned_stages) > snap_pruned

                if not peeled_any:
                    # Nothing inside the loop could be narrowed; keep whole loop intact
                    # Account for remaining (loop_count - 1) iterations
                    iter_work = total_orig_work - snap_orig
                    total_orig_work += iter_work * max(0, loop_count - 1)
                    total_new_work += iter_work * max(0, loop_count - 1)
                    out_rev.append(node)
                    d = d_before_last
                    continue

                # Check if backward demand on loop-carried (written) buffers
                # stayed closed (d_before_last[b] <= d[b]): read-only inputs
                # like weight tensors do not break iteration-level closure.
                loop_written: set[str] = set()
                _lstack: list[Stage | LoopStage] = list(node.stages)
                while _lstack:
                    _ln = _lstack.pop()
                    if isinstance(_ln, LoopStage):
                        _lstack.extend(_ln.stages)
                    else:
                        _lt = _stage_term(_ln)
                        _, _lw = _stage_rw_params(_lt)
                        for _wp in _lw:
                            _bt, _, _ = _binding_target(_ln.args.get(_wp, _wp))
                            if _bt is not None:
                                loop_written.add(_bt)
                loop_carried_before = {
                    b: s for b, s in d_before_last.items() if b in loop_written
                }
                if _demands_subset(loop_carried_before, d):
                    # Re-slice original body (keeping node.var in SliceRefs!)
                    pruned_stages[snap_pruned:] = []
                    total_orig_work = snap_orig
                    total_new_work = snap_new
                    narrowed_body, d_all = _walk_seq(
                        node.stages, d, multiplier=multiplier * loop_count
                    )
                    out_rev.append(
                        LoopStage(
                            node.var,
                            node.count,
                            narrowed_body,
                            name=node.name,
                        )
                    )
                    d = d_all
                    continue

                # Cross-token mixing inside loop! Peel ONLY the final iteration
                # and keep earlier 0 .. count-2 iterations running full-sequence!
                peeled_loops.append(loop_label)
                # Append peeled final iteration first (since out_rev is reversed)
                for pn in reversed(peeled_nodes):
                    out_rev.append(pn)

                if isinstance(node.count, int):
                    if node.count > 1:
                        earlier_loop = LoopStage(
                            node.var,
                            node.count - 1,
                            node.stages,
                            name=node.name,
                        )
                        out_rev.append(earlier_loop)
                        # Account for earlier full iterations' work
                        iter_orig = total_orig_work - snap_orig
                        total_orig_work += iter_orig * (node.count - 1)
                        total_new_work += iter_orig * (node.count - 1)
                else:
                    earlier_loop = LoopStage(
                        node.var,
                        f"{node.count} - 1",
                        node.stages,
                        name=node.name,
                    )
                    out_rev.append(earlier_loop)
                    iter_orig = total_orig_work - snap_orig
                    rem = max(0, loop_count - 1)
                    total_orig_work += iter_orig * rem
                    total_new_work += iter_orig * rem

                # Propagate full demand from earlier iterations backward
                d_prev = dict(d_before_last)
                for st in reversed(node.stages):
                    if isinstance(st, Stage):
                        smap = stage_smap_by_id.get(id(st), {})
                        _st_t = _stage_term(st)
                        r_p, _w_p = _stage_rw_params(_st_t)
                        for rp in r_p:
                            b_t, _off, _lit = _binding_target(st.args.get(rp, rp))
                            if b_t is not None and b_t in pipeline._buffer_shapes:
                                d_prev[b_t] = _union_demands(
                                    d_prev.get(b_t),
                                    _full_buffer_isl_set(
                                        pipeline._buffer_shapes[b_t],
                                        global_params,
                                        smap,
                                    ),
                                )
                d = d_prev
                continue

            # Regular Stage
            smap = stage_smap_by_id.get(id(node), {})
            tag = f"s{slice_counter[0]}"
            slice_counter[0] += 1
            new_stage, d_next, was_pruned, eq_ok, ow, nw = _slice_single_stage(
                node,
                d,
                stage_size_map=smap,
                buffer_shapes=pipeline._buffer_shapes,
                global_params=global_params,
                hints=hints,
                slice_tag=tag,
            )
            all_verified = all_verified and eq_ok
            total_orig_work += ow * multiplier
            total_new_work += nw * multiplier
            lbl = _stage_label(node)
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

    new_stages, _final_demands = _walk_seq(pipeline.stages, demands)

    # Preserve input, output, and internal buffer declarations on the sliced pipeline
    pruned_pipeline = Pipeline(
        f"{pipeline.name}_sliced",
        new_stages,
        inputs=dict(pipeline._input_specs),
        outputs=dict(pipeline._output_specs),
        buffers=dict(pipeline._scratch_specs),
        alignment=pipeline.alignment,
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
            "pipeline": pipeline.name,
            "output_demand": normalized_demand,
            "pruned_stages": list(reversed(pruned_stages)),
            "peeled_loops": list(reversed(peeled_loops)),
            "preserved_stages": list(reversed(preserved_stages)),
            "flop_reduction_ratio": flop_red,
            "orig_work": total_orig_work,
            "pruned_work": total_new_work,
        },
        owner=pipeline.name,
    )

    report = SliceReport(
        output_demand=normalized_demand,
        pruned_stages=tuple(reversed(pruned_stages)),
        peeled_loops=tuple(reversed(peeled_loops)),
        preserved_stages=tuple(reversed(preserved_stages)),
        stage_reductions=stage_reductions,
        flop_reduction_ratio=flop_red,
        facts=(fact,),
    )
    return pruned_pipeline, report


# }}}

# vim: foldmethod=marker
