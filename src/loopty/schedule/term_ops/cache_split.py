"""Post-split cache staging implementation for Schedule."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.handles import (
    Array,
    Kept,
    Loop,
)
from loopty.schedule.buildable import (
    _GPU_TARGETS,
    _sum_priorities,
)
from loopty.schedule.dependences import (
    _Dep,
)
from loopty.schedule.helpers import (
    _called_at,
)
from loopty.schedule.records import (
    Step,
    Window,
    _names_index,
    _transformed,
    _with_priority,
)
from loopty.schedule.space import (
    _codegen_nests,
    _Layout,
)
from loopty.schedule.transforms import (
    _prepare_opencl_local,
    _stepped,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.schedule import Schedule, rewrites
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    rewrites: Any = _lazy_module("loopty.schedule.rewrites", globals(), "rewrites")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


@declining_methods
class _ScheduleCacheSplitMixin:
    def _cache_post_split(
        self,
        handle: Any,
        input_name: str,
        reader_stmt: Any,
        memory: str,
        at_tuple: tuple[Any, ...],
        at_inames: tuple[str, ...],
        *,
        axes: Any,
        cache_name: str,
        placement: Any,
        pad: int | Sequence[int],
        text: str,
    ) -> Schedule:
        """Stage a read-only input tile into local/private memory after split/fuse."""
        from loopy.symbolic import SubstitutionMapper, get_dependencies
        from pymbolic.mapper.substitutor import make_subst_func

        from loopty.ir.term import Access, Binder, Callsite, Stmt
        from loopty.schedule.storage import UnsupportedStoragePlan
        from loopty.verify.isl_bridge import (
            as_isl_set,
            pw_aff_to_expr,
            static_max_of_pw_aff,
        )
        from loopty.verify.window import normalize_pad, placement_of

        if self._kernel is None:
            self._ensure_loopy()
        if self._kernel is None:
            raise UnsupportedStoragePlan(
                f"{text}: caching a read-only input requires a lowered kernel"
            )
        entry = self._kernel.default_entrypoint
        reader_insn_id = self._lowering.insn_ids.get(reader_stmt.id)
        if reader_insn_id is None or reader_insn_id not in entry.id_to_insn:
            raise ValueError(
                f"{text}: consumer statement {reader_stmt.id} is not in the kernel"
            )
        reader_insn = entry.id_to_insn[reader_insn_id]

        # Scope loops: enclosing loops of reader_stmt up to and including at_inames.
        stmt_coords = self._layout.coords[reader_stmt.id]
        ordered = [n for n in self._order if n in set(stmt_coords)]
        for n in stmt_coords:
            if n not in ordered:
                ordered.append(n)
        at_pos = max(ordered.index(an) for an in at_inames)
        scope_loops = tuple(ordered[: at_pos + 1])
        inner_candidates = set(ordered[at_pos + 1 :]) | set(
            reader_insn.reduction_inames()
        )

        # Find all subscripts of input_name in reader_insn.expression.
        found_subs: list[prim.Subscript] = []

        def _collect_subs(node: Any) -> None:
            if isinstance(node, SUBSCRIPT_TYPES):
                if (
                    isinstance(node.aggregate, VAR_TYPES)
                    and node.aggregate.name == input_name
                ):
                    found_subs.append(node)
                for ix in node.index_tuple:
                    _collect_subs(ix)
                return
            if isinstance(node, lp.Reduction):
                _collect_subs(node.expr)
                return
            if isinstance(node, EXPR_NODE_TYPES):
                for f in dataclasses.fields(node):
                    _collect_subs(getattr(node, f.name))
            elif isinstance(node, tuple | list):
                for item in node:
                    _collect_subs(item)

        _collect_subs(reader_insn.expression)
        if not found_subs:
            raise ValueError(
                f"{text}: instruction {reader_insn_id} does not read {input_name}"
            )
        first_sub = found_subs[0]
        if any(s != first_sub for s in found_subs[1:]):
            raise ValueError(
                f"{text}: {reader_stmt.id} reads {input_name} at multiple distinct "
                "subscripts; stage a single subscript pattern"
            )
        sub_indices = first_sub.index_tuple

        # Determine tile axes in subscript order.
        if axes is not None:
            raw_axes = (
                (axes,)
                if isinstance(axes, Loop | Array | Kept)
                else tuple(axes)
            )
            tile_inames: list[str] = []
            for ax_h in raw_axes:
                ax_name = self._loop(ax_h, text)
                if ax_name not in scope_loops and ax_name not in tile_inames:
                    tile_inames.append(ax_name)
        else:
            tile_inames = []
            for ix in sub_indices:
                deps = get_dependencies(ix)
                for cand in (
                    *ordered[at_pos + 1 :],
                    *sorted(reader_insn.reduction_inames()),
                ):
                    if (
                        cand in deps
                        and cand in inner_candidates
                        and cand not in tile_inames
                    ):
                        tile_inames.append(cand)
        if not tile_inames:
            raise ValueError(
                f"{text}: {input_name} has no varying axes inside "
                f"{', '.join(repr(h) for h in at_tuple)}"
            )

        # Resolve per-axis lower bound (affine in scope_loops), constant extent,
        # and human-readable stem name.
        assumptions = as_isl_set(entry.assumptions)
        scope_set = set(scope_loops)
        axis_lbs: list[Any] = []
        axis_extents: list[int] = []
        axis_local_exprs: list[Any] = []
        axis_stems: list[str] = []
        for v in tile_inames:
            dom_v = as_isl_set(entry.get_inames_domain(v)).coalesce()
            dom_v, assumed = isl.align_two(dom_v, assumptions)
            dom_v = dom_v.intersect_params(assumed).coalesce()
            # Project out any dims that are neither v nor in scope_loops.
            for d_name in list(dom_v.get_var_names(isl.dim_type.set)):
                if d_name != v and d_name not in scope_set:
                    pos = dom_v.find_dim_by_name(isl.dim_type.set, d_name)
                    if pos >= 0:
                        dom_v = dom_v.project_out(isl.dim_type.set, pos, 1)
            # Move scope_loops dims to params so dom_v is 1D over [v].
            for d_name in list(dom_v.get_var_names(isl.dim_type.set)):
                if d_name != v:
                    pos = dom_v.find_dim_by_name(isl.dim_type.set, d_name)
                    if pos >= 0:
                        end = dom_v.dim(isl.dim_type.param)
                        dom_v = dom_v.move_dims(
                            isl.dim_type.param, end, isl.dim_type.set, pos, 1
                        )
            dom_v = dom_v.coalesce()
            lb_pw = dom_v.dim_min(0)
            ub_pw = dom_v.dim_max(0)
            pieces = lb_pw.get_pieces()
            lb_aff: Any = None
            if len(pieces) == 1:
                lb_aff = pieces[0][1]
            else:
                # Choose an affine piece that lower-bounds v with constant width.
                for _pset, aff in pieces:
                    cand_pw = isl.PwAff.from_aff(aff)
                    try:
                        diff_pw = ub_pw.align_params(cand_pw.get_space()).sub(
                            cand_pw.align_params(ub_pw.get_space())
                        )
                        max_d = static_max_of_pw_aff(
                            diff_pw, constants_only=True
                        ).get_constant_val()
                        if max_d.is_int() and int(max_d.to_python()) >= 0:
                            lb_aff = aff
                            break
                    except Exception:
                        continue
            if lb_aff is None:
                raise UnsupportedStoragePlan(
                    f"{text}: cannot determine affine tile origin for axis {v}"
                )
            lb_pw_const = isl.PwAff.from_aff(lb_aff)
            span_pw = ub_pw.align_params(lb_pw_const.get_space()).sub(
                lb_pw_const.align_params(ub_pw.get_space())
            )
            try:
                max_off_val = static_max_of_pw_aff(
                    span_pw, constants_only=True
                ).get_constant_val()
                if not max_off_val.is_int():
                    raise ValueError("non-integer tile extent")
                extent = int(max_off_val.to_python()) + 1
            except Exception as exc:
                raise UnsupportedStoragePlan(
                    f"{text}: tile axis {v} of {input_name} needs a constant "
                    "extent (add schedule.assume(...) for symbolic dimensions)"
                ) from exc
            lb_expr = pw_aff_to_expr(lb_pw_const)
            axis_lbs.append(lb_expr)
            axis_extents.append(extent)
            local_expr = (
                prim.Variable(v)
                if lb_expr == 0
                else prim.Sum((prim.Variable(v), prim.Product((-1, lb_expr))))
            )
            axis_local_exprs.append(local_expr)
            # Determine readable stem name (e.g. 'j' from 'j_inner', 'e' from 'e_0').
            stem = v
            try:
                h_v = self._handle_of(v)
                if h_v.binder is not None:
                    stem = h_v.binder.binder
            except ValueError:
                orig_v = self._iname_origin.get(v, v)
                stem = orig_v.split("_", 1)[0] if "_" in orig_v else orig_v
            if stem in axis_stems:
                stem = f"{stem}_{len(axis_stems)}"
            axis_stems.append(stem)

        extents = tuple(axis_extents)
        norm_pad = normalize_pad(pad, len(extents), text)
        padded_extents = tuple(
            ext + p_val for ext, p_val in zip(extents, norm_pad, strict=True)
        )

        # Create fill inames, root bounding-box domain, temporary, and fill insn.
        vng = entry.get_var_name_generator()
        temp_name = vng(f"{cache_name}_window")
        fill_inames = tuple(vng(f"{cache_name}_{stem}") for stem in axis_stems)
        fill_insn_id = vng(f"{cache_name}_fill")
        fill_stmt_id = fill_insn_id

        fill_box_constraints = " and ".join(
            f"0 <= {fn} < {ext}"
            for fn, ext in zip(fill_inames, extents, strict=True)
        )
        fill_root_dom = isl.BasicSet(
            f"{{ [{', '.join(fill_inames)}] : {fill_box_constraints} }}"
        )

        subst_map = {
            v: (prim.Variable(fn) if lb == 0 else prim.Sum((lb, prim.Variable(fn))))
            for v, lb, fn in zip(tile_inames, axis_lbs, fill_inames, strict=True)
        }
        fill_expr = SubstitutionMapper(make_subst_func(subst_map))(first_sub)

        # Check in-bounds of fill_expr against input array shape; add predicates
        # only when ISL cannot prove the fill is already within bounds.
        fill_preds: list[Any] = []
        inp_arg = entry.arg_dict.get(input_name)
        if inp_arg is not None and isinstance(fill_expr, SUBSCRIPT_TYPES):
            arr_shape = inp_arg.shape or ()
            scope_dom = as_isl_set(
                entry.get_inames_domain(frozenset(scope_loops))
            ).coalesce()
            scope_dom, assumed_sc = isl.align_two(scope_dom, assumptions)
            scope_dom = scope_dom.intersect_params(assumed_sc).coalesce()
            # Keep only scope_loops as set dims.
            for d_name in list(scope_dom.get_var_names(isl.dim_type.set)):
                if d_name not in scope_set:
                    pos = scope_dom.find_dim_by_name(isl.dim_type.set, d_name)
                    if pos >= 0:
                        scope_dom = scope_dom.project_out(isl.dim_type.set, pos, 1)
            fill_check_dom = scope_dom.product(
                isl.Set.from_basic_set(fill_root_dom)
            ).unwrap() if False else None
            # Build combined domain over (*scope_loops, *fill_inames)
            sc_names = list(scope_dom.get_var_names(isl.dim_type.set))
            sc_params = list(scope_dom.get_var_names(isl.dim_type.param))
            box_dims = ", ".join([*sc_names, *fill_inames])
            box_aligned = isl.Set(
                f"[{', '.join(sc_params)}] -> {{ [{box_dims}] : "
                f"{fill_box_constraints} }}"
            )
            lifted_sc = scope_dom.add_dims(isl.dim_type.set, len(fill_inames))
            for k_idx, fn in enumerate(fill_inames):
                lifted_sc = lifted_sc.set_dim_name(
                    isl.dim_type.set, len(sc_names) + k_idx, fn
                )
            fill_check_dom = lifted_sc.intersect(
                box_aligned.align_params(lifted_sc.get_space())
            ).coalesce()
            for ax_idx, (f_idx_expr, dim_len) in enumerate(
                zip(fill_expr.index_tuple, arr_shape, strict=False)
            ):
                if dim_len is None:
                    continue
                # Check if 0 <= f_idx_expr < dim_len holds everywhere on fill_check_dom.
                try:
                    from loopty.verify.named import aff_from_expr

                    sp = fill_check_dom.get_space()
                    local_sp = isl.LocalSpace.from_space(sp)
                    idx_aff = aff_from_expr(sp, f_idx_expr)
                    lo_set = idx_aff.ge_set(isl.Aff.zero_on_domain(local_sp))
                    hi_aff = aff_from_expr(sp, dim_len)
                    hi_set = idx_aff.lt_set(hi_aff)
                    inb = lo_set.intersect(hi_set)
                    if not fill_check_dom.is_subset(inb):
                        if not fill_check_dom.is_subset(lo_set):
                            fill_preds.append(prim.Comparison(f_idx_expr, ">=", 0))
                        if not fill_check_dom.is_subset(hi_set):
                            fill_preds.append(prim.Comparison(f_idx_expr, "<", dim_len))
                except Exception:
                    # Non-affine index (e.g. h // GROUP): guaranteed in bounds
                    # when h is in bounds of the kernel.
                    continue

        addr_space = (
            lp.AddressSpace.LOCAL if memory == "local" else lp.AddressSpace.PRIVATE
        )
        temp_dtype = inp_arg.dtype if inp_arg is not None else np.dtype(np.float32)
        new_temp = lp.TemporaryVariable(
            temp_name,
            dtype=temp_dtype,
            shape=padded_extents,
            address_space=addr_space,
        )
        fill_insn = lp.Assignment(
            assignee=prim.Subscript(
                prim.Variable(temp_name),
                tuple(prim.Variable(fn) for fn in fill_inames),
            ),
            expression=fill_expr,
            id=fill_insn_id,
            within_inames=frozenset((*scope_loops, *fill_inames)),
            predicates=frozenset(fill_preds),
        )

        # Rewrite consumer read from input_name[...] to temp_name[local_idx...].
        cached_read = prim.Subscript(
            prim.Variable(temp_name), tuple(axis_local_exprs)
        )

        class _ReplaceSub(SubstitutionMapper):
            def map_subscript(self, expr: Any) -> Any:
                if expr == first_sub:
                    return cached_read
                return super().map_subscript(expr)

        new_reader_expr = _ReplaceSub(make_subst_func({}))(reader_insn.expression)
        new_reader_insn = reader_insn.copy(
            expression=new_reader_expr,
            depends_on=reader_insn.depends_on | frozenset({fill_insn_id}),
        )
        new_insns: list[Any] = []
        for insn in entry.instructions:
            if insn.id == reader_insn_id:
                new_insns.append(fill_insn)
                new_insns.append(new_reader_insn)
            else:
                new_insns.append(insn)
        new_temps = dict(entry.temporary_variables)
        new_temps[temp_name] = new_temp
        new_entry = _named.with_domains(
            entry,
            [*_named.domains_of(entry), fill_root_dom],
            instructions=new_insns,
            temporary_variables=new_temps,
        )
        new_kernel = self._kernel.with_kernel(new_entry)

        # Update Schedule polyhedral layout, instances, reindex, deps, windows, handles.
        fill_coords = (*scope_loops, *fill_inames)
        old_stmt_ids = self._layout.stmt_ids
        new_stmt_ids = (*old_stmt_ids, fill_stmt_id)
        old_order_ids = list(self._layout.ordered_stmt_ids)
        # Place the read-only tile fill at the beginning of the scope_loops
        scope_prefix = tuple(scope_loops)
        insert_pos = old_order_ids.index(reader_stmt.id)
        for idx_ord, sid_ord in enumerate(old_order_ids):
            cset = set(self._layout.coords[sid_ord])
            ord_loops = tuple(n for n in self._order if n in cset)
            if ord_loops[: len(scope_prefix)] == scope_prefix:
                insert_pos = idx_ord
                break
        old_order_ids.insert(insert_pos, fill_stmt_id)
        new_coords = {**self._layout.coords, fill_stmt_id: fill_coords}
        old_cur_width = self._layout.width
        old_orig_width = self._origin_layout.width
        new_layout = _Layout(
            stmt_ids=new_stmt_ids,
            coords=new_coords,
            order_ids=tuple(old_order_ids),
        )
        new_origin_layout = _Layout(
            stmt_ids=(*self._origin_layout.stmt_ids, fill_stmt_id),
            coords={**self._origin_layout.coords, fill_stmt_id: fill_coords},
            order_ids=tuple(old_order_ids),
        )
        new_cur_width = new_layout.width
        new_orig_width = new_origin_layout.width

        def _widen_set(s: isl.Set, extra: int) -> isl.Set:
            if extra <= 0:
                return s
            base_n = s.dim(isl.dim_type.set)
            out_s = s.add_dims(isl.dim_type.set, extra)
            for k_i in range(extra):
                out_s = out_s.fix_val(
                    isl.dim_type.set, base_n + k_i, isl.Val.zero(s.get_ctx())
                )
            return out_s

        def _widen_map(m: isl.Map, extra_in: int, extra_out: int) -> isl.Map:
            if extra_in <= 0 and extra_out <= 0:
                return m
            out_m = m
            zero = isl.Val.zero(m.get_ctx())
            if extra_in > 0:
                d_n = out_m.dim(isl.dim_type.in_)
                out_m = out_m.add_dims(isl.dim_type.in_, extra_in)
                for k_i in range(extra_in):
                    out_m = out_m.fix_val(isl.dim_type.in_, d_n + k_i, zero)
            if extra_out > 0:
                r_n = out_m.dim(isl.dim_type.out)
                out_m = out_m.add_dims(isl.dim_type.out, extra_out)
                for k_i in range(extra_out):
                    out_m = out_m.fix_val(isl.dim_type.out, r_n + k_i, zero)
            return out_m

        extra_cur = new_cur_width - old_cur_width
        extra_orig = new_orig_width - old_orig_width
        instances = _widen_set(self._instances, extra_cur)
        origin = _widen_set(self._origin, extra_orig)
        reindex = _widen_map(self._reindex, extra_orig, extra_cur)
        before = _widen_map(self._before, extra_orig, extra_orig)

        # Build fill_stmt_id's ISL domain over fill_coords (using scope_loops
        # projection of reader_stmt's current instances).
        reader_idx = self._layout.index(reader_stmt.id)
        reader_set = isl.Set(
            f"{{ [{self._layout.dims('x')}] : s = {reader_idx} }}"
        )
        reader_cur = self._instances.intersect(
            reader_set.align_params(self._instances.get_space())
        ).coalesce()
        r_coords = self._layout.coords[reader_stmt.id]
        params_str = ", ".join(reader_cur.get_var_names(isl.dim_type.param))
        r_src = self._layout.dims("x")
        f_idx = new_layout.index(fill_stmt_id)

        def _embed_fill(target_width: int) -> isl.Set:
            dst_names = [f"y{k}" for k in range(target_width)]
            scope_eqs = [
                f"y{k} = x{r_coords.index(sl)}" for k, sl in enumerate(scope_loops)
            ]
            fill_bnds = [
                f"0 <= y{len(scope_loops) + k} < {ext}"
                for k, ext in enumerate(extents)
            ]
            zero_pad = [
                f"y{k} = 0" for k in range(len(fill_coords), target_width)
            ]
            to_fill = isl.Map(
                f"[{params_str}] -> {{ [{r_src}] -> [s_f, {', '.join(dst_names)}] : "
                f"s = {reader_idx} and s_f = {f_idx} and "
                f"{' and '.join([*scope_eqs, *fill_bnds, *zero_pad])} }}"
            )
            emb = reader_cur.apply(
                to_fill.align_params(reader_cur.get_space())
            ).coalesce()
            for pos_i in range(emb.dim(isl.dim_type.set)):
                emb = emb.set_dim_name(isl.dim_type.set, pos_i, "")
            return emb

        fill_embedded_cur = _embed_fill(new_cur_width).align_params(
            instances.get_space()
        )
        fill_embedded_orig = _embed_fill(new_orig_width).align_params(
            origin.get_space()
        )
        instances = (
            instances.align_params(fill_embedded_cur.get_space())
            .union(fill_embedded_cur)
            .coalesce()
        )
        origin = (
            origin.align_params(fill_embedded_orig.get_space())
            .union(fill_embedded_orig)
            .coalesce()
        )
        # Reindex map for fill_stmt: origin space -> current space (identity on coords).
        orig_dims = new_origin_layout.dims("a")
        common_k = min(new_orig_width, new_cur_width)
        id_eqs = ["s = s_", *(f"a{k} = b{k}" for k in range(common_k))]
        id_eqs += [f"a{k} = 0" for k in range(common_k, new_orig_width)]
        id_eqs += [f"b{k} = 0" for k in range(common_k, new_cur_width)]
        fill_reindex = (
            isl.Map(
                f"[{params_str}] -> {{ [{orig_dims}] -> "
                f"[{new_layout.dims('b', suffix='_')}] : "
                f"s = {f_idx} and {' and '.join(id_eqs)} }}"
            )
            .align_params(fill_embedded_orig.get_space())
            .intersect_domain(fill_embedded_orig)
            .intersect_range(fill_embedded_cur.align_params(fill_embedded_orig.get_space()))
            .coalesce()
        )
        reindex = (
            reindex.align_params(fill_reindex.get_space())
            .union(fill_reindex.align_params(reindex.get_space()))
            .coalesce()
        )

        # Build RAW dependence: fill_stmt_id -> reader_stmt.id (in origin space).
        raw_eqs = [
            f"x{k} = y{r_coords.index(sl)}" for k, sl in enumerate(scope_loops)
        ]
        for k, (v, lb_expr) in enumerate(zip(tile_inames, axis_lbs, strict=True)):
            if v in r_coords and lb_expr == 0:
                raw_eqs.append(f"x{len(scope_loops) + k} = y{r_coords.index(v)}")
        raw_cur = isl.Map(
            f"[{params_str}] -> {{ [{new_layout.dims('x')}] -> "
            f"[{new_layout.dims('y', suffix='_')}] : "
            f"s = {f_idx} and s_ = {reader_idx} and {' and '.join(raw_eqs)} }}"
        )
        raw_cur = (
            raw_cur.align_params(instances.get_space())
            .intersect_domain(fill_embedded_cur)
            .intersect_range(instances)
            .coalesce()
        )
        raw_origin = (
            raw_cur.apply_domain(
                reindex.reverse().align_params(raw_cur.get_space())
            )
            .apply_range(reindex.reverse().align_params(raw_cur.get_space()))
            .coalesce()
        )

        # Build WAR dependence across later iterations of the tile loop
        war_origin: isl.Map | None = None
        if scope_loops:
            div_lvl = len(scope_loops) - 1
            cmp_eqs = [
                f"x{r_coords.index(scope_loops[j])} = y{j}" for j in range(div_lvl)
            ]
            cmp_eqs.append(
                f"x{r_coords.index(scope_loops[div_lvl])} < y{div_lvl}"
            )
            for k, (v, lb_expr) in enumerate(zip(tile_inames, axis_lbs, strict=True)):
                if v in r_coords and lb_expr == 0:
                    cmp_eqs.append(
                        f"y{len(scope_loops) + k} = x{r_coords.index(v)}"
                    )
            piece = isl.Map(
                f"[{params_str}] -> {{ [{new_layout.dims('x')}] -> "
                f"[{new_layout.dims('y', suffix='_')}] : "
                f"s = {reader_idx} and s_ = {f_idx} and {' and '.join(cmp_eqs)} }}"
            )
            piece = (
                piece.align_params(instances.get_space())
                .intersect_domain(instances)
                .intersect_range(fill_embedded_cur)
                .coalesce()
            )
            if not piece.is_empty():
                war_origin = (
                    piece.apply_domain(
                        reindex.reverse().align_params(piece.get_space())
                    )
                    .apply_range(reindex.reverse().align_params(piece.get_space()))
                    .coalesce()
                )

        # Update loop order: insert fill_inames immediately after scope_loops[-1].
        new_order = list(self._order)
        insert_pos = new_order.index(scope_loops[-1]) + 1
        for offset_i, fn in enumerate(fill_inames):
            if fn not in new_order:
                new_order.insert(insert_pos + offset_i, fn)

        # Build placement & Window record.
        at_where = _called_at() or self._kernel_where()
        # Project fill_embedded_cur to a named ISL set over fill_coords for
        # _domains and Stmt metadata.
        unembed_src = new_layout.dims("u")
        unembed_eqs = [
            f"u{k} = {cname}" for k, cname in enumerate(fill_coords)
        ]
        unembed_map = isl.Map(
            f"[{params_str}] -> {{ [{unembed_src}] -> [{', '.join(fill_coords)}] : "
            f"s = {f_idx} and {' and '.join(unembed_eqs)} }}"
        )
        fill_named_dom = fill_embedded_cur.apply(
            unembed_map.align_params(fill_embedded_cur.get_space())
        ).coalesce()
        fill_stmt_stub = Stmt(
            id=fill_stmt_id,
            inames=fill_coords,
            domain=fill_named_dom,
            assignee=Access(
                cache_name, tuple(prim.Variable(fn) for fn in fill_inames)
            ),
            expr=fill_expr,
            kind="assign",
            guard=None,
            where=at_where,
            text=f"{cache_name}[{', '.join(axis_stems)}] = {input_name}[...]",
            spelled=(*scope_loops, *axis_stems),
        )
        p_fn = eval(
            f"lambda {', '.join(axis_stems)}: ({', '.join(axis_stems)},)"
            if len(axis_stems) == 1
            else f"lambda {', '.join(axis_stems)}: ({', '.join(axis_stems)})"
        )
        win_placement = placement_of(
            p_fn, len(axis_stems), cache_name, text, pad=norm_pad
        )
        win = Window(
            array=cache_name,
            placement=win_placement,
            extents=extents,
            producers=(fill_stmt_stub,),
            readers=(reader_stmt,),
            schedule=self,
            steps=self._records,
            private=(memory == "private"),
            scratchpad=(memory == "local"),
            pad=norm_pad,
        )

        # Add RAW/WAR deps.
        widened_deps = [
            dataclasses.replace(
                d, relation=_widen_map(d.relation, extra_orig, extra_orig)
            )
            if extra_orig > 0
            else d
            for d in self._deps
        ]
        raw_dep = _Dep(
            kind="raw",
            array=cache_name,
            source=fill_stmt_id,
            sink=reader_stmt.id,
            source_indices=tuple(prim.Variable(fn) for fn in fill_inames),
            sink_indices=tuple(axis_local_exprs),
            relation=raw_origin,
            window=win_placement,
        )
        widened_deps.append(raw_dep)
        new_total = (
            _widen_map(self._deps_total, extra_orig, extra_orig)
            if self._deps_total is not None
            else None
        )
        new_total = (
            raw_origin
            if new_total is None
            else new_total.align_params(raw_origin.get_space()).union(
                raw_origin.align_params(new_total.get_space())
            ).coalesce()
        )
        if war_origin is not None and not war_origin.is_empty():
            war_dep = _Dep(
                kind="war",
                array=cache_name,
                source=reader_stmt.id,
                sink=fill_stmt_id,
                source_indices=tuple(axis_local_exprs),
                sink_indices=tuple(prim.Variable(fn) for fn in fill_inames),
                relation=war_origin,
                window=win_placement,
            )
            widened_deps.append(war_dep)
            new_total = new_total.align_params(war_origin.get_space()).union(
                war_origin.align_params(new_total.get_space())
            ).coalesce()

        # Expose fill loops via Kept handle schedule.<cache_name>.<stem>.
        extra_binders = tuple(
            Binder(fn, stem, at_where, scope=(cache_name,))
            for fn, stem in zip(fill_inames, axis_stems, strict=True)
        )
        extra_callsite = Callsite((cache_name,), cache_name, at_where)
        new_term = dataclasses.replace(
            self._term,
            binders=(*self._term.binders, *extra_binders),
            callsites=(*self._term.callsites, extra_callsite),
        )
        named = self._source if self._names_from is None else self._names_from
        new_handles = _names_index(named, new_term)
        new_loops = dict(self._loops)
        for binder_obj, fn in zip(extra_binders, fill_inames, strict=True):
            new_loops[(binder_obj, None, ())] = (fn,)

        method = "cache_local" if memory == "local" else "cache_private"
        kwargs: dict[str, Any] = {"at": at_tuple[0] if len(at_tuple) == 1 else at_tuple}
        if axes is not None:
            kwargs["axes"] = axes
        if cache_name is not None:
            kwargs["name"] = cache_name
        if placement is not None:
            kwargs["placement"] = placement
        if pad:
            kwargs["pad"] = pad
        recipe = (method, (handle,), kwargs)

        draft = self._draft()
        draft.coords = new_coords
        draft.order = new_order
        draft.kernel = new_kernel

        other = self._clone()
        # Only names are new: the fill is in the lowered kernel, and the checks
        # above are what is known of it.
        other._term = rewrites.rewritten(
            self._term, new_term, rewrites.kept(self._term, new_term, text)
        )
        other._handles = new_handles
        other._loops = new_loops
        other._layout = new_layout
        other._origin_layout = new_origin_layout
        other._domains = {**self._domains, fill_stmt_id: fill_named_dom}
        other._instances = instances
        other._origin = origin
        other._reindex = reindex
        other._before = before
        other._order = new_order
        other._logged = {}  # of the term without the fill
        other._deps = tuple(widened_deps)
        other._deps_total = new_total
        if extra_orig > 0 and self._updates:
            other._updates = tuple(
                dataclasses.replace(
                    d, relation=_widen_map(d.relation, extra_orig, extra_orig)
                )
                for d in self._updates
            )
        other._windows = {**self._windows, cache_name: win}
        other._lowering = dataclasses.replace(
            self._lowering,
            insn_ids={**self._lowering.insn_ids, fill_stmt_id: fill_insn_id},
        )
        other._cached_inputs = (
            *self.__dict__.get("_cached_inputs", ()),
            cache_name,
        )
        other._kernel = _transformed(
            draft.kernel,
            _with_priority,
            [
                *_codegen_nests(new_layout, draft).values(),
                *_sum_priorities(draft),
            ],
        )
        other._code, other._strides = _stepped(
            other._kernel, draft.order, draft.tags
        )
        if self._target in _GPU_TARGETS:
            other._code = _prepare_opencl_local(other._code)
        storage_fact = self._fact(
            "storage",
            f"{cache_name} stages read-only {input_name} in {memory} memory "
            f"with tile shape {extents} (padded {padded_extents})",
            status="decided",
            witness=None,
            detail=f"read-only input {input_name} copied into {temp_name} inside "
            f"{', '.join(scope_loops)}",
            step=recipe,
            about=cache_name,
        )
        facts: list[Any] = [storage_fact]
        prev_record = self._records[-1] if self._records else None
        record = Step(
            text=text,
            recipe=recipe,
            old=dict(self._layout.coords),
            new=dict(new_coords),
            maps={},
            isl_maps={},
            order=tuple(new_order),
            tags=dict(draft.tags),
            parent=self,
            assumptions=self._assumptions,
            window=win,
            exchange=prev_record.exchange if prev_record is not None else (),
            work=prev_record.work if prev_record is not None else None,
            unordered=frozenset().union(*draft.outside.values()),
        )
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, at_where)
        other._records = (*self._records, record)
        other._facts = (*self._facts, *facts)
        other._buildable_pending = (self, draft, text, recipe, tuple(facts), len(facts))
        other._bind_exchange(unchanged_order_from=self)
        return other

