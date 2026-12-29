"""Affine kernel lowering, fused domain planning, and OpenCL local-memory prep."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.ir.expr import (
    CALL_TYPES,
    FLOORDIV_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
)
from loopty.schedule.helpers import _dim_names
from loopty.schedule.private_axes import shrink_private_axes

from .domains import (
    _governing,
    _image_of_params,
    _image_set,
    _Inexpressible,
    _leading,
    _nested_domain_maps,
    _Plan,
    _shared_image,
    _shared_plan,
    _substitution,
    _with_bound_maps,
    domains_of,
    with_domains,
)

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")


def _affine_kernel(
    kernel: Any,
    mapping: isl.Map,
    pieces: Mapping[str, isl.Map] | None = None,
    sizes: Sequence[str] = (),
) -> tuple[Any, str | None]:
    """The loopy kernel reindexed along ``mapping``, or why it cannot be."""
    from loopy.match import Id, parse_stack_match
    from loopy.symbolic import (
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
    )
    from pymbolic.mapper.substitutor import make_subst_func

    entry = kernel.default_entrypoint
    uniform = pieces is None or all(
        piece.is_equal(mapping) for piece in pieces.values()
    )
    nested = _nested_domain_maps(entry, mapping) if uniform else None
    if nested is not None:
        # Move the fiber while its row still has the source name. Then move
        # the row, including the fiber domain's parameter and length lookup.
        moved = kernel
        for part in nested:
            moved, reason = _affine_kernel(moved, part, sizes=sizes)
            if reason is not None:
                return kernel, reason
        return moved, None
    taken = (
        set()
        if pieces is None
        else {_dim_names(piece, isl.dim_type.in_) for piece in pieces.values()}
    )
    try:
        if len(taken) > 1:
            assert pieces is not None
            domains, insns, substitutions, predicates = _fused_plan(
                entry, pieces, sizes
            )
        else:
            domains, insns, substitutions, predicates = _shared_plan(
                entry, mapping, pieces, sizes
            )
    except _Inexpressible as exc:
        return kernel, str(exc)
    except isl.Error as exc:
        return kernel, f"isl could not rewrite the kernel along the map: {exc}"

    # loopy's own transforms refuse to remap an iname a loop priority
    entry = with_domains(
        entry, domains, instructions=insns, loop_priority=frozenset()
    )
    for key, substitution in substitutions.items():
        context = SubstitutionRuleMappingContext(
            entry.substitutions, entry.get_var_name_generator()
        )
        mapper = RuleAwareSubstitutionMapper(
            context,
            make_subst_func(substitution),
            within=parse_stack_match(None if key is None else Id(key)),
        )
        entry = context.finish_kernel(
            mapper.map_kernel(entry, map_args=False, map_tvs=False)
        )
    if predicates:
        # Added after the substitution, because they are written in the new
        # loops already, and a new loop may keep the name of an old one.
        entry = entry.copy(
            instructions=[
                insn.copy(predicates=_first(predicates[insn.id], insn.predicates))
                if insn.id in predicates
                else insn
                for insn in entry.instructions
            ]
        )
    return kernel.with_kernel(entry), None


def _fused_plan(
    entry: Any, pieces: Mapping[str, isl.Map], sizes: Sequence[str] = ()
) -> _Plan:
    """The rewrite along maps per statement that fuse loops of two domains."""
    from loopty.backends.lower import _nest_domains

    outputs = _dim_names(next(iter(pieces.values())), isl.dim_type.out)
    groups: dict[tuple[str, ...], list[str]] = {}
    for key, piece in pieces.items():
        groups.setdefault(_dim_names(piece, isl.dim_type.in_), []).append(key)
    mapped = {name for inputs in groups for name in inputs}
    current = _cut_for(domains_of(entry), groups)
    entry = with_domains(entry, current)
    homes: dict[tuple[str, ...], int] = {}
    for inputs in groups:
        defining = [
            k
            for k, domain in enumerate(current)
            if set(inputs) & set(domain.get_var_names(isl.dim_type.set))
        ]
        names = (
            set(current[defining[0]].get_var_names(isl.dim_type.set))
            if len(defining) == 1
            else set()
        )
        if names != set(inputs):
            raise _Inexpressible(
                f"the loops {', '.join(inputs)} are not a loopy domain of their "
                "own, and maps that fuse loops rewrite the kernel only where "
                "each statement's loops are one domain with no other loop in it"
            )
        homes[inputs] = defining[0]

    pieces = _with_bound_maps(entry, mapped, pieces)
    home_of = {
        key: homes[_dim_names(piece, isl.dim_type.in_)] for key, piece in pieces.items()
    }
    insns = []
    for insn in entry.instructions:
        inside = mapped & insn.within_inames
        if not inside:
            insns.append(insn)
            continue
        piece = pieces.get(insn.id)
        if piece is None or inside != set(_dim_names(piece, isl.dim_type.in_)):
            raise _Inexpressible(
                f"instruction {insn.id} runs in {', '.join(sorted(inside))}, "
                "which no one map of the step takes"
            )
        insns.append(
            insn.copy(within_inames=(insn.within_inames - inside) | set(outputs))
        )

    images = {
        key: _image_set(current[home_of[key]], piece)
        for key, piece in pieces.items()
    }
    common = next(iter(images.values()))
    for image in images.values():
        common = common.align_params(image.get_space())
    images = {
        key: image.align_params(common.get_space()) for key, image in images.items()
    }
    first = min(homes.values())
    shared, predicates = _shared_image(images, current[first], sizes)
    substitutions: dict[Any, dict[str, Any]] = {
        key: _substitution(piece, current[home_of[key]])
        for key, piece in pieces.items()
    }
    domains: list[Any] = []
    for k, domain in enumerate(current):
        if k in homes.values():
            if k == first:
                domains.append(shared)
            continue
        if mapped & set(domain.get_var_names(isl.dim_type.param)):
            domain = _image_of_params(domain, _governing(entry, domain, pieces))
        domains.append(domain)
    return _nest_domains(domains), insns, substitutions, predicates


def _cut_for(domains: Sequence[Any], groups: Iterable[Sequence[str]]) -> list[Any]:
    """``domains``, with each one whose outer loops a map takes cut after them."""
    from loopty.backends.lower import _outer_part

    out = list(domains)
    for inputs in groups:
        defining = [
            k
            for k, domain in enumerate(out)
            if set(inputs) & set(domain.get_var_names(isl.dim_type.set))
        ]
        if len(defining) != 1:
            continue
        (k,) = defining
        names = list(out[k].get_var_names(isl.dim_type.set))
        keep = len(inputs)
        if len(names) <= keep or not set(inputs) <= set(names):
            continue
        domain = _leading(out[k], inputs)
        outer = _outer_part(domain, keep)
        inner = domain.move_dims(
            isl.dim_type.param,
            domain.dim(isl.dim_type.param),
            isl.dim_type.set,
            0,
            keep,
        )
        out[k : k + 1] = [outer, inner]
    return out


def _first(own: Any, others: frozenset[Any]) -> frozenset[Any]:
    """The predicates ``own`` and ``others``, with ``own`` evaluated first."""
    from loopty.backends.lower import walk

    def could_fault(node: Any) -> bool:
        if isinstance(node, SUBSCRIPT_TYPES | CALL_TYPES):
            return True
        return isinstance(
            node, FLOORDIV_TYPES | QUOTIENT_TYPES | REMAINDER_TYPES
        ) and not isinstance(node.denominator, int)

    return frozenset(
        [
            own,
            *(
                prim.LogicalAnd((own, other))
                if any(could_fault(node) for node in walk(other))
                else other
                for other in others
            ),
        ]
    )


def _prepare_opencl_local(kernel: Any) -> Any:
    """Normalize local-tagged domains and replicate private-only instructions."""
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.kernel.data import GroupInameTag, LocalInameTag
    from loopy.symbolic import get_dependencies

    from loopty.verify.isl_bridge import (
        as_isl,
        as_isl_set,
        constraint_to_cond_expr,
        find_dim_by_name,
        static_max_of_pw_aff,
        static_min_of_pw_aff,
    )

    entry = kernel.default_entrypoint
    local_axes: dict[str, int] = {}
    hw_inames: set[str] = set()
    for iname in entry.all_inames():
        ltags = entry.iname_tags_of_type(iname, LocalInameTag)
        if ltags:
            local_axes[iname] = next(iter(ltags)).axis
            hw_inames.add(iname)
        elif entry.iname_tags_of_type(iname, GroupInameTag):
            hw_inames.add(iname)
    if not local_axes:
        return kernel

    def _const_local_bounds(iname: str) -> tuple[int, int] | None:
        try:
            bnds = entry.get_iname_bounds(iname)
            lo_aff = static_min_of_pw_aff(
                bnds.lower_bound_pw_aff, constants_only=True
            )
            lo_val = lo_aff.get_constant_val()
            if not lo_val.is_int():
                return None
            lo = int(lo_val.to_python())
            try:
                width = entry.get_constant_iname_length(iname)
            except StaticValueFindingError:
                hi_aff = static_max_of_pw_aff(bnds.size, constants_only=True)
                hi_val = hi_aff.get_constant_val()
                if not hi_val.is_int():
                    return None
                width = int(hi_val.to_python())
            if isinstance(width, int) and width >= 1:
                return lo, width
        except Exception:
            return None
        return None

    # Pass 1: detach local-tagged inames nested under sequential loops when
    has_local_temps = any(
        tv.address_space == lp.AddressSpace.LOCAL
        for tv in entry.temporary_variables.values()
    )
    axis_members: dict[int, list[str]] = {}
    for iname, ax in local_axes.items():
        axis_members.setdefault(ax, []).append(iname)
    multi_local = {
        iname
        for members in axis_members.values()
        if len(members) > 1
        for iname in members
    }
    if multi_local or (has_local_temps and local_axes):
        parents = entry.parents_per_domain()
        assumptions = as_isl_set(entry.assumptions)
        domains = [as_isl(d) for d in entry.domains]
        insns = list(entry.instructions)
        changed = False
        new_root_domains: list[Any] = []
        extra_preds: dict[str, list[Any]] = {}

        def _has_seq_ancestor(dom_idx: int) -> bool:
            cur = parents[dom_idx]
            while cur is not None:
                anc_inames = set(domains[cur].get_var_names(isl.dim_type.set))
                if any(n not in hw_inames for n in anc_inames):
                    return True
                cur = parents[cur]
            return False

        def _has_seq_descendant(dom_idx: int) -> bool:
            if any(
                n not in hw_inames
                for n in domains[dom_idx].get_var_names(isl.dim_type.set)
            ):
                return True
            for d_j in range(len(domains)):
                cur = parents[d_j]
                while cur is not None:
                    if cur == dom_idx:
                        d_inames = set(domains[d_j].get_var_names(isl.dim_type.set))
                        if any(n not in hw_inames for n in d_inames):
                            return True
                        break
                    cur = parents[cur]
            return False

        updated_domains: list[Any] = []
        for dom_i, dom in enumerate(domains):
            set_names = list(dom.get_var_names(isl.dim_type.set))
            candidates = [n for n in set_names if n in local_axes]
            seq_anc = _has_seq_ancestor(dom_i)
            seq_desc = has_local_temps and _has_seq_descendant(dom_i)
            detach = [
                n
                for n in candidates
                if (n in multi_local and seq_anc) or seq_desc
            ]
            if not detach:
                updated_domains.append(dom)
                continue
            remaining = dom
            detached_here: list[str] = []
            for loc in detach:
                bnds = _const_local_bounds(loc)
                if bnds is None:
                    continue
                lo, width = bnds
                hi = lo + width - 1
                try:
                    full_ctx = as_isl_set(
                        entry.get_inames_domain(frozenset({loc}))
                    )
                    full_ctx, assumed = isl.align_two(full_ctx, assumptions)
                    full_ctx = full_ctx.intersect_params(assumed).coalesce()
                    loc_pos = full_ctx.find_dim_by_name(isl.dim_type.set, loc)
                    if loc_pos < 0:
                        continue
                    box_set = isl.BasicSet(
                        f"{{ [{loc}] : {lo} <= {loc} <= {hi} }}"
                    )
                    without_loc = full_ctx.project_out(
                        isl.dim_type.set, loc_pos, 1
                    )
                    box_full = (
                        without_loc.insert_dims(isl.dim_type.set, loc_pos, 1)
                        .set_dim_name(isl.dim_type.set, loc_pos, loc)
                        .lower_bound_val(isl.dim_type.set, loc_pos, lo)
                        .upper_bound_val(isl.dim_type.set, loc_pos, hi)
                    )
                    extra = full_ctx.gist(box_full).coalesce()
                    if (
                        not (loc in multi_local and seq_anc)
                        and extra.plain_is_universe()
                    ):
                        continue
                    conds: list[Any] = []
                    if not extra.plain_is_universe():
                        bsets = extra.get_basic_sets()
                        if len(bsets) != 1:
                            continue
                        (ebset,) = bsets
                        if ebset.dim(isl.dim_type.div) > 0:
                            continue
                        ok_conds = True
                        for c in ebset.get_constraints():
                            if not c.involves_dims(
                                isl.dim_type.set, loc_pos, 1
                            ):
                                continue
                            cond_expr = constraint_to_cond_expr(c)
                            conds.append(cond_expr)
                        if not ok_conds:
                            continue
                    # Ensure every instruction in `loc` has all predicate vars
                    # in scope.
                    arg_names = set(entry.arg_dict)
                    preds_ok = True
                    for insn in insns:
                        if loc not in insn.within_inames:
                            continue
                        avail = set(insn.within_inames) | arg_names
                        for cond_expr in conds:
                            if not (get_dependencies(cond_expr) <= avail):
                                preds_ok = False
                                break
                        if not preds_ok:
                            break
                    if not preds_ok:
                        continue
                    rem_pos = remaining.find_dim_by_name(isl.dim_type.set, loc)
                    if rem_pos < 0:
                        continue
                    remaining = remaining.project_out(
                        isl.dim_type.set, rem_pos, 1
                    )
                    new_root_domains.append(box_set)
                    if conds:
                        extra_preds.setdefault(loc, []).extend(conds)
                    detached_here.append(loc)
                    changed = True
                except Exception:
                    continue
            if not detached_here:
                updated_domains.append(dom)
            elif remaining.dim(isl.dim_type.set) > 0:
                updated_domains.append(remaining)
        if changed:
            if extra_preds:
                new_insns = []
                for insn in insns:
                    add_c = [
                        c
                        for loc, conds in extra_preds.items()
                        if loc in insn.within_inames
                        for c in conds
                    ]
                    if add_c:
                        insn = insn.copy(
                            predicates=insn.predicates | frozenset(add_c)
                        )
                    new_insns.append(insn)
                insns = new_insns
            entry = with_domains(
                entry,
                [*new_root_domains, *updated_domains],
                instructions=insns,
            )
            kernel = kernel.with_kernel(entry)

    # Pass 1.5: widen sequential loop domains whose bounds depend on a local
    has_local_temps = any(
        tv.address_space == lp.AddressSpace.LOCAL
        for tv in entry.temporary_variables.values()
    )
    if has_local_temps and local_axes:
        wg_bounds: dict[str, tuple[int, int]] = {}
        for lname in local_axes:
            bnds = _const_local_bounds(lname)
            if bnds is not None:
                wg_bounds[lname] = bnds
        # Also include constant-extent inner sequential loops (e.g. a register
        red_inames_pre: set[str] = set()
        for insn in entry.instructions:
            red_inames_pre |= set(insn.reduction_inames())
        reordered_inner: set[str] = set()
        for prio in entry.loop_priority:
            for idx_p, name_p in enumerate(prio):
                if name_p not in hw_inames and name_p not in red_inames_pre:
                    reordered_inner.update(prio[idx_p + 1 :])
        for sname in reordered_inner:
            if (
                sname not in wg_bounds
                and sname not in hw_inames
                and sname not in red_inames_pre
            ):
                bnds = _const_local_bounds(sname)
                if bnds is not None:
                    wg_bounds[sname] = bnds
        if wg_bounds:
            assumptions = as_isl_set(entry.assumptions)
            domains = [as_isl(d) for d in entry.domains]
            insns = list(entry.instructions)
            red_inames: set[str] = set()
            for insn in insns:
                red_inames |= set(insn.reduction_inames())
            arg_names = set(entry.arg_dict)
            seq_changed = False
            widened_domains: list[Any] = []
            seq_extra_preds: dict[str, list[Any]] = {}
            for dom in domains:
                set_names = list(dom.get_var_names(isl.dim_type.set))
                param_names = list(dom.get_var_names(isl.dim_type.param))
                seq_inames = [
                    n
                    for n in set_names
                    if n not in hw_inames and n not in red_inames
                ]
                dep_param_locs = [
                    p
                    for p in param_names
                    if p in wg_bounds
                    and dom.involves_dims(
                        isl.dim_type.param,
                        find_dim_by_name(dom, isl.dim_type.param, p),
                        1,
                    )
                ]
                if not seq_inames or not dep_param_locs:
                    widened_domains.append(dom)
                    continue
                try:
                    # Move dependent local params to set dims, intersect with
                    full = as_isl_set(dom)
                    for loc in dep_param_locs:
                        p_pos = full.find_dim_by_name(isl.dim_type.param, loc)
                        if p_pos >= 0:
                            end = full.dim(isl.dim_type.set)
                            full = full.move_dims(
                                isl.dim_type.set, end, isl.dim_type.param, p_pos, 1
                            )
                        l_pos = full.find_dim_by_name(isl.dim_type.set, loc)
                        lo, width = wg_bounds[loc]
                        full = (
                            full.lower_bound_val(isl.dim_type.set, l_pos, lo)
                            .upper_bound_val(isl.dim_type.set, l_pos, lo + width - 1)
                        )
                    full = full.coalesce()
                    proj = full
                    for loc in dep_param_locs:
                        l_pos = proj.find_dim_by_name(isl.dim_type.set, loc)
                        if l_pos >= 0:
                            proj = proj.project_out(isl.dim_type.set, l_pos, 1)
                    proj = proj.coalesce()
                    widened_bset = proj.simple_hull()
                    if widened_bset.dim(isl.dim_type.div) > 0:
                        widened_domains.append(dom)
                        continue
                    # Re-lift widened_bset with the work-group box on dep_param_locs
                    # to extract the exact per-row residual predicates.
                    w_full = isl.Set.from_basic_set(widened_bset)
                    for loc in dep_param_locs:
                        lo, width = wg_bounds[loc]
                        end = w_full.dim(isl.dim_type.set)
                        w_full = (
                            w_full.add_dims(isl.dim_type.set, 1)
                            .set_dim_name(isl.dim_type.set, end, loc)
                            .lower_bound_val(isl.dim_type.set, end, lo)
                            .upper_bound_val(isl.dim_type.set, end, lo + width - 1)
                        )
                    extra = full.gist(
                        w_full.align_params(full.get_space())
                    ).coalesce()
                    conds: list[Any] = []
                    if not extra.plain_is_universe():
                        bsets = extra.get_basic_sets()
                        if len(bsets) != 1 or bsets[0].dim(isl.dim_type.div) > 0:
                            widened_domains.append(dom)
                            continue
                        (ebset,) = bsets
                        loc_positions = [
                            find_dim_by_name(ebset, isl.dim_type.set, loc)
                            for loc in dep_param_locs
                        ]
                        for c in ebset.get_constraints():
                            if any(
                                pos >= 0
                                and c.involves_dims(isl.dim_type.set, pos, 1)
                                for pos in loc_positions
                            ):
                                conds.append(constraint_to_cond_expr(c))
                    # Verify every instruction running inside seq_inames that
                    # depends on dep_param_locs has all predicate vars in scope.
                    preds_ok = True
                    for insn in insns:
                        if not (set(seq_inames) & set(insn.within_inames)):
                            continue
                        if not (set(dep_param_locs) & set(insn.within_inames)):
                            continue
                        avail = set(insn.within_inames) | arg_names
                        if not all(get_dependencies(c) <= avail for c in conds):
                            preds_ok = False
                            break
                    if not preds_ok:
                        widened_domains.append(dom)
                        continue
                    # Drop any unused parameters that are not in dom's original params
                    # except keep all non-loc original params.
                    widened_domains.append(widened_bset)
                    if conds:
                        for s_iname in seq_inames:
                            seq_extra_preds.setdefault(s_iname, []).extend(conds)
                    seq_changed = True
                except Exception:
                    widened_domains.append(dom)
            if seq_changed:
                if seq_extra_preds:
                    new_insns = []
                    for insn in insns:
                        add_c = [
                            c
                            for s_iname, conds in seq_extra_preds.items()
                            if s_iname in insn.within_inames
                            for c in conds
                            if get_dependencies(c)
                            <= (set(insn.within_inames) | arg_names)
                        ]
                        if add_c:
                            insn = insn.copy(
                                predicates=insn.predicates | frozenset(add_c)
                            )
                        new_insns.append(insn)
                    insns = new_insns
                entry = with_domains(
                    entry, widened_domains, instructions=insns
                )
                kernel = kernel.with_kernel(entry)

    # Pass 2: replicate private-only instructions onto missing local axes.
    wg_size: dict[int, int] = {}
    can_replicate = True
    for iname, ax in local_axes.items():
        bnds = _const_local_bounds(iname)
        if bnds is None or bnds[0] != 0:
            can_replicate = False
            break
        wg_size[ax] = max(wg_size.get(ax, 0), bnds[1])

    private_temps = {
        name
        for name, tv in entry.temporary_variables.items()
        if tv.address_space == lp.AddressSpace.PRIVATE
    }

    def _priv_only(insn: Any) -> bool:
        assignees = insn.assignee_var_names()
        if not assignees:
            return False
        return all(v in private_temps for v in assignees)

    def _replicated_global_commit(insn: Any) -> bool:
        if not has_local_temps or not (insn.read_dependency_names() & private_temps):
            return False
        assignees = insn.assignee_var_names()
        if not assignees:
            return False
        return all(
            (v in entry.arg_dict and isinstance(entry.arg_dict[v], lp.ArrayArg))
            or (
                v in entry.temporary_variables
                and entry.temporary_variables[v].address_space
                == lp.AddressSpace.GLOBAL
            )
            for v in assignees
        )

    need_rep: list[tuple[int, set[int], bool]] = []
    if can_replicate and wg_size:
        for idx_i, insn in enumerate(entry.instructions):
            used = {
                local_axes[n]
                for n in (set(insn.within_inames) | set(insn.reduction_inames()))
                if n in local_axes
            }
            missing_ax = set(wg_size) - used
            if not missing_ax:
                continue
            if _priv_only(insn):
                need_rep.append((idx_i, missing_ax, False))
            elif _replicated_global_commit(insn):
                need_rep.append((idx_i, missing_ax, True))
            else:
                need_rep = []
                break
    if need_rep:
        vng = entry.get_var_name_generator()
        rep_inames: dict[int, str] = {}
        rep_domains: list[Any] = []
        for ax in sorted({ax for _, axes, _ in need_rep for ax in axes}):
            rname = vng(f"_rep_l{ax}")
            rep_inames[ax] = rname
            rep_domains.append(
                isl.BasicSet(f"{{ [{rname}] : 0 <= {rname} < {wg_size[ax]} }}")
            )
        rep_map = {
            idx_i: (axes, lane0_only) for idx_i, axes, lane0_only in need_rep
        }
        new_insns = []
        extra_silenced: set[str] = set()
        for idx_i, insn in enumerate(entry.instructions):
            entry_rep = rep_map.get(idx_i)
            if entry_rep is not None:
                missing_ax, lane0_only = entry_rep
                extra_inames = frozenset(rep_inames[ax] for ax in missing_ax)
                if lane0_only:
                    lane0_preds = frozenset(
                        prim.Comparison(prim.Variable(rep_inames[ax]), "==", 0)
                        for ax in sorted(missing_ax)
                    )
                    insn = insn.copy(
                        within_inames=insn.within_inames | extra_inames,
                        predicates=insn.predicates | lane0_preds,
                    )
                    extra_silenced.add(f"write_race({insn.id})")
                else:
                    insn = insn.copy(within_inames=insn.within_inames | extra_inames)
            new_insns.append(insn)
        entry = with_domains(
            entry,
            [*domains_of(entry), *rep_domains],
            instructions=new_insns,
            silenced_warnings=entry.silenced_warnings | frozenset(extra_silenced),
        )
        kernel = kernel.with_kernel(entry)
        kernel = lp.tag_inames(
            kernel, {rname: f"l.{ax}" for ax, rname in rep_inames.items()}
        )

    # Detach any independent sibling domains whose shared ancestor would
    # otherwise branch Loopy's domain tree after split/tag/local-prep.
    from loopty.backends.lower import _detach_branching_domains

    entry = kernel.default_entrypoint
    raw_doms = [as_isl_set(d) for d in entry.domains]
    detached = _detach_branching_domains(raw_doms, entry.instructions)
    if detached is not raw_doms:
        bdoms = [
            d.get_basic_sets()[0] if d.n_basic_set() == 1 else d.simple_hull()
            for d in detached
        ]
        kernel = kernel.with_kernel(with_domains(entry, bdoms))

    return shrink_private_axes(kernel)
