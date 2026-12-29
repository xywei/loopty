"""Shared ISL domain, tag, and helper utilities for schedule buildability checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.schedule.dependences import _grid_axis
from loopty.schedule.records import _Draft, _loopy_tag
from loopty.schedule.transforms import _as_set

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")

_flow: Any = _lazy_module("loopty.ir.flow", globals(), "_flow")
_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


def as_isl(obj: Any) -> Any:
    return _named.as_isl(obj)


def domains_of(entry: Any) -> Any:
    return _named.domains_of(entry)


def guarded_domain(entry: Any, inames: Any, predicates: Any) -> Any:
    return _named.guarded_domain(entry, inames, predicates)


def with_domains(entry: Any, domains: Any, **kwargs: Any) -> Any:
    return _named.with_domains(entry, domains, **kwargs)


def _data_dependent_in(
    domain: isl.Set, inames: Sequence[str], known: set[str]
) -> set[str]:
    """The inames of one domain whose bound comes from data."""
    params = list(domain.get_var_names(isl.dim_type.param))
    positions = [k for k, name in enumerate(params) if name not in known]
    if not positions:
        return set()
    out: set[str] = set()
    for position in range(min(domain.dim(isl.dim_type.set), len(inames))):
        if any(_flow.bounds_dimension(domain, position, param) for param in positions):
            out.add(inames[position])
    return out


def data_dependent_inames(
    term: Term, reduction_inames: Mapping[str, Sequence[str]] | None = None
) -> frozenset[str]:
    """Loop variables whose extent is read out of an array."""
    from loopty.ir.term import ArrType

    sizes = set(term.sizes) | {
        name for name, typ in term.params if not isinstance(typ, ArrType)
    }
    renamed = reduction_inames or {}
    out: set[str] = set()
    for stmt in term.stmts:
        out |= _data_dependent_in(stmt.domain, stmt.inames, sizes)
        from loopty.schedule.records import _reduction_nesting_of

        nesting = _reduction_nesting_of(stmt.expr)
        for position, (reduction, enclosing) in enumerate(nesting):
            names = renamed.get(f"{stmt.id}:{position}", reduction.inames)
            loops = {
                binder for k in enclosing for binder in nesting[k][0].inames
            }
            out |= _data_dependent_in(
                reduction.domain,
                (*stmt.inames, *names),
                sizes | set(stmt.inames) | loops,
            )
    return frozenset(out)


def _hardware_axis(tag: Any) -> bool:
    """Is ``tag`` a group or a local axis (``g.*``, ``l.*``), as loopy reads it?"""
    from loopy.kernel.data import GroupInameTag, LocalInameTagBase

    return isinstance(_loopy_tag(tag), GroupInameTag | LocalInameTagBase)


def _concurrent(tag: Any) -> bool:
    """Is ``tag`` one of loopy's concurrent tags: a hardware axis, ilp or vec?"""
    from loopy.kernel.data import ConcurrentTag

    return isinstance(_loopy_tag(tag), ConcurrentTag)


def _tags_text(draft: _Draft, names: Iterable[str]) -> str:
    """``tag(spmv.j.inner, 'l.0')``: the tags of loops, as the steps wrote them."""
    return ", ".join(
        f"tag({draft.show(name)}, {draft.tags[name]!r})" for name in names
    )


def _shown_tag(draft: _Draft, name: str, tag: Any) -> str:
    """The tag on a loop as the schedule was given it (``ilp``, not ``ilp.unr``)."""
    return draft.tags.get(name, str(tag))


def _kernel_tags(draft: _Draft) -> dict[str, tuple[Any, ...]]:
    """The tags of every loop of the draft's kernel, as loopy holds them."""
    entry = draft.kernel.default_entrypoint
    return {
        name: tuple(iname.tags)
        for name, iname in sorted(entry.inames.items())
        if iname.tags
    }


def _replicate_row_lengths(kernel: Any, initializers: Mapping[str, str]) -> Any:
    """Give each hardware owner its copy of an invariant, private row length."""
    if not initializers:
        return kernel
    entry = kernel.default_entrypoint
    temp = dict(entry.temporary_variables)
    written = entry.get_written_variables()
    hardware = {
        name: axis
        for name, iname in entry.inames.items()
        for tag in iname.tags
        if (axis := _grid_axis(tag, name)) is not None
    }
    if not hardware:
        return kernel
    replacements = {}
    for param, iid in initializers.items():
        writer = entry.id_to_insn.get(iid)
        variable = temp.get(param)
        if (
            not isinstance(writer, lp.Assignment)
            or variable is None
            or entry.writer_map().get(param) != {iid}
            or writer.assignee != prim.Variable(param)
            or variable.shape != ()
            or variable.address_space not in (lp.auto, lp.AddressSpace.PRIVATE)
            or writer.predicates
            or writer.read_dependency_names() & written
        ):
            continue
        bounded = {
            name
            for domain in domains_of(entry)
            if param in domain.get_var_names(isl.dim_type.param)
            for name in domain.get_var_names(isl.dim_type.set)
        }
        users = [
            insn
            for insn in entry.instructions
            if insn.id != iid
            and (
                iid in insn.depends_on
                or param in insn.read_dependency_names()
                or bounded.intersection(insn.within_inames)
                or bounded.intersection(insn.reduction_inames())
            )
        ]
        if not users:
            continue
        shared = frozenset.intersection(*(insn.within_inames for insn in users))
        owned = {hardware[n] for n in writer.within_inames if n in hardware}
        add = set()
        candidates = sorted((shared & hardware.keys()) - writer.within_inames)
        while True:
            grew = False
            for name in candidates:
                if name in add or hardware[name] in owned:
                    continue
                domain = as_isl(entry.domains[entry.get_home_domain_index(name)])
                enclosing = set(domain.get_var_names(isl.dim_type.param))
                if (
                    enclosing & temp.keys()
                    or not (enclosing & entry.inames.keys())
                    <= (writer.within_inames | add)
                ):
                    continue
                add.add(name)
                owned.add(hardware[name])
                grew = True
            if not grew:
                break
        if add:
            replacements[iid] = writer.copy(within_inames=writer.within_inames | add)
            temp[param] = variable.copy(address_space=lp.AddressSpace.PRIVATE)
    if not replacements:
        return kernel
    return kernel.with_kernel(
        entry.copy(
            instructions=[
                replacements.get(insn.id, insn) for insn in entry.instructions
            ],
            temporary_variables=temp,
        )
    )


def _full_simd_lanes(entry, iname, width):
    """Each active outer point must execute all lanes of the requested split."""
    dim = isl.dim_type.set
    for insn in entry.instructions:
        loops = insn.within_inames | insn.reduction_inames()
        if iname not in loops:
            continue
        domain = guarded_domain(entry, loops, insn.predicates)
        if domain is None:
            return False
        domain = as_isl(domain)
        axis = domain.find_dim_by_name(dim, iname)
        contexts = domain.project_out(dim, axis, 1)
        whole = contexts.insert_dims(dim, axis, 1).set_dim_name(dim, axis, iname)
        whole = whole.lower_bound_val(dim, axis, 0).upper_bound_val(
            dim, axis, width - 1
        )
        if not domain.is_equal(whole):
            return False
    return True


def _last_iteration_apart(kernel: Any, iname: str) -> Any | None:
    """``kernel`` with code of its own for the last iteration of a loop.

    ``None`` where loopy cannot write it: it needs one expression for each bound.
    """
    if kernel is None:
        return None
    entry = kernel.default_entrypoint
    bounds = entry.get_iname_bounds(iname)
    for bound in (
        as_isl(bounds.lower_bound_pw_aff), as_isl(bounds.upper_bound_pw_aff)
    ):
        if len(bound.coalesce().get_pieces()) != 1:
            return None
    slabs = type(entry.iname_slab_increments)(
        {**entry.iname_slab_increments, iname: (0, 1)}
    )
    return kernel.with_kernel(entry.copy(iname_slab_increments=slabs))


def _detach_independent_params(kernel: Any, order: Sequence[str]) -> Any:
    """Drop redundant outer iname parameters from child domains when reordered."""
    if kernel is None:
        return None
    entry = kernel.default_entrypoint
    rank = {name: pos for pos, name in enumerate(order)}
    all_inames = set(entry.all_inames())
    domains = domains_of(entry)
    parents = entry.parents_per_domain()
    changed = False
    new_domains = list(domains)
    for dom_idx, dom in enumerate(domains):
        parent_idx = parents[dom_idx]
        if parent_idx is None:
            continue
        set_names = list(dom.get_var_names(isl.dim_type.set))
        if not set_names:
            continue
        set_ranks = [rank[n] for n in set_names if n in rank]
        if not set_ranks:
            continue
        earliest = min(set_ranks)
        param_names = list(dom.get_var_names(isl.dim_type.param))
        parent_set_vars: set[str] = set()
        cur_p: int | None = parent_idx
        while cur_p is not None:
            parent_set_vars.update(domains[cur_p].get_var_names(isl.dim_type.set))
            cur_p = parents[cur_p]
        if not any(
            p in rank and rank[p] > earliest for p in parent_set_vars
        ):
            continue
        anc_set: isl.Set | None = None
        cur: int | None = parent_idx
        while cur is not None:
            anc = _as_set(domains[cur])
            n_set = anc.dim(isl.dim_type.set)
            if n_set > 0:
                anc = anc.move_dims(
                    isl.dim_type.param,
                    anc.dim(isl.dim_type.param),
                    isl.dim_type.set,
                    0,
                    n_set,
                )
            if anc_set is None:
                anc_set = anc
            else:
                anc_set, anc = isl.align_two(anc_set, anc)
                anc_set = anc_set.intersect(anc)
            cur = parents[cur]
        if anc_set is None:
            continue
        dom_set = _as_set(dom)
        anc_in_dom = anc_set.align_params(dom_set.get_space())
        anc_full = anc_in_dom.insert_dims(
            isl.dim_type.set, 0, dom_set.dim(isl.dim_type.set)
        )
        for s_i, s_name in enumerate(set_names):
            anc_full = anc_full.set_dim_name(isl.dim_type.set, s_i, s_name)
        anc_full, dom_aligned = isl.align_two(anc_full, dom_set)
        stripped = dom_aligned.gist(anc_full).coalesce()
        removable = [
            p
            for p in param_names
            if p in all_inames
            and (p_pos := stripped.find_dim_by_name(isl.dim_type.param, p)) >= 0
            and not stripped.involves_dims(isl.dim_type.param, p_pos, 1)
        ]
        if not removable:
            continue
        reduced = stripped
        for p in sorted(
            removable,
            key=lambda name: reduced.find_dim_by_name(isl.dim_type.param, name),
            reverse=True,
        ):
            p_pos = reduced.find_dim_by_name(isl.dim_type.param, p)
            if p_pos >= 0:
                reduced = reduced.remove_dims(isl.dim_type.param, p_pos, 1)
        reduced = reduced.coalesce()
        if reduced.n_basic_set() != 1:
            continue
        (reduced_bset,) = reduced.get_basic_sets()
        lhs = (
            _as_set(reduced_bset)
            .align_params(anc_full.get_space())
            .intersect(anc_full)
        )
        rhs = dom_aligned.intersect(anc_full)
        if not lhs.is_equal(rhs):
            continue
        new_domains[dom_idx] = reduced_bset
        changed = True
    if not changed:
        return kernel
    return kernel.with_kernel(with_domains(entry, new_domains))
