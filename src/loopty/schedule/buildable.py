"""Target buildability, axis, unroll, SIMD, and privatization checks."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.schedule.dependences import _grid_axis
from loopty.schedule.helpers import (
    _joined,
    parallel_tag,
)
from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.records import _C_TARGETS, _GPU_TARGETS, _Draft, _loopy_tag
from loopty.schedule.space import _codegen_nests, _Layout
from loopty.schedule.transforms import (
    _as_set,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
from loopty.ir.expr import (
    ADD_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

_flow: Any = _lazy_module("loopty.ir.flow", globals(), "_flow")
_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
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


def _statement_of(draft: _Draft, insn_id: str) -> str | None:
    """The term statement an instruction of the kernel is, or computes a sum of."""
    statements = {_lower._sanitize(stmt_id): stmt_id for stmt_id in draft.coords}
    statement = statements.get(insn_id)
    if statement is None:
        statement = draft.sum_statements.get(insn_id)
    return statement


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


def _instruction_text(draft: _Draft, insn_id: str) -> str:
    """An instruction of the kernel, in the words of the term."""
    statement = _statement_of(draft, insn_id)
    if statement is not None:
        return f"the statement {draft.show_stmt(statement)}"
    return f"the instruction {insn_id}, which reads the length of a ragged row,"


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


def _materialize_scoped_temps(
    kernel: Any, term: Term, memory_overrides: Mapping[str, str]
) -> Any:
    """Update OpenCL address space and bounded shapes for ``ScopedTemp`` arrays."""
    if kernel is None or not term.scoped_temporaries:
        return kernel
    from loopty.backends.backend import bounded_extents

    entry = kernel.default_entrypoint
    assumptions = entry.assumptions
    temps = dict(entry.temporary_variables)
    changed = False
    for st in term.scoped_temporaries:
        tv = temps.get(st.name)
        if tv is None:
            continue
        mem = memory_overrides.get(st.name, st.memory)
        space = (
            lp.AddressSpace.LOCAL if mem == "local" else lp.AddressSpace.PRIVATE
        )
        new_shape = tv.shape
        if any(not isinstance(ext, int) for ext in st.typ.axes):
            bounded = bounded_extents(assumptions, st.typ.axes)
            if bounded is not None:
                new_shape = bounded
        else:
            new_shape = tuple(max(1, int(ext)) for ext in st.typ.axes)
        if tv.address_space != space or tv.shape != new_shape:
            temps[st.name] = tv.copy(address_space=space, shape=new_shape)
            changed = True
    if not changed:
        return kernel
    return kernel.with_kernel(entry.copy(temporary_variables=temps))


def _scoped_opencl_reason(kernel: Any, term: Term) -> str | None:
    """Return why an OpenCL ``ScopedTemp`` cannot be built yet, or ``None``."""
    if kernel is None or not term.scoped_temporaries:
        return None
    from loopy.types import AtomicType

    entry = kernel.default_entrypoint
    touched: set[str] = set()
    for insn in entry.instructions:
        touched |= insn.dependency_names()
        touched |= set(insn.assignee_var_names())
    for st in term.scoped_temporaries:
        if st.name not in touched:
            continue
        tv = entry.temporary_variables.get(st.name)
        if tv is None:
            continue
        if tv.address_space not in (lp.AddressSpace.PRIVATE, lp.AddressSpace.LOCAL):
            continue
        if tv.address_space == lp.AddressSpace.PRIVATE and isinstance(
            tv.dtype, AtomicType
        ):
            return (
                f"the scratch array {st.name!r} is private to each work item, and "
                "an atomic update needs global or local memory. No other work item "
                "can update it: leave out atomic(), or move it with "
                "set_memory(..., 'local')"
            )
        if any(not isinstance(ext, int) for ext in (tv.shape or ())):
            space_name = (
                "local" if tv.address_space == lp.AddressSpace.LOCAL else "private"
            )
            return (
                f"OpenCL {space_name} scratch array {st.name!r} has symbolic "
                f"shape {tv.shape} without a finite constant bound; use "
                "Const[int] or schedule.assume(... <= MAX)"
            )
    return None


def _unbuildable_reason(
    draft: _Draft, *, code_kernel: Any = None
) -> str | None:
    """Why loopy could not generate code for this draft, or ``None``."""
    reason = _ragged_reason(draft)
    if reason is not None:
        return reason
    hardware = {name for name, tag in draft.tags.items() if _hardware_axis(tag)}
    nested = sorted(
        name
        for name in hardware
        if draft.reductions.get(name) in draft.nested_in
    )
    if nested:
        names = ", ".join(map(draft.show, nested))
        outer = draft.nested_in[draft.reductions[nested[0]]]
        around = ", ".join(
            draft.show(name)
            for name in sorted(
                name for name, key in draft.reductions.items() if key == outer
            )
        )
        return (
            f"the parallel tag on {names} puts a hardware axis on a reduction "
            f"nested in the reduction over {around}, and loopy cannot generate "
            "code for it: the enclosing reduction's accumulator is set and "
            f"updated outside the loop over {names}, by instructions that do "
            "not run on its axis. Put the axis on the enclosing reduction, or "
            "on a loop of the statement, instead"
        )
    by_reduction: dict[str, list[str]] = {}
    for iname, key in draft.reductions.items():
        by_reduction.setdefault(key, []).append(iname)
    for key, inames in sorted(by_reduction.items()):
        reason = _reduction_reason(draft, key, inames)
        if reason is not None:
            return reason
    for key, inames in sorted(by_reduction.items()):
        reason = _extent_reason(draft, key, inames)
        if reason is not None:
            return reason
    for check in (
        _axis_reason,
        _unroll_reason,
        _privatized_reason,
        _vectorize_stride_reason,
        _vectorize_guard_reason,
        _sum_place_reason,
    ):
        reason = check(draft)
        if reason is not None:
            return reason
    reason = _nest_reason(draft, code_kernel=code_kernel)
    if reason is not None:
        return reason
    for check in (_atomic_reason, _target_reason):
        reason = check(draft)
        if reason is not None:
            return reason
    return None


def _ragged_reason(draft: _Draft) -> str | None:
    """A concurrent loop in a domain whose extent is read out of an array."""
    concurrent = {name for name, tag in draft.tags.items() if _concurrent(tag)}
    inside = sorted(concurrent & draft.data_dependent)
    if inside:
        names = ", ".join(draft.show(name) for name in inside)
        if all(_hardware_axis(draft.tags[name]) for name in inside):
            return (
                f"the parallel tag on {names} sits inside a loop whose bound "
                "comes from an array (a ragged fiber), and loopy will not put "
                "a hardware axis in a domain with a data-dependent parameter. "
                "Parallelize an enclosing loop with a size known at launch "
                "instead, such as the rows of a CSR product"
            )
        tags = _tags_text(draft, inside)
        return (
            f"{tags} makes a loop inside a ragged fiber concurrent, "
            "and loopy will not run a concurrent loop (a hardware axis, ilp or "
            "vec) in a domain with a data-dependent parameter, which the "
            "fiber's is: its bound comes from an array. Leave the fiber's loop "
            "sequential, and put an enclosing loop with a size known at launch "
            "on a hardware axis instead, such as the rows of a CSR product"
        )
    if draft.kernel is None or not draft.tags:
        return None
    entry = draft.kernel.default_entrypoint
    temporaries = set(entry.temporary_variables)
    tags = _kernel_tags(draft)
    for domain in domains_of(entry):
        if not set(domain.get_var_names(isl.dim_type.param)) & temporaries:
            continue
        loops = [
            name
            for name in domain.get_var_names(isl.dim_type.set)
            if any(_concurrent(tag) for tag in tags.get(name, ()))
        ]
        if not loops:
            continue
        name = loops[0]
        fibers = [
            other
            for other in domain.get_var_names(isl.dim_type.set)
            if other != name and other in draft.data_dependent
        ]
        beside = (
            f", beside the ragged fiber {draft.show(fibers[0])}" if fibers else ""
        )
        shown = _shown_tag(
            draft, name, next(tag for tag in tags[name] if _concurrent(tag))
        )
        loop = draft.show(name)
        return (
            f"tag({loop}, {shown!r}) makes the loop {loop} concurrent, and "
            f"loopy defines {loop} in one domain with the length of a ragged "
            f"row{beside}, which is read out of an array inside the row's "
            "loop; loopy will not run a concurrent loop (a hardware axis, ilp "
            "or vec) in a domain with a data-dependent parameter. Put the axis "
            f"on the row's loop or one outside it instead, or leave {loop} "
            "sequential"
        )
    return None


def _reduction_role(tag: str | None) -> str:
    """How loopy realizes a reduction over a loop with this tag."""
    from loopy.kernel.data import (
        ConcurrentTag,
        LocalInameTagBase,
        UnrolledIlpTag,
        UnrollTag,
    )

    parsed = _loopy_tag(tag)
    if isinstance(parsed, UnrolledIlpTag):
        return "ilp"
    if isinstance(parsed, UnrollTag):
        return "unrolled"
    if isinstance(parsed, LocalInameTagBase):
        return "local"
    if isinstance(parsed, ConcurrentTag):
        return "refused"
    return "sequential"


def _reduction_reason(draft: _Draft, key: str, inames: Sequence[str]) -> str | None:
    """Why loopy would refuse to realize one reduction, or ``None``."""
    accumulated = draft.show_array(draft.reduction_info.get(key, (key, ""))[0])
    show = draft.show
    roles = {name: _reduction_role(draft.tags.get(name)) for name in inames}
    local = sorted(name for name, role in roles.items() if role == "local")
    sequential = sorted(
        name
        for name, role in roles.items()
        if role in ("sequential", "unrolled", "ilp")
    )
    refused = sorted(name for name, role in roles.items() if role == "refused")
    privatized = sorted(name for name, role in roles.items() if role == "ilp")
    if local and sequential:
        unrolled = [n for n in sequential if roles[n] in ("unrolled", "ilp")]
        how = (
            f" (loopy unrolls {', '.join(map(show, unrolled))}, which is a "
            "sequence)"
            if unrolled
            else ""
        )
        return (
            f"the reduction into {accumulated} runs over "
            f"{', '.join(map(show, local))} in parallel and "
            f"{', '.join(map(show, sequential))} in sequence{how}, and "
            "loopy generates code only for a reduction whose inames are all one "
            "or all the other. loopty has no split_reduction transform to offer "
            "as the remedy"
        )
    if len(local) > 1:
        return (
            f"the reduction into {accumulated} runs over "
            f"{', '.join(map(show, local))} on "
            f"{len(local)} local axes, and loopy sums a reduction across one "
            "local axis at most, and only when that axis is the whole of it. "
            "loopty has no split_reduction transform to offer as the remedy"
        )
    if refused:
        tags = ", ".join(f"{show(name)} on {draft.tags[name]!r}" for name in refused)
        return (
            f"the reduction into {accumulated} runs over {tags}, and loopy "
            "runs a reduction in parallel only across the work items of a "
            "group, on a local axis (l.*): a group axis, ilp.seq or vec on the "
            "loop of a reduction is refused. Put it on a local axis instead, or "
            "put the axis on a loop of the statement"
        )
    if privatized:
        return (
            f"the reduction into {accumulated} runs over "
            f"{', '.join(map(show, privatized))} "
            "on an ilp axis, and loopy privatizes the accumulator along it and "
            "then accepts or refuses the instruction that initializes it outside "
            "the loop depending on Python's string hash seed, so the code cannot "
            "be counted on. Tag it unr instead, which unrolls the sum in order"
        )
    return None


def _extent_reason(draft: _Draft, key: str, inames: Sequence[str]) -> str | None:
    """A reduction on a local axis whose partial sums loopy cannot size."""
    if draft.kernel is None or not draft.tags:
        return None
    local = [n for n in inames if _reduction_role(draft.tags.get(n)) == "local"]
    if not local:
        return None
    statement = key.rsplit(":", 1)[0]
    around = [
        name
        for name in draft.coords.get(statement, ())
        if _reduction_role(draft.tags.get(name)) == "local"
    ]
    accumulated = draft.show_array(draft.reduction_info.get(key, (key, ""))[0])
    for name in (*local, *around):
        extent = _unbounded_extent(draft.kernel, name)
        if extent is None:
            continue
        loop = draft.show(name)
        whose = (
            f"the reduction into {accumulated} runs over {loop} on a local axis"
            if name in local
            else f"the reduction into {accumulated} runs on a local axis inside "
            f"the loop {loop}, which is on a local axis too"
        )
        return (
            f"{whose}, and loopy sums such a reduction in local memory, in an "
            "array with a cell per work item whose shape has to be a number "
            f"when the code is generated; the extent of {loop} is {extent}, "
            "which no number bounds while the sizes it names are free. Declare "
            "that extent as a number (Fin[8] rather than Fin[n]), or run the "
            "reduction in sequence"
        )
    return None


def _unbounded_extent(kernel: Any, iname: str) -> str | None:
    """The extent of ``iname`` when it has no numeric maximum, or ``None``."""
    from loopy.diagnostic import StaticValueFindingError

    from loopty.verify.isl_bridge import pw_aff_to_expr, static_max_of_pw_aff

    size = kernel.default_entrypoint.get_iname_bounds(iname).size
    try:
        static_max_of_pw_aff(size, constants_only=True)
    except StaticValueFindingError:
        try:
            return f"at most {pw_aff_to_expr(size)}"
        except Exception:  # noqa: BLE001 - a piecewise extent is shown as isl has it
            return f"at most {size}"
    return None


def _enclosing_loops(
    kernel: Any, show: Any = lambda name: name
) -> dict[str, dict[str, str]]:
    """For each loop of ``kernel``, the loops loopy nests it inside, and why."""
    from loopy.schedule import find_loop_nest_around_map

    entry = kernel.default_entrypoint
    direct = find_loop_nest_around_map(entry)
    named: dict[str, set[str]] = {}
    for domain in domains_of(entry):
        params = set(domain.get_var_names(isl.dim_type.param))
        for name in domain.get_var_names(isl.dim_type.set):
            named.setdefault(name, set()).update(params)
    insns = entry.iname_to_insns()

    def why(inner: str, outer: str) -> str:
        if outer in named.get(inner, ()):
            return (
                f"the domain of {show(inner)} names {show(outer)}, as a ragged "
                "fiber's names its row"
            )
        others = ", ".join(sorted(insns[outer] - insns[inner]))
        return (
            f"{show(outer)} runs every instruction {show(inner)} runs, and "
            f"{others} as well"
        )

    out: dict[str, dict[str, str]] = {}
    for name in sorted(direct):
        reached: dict[str, str] = {}
        pending = [(outer, why(name, outer)) for outer in sorted(direct[name])]
        while pending:
            current, reason = pending.pop(0)
            if current in reached:
                continue
            reached[current] = reason
            pending.extend(
                (
                    outer,
                    f"{reason}, and {show(current)} is nested in {show(outer)} "
                    "in turn",
                )
                for outer in sorted(direct.get(current, ()))
            )
        out[name] = reached
    return out


def _privatizing(tag: Any) -> bool:
    """Does loopy keep a sum's accumulator per iteration of a loop so tagged?"""
    from loopy.kernel.data import IlpBaseTag

    if not tag:
        return False
    return _hardware_axis(tag) or isinstance(_loopy_tag(tag), IlpBaseTag)


def _sum_place_reason(draft: _Draft) -> str | None:
    """A loop of a sum outside a statement loop loopy runs in sequence, or ``None``."""
    for name, placed in sorted(draft.outside.items()):
        if not placed:
            continue
        key = draft.reductions.get(name)
        if key is None:
            continue
        stmt_id = key.rsplit(":", 1)[0]
        show = draft.show
        stmt = draft.show_stmt(stmt_id)
        loops = ", ".join(map(show, draft.sums.get(key, (name,))))
        tag = draft.tags.get(name)
        if tag is not None and parallel_tag(tag):
            return (
                f"the loop {show(name)} of the sum over {loops} in {stmt} is "
                f"tagged {tag!r} and ordered outside "
                f"{', '.join(map(show, sorted(placed)))}, "
                "and loopy realizes a concurrent loop of a sum where it realizes "
                "the sum, inside every loop of its statement. Leave it in "
                "sequence, or name the statement's loops before it"
            )
        sequential = sorted(
            loop for loop in placed if not _privatizing(draft.tags.get(loop, ""))
        )
        if sequential:
            shown = ", ".join(map(show, sequential))
            first = show(sequential[0])
            return (
                f"the loop {show(name)} of the sum over {loops} in {stmt} is "
                f"ordered outside {shown}, which runs in sequence: loopy keeps "
                "one accumulator for the sum, so it would run the sum inside "
                f"every loop of {stmt} anyway, in another order than the one "
                f"this schedule's facts were checked for. Tag {first} 'ilp', "
                f"tag({first}, 'ilp'), which gives each of its iterations an "
                "accumulator of its own, or on a device put it on a hardware "
                f"axis, tag({first}, 'l.0')"
            )
    return None


def _sum_priorities(draft: _Draft) -> list[tuple[str, ...]]:
    """The loop priorities that run each sum's loops where the schedule says."""
    out: list[tuple[str, ...]] = []
    for loops in draft.sums.values():
        sequential = tuple(
            name for name in loops if not parallel_tag(draft.tags.get(name, ""))
        )
        if len(sequential) > 1:
            out.append(sequential)
    for name, placed in sorted(draft.outside.items()):
        if parallel_tag(draft.tags.get(name, "")):
            continue
        out.extend(
            (name, loop)
            for loop in sorted(placed)
            if not _hardware_axis(draft.tags.get(loop) or "for")
        )
    return out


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


def _nest_reason(draft: _Draft, *, code_kernel: Any = None) -> str | None:
    """A loop ordered outside a loop loopy nests it inside, or ``None``."""
    if draft.kernel is None:
        return None
    show = draft.show
    around = _enclosing_loops(
        code_kernel if code_kernel is not None else draft.kernel, show
    )
    layout = _Layout(stmt_ids=tuple(draft.coords), coords=dict(draft.coords))
    for nest in (*_codegen_nests(layout, draft).values(), *_sum_priorities(draft)):
        for position, loop in enumerate(nest):
            for inner in nest[position + 1 :]:
                why = around.get(loop, {}).get(inner)
                if why is None:
                    continue
                outer_shown, inner_shown = show(loop), show(inner)
                return (
                    f"the loop {outer_shown} is ordered outside {inner_shown}, "
                    f"but loopy nests it inside {inner_shown}: {why}. So loopy "
                    "cannot run the order that was checked: it would drop the "
                    "loop priority and run a nest of its own choosing, which "
                    f"the cast facts say nothing about. Order {inner_shown} "
                    f"outside {outer_shown}, as "
                    f"interchange({inner_shown}, {outer_shown}) does"
                )
    return None


def _axis_reason(draft: _Draft) -> str | None:
    """A hardware axis loopy will not assign as the schedule asks, or ``None``."""
    if draft.kernel is None or not draft.tags:
        return None
    from loopy.kernel.data import (
        AutoLocalInameTagBase,
        GroupInameTag,
        LocalInameTag,
        UniqueInameTag,
        VectorizeTag,
    )

    entry = draft.kernel.default_entrypoint
    tags = _kernel_tags(draft)

    auto = sorted(
        name
        for name, found in tags.items()
        if any(isinstance(tag, AutoLocalInameTagBase) for tag in found)
    )
    if auto:
        return (
            f"the tag l.auto on {', '.join(map(draft.show, auto))} asks loopy to "
            "choose a local "
            "axis, and loopy chooses one only inside its own transforms "
            "(precompute, buffer_array); a kernel that still has one is "
            "refused when loopy prepares it for code generation. Name the "
            "axis, as l.0 does"
        )

    order = {name: k for k, name in enumerate(draft.order)}

    def nest_order(name: str) -> tuple[int, str]:
        return (order.get(name, len(order)), name)

    for insn in entry.instructions:
        summed = set(insn.reduction_inames())
        loops = sorted(set(insn.within_inames) | summed, key=nest_order)
        seen: dict[Any, str] = {}
        for name in loops:
            for tag in tags.get(name, ()):
                if not isinstance(tag, UniqueInameTag):
                    continue
                first = seen.setdefault(tag.key, name)
                if first == name:
                    continue
                shown = _shown_tag(draft, name, tag)
                what = _instruction_text(draft, insn.id)
                rule = (
                    "loopy vectorizes one loop of an instruction at most"
                    if isinstance(tag, VectorizeTag)
                    else "loopy runs one loop of an instruction on each hardware "
                    "axis"
                )
                why = (
                    "; the loop of a sum is one of its statement's, because "
                    "the sum runs inside the statement's loops"
                    if {first, name} & summed
                    else ""
                )
                return (
                    f"{what} runs in two loops tagged {shown}, {draft.show(first)} "
                    f"and {draft.show(name)}, and {rule}{why}. Put one of the two "
                    "on another axis, or leave it sequential"
                )

    grid_tags = (GroupInameTag, LocalInameTag)

    def axes(names: Iterable[str]) -> set[Any]:
        return {
            tag.key
            for name in names
            for tag in tags.get(name, ())
            if isinstance(tag, grid_tags)
        }

    grid: dict[Any, tuple[Any, str]] = {}
    for name in sorted(tags, key=nest_order):
        for tag in tags[name]:
            if isinstance(tag, grid_tags):
                grid.setdefault(tag.key, (tag, name))
    has_local_temps = any(
        tv.address_space == lp.AddressSpace.LOCAL
        for tv in entry.temporary_variables.values()
    )
    private_temps = {
        name
        for name, tv in entry.temporary_variables.items()
        if tv.address_space == lp.AddressSpace.PRIVATE
    }

    def _is_private_only(insn: Any) -> bool:
        assignees = insn.assignee_var_names()
        if not assignees:
            return False
        return all(v in private_temps for v in assignees)

    def _is_replicated_global_commit(insn: Any) -> bool:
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

    def _local_axis_constant(axis_num: int) -> bool:
        from loopy.diagnostic import StaticValueFindingError

        from loopty.verify.isl_bridge import static_max_of_pw_aff

        for iname, itags in tags.items():
            if not any(
                isinstance(t, LocalInameTag) and t.axis == axis_num for t in itags
            ):
                continue
            try:
                width = entry.get_constant_iname_length(iname)
                if isinstance(width, int) and width >= 1:
                    return True
            except (StaticValueFindingError, Exception):
                try:
                    max_aff = static_max_of_pw_aff(
                        entry.get_iname_bounds(iname).size, constants_only=True
                    )
                    max_val = max_aff.get_constant_val()
                    if max_val.is_int() and int(max_val.to_python()) >= 1:
                        return True
                except Exception:
                    pass
        return False

    for insn in entry.instructions:
        base = set(insn.within_inames)
        sums: dict[str, list[str]] = {}
        for name in sorted(insn.reduction_inames(), key=nest_order):
            sums.setdefault(draft.reductions.get(name, name), []).append(name)
        what = _instruction_text(draft, insn.id)
        local = {
            name
            for names in sums.values()
            for name in names
            if any(isinstance(tag, LocalInameTag) for tag in tags.get(name, ()))
        }
        runs = [(what, None, base | local)]
        for key, names in sums.items():
            around: list[str] = []
            outer = draft.nested_in.get(key)
            while outer is not None:
                around.extend(sums.get(outer, ()))
                outer = draft.nested_in.get(outer)
            runs.append(
                (
                    f"the sum over {', '.join(map(draft.show, names))} in {what}",
                    names,
                    base | set(names) | set(around),
                )
            )
        statement = _statement_of(draft, insn.id)
        priv_replicable = statement is not None and (
            _is_private_only(insn) or _is_replicated_global_commit(insn)
        )
        for subject, over, loops in runs:
            missing = [key for key in grid if key not in axes(loops)]
            if not missing:
                continue
            if priv_replicable and all(
                isinstance(grid[key][0], LocalInameTag)
                and _local_axis_constant(grid[key][0].axis)
                for key in missing
            ):
                continue
            tag, loop = grid[missing[0]]
            kind = "group" if isinstance(tag, GroupInameTag) else "local"
            shown = _shown_tag(draft, loop, tag)
            why = (
                "loopy sets up and updates a sum's accumulator in instructions "
                "of their own, which run in the loops of the statement and of "
                "the sums around it, and it generates code only when every "
                "instruction of a kernel runs on every hardware axis the kernel "
                "uses"
                if over
                else "loopy generates code only when every instruction of a "
                "kernel runs on every hardware axis the kernel uses"
            )
            remedy = (
                f"put a loop of the statement {draft.show_stmt(statement)} on "
                f"{shown} as well"
                if statement is not None
                else "put the axis on the row's loop or one outside it"
            )
            return (
                f"{subject} runs in no loop on {shown}, the {kind} axis "
                f"{draft.show(loop)} is on: {why}. Leave {draft.show(loop)} "
                f"sequential, or {remedy}"
            )

    for kind, cls, letter in (
        ("group", GroupInameTag, "g"),
        ("local", LocalInameTag, "l"),
    ):
        numbers: dict[int, str] = {}
        for name in sorted(tags, key=nest_order):
            for tag in tags[name]:
                if isinstance(tag, cls):
                    numbers.setdefault(tag.axis, name)
        for axis in range(max(numbers, default=-1) + 1):
            if axis in numbers:
                continue
            above = min(number for number in numbers if number > axis)
            return (
                f"the loop {draft.show(numbers[above])} is on the {kind} axis "
                f"{letter}.{above}, and no loop of the kernel is on "
                f"{letter}.{axis}: loopy numbers the {kind} axes of a kernel "
                "from 0 up, with none left out. Use "
                f"{letter}.{axis} first"
            )
    shared: dict[Any, list[str]] = {}
    for name in sorted(tags, key=nest_order):
        for tag in tags[name]:
            if isinstance(tag, grid_tags):
                shared.setdefault(tag.key, []).append(name)
    for key, names in shared.items():
        if len(names) < 2:
            continue
        # loopy's own grid size (``get_grid_sizes_for_insn_ids_as_dicts``): the
        from loopy.diagnostic import StaticValueFindingError

        from loopty.verify.isl_bridge import as_isl, static_max_of_pw_aff

        tag = next(
            t for t in tags[names[0]] if isinstance(t, grid_tags) and t.key == key
        )
        # The maximum is taken in islpy; loopy main keeps bounds and assumptions
        largest = None
        try:
            for name in names:
                size = as_isl(entry.get_iname_bounds(name).size)
                if isinstance(size, isl.Aff):
                    size = isl.PwAff.from_aff(size)
                if largest is not None:
                    largest, size = isl.align_two(largest, size)
                    size = largest.max(size)
                largest = size
            try:
                static = static_max_of_pw_aff(
                    largest,
                    constants_only=isinstance(tag, LocalInameTag),
                    context=entry.assumptions,
                )
                if isinstance(static, isl.Aff):
                    static = isl.PwAff.from_aff(static)
                largest = static
            except StaticValueFindingError:
                pass
            pieces = largest.coalesce().n_piece()
        except Exception:  # noqa: BLE001 - a bound loopy cannot say is its own refusal
            continue
        if pieces <= 1:
            continue
        shown = _shown_tag(draft, names[0], tag)
        listed = _joined(draft.show(name) for name in names)
        return (
            f"the loops {listed} are {'both' if len(names) == 2 else 'all'} on "
            f"{shown}, and the launch would run as "
            "many as the longest of them, which is a different loop for different "
            "sizes: loopy generates a hardware axis only from one expression of "
            "the sizes. Run independent calls on separate groups of one launch "
            "with beside(...), or give the loops one extent"
        )
    return None


def _constant_width_offset(entry: Any, iname: str) -> tuple[Any, int] | None:
    """Find an affine lower bound ``L(outer)`` and constant width ``W`` for ``inam..."""
    from loopy.diagnostic import StaticValueFindingError
    from loopy.symbolic import get_dependencies

    from loopty.verify.isl_bridge import (
        aff_to_expr,
        as_isl_set,
        find_dim_by_name,
        static_max_of_pw_aff,
        static_min_of_pw_aff,
    )

    # Never rewrite an iname that another domain references as a parameter.
    for dom_raw in domains_of(entry):
        if iname in set(dom_raw.get_var_names(isl.dim_type.param)):
            return None

    arg_names = set(entry.arg_dict)
    avail: set[str] | None = None
    for insn in entry.instructions:
        if iname in insn.within_inames or iname in insn.reduction_inames():
            here = (
                set(insn.within_inames) | set(insn.reduction_inames()) | arg_names
            ) - {iname}
            avail = here if avail is None else (avail & here)
    if avail is None:
        return None

    try:
        dom = as_isl_set(entry.get_inames_domain(frozenset({iname})))
        assumptions = as_isl_set(entry.assumptions)
        dom, assumed = isl.align_two(dom, assumptions)
        dom = dom.intersect_params(assumed).coalesce()
        pos = find_dim_by_name(dom, isl.dim_type.set, iname)
        if pos < 0:
            return None
        for idx in range(dom.dim(isl.dim_type.set) - 1, -1, -1):
            if idx != pos:
                dom = dom.move_dims(
                    isl.dim_type.param,
                    dom.dim(isl.dim_type.param),
                    isl.dim_type.set,
                    idx,
                    1,
                )
        if dom.is_empty():
            return None

        dim_min = dom.dim_min(0).coalesce()
        dim_max = dom.dim_max(0).coalesce()
        candidates: list[Any] = []
        if dim_min.n_piece() == 1:
            dim_min.foreach_piece(lambda _s, aff: candidates.append(aff))

        hull = dom.simple_hull()
        param_space = dom.get_space().params()
        local_param_space = isl.LocalSpace.from_space(param_space)
        n_params = dom.dim(isl.dim_type.param)
        for c in hull.get_constraints():
            n_divs = c.dim(isl.dim_type.div)
            if c.is_equality() or (
                n_divs > 0 and c.involves_dims(isl.dim_type.div, 0, n_divs)
            ):
                continue
            if c.get_coefficient_val(isl.dim_type.set, 0).to_python() != 1:
                continue
            aff = isl.Aff.zero_on_domain(local_param_space)
            aff = aff.set_constant_val(c.get_constant_val().neg())
            for p_idx in range(n_params):
                coeff = c.get_coefficient_val(isl.dim_type.param, p_idx)
                if not coeff.is_zero():
                    aff = aff.set_coefficient_val(
                        isl.dim_type.param, p_idx, coeff.neg()
                    )
            candidates.append(aff)

        for lo_aff in candidates:
            n_aff_divs = lo_aff.dim(isl.dim_type.div)
            has_div = any(
                not lo_aff.get_coefficient_val(isl.dim_type.div, di).is_zero()
                for di in range(n_aff_divs)
            )
            if has_div or lo_aff.get_denominator_val().to_python() != 1:
                continue
            lo_expr = aff_to_expr(lo_aff)
            dep_names = {
                v.name if isinstance(v, VAR_TYPES) else str(v)
                for v in get_dependencies(lo_expr)
            }
            if not (dep_names <= avail):
                continue
            lo_pw = isl.PwAff.from_aff(lo_aff)
            min_diff = static_min_of_pw_aff(
                (dim_min - lo_pw).coalesce(), constants_only=True
            )
            if (
                not min_diff.is_cst()
                or int(min_diff.get_constant_val().to_python()) < 0
            ):
                continue
            max_span = static_max_of_pw_aff(
                (dim_max - lo_pw + 1).coalesce(), constants_only=True
            )
            if not max_span.is_cst():
                continue
            width = int(max_span.get_constant_val().to_python())
            if width >= 1:
                return lo_expr, width
    except (isl.Error, StaticValueFindingError, ValueError, TypeError):
        return None
    return None


def _has_numeric_length(kernel: Any, iname: str) -> bool:
    """Does ``iname`` run a number of times known when the code is generated?"""
    from loopy.diagnostic import StaticValueFindingError

    from loopty.verify.isl_bridge import static_max_of_pw_aff

    entry = kernel.default_entrypoint
    try:
        size = entry.get_iname_bounds(iname, constants_only=True).size
        static_max_of_pw_aff(size, constants_only=True)
        return True
    except (isl.Error, StaticValueFindingError):
        return _constant_width_offset(entry, iname) is not None


def _extent_text(kernel: Any, iname: str) -> str:
    """The extent of ``iname`` in words, as its bounds give it."""
    from loopty.verify.isl_bridge import pw_aff_to_expr

    size = kernel.default_entrypoint.get_iname_bounds(iname).size
    try:
        return f"at most {pw_aff_to_expr(size)}"
    except Exception:  # noqa: BLE001 - a piecewise extent is shown as isl has it
        return f"at most {size}"


def _unroll_reason(draft: _Draft) -> str | None:
    """An unrolled or vectorized loop without a numeric length, or ``None``."""
    if draft.kernel is None or not draft.tags:
        return None
    from loopy.kernel.data import UnrolledIlpTag, UnrollTag, VectorizeTag

    for name, found in _kernel_tags(draft).items():
        unrolled = [
            tag
            for tag in found
            if isinstance(tag, UnrollTag | UnrolledIlpTag | VectorizeTag)
        ]
        if not unrolled or _has_numeric_length(draft.kernel, name):
            continue
        shown = _shown_tag(draft, name, unrolled[0])
        how = (
            "vectorizes a loop tagged vec into vectors of a length fixed when "
            "the code is generated, or unrolls it where it cannot"
            if isinstance(unrolled[0], VectorizeTag)
            else f"unrolls a loop tagged {shown}, writing its body out once per "
            "iteration"
        )
        extent = (
            "read out of an array (a ragged fiber)"
            if name in draft.data_dependent
            else _extent_text(draft.kernel, name)
        )
        loop = draft.show(name)
        return (
            f"the loop {loop} is tagged {shown}, and loopy {how}, so the number "
            f"of its iterations has to be a number when the code is generated; "
            f"the extent of {loop} is {extent}, which no number bounds while "
            "the sizes it names are free. Split it by a fixed factor and tag "
            f"the inner loop instead, as split({loop}, 4) makes one of "
            "length 4, or declare the extent as a number (Fin[8] rather than "
            "Fin[n])"
        )
    return None


def _privatized_reason(draft: _Draft) -> str | None:
    """A temporary loopy gives an ``ilp`` or ``vec`` loop and then misreads."""
    if draft.kernel is None or not draft.tags:
        return None
    from loopy.kernel.data import IlpBaseTag, LocalInameTagBase, VectorizeTag

    entry = draft.kernel.default_entrypoint
    tags = _kernel_tags(draft)
    privatizing = {
        name: tag
        for name, found in tags.items()
        for tag in found
        if isinstance(tag, IlpBaseTag | VectorizeTag)
    }
    bounds = {
        name
        for domain in domains_of(entry)
        for name in domain.get_var_names(isl.dim_type.param)
    } & set(entry.temporary_variables)
    for insn in entry.instructions:
        loops = sorted(set(privatizing) & set(insn.within_inames))
        if not loops:
            continue
        if set(insn.assignee_var_names()) & bounds:
            name = loops[0]
            shown = _shown_tag(draft, name, privatizing[name])
            if isinstance(privatizing[name], VectorizeTag):
                what = (
                    "loopy cannot generate working code for it: it keeps a "
                    "temporary written inside a vec loop as a vector along it, "
                    "and the row's length bounds the loop over its fiber, which "
                    "needs one number"
                )
            else:
                what = (
                    "the code loopy generates for it is wrong: it gives a "
                    f"temporary written inside a loop tagged {shown} an array "
                    "along the loop, one cell per iteration, and the loop over "
                    "the row's fiber still reads the row's length as one "
                    "number, so it compares its variable with the whole array"
                )
            return (
                f"the length of a ragged row is read inside the loop "
                f"{draft.show(name)}, which is tagged {shown}, and {what}. Leave "
                f"{draft.show(name)} sequential, or unroll it (unr) instead"
            )
        vectorized = [
            name for name in loops if isinstance(privatizing[name], VectorizeTag)
        ]
        local = sorted(
            name
            for name in insn.reduction_inames()
            if any(isinstance(tag, LocalInameTagBase) for tag in tags.get(name, ()))
        )
        if vectorized and local:
            what = _instruction_text(draft, insn.id)
            return (
                f"the sum over {', '.join(map(draft.show, local))} in {what} runs "
                f"on a local axis inside the loop {draft.show(vectorized[0])}, "
                "which is tagged vec, "
                "and loopy cannot generate working code for it: it keeps the partial "
                "sums of a reduction on a local axis in an array in local "
                "memory, and a temporary written inside a vec loop as a vector "
                f"along it. Leave {draft.show(vectorized[0])} sequential, or "
                "unroll it (unr) instead"
            )
        if vectorized and draft.target in _GPU_TARGETS and insn.reduction_inames():
            from loopy.kernel.array import VectorArrayDimTag
            from loopy.symbolic import Reduction as LoopyReduction
            from loopy.symbolic import get_dependencies

            from loopty.backends.lower import lower_opencl_vector_axes, walk

            # On OpenCL, if lower_opencl_vector_axes promotes every array
            promoted_entry = None
            if draft.target == "opencl":
                promoted_unit = lower_opencl_vector_axes(draft.kernel)
                if promoted_unit is not draft.kernel:
                    promoted_entry = promoted_unit.default_entrypoint

            def _vec_cleanly_promoted(vname: str, expr: Any) -> bool:
                from loopy.symbolic import WalkMapper

                if promoted_entry is None:
                    return False
                prom_insn = promoted_entry.id_to_insn.get(insn.id)
                if prom_insn is None:
                    return False
                vec_arrs = {
                    a.name
                    for a in (
                        *promoted_entry.args,
                        *promoted_entry.temporary_variables.values(),
                    )
                    if getattr(a, "dim_tags", None)
                    and isinstance(a.dim_tags[-1], VectorArrayDimTag)
                }
                if not vec_arrs:
                    return False

                class _UnpromotedVecFinder(WalkMapper):
                    def __init__(self) -> None:
                        super().__init__()
                        self.found = False

                    def map_variable(self, node: Any) -> None:
                        if node.name == vname:
                            self.found = True

                    def map_subscript(self, node: Any) -> None:
                        agg = node.aggregate
                        idx = node.index_tuple
                        if (
                            isinstance(agg, VAR_TYPES)
                            and agg.name in vec_arrs
                            and len(idx) >= 1
                            and isinstance(idx[-1], VAR_TYPES)
                            and idx[-1].name == vname
                        ):
                            for axis_expr in idx[:-1]:
                                self.rec(axis_expr)
                            return
                        super().map_subscript(node)

                # Every reference to vname in the promoted summand must be the
                # trailing vector-lane index of a VectorArrayDimTag array.
                for pnode in walk(prom_insn.expression):
                    if not isinstance(pnode, LoopyReduction):
                        continue
                    finder = _UnpromotedVecFinder()
                    finder(pnode.expr)
                    if finder.found:
                        return False
                return True

            for node in walk(insn.expression):
                if not isinstance(node, LoopyReduction):
                    continue
                for name in vectorized:
                    if (
                        name in get_dependencies(node.expr)
                        and not _vec_cleanly_promoted(name, node.expr)
                    ):
                        return (
                            f"the sum in {_instruction_text(draft, insn.id)} "
                            f"reads the vec loop {draft.show(name)} in its summand. "
                            "loopy emits the update with that loop variable "
                            "undeclared in OpenCL. Leave the loop sequential, "
                            "or unroll it (unr)"
                        )
    return None


def _linear_coeff(expr: Any, var: str) -> int | None:
    """Return integer coefficient of ``var`` if ``expr`` is affine in ``var``."""
    from loopy.symbolic import get_dependencies

    if var not in get_dependencies(expr):
        return 0
    if isinstance(expr, VAR_TYPES):
        return 1 if expr.name == var else 0
    if isinstance(expr, ADD_TYPES):
        total = 0
        for child in expr.children:
            coeff = _linear_coeff(child, var)
            if coeff is None:
                return None
            total += coeff
        return total
    if isinstance(expr, PRODUCT_TYPES):
        var_coeff: int | None = None
        const = 1
        for child in expr.children:
            if var not in get_dependencies(child):
                if isinstance(child, int) and not isinstance(child, bool):
                    const *= child
                else:
                    return None
            else:
                if var_coeff is not None:
                    return None
                var_coeff = _linear_coeff(child, var)
                if var_coeff is None:
                    return None
        return None if var_coeff is None else const * var_coeff
    return None


def _vectorize_guard_reason(draft: _Draft) -> str | None:
    """An OpenCL ``vec`` loop with a guard that loopy writes for no lane.

    loopy runs the lanes one by one where a bound of the statement depends on
    the lane, and the guard is then right. Without such a bound it writes the
    guard once for the whole vector, with the loop's name, which it never
    declares, and the program does not build.
    """
    if draft.target not in _GPU_TARGETS or draft.kernel is None:
        return None
    from loopy.kernel.data import VectorizeTag
    from loopy.symbolic import get_dependencies

    entry = draft.kernel.default_entrypoint
    vectorized = {
        name
        for name, found in _kernel_tags(draft).items()
        if any(isinstance(tag, VectorizeTag) for tag in found)
    }
    for insn in entry.instructions:
        guarded = {name for pred in insn.predicates for name in get_dependencies(pred)}
        for name in sorted(vectorized & guarded & set(insn.within_inames)):
            if _bounds_depend_on(entry, insn.within_inames, name):
                continue
            shown = draft.show(name)
            return (
                f"the loop {shown} is tagged vec, and a guard of "
                f"{_instruction_text(draft, insn.id)} depends on {shown}. loopy "
                "writes that guard once for the whole vector, so it cannot "
                f"generate working code for it. Unroll {shown} (unr) instead, or "
                "leave it sequential"
            )
    return None


def _bounds_depend_on(entry: Any, inames: Collection[str], name: str) -> bool:
    """Whether at some point only a part of the lanes of ``name`` runs."""
    dim = isl.dim_type.set
    domain = as_isl(guarded_domain(entry, inames, ()))
    at = domain.find_dim_by_name(dim, name)
    last = domain.dim_max_val(at) if domain.dim_has_upper_bound(dim, at) else None
    if last is None or not last.is_int():
        return True
    lanes = domain.eliminate(dim, at, 1).lower_bound_val(dim, at, 0)
    return not lanes.upper_bound_val(dim, at, last).is_subset(domain)


def _vectorize_stride_reason(draft: _Draft) -> str | None:
    """An OpenCL ``vec`` loop without unit-stride access on a vectorized array."""
    if draft.target not in _GPU_TARGETS or draft.kernel is None:
        return None
    from loopy.kernel.array import FixedStrideArrayDimTag, VectorArrayDimTag
    from loopy.kernel.data import VectorizeTag
    from loopy.symbolic import get_dependencies

    from loopty.backends.lower import walk

    entry = draft.kernel.default_entrypoint
    tags = _kernel_tags(draft)
    vectorized = sorted(
        name
        for name, found in tags.items()
        if any(isinstance(tag, VectorizeTag) for tag in found)
    )
    if not vectorized:
        return None
    for insn in entry.instructions:
        active = [name for name in vectorized if name in insn.within_inames]
        if not active:
            continue
        roots = (insn.assignee, insn.expression)
        for v in active:
            for root in roots:
                if root is None:
                    continue
                for node in walk(root):
                    if not isinstance(node, SUBSCRIPT_TYPES):
                        continue
                    if not isinstance(node.aggregate, VAR_TYPES):
                        continue
                    arr_name = node.aggregate.name
                    arr = entry.arg_dict.get(
                        arr_name
                    ) or entry.temporary_variables.get(arr_name)
                    if arr is None:
                        continue
                    indices = node.index_tuple
                    hit_axes = [
                        ax
                        for ax, ix in enumerate(indices)
                        if v in get_dependencies(ix)
                    ]
                    if not hit_axes:
                        continue
                    dim_tags = getattr(arr, "dim_tags", None)
                    bad = len(hit_axes) > 1
                    if not bad:
                        ax = hit_axes[0]
                        ix = indices[ax]
                        coeff = _linear_coeff(ix, v)
                        if dim_tags is not None and ax < len(dim_tags):
                            dtag = dim_tags[ax]
                            unit_axis = isinstance(dtag, VectorArrayDimTag) or (
                                isinstance(dtag, FixedStrideArrayDimTag)
                                and dtag.stride == 1
                            )
                        else:
                            unit_axis = ax == len(indices) - 1
                        bad = (not unit_axis) or coeff != 1
                    if bad:
                        shown_loop = draft.show(v)
                        shown_arr = draft.show_array(arr_name)
                        what = _instruction_text(draft, insn.id)
                        return (
                            f"the vectorized loop {shown_loop} does not have "
                            f"unit-stride access to {shown_arr} in {what}; OpenCL "
                            "vectorization requires contiguous unit-stride access "
                            "along the vectorized loop. Vectorize the contiguous "
                            f"inner loop instead, or unroll {shown_loop} (unr)"
                        )
    return None


#: The targets whose code runs in one thread, with no hardware axes.

#: The GPU targets supporting work-group ``g.*`` / ``l.*`` axes and shared memory.


#: The element types loopy's OpenCL target makes an update atomic for: its
_ATOMIC_DTYPES = ("int32", "int64", "float32", "float64")


def _atomic_kernel(kernel: Any, array: str, updates: Collection[str]) -> Any:
    """``kernel`` with ``array`` held for atomics, and every access to it atomic."""
    from loopy.kernel.instruction import (
        Assignment,
        AtomicInit,
        AtomicLoad,
        AtomicUpdate,
    )
    from loopy.symbolic import IdentityMapper, TypeCast
    from loopy.types import AtomicType, to_loopy_type

    entry = kernel.default_entrypoint
    existing = entry.arg_dict.get(array) or entry.temporary_variables.get(array)
    if existing is not None and isinstance(existing.dtype, AtomicType):
        return kernel
    plain: list[np.dtype] = []

    def held(var: Any) -> Any:
        dtype = getattr(var.dtype, "numpy_dtype", None)
        if dtype is None:
            return var
        plain.append(np.dtype(dtype))
        return var.copy(dtype=to_loopy_type(dtype, for_atomic=True))

    class Loaded(IdentityMapper):
        """Every read of the array, as the plain dtype it holds."""

        def map_subscript(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            mapped = super().map_subscript(expr, *args, **kwargs)
            if plain and getattr(expr.aggregate, "name", None) == array:
                return TypeCast(plain[0], mapped)
            return mapped

    args = [held(arg) if arg.name == array else arg for arg in entry.args]
    temporaries = {
        name: held(var) if name == array else var
        for name, var in entry.temporary_variables.items()
    }
    instructions = []
    for insn in entry.instructions:
        if isinstance(insn, Assignment):
            others = tuple(a for a in insn.atomicity if a.var_name != array)
            if array in insn.assignee_var_names():
                kind = AtomicUpdate if insn.id in updates else AtomicInit
                insn = insn.copy(atomicity=(*others, kind(array)))
                # A store that also reads the array, y[i] = y[i] * s, reads
                if kind is AtomicInit and array in insn.read_dependency_names():
                    insn = insn.copy(expression=Loaded()(insn.expression))
            elif array in insn.read_dependency_names():
                insn = insn.copy(
                    atomicity=(*others, AtomicLoad(array)),
                    expression=Loaded()(insn.expression),
                )
        instructions.append(insn)
    return kernel.with_kernel(
        entry.copy(
            args=args, temporary_variables=temporaries, instructions=instructions
        )
    )


def _atomic_reason(draft: _Draft) -> str | None:
    """An array made atomic whose updates loopy cannot make atomic, or ``None``."""
    has_c_threads = draft.target in _C_TARGETS and any(
        tag == "threads" for tag in draft.tags.values()
    )
    if (
        (draft.target in _C_TARGETS and not has_c_threads)
        or draft.kernel is None
        or not draft.atomic
    ):
        return None
    entry = draft.kernel.default_entrypoint
    for array in sorted(draft.atomic):
        var = entry.arg_dict.get(array) or entry.temporary_variables.get(array)
        dtype = getattr(getattr(var, "dtype", None), "numpy_dtype", None)
        if dtype is None or str(dtype) in _ATOMIC_DTYPES:
            continue
        shown = draft.show_array(array)
        return (
            f"atomic({shown}) asks for atomic updates of {shown}, which holds "
            f"{dtype}, and loopy's {draft.target} target has atomic updates of "
            f"{', '.join(_ATOMIC_DTYPES[:-1])} and {_ATOMIC_DTYPES[-1]} values "
            "only. Keep the updates in no two work items at once instead, or "
            "store the array in one of those types"
        )
    return None


def _target_reason(draft: _Draft) -> str | None:
    """What the target cannot do at all, or ``None``."""
    if draft.target not in _C_TARGETS or draft.kernel is None:
        return None
    from loopy.kernel.data import VectorizeTag

    tags = _kernel_tags(draft)
    hardware = [
        (name, tag)
        for name, found in tags.items()
        for tag in found
        if _hardware_axis(tag)
    ]
    if hardware:
        order = {name: k for k, name in enumerate(draft.order)}
        hardware.sort(key=lambda pair: (order.get(pair[0], len(order)), pair[0]))
        placed = [
            f"{draft.show(name)} on {_shown_tag(draft, name, tag)}"
            for name, tag in hardware
        ]
        shown = (
            f"the loop {placed[0]} is on a hardware axis"
            if len(placed) == 1
            else f"the loops {_joined(placed)} are on hardware axes"
        )
        return (
            f"{shown}, and the C target has none: loopy's C code runs in one "
            "thread, with no groups or work items to spread a loop over. "
            "Retarget to opencl, or leave the loop sequential"
        )
    vectorized = {
        name
        for name, found in tags.items()
        if any(isinstance(tag, VectorizeTag) for tag in found)
    }
    for insn in draft.kernel.default_entrypoint.instructions:
        loops = sorted(vectorized & set(insn.within_inames))
        if not loops or not insn.reduction_inames():
            continue
        what = _instruction_text(draft, insn.id)
        return (
            f"the loop {draft.show(loops[0])} is tagged vec, and loopy keeps a "
            f"temporary written inside it, the accumulator of the sum in {what}, "
            "as a vector along it; the C target has no vector types to declare "
            f"it with. Leave {draft.show(loops[0])} sequential, or unroll it (unr)"
        )
    return None
