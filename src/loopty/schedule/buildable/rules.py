"""Pure buildability rules (ragged, reduction, extent, nest, unroll, atomic)."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty import _lazy_module
from loopty.ir.expr import (
    ADD_TYPES,
    PRODUCT_TYPES,
    VAR_TYPES,
)
from loopty.schedule.helpers import parallel_tag
from loopty.schedule.records import _C_TARGETS, _Draft, _loopy_tag
from loopty.schedule.space import _codegen_nests, _Layout

from .common import (
    _concurrent,
    _hardware_axis,
    _kernel_tags,
    _shown_tag,
    _tags_text,
    as_isl,
    domains_of,
    guarded_domain,
)

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")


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
