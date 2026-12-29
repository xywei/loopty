"""Buildability reason dispatch and backend-coupled axis/SIMD/privatization checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.schedule.helpers import _joined
from loopty.schedule.records import _C_TARGETS, _GPU_TARGETS, _Draft

from .common import (
    _hardware_axis,
    _kernel_tags,
    _shown_tag,
    domains_of,
)
from .rules import (
    _atomic_reason,
    _bounds_depend_on,
    _extent_reason,
    _linear_coeff,
    _nest_reason,
    _ragged_reason,
    _reduction_reason,
    _sum_place_reason,
    _unroll_reason,
)

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


def _statement_of(draft: _Draft, insn_id: str) -> str | None:
    """The term statement an instruction of the kernel is, or computes a sum of."""
    statements = {_lower._sanitize(stmt_id): stmt_id for stmt_id in draft.coords}
    statement = statements.get(insn_id)
    if statement is None:
        statement = draft.sum_statements.get(insn_id)
    return statement


def _instruction_text(draft: _Draft, insn_id: str) -> str:
    """An instruction of the kernel, in the words of the term."""
    statement = _statement_of(draft, insn_id)
    if statement is not None:
        return f"the statement {draft.show_stmt(statement)}"
    return f"the instruction {insn_id}, which reads the length of a ragged row,"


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
