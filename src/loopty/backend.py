"""Internal loopy operations, with explicit requests and support limits.

Schedule owns the source obligations. This adapter owns storage realization;
additional operations can accept their own request types without exposing
backend-specific constructors to the user. Capability absence is different
from a failed check: failures never select a weaker implementation.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as p

from loopty import window as win
from loopty.named import as_isl, as_isl_set, domains_of, with_domains


@dataclass(frozen=True)
class WindowRequest:
    """An already checked source window to realize on the supported backend."""

    kernel: Any
    array: str
    removed: tuple[str, ...]
    placement: win.Placement
    extents: tuple[Any, ...]
    private: bool
    target: str
    registers: bool | None
    producers: tuple[str, ...]
    shown: Mapping[str, str]
    strides: frozenset[str]
    nest: tuple[str, ...]
    description: str
    scratchpad: bool = False
    pad: tuple[int, ...] = ()


@dataclass(frozen=True)
class StorageResult:
    kernel: Any
    reason: str | None = None
    evidence: Any = None
    evidence_limit: str | None = None


def bounded_extents(
    assumptions: Any, extents: Sequence[Any]
) -> tuple[int, ...] | None:
    """Resolve finite constant upper bounds for ``extents`` under ``assumptions``."""
    from loopty.flow import NonAffine, expr_text, free_names

    assumed = as_isl_set(assumptions)
    shape: list[int] = []
    for extent in extents:
        if isinstance(extent, int):
            # OpenCL C has no zero-sized array, including an always-empty row.
            shape.append(max(1, extent))
            continue
        if isinstance(extent, p.Variable):
            axis = assumed.find_dim_by_name(isl.dim_type.param, extent.name)
            if axis < 0:
                return None
            values = assumed.move_dims(isl.dim_type.set, 0, isl.dim_type.param, axis, 1)
            largest = values.dim_max_val(0)
            if not largest.is_int():
                return None
            shape.append(max(1, int(largest.to_python())))
            continue
        try:
            text = expr_text(extent, None, None)
        except (NonAffine, TypeError, ValueError):
            return None
        params = sorted(free_names(text))
        if not params or any(
            assumed.find_dim_by_name(isl.dim_type.param, name) < 0 for name in params
        ):
            return None
        head = f"[{', '.join(params)}] -> "
        bound_set = isl.Set(f"{head}{{ [v_] : v_ = {text} }}")
        bound_set = bound_set.align_params(assumed.get_space())
        bound_set = bound_set.intersect_params(
            assumed.align_params(bound_set.get_space())
        )
        largest = bound_set.dim_max_val(0)
        if not largest.is_int():
            return None
        shape.append(max(1, int(largest.to_python())))
    return tuple(shape)


def _bounded_shape(request: WindowRequest) -> tuple[int, ...] | None:
    """OpenCL private and local arrays need a constant allocation bound."""
    return bounded_extents(
        request.kernel.default_entrypoint.assumptions, request.extents
    )


def lower_window(request: WindowRequest) -> StorageResult:
    """Realize a window using the existing released-loopy implementation.

    Preserve automatic register selection and target buildability reporting.
    No optional compute import or version-dependent default dispatch occurs.
    """
    entry = request.kernel.default_entrypoint
    name = win.window_name(request.array, set(entry.all_variable_names()))
    is_gpu = request.target in ("opencl", "cuda")
    space = (
        lp.AddressSpace.GLOBAL
        if is_gpu and not request.private
        else lp.AddressSpace.PRIVATE
    )
    if request.scratchpad:
        if not is_gpu or request.private or request.registers:
            raise ValueError("invalid scratchpad address space or owner")
        space = lp.AddressSpace.LOCAL
    shape = request.extents
    if is_gpu and (request.private or request.scratchpad):
        shape = _bounded_shape(request)
        if shape is None:
            return StorageResult(
                None,
                f"{request.description}: {request.target.upper()} "
                f"{'local' if request.scratchpad else 'private'} storage needs a "
                "finite constant bound per symbolic extent; "
                "use a checked size assumption",
            )
    if request.pad and any(request.pad):
        shape = tuple(
            ext + p_val if p_val else ext
            for ext, p_val in zip(shape, request.pad, strict=True)
        )
    register = None
    if request.registers or (
        request.registers is None
        and is_gpu
        and not request.scratchpad
        and not any(request.pad)
    ):
        plan = win.register_plan(
            request.kernel,
            request.array,
            request.producers,
            request.placement,
            request.removed,
            request.shown,
        )
        if not isinstance(plan, str) and plan[0] in request.strides:
            plan = (
                f"the loop {plan[0]} steps over a lattice, and a shift "
                "register shifts once per step of a loop over every value"
            )
        if isinstance(plan, str):
            if request.registers:
                raise ValueError(f"{request.description}: {plan}")
        else:
            register = plan
    outer = (
        request.nest[: request.nest.index(register[0])]
        if register is not None and register[0] in request.nest
        else ()
    )
    kernel, reason = win.windowed_kernel(
        request.kernel,
        request.array,
        request.removed,
        request.placement,
        shape,
        name,
        space,
        register,
        outer,
    )
    if reason is not None:
        return StorageResult(kernel, reason)
    if register is not None:
        return StorageResult(
            kernel,
            evidence_limit="register-shift correspondence is not checked",
        )
    from loopty.backend_evidence import check_modulo_window

    evidence = check_modulo_window(request, kernel, name, space)
    return StorageResult(kernel, evidence=evidence)


@dataclass(frozen=True)
class ParallelReduceRequest:
    """A checked reduction binder to lower into a two-phase work-group tree."""

    kernel: Any
    iname: str
    width: int
    axis: int
    reuse_tid: str | None = None
    row_length_inits: Mapping[str, str] = field(default_factory=dict)
    warp_shuffle: bool = False


@dataclass(frozen=True)
class ParallelReduceResult:
    """The lowered two-phase parallel reduction kernel and its new names."""

    kernel: Any
    tid_iname: str
    counter_iname: str
    partial_name: str
    stmt_insn_id: str


def _ensure_param(
    dom: isl.Set,
    name: str,
    lower: int | None = None,
    upper: int | None = None,
) -> tuple[isl.Set, int]:
    idx = dom.find_dim_by_name(isl.dim_type.param, name)
    if idx < 0:
        idx = dom.dim(isl.dim_type.param)
        dom = dom.insert_dims(isl.dim_type.param, idx, 1).set_dim_name(
            isl.dim_type.param, idx, name
        )
    if lower is not None:
        dom = dom.lower_bound_val(isl.dim_type.param, idx, lower)
    if upper is not None:
        dom = dom.upper_bound_val(isl.dim_type.param, idx, upper)
    return dom, idx


def _substitute_iname_in_domain(
    dom: Any,
    old_name: str,
    bk_name: str,
    tid_name: str,
    width: int,
) -> Any:
    """Rewrite ``old_name = width * bk_name + tid_name`` in one ISL domain.

    Works identically for constant, dense symbolic, ragged (temporary-bounded),
    and multi-binder or triangular domains: substituting a unimodular equality
    into a convex ``BasicSet`` introduces no divisibility constraint and stays
    a single ``BasicSet``.
    """
    d = as_isl(dom)
    if isinstance(d, isl.BasicSet):
        d = d.to_set()
    set_idx = d.find_dim_by_name(isl.dim_type.set, old_name)
    param_idx = d.find_dim_by_name(isl.dim_type.param, old_name)
    if set_idx < 0 and param_idx < 0:
        return dom
    if set_idx >= 0:
        d, p_tid = _ensure_param(d, tid_name, 0, width - 1)
        s_bk = d.dim(isl.dim_type.set)
        d = d.insert_dims(isl.dim_type.set, s_bk, 1).set_dim_name(
            isl.dim_type.set, s_bk, bk_name
        )
        ls = isl.LocalSpace.from_space(d.get_space())
        c = isl.Constraint.equality_alloc(ls)
        c = c.set_coefficient_val(isl.dim_type.set, set_idx, -1)
        c = c.set_coefficient_val(isl.dim_type.set, s_bk, width)
        c = c.set_coefficient_val(isl.dim_type.param, p_tid, 1)
        d = d.add_constraint(c).project_out(isl.dim_type.set, set_idx, 1).coalesce()
    else:
        d, p_tid = _ensure_param(d, tid_name, 0, width - 1)
        d, p_bk = _ensure_param(d, bk_name)
        ls = isl.LocalSpace.from_space(d.get_space())
        c = isl.Constraint.equality_alloc(ls)
        c = c.set_coefficient_val(isl.dim_type.param, param_idx, -1)
        c = c.set_coefficient_val(isl.dim_type.param, p_bk, width)
        c = c.set_coefficient_val(isl.dim_type.param, p_tid, 1)
        d = d.add_constraint(c).project_out(isl.dim_type.param, param_idx, 1).coalesce()
    bsets = d.get_basic_sets()
    if len(bsets) == 1:
        return bsets[0]
    if not bsets:
        return isl.BasicSet.empty(d.get_space())
    return d.convex_hull()


def _find_target_reduction(expr: Any, iname: str) -> Any:
    """Return the unique non-nested ``SumReductionOperation`` containing ``iname``."""
    from loopy.library.reduction import SumReductionOperation
    from loopy.symbolic import WalkMapper

    found: list[tuple[Any, int]] = []

    class _Finder(WalkMapper):
        def __init__(self) -> None:
            super().__init__()
            self.depth = 0

        def map_reduction(self, node: Any) -> None:
            if iname in node.inames:
                found.append((node, self.depth))
            self.depth += 1
            try:
                self.rec(node.expr)
            finally:
                self.depth -= 1

    _Finder()(expr)
    if len(found) != 1:
        raise ValueError(
            f"expected one reduction over {iname!r}, found {len(found)}"
        )
    node, depth = found[0]
    if depth > 0:
        raise ValueError(
            f"cannot parallel_reduce nested reduction binder {iname!r}"
        )
    if not isinstance(node.operation, SumReductionOperation):
        raise ValueError(
            f"parallel_reduce supports reduce_sum only, not {node.operation}"
        )
    return node


def _replace_reduction(expr: Any, target: Any, replacement: Any) -> Any:
    """Replace one ``LoopyReduction`` node inside ``expr`` with ``replacement``."""
    from loopy.symbolic import IdentityMapper

    class _Replacer(IdentityMapper):
        def __init__(self) -> None:
            super().__init__()
            self.replaced = False

        def map_reduction(self, node: Any) -> Any:
            if not self.replaced and (node is target or node == target):
                self.replaced = True
                return replacement
            return super().map_reduction(node)

    replacer = _Replacer()
    result = replacer(expr)
    if not replacer.replaced:
        raise ValueError("failed to replace reduction node in expression")
    return result


def _enclosing_local_axes(
    entry: Any, insn: Any, axis: int, reuse_tid: str | None
) -> list[tuple[int, str, int, int]]:
    """Sorted ``(axis_num, iname, max_extent, base)`` for enclosing ``l.*`` loops."""
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff
    from loopy.kernel.data import LocalInameTag
    from loopy.kernel.tools import get_hw_axis_base_for_codegen

    locals_found: list[tuple[int, str, int, int]] = []
    for name in sorted(insn.within_inames):
        if name == reuse_tid:
            continue
        ltags = entry.iname_tags_of_type(name, LocalInameTag)
        if not ltags:
            continue
        (ltag,) = ltags
        if ltag.axis == axis:
            raise ValueError(
                f"local axis l.{axis} is already used by enclosing loop {name}"
            )
        size = entry.get_iname_bounds(name).size
        try:
            max_aff = as_isl(static_max_of_pw_aff(size, constants_only=True))
            max_val = max_aff.get_constant_val()
            if not max_val.is_int():
                raise StaticValueFindingError("non-integer constant upper bound")
            extent = max(1, int(max_val.to_python()))
        except StaticValueFindingError as exc:
            raise ValueError(
                f"enclosing local axis loop {name} (l.{ltag.axis}) must have a "
                "constant upper bound for __local parallel reduction"
            ) from exc
        base = 0
        try:
            raw_base = as_isl(get_hw_axis_base_for_codegen(entry, name))
            if isinstance(raw_base, isl.Aff) and raw_base.is_cst():
                val = raw_base.get_constant_val()
                if val.is_int():
                    base = int(val.to_python())
        except Exception:  # noqa: BLE001 - fall back to zero base
            base = 0
        locals_found.append((ltag.axis, name, extent, base))
    locals_found.sort(key=lambda item: item[0])
    return locals_found


def lower_parallel_reduce(request: ParallelReduceRequest) -> ParallelReduceResult:
    """Lower one reduction binder into a two-phase work-group tree reduction.

    Phase 1 runs a strided sequential partial sum per lane ``0 <= tid < W``
    (with ``iname = W * k + tid``) into ``__local`` storage. Because ``tid``
    has a static constant domain ``[0, W)``, dense symbolic and ragged CSR
    reductions both satisfy Loopy's data-dependent and constant-extent rules
    (including empty ``B == 0`` and short ``B < W`` rows).

    Phase 2 performs an unrolled power-of-two halving tree in ``__local``
    memory with unpredicated ``barrier(CLK_LOCAL_MEM_FENCE)`` fences inserted
    by Loopy outside every ``if (tid < stride)`` predicate, followed by a
    ``tid == 0`` predicated writeback applying any outer scalar expression or
    ``+=`` accumulation.
    """
    from loopy.symbolic import Reduction as LoopyReduction
    from loopy.symbolic import SubstitutionMapper
    from pymbolic.mapper.substitutor import make_subst_func

    entry = request.kernel.default_entrypoint
    matching = [
        insn
        for insn in entry.instructions
        if request.iname in insn.reduction_inames()
    ]
    if len(matching) != 1 or not isinstance(matching[0], lp.Assignment):
        raise ValueError(
            f"expected one assignment reducing over {request.iname!r}, "
            f"found {len(matching)}"
        )
    target_insn = matching[0]
    target_red = _find_target_reduction(target_insn.expression, request.iname)

    enclosing_locals = _enclosing_local_axes(
        entry, target_insn, request.axis, request.reuse_tid
    )
    enclosing_shape = tuple(extent for _, _, extent, _ in enclosing_locals)
    enclosing_indices = tuple(
        p.Sum((p.Variable(name), -base)) if base else p.Variable(name)
        for _, name, _, base in enclosing_locals
    )

    fresh_var = entry.get_var_name_generator()
    fresh_id = entry.get_instruction_id_generator()
    tid = (
        request.reuse_tid
        if request.reuse_tid is not None
        else fresh_var(f"{request.iname}_tid")
    )
    bk = fresh_var(f"{request.iname}_k")
    partial_name = fresh_var(f"_pr_{request.iname}")
    partial_shape = (*enclosing_shape, request.width)

    orig_domains = domains_of(entry)
    orig_parents = entry.parents_per_domain()
    tid_dom = (
        isl.BasicSet(f"{{ [{tid}] : 0 <= {tid} < {request.width} }}")
        if request.reuse_tid is None
        else None
    )
    new_domains: list[Any] = []
    tid_inserted = tid_dom is None
    for dom_idx, dom in enumerate(orig_domains):
        d_set = as_isl(dom)
        if isinstance(d_set, isl.BasicSet):
            d_set = d_set.to_set()
        has_iname = d_set.find_dim_by_name(isl.dim_type.set, request.iname) >= 0
        if not tid_inserted and has_iname and orig_parents[dom_idx] is None:
            new_domains.append(tid_dom)
            tid_inserted = True
        new_domains.append(
            _substitute_iname_in_domain(dom, request.iname, bk, tid, request.width)
        )
    if not tid_inserted:
        new_domains.insert(0, tid_dom)

    tid_var = p.Variable(tid)
    bk_var = p.Variable(bk)
    subst = SubstitutionMapper(
        make_subst_func({request.iname: request.width * bk_var + tid_var})
    )
    new_body = subst(target_red.expr)
    new_red_inames = tuple(
        bk if name == request.iname else name for name in target_red.inames
    )

    partial_var = p.Variable(partial_name)
    partial_at_tid = p.Subscript(partial_var, (*enclosing_indices, tid_var))
    partial_at_zero = p.Subscript(partial_var, (*enclosing_indices, 0))

    lane_zero_pred = p.Comparison(tid_var, "==", 0)
    if request.reuse_tid is not None:
        base_predicates = frozenset(
            pred for pred in target_insn.predicates if pred != lane_zero_pred
        )
    else:
        base_predicates = target_insn.predicates

    all_within = target_insn.within_inames | frozenset({tid})
    temps = dict(entry.temporary_variables)
    stage_insns: list[Any] = []
    use_shfl = request.warp_shuffle and request.axis == 0

    if use_shfl:
        val_name = fresh_var(f"_pr_shfl_{request.iname}")
        val_var = p.Variable(val_name)
        temps[val_name] = lp.TemporaryVariable(
            val_name,
            dtype=None,
            shape=(),
            address_space=lp.AddressSpace.PRIVATE,
        )
        p1_id = fresh_id(f"{target_insn.id}_pr_part")
        p1 = lp.Assignment(
            id=p1_id,
            assignee=val_var,
            expression=LoopyReduction(
                target_red.operation,
                new_red_inames,
                new_body,
                allow_simultaneous=target_red.allow_simultaneous,
            ),
            within_inames=all_within,
            depends_on=target_insn.depends_on,
            predicates=base_predicates,
            within_inames_is_final=True,
            depends_on_is_final=True,
        )
        prev_id = p1_id
        shfl_width = min(request.width, 32)
        offset = shfl_width // 2
        stage = 0
        while offset >= 1:
            st_id = fresh_id(f"{target_insn.id}_pr_shfl{stage}")
            shfl_call = p.Call(p.Variable("_loopty_shfl_xor"), (val_var, offset))
            stage_insns.append(
                lp.Assignment(
                    id=st_id,
                    assignee=val_var,
                    expression=p.Sum((val_var, shfl_call)),
                    within_inames=all_within,
                    depends_on=frozenset({prev_id}),
                    predicates=base_predicates,
                    within_inames_is_final=True,
                    depends_on_is_final=True,
                )
            )
            prev_id = st_id
            offset //= 2
            stage += 1

        if request.width <= 32:
            final_val_expr: Any = val_var
            emitted_partial_name = ""
        else:
            n_warps = request.width // 32
            warp_shape = (*enclosing_shape, n_warps)
            temps[partial_name] = lp.TemporaryVariable(
                partial_name,
                dtype=None,
                shape=warp_shape,
                address_space=lp.AddressSpace.LOCAL,
            )
            warp_idx = p.FloorDiv(tid_var, 32)
            lane_in_warp = p.Remainder(tid_var, 32)
            ws_id = fresh_id(f"{target_insn.id}_pr_wstore")
            stage_insns.append(
                lp.Assignment(
                    id=ws_id,
                    assignee=p.Subscript(partial_var, (*enclosing_indices, warp_idx)),
                    expression=val_var,
                    within_inames=all_within,
                    depends_on=frozenset({prev_id}),
                    predicates=base_predicates
                    | frozenset({p.Comparison(lane_in_warp, "==", 0)}),
                    within_inames_is_final=True,
                    depends_on_is_final=True,
                )
            )
            prev_id = ws_id
            final_val_expr = p.Sum(
                tuple(
                    p.Subscript(partial_var, (*enclosing_indices, w))
                    for w in range(n_warps)
                )
            )
            emitted_partial_name = partial_name

        wb_expr = _replace_reduction(
            target_insn.expression, target_red, final_val_expr
        )
        wb = target_insn.copy(
            expression=wb_expr,
            within_inames=all_within,
            depends_on=target_insn.depends_on | frozenset({prev_id}),
            predicates=base_predicates | frozenset({lane_zero_pred}),
        )
    else:
        p1_id = fresh_id(f"{target_insn.id}_pr_part")
        p1 = lp.Assignment(
            id=p1_id,
            assignee=partial_at_tid,
            expression=LoopyReduction(
                target_red.operation,
                new_red_inames,
                new_body,
                allow_simultaneous=target_red.allow_simultaneous,
            ),
            within_inames=all_within,
            depends_on=target_insn.depends_on,
            predicates=base_predicates,
            within_inames_is_final=True,
            depends_on_is_final=True,
        )

        prev_id = p1_id
        stride = request.width // 2
        stage = 0
        while stride >= 1:
            st_id = fresh_id(f"{target_insn.id}_pr_s{stage}")
            partner = p.Subscript(
                partial_var,
                (*enclosing_indices, p.Sum((tid_var, stride))),
            )
            stage_insns.append(
                lp.Assignment(
                    id=st_id,
                    assignee=partial_at_tid,
                    expression=p.Sum((partial_at_tid, partner)),
                    within_inames=all_within,
                    depends_on=frozenset({prev_id}),
                    predicates=base_predicates
                    | frozenset({p.Comparison(tid_var, "<", stride)}),
                    within_inames_is_final=True,
                    depends_on_is_final=True,
                )
            )
            prev_id = st_id
            stride //= 2
            stage += 1

        wb_expr = _replace_reduction(
            target_insn.expression, target_red, partial_at_zero
        )
        wb = target_insn.copy(
            expression=wb_expr,
            within_inames=all_within,
            depends_on=target_insn.depends_on | frozenset({prev_id}),
            predicates=base_predicates | frozenset({lane_zero_pred}),
        )
        temps[partial_name] = lp.TemporaryVariable(
            partial_name,
            dtype=None,
            shape=partial_shape,
            address_space=lp.AddressSpace.LOCAL,
        )
        emitted_partial_name = partial_name

    new_insns: list[Any] = []
    for insn in entry.instructions:
        if insn.id == target_insn.id:
            new_insns.append(p1)
            new_insns.extend(stage_insns)
            new_insns.append(wb)
        else:
            new_insns.append(insn)

    new_prios = frozenset(
        tuple(bk if name == request.iname else name for name in prio)
        for prio in entry.loop_priority
    )
    silenced = entry.silenced_warnings | frozenset({f"write_race({wb.id})"})

    preambles = list(entry.preambles)
    if use_shfl and not any(tag == "02_loopty_cuda_shfl_xor" for tag, _ in preambles):
        preambles.append(
            (
                "02_loopty_cuda_shfl_xor",
                "__device__ __forceinline__ float "
                "_loopty_shfl_xor(float v, int offset)\n"
                "{ return __shfl_xor_sync(0xffffffffu, v, offset); }\n"
                "__device__ __forceinline__ double "
                "_loopty_shfl_xor(double v, int offset)\n"
                "{ return __shfl_xor_sync(0xffffffffu, v, offset); }",
            )
        )
    new_entry = with_domains(
        entry,
        new_domains,
        instructions=new_insns,
        temporary_variables=temps,
        loop_priority=new_prios,
        silenced_warnings=silenced,
        preambles=tuple(preambles),
    )
    new_knl = request.kernel.with_kernel(new_entry)
    if use_shfl:
        from loopty.cuda.target import _ShflXorCallable

        new_knl = lp.register_callable(
            new_knl, "_loopty_shfl_xor", _ShflXorCallable("_loopty_shfl_xor")
        )
    if request.reuse_tid is None:
        new_knl = lp.tag_inames(new_knl, {tid: f"l.{request.axis}"})

    if request.row_length_inits:
        from loopty.schedule import _replicate_row_lengths

        new_knl = _replicate_row_lengths(new_knl, request.row_length_inits)

    return ParallelReduceResult(
        kernel=new_knl,
        tid_iname=tid,
        counter_iname=bk,
        partial_name=emitted_partial_name,
        stmt_insn_id=wb.id,
    )


def privatize_parallel_reduce_temps(
    kernel: Any, iname: str, temp_names: Collection[str]
) -> Any:
    """Privatize ``__local`` parallel-reduce buffers along a newly-local loop."""
    if kernel is None or not temp_names:
        return kernel
    entry = kernel.default_entrypoint
    to_privatize: set[str] = set()
    for tname in temp_names:
        if tname not in entry.temporary_variables:
            continue
        for insn in entry.instructions:
            if iname not in insn.within_inames:
                continue
            if tname in insn.assignee_var_names():
                to_privatize.add(tname)
                break
    if not to_privatize:
        return kernel
    return lp.privatize_temporaries_with_inames(
        kernel, iname, only_var_names=to_privatize
    )


def lower_native_exp2(
    kernel: Any,
    insn_ids: Collection[str] | None = None,
    *,
    target: str = "opencl",
) -> Any:
    """Rewrite single-precision ``exp2``/``exp2f`` calls to GPU SFU intrinsics.

    On OpenCL emits ``native_exp2(...)``; on CUDA emits ``exp2f(...)`` (the
    standard CUDA device math intrinsic; ``__exp2f`` is undefined in nvcc).
    Only single-precision (``float32``) calls in the selected instructions are
    rewritten; ``float64`` calls remain ``exp2``.
    """
    import numpy as np
    from loopy.symbolic import IdentityMapper, ResolvedFunction
    from loopy.type_inference import CallablesInferenceContext, TypeInferenceMapper
    from pytools import UniqueNameGenerator

    from loopty.isl_reading import declining
    from loopty.lower import _CudaFastExp2, _NativeExp2

    if kernel is None:
        return kernel
    intrinsic = "exp2f" if target == "cuda" else "native_exp2"
    callable_cls = _CudaFastExp2 if target == "cuda" else _NativeExp2
    entry = kernel.default_entrypoint
    selected = None if insn_ids is None else set(insn_ids)
    with declining():
        typed = lp.infer_unknown_types(kernel, expect_completion=False)
    typed_entry = typed.default_entrypoint
    clbl_ctx = CallablesInferenceContext(
        typed.callables_table, UniqueNameGenerator(set(typed.callables_table))
    )
    type_infer = TypeInferenceMapper(typed_entry, clbl_ctx)
    changed = False

    class _Exp2ToNative(IdentityMapper):
        def map_call(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal changed
            params = tuple(self.rec(par, *args, **kwargs) for par in expr.parameters)
            fn = expr.function
            fn_name = (
                fn.name
                if isinstance(fn, p.Variable | ResolvedFunction)
                else None
            )
            if fn_name in ("exp2", "exp2f") and len(params) == 1:
                if fn_name == "exp2f":
                    is_f32 = True
                else:
                    try:
                        is_f32 = (
                            type_infer(expr.parameters[0]).numpy_dtype == np.float32
                        )
                    except Exception:  # noqa: BLE001 - fall back conservatively
                        is_f32 = False
                if is_f32:
                    changed = True
                    new_fn: Any = (
                        ResolvedFunction(p.Variable(intrinsic))
                        if isinstance(fn, ResolvedFunction)
                        else p.Variable(intrinsic)
                    )
                    return p.Call(new_fn, params)
            return type(expr)(self.rec(expr.function, *args, **kwargs), params)

    mapper = _Exp2ToNative()
    new_insns = []
    for insn in entry.instructions:
        if selected is None or insn.id in selected:
            new_insns.append(insn.with_transformed_expressions(mapper))
        else:
            new_insns.append(insn)
    if not changed:
        return kernel
    out = kernel.with_kernel(entry.copy(instructions=new_insns))
    if intrinsic not in out.callables_table:
        out = lp.register_callable(out, intrinsic, callable_cls(intrinsic))
    return out


def _attach_preamble(t_unit: Any, preamble: tuple[str, str]) -> Any:
    """Attach a ``(key, source)`` preamble to ``t_unit`` if not already present."""
    entry = t_unit.default_entrypoint
    existing = list(entry.preambles)
    if not any(k == preamble[0] for k, _ in existing):
        existing.append(preamble)
        return t_unit.with_kernel(entry.copy(preambles=tuple(existing)))
    return t_unit


def _clone_schedule_with_code(
    sched: Any, new_code: Any, *, preamble: tuple[str, str] | None = None
) -> Any:
    """Return a shallow clone of a ``Schedule`` carrying ``new_code``."""
    import copy

    clone = copy.copy(sched)
    clone._code = new_code
    clone._kernel = new_code
    clone._buildable = (True, "")
    if preamble is not None:
        hoisted = sched.__dict__.get("_hoisted")
        if isinstance(hoisted, tuple) and len(hoisted) == 2:
            new_hoisted_unit = _attach_preamble(hoisted[1], preamble)
            clone._hoisted = (new_code, new_hoisted_unit)
            bound = sched.__dict__.get("_checked_exchange")
            if bound is not None:
                import dataclasses

                clone._checked_exchange = dataclasses.replace(
                    bound, unit=new_hoisted_unit
                )
    return clone


def lower_vectorized_global_loads(
    sched_or_tunit: Any,
    *,
    width: int = 4,
    target: str | None = None,
) -> Any:
    """Enable 128-bit aligned global vector loads (``float4`` / ``vload4``).

    On CUDA attaches ``_loopty_ldg_f4`` / ``_loopty_ldg_u4``
    (``reinterpret_cast<const float4 *>`` / ``reinterpret_cast<const uint4 *>``)
    and splits/vectorizes aligned stride-1 innermost array reads when width
    matches ``4`` (FP32) or ``8`` (FP16). On OpenCL attaches a clean
    ``vload4`` helper preamble. Works on either a :class:`~loopty.Schedule`
    or a Loopy ``TranslationUnit``.
    """
    if width not in (2, 4, 8):
        raise ValueError(f"vector load width must be 2, 4, or 8, got {width}")
    is_sched = hasattr(sched_or_tunit, "_code")
    t_unit = sched_or_tunit._code if is_sched else sched_or_tunit
    eff_target = target or getattr(sched_or_tunit, "target", "cuda")
    if eff_target == "cuda" or eff_target.startswith("cuda:"):
        from loopty.cuda.target import vector_load_preamble

        preamble = vector_load_preamble()
        new_unit = _attach_preamble(t_unit, preamble)
    elif eff_target == "opencl":
        if width == 2:
            preamble = (
                "03_loopty_ocl_vec_load_d2",
                "static inline double2 _loopty_ldg_d2(const __global double *p)\n"
                "{ return vload2(0, p); }\n"
                "static inline void _loopty_stg_d2(double2 v, __global double *p)\n"
                "{ vstore2(v, 0, p); }",
            )
        else:
            preamble = (
                "03_loopty_ocl_vec_load",
                "static inline float4 _loopty_ldg_f4(const __global float *p)\n"
                "{ return vload4(0, p); }\n"
                "static inline void _loopty_stg_f4(float4 v, __global float *p)\n"
                "{ vstore4(v, 0, p); }",
            )
        new_unit = _attach_preamble(t_unit, preamble)
    else:
        return sched_or_tunit
    return (
        _clone_schedule_with_code(sched_or_tunit, new_unit, preamble=preamble)
        if is_sched
        else new_unit
    )


def lower_cuda_cp_async(
    sched_or_tunit: Any,
    *,
    stages: int = 2,
) -> Any:
    """Attach guarded ``sm_80+`` ``cp.async.cg.shared.global`` prefetch helpers.

    Adds ``_loopty_cp_async_cg_16``, ``_loopty_cp_async_commit_group``,
    ``_loopty_cp_async_wait_group<N>``, and ``_loopty_cp_async_wait_all``
    guarded by ``#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)``.
    """
    if stages < 1:
        raise ValueError(f"cp.async stages must be >= 1, got {stages}")
    from loopty.cuda.target import cp_async_preamble

    is_sched = hasattr(sched_or_tunit, "_code")
    t_unit = sched_or_tunit._code if is_sched else sched_or_tunit
    preamble = cp_async_preamble()
    new_unit = _attach_preamble(t_unit, preamble)
    return (
        _clone_schedule_with_code(sched_or_tunit, new_unit, preamble=preamble)
        if is_sched
        else new_unit
    )


def _infer_gqa_group_from_isl(
    nh_expr: str,
    nkv_expr: str,
    param_names: Sequence[str],
    group: int | None,
) -> int:
    """Validate or infer the positive integer GQA head ratio ``nh / nkv`` via ISL."""
    param_str = ", ".join(param_names)
    pos_conds = " and ".join(f"{pn} >= 1" for pn in param_names) or "1 = 1"
    h_actual = isl.Set(
        f"[{param_str}] -> {{ [_h] : {pos_conds} and 0 <= _h < {nh_expr} }}"
    )
    if group is not None:
        if not isinstance(group, int) or isinstance(group, bool) or group < 1:
            raise ValueError(f"GQA group must be a positive integer, got {group!r}")
        h_expected = isl.Set(
            f"[{param_str}] -> {{ [_h] : {pos_conds} and "
            f"0 <= _h < {group} * ({nkv_expr}) }}"
        )
        if not h_actual.is_equal(h_expected):
            raise ValueError(
                f"GQA group={group} does not match kernel head shapes "
                f"q.shape[1]={nh_expr}, k.shape[1]={nkv_expr}"
            )
        return group

    for cand in range(1, 129):
        h_expected = isl.Set(
            f"[{param_str}] -> {{ [_h] : {pos_conds} and "
            f"0 <= _h < {cand} * ({nkv_expr}) }}"
        )
        if h_actual.is_equal(h_expected):
            return cand
    raise ValueError(
        f"cannot infer positive integer GQA group from q.shape[1]={nh_expr} "
        f"and k.shape[1]={nkv_expr}"
    )


@dataclass(frozen=True)
class _FusedAttnStmtView:
    """Minimal statement view for ``tcb_gate.verify_template_domain_contract``."""

    id: str
    domain: Any
    loop_domain: Any
    inames: tuple[str, ...]
    expr: Any = None
    guard: Any = None
    path: tuple[Any, ...] = ()
    unnarrowed: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _FusedAttnTermView:
    """Minimal term view delegating score-domain classification to ``tcb_gate``."""

    name: str
    stmts: tuple[_FusedAttnStmtView, ...]
    array_types: Mapping[str, Any] = field(default_factory=dict)
    reflected: tuple[Any, ...] = ()
    set_aside: tuple[str, ...] = ()


def _classify_fused_attention_domain(
    entry: Any,
    *,
    group: int | None,
) -> tuple[str, int | None, int, dict[str, Any]]:
    """Strictly classify a fused WMMA attention kernel's ``s`` domain via ``tcb_gate``.

    Delegates exact ISL mask classification (``dense``, ``causal``,
    ``sliding_window``) and default-deny refusal to
    :func:`loopty.tcb_gate.verify_template_domain_contract` so there is one
    single source of truth for template domain contracts.
    """
    from loopty.isl_reading import declining
    from loopty.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    args_by_name = {a.name: a for a in entry.args}
    for req in ("q", "k", "v", "sink", "o"):
        if req not in args_by_name:
            raise ValueError(
                f"lower_cuda_fused_wmma_stages requires kernel argument {req!r}"
            )
    q_arg = args_by_name["q"]
    k_arg = args_by_name["k"]
    v_arg = args_by_name["v"]
    o_arg = args_by_name["o"]
    sink_arg = args_by_name["sink"]
    for name, arg, rank in (
        ("q", q_arg, 4),
        ("k", k_arg, 4),
        ("v", v_arg, 4),
        ("o", o_arg, 4),
        ("sink", sink_arg, 1),
    ):
        if arg.shape is None or len(arg.shape) != rank:
            raise ValueError(
                f"lower_cuda_fused_wmma_stages requires rank-{rank} array {name!r}, "
                f"got shape {arg.shape!r}"
            )

    nb_expr = str(q_arg.shape[0])
    nh_expr = str(q_arg.shape[1])
    nkv_expr = str(k_arg.shape[1])
    n_expr = str(q_arg.shape[2])
    d_expr = str(q_arg.shape[3])

    if (
        str(k_arg.shape[0]) != nb_expr
        or str(v_arg.shape[0]) != nb_expr
        or str(o_arg.shape[0]) != nb_expr
    ):
        raise ValueError("q, k, v, o must share batch dimension")
    if (
        str(k_arg.shape[2]) != n_expr
        or str(v_arg.shape[2]) != n_expr
        or str(o_arg.shape[2]) != n_expr
    ):
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires square prefill sequence "
            f"dimensions (q={q_arg.shape[2]}, k={k_arg.shape[2]}, "
            f"v={v_arg.shape[2]}, o={o_arg.shape[2]})"
        )
    if (
        str(k_arg.shape[3]) != d_expr
        or str(v_arg.shape[3]) != d_expr
        or str(o_arg.shape[3]) != d_expr
    ):
        raise ValueError("q, k, v, o must share head dimension")
    if str(v_arg.shape[1]) != nkv_expr:
        raise ValueError(
            f"k and v must share KV head dimension ({nkv_expr} vs {v_arg.shape[1]})"
        )
    if str(o_arg.shape[1]) != nh_expr or str(sink_arg.shape[0]) != nh_expr:
        raise ValueError(
            f"q, o, and sink must share query head dimension "
            f"(q={nh_expr}, o={o_arg.shape[1]}, sink={sink_arg.shape[0]})"
        )

    s_insns = [
        insn for insn in entry.instructions if "s" in insn.assignee_var_names()
    ]
    if len(s_insns) != 1:
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires exactly one score instruction "
            f"writing 's', found {len(s_insns)}"
        )
    s_insn = s_insns[0]
    if s_insn.predicates:
        preds = ", ".join(sorted(str(pr) for pr in s_insn.predicates))
        raise ValueError(
            f"lower_cuda_fused_wmma_stages refuses unsupported runtime "
            f"predicate(s) on score instruction 's': {preds}"
        )
    assignee = getattr(s_insn, "assignee", None)
    if (
        not isinstance(assignee, p.Subscript)
        or not isinstance(assignee.aggregate, p.Variable)
        or assignee.aggregate.name != "s"
        or len(assignee.index_tuple) != 4
        or not all(isinstance(idx, p.Variable) for idx in assignee.index_tuple)
    ):
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires score assignment "
            f"s[b, h, i, j], got {assignee!r}"
        )
    b_name, h_name, i_name, j_name = (idx.name for idx in assignee.index_tuple)
    if s_insn.within_inames != frozenset({b_name, h_name, i_name, j_name}):
        raise ValueError(
            "lower_cuda_fused_wmma_stages requires score instruction 's' to "
            f"iterate over ({b_name}, {h_name}, {i_name}, {j_name}), got "
            f"{sorted(s_insn.within_inames)}"
        )

    with declining():
        s_dom = entry.get_inames_domain(s_insn.within_inames)
        s_set = (
            isl.Set.from_basic_set(s_dom)
            if isinstance(s_dom, isl.BasicSet)
            else s_dom
        )
        dim_names = [
            s_set.get_dim_name(isl.dim_type.set, idx)
            for idx in range(s_set.dim(isl.dim_type.set))
        ]
        param_names = [
            s_set.get_dim_name(isl.dim_type.param, idx)
            for idx in range(s_set.dim(isl.dim_type.param))
        ]
        if set(dim_names) != {b_name, h_name, i_name, j_name} or len(dim_names) != 4:
            raise ValueError(
                f"unexpected ISL domain dimensions for 's': {dim_names!r}"
            )

        resolved_group = _infer_gqa_group_from_isl(
            nh_expr, nkv_expr, param_names, group
        )

        param_str = ", ".join(param_names)
        ordered_dims = (b_name, h_name, i_name, j_name)
        ordered_dim_str = ", ".join(ordered_dims)
        pos_conds = " and ".join(f"{pn} >= 1" for pn in param_names) or "1 = 1"

        if tuple(dim_names) != ordered_dims:
            src_dims = ", ".join(dim_names)
            perm = isl.Map(
                f"[{param_str}] -> {{ [{src_dims}] -> [{ordered_dim_str}] }}"
            )
            s_set = s_set.apply(perm)

        pos_ctx = isl.Set(
            f"[{param_str}] -> {{ [{ordered_dim_str}] : {pos_conds} }}"
        )
        actual = s_set.intersect(pos_ctx).coalesce()
        dense_set = isl.Set(
            f"[{param_str}] -> {{ [{ordered_dim_str}] : {pos_conds} and "
            f"0 <= {b_name} < {nb_expr} and "
            f"0 <= {h_name} < {nh_expr} and "
            f"0 <= {i_name} < {n_expr} and "
            f"0 <= {j_name} < {n_expr} }}"
        ).coalesce()

        shapes = {
            "nb": nb_expr,
            "nh": nh_expr,
            "nkv": nkv_expr,
            "n": n_expr,
            "d": d_expr,
            "params": tuple(param_names),
        }

        term_view = _FusedAttnTermView(
            name=getattr(entry, "name", "fused_wmma_attn"),
            stmts=(
                _FusedAttnStmtView(
                    id=s_insn.id,
                    domain=actual,
                    loop_domain=dense_set,
                    inames=ordered_dims,
                ),
            ),
        )
        try:
            cert = verify_template_domain_contract(
                term_view,
                template_name="cuda_fused_wmma_stages",
                supported_masks=("dense", "causal", "sliding_window"),
                reduction_axes=(j_name,),
            )
        except UnsupportedTemplateLowering as exc:
            raise UnsupportedTemplateLowering(
                "lower_cuda_fused_wmma_stages only supports dense, causal (j <= i), "
                "or causal sliding-window (i - W < j <= i) attention score domains; "
                f"refusing unsupported score domain: {s_dom} ({exc})",
                template_name=exc.template_name,
                stmt_id=exc.stmt_id,
                constraint=exc.constraint,
            ) from exc

    mask = cert.matched_mask
    mask_meta = cert.details.get("mask_meta", {})
    window: int | None = None
    if mask == "sliding_window":
        raw_win = mask_meta.get("window")
        if not isinstance(raw_win, int) or isinstance(raw_win, bool) or raw_win < 1:
            raise UnsupportedTemplateLowering(
                "lower_cuda_fused_wmma_stages requires a constant integer "
                f"sliding-window width; refusing unsupported score domain: {s_dom}",
                template_name="cuda_fused_wmma_stages",
                stmt_id=f"statement {s_insn.id}",
                constraint=str(s_dom),
            )
        window = raw_win
    return (mask, window, resolved_group, shapes)


def lower_cuda_fused_wmma_stages(
    sched: Any,
    *,
    head_dim: int = 64,
    group: int | None = None,
    dtype: str = "float16",
    use_cp_async: bool = True,
) -> Any:
    """Lower a verified CUDA streaming online-softmax schedule to fused WMMA.

    Validates that ``sched`` targets CUDA with a compatible SM arch, has 0
    non-derivation refuted obligations, and strictly verifies via
    :func:`loopty.tcb_gate.verify_template_domain_contract` that the kernel's
    domain matches one of the three explicitly supported attention masks
    (``dense``, ``causal: j <= i``, or ``sliding_window: i - W < j <= i``),
    refusing any other ``Where`` constraint loudly. Lowers its verified
    streaming body into a single fused Tensor-Core kernel (``Q@K^T`` WMMA ->
    masked online softmax ``exp2f`` -> ``P@V`` WMMA) with 128-bit ``float4``
    loads, KV tile skipping, and optional ``sm_80+``
    ``cp.async.cg.shared.global`` double-buffered staging.
    """
    import numpy as np
    from loopy.kernel.data import CInstruction, GroupInameTag, Iname, LocalInameTag

    from loopty.cuda.wmma import (
        check_wmma_contract,
        wmma_fused_attention_preamble,
    )
    from loopty.isl_reading import declining
    from loopty.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    if getattr(sched, "target", None) != "cuda":
        raise ValueError("lower_cuda_fused_wmma_stages requires target='cuda'")
    t_unit = sched._code
    arch = getattr(t_unit.target, "arch", "sm_80")
    check_wmma_contract(
        m=16, n=16, k=16, dtype=dtype, arch=arch, acc_dtype=np.float32
    )
    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    if non_deriv_refuted:
        raise ValueError(
            f"cannot lower schedule with refuted obligations: {non_deriv_refuted[0]}"
        )

    traced_term = getattr(sched, "traced", None)
    if traced_term is not None:
        try:
            verify_template_domain_contract(
                traced_term,
                template_name="cuda_fused_wmma_stages",
                supported_masks=("dense", "causal", "sliding_window"),
                reduction_axes=("j",),
            )
        except UnsupportedTemplateLowering as exc:
            raise UnsupportedTemplateLowering(
                "lower_cuda_fused_wmma_stages refusing unsupported score domain: "
                f"{exc}",
                template_name=exc.template_name,
                stmt_id=exc.stmt_id,
                constraint=exc.constraint,
            ) from exc

    entry = t_unit.default_entrypoint
    mask, window, resolved_group, shapes = _classify_fused_attention_domain(
        entry, group=group
    )

    fn_suffix = "f16" if dtype == "float16" else "bf16"
    mask_tag = f"win{window}" if mask == "sliding_window" else mask
    fn_name = f"_loopty_wmma_fused_attn_{fn_suffix}_d{head_dim}_{mask_tag}"
    preamble = wmma_fused_attention_preamble(
        dtype=dtype,
        head_dim=head_dim,
        use_cp_async=use_cp_async,
        mask=mask,
        window=window,
    )

    nb_expr = shapes["nb"]
    nh_expr = shapes["nh"]
    nkv_expr = shapes["nkv"]
    n_expr = shapes["n"]
    d_expr = shapes["d"]
    c_code = (
        f"const int _kv_h = wmma_h / {resolved_group};\n"
        f"const int _q_row_base = wmma_i_blk * 16;\n"
        f"const int _q_off = ((wmma_b * ({nh_expr}) + wmma_h) * {n_expr} "
        f"+ _q_row_base) * {d_expr};\n"
        f"const int _kv_off = (wmma_b * ({nkv_expr}) + _kv_h) * {n_expr} * {d_expr};\n"
        f"{fn_name}(o + _q_off, q + _q_off, k + _kv_off, v + _kv_off, "
        f"sink[wmma_h], scale, {n_expr}, _q_row_base, wmma_lane);"
    )

    with declining():
        dom_params = list(shapes["params"])
        for sym in (nb_expr, nkv_expr, n_expr, d_expr):
            if sym.isidentifier() and sym not in dom_params:
                dom_params.append(sym)
        dom_param_str = ", ".join(dom_params)
        dom = isl.BasicSet(
            f"[{dom_param_str}] -> {{ "
            f"[wmma_b, wmma_h, wmma_i_blk, wmma_lane] : "
            f"0 <= wmma_b < {nb_expr} and 0 <= wmma_h < {nh_expr} and "
            f"0 <= wmma_i_blk and 16 * wmma_i_blk < {n_expr} and "
            f"0 <= wmma_lane < 32 }}"
        )
        read_vars = {"q", "k", "v", "sink", "scale"}
        for sym in (n_expr, nkv_expr, d_expr):
            if sym.isidentifier():
                read_vars.add(sym)
        insn = CInstruction(
            iname_exprs=(
                ("wmma_b", p.Variable("wmma_b")),
                ("wmma_h", p.Variable("wmma_h")),
                ("wmma_i_blk", p.Variable("wmma_i_blk")),
                ("wmma_lane", p.Variable("wmma_lane")),
            ),
            code=c_code,
            read_variables=frozenset(read_vars),
            assignees=(p.Variable("o"),),
            id="wmma_fused_attn",
            within_inames=frozenset({"wmma_b", "wmma_h", "wmma_i_blk", "wmma_lane"}),
            depends_on=frozenset(),
        )
        new_inames = {
            "wmma_b": Iname("wmma_b", frozenset({GroupInameTag(2)})),
            "wmma_h": Iname("wmma_h", frozenset({GroupInameTag(1)})),
            "wmma_i_blk": Iname("wmma_i_blk", frozenset({GroupInameTag(0)})),
            "wmma_lane": Iname("wmma_lane", frozenset({LocalInameTag(0)})),
        }
        preambles = [k for k in entry.preambles if k[0] != preamble[0]]
        preambles.append(preamble)
        new_entry = entry.copy(
            domains=[dom],
            instructions=[insn],
            inames=new_inames,
            temporary_variables={},
            preambles=tuple(preambles),
            loop_priority=frozenset(),
            silenced_warnings=[
                *entry.silenced_warnings,
                "write_race(wmma_fused_attn)",
            ],
        )
        new_unit = t_unit.with_kernel(new_entry)
    return _clone_schedule_with_code(sched, new_unit)
