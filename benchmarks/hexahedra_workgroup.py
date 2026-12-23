"""The hexahedron's r and s passes on one (field, element, k) workgroup.

A deliberately narrow consumer of released Loopy fusion, local temporaries,
barriers and linearization. Only the two equations and dense fixed-size
layout checked below are accepted. The source and scheduled units retained
by the pilot are the ones used to produce the OpenCL programs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import islpy as isl
import loopy as lp
import numpy as np
from lanky.ledger import Fact, Status
from loopy.kernel.data import GroupInameTag, LocalInameTag
from loopy.kernel.instruction import Assignment, BarrierInstruction
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)
from loopy.symbolic import IdentityMapper, Reduction, get_access_map
from loopy.tools import LoopyKeyBuilder
from pymbolic import var
from pymbolic.primitives import Subscript

from loopty.verify.isl_reading import declining
from loopty.verify.named import as_isl, as_isl_set, to_named_set

_GROUP = {"e": GroupInameTag(0), "q": GroupInameTag(1), "k": GroupInameTag(2)}
_LANES = {"i": LocalInameTag(0), "j": LocalInameTag(1)}
_MAPPING = {**_GROUP, **_LANES}
_OUTER = frozenset(_MAPPING)
_NO_CONTRACTION = ("04_no_fp_contract", "#pragma OPENCL FP_CONTRACT OFF")
q, e, k, j, i, a, b = map(var, ("q", "e", "k", "j", "i", "a", "b"))
_V = var("v")[q, e, k, j, i]
_VS = var("vs")[q, e, k, j, i]
_TILE = var("tile")[j, i]
_R = var("Fr")[q, i, a] * var("w")[q, e, k, j, a]
_S = var("Fs")[q, j, b] * var("v")[q, e, k, b, i]
_LOCAL_S = var("Fs")[q, j, b] * var("tile")[b, i]


class InvalidWorkgroup(ValueError):
    """The retained source or final scheduled kernel contradicts its evidence."""


def _check(holds, reason):
    if not holds:
        raise InvalidWorkgroup(reason)


def _box(kernel, axes, extents):
    domain = as_isl_set(kernel.get_inames_domain(axes))
    domain = domain.project_out_except(axes, [isl.dim_type.set])
    names = domain.get_var_names(isl.dim_type.set)
    _check(set(names) == set(axes), "missing iteration coordinate")
    bounds = " and ".join(f"0 <= {v} < {extents[v]}" for v in names)
    expected = isl.Set("{ [" + ", ".join(names) + "] : " + bounds + " }")
    _check(domain.is_equal(expected), "iteration domain does not cover the full box")


def _array(array, shape):
    strides = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    _check(
        tuple(array.shape) == shape and array.dtype.numpy_dtype == np.float64,
        f"{array.name} has the wrong extents or dtype",
    )
    _check(
        array.offset == 0 and tuple(tag.stride for tag in array.dim_tags) == strides,
        f"{array.name} is not contiguous at zero offset",
    )


def _source(unit, axis, sizes):
    entry = unit.default_entrypoint
    n, ne, nq = sizes["i"], sizes["e"], sizes["q"]
    shape = (nq, ne, n, n, n)
    names = ("Fr", "w", "v") if axis == "a" else ("Fs", "v", "vs")
    _check(set(entry.arg_dict) == set(names), "unexpected source array")
    for name, dims in zip(names, ((nq, n, n), shape, shape), strict=True):
        _array(entry.arg_dict[name], dims)
    _check(
        not entry.temporary_variables and len(entry.instructions) == 1,
        "expected one source assignment with no intermediate writes",
    )
    (insn,) = entry.instructions
    lhs, product = (_V, _R) if axis == "a" else (_VS, _S)
    _check(
        isinstance(insn, Assignment)
        and insn.assignee == lhs
        and insn.expression == Reduction("sum", (axis,), product)
        and insn.within_inames == _OUTER
        and not insn.predicates,
        f"source {entry.name} does not compute its stated {axis}-pass equation",
    )
    _box(entry, _OUTER | {axis}, sizes)


class _LocalCells(IdentityMapper):
    def map_subscript(self, expr, *args, **kwargs):
        if expr.aggregate == var("v"):
            _check(
                expr.index_tuple[:3] == (q, e, k), "v is read from a different owner"
            )
            return var("tile")[expr.index_tuple[3:]]
        return super().map_subscript(expr, *args, **kwargs)


def _tag(unit):
    entry = unit.default_entrypoint
    # Loop priorities among hardware axes no longer constrain a sequential loop.
    unit = unit.with_kernel(entry.copy(loop_priority=frozenset()))
    return lp.tag_inames(unit, _MAPPING)


def _linearized(unit):
    pre = lp.preprocess_kernel(unit)
    return pre.with_kernel(
        lp.get_one_linearized_kernel(pre.default_entrypoint, pre.callables_table)
    )


def _instructions(kernel, sizes, fragment=False):
    expected_tags = {name: frozenset({tag}) for name, tag in _MAPPING.items()}
    expected_tags.update(a=frozenset(), b=frozenset())
    _check(
        {n: v.tags for n, v in kernel.inames.items()} == expected_tags,
        "workgroup ownership or local lane mapping changed",
    )
    _box(kernel, _OUTER | {"a"}, sizes)
    _box(kernel, _OUTER | {"b"}, sizes)
    instructions = kernel.instructions
    barriers = [s for s in instructions if isinstance(s, BarrierInstruction)]
    _check(len(barriers) == 1, "expected one explicit barrier")
    (barrier,) = barriers
    _check(
        barrier.mem_kind == barrier.synchronization_kind == "local",
        "barrier needs workgroup synchronization and a local-memory fence",
    )
    _check(
        barrier.within_inames == _OUTER and not barrier.predicates,
        "barrier must be reached by every work-item",
    )
    assigns = [s for s in instructions if isinstance(s, Assignment)]
    _check(
        len(instructions) == 7 + fragment and len(assigns) == 6 + fragment,
        "extra write or instruction",
    )
    _check(
        all(not s.predicates for s in assigns), "a predicated assignment leaves holes"
    )

    def one(predicate, why):
        hits = [s for s in assigns if predicate(s)]
        _check(len(hits) == 1, why)
        return hits[0]

    out = {}
    if fragment:
        load = one(
            lambda s: s.assignee == var("fragment"), "missing private fragment fill"
        )
        _check(
            load.expression == var("tile")[b, i]
            and load.within_inames == _OUTER | {"b"},
            "the private fragment selects the wrong source cell or owner",
        )
        temp = kernel.temporary_variables.get("fragment")
        _check(
            temp is not None
            and temp.address_space == lp.AddressSpace.PRIVATE
            and temp.shape == ()
            and temp.dtype.numpy_dtype == np.float64
            and temp.initializer is None
            and temp.base_storage is None,
            "the fragment must be one private binary64 cell per work-item",
        )
        out["fragment"] = load.id
    accs = set()
    for name, lhs, axis, product in (("r", _TILE, "a", _R), ("s", _VS, "b", _LOCAL_S)):
        if name == "s" and fragment:
            product = var("Fs")[q, j, b] * var("fragment")
        store = one(lambda s: s.assignee == lhs, f"wrong {name}-pass cell or owner")
        acc = store.expression
        _check(
            store.within_inames == _OUTER and isinstance(acc, type(var("acc"))),
            f"wrong {name}-pass value or writer domain",
        )
        accs.add(acc.name)
        temp = kernel.temporary_variables.get(acc.name)
        _check(
            temp is not None
            and temp.address_space == lp.AddressSpace.PRIVATE
            and not temp.shape
            and temp.dtype.numpy_dtype == np.float64
            and temp.base_storage is None
            and temp.initializer is None,
            "each sum needs a private scalar accumulator",
        )
        init = one(
            lambda s: s.assignee == acc and s.within_inames == _OUTER,
            "accumulator not initialized once per output",
        )
        _check(
            type(init.expression) in (float, np.float64)
            and float(init.expression).hex() == (0.0).hex(),
            "sum must start at positive zero",
        )
        update = one(
            lambda s: s.assignee == acc and s.within_inames == (_OUTER | {axis}),
            "wrong reduction coverage",
        )
        _check(
            update.expression == acc + product, f"wrong {name}-pass producer or value"
        )
        out[name] = (init.id, update.id, store.id)
    _check(
        len(accs) == 2
        and set(kernel.temporary_variables)
        == accs | {"tile"} | ({"fragment"} if fragment else set()),
        "unexpected or aliased storage",
    )
    tile = kernel.temporary_variables["tile"]
    _check(
        tile.address_space == lp.AddressSpace.LOCAL
        and tile.base_storage is None
        and tile.initializer is None
        and tile.base_indices == (0, 0),
        "wrong tile allocation",
    )
    _array(tile, (sizes["j"], sizes["i"]))
    return out, barrier.id


def _reduction_dependencies(sources, kernel, phases):
    """Compare logical and physical pairs at reduction-body and writer endpoints."""
    from loopty.verify.window import _walk

    outer = (q, e, k, j, i)
    owner = (q, e, k)

    def cells(entry, insn, coordinates, address):
        _check(
            insn.within_inames <= {v.name for v in coordinates},
            "missing endpoint coordinate",
        )
        axes = frozenset(v.name for v in coordinates)
        domain = as_isl_set(entry.get_inames_domain(axes))
        domain = domain.intersect_params(as_isl_set(entry.assumptions))
        domain = domain.project_out_except(axes, [isl.dim_type.set])
        # Domains may list their inames in different orders in the two kernels.
        named_domain = to_named_set(domain)
        instances = as_isl(get_access_map(named_domain, coordinates))
        return instances.reverse().apply_range(
            as_isl(get_access_map(named_domain, address))
        )

    def index(insn, name):
        accesses = [
            node.index_tuple
            for node in _walk(insn.expression)
            if isinstance(node, Subscript) and node.aggregate == var(name)
        ]
        _check(len(accesses) == 1, f"expected one reduction-body read of {name}")
        return accesses[0]

    r_source, s_source = (unit.default_entrypoint for unit in sources)
    (r_stmt,), (s_stmt,) = r_source.instructions, s_source.instructions
    r_store = kernel.id_to_insn[phases["r"][2]]
    s_body = kernel.id_to_insn[phases["s"][1]]
    logical_write = cells(r_source, r_stmt, outer, r_stmt.assignee.index_tuple)
    logical_read = cells(s_source, s_stmt, (*outer, b), index(s_stmt, "v"))
    expected = logical_write.apply_range(logical_read.reverse())
    local_write = cells(kernel, r_store, outer, (*owner, *r_store.assignee.index_tuple))
    reader = kernel.id_to_insn[phases["fragment"]] if "fragment" in phases else s_body
    local_read = cells(kernel, reader, (*outer, b), (*owner, *index(reader, "tile")))
    actual = local_write.apply_range(local_read.reverse())

    def edge(producer, consumer, required, transported):
        _check(
            required.is_equal(transported),
            "incomplete or misbound reduction dependency",
        )
        return {"producer": producer, "consumer": consumer, "pairs": str(transported)}

    if "fragment" in phases:
        dependencies = {
            "r-result-to-fragment": edge(r_store.id, reader.id, expected, actual)
        }
        instances = logical_read.domain().identity()
        coordinates = (*outer, b)
        fill = cells(kernel, reader, coordinates, coordinates)
        use = cells(kernel, s_body, coordinates, coordinates)
        dependencies["fragment-to-s-body"] = edge(
            reader.id, s_body.id, instances, fill.apply_range(use.reverse())
        )
    else:
        dependencies = {
            "r-result-to-s-body": edge(r_store.id, s_body.id, expected, actual)
        }
    for name, axis, source, stmt in (
        ("r", a, r_source, r_stmt),
        ("s", b, s_source, s_stmt),
    ):
        update, store = (kernel.id_to_insn[id_] for id_ in phases[name][1:])
        # The logical reduction contributes each body instance to its source
        # output cell. The final private scalar is shared only by that lane.
        address = stmt.assignee.index_tuple
        required = cells(source, stmt, (*outer, axis), address).apply_range(
            cells(source, stmt, outer, address).reverse()
        )
        transported = cells(kernel, update, (*outer, axis), outer).apply_range(
            cells(kernel, store, outer, outer).reverse()
        )
        dependencies[f"{name}-body-to-result"] = edge(
            update.id, store.id, required, transported
        )
    return dependencies


def _schedule(kernel, phases, barrier_id):
    stack, positions, loops, barriers = [], {}, [], []
    stream = kernel.linearization
    _check(
        stream
        and isinstance(stream[0], CallKernel)
        and isinstance(stream[-1], ReturnFromKernel)
        and stream[0].kernel_name == stream[-1].kernel_name == kernel.name,
        "expected one launch",
    )
    for pos, event in enumerate(stream[1:-1], 1):
        if isinstance(event, EnterLoop):
            stack.append(event.iname)
            loops.append(event.iname)
        elif isinstance(event, LeaveLoop):
            _check(stack and stack.pop() == event.iname, "unbalanced reduction loop")
        elif isinstance(event, RunInstruction):
            _check(event.insn_id not in positions, "instruction executed twice")
            positions[event.insn_id] = (pos, tuple(stack))
        elif isinstance(event, Barrier):
            _check(
                not stack
                and event.originating_insn_id == barrier_id
                and event.mem_kind == event.synchronization_kind == "local",
                "barrier is divergent, misplaced, or missing its local fence",
            )
            barriers.append(pos)
        else:
            raise InvalidWorkgroup("unsupported event in the final launch")
    _check(
        not stack and loops == ["a", "b"] and len(barriers) == 1,
        "missing phase or barrier",
    )
    for name, axis in (("r", "a"), ("s", "b")):
        events = [positions.get(id_) for id_ in phases[name]]
        _check(
            all(events) and [v[1] for v in events] == [(), (axis,), ()],
            "incorrect final reduction schedule",
        )
        _check(events[0][0] < events[1][0] < events[2][0], "sum used before completion")
    if "fragment" in phases:
        fill = positions.get(phases["fragment"])
        _check(
            fill
            and fill[1] == ("b",)
            and barriers[0] < fill[0] < positions[phases["s"][1]][0],
            "fragment must be filled after the fence, before use in each iteration",
        )
    _check(
        positions[phases["r"][2]][0] < barriers[0] < positions[phases["s"][1]][0],
        "local cell read before its producer and fence",
    )


@dataclass(frozen=True)
class WorkgroupPasses:
    sources: tuple
    baseline: tuple
    scheduled: Any
    sizes: dict
    fact: Fact
    witnesses: tuple[Fact, ...]
    stages: tuple[str, str] | None = None
    program_kernel: Any = None

    def verify(self):
        for unit, axis in zip(self.sources, ("a", "b"), strict=True):
            _source(unit, axis, self.sizes)
        entry = self.scheduled.default_entrypoint
        n, ne, nq = self.sizes["i"], self.sizes["e"], self.sizes["q"]
        _check(set(entry.arg_dict) == {"Fr", "Fs", "w", "vs"}, "unexpected buffer")
        for name in ("Fr", "Fs", "w", "vs"):
            shape = (nq, n, n) if name in ("Fr", "Fs") else (nq, ne, n, n, n)
            _array(entry.arg_dict[name], shape)
        _check(_NO_CONTRACTION in entry.preambles, "changed floating-point contraction")
        phases, barrier = _instructions(entry, self.sizes, self.stages is not None)
        _schedule(entry, phases, barrier)
        _check(
            self.fact.provenance.get("stages") == self.stages
            and self.fact.provenance.get("dependency_checker")
            == "hexahedra-reduction-v1"
            and self.fact.provenance.get("reduction_dependencies")
            == _reduction_dependencies(self.sources, entry, phases),
            "recorded reduction dependency endpoints or instance pairs changed",
        )
        key = LoopyKeyBuilder()
        _check(
            (
                self.program_kernel is None
                and self.stages is None
                or self.program_kernel is not None
                and key(self.program_kernel)
                == self.fact.provenance.get("source_program_key")
            )
            and [key(unit) for unit in self.sources]
            == self.fact.provenance["source_keys"]
            and key(self.scheduled) == self.fact.provenance["scheduled_key"]
            and [key(unit) for unit in self.baseline]
            == self.fact.provenance["baseline_keys"],
            "the retained sources, baseline or scheduled kernel changed",
        )

    def fits(self, device):
        self.verify()
        n = self.sizes["i"]
        return (
            n * n <= device.max_work_group_size
            and all(n <= dim for dim in device.max_work_item_sizes[:2])
            and n * n * 8 <= device.local_mem_size
        )


def _with_fragment(unit):
    """Introduce the explicit private copy after Loopy exposes the reduction body."""
    pre = lp.preprocess_kernel(unit)
    entry = pre.default_entrypoint
    (body,) = [s for s in entry.instructions if "tile" in s.read_dependency_names()]
    fill = Assignment(
        var("fragment"),
        var("tile")[b, i],
        id="fill_private_fragment",
        within_inames=body.within_inames,
        within_inames_is_final=True,
        depends_on=body.depends_on,
    )

    class FromFragment(IdentityMapper):
        def map_subscript(self, expr, *args, **kwargs):
            if expr == var("tile")[b, i]:
                return var("fragment")
            return super().map_subscript(expr, *args, **kwargs)

    entry = entry.copy(
        instructions=[
            *(
                s
                if s.id != body.id
                else s.copy(
                    expression=FromFragment()(s.expression),
                    depends_on=s.depends_on | {fill.id},
                )
                for s in entry.instructions
            ),
            fill,
        ],
        temporary_variables={
            **entry.temporary_variables,
            "fragment": lp.TemporaryVariable(
                "fragment",
                dtype=np.float64,
                shape=(),
                address_space=lp.AddressSpace.PRIVATE,
            ),
        },
    )
    return pre.with_kernel(lp.get_one_linearized_kernel(entry, pre.callables_table))


def workgroup_passes(along_r, along_s, *, n, ne, nq):
    """Build and verify the single-stage workgroup-local two-pass operator."""
    result = _build_passes(along_r, along_s, n=n, ne=ne, nq=nq, stages=None)
    result.verify()
    return result


def _build_passes(along_r, along_s, *, n, ne, nq, stages):
    """Fuse these two hexahedron passes; refuse any changed owner, value or schedule."""
    from loopty import Schedule

    if not all(type(v) is int and v > 0 for v in (n, ne, nq)) or n < 2:
        raise ValueError("the local pilot needs positive fixed sizes and n >= 2")
    if max(ne * nq * n**3, nq * n**2) > 2**31 - 1:
        raise ValueError("the pilot's flat array indices must fit signed 32 bits")
    sizes = dict(e=ne, q=nq, k=n, j=n, i=n, a=n, b=n)
    sources, fusion_inputs, prerequisites = [], [], []
    with lp.CacheMode(False), declining():
        for source, axis in ((along_r, "a"), (along_s, "b")):
            schedule = Schedule(source).retarget("opencl")
            built, reason = schedule.buildable
            _check(built, reason)
            facts = (*source.facts(), *schedule.facts())
            _check(
                all(f.status is not Status.REFUTED for f in facts),
                f"refuted source fact for {source.__name__}",
            )
            prerequisites.extend(f for f in facts if f.kind == "trace-faithful")
            unit = lp.fix_parameters(schedule.kernel, n=n, nq=nq, ne=ne)
            _source(unit, axis, sizes)
            entry = unit.default_entrypoint
            entry = entry.copy(preambles=(*entry.preambles, _NO_CONTRACTION))
            unit = unit.with_kernel(entry)
            sources.append(unit)
            # Loopy's fuser requires equal argument flags on the connecting array.
            args = [
                arg.copy(is_input=True, is_output=True) if arg.name == "v" else arg
                for arg in entry.args
            ]
            fusion_inputs.append(unit.with_kernel(entry.copy(args=args)))
        fused = lp.fuse_kernels(fusion_inputs, data_flow=[("v", 0, 1)])
        entry = fused.default_entrypoint
        tile = lp.TemporaryVariable(
            "tile", dtype=np.float64, shape=(n, n), address_space=lp.AddressSpace.LOCAL
        )
        entry = entry.copy(
            args=[arg for arg in entry.args if arg.name != "v"],
            temporary_variables={"tile": tile},
            instructions=[
                s.with_transformed_expressions(_LocalCells())
                for s in entry.instructions
            ],
        )
        fused = lp.add_barrier(
            _tag(fused.with_kernel(entry)),
            "writes:tile",
            "reads:tile",
            id_based_on="tile_ready",
            synchronization_kind="local",
            mem_kind="local",
            within_inames=_OUTER,
        )
        scheduled = _linearized(fused) if stages is None else _with_fragment(fused)
        baseline = tuple(_linearized(_tag(unit)) for unit in sources)
        phases, _ = _instructions(
            scheduled.default_entrypoint, sizes, stages is not None
        )
        dependencies = _reduction_dependencies(
            sources, scheduled.default_entrypoint, phases
        )
        key = LoopyKeyBuilder()
        fact = Fact(
            id=f"hexahedra-rs:{n}:{ne}:{nq}",
            kind="workgroup-local-storage",
            statement="each s-read follows its r-store in the same workgroup",
            status=Status.DECIDED,
            decided_by="loopy-schedule",
            provenance={
                "stages": stages,
                "dependency_checker": "hexahedra-reduction-v1",
                "reduction_dependencies": dependencies,
                "source_keys": [key(unit) for unit in sources],
                "baseline_keys": [key(unit) for unit in baseline],
                "scheduled_key": key(scheduled),
                "scope": "fixed dense binary64 r/s passes, final Loopy schedule",
                "producer": along_r.where,
                "consumer": along_s.where,
                "owner": "(e, q, k)",
                "local_cell": "(b, i) written by lane (i, b)",
                "barrier": "all lanes, workgroup sync and local memory fence",
                "local_bytes_per_group": n * n * 8,
                "global_intermediate_bytes": nq * ne * n**3 * 8,
            },
            term=None,
            where=along_r.where,
            owner="hexahedra r/s passes",
            rests_on=tuple(f.id for f in prerequisites),
        )
        result = WorkgroupPasses(
            tuple(sources),
            baseline,
            scheduled,
            sizes,
            fact,
            tuple(prerequisites),
            stages,
        )
        return result


def materialize_rs(schedule, plan, along_r, along_s, *, n, ne, nq):
    """Lower a scoped local plane feeding a private scalar in the two-pass operator."""
    from loopty import Arr, Schedule, program
    from loopty.schedule.storage import StoragePlan, UnsupportedStoragePlan

    if not isinstance(plan, StoragePlan) or plan._schedule is not schedule:
        raise ValueError("storage stages belong to a different schedule snapshot")
    if schedule.target != "opencl" or schedule.history or plan._array != "v":
        raise UnsupportedStoragePlan(
            "requires the unscheduled OpenCL r/s pair and its intermediate v"
        )
    if len(plan.stages) != 2:
        raise UnsupportedStoragePlan(
            "the r/s adapter needs one local and one private stage"
        )
    tile, fragment = plan.stages
    sites = schedule.term.callsites
    if len(sites) != 2 or any(len(site.labels) != 1 for site in sites):
        raise UnsupportedStoragePlan(
            "the source must contain exactly the r and s calls"
        )
    consumer = getattr(schedule._source.calls, sites[1].labels[0])
    if (
        tile.source is not None
        or fragment.source is not tile
        or tile.memory != "local"
        or fragment.memory != "private"
        or plan._routes != {consumer: fragment}
        or tile.uses not in (None, (consumer,))
        or fragment.uses not in (None, (consumer,))
    ):
        raise UnsupportedStoragePlan(
            "route the s consumer through a private fragment of the local tile"
        )
    missing = plan._coverage(fragment)
    if missing:
        raise UnsupportedStoragePlan(missing)
    if any(s.placement is not None or s.registers is not None for s in plan.stages):
        raise UnsupportedStoragePlan(
            "the r/s adapter infers the tile and scalar placements"
        )
    groups = {getattr(consumer, axis) for axis in ("q", "e", "k")}
    lanes = {consumer.i, consumer.j}
    for stage, owner, context, reuse in (
        (tile, groups, groups, set()),
        (fragment, groups | lanes, groups | lanes | {consumer.b}, {consumer.b}),
    ):
        if (
            (stage.at and set(stage.at) != context)
            or (stage.per and set(stage.per) != owner)
            or (stage.reuse_over and set(stage.reuse_over) != reuse)
        ):
            raise UnsupportedStoragePlan(
                f"{stage.name} has a different owner, fill context or reuse lifetime"
            )

    # Compare the composed source IR, including every call and store. Merely
    # recording the call names would accept a program that overwrites v.
    @program
    def expected_pair(Fr, w, Fs, vs):
        v = Arr.zeros_like(w)
        along_r(Fr, w, v)
        along_s(Fs, v, vs)

    expected = Schedule(expected_pair, target="opencl").kernel.default_entrypoint
    entry = schedule.kernel.default_entrypoint
    if any(
        getattr(entry, key) != getattr(expected, key)
        for key in (
            "instructions",
            "args",
            "temporary_variables",
            "inames",
            "domains",
            "assumptions",
        )
    ):
        raise InvalidWorkgroup(
            "the storage plan's logical program differs from the two source passes"
        )
    plan_facts = schedule._source.facts()
    _check(
        all(f.status is not Status.REFUTED for f in plan_facts),
        "refuted scoped source program",
    )
    witnesses = tuple(f for f in plan_facts if f.kind == "trace-faithful")
    result = _build_passes(
        along_r, along_s, n=n, ne=ne, nq=nq, stages=(tile.name, fragment.name)
    )
    key = LoopyKeyBuilder()
    provenance = dict(
        result.fact.provenance,
        source_program_key=key(schedule.kernel),
        local_stage=dict(label=tile.name, owner="(q,e,k)", footprint=(n, n)),
        private_stage=dict(
            label=fragment.name, owner="(q,e,k,j,i)", footprint=(), reuse_over="b"
        ),
        consumer=str(consumer),
    )
    plan_key = key((schedule.kernel, tile.name, fragment.name))
    fact = replace(
        result.fact,
        id=f"{result.fact.id}:stages:{plan_key}",
        provenance=provenance,
        rests_on=(*result.fact.rests_on, *(f.id for f in witnesses)),
    )
    result = replace(
        result,
        fact=fact,
        program_kernel=schedule.kernel,
        witnesses=(*result.witnesses, *witnesses),
    )
    result.verify()
    return result
