"""A bounded source-order check on the backend's actual linearized kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status
from loopy.kernel import KernelState
from loopy.kernel.instruction import HappensAfter
from loopy.schedule import (
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)
from loopy.tools import LoopyKeyBuilder

from loopty.backend_evidence import InvalidStorageEvidence, _versions
from loopty.named import as_isl
from loopty.storage_input import UnsupportedInput


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise InvalidStorageEvidence(why)


def _source_order(checkpoint: Any) -> tuple[str, tuple[str, str]]:
    """Bind both indexed assignments and derive the temporary's RAW endpoint."""
    from loopty.flow import statement_accesses

    record = checkpoint.input_record
    origin = checkpoint.input_schedule
    live = [
        (sid, iid, coords) for sid, iid, coords in record.rows if sid not in record.gone
    ]
    if (
        len(live) != 2
        or len(origin._order) != 1
        or origin._tags
        or any(origin._outside.values())
    ):
        raise UnsupportedInput(
            "requires two scalar statements in one fused sequential loop"
        )
    (axis,) = origin._order
    if any(coords != (axis,) for _sid, _iid, coords in live):
        raise UnsupportedInput("source statements do not share one recorded loop")
    (source, producer, _), (sink, reader, _) = live
    term = checkpoint.source
    a, b = term.stmt(source), term.stmt(sink)
    array = checkpoint.request.array
    if a.assignee.array != array or b.assignee.array == array:
        raise UnsupportedInput(
            "requires the source's single window writer followed by its reader"
        )
    accesses = list(statement_accesses(b, term))
    if not any(name == array and kind == "read" for name, _, kind, _, _ in accesses):
        raise UnsupportedInput(
            "the second source assignment does not read the first's window"
        )
    return axis, (producer, reader)


def _window_edge(checkpoint, axis, order):
    """Compose the writer's logical cell map with each reader's inverse map."""
    from loopy.symbolic import condition_to_set, get_access_map

    from loopty.window import _walk

    entry = checkpoint.request.kernel.default_entrypoint
    writer, reader = (entry.id_to_insn[i] for i in order)
    array = checkpoint.request.array

    def cells(insn, expr):
        domain = entry.get_inames_domain(insn.within_inames)
        domain = domain & entry.assumptions
        for pred in insn.predicates:
            restriction = condition_to_set(domain.var_pw_affs, pred)
            if restriction is None:
                raise UnsupportedInput("the window guard has no exact affine domain")
            domain = domain & restriction
        return as_isl(get_access_map(domain, expr.index_tuple))

    _require(
        isinstance(writer.assignee, prim.Subscript)
        and writer.assignee.aggregate.name == array,
        "the logical writer differs",
    )
    writes = cells(writer, writer.assignee)
    required = None
    for expr in _walk(reader.expression):
        if isinstance(expr, prim.Subscript) and expr.aggregate.name == array:
            pairs = writes.apply_range(cells(reader, expr).reverse())
            required = pairs if required is None else required.union(pairs)
    _require(required is not None, "the reader has no logical window access")
    required = required.set_dim_name(isl.dim_type.out, 0, axis + "'").coalesce()
    # Each sequential iteration runs the writer first. An edge into an
    # earlier iteration cannot be enforced by this launch.
    earlier = isl.Map.lex_gt(required.domain().space)
    _require(
        required.intersect(earlier).is_empty(),
        "a required window read precedes its producer",
    )
    return HappensAfter(checkpoint.result.evidence.storage_name, required)


def _transport(unit, checkpoint):
    axis, order = _source_order(checkpoint)
    edge = _window_edge(checkpoint, axis, order)
    entry = unit.default_entrypoint
    producer, consumer = order
    reader = entry.id_to_insn[consumer]
    existing = reader.happens_after.get(producer)
    _require(
        existing == HappensAfter(None, None),
        "transport requires the existing whole-statement dependency",
    )
    updated = reader.copy(happens_after={**reader.happens_after, producer: edge})
    return unit.with_kernel(
        entry.copy(
            instructions=[
                updated if insn.id == consumer else insn for insn in entry.instructions
            ]
        )
    )


def _program(
    before: Any,
    candidate: Any,
    order: tuple[str, str],
    expected_callable: Any,
    required_edge=None,
) -> Any:
    """Compare every executable assignment and declaration, then check the RAW edge."""
    expected, actual = before.default_entrypoint, candidate.default_entrypoint
    _require(
        before.entrypoints == candidate.entrypoints == {expected.name}
        and set(candidate.callables_table)
        == set(before.callables_table)
        == {expected.name}
        and type(before.target) is type(candidate.target)
        and before.target == candidate.target,
        "scheduled translation unit has different callables, entrypoints or target",
    )
    _require(
        set(actual.id_to_insn) == set(order) and len(actual.instructions) == len(order),
        "scheduled kernel omits, repeats or misbinds a source assignment",
    )
    callable_ = candidate.callables_table[expected.name]
    _require(
        type(callable_) is type(expected_callable)
        and callable_.arg_id_to_dtype == expected_callable.arg_id_to_dtype
        and callable_.arg_id_to_descr == expected_callable.arg_id_to_descr,
        "scheduled callable argument dtypes or descriptors differ",
    )
    source, sink = order
    edge = actual.id_to_insn[sink].happens_after.get(source)
    _require(edge is not None, f"{sink} omits the required source endpoint {source}")
    if required_edge is not None:
        _require(
            edge.variable_name == required_edge.variable_name
            and edge.instances_rel is not None
            and tuple(edge.instances_rel.get_var_names(isl.dim_type.in_))
            == tuple(required_edge.instances_rel.get_var_names(isl.dim_type.in_))
            and tuple(edge.instances_rel.get_var_names(isl.dim_type.out))
            == tuple(required_edge.instances_rel.get_var_names(isl.dim_type.out))
            and edge.instances_rel.is_equal(required_edge.instances_rel),
            "precise window dependency differs from the guarded source pairs",
        )
    else:
        _require(
            edge.variable_name is None and edge.instances_rel is None,
            "the source edge uses an unverified backend instance or variable binding",
        )
    normalized = []
    for old in expected.instructions:
        found = actual.id_to_insn[old.id]
        _require(type(found) is lp.Assignment, f"{old.id} is not a scalar assignment")
        _require(
            set(found.happens_after) == ({source} if found.id == sink else set()),
            f"{found.id} has an unexpected or reversed backend endpoint",
        )
        # The complete actual dependency table was just checked against the
        # independently bound source endpoints; retain the other fields for
        # structural equality with the verified storage output.
        normalized.append(found.copy(happens_after=old.happens_after))
    aligned = actual.copy(
        instructions=normalized,
        state=expected.state,
        linearization=expected.linearization,
    )
    _require(
        aligned == expected,
        "scheduled instructions, domains, guards, ownership, tags or ABI differ "
        "from the storage output",
    )
    return actual


def _typed(unit: Any) -> Any:
    from loopy.type_inference import infer_unknown_types

    from loopty.isl_reading import declining

    with declining():
        return infer_unknown_types(lp.preprocess_program(unit), expect_completion=True)


def _linearized(unit: Any) -> Any:
    from loopy.schedule import linearize

    from loopty.isl_reading import declining

    with declining():
        return linearize(_typed(unit))


def _physical_kernel(schedule: Any) -> Any:
    from loopty.executor import _off_the_stack

    if schedule.target == "c" and schedule.kernel is not None:
        kernel, heap = _off_the_stack(schedule.kernel, schedule.term)
        if heap:
            raise UnsupportedInput(
                "heap-promoted storage needs its own ABI correspondence"
            )
        return kernel
    return schedule.kernel


@dataclass(frozen=True, repr=False)
class SequentialScheduleCheck:
    schedule: Any
    checkpoint: Any
    kernel: Any
    linearized: Any
    versions: tuple[str, ...]
    limit: str = ""
    failure: Exception | None = None
    precise: bool = False

    @classmethod
    def capture(
        cls, schedule: Any, *, precise: bool = False
    ) -> SequentialScheduleCheck:
        versions = _versions()
        checkpoints = schedule._storage_checkpoints
        checkpoint = checkpoints[-1] if checkpoints else None
        kernel = schedule.kernel
        limit = ""
        if checkpoint is None or kernel is None:
            limit = (
                "requires a retained source-to-storage checkpoint and a backend kernel"
            )
        elif checkpoint.binding is not schedule._storage_binding:
            limit = "the retained source checkpoint belongs to an earlier schedule"
        elif checkpoint.result.evidence is None:
            limit = (
                checkpoint.result.evidence_limit or "requires checked modulo storage"
            )
        elif not schedule.buildable[0]:
            limit = schedule.buildable[1]
        else:
            try:
                _source_order(checkpoint)
            except UnsupportedInput as exc:
                limit = str(exc)
        linearized = failure = None
        if not limit:
            try:
                kernel = _physical_kernel(schedule)
                if precise:
                    kernel = _transport(kernel, checkpoint)
                linearized = _linearized(kernel)
            except UnsupportedInput as exc:
                limit = str(exc)
            except Exception as exc:  # noqa: BLE001 - report through lanky's dispatcher
                failure = exc
        return cls(
            schedule, checkpoint, kernel, linearized, versions, limit, failure, precise
        )

    def __repr__(self) -> str:
        return f"SequentialScheduleCheck({self.schedule.term.name!r})"

    def fact(self) -> Fact:
        key = LoopyKeyBuilder()
        source_id = self.checkpoint.identifier if self.checkpoint is not None else None
        physical_key = None if self.kernel is None else key(self.kernel)
        final_key = None if self.linearized is None else key(self.linearized)
        return Fact(
            id=self.schedule._fact_id(
                "scheduled-order",
                self.schedule._steps,
                key((1, self.versions, source_id, physical_key, final_key)),
            ),
            kind="scheduled-order",
            statement=(
                "the scheduled kernel binds every guarded assignment of the fused "
                "source loop and executes them in its sequential order"
            ),
            term=self,
            where=self.schedule._kernel_where(),
            owner=self.schedule.term.name,
            rests_on=(source_id,) if source_id else (),
            provenance={
                "precise_window_pairs": self.precise,
                "scope": "actual linearized kernel, single sequential launch and loop",
                "schema": 1,
                "versions": list(self.versions),
                "source_fact": source_id,
                "input_key": physical_key,
                "schedule_key": final_key,
                "target": self.schedule.target,
            },
        )

    def establish(self, fact: Fact, oracle: Any) -> Fact:
        if self.failure is not None:
            raise self.failure
        if self.limit or self.versions != _versions():
            return fact.with_status(
                Status.ASSUMED,
                oracle.name,
                declined=self.limit or "different checker tool versions",
            )
        checkpoint = self.checkpoint
        if checkpoint.binding is not self.schedule._storage_binding or (
            checkpoint.snapshot_key != LoopyKeyBuilder()(self.schedule._kernel)
        ):
            return fact.with_status(
                Status.ASSUMED,
                oracle.name,
                stale=True,
                declined="the source checkpoint belongs to another snapshot",
            )
        try:
            physical = _physical_kernel(self.schedule)
            if self.precise:
                physical = _transport(physical, checkpoint)
            if physical != self.kernel:
                return fact.with_status(
                    Status.ASSUMED,
                    oracle.name,
                    stale=True,
                    declined="the executable kernel changed since schedule capture",
                )
            recorded = self.fact()
            if (
                fact.id != recorded.id
                or fact.kind != recorded.kind
                or fact.statement != recorded.statement
                or fact.rests_on != recorded.rests_on
            ):
                raise InvalidStorageEvidence("recorded schedule claim or inputs differ")
            if not self.schedule._storage_checkpoints or (
                checkpoint is not self.schedule._storage_checkpoints[-1]
            ):
                raise InvalidStorageEvidence(
                    "checkpoint differs from the retained phase"
                )
            for phase in (
                checkpoint.input_fact(self.schedule),
                checkpoint.fact(self.schedule),
            ):
                checked = oracle.establish(phase)
                if checked.status is not Status.DECIDED:
                    return fact.with_status(
                        checked.status,
                        oracle.name,
                        **{
                            key: value
                            for key, value in checked.provenance.items()
                            if key in {"reason", "declined", "stale"}
                        },
                        phase=phase.id,
                    )
            axis, order = _source_order(checkpoint)
            expected = checkpoint.result.kernel
            name = expected.default_entrypoint.name
            edge = _window_edge(checkpoint, axis, order) if self.precise else None
            raw = _program(
                expected, self.kernel, order, expected.callables_table[name], edge
            )
            _require(
                raw.state == expected.default_entrypoint.state
                and raw.linearization == expected.default_entrypoint.linearization,
                "physical input has an unexpected scheduling state",
            )
            typed = _typed(expected)
            actual = _program(
                expected, self.linearized, order, typed.callables_table[name], edge
            )
            _require(
                actual.state == KernelState.LINEARIZED,
                "backend kernel has no linearization",
            )
            seq = tuple(actual.linearization or ())
            expected = (
                CallKernel(actual.name),
                EnterLoop(axis),
                *(RunInstruction(iid) for iid in order),
                LeaveLoop(axis),
                ReturnFromKernel(actual.name),
            )
            _require(
                seq == expected,
                "actual launch, loop nest or instruction sequence "
                "does not realize the complete source order",
            )
        except UnsupportedInput as exc:
            return fact.with_status(Status.ASSUMED, oracle.name, declined=str(exc))
        except InvalidStorageEvidence as exc:
            return fact.with_status(Status.REFUTED, oracle.name, reason=str(exc))
        return fact.with_status(
            Status.DECIDED,
            oracle.name,
            trust_class=oracle.trust_class(),
            detail=f"in loop {axis}, {order[0]} precedes {order[1]} in each iteration",
            endpoints=list(order),
            iname=axis,
        )
