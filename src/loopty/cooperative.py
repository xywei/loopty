"""Check the two phases of a work-group exchange in Loopy's launch order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import loopy as lp
from loopy.diagnostic import LoopyError
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)

from loopty.execution_evidence import _linearized
from loopty.storage import UnsupportedStoragePlan

if TYPE_CHECKING:
    from loopty.schedule import Schedule


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise UnsupportedStoragePlan(f"scratchpad exchange requires {reason}")


def _verify_order(items, loops, writer, reader):
    """One launch, one nest, all lanes writing and then all lanes reading.

    The reuse fence can be at the tail of a round or the head of the next.
    Even a single sequential loop needs this check, since its range may
    depend on runtime sizes.
    """
    seq = list(items)
    _require(
        len(seq) >= 2
        and isinstance(seq.pop(0), CallKernel)
        and isinstance(seq.pop(), ReturnFromKernel),
        "one launch",
    )
    for name in loops:
        _require(
            len(seq) >= 2
            and seq.pop(0) == EnterLoop(name)
            and seq.pop() == LeaveLoop(name),
            "the checked serial loop order",
        )

    def fence(item):
        return (
            isinstance(item, Barrier)
            and item.synchronization_kind == item.mem_kind == "local"
            and item.originating_insn_id is None
        )

    _require(
        len(seq) >= 3,
        "a local memory fence between fill and read",
    )
    head = fence(seq[0])
    tail = fence(seq[-1])
    _require(not loops or head or tail, "a local memory fence before reuse")
    body = seq[int(head) : len(seq) - int(tail)]
    _require(
        len(body) == 3
        and body[0] == RunInstruction(writer)
        and fence(body[1])
        and body[2] == RunInstruction(reader),
        "a local memory fence between fill and read",
    )


def checked_exchange(schedule: Schedule, array: str):
    """Return the verified linearization for execution, or refuse the mapping."""
    from loopty.schedule import _full_simd_lanes, _nests

    window = schedule.windows[array]
    _require(
        schedule.target == "opencl"
        and schedule.kernel is not None
        and schedule.buildable[0]
        and len(window.producers) == len(window.readers) == 1,
        "a buildable OpenCL kernel with one writer and one reader",
    )
    producer, consumer = window.producer.id, window.readers[0].id
    ids = schedule.lowering.insn_ids
    writer, reader = ids[producer], ids[consumer]
    nests = _nests(schedule._layout, schedule._order, schedule._tags)
    loops = nests[producer]
    _require(
        loops == nests[consumer]
        and schedule._layout.index(producer) < schedule._layout.index(consumer)
        and not schedule._strides,
        "a common serial nest with the writer first",
    )
    try:
        unit = _linearized(schedule.kernel)
        entry = unit.default_entrypoint
        _require(
            len(entry.instructions) == 2 and set(entry.id_to_insn) == {writer, reader},
            "just two scalar assignments",
        )
        fill, use = entry.id_to_insn[writer], entry.id_to_insn[reader]
        (name,) = fill.assignee_var_names()
        _require(
            name in entry.temporary_variables
            and entry.temporary_variables[name].address_space == lp.AddressSpace.LOCAL
            and name in use.read_dependency_names()
            and name not in fill.read_dependency_names(),
            "a local temporary connecting the two phases",
        )
        # No lane-dependent loop bounds or predicates around a group fence.
        widths = set()
        for insn in (fill, use):
            lanes = [i for i in insn.within_inames if schedule._tags.get(i) == "l.0"]
            _require(
                len(lanes) == 1 and not insn.predicates,
                "one unconditional local axis l.0 in both phases",
            )
            lane = lanes[0]
            width = entry.get_constant_iname_length(lane)
            widths.add(width)
            _require(
                _full_simd_lanes(entry, lane, width)
                and all(
                    i in loops
                    or i == lane
                    or schedule._tags.get(i, "").startswith("g.")
                    for i in insn.within_inames
                ),
                "all lanes active at each loop iteration",
            )
        _require(len(widths) == 1, "equal lane counts in both phases")
        _verify_order(entry.linearization, loops, writer, reader)
        return unit
    except LoopyError as exc:
        raise UnsupportedStoragePlan(
            f"cannot schedule scratchpad exchange: {exc}"
        ) from exc
