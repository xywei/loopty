"""Schedules: loop transformations as casts, checked one at a time.

A transformation is untrusted. ``.split``, ``.tile``, ``.interchange``,
``.skew``, ``.affine``, ``.tag``, ``.realize`` and ``.atomic`` apply the
corresponding loopy transform and then hand the result to a small checker,
which asks isl two questions: is the reindexing a bijection on statement
instances, and is the new execution order monotone on the dependence relation?
Parallel inames (``g.*``, ``l.*``, ``ilp``, ``vec``) carry no order, so they
are dropped from the order before the second question is asked, and a
hardware axis (``g.*``, ``l.*``) also may not join two work items by a
dependence (see "Work items" below).
This is the de Bruijn criterion applied to scheduling: any Python
transformation is admissible because its output is checked, not its code.

Three things have to be written down for those two questions to be askable.

*One instance space.* A statement instance is encoded as ``[s, x0, ..., x_{W-1}]``
with ``s`` the statement's position in the term and ``x_j`` the value of its
``j``-th coordinate, padded with zeros. All statements then live in one isl space,
so the dependence relation is a single map and not a union over pairs of spaces,
and ``loopty.oracle``'s primitives apply directly.

*A reindexing map per transformation.* Splitting replaces a coordinate by two
related ones, skewing shifts one by another, and interchanging and tagging change
no coordinate at all: they change only the order. Each transformation states its
map as an isl map from the loops it replaces to the loops that replace them, and
isl decides whether it is a bijection on the instances that exist. ``.affine``
takes that map from the caller, so split, tile and skew are three ways of
writing particular affine maps, and the diamond ``(t, i) -> (t + i, t - i)`` is
a fourth that none of them can write. A tag belongs to a loop, so a step that
replaces loops (``.split``, ``.tile``, ``.affine``) refuses a loop that carries
one, and the loops it makes are tagged after it.

*An order as a map into logical time.* The time of an instance is
``[c_0, i_0, c_1, i_1, ..., c_k]``: the loop values interleaved with constants
that place the statement among its siblings at each nesting level, which is the
standard way of making "the order the source is written in" a lexicographic
comparison. Dropping the parallel inames from that vector is what makes tagging
checkable: two instances that differ only in a parallel iname get the same time,
so a dependence between them is no longer ordered forward, and the cast is
rejected.

The order checked is also the order imposed: every accepted step sets loopy's
loop priority to the nest it just checked, so the generated code runs the nest
the checker approved rather than one loopy chose for itself. loopy takes a
priority as a preference, though, and drops one it cannot keep; a nest it
cannot keep is therefore refused as unbuildable (below), rather than left for
loopy to replace with a nest nobody checked.

A rejected cast raises :class:`IllegalCast` carrying ``witness``, the pair of
statement instances the transformation would reorder. That is the difference
between "tiling is illegal here" and "instance (0, 8) writes what instance
(1, 7) reads, and your tiling runs them the other way round". The refuted fact
the exception carries says the same thing: its ``reason`` is the exception's
message, which is what lanky prints under a ``REFUTED`` line.

Work items
----------

A loop on a hardware axis is more than unordered. loopy runs it as the launch
grid, outside every loop of the kernel: each work item runs the whole kernel at
its own value of the loop, and nothing in a kernel orders two work items
through global memory. There is no barrier across groups, loopy puts one
between the work items of a group only for a local temporary, and its own
check of the barriers a kernel needs asks about pairs of instructions, so a
statement that depends on itself across a sequential loop is never asked
about. Leaving the hardware loop out of the time vector reads as "the loops
around it order everything else", and on a device they order nothing between
two work items: ``jacobi`` with ``i`` on ``g.0`` reads at step ``t + 1`` what
the neighbouring group wrote at step ``t``, with no barrier between them.

The second question has a second half, asked when the order passes. A
dependence across work items requires synchronization. For a two-phase
OpenCL scratchpad exchange within one group, :mod:`loopty.cooperative`
checks a uniform local fence before reading and before any reuse in the
actual launch. Other dependences must stay on a single work item.
An instance's work item along an axis is the value of its loop on that axis,
counted from where loopy starts that loop (see :func:`_work_items`).
A statement with no loop on an axis that another statement uses runs on
every work item of it, as loopy would run it, so every dependence to or
from it joins two work items.
The loop of a sum is not a loop of its statement here: the whole sum happens
inside one instance. loopy runs a sum on a local axis as partial sums on every
work item of the axis, combined through local memory with barriers between
them, and then stores the result from one work item. So what the sum's body
reads is read on every work item of the axis, and what the statement's own
instruction reads and writes, on one, the same one for every statement whose
sum is on the axis. Local sums stay allowed, and so does a sum's result read
by another statement's instruction; read in the body of another sum, or of
the same sum at a later step, it is refused, as loopy refuses it for want of
a global barrier, and so is a sum that reads the cell its own statement
writes, which is one instance (see :func:`_within_instances`). ``ilp`` and
``vec`` loops run inside one work item, and only lose their order. A refusal
names the dependence and the two work items: ``u[t + 1, i] = (u[t, i - 1] +
u[t, i + 1]) / 2 (stencil_skew.py:62) at t=0, i=1 writes u[1, 1], read by the
same statement at t=1, i=2 on another work item``, each instance by the
statement as the source writes it (:func:`loopty.source.instances_text`).
Lean is asked the same, from the work items each step records
(:attr:`Step.work`): two instances on one work item, or in one work group
for the checked exchange (:func:`loopty.obligations.cast_obligation`).

A program zeroes each array it makes in a statement of its own, in loops the
file never wrote. Those loops go on the axis of the loop that stores the
array along the same axis of it, so ``fused.on_groups(l2p.unpack.box)``
zeroes each box's
cells on the work item that stores them (see :meth:`Schedule.tag`), and the
check asks about the zeros as about any statement.

Legal is not the same as buildable
----------------------------------

The two isl questions are about meaning, and meaning is all isl can see. A
transformation can preserve it and still be one the backend cannot generate
code for. loopy 2025.2 has such limits, two of which the design's own spmv
device schedule walks into: it will not put a hardware axis (``g.*``, ``l.*``)
inside a loop whose bound comes from an array, which is exactly what a CSR
inner loop is, and it will not generate a reduction whose inames are partly
parallel and partly sequential. The others known are about reductions too (a
hardware axis on one nested in another, a reduction on a group axis or across
two local axes, a local axis whose extent has no numeric maximum), about
hardware axes (numbered from 0 with none left out, one loop of an instruction
per axis, every instruction on every axis the kernel uses), about loops loopy
writes out (``unr``, ``ilp`` and ``vec`` need a length that is a number when
the code is generated), about order (a loop put outside a loop loopy nests it
inside, which loopy cannot run in that order), and about the target itself
(the C target has no hardware axes). None is a wrong verdict about the cast,
and none used to be reported: the casts were all ``DECIDED`` and loopy then
threw during code generation, several steps away from the line that caused
it, or ran a nest of its own choosing.

So every accepted step is asked a third question, this one about the target
rather than about meaning, and its answer is a fact of kind ``buildable``
decided by ``loopy-target``. A schedule that fails it still exists, still
carries its ``DECIDED`` cast facts, and still reports what it is: the refusal
happens when something asks for code (see :class:`UnbuildableSchedule`), which
is the moment the claim actually matters. The question is about the schedule
as it stands, so it is asked again after every step, and a later step can put
right what an earlier one broke: an interchange that puts a row loop back
outside its fiber makes a tiled ragged loop buildable again, and the schedule
then carries no ``buildable`` fact, as any buildable schedule does. A kernel
the rewrite of :meth:`Schedule.affine` could not write stays unwritten.

Fact ids
--------

A fact's id names the schedule it is about, precisely enough to tell it from
every other schedule of every kernel: the kernel's definition, then every
step up to the one the fact is about, with every argument it was given
(:meth:`Schedule.fact_id`). What a step means is the same on every target,
so a cast's facts leave the target out, and a schedule retargeted
(:meth:`Schedule.retarget`) shares them with the one it was retargeted from:
a file that keeps ``fused`` for C and
``fused.retarget("opencl").on_groups(l2p.unpack.box)`` for a device lists each
fusion once. What the target builds is not, and a
``buildable`` fact, like the agreement a run records, names the target before
the steps. The definition is the module the
kernel's file's path gives it, its qualified name and its line, through
:func:`lanky.ledger.fact_id`, as every fact of the kernel itself is keyed, so
two kernels of one name, one defined in a file and one imported into it, keep
their schedules' facts apart. Two schedules of one kernel in one file keep
theirs apart too, since a ledger keeps one fact per id, while two that share
their first steps share the facts about those steps, which are the same
claims. Two kernels one definition makes, as a factory does each time it is
called, share every id, and their schedules' facts are two claims of each,
which ``loopty run`` refuses as ``lanky check`` does (see :mod:`loopty.cli`).
:attr:`Schedule.key` is the readable call text, which names the kernel by its
name.

Maps whose image has holes
--------------------------

An affine map need not be unimodular. The diamond ``(t, i) -> (t + i, t - i)``
has determinant ``-2``: its image is only the points whose two coordinates have
the same parity, and ``t`` is ``(a + b) / 2`` there, not an integer affine
expression of the new loops. The checker does not care, because isl reasons
about that image exactly. loopy does: ``lp.map_domain`` and
``lp.affine_map_inames`` both solve for each old iname with a unit coefficient
and refuse this map. So the kernel is rewritten here instead, from the same isl
map (see :func:`_affine_kernel`): the new domain is the image isl computes, with
the parity as an existentially quantified constraint, and each old iname becomes
the quasi-affine expression isl gives for the inverse, ``floor((a + b)/2)``.
loopy 2025.2 generates correct code for that kernel, and for one tiled after
it, but it enumerates the image's bounding loops and tests the parity with an
``if`` inside the innermost one, so half the iterations of that loop do
nothing. The kernel code is generated from therefore counts the steps of such
a loop instead, ``b = 2*b_step - a`` (see :func:`_stepped` and
:attr:`Schedule.strides`), and meets only the points of the image. The answer
is recorded in ``docs/loopy-notes.md``, note 13.

A map per statement
-------------------

Two statements that feed each other in one loop nest often need to move
differently: the coupled acoustic pair of ``examples/wavefront_acoustic.py``
tiles in diamonds only once its second statement sits half a step after the
first. The checker needs nothing new for that, because an instance already
carries its statement: :func:`_step_map` takes a map per statement, and the
two questions are asked of the maps together, over every dependence between
the statements and within each. The kernel does: loopy gives a loop one
domain, and the statements of a loop have to keep sharing it to keep
interleaving. So their loops run over the union of the images, and each
statement is predicated on its own image and uses its own inverse (see
:func:`_affine_kernel`); for the acoustic pair the images are the points
where ``a + b`` is even and those where it is odd, and every point of the
loops is one statement's.

Fusion
------

The maps per statement need not take the same loops. Two statements in two
loops one after the other, as a program's two calls are (:mod:`loopty.compose`),
take each its own loop to one new loop, ``{ flux_S0[j] -> [j];
divergence_S0[i] -> [j] : j = i + 1 }``, and that is a fusion: the checker
asks its two questions as for any map per statement, the time map puts the
statements in the one loop in the order the term has them, and a dependence
from the producer to a consumer that would now run first is refused with the
pair. :meth:`Schedule.fuse` builds that map from the two statements' loops and
a shift. In the kernel each statement's loops were a domain of their own;
they go, and the new loops get one domain, the union of the images, each
statement predicated on its own (:func:`_fused_plan`). The instructions'
dependencies, which the lowering drew by array in the order of the term, are
drawn again from the dependences in the new order
(:meth:`Schedule._ordered_by_dependences`).

Updates, and atomics
--------------------

A statement that adds to the cell it writes values that read nothing else of
the array, ``y[cell[c, k]] += yl[c, k]``, is an update
(:attr:`loopty.term.Stmt.exactness`). Two updates of one cell give the same
sum in either order, to the class of the accumulation, so they are no
dependence (:func:`_dependences`, :func:`loopty.flow.dependences`), and a
step may reorder them, which reassociates the sum and is recorded as
:meth:`Schedule.realize` records a tree. What a step may not do is run two of
them at the same time, on two work items or with the same time in its order,
which a hardware axis, ``ilp`` or ``vec`` gives them: each update reads the
cell, adds and stores, and one can overwrite what the other added. Such a
step is refused with the pair (:meth:`Schedule._concurrent_updates`) until
:meth:`Schedule.atomic` makes the array's updates atomic, which on OpenCL
is loopy's ``AtomicUpdate``. Exact floating-point updates and sums keep
their order. Fixed-width integer additions preserve every bit in any order.

A witness from the example inputs
---------------------------------

A subscript read from an array, ``y[cell[c, k]]``, is no expression isl
reads, so the dependences through it are over every cell of the array, and a
pair isl picks out of them need not touch one cell. A refusal over such a
dependence names, where there is one, a pair that does on an input: the
schedule's example inputs, the module's ``example_inputs()``, then inputs
drawn from the types, each interpreted with a log of the cells it touched
(:meth:`Schedule._real_pair`, :func:`loopty.interpret.interpret`), with what
the subscript read there: ``y[cell[c, a]] += reduce_sum(...) (assembly.py:241)
at c=0, a=2 and at c=1, a=1 both update y[3] on example_inputs() (nc=2,
nv=4), where cell[0, 2] = 3 and cell[1, 1] = 3``.
Where none has one, the message says the pair is isl's.

Storing less
------------

An array a program makes is a temporary of its kernel, stored in full from
the call that writes it to the calls that read it. :meth:`Schedule.substitute`
stores none of it: a pointwise producer becomes a substitution rule (loopy's
``assignment_to_subst``), computed again at every read. That reorders no
instance and is not a cast; it changes what the instances read, and is legal
when each read is of a cell the producer stored before it (the
``definedness`` fact) and the producer's own reads would see the same cells
where the value is now computed. The second is a question about dependences:
those of the producer's reads are carried over to the reads that replace them,
those of the statements that no longer run are dropped, and the schedule's
order has to run the result forward. Every later step is checked against
that, the dependences of the program as it then runs, so a loop that carried
the array from one step to the next may go on a hardware axis once the array
is computed where it is read. Contraction, keeping only the cells live at
once, is not done.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import itertools
import os
import re
import sys
import sysconfig
import threading
import weakref
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import fact_id
from pymbolic.mapper.substitutor import substitute

from loopty import build_cache, idx
from loopty import oracle as isl_oracle
from loopty.description import MapText, Unstatable, describe, map_text, map_text_of
from loopty.flow import bounds_dimension, independent_fibers
from loopty.handles import (
    Array,
    Call,
    Condition,
    Expression,
    Handle,
    Kept,
    Loop,
    LoopExpression,
    SizeExpression,
    Statement,
    _Index,
    _Several,
    binders_of,
    statement_names,
)
from loopty.handles import (
    _index as _handles_of,
)
from loopty.hoist import hoist_invariants
from loopty.isl_reading import declining_methods
from loopty.lower import (
    HostLanes,
    HostThreads,
    Lowering,
    _plain,
    _reduction_nesting,
    _sanitize,
    is_reserved,
    lower_generic,
    reductions_of,
    with_host_flags,
)
from loopty.named import as_isl, domains_of, guarded_domain, to_named, with_domains
from loopty.obligations import IslOnly
from loopty.reduction_endpoints import ReductionEndpoints, local_reduction_endpoints
from loopty.source import Named, as_spelled, instances_text
from loopty.term import Stmt, Term, commutes
from loopty.typing import layout_fact_ids

if TYPE_CHECKING:
    from loopty.compiled import Compiled

__all__ = [
    "IllegalCast",
    "Schedule",
    "UnbuildableSchedule",
    "definition_of",
    "parallel_tag",
]

#: Lock protecting per-Schedule weak launch caches.
_SCHEDULE_LAUNCH_LOCK = threading.RLock()


@dataclass(frozen=True)
class _WorkgroupPlan:
    """Deferred adaptive OpenCL work-group packing plan attached to a Schedule."""

    base: Schedule
    loops: tuple[Any, ...]
    prefer_inner: bool = True
    fallback: str = "shrink"
    device: Any = None
    target_wg: int | None = None


def _resolve_device_object(device: Any) -> Any:
    """Extract an OpenCL device-like object from a Device, Queue, or Context."""
    if device is None or isinstance(device, str):
        return None
    if hasattr(device, "device"):
        return device.device
    if hasattr(device, "devices") and device.devices:
        return device.devices[0]
    return device


def _is_cpu_device(device: Any) -> bool:
    """Whether ``device`` represents an OpenCL CPU device or ``"cpu"``."""
    if device == "cpu":
        return True
    resolved = _resolve_device_object(device)
    if resolved is None:
        return False
    dev_type = getattr(resolved, "type", 0)
    # OpenCL CL_DEVICE_TYPE_CPU == 2, CL_DEVICE_TYPE_GPU == 4
    return isinstance(dev_type, int) and bool(dev_type & 2) and not bool(dev_type & 4)


def _prev_pow2(n: int) -> int:
    """Largest power of two ``<= n`` (at least 1)."""
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _clamp_2d_tile(
    tile: tuple[int, int], device: Any, *, prefer_inner: bool = True
) -> tuple[int, int]:
    """Clamp a concrete ``(in_wg, out_wg)`` tile to ``device`` work-group limits."""
    in_wg, out_wg = max(1, int(tile[0])), max(1, int(tile[1]))
    resolved = _resolve_device_object(device)
    if resolved is None:
        return (in_wg, out_wg)
    max_wg = getattr(resolved, "max_work_group_size", None)
    if not (isinstance(max_wg, int) and max_wg >= 1):
        max_wg = None
    if max_wg is not None and max_wg <= 1:
        return (1, 1)
    max_items = getattr(resolved, "max_work_item_sizes", None)
    max_l0: int | None = None
    max_l1: int | None = None
    if isinstance(max_items, Sequence) and not isinstance(max_items, str | bytes):
        if len(max_items) >= 1 and isinstance(max_items[0], int):
            max_l0 = max(1, int(max_items[0]))
        if len(max_items) >= 2 and isinstance(max_items[1], int):
            max_l1 = max(1, int(max_items[1]))
    if prefer_inner:
        if max_l0 is not None and in_wg > max_l0:
            in_wg = _prev_pow2(max_l0)
        out_lim = max_l0 if in_wg == 1 else max_l1
        if out_lim is not None and out_wg > out_lim:
            out_wg = _prev_pow2(out_lim)
    else:
        if max_l0 is not None and out_wg > max_l0:
            out_wg = _prev_pow2(max_l0)
        in_lim = max_l0 if out_wg == 1 else max_l1
        if in_lim is not None and in_wg > in_lim:
            in_wg = _prev_pow2(in_lim)
    if max_wg is not None and in_wg * out_wg > max_wg:
        if prefer_inner:
            if out_wg > 1:
                budget = max_wg // in_wg
                out_wg = _prev_pow2(budget) if budget >= 2 else 1
            if in_wg * out_wg > max_wg and in_wg > 1:
                budget = max_wg // out_wg
                in_wg = _prev_pow2(budget) if budget >= 2 else 1
        else:
            if in_wg > 1:
                budget = max_wg // out_wg
                in_wg = _prev_pow2(budget) if budget >= 2 else 1
            if in_wg * out_wg > max_wg and out_wg > 1:
                budget = max_wg // in_wg
                out_wg = _prev_pow2(budget) if budget >= 2 else 1
    return (in_wg, out_wg)


def _apply_wg_tile(
    base: Schedule,
    loops: tuple[Any, ...],
    tile: tuple[int, int],
    *,
    prefer_inner: bool = True,
) -> Schedule:
    """Apply concrete ``(in_wg, out_wg)`` work-group packing onto ``base``."""
    in_wg, out_wg = int(tile[0]), int(tile[1])
    if len(loops) == 1:
        (outer,) = loops
        if out_wg <= 1:
            return base.on_groups(outer)
        return (
            base.split(outer, out_wg)
            .on_groups(outer.outer, axis=0)
            .on_items(outer.inner, axis=0)
        )
    outer, inner = loops
    if in_wg <= 1 and out_wg <= 1:
        return base.on_groups(outer)
    if in_wg <= 1 and out_wg > 1:
        return (
            base.split(outer, out_wg)
            .on_groups(outer.outer, axis=0)
            .on_items(outer.inner, axis=0)
        )
    if in_wg > 1 and out_wg <= 1:
        if prefer_inner:
            return (
                base.split(inner, in_wg)
                .on_groups(inner.outer, axis=0)
                .on_groups(outer, axis=1)
                .on_items(inner.inner, axis=0)
            )
        return (
            base.split(inner, in_wg)
            .on_groups(outer, axis=0)
            .on_groups(inner.outer, axis=1)
            .on_items(inner.inner, axis=0)
        )
    if prefer_inner:
        return (
            base.split(outer, out_wg)
            .split(inner, in_wg)
            .on_groups(inner.outer, axis=0)
            .on_groups(outer.outer, axis=1)
            .on_items(inner.inner, axis=0)
            .on_items(outer.inner, axis=1)
        )
    return (
        base.split(outer, out_wg)
        .split(inner, in_wg)
        .on_groups(outer.outer, axis=0)
        .on_groups(inner.outer, axis=1)
        .on_items(outer.inner, axis=0)
        .on_items(inner.inner, axis=1)
    )

#: Iname tags that impose no order: two instances differing only in such an
#: iname may run in either order, or at the same time. ``ilp`` and ``vec`` are
#: among them although neither is launched in parallel: loopy runs such a loop
#: around each instruction of its body separately (unrolled, or in vectors),
#: so two statements of the loop no longer interleave as the source wrote.
#: ``g.*`` and ``l.*`` are launched in parallel, and the other loops do not
#: order their instances either; :func:`_work_items` is the rest of that.
_C_SIMD_TAGS = {"c_vec", "omp_simd"}

#: The host's own concurrency on the C target, which loopy 2025.2 has no tag
#: for: ``"threads"``, the iterations of a loop on OpenMP threads
#: (:meth:`Schedule.parallel`), and ``"lanes"``, in vector lanes
#: (:meth:`Schedule.simd`). loopy runs the loop in sequence, and loopty's C
#: code puts the pragma before it (:class:`loopty.lower.HostThreads`).
# omp_simd requests the same code generation as simd(), with an additional
# full-width split requirement checked on every subsequent schedule step.
_HOST_TAGS = {"threads": HostThreads, "lanes": HostLanes, "omp_simd": HostLanes}

#: Host vector-lane tags that cannot host OpenMP atomic updates.
_HOST_SIMD_TAGS = {"lanes", "omp_simd"}

PARALLEL_TAG_PREFIXES = ("g.", "l.", "ilp", "vec")


def parallel_tag(tag: str) -> bool:
    """Does ``tag`` mark an iname as carrying no order?"""
    return (
        tag in _C_SIMD_TAGS
        or tag in _HOST_TAGS
        or any(tag.startswith(prefix) for prefix in PARALLEL_TAG_PREFIXES)
    )


# {{{ where a schedule and its steps are written

#: The line a step being replayed was first taken at (see :func:`_replaying`):
#: its facts stay at that line, not at the code that replays it.
_REPLAYED_AT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "loopty_replayed_at", default=None
)


def _author_namespace() -> dict[str, Any] | None:
    """The namespace that constructed this schedule or took its last step."""
    frame = _source_frame()
    return frame.f_globals if frame is not None else None


def _called_at() -> str:
    """``file:line`` of the code that called into loopty, or ``""``.

    The innermost frame outside this module that is no part of the standard
    library or an installed package: the line of the step,
    ``.split(mass_action.c, 4)``, which in a chain written over several lines
    is a line of its own, or of ``Schedule(...)``. A step being replayed is
    at the line it was first taken at (:func:`_replaying`). ``""`` where
    loopty or lanky made the call, as ``loopty run`` makes a schedule for a
    kernel the file schedules nowhere, or where no code of the user's calls:
    whoever asked places its facts at the kernel then.
    """
    replayed = _REPLAYED_AT.get()
    if replayed is not None:
        return replayed
    frame = _source_frame()
    if frame is None:
        return ""
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"


def _source_frame() -> Any:
    """The user frame responsible for a step, beyond wrappers and replay code."""
    frame: Any = sys._getframe(1)
    while frame is not None:
        module = str(frame.f_globals.get("__name__", ""))
        if module in (__name__, "loopty.implementation"):
            # a step taking another through a decorator: on_groups is a tag
            frame = frame.f_back
            continue
        if module.split(".", 1)[0] in ("loopty", "lanky"):
            return None
        filename = frame.f_code.co_filename
        if not _library_file(filename):
            return frame
        frame = frame.f_back
    return None


@functools.lru_cache(maxsize=256)
def _library_file(filename: str) -> bool:
    """Whether ``filename`` is code of no user's: the standard library's, a package's.

    A body made by ``exec`` (``<string>``) counts as one, since no line of
    a file names it.
    """
    if not filename or filename.startswith("<"):
        return True
    return os.path.realpath(filename).startswith(_library_roots())


_LIBRARY_ROOTS: tuple[str, ...] = ()


def _library_roots() -> tuple[str, ...]:
    """The directories the standard library and installed packages are in."""
    global _LIBRARY_ROOTS  # noqa: PLW0603 - computed once, on first use
    if not _LIBRARY_ROOTS:
        paths = sysconfig.get_paths()
        roots = {
            paths[key]
            for key in ("stdlib", "platstdlib", "purelib", "platlib")
            if key in paths
        }
        roots |= {sys.prefix, sys.base_prefix, sys.exec_prefix}
        _LIBRARY_ROOTS = tuple(
            sorted({os.path.join(os.path.realpath(root), "") for root in roots})
        )
    return _LIBRARY_ROOTS


def _replaying(
    schedule: Schedule, steps: Sequence[tuple[str, tuple, dict]], at: Sequence[str]
) -> Schedule:
    """``schedule`` with ``steps`` taken again, each at the line ``at`` gives it."""
    for (method, args, kwargs), line in zip(steps, at, strict=True):
        token = _REPLAYED_AT.set(line)
        try:
            schedule = getattr(schedule, method)(*args, **kwargs)
        finally:
            _REPLAYED_AT.reset(token)
    return schedule


# }}}


def _illegal_cast_fix_hint(message: str, fact: Any) -> str:
    """Actionable one-line fix suggestion for an :class:`IllegalCast`."""
    kind = getattr(fact, "kind", "") if fact is not None else ""
    if kind == "exactness" or "reassociates an exact" in message:
        return (
            "Declare the output with Real (which defaults to 'reassoc') or "
            "allow reassociation if floating-point reordering is acceptable."
        )
    if kind == "disjoint-writes" or "same cell" in message or "atomic" in message:
        return (
            "Serialize the conflicting loop, mark the target array with "
            "schedule.atomic(...), or prove distinctness with Distinct[Fin[n]]."
        )
    if kind == "bijective" or "not a bijection" in message:
        return (
            "Supply a one-to-one (bijective) affine map covering every "
            "iteration point of the statement domain."
        )
    if "window" in message or "contract(" in message:
        return (
            "Widen the contracted window (more slots) or apply contract(...) "
            "after the loop transformation."
        )
    if (
        "work item" in message
        or "tag(" in message
        or "on_groups(" in message
        or "on_items(" in message
    ):
        return (
            "Parallelize an independent loop (or skew/synchronize across the "
            "dependence) instead of mapping a loop-carried dependence onto "
            "parallel workers."
        )
    return (
        "Preserve the dependence direction (for example, skew before tiling "
        "or keep the dependent loop sequential)."
    )


def _format_illegal_cast(
    message: str,
    witness: Any,
    fact: Any,
    instances: tuple[str, ...],
    fix: str | None = None,
) -> str:
    """Format an :class:`IllegalCast` with crisp Error / Where / Witness / Fix lines."""
    kind = getattr(fact, "kind", "") if fact is not None else ""
    step = message.split(" illegal:", 1)[0] if " illegal:" in message else ""
    where_parts: list[str] = []
    if step:
        where_parts.append(step)
    fact_where = getattr(fact, "where", "") if fact is not None else ""
    if fact_where:
        where_parts.append(str(fact_where))
    lines = [
        message,
        f"Error: IllegalCast ({kind})" if kind else "Error: IllegalCast",
    ]
    if where_parts:
        lines.append(f"Where: {' at '.join(where_parts)}")
    if instances:
        lines.append(f"Witness: {' -> '.join(instances)}")
    elif witness is not None:
        lines.append(f"Witness: {witness!r}")
    lines.append(f"Fix: {fix or _illegal_cast_fix_hint(message, fact)}")
    return "\n".join(lines)


def _unbuildable_fix_hint(reason: str, target: str, step: str | None) -> str:
    """Actionable one-line fix suggestion for an :class:`UnbuildableSchedule`."""
    low = reason.lower()
    if "ragged fiber" in low or "data-dependent" in low:
        return (
            "Keep the ragged loop sequential or use Schedule.parallel_reduce(...) "
            "on a reduction binder instead of tagging the ragged axis directly."
        )
    if "finite constant bound" in low or "scratch array" in low:
        return (
            "Bound the scratch extent with a Const[...] or finite size, add "
            "schedule.assume(...), or move it to global memory via "
            "set_memory(..., 'global')."
        )
    if "omp_simd" in low:
        return (
            "Split the loop by a constant width >= 2 with full SIMD lanes on "
            "target='c' before tagging 'omp_simd'."
        )
    if "not one basic set" in low or "ordered outside" in low:
        return (
            "Keep dependent inner loops inside their parent loop, or adjust "
            "the tiling/order so the domain stays a single basic set."
        )
    if step:
        return f"Inspect schedule.history and adjust or remove step {step}."
    return f"Adjust the schedule steps for the {target} target."


class IllegalCast(TypeError):
    """A transformation that would change the meaning of the program.

    ``witness`` is a ``(source_instance, sink_instance)`` pair from the isl
    oracle, and ``str()`` renders the explanation: which dependence, which two
    instances, and which way round the new order would run them, followed by
    structured ``Error / Where / Witness / Fix`` lines. ``summary`` holds the
    concise single-line explanation (matching ``fact.provenance['reason']``).
    ``fact`` is the ``REFUTED`` ledger entry, carried on the exception because
    the schedule that would have held it was never built; its ``reason`` is
    this summary, and its ``witness`` this witness when isl gave one. A
    substitution refused on a question isl could not answer carries it
    ``ASSUMED`` instead (see :meth:`Schedule.substitute`).

    The witness names each statement by its id, as a map per statement and a
    fact's provenance do: ``(('S0', {'t': 0, 'i': 8}), ('S0', {'t': 1, 'i':
    7}), {'nt': 16, 'nx': 16})``. ``instances`` names its instances as the
    message does, each statement by its text and line: ``('u[t + 1, i] = ...
    (stencil_skew.py:62) at t=0, i=8', 'the same statement at t=1, i=7')``,
    and is empty where the witness is no such pair.
    """

    def __init__(
        self,
        message: str,
        witness: Any = None,
        fact: Any = None,
        instances: Sequence[str] = (),
        fix: str | None = None,
    ) -> None:
        self.summary = message
        self.witness = witness
        self.fact = fact
        self.instances = tuple(instances)
        super().__init__(
            _format_illegal_cast(message, witness, fact, self.instances, fix=fix)
        )


class UnbuildableSchedule(TypeError):
    """A schedule the checker accepts and the backend cannot generate code for.

    This is not an :class:`IllegalCast`: nothing about the meaning of the
    program is wrong, and the cast facts stay ``DECIDED``. What is wrong is the
    combination of the schedule and the target, so the exception carries
    ``reason`` in the words of the limit it hits, ``step`` naming the exact
    schedule step that flipped ``buildable`` to ``False``, and ``fact``, the
    ``REFUTED`` ``buildable`` entry the schedule has been carrying since the
    step that caused it, whose ``reason`` is the same words.
    """

    def __init__(
        self,
        message: str,
        reason: str = "",
        fact: Any = None,
        step: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.fact = fact
        self.step = step


# {{{ the uniform instance space


@dataclass(frozen=True)
class _Layout:
    """Which coordinate each statement's instances are indexed by.

    ``coords[stmt_id]`` is the tuple of iname names that are the coordinates of
    that statement's instances, in a canonical order that only splitting changes.
    The loop *order* is kept separately, because interchanging loops renames no
    instance.
    """

    stmt_ids: tuple[str, ...]
    coords: dict[str, tuple[str, ...]]
    order_ids: tuple[str, ...] | None = None

    @property
    def ordered_stmt_ids(self) -> tuple[str, ...]:
        """Statement ids in logical scattering order."""
        return self.stmt_ids if self.order_ids is None else self.order_ids

    @property
    def width(self) -> int:
        """Number of coordinate dimensions, the deepest statement's nesting."""
        return max((len(c) for c in self.coords.values()), default=0)

    def dims(self, letter: str, suffix: str = "") -> str:
        """isl dimension names for this space, such as ``s, x0, x1``."""
        names = [f"s{suffix}"] + [f"{letter}{k}" for k in range(self.width)]
        return ", ".join(names)

    def index(self, stmt_id: str) -> int:
        """The position of a statement in the term."""
        return self.stmt_ids.index(stmt_id)


def _embed(domain: isl.Set, index: int, layout: _Layout) -> isl.Set:
    """Lift one statement's domain into the uniform instance space."""
    k = domain.dim(isl.dim_type.set)
    source = ", ".join(f"i{j}" for j in range(k))
    target = layout.dims("x")
    constraints = [f"s = {index}"]
    constraints += [f"x{j} = i{j}" for j in range(k)]
    constraints += [f"x{j} = 0" for j in range(k, layout.width)]
    lift = isl.Map(f"{{ [{source}] -> [{target}] : {' and '.join(constraints)} }}")
    return domain.apply(lift)


def _instances(term: Term, layout: _Layout, domains: dict[str, isl.Set]) -> isl.Set:
    """The set of all statement instances of a term, in one space."""
    out: isl.Set | None = None
    for stmt_id, domain in domains.items():
        lifted = _embed(independent_fibers(term, domain), layout.index(stmt_id), layout)
        out = lifted if out is None else out.union(lifted)
    if out is None:  # pragma: no cover - a term always has a statement
        raise ValueError("a term with no statements has no instances")
    return out.coalesce()


def _coefficients(
    stmt_ids: Sequence[str], nests: dict[str, tuple[str, ...]]
) -> dict[str, tuple[int, ...]]:
    """Per-level sibling positions, the constants of the time vector.

    Two statements in the same loop interleave; two statements in different
    loops do not. The difference is recorded by walking the statements in
    program order and numbering, at each level, the distinct loop (or statement)
    that follows the prefix seen so far. That is the classical scattering
    construction, and it is what makes lexicographic comparison of time vectors
    reproduce the order of the source.
    """
    # Track the most recently opened child at each prefix so non-contiguous
    # uses of the same loop name (e.g. a loop `e` before and after an expanded
    # reduction over `j_exp` inside `t`) stay in program order instead of
    # pulling the later statement backward ahead of the intervening loop.
    counts: dict[tuple, int] = {}
    last_key: dict[tuple, tuple] = {}
    last_idx: dict[tuple, int] = {}
    out: dict[str, tuple[int, ...]] = {}
    for stmt_id in stmt_ids:
        prefix: tuple = ()
        coefficients: list[int] = []
        for iname in nests[stmt_id]:
            key = ("loop", iname)
            if last_key.get(prefix) == key:
                idx = last_idx[prefix]
            else:
                idx = counts.get(prefix, 0)
                counts[prefix] = idx + 1
                last_key[prefix] = key
                last_idx[prefix] = idx
            coefficients.append(idx)
            prefix = (*prefix, (idx, key))
        stmt_key = ("stmt", stmt_id)
        idx = counts.get(prefix, 0)
        counts[prefix] = idx + 1
        last_key[prefix] = stmt_key
        last_idx[prefix] = idx
        coefficients.append(idx)
        out[stmt_id] = tuple(coefficients)
    return out


def _nests(
    layout: _Layout,
    order: Sequence[str],
    tags: dict[str, str],
    unordered: Collection[str] = (),
) -> dict[str, tuple[str, ...]]:
    """Each statement's ordered loops, with the unordered ones left out.

    A loop on a hardware axis is left out as ``ilp`` and ``vec`` are, which
    is right only for two instances on one work item; that a dependence joins
    no two work items is asked separately (see :func:`_work_items`). So are
    the ``unordered`` loops, those a sum's loop runs outside of (see
    :meth:`Schedule.prioritize`).
    """
    return {
        stmt_id: tuple(
            iname
            for iname in order
            if iname in coords
            and not parallel_tag(tags.get(iname, ""))
            and iname not in unordered
        )
        for stmt_id, coords in layout.coords.items()
    }


def _codegen_nests(layout, draft):
    """Keep host loops in physical order even when semantics are unordered.

    OpenMP annotates ordinary C loops. Dropping a lane loop from Loopy's
    priorities can put a split's outer loop inside its vector loop.
    """
    tags = {k: v for k, v in draft.tags.items() if v not in _HOST_TAGS}
    return _nests(layout, draft.order, tags)


def _time_map(
    layout: _Layout,
    order: Sequence[str],
    tags: dict[str, str],
    unordered: Collection[str] = (),
) -> isl.Map:
    """The map from statement instances to logical time."""
    nests = _nests(layout, order, tags, unordered)
    coefficients = _coefficients(layout.ordered_stmt_ids, nests)
    depth = max((len(nest) for nest in nests.values()), default=0)
    length = 2 * depth + 1
    source = layout.dims("x")
    target = ", ".join(f"t{k}" for k in range(length))
    out: isl.Map | None = None
    for stmt_id in layout.stmt_ids:
        nest = nests[stmt_id]
        coords = layout.coords[stmt_id]
        constraints = [f"s = {layout.index(stmt_id)}"]
        used = 0
        for level, iname in enumerate(nest):
            constraints.append(f"t{2 * level} = {coefficients[stmt_id][level]}")
            constraints.append(f"t{2 * level + 1} = x{coords.index(iname)}")
            used = 2 * level + 2
        constraints.append(f"t{used} = {coefficients[stmt_id][len(nest)]}")
        constraints += [f"t{k} = 0" for k in range(used + 1, length)]
        piece = isl.Map(
            f"{{ [{source}] -> [{target}] : {' and '.join(constraints)} }}"
        )
        out = piece if out is None else out.union(piece)
    assert out is not None
    return out.coalesce()


def _step_map(
    layout_old: _Layout,
    layout_new: _Layout,
    mappings: Mapping[str, isl.Map] | None = None,
) -> isl.Map:
    """The reindexing map of one transformation.

    ``mappings`` gives each statement the transformation renames its map,
    from the loops it replaces to the loops that replace them (see
    :func:`_reindexing` and :meth:`Schedule._reindex_into`); a transformation
    that renames nothing gives none. Coordinates a statement's map does not
    touch are equated by name, which makes an interchange or a tag the
    identity and leaves every statement outside the mapped loops as it was;
    the mapped ones are lifted into the uniform space by :func:`_lift`.
    """
    mappings = mappings or {}
    source = layout_old.dims("x")
    target = layout_new.dims("y", suffix="_")
    out: isl.Map | None = None
    for stmt_id in layout_old.stmt_ids:
        old = layout_old.coords[stmt_id]
        new = layout_new.coords[stmt_id]
        index = layout_old.index(stmt_id)
        mapping = mappings.get(stmt_id)
        inputs = () if mapping is None else _dim_names(mapping, isl.dim_type.in_)
        pieces = [f"s = {index}", f"s_ = {index}"]
        for name in old:
            if name in inputs:
                continue
            pieces.append(f"y{new.index(name)} = x{old.index(name)}")
        pieces += [f"y{k} = 0" for k in range(len(new), layout_new.width)]
        pieces += [f"x{k} = 0" for k in range(len(old), layout_old.width)]
        piece = isl.Map(
            f"{{ [{source}] -> [{target}] : {' and '.join(pieces)} }}"
        )
        if mapping is not None:
            piece = piece.intersect(
                _lift(mapping, old, new, layout_old, layout_new)
            )
        out = piece if out is None else out.union(piece)
    assert out is not None
    return out.coalesce()


def _lift(
    mapping: isl.Map,
    old: Sequence[str],
    new: Sequence[str],
    layout_old: _Layout,
    layout_new: _Layout,
) -> isl.Map:
    """``mapping`` between one statement's coordinates, in the uniform space.

    The coordinates it reads are picked out of the old instance, it is applied
    to them, and what it produces is placed at the new instance's coordinates
    of those names; every other coordinate is left free, for
    :func:`_step_map` to equate. isl matches spaces by the number of
    dimensions and not by their names, so the caller's map is used as it
    stands, parameters included.
    """
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    source = layout_old.dims("x")
    target = layout_new.dims("y", suffix="_")
    picked = ", ".join(f"x{old.index(name)}" for name in inputs)
    placed = ", ".join(f"y{new.index(name)}" for name in outputs)
    # A name on both sides of an isl map is an equality, so these two select
    # and place coordinates without a constraint being written.
    select = isl.Map(f"{{ [{source}] -> [{picked}] }}")
    place = isl.Map(f"{{ [{placed}] -> [{target}] }}")
    return select.apply_range(mapping).apply_range(place)


def _dim_names(mapping: isl.Map, kind: Any) -> tuple[str, ...]:
    """The names of one tuple of ``mapping``; every dimension has to have one."""
    names = mapping.get_var_names(kind)
    if any(not name for name in names):
        side = "input" if kind == isl.dim_type.in_ else "output"
        raise ValueError(
            f"every {side} dimension of {mapping} has to be named, because the "
            "names are the loops it maps"
        )
    return tuple(names)


def _taken_loops(pieces: Iterable[isl.Map], order: Sequence[str]) -> tuple[str, ...]:
    """Every loop some map of ``pieces`` takes, each once, in loop order.

    Maps per statement that fuse loops take different loops (see
    :meth:`Schedule.fuse`), and the step replaces all of them; a loop that is
    not in ``order`` comes after those that are, as the maps name it, to be
    refused as no loop of the kernel.
    """
    names: list[str] = []
    for piece in pieces:
        for name in _dim_names(piece, isl.dim_type.in_):
            if name not in names:
                names.append(name)
    rank = {name: k for k, name in enumerate(order)}
    return tuple(
        sorted(names, key=lambda name: (rank.get(name, len(rank)), names.index(name)))
    )


def _inherited(mapping: isl.Map) -> dict[str, set[str]]:
    """For each new loop, the old loops its value is a function of.

    Read off the map as isl writes it as a function: a tile's outer and inner
    halves of ``t`` involve ``t`` alone, a skewed ``i`` involves ``i`` and
    ``t``, and a diamond coordinate involves both. A map that is a function
    only on the instances, and not everywhere, is taken to make every new loop
    depend on every old one, which only over-approximates.
    """
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    try:
        function = isl.PwMultiAff.from_map(mapping)
    except isl.Error:
        return {name: set(inputs) for name in outputs}
    out: dict[str, set[str]] = {}
    for k, name in enumerate(outputs):
        value = function.get_pw_aff(k)
        out[name] = {
            old
            for position, old in enumerate(inputs)
            if value.involves_dims(isl.dim_type.in_, position, 1)
        }
    return out


def _part(mapping: isl.Map, inside: Sequence[str]) -> isl.Map | None:
    """The part of ``mapping`` over the loops ``inside``, or ``None``.

    A statement that runs in some of a map's loops and not the others can take
    the map only when the map is that part side by side with the rest: the
    new loops whose values depend on ``inside`` alone, as a map of ``inside``,
    next to every other new loop as a map of the other old ones. A tile is two
    splits side by side, so a statement in only one of its loops is split, as
    ``split_iname`` splits it in the kernel. A skew or a diamond mixes its
    loops and has no such part, and neither has a map isl cannot write as a
    function (see :func:`_inherited`).
    """
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    inherited = _inherited(mapping)
    mine = [name for name in outputs if inherited[name] <= set(inside)]
    if not mine:
        return None
    others = [name for name in inputs if name not in inside]
    theirs = [name for name in outputs if name not in mine]

    def restricted(ins: Sequence[str], outs: Sequence[str]) -> isl.Map:
        # The map with the other inputs existentially quantified and the other
        # outputs projected out, in the order the names are given.
        pick_in = _picking(len(inputs), [inputs.index(name) for name in ins])
        pick_out = _picking(len(outputs), [outputs.index(name) for name in outs])
        return pick_in.reverse().apply_range(mapping).apply_range(pick_out)

    part = restricted(inside, mine)
    whole = restricted((*inside, *others), (*mine, *theirs))
    if not whole.is_equal(part.flat_product(restricted(others, theirs))):
        return None
    for k, name in enumerate(inside):
        part = part.set_dim_name(isl.dim_type.in_, k, name)
    for k, name in enumerate(mine):
        part = part.set_dim_name(isl.dim_type.out, k, name)
    source = map_text_of(mapping)
    written = None if source is None else source.part(inside, mine)
    return part if written is None else describe(part, written)


def _reindexing(
    inputs: Sequence[str], outputs: Sequence[str], constraints: Sequence[str]
) -> isl.Map:
    """The map from the loops ``inputs`` to the loops ``outputs``.

    ``constraints`` name the inputs ``a0, a1, ...`` and the outputs ``b0, b1,
    ...``, and the real names are put on afterwards. That is what lets an
    output keep the name of the input it replaces (a skewed ``i`` is still
    ``i``), which the isl syntax would read as an equality, and it keeps a
    loop variable that happens to be spelled like an isl keyword out of the
    text.
    """
    source = ", ".join(f"a{k}" for k in range(len(inputs)))
    target = ", ".join(f"b{k}" for k in range(len(outputs)))
    out = isl.Map(f"{{ [{source}] -> [{target}] : {' and '.join(constraints)} }}")
    for k, name in enumerate(inputs):
        out = out.set_dim_name(isl.dim_type.in_, k, name)
    for k, name in enumerate(outputs):
        out = out.set_dim_name(isl.dim_type.out, k, name)
    # the text the map was written as, for a cast Lean checks (loopty.description)
    return describe(out, MapText(tuple(inputs), tuple(outputs), tuple(constraints)))


def _as_maps(mapping: Any) -> tuple[Any, dict[str, isl.Map] | None]:
    """What ``affine`` was given: one map for every statement, or one each.

    A map, a basic map, a union map, or the text of any of them. A map whose
    input tuple is unnamed moves every statement in its loops; maps whose
    input tuples name statements, ``S0[t, i] -> [a, b]``, move each statement
    by its own (see :meth:`Schedule.affine`). Returns what the step records,
    an isl map or union map, and for maps per statement each statement's map
    with its tuple name taken off, since the checker and the kernel rewrite
    match loops by name and not by tuple; ``None`` for one map.
    """
    written: dict[str | None, MapText] = {}
    if isinstance(mapping, str):
        try:
            written = map_text(mapping)
        except Unstatable:
            # isl's reader takes more than loopty's; such a map is checked by
            # isl alone, and a cast after it is not stated for Lean
            written = {}
        try:
            mapping = isl.UnionMap(mapping)
        except isl.Error as exc:
            raise ValueError(f"{mapping!r} is not an isl map: {exc}") from exc
    if isinstance(mapping, isl.BasicMap):
        mapping = isl.Map.from_basic_map(mapping)
    if isinstance(mapping, isl.Map):
        mapping = isl.UnionMap.from_map(mapping)
    if not isinstance(mapping, isl.UnionMap):
        raise TypeError(
            "affine() takes an isl map, a union of maps per statement, or the "
            f"text of either, not {type(mapping).__name__}"
        )
    maps: list[isl.Map] = []
    mapping.foreach_map(maps.append)
    if not maps:
        raise ValueError(f"{mapping} names no loop to replace")
    for piece in maps:
        if piece.has_tuple_name(isl.dim_type.out):
            raise ValueError(
                f"{mapping}: the output tuple {piece.get_tuple_name(isl.dim_type.out)}"
                " is named, and a map makes loops, which its output dimensions "
                "name; leave the tuple unnamed"
            )
    named = [piece.has_tuple_name(isl.dim_type.in_) for piece in maps]
    if not any(named):
        if len(maps) != 1:
            raise ValueError(
                f"{mapping}: these maps take or make different numbers of "
                "loops, and one map moves every statement in its loops; give "
                "one map, or name the statement of each"
            )
        if None in written and len(written) == 1:
            describe(maps[0], written[None])
        return maps[0], None
    if not all(named):
        raise ValueError(
            f"{mapping}: some maps name a statement and some do not; name the "
            "statement of every map, or give one map for every statement"
        )
    pieces: dict[str, isl.Map] = {}
    for piece in maps:
        stmt_id = piece.get_tuple_name(isl.dim_type.in_)
        if stmt_id in pieces:
            # isl keeps maps between different spaces apart, so two maps of
            # one statement take or make different numbers of loops.
            raise ValueError(
                f"{mapping}: {stmt_id} is given two maps, and a statement "
                "moves by one"
            )
        pieces[stmt_id] = piece.reset_tuple_id(isl.dim_type.in_)
        if stmt_id in written:
            describe(pieces[stmt_id], written[stmt_id])
    return mapping, pieces


# }}}


# {{{ dependences


@dataclass(frozen=True)
class _CarriedRead:
    """The two original read sites that supply a read moved by substitution."""

    producer: str
    producer_indices: tuple[Any, ...]
    reader_indices: tuple[Any, ...]


@dataclass(frozen=True)
class _Dep:
    """One dependence: which instances, through which cell of which array.

    ``source_part`` and ``sink_part`` say where in its statement each end's
    access is made (see :func:`_accesses`): ``""`` in the statement's own
    instruction, ``"sum"`` in the body of a sum, ``"row"`` where the length of
    a ragged row is read. Only the work items an access runs on depend on it
    (see :func:`_work_items`).
    """

    kind: str  # "raw", "war", "waw", or "update" (see _updates)
    array: str
    source: str  # statement id
    sink: str
    source_indices: tuple[Any, ...]
    sink_indices: tuple[Any, ...]
    relation: isl.Map
    source_part: str = ""
    sink_part: str = ""
    carried_read: _CarriedRead | None = None
    #: The placement of a window the two accesses share a slot of, for a
    #: dependence a contraction added (see :meth:`Schedule.contract`): they
    #: touch one slot, not one cell.
    window: Any = None
    #: The array a substitution computes where it is read, for a dependence
    #: it carried over (see :meth:`Schedule._carried_over`): one end is the
    #: producer's read, made again at the reader, which no run of the term
    #: makes, so no pair of an input's run is one of its pairs.
    through: str = ""
    # A sum inside the same instance reports the written cell at both ends.
    # Keep the actual read expression to select its independent Lean part.
    within_read: tuple[Any, ...] | None = None

    def verbs(self) -> tuple[str, str]:
        """How to say, in the rejection message, what each end did."""
        return {
            "raw": ("writes", "read"),
            "war": ("reads", "overwritten"),
            "waw": ("writes", "also written"),
            "update": ("updates", "also updated"),
        }[self.kind]


def _accesses(
    stmt: Stmt, term: Term
) -> list[tuple[str, str, tuple[Any, ...], str]]:
    """Every array reference of a statement, as ``(kind, array, indices, part)``.

    The list comes from :func:`loopty.flow.statement_accesses`, which is the one
    place the question "what does this statement touch?" is answered: the
    assignee, everything in the right-hand side including a reduction body, the
    reads inside the assignee's own subscripts, the reads inside the guard, and
    the reads of a ragged array's offsets that its flat index makes. A legality
    verdict is only as good as that list, and it used to be written out a
    second time here, which is how the guard came to be missing from it.

    The shared collector records an accumulation once, as ``acc``; the
    dependence computation below wants the write and the read separately, so
    that is the one thing unpacked here. The domains it reports are dropped: a
    schedule's coordinates are the layout's, not the term's, and an index that
    does not fit them is widened by :func:`_index_text`.

    ``part`` is read off the loops the collector says an access is made in:
    ``""`` for the statement's own loops, which is its own instruction,
    ``"sum"`` for more, the body of a sum, and ``"row"`` for fewer, the length
    of a ragged row read where its loop starts. On a device these are
    different instructions, which can run on different work items (see
    :func:`_work_items`). The length of a row a sum runs over is read in the
    statement's loops, and is counted with its own instruction; that is
    wrong only where loopy generates no code: with that sum on a local axis
    (a concurrent loop in a ragged fiber), or another of the statement's sums
    there (the instruction that reads the length runs in no loop on the axis).
    """
    from loopty.flow import statement_accesses

    own = len(stmt.inames)
    out: list[tuple[str, str, tuple[Any, ...], str]] = []
    for array, indices, kind, inames, _domain in statement_accesses(stmt, term):
        part = "" if len(inames) == own else "sum" if len(inames) > own else "row"
        if kind == "acc":
            out.append(("write", array, tuple(indices), part))
            out.append(("read", array, tuple(indices), part))
        else:
            out.append((kind, array, tuple(indices), part))
    return out


def _index_text(expr: Any, renaming: dict[str, Any], allowed: set[str]) -> str | None:
    """An index expression as isl text, or ``None`` when it has to be widened.

    A subscript inside a subscript (``x[col[r, j]]``), a reduction iname that is
    not a coordinate of the statement, or any other non-affine term has no isl
    form. Returning ``None`` means "this access reaches an unknown cell of that
    axis", and the caller then leaves the axis unconstrained, which widens the
    footprint and so can only add dependences, never drop one.
    """
    try:
        plain = substitute(_plain(expr), renaming)
    except Exception:  # pragma: no cover - defensive against exotic terms
        return None
    if not idx.is_affine(plain):
        return None
    free = set(idx.size_params([plain]))
    if not free <= allowed:
        return None
    try:
        return idx.isl_expr(plain)
    except Exception:  # pragma: no cover - is_affine already ruled this out
        return None


def _scoped_indices(
    term: Term, array: str, indices: Sequence[Any]
) -> tuple[Any, ...]:
    """Prepend enclosing scope loop variables for a ``ScopedTemp`` array."""
    scope = term.scope_of(array)
    if not scope:
        return tuple(indices)
    return (*(prim.Variable(name) for name in scope), *indices)


def _same_cell(
    a: Stmt,
    b: Stmt,
    a_indices: Sequence[Any],
    b_indices: Sequence[Any],
    layout: _Layout,
    params: set[str],
    distinct: frozenset[str] = frozenset(),
) -> isl.Map:
    """The pairs of an instance of ``a`` and one of ``b`` that touch one cell.

    ``a_indices`` and ``b_indices`` are the two accesses' subscripts, compared
    axis by axis; an axis either one cannot state in isl is left
    unconstrained (see :func:`_index_text`), which can only add pairs.

    A subscript may name a size, ``x[x.dom.size - 1]``, so the map declares
    ``params``, every name a subscript may use besides the loop variables:
    isl reads an undeclared name as a syntax error (#110). Its dimensions
    have primed names, which no size can have, since a Python identifier
    cannot hold a prime: isl reads a dimension named like a declared
    parameter as that parameter, so a size ``s`` or ``x0`` made ``s = 0``
    a constraint on the size, and the pairs of a kernel over ``Fin[s]`` were
    the empty set.
    """
    width = layout.width
    source_dims = ", ".join(["s'", *(f"x{k}'" for k in range(width))])
    target_dims = ", ".join(["s_'", *(f"y{k}'" for k in range(width))])
    renaming_a = {
        iname: prim.Variable(f"x{k}'") for k, iname in enumerate(layout.coords[a.id])
    }
    allowed_a = {f"x{k}'" for k in range(len(layout.coords[a.id]))} | params
    renaming_b = {
        iname: prim.Variable(f"y{k}'") for k, iname in enumerate(layout.coords[b.id])
    }
    allowed_b = {f"y{k}'" for k in range(len(layout.coords[b.id]))} | params
    constraints = [f"s' = {layout.index(a.id)}", f"s_' = {layout.index(b.id)}"]
    if distinct:
        from loopty.flow import index_coordinates

        left_keys, left_at = index_coordinates(a_indices, distinct, a.inames)
        right_keys, right_at = index_coordinates(b_indices, distinct, b.inames)
        if left_keys and left_keys == right_keys:
            a_indices, b_indices = left_at, right_at
    for a_index, b_index in zip(a_indices, b_indices, strict=True):
        left = _index_text(a_index, renaming_a, allowed_a)
        right = _index_text(b_index, renaming_b, allowed_b)
        if left is None or right is None:
            continue
        constraints.append(f"{left} = {right}")
    return isl.Map(
        f"[{', '.join(sorted(params))}] -> "
        f"{{ [{source_dims}] -> [{target_dims}] : {' and '.join(constraints)} }}"
    )


def _direct_axes(
    coordinates: tuple[str, ...], indices: Sequence[Any]
) -> tuple[int, ...] | None:
    """The padded instance axes of a direct subscript, after the statement id."""
    if all(isinstance(i, prim.Variable) and i.name in coordinates for i in indices):
        return tuple(1 + coordinates.index(i.name) for i in indices)
    return None


def _dependences(
    term: Term,
    layout: _Layout,
    instances: isl.Set,
    before: isl.Map,
    params: set[str],
) -> tuple[_Dep, ...]:
    """The dependence relation, defined from the term's footprints.

    Two instances depend on each other when they touch the same cell of the same
    array, at least one of them writes it, and the original order runs one before
    the other. Nothing is declared: this is the definition, evaluated by isl.

    Two updates of one cell that commute (:func:`loopty.term.commutes`) are
    not a dependence, as :func:`loopty.flow.dependences` has it: either order
    gives the sum, to the accumulation's class. :func:`_updates` lists them,
    for the question a schedule asks of them instead.
    """
    out: list[_Dep] = []
    # Each statement's accesses once: listing them walks the whole statement,
    # and a large one (a tabulation's polynomial) has hundreds of accesses.
    # An access such as y[i] refers directly to a coordinate of the
    # padded instance. All unrolled statements with the same coordinate
    # pairs share a single test, including guards and statement order.
    # Select the statement ids only after computing this family relation.
    from loopty import window as win
    from loopty.flow import statement_accesses

    listed = []
    for stmt in term.stmts:
        own = len(stmt.inames)
        entries = []
        for name, indices, kind, inames, domain in statement_accesses(stmt, term):
            part = "" if len(inames) == own else "sum" if len(inames) > own else "row"
            idx_tuple = tuple(indices)
            direct = _direct_axes(
                layout.coords[stmt.id], _scoped_indices(term, name, idx_tuple)
            )
            kinds = ("write", "read") if kind == "acc" else (kind,)
            for one in kinds:
                entries.append(
                    (one, name, idx_tuple, part, direct, tuple(inames), domain)
                )
        listed.append(entries)
    uniform_cache: dict[tuple[int, int], isl.Map | None] = {}

    def _exact_access(stmt_idx: int, acc_idx: int) -> isl.Map | None:
        key = (stmt_idx, acc_idx)
        if key not in uniform_cache:
            stmt = term.stmts[stmt_idx]
            _, name, idx_tuple, part, _, acc_inames, acc_domain = listed[stmt_idx][
                acc_idx
            ]
            if part == "row":
                uniform_cache[key] = None
            else:
                try:
                    scoped = _scoped_indices(term, name, idx_tuple)
                    uniform_cache[key] = win.uniform_access(
                        stmt, stmt_idx, layout.width, acc_inames, acc_domain, scoped
                    )
                except Exception:  # noqa: BLE001 - fall back to conservative _same_cell
                    uniform_cache[key] = None
        return uniform_cache[key]

    families = {}
    for ia, (a, a_accesses) in enumerate(zip(term.stmts, listed, strict=True)):
        for ib, (b, b_accesses) in enumerate(zip(term.stmts, listed, strict=True)):
            selected = {}
            for ja, (a_kind, a_array, a_indices, a_part, left, _, _) in enumerate(
                a_accesses
            ):
                for jb, (b_kind, b_array, b_indices, b_part, right, _, _) in enumerate(
                    b_accesses
                ):
                    if a_array != b_array:
                        continue
                    if a_kind == "read" and b_kind == "read":
                        continue
                    if _updating(a, b, a_array, term):
                        continue
                    if len(a_indices) != len(b_indices):
                        continue
                    if left is not None and right is not None:
                        key = (left, right)
                        if key not in families:
                            family = before
                            for x, y in zip(left, right, strict=True):
                                family = family.equate(
                                    isl.dim_type.in_, x, isl.dim_type.out, y
                                )
                            families[key] = family
                        if key not in selected:
                            selected[key] = (
                                families[key]
                                .fix_val(isl.dim_type.in_, 0, ia)
                                .fix_val(isl.dim_type.out, 0, ib)
                            )
                        relation = selected[key]
                    else:
                        exact = None
                        if (
                            (a_part == "sum" or b_part == "sum")
                            and not term.distinct_inputs
                        ):
                            map_a = _exact_access(ia, ja)
                            map_b = _exact_access(ib, jb)
                            if map_a is not None and map_b is not None:
                                map_a, map_b = win._aligned(map_a, map_b)
                                exact = map_a.apply_range(map_b.reverse())
                        if exact is not None:
                            exact, inst_a, bef_a = win._aligned(
                                exact, instances, before
                            )
                            relation = (
                                exact.intersect_domain(inst_a)
                                .intersect_range(inst_a)
                                .intersect(bef_a)
                                .align_params(before.get_space())
                            )
                        else:
                            relation = (
                                _same_cell(
                                    a,
                                    b,
                                    _scoped_indices(term, a_array, a_indices),
                                    _scoped_indices(term, b_array, b_indices),
                                    layout,
                                    params,
                                    term.distinct_inputs,
                                )
                                .intersect_domain(instances)
                                .intersect_range(instances)
                                .intersect(before)
                            )
                    if relation.is_empty():
                        continue
                    kind = {
                        ("write", "read"): "raw",
                        ("read", "write"): "war",
                        ("write", "write"): "waw",
                    }[a_kind, b_kind]
                    out.append(
                        _Dep(
                            kind=kind,
                            array=a_array,
                            source=a.id,
                            sink=b.id,
                            source_indices=a_indices,
                            sink_indices=b_indices,
                            relation=relation.coalesce(),
                            source_part=a_part,
                            sink_part=b_part,
                        )
                    )
    return tuple(out)


def _updating(a: Stmt, b: Stmt, array: str, term: Term) -> bool:
    """Whether ``a`` and ``b`` both update ``array``, in updates that commute.

    An update reads and writes no other cell of the array it updates (see
    :func:`loopty.trace.update_exactness`), so every access either makes to
    it is that update.
    """
    return (
        commutes(a, term)
        and commutes(b, term)
        and a.assignee.array == b.assignee.array == array
    )


def _updates(
    term: Term,
    layout: _Layout,
    instances: isl.Set,
    before: isl.Map,
    params: set[str],
) -> tuple[_Dep, ...]:
    """The pairs of updates of one cell, which commute and so need no order.

    ``y[cell[c, j]] += v`` at two instances that update one cell adds both
    values whichever runs first (:func:`loopty.term.commutes`), so the pair
    is no dependence (:func:`_dependences`). It still asks one thing of a
    schedule: that the two never run at the same time, which would let one
    overwrite what the other added, unless the updates are atomic
    (:meth:`Schedule.atomic`). Each is a ``_Dep`` of kind ``update``, from
    the instance the source runs first, over the cells the two subscripts
    name; one isl cannot read is every cell, as for any dependence.
    """
    out: list[_Dep] = []
    for a in term.stmts:
        for b in term.stmts:
            array = a.assignee.array
            if not _updating(a, b, array, term):
                continue
            relation = (
                _same_cell(
                    a,
                    b,
                    _scoped_indices(term, array, a.assignee.indices),
                    _scoped_indices(term, array, b.assignee.indices),
                    layout,
                    params,
                    term.distinct_inputs,
                )
                .intersect_domain(instances)
                .intersect_range(instances)
                .intersect(before)
            )
            if relation.is_empty():
                continue
            out.append(
                _Dep(
                    kind="update",
                    array=array,
                    source=a.id,
                    sink=b.id,
                    source_indices=tuple(a.assignee.indices),
                    sink_indices=tuple(b.assignee.indices),
                    relation=relation.coalesce(),
                )
            )
    return tuple(out)


def _widened(dep: _Dep) -> bool:
    """Whether a subscript of either end is one isl cannot read, ``y[cell[c, j]]``.

    The dependence is then over every cell of the array (see
    :func:`loopty.flow.access_relation`), and two instances it joins need
    not touch one cell at all; a refusal looks for a pair that does on the
    example inputs (:meth:`Schedule._real_pair`).
    """
    return _unread(dep.source_indices) or _unread(dep.sink_indices)


def _unread(indices: Sequence[Any]) -> bool:
    """Whether a subscript of ``indices`` is one isl cannot read, ``cell[c, j]``."""
    from loopty.flow import NonAffine, expr_text

    for index in indices:
        try:
            expr_text(_plain(index), None, None)
        except (NonAffine, ValueError):
            return True
    return False


def _within_instances(
    term: Term, layout: _Layout, instances: isl.Set, params: set[str]
) -> tuple[_Dep, ...]:
    """The cells a statement's sums read that its own instruction then writes.

    One instance reads and writes such a cell, so the pair is no dependence
    of :func:`_dependences`, which are between two instances, and needs no
    order. On a device it can be two work items: a sum on a local axis reads
    on every work item of it, and the statement's instruction writes on one
    (see :func:`_work_items`), which loopy asks a global barrier between.
    Each is a ``war`` from an instance to itself, and names the written cell
    at both ends, since the read's subscripts can name the sum's own loops.
    """
    identity = isl.Map.identity(instances.get_space().map_from_set())
    identity = identity.intersect_domain(instances)
    out: list[_Dep] = []
    for stmt in term.stmts:
        accesses = _accesses(stmt, term)
        for r_kind, r_array, r_indices, r_part in accesses:
            if r_kind != "read" or r_part != "sum":
                continue
            for w_kind, w_array, w_indices, w_part in accesses:
                if w_kind != "write" or w_part != "" or w_array != r_array:
                    continue
                if len(r_indices) != len(w_indices):
                    continue
                relation = _same_cell(
                    stmt,
                    stmt,
                    _scoped_indices(term, r_array, r_indices),
                    _scoped_indices(term, w_array, w_indices),
                    layout,
                    params,
                ).intersect(identity)
                if relation.is_empty():
                    continue
                out.append(
                    _Dep(
                        kind="war",
                        array=r_array,
                        source=stmt.id,
                        sink=stmt.id,
                        source_indices=w_indices,
                        sink_indices=w_indices,
                        relation=relation.coalesce(),
                        source_part="sum",
                        sink_part="",
                        within_read=r_indices,
                    )
                )
    return tuple(out)


def _union(relations: Iterable[isl.Map]) -> isl.Map | None:
    """Union of dependence relations, or ``None`` when there are none."""
    # Unrolling can produce quadratically many access pairs. Combine
    # nearby pieces before the next union has to copy the entire prefix.
    # Preserve each separate relation on its _Dep for diagnostics.
    out: isl.Map | None = None
    for first, *rest in itertools.batched(relations, 64):
        piece = first
        for relation in rest:
            piece = piece.union(relation)
        piece = piece.coalesce()
        out = piece if out is None else out.union(piece)
    return out if out is None else out.coalesce()


def _host_iterations(
    layout: _Layout, order: Sequence[str], tags: Mapping[str, str], reindex: isl.Map
):
    """Yield pairs in different and equal iterations of each OpenMP loop.

    A serial loop *inside* a parallel loop orders work in one iteration only.
    An enclosing serial loop joins the workers before its next iteration.
    Retain the outer prefix, including enclosing host axes, to distinguish
    these cases. Loopy's instruction-wise vectors have different semantics.
    """
    for name, tag in tags.items():
        if tag not in _HOST_TAGS or name not in order:
            continue
        outer = order[: order.index(name)]
        prefixes: dict[tuple[str, ...], int] = {}
        pieces = []
        for sid, coords in layout.coords.items():
            if name not in coords:
                continue
            prefix = tuple(i for i in outer if i in coords)
            region = prefixes.setdefault(prefix, len(prefixes))
            values = [f"x{coords.index(i)}" if i in coords else "0" for i in outer]
            values.append(f"x{coords.index(name)}")
            pieces.append(
                isl.Map(
                    f"{{ [{layout.dims('x')}] -> [{region}, {', '.join(values)}]"
                    f" : s={layout.index(sid)} }}"
                )
            )
        mapping = _union(pieces)
        if mapping is None:
            continue
        iteration = reindex.apply_range(mapping)
        scope = iteration.project_out(isl.dim_type.out, len(outer) + 1, 1)
        same = iteration.apply_range(iteration.reverse())
        yield name, scope.apply_range(scope.reverse()).subtract(same), same


def _cross_check(term: Term, mine: isl.Map | None) -> tuple[isl.Map | None, str]:
    """Reconcile the dependences computed here with ``loopty.flow``'s.

    The definition of the dependence relation belongs in ``flow.py``, and this
    module computes its own only because it needs each dependence separately, to
    be able to say *which* array cell a rejected schedule would reorder; the
    union is what the verdict is actually about. The two are compared, and the
    schedule is checked against the union of both, so that a dependence either of
    them finds is one the schedule has to respect. A disagreement is recorded in
    the provenance of every cast fact rather than left for a reader to notice.
    """
    try:
        from loopty.flow import dependences
    except ImportError:  # pragma: no cover - flow.py is always present
        return mine, "loopty.flow is not importable"
    try:
        theirs = dependences(term)
    except NotImplementedError:
        return mine, "loopty.flow.dependences is not implemented yet"
    except Exception as exc:  # pragma: no cover - depends on the other wave
        return mine, f"loopty.flow.dependences raised {type(exc).__name__}: {exc}"
    if theirs is None:  # pragma: no cover - defensive
        return mine, "loopty.flow.dependences returned nothing"
    if mine is None:
        return (
            None if theirs.is_empty() else theirs,
            "no dependences here; loopty.flow found "
            + ("none either" if theirs.is_empty() else "some"),
        )
    if theirs.dim(isl.dim_type.in_) != mine.dim(isl.dim_type.in_):
        return mine, (
            "loopty.flow uses an instance space of "
            f"{theirs.dim(isl.dim_type.in_)} dimensions, this one uses "
            f"{mine.dim(isl.dim_type.in_)}; not compared"
        )
    if mine.is_equal(theirs):
        return mine, "agree with loopty.flow"
    return mine.union(theirs), "differ from loopty.flow; checked against the union"


# }}}


# {{{ work items


def _grid_axis(tag: Any, name: str) -> str | None:
    """The group or local axis a tag puts the loop ``name`` on, or ``None``.

    Read as loopy reads the tag, and named as loopy prints it: ``g.0``,
    ``l.1``. ``l.auto``, whose axis loopy has not chosen, is taken to be an
    axis of the loop's own, which can only refuse more; loopy refuses the
    tag when it generates code in any case. ``vec`` is not one: a vectorized
    loop runs in one work item.
    """
    from loopy.kernel.data import AutoLocalInameTagBase, GroupInameTag, LocalInameTag

    parsed = _loopy_tag(tag)
    if isinstance(parsed, GroupInameTag | LocalInameTag):
        return str(parsed)
    if isinstance(parsed, AutoLocalInameTagBase):
        return f"{parsed} ({name})"
    return None


def _grid_base(
    kernel: Any, name: str
) -> tuple[str, tuple[str, ...], Any] | None:
    """Where loopy starts counting the work items of the loop ``name``.

    loopy runs a loop on a hardware axis as ``name = base + index``, where
    ``index`` is the work item's along the axis and ``base`` the static
    minimum of the loop's lower bound over the sizes
    (``loopy.kernel.tools.get_hw_axis_base_for_codegen``, which loopy's code
    generation and its own race check both use). Returns ``base`` as isl
    text with the parameters it names, and as an expression, or ``None``
    when there is no kernel to ask or loopy finds no such minimum.
    """
    if kernel is None:
        return None
    from loopy.kernel.tools import get_hw_axis_base_for_codegen
    from loopy.symbolic import aff_to_expr

    try:
        base = get_hw_axis_base_for_codegen(kernel.default_entrypoint, name)
        expr = aff_to_expr(base)
        text = idx.isl_expr(expr)
    except Exception:  # noqa: BLE001 - a start loopy cannot say is not known
        return None
    space = as_isl(base).get_space()
    params = tuple(
        space.get_dim_name(isl.dim_type.param, k)
        for k in range(space.dim(isl.dim_type.param))
    )
    return text, params, expr


@dataclass(frozen=True)
class _WorkItems:
    """Where on the launch grid each statement instance runs.

    ``axes`` are the group and local axes a loop of some statement or of
    some sum is on, by name, and ``loops[stmt_id][axis]`` is that
    statement's loop on the axis, or ``None`` when it has no loop there.
    ``summed[stmt_id]`` are the axes a sum of the statement is on and no
    loop of it is.

    ``coordinates[axis]`` maps an instance of the schedule's layout to the
    work item along the axis its own instruction runs on, and
    ``spread[axis]`` to the work items every part of it runs on: the
    instruction, its sums and the reads of its rows' lengths. The two differ
    only for a statement a sum of which is on the axis and no loop: its own
    instruction runs on one work item of the axis once the sum is done, and
    its sum on all of them. ``known`` names the loops whose start loopy says,
    and ``hidden`` the parameters that stand for the start of each of the
    others, and for the work item of each axis where a sum's statement runs.
    ``starts`` maps each loop on an axis to its start as an expression, or
    to ``None`` where loopy says none: what Lean is told of it
    (:func:`loopty.obligations.cast_obligation`).
    """

    axes: tuple[str, ...]
    loops: dict[str, dict[str, str | None]]
    summed: dict[str, frozenset[str]]
    coordinates: dict[str, isl.Map]
    spread: dict[str, isl.Map]
    known: frozenset[str]
    hidden: frozenset[str]
    starts: Mapping[str, Any] = field(default_factory=dict)
    start_parameters: Mapping[str, str] = field(default_factory=dict)
    result_parameters: Mapping[str, str] = field(default_factory=dict)
    endpoints: ReductionEndpoints = field(default_factory=ReductionEndpoints)
    result_items: Mapping[tuple[str, str], int] = field(default_factory=dict)

    def placed(self, part: str, axis: str) -> isl.Map:
        """The work items along ``axis`` of an access made in ``part``.

        ``part`` as :func:`_accesses` says it: ``""`` for the statement's own
        instruction, which runs where :attr:`coordinates` puts it, and
        anything else for a sum's body or a row's length, which run where
        :attr:`spread` does.
        """
        return (self.coordinates if part == "" else self.spread)[axis]


    def body_item(
        self, axis: str, array: str, reader: str, read: tuple, writer: str, write: tuple
    ) -> int | None:
        return self.endpoints.body_item(
            axis, array, reader, tuple(_plain(i) for i in read),
            writer, tuple(_plain(i) for i in write),
        )

    def body_items(self, dep: _Dep, axis: str) -> tuple[int | None, int | None]:
        if dep.window is not None or dep.through:
            return None, None
        if dep.kind == "war" and dep.source_part == "sum" and dep.sink_part == "":
            return self.body_item(
                axis, dep.array, dep.source, dep.within_read or dep.source_indices,
                dep.sink, dep.sink_indices,
            ), None
        if dep.kind == "raw" and dep.sink_part == "sum" and dep.source_part == "":
            return None, self.body_item(
                axis, dep.array, dep.sink, dep.sink_indices,
                dep.source, dep.source_indices,
            )
        return None, None

    def placements(self, dep: _Dep, axis: str) -> tuple[isl.Map, isl.Map]:
        """The source and sink owners where this dependence touches one cell."""
        first = self.placed(dep.source_part, axis)
        second = self.placed(dep.sink_part, axis)
        a, b = self.body_items(dep, axis)
        if a is not None:
            first = first.fix_val(isl.dim_type.out, 0, a)
        if b is not None:
            second = second.fix_val(isl.dim_type.out, 0, b)
        return first, second


def _work_items(
    layout: _Layout,
    tags: Mapping[str, str],
    kernel: Any,
    taken: set[str],
    sums: Mapping[str, Sequence[str]] | None = None,
    insn_ids: Mapping[str, str] | None = None,
    parallel_reduce_axes: Mapping[str, Collection[str]] | None = None,
) -> _WorkItems | None:
    """Each instance's work item along every hardware axis, or ``None``.

    ``sums[stmt_id]`` are the loops of the statement's sums, by the names
    they have now. ``None`` when no loop of a statement or of a sum is on a
    group or a local axis, which leaves nothing to ask.

    An instance's work item along an axis is ``x - base``: ``x`` the value of
    its statement's loop on the axis and ``base`` where loopy starts counting
    that loop's work items (see :func:`_grid_base`). Two loops on one axis
    can start at different values, and then ``i = 3`` in ``1 <= i < n`` and
    ``k = 3`` in ``0 <= k < n`` are two work items while ``i = 4`` and ``k =
    3`` are one. Without a kernel to read the start off (see
    :attr:`Schedule.kernel`), or when loopy finds none, the start is a
    parameter of its own, not one of ``taken``, so that two instances are
    found to share a work item only when they are of one loop and agree on
    it.

    A statement with neither a loop nor a sum on the axis runs on every work
    item of it, and so is taken to be at any work item at all; so is one with
    two loops on the axis, which loopy refuses to generate code for. Every
    dependence to or from either joins two work items.

    A sum's loop is not one of its statement's: the sum happens inside one
    instance, and loopy runs a sum on a local axis as partial sums on every
    work item of the axis, combined through local memory with barriers
    between them. Then, on one work item, the statement's own instruction
    stores the result (``if (lid(0) == 0)`` in the code loopy generates). So
    what the sum's body reads it reads on every work item, and what the
    instruction reads and writes it reads and writes on one, the same one
    for every statement whose sum is on the axis, which is a parameter of its
    own here; the two sums of a row that the row's statements pass a value
    between therefore stay allowed, and a sum that reads what another
    statement's instruction wrote is refused.
    """
    sums = sums or {}
    on: dict[str, dict[str, list[str]]] = {}
    summed: dict[str, frozenset[str]] = {}
    for stmt_id in layout.stmt_ids:
        mine: dict[str, list[str]] = {}
        for name in layout.coords[stmt_id]:
            axis = _grid_axis(tags[name], name) if name in tags else None
            if axis is not None:
                mine.setdefault(axis, []).append(name)
        on[stmt_id] = mine
        summed_on: set[str] = set()
        for name in sums.get(stmt_id, ()):
            axis = _grid_axis(tags[name], name) if name in tags else None
            if axis is not None and axis not in mine:
                summed_on.add(axis)
        if parallel_reduce_axes:
            for axis in parallel_reduce_axes.get(stmt_id, ()):
                if axis not in mine:
                    summed_on.add(axis)
        summed[stmt_id] = frozenset(summed_on)
    axes = tuple(
        sorted(
            {axis for mine in on.values() for axis in mine}
            | {axis for theirs in summed.values() for axis in theirs}
        )
    )
    if not axes:
        return None

    hidden: set[str] = set()

    def fresh(name: str) -> str:
        while name in taken or name in hidden:
            name += "_"
        hidden.add(name)
        return name

    starts: dict[str, tuple[str, tuple[str, ...]]] = {}
    expressions: dict[str, Any] = {}
    known: set[str] = set()
    for name in sorted({n for mine in on.values() for ns in mine.values() for n in ns}):
        found = _grid_base(kernel, name)
        if found is None:
            param = fresh(f"start_{name}")
            starts[name] = (param, (param,))
            expressions[name] = None
        else:
            known.add(name)
            starts[name] = found[:2]
            expressions[name] = found[2]
    endpoints = local_reduction_endpoints(
        kernel, insn_ids or {}, summed, parallel_reduce_axes
    )
    # A backend without evidence for one result retains the shared unknown
    # for that axis. Mixed confirmed and unconfirmed results cannot establish
    # that the different statements use the same singleton writer.
    result_items = {
        (stmt, axis): item
        for (stmt, axis), item in endpoints.writers.items()
        if all(
            (other, axis) in endpoints.writers
            for other, axes_here in summed.items() if axis in axes_here
        )
    }
    results = {
        axis: fresh("result_" + "".join(c if c.isalnum() else "_" for c in axis))
        for axis in axes
        if any(axis in mine and (stmt, axis) not in result_items
               for stmt, mine in summed.items())
    }

    # Primed names, which no size or loop of a kernel can have, since a
    # Python identifier cannot hold a prime and isl's syntax can.
    source = ", ".join(["s'", *(f"x{k}'" for k in range(layout.width))])

    def coordinate(axis: str, after_sums: bool) -> isl.Map:
        out: isl.Map | None = None
        for stmt_id in layout.stmt_ids:
            loops = on[stmt_id].get(axis, [])
            constraints = [f"s' = {layout.index(stmt_id)}"]
            params: tuple[str, ...] = ()
            if len(loops) == 1:
                base, params = starts[loops[0]]
                position = layout.coords[stmt_id].index(loops[0])
                constraints.append(f"h' = x{position}' - ({base})")
            elif after_sums and not loops and axis in summed[stmt_id]:
                if (stmt_id, axis) in result_items:
                    constraints.append(f"h' = {result_items[stmt_id, axis]}")
                else:
                    params = (results[axis],)
                    constraints.append(f"h' = {results[axis]}")
            prefix = f"[{', '.join(params)}] -> " if params else ""
            piece = isl.Map(
                f"{prefix}{{ [{source}] -> [h'] : {' and '.join(constraints)} }}"
            )
            out = piece if out is None else out.union(piece)
        assert out is not None
        return out.coalesce()

    loops_on: dict[str, dict[str, str | None]] = {}
    for stmt_id in layout.stmt_ids:
        loops_on[stmt_id] = {}
        for axis in axes:
            loops = on[stmt_id].get(axis, [])
            loops_on[stmt_id][axis] = loops[0] if len(loops) == 1 else None
    return _WorkItems(
        axes=axes,
        loops=loops_on,
        summed=summed,
        coordinates={axis: coordinate(axis, after_sums=True) for axis in axes},
        spread={axis: coordinate(axis, after_sums=False) for axis in axes},
        known=frozenset(known),
        hidden=frozenset(hidden),
        starts=expressions,
        start_parameters={name: start[0] for name, start in starts.items()
                          if name not in known},
        result_parameters=results,
        endpoints=endpoints,
        result_items=result_items,
    )


#: Two work items of one axis: two values of its coordinate.
_OTHER_WORK_ITEM = "{ [h] -> [g] : g < h or g > h }"


def _apart(
    reindex: isl.Map,
    source: isl.Map,
    sink: isl.Map | None = None,
    *,
    source_index: int | None = None,
    sink_index: int | None = None,
) -> isl.Map:
    """The pairs of the term's instances a schedule puts on two work items.

    ``reindex`` takes the term's instances to the schedule's, and ``source``
    and ``sink`` take those to the work items along one axis that the two
    ends of a pair run on (see :func:`_work_items`), ``sink`` the same as
    ``source`` when it is not given; a pair is apart when some work item of
    the first differs from some work item of the second, which for an end
    that runs on every work item is always.
    """
    src_re = (
        reindex
        if source_index is None
        else reindex.fix_val(isl.dim_type.in_, 0, source_index)
    )
    first = src_re.apply_range(source)
    if sink is None and source_index == sink_index:
        second = first
    else:
        sink_re = (
            reindex
            if sink_index is None
            else reindex.fix_val(isl.dim_type.in_, 0, sink_index)
        )
        second = sink_re.apply_range(source if sink is None else sink)
    return first.apply_range(isl.Map(_OTHER_WORK_ITEM)).apply_range(
        second.reverse()
    )


def _zeros_ids(term: Term) -> dict[str, str]:
    """The statements that zero the arrays a program makes, by id: ``{"C.zeros": "C"}``.

    Only the ones the term has: the flag of a checked point is a temporary
    the executor zeroes, with no statement of its own.
    """
    ids = {stmt.id for stmt in term.stmts}
    return {
        f"{name}.zeros": name
        for name, _typ in term.temporaries
        if f"{name}.zeros" in ids
    }


def _zeros_tags(
    draft: _Draft, term: Term, insn_ids: Mapping[str, str]
) -> dict[str, str]:
    """The axes the loops that zero a program's arrays go on, by loop name.

    A program zeroes each array it makes (``C = Arr.zeros(...)``) in a
    statement of its own, ``C.zeros``, in loops the lowering names (``i_2``,
    ``i_3``, ...) and the file never wrote. On a device, a statement with no
    loop on an axis runs on every work item of it, so tagging the calls'
    loops alone would have every work item zero every cell, those another
    work item stores included (#255), and tagging the zeros' loops too would
    take names the file never wrote (#261). So the zeros go where the array
    is stored: along an axis of the array that every statement storing it
    stores along a loop of its own on one group or local axis, the same for
    each, the zeros' loop along that axis goes on that axis too.
    ``fused.on_groups(l2p.unpack.box)`` then zeroes each box's cells on the
    work item of
    the box's work group that stores them, before it stores them.

    A loop the schedule has tagged keeps its tag. An axis of the array along
    which the statements that store it disagree, or one they store through
    a subscript that is not a loop of theirs (a loop split, a cell read from
    an array), gives none; so does an axis two axes of the array would
    share, and so does an array no statement stores. Those zeros stay on
    every work item, and the work-item check refuses them, as it refuses any
    statement there, saying why (:meth:`Schedule._render_crossing`). The
    check is what stands behind the axes chosen here: a zero and the store
    of its cell on two work items, which two loops that start at different
    values would give, are refused like any other pair. Read off the
    draft's kernel, whose instructions store along the loops the steps so
    far have left them; a draft with no kernel gives none.
    """
    if draft.kernel is None:
        return {}
    zeros = {insn_ids[stmt_id]: array for stmt_id, array in _zeros_ids(term).items()}
    for stmt in term.stmts:
        if stmt.role == "expanded reduction zero" and stmt.id in insn_ids:
            zeros.setdefault(insn_ids[stmt.id], stmt.assignee.array)
    if not zeros:
        return {}
    entry = draft.kernel.default_entrypoint
    zeroing: dict[str, Any] = {}
    storing: dict[str, list[Any]] = {}
    for insn in entry.instructions:
        names = insn.assignee_var_names()
        if len(names) != 1:
            continue
        if zeros.get(insn.id) == names[0]:
            zeroing[names[0]] = insn
        else:
            storing.setdefault(names[0], []).append(insn)

    def axis_of(insn: Any, position: int, rank: int) -> tuple[str, str] | None:
        """The axis of the loop ``insn`` stores along at ``position``, and its tag."""
        if not isinstance(insn.assignee, prim.Subscript):
            return None
        index = insn.assignee.index_tuple
        if len(index) != rank:
            return None
        expr = index[position]
        if not isinstance(expr, prim.Variable) or expr.name not in insn.within_inames:
            return None
        tag = draft.tags.get(expr.name)
        if tag is None:
            return None
        axis = _grid_axis(tag, expr.name)
        # l.auto is an axis loopy has not chosen, which a zero cannot share
        if axis is None or "(" in axis:
            return None
        return axis, str(tag)

    out: dict[str, str] = {}
    for array, zero in zeroing.items():
        writers = storing.get(array, [])
        if not writers or not isinstance(zero.assignee, prim.Subscript):
            continue
        loops = zero.assignee.index_tuple
        given: dict[str, tuple[str, str]] = {}
        for position, loop in enumerate(loops):
            if not isinstance(loop, prim.Variable) or loop.name in draft.tags:
                continue
            found = {axis_of(insn, position, len(loops)) for insn in writers}
            if len(found) != 1 or None in found:
                continue
            given[loop.name] = found.pop()
        axes = [axis for axis, _tag in given.values()]
        out.update(
            {loop: tag for loop, (axis, tag) in given.items() if axes.count(axis) == 1}
        )
    return out


# }}}


# {{{ what the target can build


def _data_dependent_in(
    domain: isl.Set, inames: Sequence[str], known: set[str]
) -> set[str]:
    """The inames of one domain whose bound comes from data.

    ``known`` names the parameters that do not: the sizes, and the loops and
    binders a domain may name as parameters because it is nested in them.
    """
    params = list(domain.get_var_names(isl.dim_type.param))
    positions = [k for k, name in enumerate(params) if name not in known]
    if not positions:
        return set()
    out: set[str] = set()
    for position in range(min(domain.dim(isl.dim_type.set), len(inames))):
        if any(bounds_dimension(domain, position, param) for param in positions):
            out.add(inames[position])
    return out


def data_dependent_inames(
    term: Term, reduction_inames: Mapping[str, Sequence[str]] | None = None
) -> frozenset[str]:
    """Loop variables whose extent is read out of an array.

    A ragged fiber is the case that matters: the bound of ``j`` in
    ``val.dom[r]`` is ``cnt[r]``, which the tracer reflects into an isl
    parameter that is not one of the term's sizes. Such a loop is a perfectly
    ordinary loop to isl and to C, and an impossible one to put on a hardware
    axis, because the number of work items is not known when the kernel is
    launched.

    ``reduction_inames`` is :attr:`loopty.lower.Lowering.reduction_inames`, so
    that a reduction the lowering gave fresh inames is reported under them.

    A nested reduction's domain names the binders of the reductions around it
    as parameters, and they are not data: ``j`` in
    ``reduce_sum(reduce_sum(a[i, j] for j in Fin[i + 1]) for i in a.dom)`` is
    bounded by the outer binder ``i``, a triangle and not a ragged fiber. Nor
    is a loop variable of the statement. Only a parameter that is none of
    these, and not a size, is read out of an array.
    """
    from loopty.term import ArrType

    sizes = set(term.sizes) | {
        name for name, typ in term.params if not isinstance(typ, ArrType)
    }
    renamed = reduction_inames or {}
    out: set[str] = set()
    for stmt in term.stmts:
        out |= _data_dependent_in(stmt.domain, stmt.inames, sizes)
        nesting = _reduction_nesting(stmt.expr)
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


def _loopy_tag(tag: Any) -> Any:
    """loopy's own reading of a tag, whether it is given as text or not.

    The host's tags (:data:`_HOST_TAGS`) are loopty's, which loopy holds as
    tags with no implementation of their own: it runs such a loop in sequence.
    """
    from loopy.kernel.data import parse_tag

    if isinstance(tag, str) and tag in _HOST_TAGS:
        return _HOST_TAGS[tag]()
    return parse_tag(tag)


def _hardware_axis(tag: Any) -> bool:
    """Is ``tag`` a group or a local axis (``g.*``, ``l.*``), as loopy reads it?

    Not ``vec``, which loopy counts among its hardware tags too: a vectorized
    loop runs in one work item, and neither the C target's lack of axes nor
    the numbering of a grid is about it.
    """
    from loopy.kernel.data import GroupInameTag, LocalInameTagBase

    return isinstance(_loopy_tag(tag), GroupInameTag | LocalInameTagBase)


def _concurrent(tag: Any) -> bool:
    """Is ``tag`` one of loopy's concurrent tags: a hardware axis, ilp or vec?

    This is loopy's own class (``ConcurrentTag``), which its check for a
    loop whose extent is read out of an array asks. It names the tags
    :func:`parallel_tag` names by their text, read as loopy reads them.
    """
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
    """The tags of every loop of the draft's kernel, as loopy holds them.

    Read off the kernel rather than off :attr:`_Draft.tags`, so that a loop is
    asked about under the name it has now, after whatever renamed it.
    """
    entry = draft.kernel.default_entrypoint
    return {
        name: tuple(iname.tags)
        for name, iname in sorted(entry.inames.items())
        if iname.tags
    }


def _statement_of(draft: _Draft, insn_id: str) -> str | None:
    """The term statement an instruction of the kernel is, or computes a sum of.

    A statement that reads one sum more than once has its sums computed once
    each, by instructions of their own before it, in its loops
    (:attr:`loopty.lower.Lowering.sum_statements`); a message names the
    statement for them, as it would if the sums were in it. The others assign
    a ragged row's length (:func:`loopty.lower._count_inits`), which the term
    has no statement for.
    """
    statements = {_sanitize(stmt_id): stmt_id for stmt_id in draft.coords}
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


def _materialize_scoped_temps(
    kernel: Any, term: Term, memory_overrides: Mapping[str, str]
) -> Any:
    """Update OpenCL address space and bounded shapes for ``ScopedTemp`` arrays."""
    if kernel is None or not term.scoped_temporaries:
        return kernel
    from loopty.backend import bounded_extents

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
    """Why loopy could not generate code for this draft, or ``None``.

    Limits of loopy 2025.2, all measured rather than guessed, in the order
    they are asked:

    * a concurrent tag (a hardware axis, ``ilp`` or ``vec``) inside a ragged
      fiber, or on a loop loopy defines in one domain with a fiber's length:
      a device run of the design's spmv schedule fails on it (see
      :func:`_ragged_reason`);
    * a hardware axis on a reduction nested in another: code generation for a
      double sum with its inner reduction on a local axis fails ("instruction
      ... does not use all local hw axes");
    * the three ways loopy refuses to realize a reduction, asked as it asks
      them (see :func:`_reduction_reason`): partly on a local axis and partly
      in sequence (applying loopy's own ``split_reduction_outward`` remedy to
      the spmv schedule fails on this one), across two local axes, and on any
      other concurrent axis, a group axis above all;
    * a local axis whose extent has no numeric maximum, where a reduction on
      a local axis needs one (see :func:`_extent_reason`);
    * loopy's rules for sharing and numbering hardware axes: an axis loopy is
      asked to choose (``l.auto``), two loops of one instruction on one axis,
      an instruction that runs on fewer axes than the kernel uses, and an axis
      numbered past an unused one (see :func:`_axis_reason`);
    * an unrolled or vectorized loop whose length is not a number when the
      code is generated (see :func:`_unroll_reason`), and a temporary loopy
      misreads once it has given an ``ilp`` or ``vec`` loop a copy of it per
      iteration (see :func:`_privatized_reason`);
    * a loop of a sum ordered outside a loop of its statement that runs in
      sequence, where loopy keeps one accumulator for the sum and drops the
      order (see :func:`_sum_place_reason`);
    * a loop ordered outside a loop loopy nests it inside, which loopy cannot
      run in that order (see :func:`_nest_reason`);
    * an array made atomic whose values loopy has no atomic update for (see
      :func:`_atomic_reason`);
    * what the target itself cannot do: the C target has no hardware axes,
      and no vector types for a temporary (see :func:`_target_reason`).

    The target's own limit comes last, because it is the one limit that
    :meth:`Schedule.retarget` removes; every other is loopy's on every target,
    and is said first so that retargeting does not merely trade one refusal
    for the next.

    Notes 11 and 14 of ``docs/loopy-notes.md`` have the tables of what loopy
    says to each, and note 6 the loop orders.
    """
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
    """A concurrent loop in a domain whose extent is read out of an array.

    loopy refuses any concurrent loop (``ConcurrentTag``: a hardware axis,
    ``ilp`` or ``vec``) in a domain that names a temporary as a parameter
    (``check_for_data_dependent_parallel_bounds``), and a ragged row's length
    is such a temporary: it is assigned inside the row loop and bounds the
    fiber. A hardware axis on the fiber cannot be launched, since its size
    is unknown until the row has been read. A schedule transformation can
    also put a dense loop into a domain with a temporary parameter. Check
    the actual domains after checking the source data-dependent loops.
    """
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
    if draft.kernel is None:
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
    """How loopy realizes a reduction over a loop with this tag.

    ``"local"``, ``"sequential"``, ``"unrolled"``, ``"ilp"`` or ``"refused"``,
    as ``loopy.transform.realize_reduction`` classifies a reduction's inames,
    and read off loopy's own tag classes so that the two cannot drift apart:
    an untagged loop is summed in sequence, and so is one loopy unrolls
    (``unr``, and ``ilp``, whose accumulator loopy also privatizes, which is
    why it is told apart); a local axis (``l.*``) is summed in a tree across
    the work items of a group; and a reduction over any other concurrent axis
    (a group axis ``g.*``, ``ilp.seq``, ``vec``) is not generated at all. The
    checker reads ``ilp`` differently, as an order-free loop
    (:data:`PARALLEL_TAG_PREFIXES`), which is what makes it ask an
    accumulation's permission to be reassociated before a reduction loop is
    tagged so, and ``vec`` too.
    """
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
    """Why loopy would refuse to realize one reduction, or ``None``.

    Asked in the order loopy asks (``map_reduction`` in
    ``loopy.transform.realize_reduction``), so that the reason is the error
    loopy would raise: part of it on a local axis and part in sequence, then
    two local axes, then a concurrent axis that is not a local one. A
    reduction is generated only when every loop of it is sequential, or when
    it is one loop, on a local axis.

    One more is asked after those, because loopy meets it later, when it
    privatizes the temporaries of an ``ilp`` loop: a reduction over an
    ``ilp`` loop has its accumulator privatized along that loop, and whether
    loopy then accepts the instruction that initializes it outside the loop
    changes from one run to the next with Python's string hash seed (the same
    kernel was refused under some seeds and built under others, in 2025.2). A
    fact that holds only on some runs is not a fact, so it is refused; ``unr``
    unrolls the sum in order and builds.
    """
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
    """A reduction on a local axis whose partial sums loopy cannot size.

    loopy sums a reduction on a local axis as a tree, over an array in local
    memory with one cell per work item of every local axis the statement runs
    on: the reduction's own, and those of the statement's loops around it
    (``map_reduction_local`` in ``loopy.transform.realize_reduction``). The
    shape of that array has to be a number when the code is generated, so
    each of those extents needs a numeric maximum over every value of the
    sizes. loopy looks for it with ``static_max_of_pw_aff(...,
    constants_only=True)`` on the loop's bounds, and this asks it the same way:
    ``y[i] = reduce_sum(a[i, j] for j in Fin[i + 1])`` with ``j`` on ``l.0``
    has none while ``n`` is free, and has 8 in a kernel over ``Fin[8]``.
    """
    if draft.kernel is None:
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
    """The extent of ``iname`` when it has no numeric maximum, or ``None``.

    Asked as ``loopy.transform.realize_reduction`` asks it, of the size in the
    loop's bounds: the extent over every value of the sizes and of the loops
    around it.
    """
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff
    from loopy.symbolic import pw_aff_to_expr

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
    """For each loop of ``kernel``, the loops loopy nests it inside, and why.

    Read off loopy's own ``find_loop_nest_around_map``, the nesting both of
    its schedulers keep to, so that the two cannot drift apart. loopy nests a
    loop inside another for one of two reasons. A domain that names a loop as
    a parameter is defined inside that loop, with every loop it defines: a
    ragged fiber's domain names its row, and so does the inner domain of a
    nest another statement leaves (note 10 of ``docs/loopy-notes.md``). And a
    loop whose instructions are some of another loop's, and not all of them,
    runs inside it, whatever the domains say: ``k`` in ``w[r + 1, k] = w[r, k]
    + reduce_sum(val[r, j] for j in val.dom[r])`` shares one domain with ``r``
    and is still nested in it, because the length of row ``r`` is assigned in
    ``r`` and outside ``k``. The loops a loop is nested in are these, and the
    ones those are nested in, in turn, each with the reason in words, each
    loop named by ``show``.
    """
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
    """Does loopy keep a sum's accumulator per iteration of a loop so tagged?

    It does on a hardware axis, where each work item has its own, and on an
    ``ilp`` loop, whose iterations it gives a copy each.
    """
    from loopy.kernel.data import IlpBaseTag

    if not tag:
        return False
    return _hardware_axis(tag) or isinstance(_loopy_tag(tag), IlpBaseTag)


def _sum_place_reason(draft: _Draft) -> str | None:
    """A loop of a sum outside a statement loop loopy runs in sequence, or ``None``.

    loopy keeps one accumulator for a sum, set before the sum's loops and
    stored after them, inside every loop of the sum's statement. A loop of
    the sum that :meth:`Schedule.prioritize` puts outside a loop of the
    statement then needs an accumulator for each iteration of that loop,
    which loopy keeps only on a hardware axis and on an ``ilp`` loop (see
    :func:`_privatizing`); on any other loop it drops the loop priority and
    runs the sum inside, as if it had not been asked. A loop of a sum that
    is itself on a hardware axis, or tagged ``ilp`` or ``vec``, has no place
    in the order either: loopy realizes it where it realizes the sum.
    """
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
    """The loop priorities that run each sum's loops where the schedule says.

    A sum's loops in sequence, outermost first: loopy otherwise chooses
    their order, and ran the inner loop of a split sum outside its outer
    one, adding every 256th term first (``for s_inner ... for s_outer``),
    which is not the order the native run adds them in. And each loop of a
    sum before every statement loop it runs outside of (see
    :meth:`Schedule.prioritize`), but a loop on a hardware axis: that is no
    loop of the generated code, every work item has an accumulator of its
    own, and loopy warns that it cannot enforce an order with one.
    """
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
    """Drop redundant outer iname parameters from child domains when reordered.

    When ``order`` places a child domain's loop outside a parameter iname
    inherited from an enclosing domain, simplify the child domain against its
    enclosing ancestor domains via ``gist`` and remove any iname parameters
    that no remaining constraint couples to the child's own loops (verified by
    exact ISL set equality). Truly coupled domains (triangular masks, ragged
    fibers) keep their parameters untouched.
    """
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
    """A loop ordered outside a loop loopy nests it inside, or ``None``.

    loopy keeps a nesting of its own (see :func:`_enclosing_loops`): a ragged
    fiber inside its row, because the row's length is read there, the loops
    of a statement that another statement leaves inside the loops around it
    (note 10 of ``docs/loopy-notes.md``), and a statement loop inside the row
    of a ragged reduction in it, because the row's length is assigned outside
    the statement loop. The loop priority :func:`_with_priority` sets is only
    a preference, and loopy drops it when the two disagree ("Cannot satisfy
    constraint that iname ... must be nested within ...") and runs a nest of
    its own choosing, which the cast facts did not check and which can run a
    dependence backwards. A tile of a ragged fiber with its row orders
    ``j_outer`` before ``r_inner``, and an interchange can put the fiber
    before the row outright.

    Read off the kernel after the step and asked of each statement's ordered
    loops, which is the nest the priority states; a parallel loop has no
    place in it. Checking loopy's own linearized nest against the order would
    be the complete answer, and would cost a scheduling pass per step.
    """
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
    """A hardware axis loopy will not assign as the schedule asks, or ``None``.

    loopy has four rules about the axes of a kernel that the casts cannot
    see, asked here in the order loopy meets them, each off the kernel's own
    instructions and tags:

    * ``l.auto`` asks loopy to choose a local axis, which it does only inside
      its own transforms (``precompute``, ``buffer_array``); a kernel that
      still has one is refused when loopy prepares it for code generation;
    * one loop of an instruction per axis (``check_for_double_use_of_hw_axes``),
      and ``vec`` counts as an axis there: two loops of one statement on
      ``l.0`` are refused, and the loop of a reduction is one of its
      statement's, because the sum runs inside the statement's loops (the
      instruction loopy names is then the accumulator's initialization);
    * every instruction runs on every group and local axis the kernel uses
      (``check_for_unused_hw_axes``): a statement beside a loop on ``g.0``
      that runs in no loop on ``g.0`` is refused, and so is a sum whose
      accumulator is set up and updated outside the loop on that axis, as a
      sum beside another on a local axis is. loopy names a remedy,
      ``add_inames_for_unused_hw_axes``, which runs the instruction once per
      work item, all of them writing one cell; loopty does not apply it;
    * the axes of each kind are numbered from 0 up with none left out, over
      the whole kernel (``get_grid_sizes_for_insn_ids``): ``l.1`` needs a
      loop on ``l.0``.

    Which loops an instruction of a reduction runs in follows
    ``loopy.transform.realize_reduction``: a sum's own instructions run in the
    statement's loops, its own, and those of the sums around it; the
    statement's instruction runs in its loops and on the axis of every sum in
    it that is summed on a local axis, since that sum's result is read by
    every work item of the group.
    """
    if draft.kernel is None:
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
        from loopy.isl_helpers import static_max_of_pw_aff

        from loopty.named import as_isl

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
                    max_aff = as_isl(
                        static_max_of_pw_aff(
                            entry.get_iname_bounds(iname).size, constants_only=True
                        )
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
        # largest of the loops' extents, made static where the assumptions give
        # one expression of the sizes; a piecewise one is refused in codegen.
        from loopy.diagnostic import StaticValueFindingError
        from loopy.isl_helpers import static_max_of_pw_aff

        from loopty.named import as_isl

        tag = next(
            t for t in tags[names[0]] if isinstance(t, grid_tags) and t.key == key
        )
        # The maximum is taken in islpy; loopy main keeps bounds and assumptions
        # as namedisl objects, so each bound is read back with as_isl and the
        # maximum goes to loopy's static_max_of_pw_aff in loopy's own kind.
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
                static = as_isl(
                    static_max_of_pw_aff(
                        to_named(largest),
                        constants_only=isinstance(tag, LocalInameTag),
                        context=entry.assumptions,
                    )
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
    """Find an affine lower bound ``L(outer)`` and constant width ``W`` for ``iname``.

    Loops produced by streaming/tiling (e.g. ``4*t <= j <= 3 + 4*t and j < n``
    or banded ``4*t <= j <= 3 + 4*t and i - W < j <= i``) have a fixed constant
    span ``W`` relative to an affine outer lower bound ``L(outer)``, even though
    projecting out ``t`` leaves ``j`` unbounded. Returning ``(lo_expr, W)``
    allows zero-basing ``j = L(outer) + j_unr`` (``0 <= j_unr < W``) so Loopy
    can unroll or vectorize the loop cleanly without modifying Loopy.
    """
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff
    from loopy.symbolic import aff_to_expr, get_dependencies

    from loopty.named import as_isl_set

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
        pos = dom.find_dim_by_name(isl.dim_type.set, iname)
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
            lo_expr = aff_to_expr(to_named(lo_aff))
            dep_names = {
                v.name if isinstance(v, prim.Variable) else str(v)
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
    """Does ``iname`` run a number of times known when the code is generated?

    Asked as loopy asks it before it unrolls or vectorizes a loop
    (``generate_unroll_loop`` and ``generate_vectorize_loop`` in
    ``loopy.codegen.loop``): of the loop's bounds with every size and every
    other loop projected out, which isl cannot bound when a size is free
    (``unbounded optimum``, raised from inside code generation, naming no
    loop). A triangle ``j < i + 1`` inside ``i < 8`` has one: at most 8.
    A loop with a parametric affine lower bound and constant width
    (e.g. ``4*t <= j <= 3 + 4*t``) also has one via :func:`_constant_width_offset`.
    """
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff

    entry = kernel.default_entrypoint
    try:
        size = entry.get_iname_bounds(iname, constants_only=True).size
        static_max_of_pw_aff(size, constants_only=True)
        return True
    except (isl.Error, StaticValueFindingError):
        return _constant_width_offset(entry, iname) is not None


def _extent_text(kernel: Any, iname: str) -> str:
    """The extent of ``iname`` in words, as its bounds give it."""
    from loopy.symbolic import pw_aff_to_expr

    size = kernel.default_entrypoint.get_iname_bounds(iname).size
    try:
        return f"at most {pw_aff_to_expr(size)}"
    except Exception:  # noqa: BLE001 - a piecewise extent is shown as isl has it
        return f"at most {size}"


def _unroll_reason(draft: _Draft) -> str | None:
    """An unrolled or vectorized loop without a numeric length, or ``None``.

    loopy writes out the body of a loop tagged ``unr`` or ``ilp`` once per
    iteration, and vectorizes a loop tagged ``vec`` into vectors of a fixed
    length, or unrolls it where it cannot; each needs the number of
    iterations as a number when the code is generated (see
    :func:`_has_numeric_length`). A loop over ``Fin[n]`` with ``n`` free has
    none, on any target and whether it is a statement's loop or a reduction's.
    Split by a fixed factor, the inner half has one, and builds.
    """
    if draft.kernel is None:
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
    """A temporary loopy gives an ``ilp`` or ``vec`` loop and then misreads.

    loopy gives a temporary written inside a loop tagged ``ilp`` (or
    ``ilp.seq``) or ``vec`` a copy per iteration of the loop: an array along
    it, or for ``vec`` a vector (``privatize_temporaries_with_inames``, from
    ``realize_ilp``). A sum's accumulator survives that, and two temporaries
    do not, on any target:

    * the length of a ragged row read inside the loop: it bounds the loop
      over the row's fiber, and loopy's bound still reads the temporary by its
      name, as one number, once it has become an array or a vector. Under
      ``ilp`` loopy generates the code and gets it wrong: the fiber's loop
      compares its variable with the whole array (``j <= -1 + nl_cnt_r``
      after ``int32_t nl_cnt_r[8]``), and the C run reads past the row, or
      crashes. Under ``vec`` code generation fails from inside loopy (a
      ``TypeError`` or an ``AssertionError``, in 2025.2), or writes OpenCL
      that reads a vector as the bound and does not compile, which is what
      loopy main does;
    * the partial sums of a reduction on a local axis inside a ``vec`` loop,
      which loopy keeps in an array in local memory (a ``TypeError`` in
      2025.2; loopy main writes OpenCL that reads the vectorized loop's
      variable and never declares it, which does not compile). An ``ilp``
      loop around one builds.

    Both were measured on loops over ``Fin[8]``; over ``Fin[n]`` the loop has
    no length to unroll or vectorize by, which :func:`_unroll_reason` says
    first. In an OpenCL sequential sum loopy emits an undeclared vector loop
    variable if the summand uses it. A lane-independent sum can broadcast.
    On C the vector accumulator itself is :func:`_target_reason`'s.
    """
    if draft.kernel is None:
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
            from loopy.symbolic import Reduction as LoopyReduction
            from loopy.symbolic import get_dependencies

            from loopty.lower import walk

            for node in walk(insn.expression):
                if not isinstance(node, LoopyReduction):
                    continue
                for name in vectorized:
                    if name in get_dependencies(node.expr):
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
    if isinstance(expr, prim.Variable):
        return 1 if expr.name == var else 0
    if isinstance(expr, prim.Sum):
        total = 0
        for child in expr.children:
            coeff = _linear_coeff(child, var)
            if coeff is None:
                return None
            total += coeff
        return total
    if isinstance(expr, prim.Product):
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


def _vectorize_stride_reason(draft: _Draft) -> str | None:
    """An OpenCL ``vec`` loop without unit-stride access on a vectorized array."""
    if draft.target not in _GPU_TARGETS or draft.kernel is None:
        return None
    from loopy.kernel.array import FixedStrideArrayDimTag, VectorArrayDimTag
    from loopy.kernel.data import VectorizeTag
    from loopy.symbolic import get_dependencies

    from loopty.lower import walk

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
                    if not isinstance(node, prim.Subscript):
                        continue
                    if not isinstance(node.aggregate, prim.Variable):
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
_C_TARGETS = ("c", "c-source", "wasm")

#: The GPU targets supporting work-group ``g.*`` / ``l.*`` axes and shared memory.
_GPU_TARGETS = ("opencl", "cuda")


#: The element types loopy's OpenCL target makes an update atomic for: its
#: ``emit_atomic_update`` writes a compare-and-swap loop for these alone.
_ATOMIC_DTYPES = ("int32", "int64", "float32", "float64")


def _atomic_kernel(kernel: Any, array: str, updates: Collection[str]) -> Any:
    """``kernel`` with ``array`` held for atomics, and every access to it atomic.

    The instructions ``updates`` become loopy's ``AtomicUpdate`` of the
    array; any other that writes it initializes it atomically
    (``AtomicInit``), and one that reads it loads it atomically
    (``AtomicLoad``): loopy refuses a non-atomic access to an array
    declared for atomics. A load, and a read by a store that is no update,
    is read as the array's own dtype, which
    loopy would otherwise give a temporary computed from it, the accumulator
    of a sum of it, and then refuse that temporary's plain start (note 31 in
    ``docs/loopy-notes.md``).
    """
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
                # the dtype it holds, as a load does. (An update keeps its
                # read as written: the compare-and-swap finds it there.)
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
    """An array made atomic whose updates loopy cannot make atomic, or ``None``.

    loopy's OpenCL target writes an atomic update as a compare-and-swap loop
    for ``int32``, ``int64``, ``float32`` and ``float64`` values, and raises
    ``NotImplementedError`` for any other when it generates the code. The C
    target needs none (see :meth:`Schedule.atomic`).
    """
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
    """What the target cannot do at all, or ``None``.

    The C targets have no hardware axes: loopy's C code runs in one thread,
    and code generation for a loop on ``g.*`` or ``l.*`` stops with "plain C
    does not have group hw axes" (or local). Nor do they have vector types:
    loopy keeps a temporary written inside a ``vec`` loop, the accumulator of
    a sum in the loop, as a vector along it, and its C code generator does not
    know how to declare one. A ``vec`` loop that writes no temporary is only
    unrolled, and builds. (The one other temporary, the length of a ragged
    row, cannot be a vector on any target; :func:`_privatized_reason` says
    so.)

    Asked last (see :func:`_unbuildable_reason`): it is the one limit that
    retargeting to OpenCL removes.
    """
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


# }}}


def definition_of(obj: Any, term: Term) -> dict[str, Any]:
    """What the facts about ``obj`` name it by: its owner, module and line.

    The keywords :func:`lanky.ledger.fact_id` takes. A kernel or a program
    gives its definition, the qualified name, the module its file's path
    gives it and its line, which is what its own facts are keyed by
    (:mod:`loopty.kernel`); a schedule gives the definition of what it
    schedules; a term gives its name alone, since nothing says where it was
    defined.
    """
    if isinstance(obj, Schedule):
        return dict(obj._definition)
    qualname = getattr(obj, "qualname", None)
    if isinstance(qualname, str) and qualname and not isinstance(obj, Term):
        line = getattr(obj, "line", None)
        return {
            "owner": qualname,
            "module": getattr(obj, "module", None) or None,
            "line": line if isinstance(line, int) else None,
        }
    return {"owner": term.name, "module": None, "line": None}


def _term_of(obj: Any) -> Term:
    """The term of a kernel, a schedule, or a term."""
    if isinstance(obj, Term):
        return obj
    term = getattr(obj, "term", None)
    if term is None and hasattr(obj, "trace"):
        term = obj.trace()
    if isinstance(term, Term):
        return term
    raise TypeError(f"{obj!r} is not a kernel and has no term to schedule")


def _with_priority(kernel: Any, orders: Iterable[Sequence[str]]) -> Any:
    """Set loopy's loop priority to exactly these nests.

    Replacing rather than adding is the point: ``lp.prioritize_loops``
    accumulates, and after an interchange the old priority contradicts the new
    one, which loopy can only report as an unschedulable kernel.
    """
    entry = kernel.default_entrypoint
    priorities = frozenset(tuple(order) for order in orders if len(order) > 1)
    return kernel.with_kernel(entry.copy(loop_priority=priorities))


@dataclass
class _Draft:
    """The state one transformation builds, before the checker sees it."""

    coords: dict[str, tuple[str, ...]]
    order: list[str]
    tags: dict[str, str]
    #: The loopy kernel, or ``None`` once a step could not be written as one;
    #: see :attr:`Schedule.kernel`.
    kernel: Any
    #: Reduction iname -> the key of the reduction it belongs to. A term may
    #: have two reductions writing the same array with different exactness, so
    #: an iname has to name *which* one, not merely what it accumulates into.
    reductions: dict[str, str] = field(default_factory=dict)
    #: Reduction key -> ``(accumulated array, exactness class)``.
    reduction_info: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: The step's reindexing of each statement it renames, from the loops it
    #: replaces to the loops that replace them: the step's own map, or the part
    #: of it over a statement's loops; see :meth:`Schedule._reindex_into`.
    mappings: dict[str, isl.Map] = field(default_factory=dict)
    reassoc: set[str] = field(default_factory=set)
    #: Loop variables whose extent comes from an array; see
    #: :func:`data_dependent_inames`. A split passes the property to both halves.
    data_dependent: set[str] = field(default_factory=set)
    #: Why the step could not be written as a loopy kernel, when it could not.
    unbuildable: str | None = None
    #: Reduction key -> the key of the reduction it is nested in, for every
    #: reduction that is nested in another; see :func:`_unbuildable_reason`.
    nested_in: dict[str, str] = field(default_factory=dict)
    #: The target the schedule is written for; what it cannot do at all is
    #: asked last (see :func:`_target_reason`).
    target: str = "c"
    #: Reduction key -> the loops of the sum, outermost first, as the kernel
    #: names them; a split puts the two it makes where the one it split was.
    sums: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: A loop of a sum -> the loops of its statement it runs outside of (see
    #: :meth:`Schedule.prioritize`); a sum's loops run inside every loop of
    #: their statement otherwise.
    outside: dict[str, frozenset[str]] = field(default_factory=dict)
    #: The arrays whose updates are atomic (see :meth:`Schedule.atomic`).
    atomic: set[str] = field(default_factory=set)
    #: The arrays two of whose updates this step runs at the same time,
    #: atomically (see :meth:`Schedule._concurrent_updates`); not carried to
    #: the next step.
    concurrent: set[str] = field(default_factory=set)
    #: What the step did to the loops, for the handles that name them (see
    #: :meth:`Schedule._moved_loops`): a loop it renamed, ``j`` to ``i`` by a
    #: fusion; a loop it replaced by two, a split's outer and inner; and the
    #: loops a map named that no loop had been.
    renamed: dict[str, str] = field(default_factory=dict)
    children: dict[str, tuple[str, str]] = field(default_factory=dict)
    made: list[str] = field(default_factory=list)
    #: How a message names a loop of the draft, by its path
    #: (:meth:`Schedule._shown`); a loop's own name until the step's are known.
    shown: Any = None

    #: How a message names an array and a statement of the term.
    array_shown: Any = None
    stmt_shown: Any = None
    #: The instructions that compute a statement's sums once, before it, and
    #: the statement (:attr:`loopty.lower.Lowering.sum_statements`).
    sum_statements: dict[str, str] = field(default_factory=dict)
    #: Internal ``__local`` temporary names created by :meth:`parallel_reduce`.
    parallel_reduce_temps: list[str] = field(default_factory=list)
    #: Statement id -> local axes ``"l.<k>"`` driven by :meth:`parallel_reduce`.
    parallel_reduce_axes: dict[str, set[str]] = field(default_factory=dict)
    #: ``(stmt_id, axis_num)`` -> ``(tid_iname, width)`` for reusing lane inames.
    parallel_reduce_lanes: dict[tuple[str, int], tuple[str, int]] = field(
        default_factory=dict
    )

    def show(self, name: str) -> str:
        """A loop of the draft by its path, as everything printed names it."""
        return name if self.shown is None else self.shown(name)

    def show_array(self, name: str) -> str:
        """An array of the term by its path, ``l2p.R``."""
        return name if self.array_shown is None else self.array_shown(name)

    def show_stmt(self, stmt_id: str) -> str:
        """A statement as the source writes it, with its line."""
        return stmt_id if self.stmt_shown is None else self.stmt_shown(stmt_id)


@dataclass(frozen=True)
class _Gone:
    """What became of a loop no step left: the step's text and what it made.

    ``made`` are the handles of the loops that replaced it (a split's two),
    and ``why`` says what happened where nothing did (a substitution took
    out every statement that ran in it).
    """

    step: str
    made: tuple[Any, ...] = ()
    why: str = ""


def _defined_at(root: Any) -> str:
    """`` (defined at spmv.py:102)`` for a kernel or a program, or ``""``."""
    where = getattr(root, "where", None) or getattr(_term_of(root), "where", "")
    return f" (defined at {where})" if where else ""


def _first_loops(
    index: _Index,
    term: Term,
    order: Sequence[str],
    reduction_inames: Mapping[str, Sequence[str]],
) -> dict[tuple, tuple[str, ...]]:
    """The loop each loop of the source is before any step, by its handle's key.

    A ``for`` loop is the iname of its name; a sum's binder is the loop of
    each reduction it binds, as the lowering named it (a sum's binder is
    renamed there when two sums share it, see
    :attr:`loopty.lower.Lowering.reduction_inames`). Two sums of one binder
    name are told apart in the order of the source. A loop of a program's
    checked point is the iname the program made for it
    (:func:`loopty.handles.checks_of`).
    """
    lowered: dict[str, list[str]] = {}
    for stmt in term.stmts:
        for position, (reduction, _enclosing) in enumerate(
            _reduction_nesting(stmt.expr)
        ):
            names = reduction_inames.get(f"{stmt.id}:{position}", reduction.inames)
            for name, low in zip(reduction.inames, names, strict=False):
                if low not in lowered.setdefault(name, []):
                    lowered[name].append(low)
    binders = binders_of(term)
    summed: dict[str, list[Any]] = {}
    for binder in binders:
        if binder.sum:
            summed.setdefault(binder.name, []).append(binder)
    out: dict[tuple, tuple[str, ...]] = {}
    for binder in binders:
        if not binder.sum:
            names: tuple[str, ...] = (binder.name,) if binder.name in order else ()
        else:
            found = lowered.get(binder.name, [])
            same = summed[binder.name]
            if len(same) > 1 and len(found) == len(same):
                names = (found[same.index(binder)],)
            else:
                names = tuple(found)
        if names:
            out[(binder, None, ())] = names
    # the loops of a program's checked points, which no line binds
    for binder in index.check_binders:
        if binder.name in order:
            out[(binder, None, ())] = (binder.name,)
    return out


def _names_index(source: Any, term: Term) -> _Index:
    """The names a handle of what a schedule schedules can have."""
    if isinstance(source, Term):
        return _Index(term, source)
    try:
        index = _handles_of(source)
    except Exception:  # noqa: BLE001 - an object whose term is the one given
        return _Index(term, source)
    return index if index.term is term else _Index(term, source)


def _keep_text(names: Sequence[str]) -> str:
    """``("O", "l")`` or ``"m"``: ``keep=`` as a step's text writes it."""
    if len(names) == 1:
        return repr(names[0])
    return "(" + ", ".join(repr(name) for name in names) + ")"


def _streaming_top(expr: Any) -> list[Any]:
    from loopty.streaming import _top_reductions

    return _top_reductions(expr)


def _one_first_cell(text: str, shown: str, term: Any, walk: Any) -> tuple[str, Any]:
    """The decided row that each instance has one cell before its row's first block.

    The running and offset rows, stated for Lean, take that cell as a
    coordinate of each instance; this row is what makes the statement one
    about every instance (:func:`loopty.streaming.first_cells_refuting`).
    """
    from loopty.streaming import first_cells_refuting, output_instances

    return (
        f"{text}: every instance of {shown}'s statement has exactly one cell before "
        "its row's first block",
        first_cells_refuting(walk.first, output_instances(term, walk), walk.t),
    )


def _streaming_shown(expr: Any, spelled: Mapping[str, str]) -> str:
    from loopty.streaming import _shown

    return _shown(expr, spelled)


def _streaming_project(domain: isl.Set, t: str, inames: Sequence[str]) -> isl.Set:
    """The blocks a nested sum has a key in: its domain, the keys projected out."""
    from loopty.streaming import _dims, _over

    names = [name for name in _dims(domain) if name not in inames]
    return _over(domain, (*names, t))


class _MadeLoops:
    """The loops the maps of a schedule's steps named: :attr:`Schedule.loops`."""

    def __init__(self, schedule: Schedule) -> None:
        self._schedule = schedule

    def __getattr__(self, name: str) -> Loop:
        if name.startswith("_"):
            raise AttributeError(name)
        schedule = self._schedule
        made = [key[1] for key in schedule._loops if key[0] is None]
        if name not in made:
            listed = ", ".join(made) if made else "none"
            raise AttributeError(
                f"{schedule!r} has no loop {name} a map of affine(...) named; the "
                f"loops its maps named are {listed}, and the loops of the source "
                f"are reached from {schedule._handles.name}"
            )
        return Loop(schedule._handles, None, (), name)

    def __dir__(self) -> list[str]:
        return [key[1] for key in self._schedule._loops if key[0] is None]


def _axis(axis: Any, method: str, loop: Any) -> int:
    """A hardware axis, a whole number from 0, or a ``ValueError``."""
    if isinstance(axis, bool) or not isinstance(axis, int) or axis < 0:
        raise ValueError(
            f"{method}({loop!r}, axis={axis!r}): an axis is a whole number from 0"
        )
    return axis


def _is_power_of_two(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 1
        and (value & (value - 1)) == 0
    )


def _unwrap_device(device: Any) -> Any:
    if hasattr(device, "device"):
        return device.device
    if hasattr(device, "devices") and device.devices:
        return device.devices[0]
    return device


def _resolve_parallel_reduce_width(
    width: int | None, device: Any, target: str, text: str
) -> int:
    """Resolve and validate ``parallel_reduce(..., width=, device=)``."""
    if width is not None:
        if not _is_power_of_two(width):
            raise ValueError(
                f"{text}: width must be a positive power of two, got {width!r}"
            )
        wg = width
        if device is not None and not isinstance(device, str) and wg > 1:
            resolved = _unwrap_device(device)
            max_wg = getattr(resolved, "max_work_group_size", None)
            if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
                wg = 1 << (max_wg.bit_length() - 1)
        return wg
    if isinstance(device, str):
        low = device.lower()
        if low == "cpu":
            return 1
        if low == "gpu":
            return 64
        if low == "auto":
            return 1 if target in _C_TARGETS else 64
        raise ValueError(
            f"{text}: device string must be 'auto', 'cpu', or 'gpu', got {device!r}"
        )
    if device is None:
        return 1 if target in _C_TARGETS else 64
    resolved = _unwrap_device(device)
    dev_type = getattr(resolved, "type", 0)
    # OpenCL CL_DEVICE_TYPE_CPU == 1 << 1 == 2
    if isinstance(dev_type, int) and bool(dev_type & 2):
        return 1
    wg = 64
    for attr in (
        "preferred_work_group_size_multiple",
        "wavefront_width_amd",
        "warp_size_nv",
    ):
        cand = getattr(resolved, attr, None)
        if _is_power_of_two(cand) and cand >= 1:
            wg = cand
            break
    max_wg = getattr(resolved, "max_work_group_size", None)
    if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
        wg = 1 << (max_wg.bit_length() - 1)
    return wg


def _article(word: str) -> str:
    """``a`` or ``an`` before ``word``."""
    return "an" if word[:1] in "aeiou" else "a"


@dataclass(frozen=True, eq=False)
class Step:
    """One step of a schedule as its checker saw it, kept for a cast Lean checks.

    ``old`` and ``new`` are each statement's coordinates before and after the
    step (the layouts, by statement id), ``maps`` the map of each statement
    the step moves as it was written (:class:`loopty.description.MapText`),
    or ``None`` where its projection has no independent text. ``isl_maps`` are
    the maps themselves, whose functional form isl gives as the witness that a step
    is total. ``order`` and ``tags`` are the
    loop nest after the step. ``parent`` is the schedule the step was taken
    from, and ``substitution`` whether the step computed an array where it is
    read, which changes what the instances read and so the dependences the
    later steps are checked against. ``assumptions`` are what the schedule
    assumed of the sizes when the step was taken (:meth:`Schedule.assume`),
    as terms, under which isl decided it.
    """

    text: str
    recipe: tuple[str, tuple, dict]
    old: Mapping[str, tuple[str, ...]]
    new: Mapping[str, tuple[str, ...]]
    maps: Mapping[str, MapText | None]
    isl_maps: Mapping[str, Any]
    order: tuple[str, ...]
    tags: Mapping[str, str]
    parent: Any = None
    substitution: bool = False
    assumptions: tuple[Any, ...] = ()
    #: The statements no longer run after this step: a substitution's
    #: producer and zeros, a window's zeros.
    gone: frozenset[str] = frozenset()
    #: The window a contraction keeps an array in (:class:`Window`), whose
    #: slots every later cast keeps the order of.
    window: Any = None
    #: A substitution's array, its producer and the statements that read it.
    substituted: tuple[str, Any, tuple[Any, ...]] | None = None
    #: Where each instance runs on the launch grid after the step
    #: (:func:`_work_items`), or ``None`` when no loop is on a hardware axis.
    work: Any = None
    #: Scratchpad arrays synchronized via work-group local barriers after this step.
    exchange: tuple[str, ...] = ()
    #: Statement loops a prioritized reduction runs outside, which give no order.
    unordered: frozenset[str] = frozenset()


@dataclass(frozen=True, eq=False)
class Window:
    """A window an array is kept in, as :meth:`Schedule.contract` took it.

    ``placement`` puts each cell in a slot, ``extents`` is the window's
    shape, ``producers`` store the array (one statement, or several: the
    copy and the recurrence of a triangle) and ``readers`` read it, a
    producer that reads it among them. The window was decided over the
    order of ``schedule`` (the schedule the steps start from) after
    ``steps``, the records before the contraction, and ``refusal`` is a
    refused one's read, by its position among the readers' reads
    (:func:`loopty.window.accesses`), and isl's triple: the read, the
    instance that stored its cell and the one that overwrote its slot.
    The term of the ``no-clobber`` fact: Lean states it from these
    (:func:`loopty.obligations.window_obligation`).

    ``private`` says that every work item keeps a window of its own, as
    loopy keeps a private temporary: a window of a number of cells. Then
    two accesses on two work items touch two windows, and only those on one
    work item have to keep the order of their slot (see
    :meth:`Schedule._per_work_item`). A window of a size, ``f_window[n]``,
    is one for every work item, kept in global memory on OpenCL; it is
    taken to be one on C too, which has no work items, so that a schedule's
    casts answer on C as they do once it is retargeted.
    """

    array: str
    placement: Any
    extents: tuple[Any, ...]
    producers: tuple[Stmt, ...]
    readers: tuple[Stmt, ...]
    schedule: Any
    steps: tuple[Any, ...]
    refusal: Any = None
    refuted: bool = False
    private: bool = True
    versioned: bool = False
    scratchpad: bool = False
    pad: tuple[int, ...] = ()

    @property
    def padded_extents(self) -> tuple[Any, ...]:
        """Physical window extents after adding per-axis bank-conflict padding."""
        if not self.pad or not any(self.pad):
            return self.extents
        return tuple(
            ext + p_val if p_val else ext
            for ext, p_val in zip(self.extents, self.pad, strict=True)
        )

    @property
    def producer(self) -> Stmt:
        """The first statement that stores the array, the only one where one does."""
        return self.producers[0]

    def lean_obligation(self) -> Any:
        """How Lean is to check that no read sees its slot overwritten."""
        from loopty.obligations import window_obligation

        return window_obligation(self)

    def __str__(self) -> str:
        return f"the window of {self.array}, {self.placement}"


@dataclass(frozen=True, eq=False)
class Defined:
    """The claim of a strict ``definedness`` fact, for Lean.

    Every read of ``array`` by ``readers`` is of a cell one of ``producers``
    stored before it, in the program's order: what :meth:`Schedule.substitute`
    and :meth:`Schedule.contract` take an array's reads to need, since neither
    keeps the zeros the program made it with. Stated as a kernel's
    definedness is (:func:`loopty.obligations.defined_obligation`), with
    isl's last writer as the witness; a read isl cannot list leaves it to
    isl.
    """

    term: Term
    array: str
    producers: tuple[Stmt, ...]
    readers: tuple[Stmt, ...]

    def written_before(self) -> tuple[list, list, Any]:
        """Read points, eligible source writers and their strict coverage."""
        from loopty import flow
        from loopty.obligations import stated_writers, written_before

        term = self.term
        places = [
            (stmt, tuple(indices), inames, domain)
            for stmt in self.readers
            for name, indices, kind, inames, domain in flow.statement_accesses(
                stmt, term
            )
            if name == self.array and kind in ("read", "acc")
        ]
        writers = stated_writers(term, list(self.producers))
        try:
            found = written_before(term, self.array, writers, places)
        except Exception:  # noqa: BLE001 - a question isl cannot be asked is isl's
            found = None
        return places, writers, found

    def lean_obligation(self) -> Any:
        """How Lean is to check it (see :mod:`lanky.obligations`)."""
        from loopty.obligations import IslOnly, defined_obligation

        term = self.term
        places, writers, found = self.written_before()
        if found is None:
            return IslOnly(
                f"a read of {self.array} or its write is one isl cannot list, so "
                "the last writer of each read is not known"
            ).lean_obligation()
        return defined_obligation(
            term,
            self.array,
            tuple(writers),
            tuple(places),
            tuple(tuple(per) for per in found[1]),
            _Settled(True),
        )


@dataclass(frozen=True)
class _Definedness:
    """The answer of :meth:`Schedule._defined`, for a fact to be made of.

    ``status`` is ``"decided"``, ``"refuted"`` or ``"assumed"``; ``why`` is
    the refusal in words, after the step that is refused, and empty when
    decided; ``term`` the claim for Lean.
    """

    status: str
    witness: Any
    detail: str
    why: str
    term: Any


@dataclass(frozen=True)
class _Settled:
    """isl's verdict on a fact a step decided when it was taken: ``ok``."""

    ok: bool


@dataclass(frozen=True)
class _WorkItemRefusal:
    """A dependence whose two accesses occupy distinct items on this axis."""

    dependence: _Dep
    witness: tuple
    axis: str
    items: tuple[int, int]
    hidden: Mapping[str, int]


@dataclass(frozen=True, eq=False)
class Cast:
    """The claim of a cast fact, for Lean: the schedule's steps up to this one.

    ``kind`` is ``bijective`` (the step renames the instances one for one) or
    ``monotone`` (the order after the step runs every dependence forward).
    ``schedule`` is the schedule the steps start from, which holds the
    kernel's term, its source order and its first layout, and ``steps`` are
    every step from there to this one. ``refuted`` says that isl refused the
    cast, and a refused ``monotone`` cast carries the dependence it reverses
    or runs on two work items, with isl's pair as ``refusal``; a refused
    cast with no such pair is not offered to Lean. Lean states it from those
    (:func:`loopty.obligations.cast_obligation`); isl decided it when the
    step was taken, so the question is not asked again.
    """

    schedule: Any
    steps: tuple[Step, ...]
    kind: str
    refusal: Any = None
    refuted: bool = False

    def lean_obligation(self) -> Any:
        """How Lean is to check this cast (see :mod:`lanky.obligations`)."""
        from loopty.obligations import cast_obligation

        return cast_obligation(self)

    def __str__(self) -> str:
        steps = ".".join(step.text for step in self.steps)
        return f"{self.kind} cast of {self.schedule._term.name}.{steps}"


#: loopy's warning that it schedules a kernel with its first scheduler, which
#: it does for every kernel with an ``ilp`` or ``vec`` loop (its second cannot
#: schedule one). Expected where a schedule's own tag made such a loop, and
#: noise in a run's output there, so :meth:`Schedule.tag` silences it.
_V1_FALLBACK = "v1_scheduler_fallback"


def _expecting_v1_scheduler(kernel: Any) -> Any:
    """``kernel`` with loopy's :data:`_V1_FALLBACK` warning silenced."""
    if isinstance(kernel, lp.TranslationUnit):
        return kernel.with_kernel(_expecting_v1_scheduler(kernel.default_entrypoint))
    silenced = frozenset({*kernel.silenced_warnings, _V1_FALLBACK})
    return kernel.copy(silenced_warnings=silenced)


def _transformed(kernel: Any, transform: Any, *args: Any, **kwargs: Any) -> Any:
    """``transform(kernel, ...)``, or ``None`` when there is no kernel left.

    A schedule whose kernel could not be rewritten (see :func:`_affine_kernel`)
    keeps being checked, so that its casts and its ``buildable`` fact say what
    it is, but there is nothing for a later loopy transform to act on.
    """
    return None if kernel is None else transform(kernel, *args, **kwargs)


@declining_methods
class Schedule:
    """A kernel plus the transformations applied to it, each one checked.

    ``Schedule(kernel, target="c")`` starts from the identity schedule. Every
    method returns a new schedule, so a rejected step leaves the previous one
    intact. ``.facts()`` yields the cast facts, ``DECIDED`` for the steps isl
    accepted and ``REFUTED`` with a witness for one it did not.

    ``sizes`` is a hint, not a constraint: the checks are made with the size
    parameters free, and the hint is used only to print a witness with concrete
    numbers in it, and as the default example inputs for ``loopty run``.

    A schedule given as ``kernel`` is started from as it stands: the schedule
    is built again from its kernel, on its target and with its sizes unless
    others are given, and its steps are replayed, each cast checked again, as
    :meth:`retarget` replays them; its example inputs come too. So
    ``Schedule(Schedule(k).split(k.i, 2))`` is that split of ``k``, and
    ``Schedule(Schedule(k, target="opencl"))`` an OpenCL schedule (#135),
    where the steps and the target were dropped and the outer schedule was
    one of ``k`` alone, which ``loopty run`` compared with ``k`` and found
    in agreement.

    Building a schedule and every public method of one run inside
    :func:`loopty.isl_reading.declining`
    (:func:`~loopty.isl_reading.declining_methods`): a step transforms the
    kernel with loopy and reads some of its expressions with loopy's isl
    reader, so :attr:`kernel` and :attr:`buildable` are made with loopty's
    readings, as the kernel is lowered, checked and generated.
    """

    def __init__(
        self,
        kernel: Any,
        target: str | None = None,
        sizes: dict[str, int] | None = None,
        *,
        _layouts: dict[str, str] | None = None,
        _term: Term | None = None,
        _names_from: Any = None,
        _parent_source: Any = None,
    ) -> None:
        if isinstance(kernel, Schedule):
            self._start_from(kernel, target, sizes)
            self._author_namespace = _author_namespace()
            return
        if target is None:
            target = "c"
        self._source = kernel
        self._parent_source = _parent_source
        self._author_namespace = _author_namespace()
        self._storage_checkpoints: tuple[Any, ...] = ()
        self._storage_binding = object()
        self._launch_cache: weakref.WeakKeyDictionary[Any, dict[Any, Any]] | None = None
        self._host_launch_cache: dict[Any, Any] | None = None
        self._workgroup_plan: _WorkgroupPlan | None = None
        #: The term the kernel's body traces, which postconditions, cited
        #: theorems and ``trace-faithful`` are about (:attr:`traced`), and the
        #: term the schedule compiles, the same unless a math step rewrote it
        #: (:meth:`rewrite`, which builds the schedule again from the term it
        #: leaves, given here).
        self._traced = _term_of(kernel)
        self._term = self._traced if _term is None else _term
        #: The math steps taken, each a :class:`loopty.rewriting.Rewritten`
        #: with its rows (:meth:`rewrite`).
        self._rewrites: tuple[Any, ...] = ()
        #: The precomputes and recomputes taken, each with its rows
        #: (:meth:`precompute`, :mod:`loopty.precompute`), and the
        #: tabulations (:meth:`tabulate`, :mod:`loopty.tabulate`).
        self._precomputes: tuple[Any, ...] = ()
        self._tabulates: tuple[Any, ...] = ()
        self._implementations: tuple[Any, ...] = ()
        #: How many of the steps, from the first, are term steps: math steps,
        #: precomputes, recomputes and tabulations, which come before any
        #: other step (:meth:`_term_step_refused`).
        self._term_steps = 0
        #: Where the schedule was made, ``Schedule(...)``; see :attr:`where`.
        self._made_at = _called_at()
        #: What the ids of the schedule's facts name the kernel by; see
        #: :meth:`fact_id`.
        self._definition = definition_of(kernel, self._term)
        #: The layout facts a ``monotone`` cast rests on: the dependences of a
        #: ragged array are computed over ``[r, j]``, which are its cells only
        #: while its layout keeps the rows apart, and a kernel that rewrites
        #: its counts or offsets is taken to (see :func:`loopty.typing.layout_facts`).
        self._layout_ids = tuple(
            dict.fromkeys(
                identifier
                for ids in layout_fact_ids(self._term, **self._definition).values()
                for identifier in ids
            )
        )
        from loopty.lower import normalize_target_name

        self._raw_target = target
        self._target = normalize_target_name(target)
        self._sizes = dict(sizes or {})
        #: The layout of each array over a domain that is not boxed; only
        #: :meth:`pack` sets it, so that the steps say how every array is kept.
        self._layouts = dict(_layouts or {})
        # The lowering, the dependences and their cross-check are a function
        # of the term, the target and the layouts: read back from the build
        # cache where a process built them before (loopty.build_cache).
        entry = build_cache.key(self._term, target, self._layouts)
        kept = build_cache.read(entry, self._term) if entry is not None else None
        #: Whether the lowering, dependences and cross-check were read back
        #: from the build cache (:attr:`cached`).
        self._cached = kept is not None
        self._lowering: Lowering = (
            kept["lowering"]
            if kept is not None
            else lower_generic(self._term, target, self._layouts)
        )
        self._kernel = self._lowering.kernel
        #: The kernel code is generated from: :attr:`_kernel`, which the steps
        #: transform, with its loops over a lattice counted (see
        #: :func:`_stepped`), and those loops' expressions.
        self._code = self._kernel
        self._strides: dict[str, str] = {}

        stmt_ids = tuple(stmt.id for stmt in self._term.stmts)
        self._layout = _Layout(
            stmt_ids=stmt_ids,
            coords={stmt.id: tuple(stmt.inames) for stmt in self._term.stmts},
        )
        self._domains = {stmt.id: _set_over(stmt) for stmt in self._term.stmts}
        self._instances = _instances(self._term, self._layout, self._domains)
        self._origin = self._instances
        self._origin_layout = self._layout

        seen_order: list[str] = []
        edges: dict[str, set[str]] = {}
        indeg: dict[str, int] = {}
        for stmt in self._term.stmts:
            for iname in stmt.inames:
                if iname not in indeg:
                    seen_order.append(iname)
                    edges[iname] = set()
                    indeg[iname] = 0
            for prev_name, next_name in zip(
                stmt.inames, stmt.inames[1:], strict=False
            ):
                if next_name not in edges[prev_name]:
                    edges[prev_name].add(next_name)
                    indeg[next_name] += 1
        # Topological order with first-seen tie-breaking so every statement's
        # loop nesting (e.g. expanded reduction binder outside a shared inner
        # loop) is respected without disturbing terms already in order.
        order: list[str] = []
        remaining = list(seen_order)
        while remaining:
            ready = next((n for n in remaining if indeg[n] == 0), None)
            if ready is None:
                order.extend(remaining)
                break
            order.append(ready)
            remaining.remove(ready)
            for nxt in edges[ready]:
                indeg[nxt] -= 1
        self._order = order
        #: The loop order the term was written in, which the source order of
        #: its instances is read in (:func:`_time_map`), and every step's
        #: record from there (see :class:`Step`), for a cast Lean checks.
        self._origin_order = tuple(order)
        self._records: tuple[Step, ...] = ()
        #: What :meth:`assume` was told of the sizes, as terms, and the ids
        #: of the facts that record it, which every later cast rests on.
        self._assumptions: tuple[Any, ...] = ()
        self._assumption_ids: tuple[str, ...] = ()
        self._tags: dict[str, str] = {}
        # A reduction iname is not a coordinate of the instance space: a whole
        # reduction happens inside one statement instance. Splitting or tagging
        # one therefore renames no instance and reorders no dependence; what it
        # changes is the order of the accumulation, which is a question about
        # exactness rather than about dependences. A reduction is named by the
        # inames it has in the kernel, which are its binders unless the
        # lowering had to give it fresh ones (see Lowering.reduction_inames),
        # so that a step names the loop it acts on.
        self._reductions: dict[str, str] = {}
        self._reduction_info: dict[str, tuple[str, str]] = {}
        #: Which reduction each nested one sits in, by key; nesting is a fact
        #: about the term, so no step changes it.
        self._nested_in: dict[str, str] = {}
        #: Each sum's loops, outermost first, by key (see :class:`_Draft`).
        self._sums: dict[str, tuple[str, ...]] = {}
        #: The loops of its statement each loop of a sum runs outside of.
        self._outside: dict[str, frozenset[str]] = {}
        #: Internal ``__local`` buffers and lane bindings from :meth:`parallel_reduce`.
        self._parallel_reduce_temps: tuple[str, ...] = ()
        self._parallel_reduce_axes: dict[str, frozenset[str]] = {}
        self._parallel_reduce_lanes: dict[tuple[str, int], tuple[str, int]] = {}
        reduction_inames = self._lowering.reduction_inames
        for stmt in self._term.stmts:
            nesting = _reduction_nesting(stmt.expr)
            for position, (reduction, enclosing) in enumerate(nesting):
                key = f"{stmt.id}:{position}"
                self._reduction_info[key] = (
                    stmt.assignee.array,
                    reduction.exactness,
                )
                if enclosing:
                    self._nested_in[key] = f"{stmt.id}:{enclosing[-1]}"
                for iname in reduction_inames.get(key, reduction.inames):
                    self._reductions[iname] = key
                self._sums[key] = tuple(reduction_inames.get(key, reduction.inames))
        #: The names a handle can have (:mod:`loopty.handles`), and the loops
        #: of the kernel each loop of the source is now, by its handle's key:
        #: a tuple of names, or what became of it (see :meth:`_loop_names`).
        #: After ``rewrite(..., into=program)`` the term is the program's, and
        #: its arrays and loops are named from it: ``passes.m``, not
        #: the kernel's name, which has no array ``m``.
        self._names_from = _names_from
        named = kernel if _names_from is None else _names_from
        self._handles = _names_index(named, self._term)
        self._loops: dict[tuple, Any] = _first_loops(
            self._handles, self._term, order, reduction_inames
        )
        self._reassoc: frozenset[str] = frozenset()
        self._data_dependent = data_dependent_inames(self._term, reduction_inames)
        self._history: tuple[str, ...] = ()
        #: Each step as ``(method, args, kwargs)``, so that :meth:`retarget` can
        #: replay it against another target and have every cast checked again.
        self._steps: tuple[tuple[str, tuple, dict], ...] = ()
        #: The line each step was taken at, which its facts are placed at.
        self._steps_at: tuple[str, ...] = ()
        self._facts: tuple[Any, ...] = ()
        self._unbuildable: str | None = None
        self._unbuildable_step: str | None = None
        self._examples: dict[str, Any] | None = None

        params = set()
        for domain in self._domains.values():
            params |= set(domain.get_var_names(isl.dim_type.param))
        self._params = params

        time = _time_map(self._layout, self._order, {})
        lex = isl.Map.lex_lt(time.get_space().range())
        before = (
            time.apply_range(lex)
            .apply_range(time.reverse())
            .intersect_domain(self._instances)
            .intersect_range(self._instances)
        )
        #: The source order on the term's instances, which a substitution
        #: reads the direction of each dependence it carries over from
        #: (see :meth:`substitute`).
        self._before = before
        #: The arrays :meth:`substitute` computed where they are read, and
        #: the statements it took out of the kernel, which have no instances
        #: and no loops in the schedule any more.
        self._substituted: tuple[str, ...] = ()
        self._substitution_input: Schedule | None = None
        self._gone: frozenset[str] = frozenset()
        #: The arrays :meth:`contract` keeps in a window, and each window.
        self._windows: dict[str, Window] = {}
        self._deps = (
            kept["deps"]
            if kept is not None
            else _dependences(self._term, self._layout, self._instances, before, params)
        )
        #: The pairs of updates of one cell, which need no order but may not
        #: run at the same time unless atomic (see :func:`_updates`).
        self._updates = (
            kept["updates"]
            if kept is not None
            else _updates(self._term, self._layout, self._instances, before, params)
        )
        #: The arrays whose updates :meth:`atomic` made atomic.
        self._atomic: frozenset[str] = frozenset()
        #: What the term touched on each example input, logged once and
        #: shared by every schedule built from this one (see
        #: :meth:`_example_logs`).
        self._logged: dict[str, Any] = {}
        #: Pairs that only work items can separate (see :func:`_work_items`).
        self._within = (
            kept["within"]
            if kept is not None
            else _within_instances(self._term, self._layout, self._instances, params)
        )
        if kept is not None:
            self._deps_total, self._flow_note = kept["checked"]
        else:
            self._deps_total, self._flow_note = _cross_check(
                self._term, _union(dep.relation for dep in self._deps)
            )
            if entry is not None:
                build_cache.write(
                    entry,
                    self._term,
                    {
                        "lowering": self._lowering,
                        "deps": self._deps,
                        "updates": self._updates,
                        "within": self._within,
                        "checked": (self._deps_total, self._flow_note),
                    },
                )
        self._reindex = isl.Map.identity(
            self._instances.get_space().map_from_set()
        ).intersect_domain(self._instances)
        #: The arrays the program makes whose zeros no read sees, each with
        #: the ``definedness`` fact that shows it, and the others' with why
        #: a read may see them; the first are not zeroed (#290).
        self._unseen: dict[str, Any] = {}
        self._kept: dict[str, tuple[str, str]] = {}
        self._scoped_memory: dict[str, str] = {}
        self._iname_origin: dict[str, str] = {}
        self._drop_unseen_zeros()
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            self._kernel = _materialize_scoped_temps(
                self._kernel, self._term, self._scoped_memory
            )
            self._code = _materialize_scoped_temps(
                self._code, self._term, self._scoped_memory
            )
            self._unbuildable = _scoped_opencl_reason(
                self._code or self._kernel, self._term
            )
            if self._unbuildable is not None:
                self._unbuildable_step = (
                    f"Schedule({self._term.name}, target={self._target!r})"
                )

    # {{{ plumbing

    def _start_from(
        self, schedule: Schedule, target: str | None, sizes: dict[str, int] | None
    ) -> None:
        """Become ``schedule``, built again, on ``target`` and with ``sizes``.

        From its kernel, which is never a schedule, since a schedule built
        from one is built from its kernel; see the class.
        """
        plan = schedule._workgroup_plan
        if plan is not None:
            base = Schedule(
                plan.base._source,
                target=schedule._target if target is None else target,
                sizes=dict(schedule._sizes) if sizes is None else sizes,
            )
            base = _replaying(base, plan.base._steps, plan.base._steps_at)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
        else:
            out = Schedule(
                schedule._source,
                target=schedule._target if target is None else target,
                sizes=dict(schedule._sizes) if sizes is None else sizes,
            )
            out = _replaying(out, schedule._steps, schedule._steps_at)
        if schedule._examples is not None:
            out = out.example(**schedule._examples)
        self.__dict__.update(out.__dict__)

    def _clone(self) -> Schedule:
        """A shallow copy; every public method builds one rather than mutating."""
        other = object.__new__(Schedule)
        other.__dict__.update(self.__dict__)
        other._author_namespace = _author_namespace()
        other._storage_binding = object()
        other._launch_cache = None
        other._host_launch_cache = None
        other._workgroup_plan = None
        return other

    def _draft(self) -> _Draft:
        return _Draft(
            coords=dict(self._layout.coords),
            order=list(self._order),
            tags=dict(self._tags),
            kernel=self._kernel,
            reductions=dict(self._reductions),
            reduction_info=dict(self._reduction_info),
            reassoc=set(self._reassoc),
            data_dependent=set(self._data_dependent),
            nested_in=dict(self._nested_in),
            target=self._target,
            sums=dict(self._sums),
            outside=dict(self._outside),
            atomic=set(self._atomic),
            shown=self._shown,
            array_shown=self._shown_array,
            stmt_shown=self._stmt_shown,
            sum_statements=dict(self._lowering.sum_statements),
            parallel_reduce_temps=list(self._parallel_reduce_temps),
            parallel_reduce_axes={
                stmt: set(axes)
                for stmt, axes in self._parallel_reduce_axes.items()
            },
            parallel_reduce_lanes=dict(self._parallel_reduce_lanes),
        )

    @property
    def term(self) -> Term:
        """The term being scheduled, which the schedule compiles.

        The kernel's own term, :attr:`traced`, unless a math step rewrote what
        an array stores (:meth:`rewrite`): then the term it left.
        """
        return self._term

    @property
    def traced(self) -> Term:
        """The term the kernel's body traces, whatever the math steps rewrote.

        Postconditions, cited theorems and ``trace-faithful`` are about this
        term, and a rewrite's rows say that :attr:`term` computes what it does
        over the reals or the complex numbers (:mod:`loopty.rewriting`).
        """
        return self.__dict__.get("_traced", self._term)

    @property
    def rewritten(self) -> frozenset[str]:
        """The arrays a math step rewrote, compared at ``approx`` (:meth:`rewrite`).

        A tabulation (:meth:`tabulate`) rewrites what an array stores into an
        approximation of it, and its array is one of them too, with every
        array whose statement reads it, to any depth: a table a precompute
        made and the output that reads it.
        """
        steps = self.__dict__.get("_rewrites", ())
        tabulated = self.__dict__.get("_tabulates", ())
        return frozenset(rows.rewritten.array for rows in steps) | frozenset(
            name for rows in tabulated for name in rows.arrays
        )

    @property
    def where(self) -> str:
        """``file:line`` the schedule is written at, which its run is placed at.

        The line of its last step, ``.tag(c.inner, "ilp")``, or of
        ``Schedule(...)`` before any: where the schedule that runs is
        finished. Each fact of a step is at the step's own line, and an
        assumption at its ``.assume(...)``. A schedule made where no code of
        the user's calls (``loopty run`` schedules a kernel the file does
        not) is at its kernel's definition.
        """
        for at in reversed(self._steps_at):
            if at:
                return at
        return self._made_at or self._kernel_where()

    def _kernel_where(self) -> str:
        """``file:line`` of the kernel's definition, or of its first statement."""
        return (
            getattr(self._source, "where", "")
            or self._term.where
            or (self._term.stmts[0].where if self._term.stmts else "")
        )

    @property
    def source(self) -> Any:
        """The object the schedule was built from (a kernel, or a term).

        The kernel of a schedule given as the source, which the schedule is
        built again from (see the class).
        """
        return self._source

    @property
    def target(self) -> str:
        """The name of the loopy target, ``"c"`` or ``"opencl"``."""
        return self._target

    @property
    def sizes(self) -> dict[str, int]:
        """The size hint given at construction."""
        return dict(self._sizes)

    @property
    def kernel(self) -> Any:
        """The loopy kernel as transformed so far, the one code is made from.

        A loop whose domain has holes, such as the image of the diamond,
        runs over a counter of its steps rather than over the loop the checker
        knows, once a step has set the nest; :attr:`strides` names each such
        loop, and every other loop of :attr:`order` is the kernel's loop of
        that name. Statements that :meth:`affine` moved by maps of their own
        share their loops, and each runs at the points of its own image only,
        which its instruction's predicates state.

        Each sum's operands that read none of its binders are computed before
        it, once per iteration of the loops around it
        (:func:`loopty.hoist.hoist_invariants`): here, after every step, and
        not in the kernel the steps transform and check, so that no step and
        no fact sees the temporaries they are kept in.

        ``None`` once a step could not be written as a loopy kernel at all,
        which only :meth:`affine` can cause; the schedule's ``buildable`` fact
        says why, and :meth:`require_buildable` refuses before anything reads
        this.
        """
        made = self.__dict__.get("_hoisted")
        has_exchange = bool(self._records and self._records[-1].exchange)
        has_pr_barriers = bool(
            self._parallel_reduce_temps
            and self._target in _GPU_TARGETS
            and self.buildable[0]
        )
        if has_exchange or has_pr_barriers:
            # Never fall back to ordinary hoisting for a cast that relies on
            # fences. Only the exact unit checked for this code is valid.
            bound = self.__dict__.get("_checked_exchange")
            if (
                made is None
                or made[0] is not self._code
                or bound is None
                or made[1] is not bound.unit
                or not bound.order_matches()
            ):
                from loopty.storage import UnsupportedStoragePlan

                raise UnsupportedStoragePlan("stale scratchpad exchange order")
            return made[1]
        if made is None or made[0] is not self._code:
            # A clone shares this with the schedule it was made from until a
            # step gives it code of its own.
            made = (self._code, hoist_invariants(self._code))
            self._hoisted = made
        return made[1]

    def compiled(self, queue: Any = None) -> Compiled | Any:
        """The schedule built once, as a call on arrays where they are.

        ``schedule.compiled(ctx_or_queue)`` for a device schedule accepts
        either a ``pyopencl.Context`` or a ``pyopencl.CommandQueue``: the code
        is generated and built once per context (cached weakly per context),
        and the call takes the kernel's arguments by name as device arrays,
        enqueues the kernel and writes its outputs into the arrays passed, with
        nothing copied to the host. A ragged argument is a
        :class:`~loopty.compiled.Rows`. The argument contract is checked on the
        device, and ``.checking_once(...)`` checks named arguments on first use
        of each buffer only.

        On a schedule whose source kernel or program has unbound ``DType`` or
        ``Const`` parameters, returns a :class:`~loopty.compiled.PolymorphicCompiled`
        dispatcher with the same interface that specializes and caches lazily.

        ``schedule.compiled()`` for a C schedule: numpy arrays in, used as
        they are, the build kept between calls.
        """
        from loopty.compiled import AdaptiveCompiled, Compiled, PolymorphicCompiled

        if self._target == "cuda":
            from loopty.cuda import compiled as cuda_compiled
            from loopty.executor import _resolve

            self.require_buildable()
            device_ord = queue if isinstance(queue, int) else 0
            _, unit, _, _ = _resolve(self, running=False)
            return cuda_compiled(unit, device=device_ord)
        if getattr(self._source, "is_generic", False):
            return PolymorphicCompiled(self, queue)
        if self._workgroup_plan is not None and self._target == "opencl":
            return AdaptiveCompiled(self, queue)
        return Compiled(self, queue)

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Compile (cached weakly per OpenCL context) and enqueue directly.

        Reuses loopty's context cache (:meth:`compiled` on ``queue.context``)
        and applies ``checking_once`` without requiring any caller-managed cache
        dictionary. Returns the ``cl.Event`` directly (``None`` on C).

        When ``auto_events=True`` (the default), pending ``cla.Array.events``
        are collected from all device-array arguments (including :class:`Rows`),
        combined with ``wait_for``, and the returned ``cl.Event`` is attached to
        every output device array via ``arr.add_event(evt)``.
        """
        from loopty.compiled import _inner_context, _normalize_checking_once

        once_key = _normalize_checking_once(checking_once)
        if self._target != "opencl":
            if queue is not None:
                raise TypeError(
                    f"{self!r} is a C schedule and runs on the host; pass "
                    "queue=None or retarget('opencl') before launch(queue, ...)"
                )
            with _SCHEDULE_LAUNCH_LOCK:
                by_once = self.__dict__.get("_host_launch_cache")
                if by_once is None:
                    by_once = {}
                    self._host_launch_cache = by_once
                compiled = by_once.get(once_key)
                if compiled is None:
                    base = by_once.get(())
                    if base is None:
                        base = self.compiled()
                        by_once[()] = base
                    if once_key == ():
                        compiled = base
                    elif once_key is True:
                        compiled = base.checking_once()
                    else:
                        compiled = base.checking_once(*once_key)
                    by_once[once_key] = compiled
            return compiled.launch(
                None, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )

        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                f"{self!r}.launch() expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        ctx = queue.context
        with _SCHEDULE_LAUNCH_LOCK:
            cache = self.__dict__.get("_launch_cache")
            if cache is None:
                cache = weakref.WeakKeyDictionary()
                self._launch_cache = cache
            by_once = cache.get(ctx)
            if by_once is None:
                by_once = {}
                cache[ctx] = by_once
            compiled = by_once.get(once_key)
            if compiled is None:
                base = by_once.get(())
                if base is None:
                    base = self.compiled(_inner_context(ctx))
                    by_once[()] = base
                if once_key == ():
                    compiled = base
                elif once_key is True:
                    compiled = base.checking_once()
                else:
                    compiled = base.checking_once(*once_key)
                by_once[once_key] = compiled
        return compiled.launch(
            queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Schedule:
        """Replay this schedule onto a specialized source kernel or program.

        Accepts ``DType`` names or ``DType`` instances (via a mapping) and
        ``Const`` parameter values as keyword arguments. Every transformation
        step is replayed and re-verified by isl on the specialized term.
        """
        if not hasattr(self._source, "specialize"):
            raise TypeError(
                f"{self!r}: its source ({type(self._source).__name__}) "
                "cannot be specialized"
            )
        specialized_source = self._source.specialize(mapping, **bindings)
        if specialized_source is self._source:
            return self
        if self._workgroup_plan is not None:
            plan = self._workgroup_plan
            base_spec = plan.base.specialize(mapping, **bindings)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base_spec.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
            if self._examples is not None:
                out = out.example(**self._examples)
            return out
        out = Schedule(
            specialized_source,
            target=self._target,
            sizes=dict(self._sizes),
            _layouts=dict(self._layouts) if self._layouts else None,
        )
        out._made_at = self._made_at
        out = _replaying(out, self._steps, self._steps_at)
        if self._examples is not None:
            out = out.example(**self._examples)
        return out

    def __getitem__(self, item: Any) -> Schedule:
        """Positional ``DType`` specialization: ``sched[np.complex128]``."""
        if not hasattr(self._source, "unbound_type_params"):
            raise TypeError(
                f"{self!r}: its source ({type(self._source).__name__}) "
                "has no DType parameters"
            )
        items = item if isinstance(item, tuple) else (item,)
        unbound = self._source.unbound_type_params
        if not unbound:
            raise TypeError(f"{self!r} has no unbound DType parameters to specialize")
        if len(items) > len(unbound):
            names = ", ".join(dt.name for dt in unbound)
            raise TypeError(
                f"{self!r} takes at most {len(unbound)} DType binding(s) "
                f"({names}), got {len(items)}"
            )
        return self.specialize(
            {dt: val for dt, val in zip(unbound, items, strict=False)}
        )

    def parallel_for(
        self,
        loops: Any,
        *,
        device: Any = None,
        local_size: int | Sequence[int] | None = None,
        prefer_inner: bool = True,
        fallback: str = "shrink",
    ) -> Schedule:
        """Schedule one loop or a 2D ``(outer, inner)`` pair for OpenCL work-groups.

        Single-loop form ``parallel_for(loop, ...)``:

        * On a CPU device (``device="cpu"`` or ``CL_DEVICE_TYPE_CPU``), when
          ``local_size == 1``, or when neither ``device`` nor ``local_size`` is
          given, applies ``on_groups(loop)``.
        * On a GPU device (or when ``local_size > 1``), clamps ``wg`` to
          ``device.max_work_group_size`` (largest power of two fitting) and
          applies ``split(loop, wg).on_groups(loop.outer).on_items(loop.inner)``.
        * When ``device="auto"`` and ``local_size is None``, eagerly checks
          independence of ``loop`` via isl and attaches an adaptive
          work-group plan so :meth:`compiled` returns
          :class:`~loopty.compiled.AdaptiveCompiled`.

        Two-loop form ``parallel_for((outer, inner), ...)``:

        * Eagerly verifies independence of **both** ``outer`` and ``inner``
          symbolically via isl at schedule construction time, raising
          :class:`IllegalCast` immediately for dependent loop nests.
        * Uses an affine 2D split mapping (with ``prefer_inner=True`` placing
          ``inner`` on ``l.0`` for coalesced memory access and ``outer`` on
          ``l.1`` to fill warps/wavefronts when ``inner`` is small).
        * ``local_size``, when given as a 2-tuple, follows the order of
          ``loops``: ``(outer_wg, inner_wg)`` (or ``1`` as shorthand for
          ``(1, 1)``), building the concrete 2D-packed schedule directly
          (clamped to ``device`` limits when a device/queue/context is passed).
        * On a CPU device (``device="cpu"`` or ``CL_DEVICE_TYPE_CPU``) with
          ``local_size=None``, packs ``(1, 1)`` → ``on_groups(outer)`` so
          ``inner`` stays sequential for cache locality and SIMD.
        * When ``device="auto"`` or ``local_size is None`` on a non-CPU
          target, attaches an adaptive work-group plan so :meth:`compiled`
          returns :class:`~loopty.compiled.AdaptiveCompiled` and
          :meth:`launch` selects and caches portable tiles per runtime extents.

        ``device`` may be ``None``, ``"auto"``, ``"cpu"``, ``"gpu"``, or a
        ``pyopencl.Device``, ``CommandQueue``, or ``Context``.
        ``fallback`` may be ``"shrink"`` (default) or ``"error"``.
        """
        if fallback not in ("shrink", "error"):
            raise ValueError(
                f"fallback must be 'shrink' or 'error', got {fallback!r}"
            )
        if isinstance(device, str):
            low = device.lower()
            if low not in ("auto", "cpu", "gpu"):
                raise ValueError(
                    f"device string must be 'auto', 'cpu', or 'gpu', got {device!r}"
                )
            device = low
        if isinstance(loops, Sequence) and not isinstance(loops, str | bytes | Handle):
            loop_tuple = tuple(loops)
            if len(loop_tuple) == 0:
                raise ValueError("parallel_for() requires at least one loop")
            if len(loop_tuple) > 2:
                raise ValueError(
                    f"parallel_for() supports 1 or 2 loops, got {len(loop_tuple)}"
                )
        else:
            loop_tuple = (loops,)

        resolved_device = _resolve_device_object(device)
        is_cpu = _is_cpu_device(device)

        if len(loop_tuple) == 1:
            (loop,) = loop_tuple
            ls_1d: int | None
            if local_size is None:
                ls_1d = None
            elif isinstance(local_size, Sequence) and not isinstance(
                local_size, str | bytes
            ):
                if len(local_size) != 1:
                    raise ValueError(
                        "local_size for a 1D parallel_for must be a positive "
                        f"integer or 1-tuple, got {local_size!r}"
                    )
                val = local_size[0]
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    raise ValueError(
                        f"local_size must be a positive integer, got {local_size!r}"
                    )
                ls_1d = val
            elif (
                isinstance(local_size, int)
                and not isinstance(local_size, bool)
                and local_size >= 1
            ):
                ls_1d = local_size
            else:
                raise ValueError(
                    f"local_size must be a positive integer, got {local_size!r}"
                )

            if device == "auto" and ls_1d is None:
                probe = self.on_groups(loop)
                out = probe._clone()
                out._workgroup_plan = _WorkgroupPlan(
                    base=self,
                    loops=(loop,),
                    prefer_inner=prefer_inner,
                    fallback=fallback,
                    device="auto",
                )
                return out

            if ls_1d is not None:
                wg = ls_1d
            elif device == "gpu":
                wg = 64
            elif is_cpu or resolved_device is None:
                wg = 1
            else:
                wg = 64
            if resolved_device is not None and wg > 1:
                max_wg = getattr(resolved_device, "max_work_group_size", None)
                if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
                    wg = _prev_pow2(max_wg)
            if wg <= 1:
                return self.on_groups(loop)
            return self.split(loop, wg).on_groups(loop.outer).on_items(loop.inner)

        # 2D multi-axis parallel_for((outer, inner), ...)
        outer, inner = loop_tuple
        outer_iname = self._loop(outer, f"parallel_for(({outer!r}, {inner!r}))")
        inner_iname = self._loop(inner, f"parallel_for(({outer!r}, {inner!r}))")
        if outer_iname == inner_iname:
            raise ValueError(
                f"parallel_for(({outer!r}, {inner!r})) requires two distinct loops"
            )

        def _probe_2d() -> Schedule:
            if prefer_inner:
                return self.on_groups(inner, axis=0).on_groups(outer, axis=1)
            return self.on_groups(outer, axis=0).on_groups(inner, axis=1)

        if local_size is not None:
            if (
                isinstance(local_size, int)
                and not isinstance(local_size, bool)
                and local_size == 1
            ):
                out_wg, in_wg = 1, 1
            elif (
                isinstance(local_size, Sequence)
                and not isinstance(local_size, str | bytes)
                and len(local_size) == 2
                and all(
                    isinstance(v, int) and not isinstance(v, bool) and v >= 1
                    for v in local_size
                )
            ):
                # Convention: local_size matches loops order = (outer_wg, inner_wg)
                out_wg, in_wg = int(local_size[0]), int(local_size[1])
            else:
                raise ValueError(
                    "for 2D parallel_for((outer, inner), ...), local_size must be "
                    "a (outer_wg, inner_wg) pair of positive integers, 1, or None; "
                    f"got {local_size!r}"
                )
            tile = _clamp_2d_tile(
                (in_wg, out_wg), resolved_device, prefer_inner=prefer_inner
            )
            if tile[0] <= 1:
                # Verify independence of BOTH outer and inner eagerly via isl
                # even though the concrete schedule keeps inner sequential.
                _probe_2d()
            return _apply_wg_tile(
                self, (outer, inner), tile, prefer_inner=prefer_inner
            )

        # local_size is None: eagerly check independence of BOTH loops via isl.
        probe = _probe_2d()
        if is_cpu:
            return self.on_groups(outer)

        out = probe._clone()
        out._workgroup_plan = _WorkgroupPlan(
            base=self,
            loops=(outer, inner),
            prefer_inner=prefer_inner,
            fallback=fallback,
            device=device,
        )
        return out

    def parallel_reduce(
        self,
        loop: Any,
        width: int | None = None,
        axis: int = 0,
        device: Any = None,
    ) -> Schedule:
        """Reduce ``loop`` in parallel across a GPU work-group in ``__local`` memory.

        Lowers any ``reduce_sum`` binder — dense constant, dense symbolic
        ``Fin[N]``, or ragged CSR ``val.dom[r]``, including one binder of a
        multi-binder reduction — into a two-phase work-group reduction:

        1. Per-lane strided sequential partial sum over ``0 <= tid < width`` on
           ``l.<axis>`` (``iname = width * k + tid``) into a ``__local`` buffer.
           Because ``tid`` has static constant domain ``[0, width)``, both
           symbolic and ragged bounds satisfy Loopy's static-extent and
           data-dependent-loop checks, including empty (``B == 0``) and short
           (``B < width``) rows.
        2. Unrolled power-of-two halving tree in ``__local`` memory with
           uniform, unpredicated ``barrier(CLK_LOCAL_MEM_FENCE)`` fences
           verified by :mod:`loopty.cooperative`, followed by a ``tid == 0``
           writeback that preserves ``=``, ``+=``, and outer scalar ops.

        Parameters
        ----------
        loop:
            Handle of the reduction binder to reduce in parallel.
        width:
            Work-group reduction width: a power of two ``>= 1``, or ``None``
            to choose automatically from ``device`` (``1`` on CPU, ``32``/``64``
            on GPU capped by ``max_work_group_size``; defaults to ``64`` on
            OpenCL when ``device`` is ``None``). ``width == 1`` returns
            ``self`` unchanged (sequential reduction, zero barrier overhead).
        axis:
            Local work-item axis number ``l.<axis>`` (default ``0``).
        device:
            Optional ``pyopencl.Device``, ``CommandQueue``, ``Context``, or
            ``"auto"`` / ``"cpu"`` / ``"gpu"`` selector used when ``width`` is ``None``.
        """
        from loopty.backend import ParallelReduceRequest, lower_parallel_reduce

        axis_num = _axis(axis, "parallel_reduce", loop)
        prelim_text = f"parallel_reduce({loop!r})"
        resolved_width = _resolve_parallel_reduce_width(
            width, device, self._target, prelim_text
        )
        kwargs: dict[str, Any] = {"width": resolved_width}
        if axis_num:
            kwargs["axis"] = axis_num
        recipe = ("parallel_reduce", (loop,), kwargs)
        text = _call_text(recipe)

        iname = self._loop(loop, text)
        if iname not in self._reductions:
            raise ValueError(
                f"{text}: {self._shown(iname)} is not a reduction binder of "
                f"{self._handles.name}"
            )
        self._refuse_tagged(
            (iname,), text, "call parallel_reduce before tagging the binder"
        )
        key = self._reductions[iname]
        if key in self._nested_in:
            raise ValueError(
                f"{text}: {self._shown(iname)} belongs to a nested reduction; "
                "apply parallel_reduce to an outer reduction binder instead"
            )
        stmt_id, pos_str = key.rsplit(":", 1)
        pos = int(pos_str)
        stmt = next((s for s in self._term.stmts if s.id == stmt_id), None)
        if stmt is not None:
            nesting = _reduction_nesting(stmt.expr)
            if pos < len(nesting):
                red_op = nesting[pos][0].op
                if red_op != "sum":
                    raise ValueError(
                        f"{text}: parallel_reduce supports reduce_sum only, "
                        f"not reduce_{red_op}"
                    )

        if resolved_width == 1:
            return self

        accumulated, exactness = self._reduction_info[key]
        is_integer = key in self._term.integer_accumulations
        shown_arr = self._shown_array(accumulated)
        if not is_integer and exactness == "exact":
            message = (
                f"{text} illegal: it would partition the accumulation into "
                f"{shown_arr} across {resolved_width} work items and sum them "
                "in a reduction tree, which reassociates an exact reduction"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {shown_arr} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {accumulated} is exact",
                step=recipe,
                reason=message,
                about=accumulated,
            )
            raise IllegalCast(message, witness=None, fact=fact)

        draft = self._draft()
        if is_integer:
            exact_fact = self._fact(
                "exactness",
                f"the integer accumulation into {shown_arr} is partitioned "
                f"across {resolved_width} lanes (j = {resolved_width}*k + tid) "
                f"and summed in a halving tree by {text}, which is bitwise exact",
                status="decided",
                witness=None,
                detail=(
                    f"strided partition identity j = {resolved_width}*k + tid "
                    f"(0 <= tid < {resolved_width}) with power-of-two halving "
                    f"tree is exact for fixed-width integer addition into "
                    f"{accumulated}"
                ),
                step=recipe,
                about=accumulated,
            )
        else:
            draft.reassoc.add(accumulated)
            exact_fact = self._fact(
                "exactness",
                f"the accumulation into {shown_arr} is reassociated by {text}, "
                "so its result is compared at 'reassoc'",
                status="decided",
                witness=None,
                detail=(
                    f"strided partition identity j = {resolved_width}*k + tid "
                    f"(0 <= tid < {resolved_width}) with power-of-two halving "
                    f"tree; exactness of {accumulated} lowered to reassoc"
                ),
                step=recipe,
                about=accumulated,
            )

        existing_lane = draft.parallel_reduce_lanes.get((stmt_id, axis_num))
        reuse_tid: str | None = None
        if existing_lane is not None:
            existing_tid, existing_width = existing_lane
            if existing_width != resolved_width:
                raise ValueError(
                    f"{text}: statement already uses local axis l.{axis_num} "
                    f"for parallel_reduce with width={existing_width}, not "
                    f"{resolved_width}"
                )
            reuse_tid = existing_tid

        if draft.kernel is not None:
            try:
                result = lower_parallel_reduce(
                    ParallelReduceRequest(
                        kernel=draft.kernel,
                        iname=iname,
                        width=resolved_width,
                        axis=axis_num,
                        reuse_tid=reuse_tid,
                        row_length_inits=self._lowering.row_length_inits,
                        warp_shuffle=(self._target == "cuda" and axis_num == 0),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{text}: {exc}") from exc
            tid = result.tid_iname
            bk = result.counter_iname
            draft.kernel = result.kernel
            if result.partial_name:
                draft.parallel_reduce_temps.append(result.partial_name)
        else:
            tid = reuse_tid or f"{iname}_tid"
            bk = f"{iname}_k"

        draft.children[iname] = (bk, tid)
        draft.reductions.pop(iname)
        draft.reductions[bk] = key
        position = draft.sums[key].index(iname)
        draft.sums[key] = (
            *draft.sums[key][:position],
            bk,
            *draft.sums[key][position + 1 :],
        )
        if iname in draft.outside:
            draft.outside[bk] = draft.outside.pop(iname)
        if iname in draft.data_dependent:
            draft.data_dependent.discard(iname)
            draft.data_dependent.add(bk)
        draft.tags[tid] = f"l.{axis_num}"
        draft.parallel_reduce_axes.setdefault(stmt_id, set()).add(f"l.{axis_num}")
        draft.parallel_reduce_lanes[(stmt_id, axis_num)] = (tid, resolved_width)
        return self._commit(draft, text, recipe, leading=(exact_fact,), cast=False)

    def mma_tile(
        self,
        handle: Any,
        *,
        m: int = 16,
        n: int = 16,
        k: int = 16,
        dtype: str = "float16",
        trans_b: bool = False,
    ) -> Schedule:
        """Lower a checked matrix-multiply contraction onto CUDA Tensor Cores (WMMA).

        Verifies statically that:

        1. The schedule targets CUDA (``target="cuda"`` or ``"cuda:sm_XX"``)
           with an architecture supporting ``dtype`` (``sm_70+`` for
           ``float16``, ``sm_80+`` for ``bfloat16``).
        2. The accumulator output is ``float32`` and permits reassociation
           (exact float reductions are refused with :class:`IllegalCast`).
        3. The M, N, and K contraction extents are divisible by ``(m, n, k)``
           under the schedule's ISL assumptions (refused with
           :class:`IllegalCast` if not).

        Emits self-contained ``<mma.h>`` ``nvcuda::wmma::mma_sync`` device code
        with a ``DECIDED`` ``wmma-contract`` fact in :meth:`facts`.
        """
        from loopty.cuda.wmma import (
            WMMATileSpec,
            check_wmma_contract,
            wmma_function_name,
            wmma_helper_preamble,
        )
        from loopty.lower import cuda_arch_of
        from loopty.named import as_isl_set
        from loopty.storage import UnsupportedStoragePlan
        from loopty.term import Reduction

        recipe = (
            "mma_tile",
            (handle,),
            {"m": m, "n": n, "k": k, "dtype": dtype, "trans_b": trans_b},
        )
        text = _call_text(recipe)
        if self._target != "cuda":
            raise UnsupportedStoragePlan(
                f"{text}: Tensor-Core mma_tile requires target='cuda'"
            )
        arch = cuda_arch_of(self.__dict__.get("_raw_target", "cuda"))

        # Resolve target contraction statement and output array.
        if isinstance(handle, Statement):
            self._own(handle, text)
            stmt = self._term.stmt(handle.id)
        else:
            array = self._array(handle, text)
            cands = [
                s
                for s in self._term.stmts
                if s.assignee.array == array and s.id not in self._gone
            ]
            if len(cands) != 1:
                raise ValueError(
                    f"{text}: expected one statement writing {handle!r}, "
                    f"found {len(cands)}"
                )
            stmt = cands[0]

        # Locate top-level sum reduction inside stmt.expr.
        red_node: Reduction | None = None
        if isinstance(stmt.expr, Reduction) and stmt.expr.op == "sum":
            red_node = stmt.expr
        elif isinstance(stmt.expr, prim.Product):
            for ch in stmt.expr.children:
                if isinstance(ch, Reduction) and ch.op == "sum":
                    red_node = ch
                    break
        if red_node is None or len(red_node.inames) != 1:
            raise ValueError(
                f"{text}: {self._stmt_shown(stmt.id)} is not a 1-binder "
                "reduce_sum contraction"
            )
        if len(stmt.inames) < 2:
            raise ValueError(
                f"{text}: {self._stmt_shown(stmt.id)} needs at least 2 spatial "
                "loops (M, N) for a 2D WMMA tile"
            )

        out_array = stmt.assignee.array
        out_arr_type = self._term.array_types.get(out_array)
        acc_dtype = None
        if self._kernel is not None:
            e0 = self._kernel.default_entrypoint
            if out_array in e0.arg_dict:
                acc_dtype = e0.arg_dict[out_array].dtype.numpy_dtype
            elif out_array in e0.temporary_variables:
                acc_dtype = e0.temporary_variables[out_array].dtype.numpy_dtype
        if acc_dtype is None and out_arr_type is not None:
            acc_dtype = getattr(out_arr_type.dtype, "numpy_dtype", None)

        check_wmma_contract(
            m=m, n=n, k=k, dtype=dtype, arch=arch, acc_dtype=acc_dtype
        )

        # Exactness gate: Tensor-Core accumulation reassociates floating sums.
        red_key = f"{stmt.id}:0"
        if (
            red_key not in self._term.integer_accumulations
            and red_node.exactness == "exact"
        ):
            shown = self._shown_array(out_array)
            message = (
                f"{text} illegal: Tensor-Core WMMA into {shown} reassociates "
                "an exact floating-point reduction"
            )
            raise IllegalCast(
                message,
                witness=None,
                fact=self._fact(
                    "exactness",
                    f"the accumulation into {shown} may be reassociated by WMMA",
                    status="refuted",
                    witness=None,
                    detail=f"exactness of {out_array} is exact",
                    step=recipe,
                    reason=message,
                    about=out_array,
                ),
            )

        # Verify divisibility of M, N, K loop extents under current assumptions.
        m_iname, n_iname = stmt.inames[-2], stmt.inames[-1]
        k_iname = red_node.inames[0]
        check_assumptions = (
            as_isl_set(self._kernel.default_entrypoint.assumptions)
            if self._kernel is not None
            else isl.Set("{ : }")
        )
        m_ext_expr: Any = None
        n_ext_expr: Any = None
        k_ext_expr: Any = None
        for dim_label, dom_src, iname, tile_sz in (
            ("M", stmt.domain, m_iname, m),
            ("N", stmt.domain, n_iname, n),
            ("K", red_node.domain, k_iname, k),
        ):
            dset = as_isl_set(dom_src)
            pos = dset.find_dim_by_name(isl.dim_type.set, iname)
            if pos < 0:
                raise ValueError(f"{text}: cannot resolve {dim_label} loop {iname!r}")
            dset, assm = isl.align_two(dset, check_assumptions)
            dset = dset.intersect_params(assm).coalesce()
            # Check that every max+1 (extent) satisfies extent % tile_sz == 0
            # by checking the upper bound expression of iname in dset.
            hi_pw = dset.dim_max(pos)
            lo_pw = dset.dim_min(pos)
            size_pw = hi_pw.sub(lo_pw).add_constant_val(1)
            size_div = size_pw.mod_val(isl.Val.int_from_si(dset.get_ctx(), tile_sz))
            zero_ok = True
            def _check_zero(_s: Any, aff: Any) -> None:
                nonlocal zero_ok
                if not aff.is_cst() or int(aff.get_constant_val().to_python()) != 0:
                    zero_ok = False
            size_div.foreach_piece(_check_zero)
            if not zero_ok:
                message = (
                    f"{text} illegal: {dim_label} extent of {iname} is not proved "
                    f"divisible by {tile_sz}; add assume(... % {tile_sz} == 0)"
                )
                raise IllegalCast(
                    message,
                    witness=None,
                    fact=self._fact(
                        "wmma-contract",
                        f"{dim_label} extent of {self._shown_array(out_array)} "
                        f"is divisible by {tile_sz}",
                        status="refuted",
                        witness=None,
                        detail=f"extent of {iname} mod {tile_sz} != 0",
                        step=recipe,
                        reason=message,
                        about=out_array,
                    ),
                )
            # Extract simple size expression (variable or int) for codegen.
            ext_val: Any = None
            if size_pw.n_piece() == 1:
                from loopy.symbolic import pw_aff_to_expr

                ext_val = pw_aff_to_expr(size_pw)
            if dim_label == "M":
                m_ext_expr = ext_val
            elif dim_label == "N":
                n_ext_expr = ext_val
            else:
                k_ext_expr = ext_val

        # Attach WMMA preamble and lower standalone 2D GEMM directly to WMMA CInsn.
        draft = self._draft()
        draft.reassoc.add(out_array)
        spec = WMMATileSpec(
            stmt_id=stmt.id,
            array=out_array,
            m=m,
            n=n,
            k=k,
            dtype=dtype,
            arch=arch,
            trans_b=trans_b,
        )
        preamble = wmma_helper_preamble(dtype, trans_b=trans_b)
        if draft.kernel is not None:
            entry = draft.kernel.default_entrypoint
            existing_pre = list(entry.preambles)
            if not any(tag == preamble[0] for tag, _ in existing_pre):
                existing_pre.append(preamble)
            # If this is a clean standalone 2D contraction C[i, j] = sum_r A * B,
            # replace its scalar loop with a direct warp-level WMMA call!
            lowered_direct = False
            if (
                len(self._term.stmts) == 1
                and len(stmt.inames) == 2
                and isinstance(red_node.body, prim.Product)
                and len(red_node.body.children) == 2
                and m_ext_expr is not None
                and n_ext_expr is not None
                and k_ext_expr is not None
            ):
                lhs_a, lhs_b = red_node.body.children
                if (
                    isinstance(lhs_a, prim.Subscript)
                    and isinstance(lhs_b, prim.Subscript)
                    and isinstance(lhs_a.aggregate, prim.Variable)
                    and isinstance(lhs_b.aggregate, prim.Variable)
                ):
                    a_name = lhs_a.aggregate.name
                    b_name = lhs_b.aggregate.name
                    if a_name in entry.arg_dict and b_name in entry.arg_dict:
                        a_dt = entry.arg_dict[a_name].dtype.numpy_dtype
                        b_dt = entry.arg_dict[b_name].dtype.numpy_dtype
                        fn_name = wmma_function_name(dtype, trans_b=trans_b)
                        needs_cast = (
                            a_dt == np.float32 or b_dt == np.float32
                        )
                        m_str = str(m_ext_expr)
                        n_str = str(n_ext_expr)
                        k_str = str(k_ext_expr)
                        b_ptr = (
                            f"{b_name} + (wmma_bn * {n}) * {k_str} + (wmma_bk * {k})"
                            if trans_b
                            else (
                                f"{b_name} + (wmma_bk * {k}) * {n_str} "
                                f"+ (wmma_bn * {n})"
                            )
                        )
                        ldb = k_str if trans_b else n_str
                        c_ptr = (
                            f"{out_array} + (wmma_bm * {m}) * {n_str} "
                            f"+ (wmma_bn * {n})"
                        )
                        a_ptr = (
                            f"{a_name} + (wmma_bm * {m}) * {k_str} "
                            f"+ (wmma_bk * {k})"
                        )
                        new_temps = dict(entry.temporary_variables)
                        read_vars = frozenset({a_name, b_name, out_array})
                        if needs_cast:
                            elem_np = (
                                np.float16 if dtype == "float16" else a_dt
                            )
                            new_temps["_wmma_a"] = lp.TemporaryVariable(
                                "_wmma_a",
                                dtype=elem_np,
                                shape=(256,),
                                address_space=lp.AddressSpace.LOCAL,
                            )
                            new_temps["_wmma_b"] = lp.TemporaryVariable(
                                "_wmma_b",
                                dtype=elem_np,
                                shape=(256,),
                                address_space=lp.AddressSpace.LOCAL,
                            )
                            c_code = (
                                f"{fn_name}_f32cast("
                                f"{c_ptr}, {n_str}, {a_ptr}, {k_str}, {b_ptr}, {ldb}, "
                                "_wmma_a, _wmma_b, wmma_lane, wmma_bk > 0);"
                            )
                            read_vars = read_vars | frozenset({"_wmma_a", "_wmma_b"})
                        else:
                            c_code = (
                                f"{fn_name}("
                                f"{c_ptr}, {n_str}, {a_ptr}, {k_str}, "
                                f"{b_ptr}, {ldb}, wmma_bk > 0);"
                            )
                        params_decl = ", ".join(
                            sorted(
                                {
                                    v.name
                                    for expr_p in (m_ext_expr, n_ext_expr, k_ext_expr)
                                    for v in [expr_p]
                                    if isinstance(v, prim.Variable)
                                }
                            )
                        )
                        p_prefix = f"[{params_decl}] -> " if params_decl else ""
                        dom_outer = isl.BasicSet(
                            f"{p_prefix}{{ [wmma_bm, wmma_bn, wmma_lane] : "
                            f"0 <= wmma_bm and {m}*wmma_bm < {m_str} and "
                            f"0 <= wmma_bn and {n}*wmma_bn < {n_str} and "
                            "0 <= wmma_lane < 32 }"
                        )
                        dom_k = isl.BasicSet(
                            f"{p_prefix}{{ [wmma_bk] : "
                            f"0 <= wmma_bk and {k}*wmma_bk < {k_str} }}"
                        )
                        wmma_insn = lp.CInstruction(
                            iname_exprs=(
                                ("wmma_bm", prim.Variable("wmma_bm")),
                                ("wmma_bn", prim.Variable("wmma_bn")),
                                ("wmma_lane", prim.Variable("wmma_lane")),
                                ("wmma_bk", prim.Variable("wmma_bk")),
                            ),
                            code=c_code,
                            read_variables=read_vars,
                            assignees=(prim.Variable(out_array),),
                            id=f"{stmt.id}_wmma",
                            within_inames=frozenset(
                                {"wmma_bm", "wmma_bn", "wmma_lane", "wmma_bk"}
                            ),
                            within_inames_is_final=True,
                            depends_on=frozenset(),
                            depends_on_is_final=True,
                        )
                        new_entry = with_domains(
                            entry,
                            [dom_outer, dom_k],
                            instructions=[wmma_insn],
                            temporary_variables=new_temps,
                            preambles=tuple(existing_pre),
                            loop_priority=frozenset(),
                            silenced_warnings=entry.silenced_warnings
                            | frozenset({f"write_race({wmma_insn.id})"}),
                        )
                        draft.kernel = lp.tag_inames(
                            draft.kernel.with_kernel(new_entry),
                            {
                                "wmma_bm": "g.1",
                                "wmma_bn": "g.0",
                                "wmma_lane": "l.0",
                            },
                        )
                        lowered_direct = True
            if not lowered_direct:
                draft.kernel = draft.kernel.with_kernel(
                    entry.copy(preambles=tuple(existing_pre))
                )

        wmma_fact = self._fact(
            "wmma-contract",
            f"{self._shown_array(out_array)} satisfies CUDA WMMA "
            f"{m}x{n}x{k} ({dtype}->float32 on {arch})",
            status="decided",
            witness=None,
            detail=(
                f"M%{m}==0, N%{n}==0, K%{k}==0 verified on {arch} "
                f"(trans_b={trans_b})"
            ),
            step=recipe,
            oracle="isl",
            rests_on=self._assumption_ids,
            about=out_array,
        )
        other = self._clone()
        other._kernel = draft.kernel
        other._code = draft.kernel
        other._reassoc = frozenset(draft.reassoc)
        other._wmma_specs = (*self.__dict__.get("_wmma_specs", ()), spec)
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        exact_fact = self._fact(
            "exactness",
            f"the accumulation into {self._shown_array(out_array)} is "
            f"reassociated by {text}, so its result is compared at 'reassoc'",
            status="decided",
            witness=None,
            detail=f"exactness of {out_array} lowered to reassoc for WMMA",
            step=recipe,
            about=out_array,
        )
        other._facts = (*self._facts, wmma_fact, exact_fact)
        return other

    @property
    def cached(self) -> bool:
        """Whether the schedule's start was read back from the build cache.

        The lowering of the term, its dependences and their cross-check with
        :mod:`loopty.flow`, which a process that built a schedule of the same
        term, target and layouts wrote to the cache (:mod:`loopty.build_cache`):
        checked then, and read back now. The trace and every step are made
        and checked again; ``False`` where they were all computed here.
        """
        return self.__dict__.get("_cached", False)

    @property
    def strides(self) -> dict[str, str]:
        """The loops :attr:`kernel` steps through, and how.

        Each loop of :attr:`order` whose values are a lattice given the loops
        outside it, with the expression of the counter it is written as:
        ``{"b": "2*b_step - a"}`` after the diamond ``(t, i) -> (t + i, t -
        i)``, whose image is the points where ``a + b`` is even. The kernel
        loops over ``b_step`` and meets only those points, where loopy alone
        would loop over ``b`` and test the parity at each. Empty when there is
        no such loop; see :func:`_stepped`.
        """
        return dict(self._strides)

    @property
    def lowering(self) -> Lowering:
        """The lowering the schedule started from."""
        return self._lowering

    @property
    def history(self) -> tuple[str, ...]:
        """The transformations applied, as they would be written in Python."""
        return self._history

    @property
    def order(self) -> tuple[str, ...]:
        """The loop nest, outermost first, as the kernel names its loops."""
        return tuple(self._order)

    @property
    def nest(self) -> tuple[str, ...]:
        """The loop nest, outermost first, each loop by its handle's path.

        :attr:`order` as everything printed names the loops
        (:mod:`loopty.handles`): ``l2p.unpack.box`` for a loop the source
        wrote, ``l2p.R.zeros[0]`` for a loop the program zeroes an array it
        makes in.
        """
        return tuple(self._shown(name) for name in self._order)

    @property
    def tags(self) -> dict[str, str]:
        """The tags applied so far, by the kernel's names for the loops.

        loopy's view, as :attr:`order` is: the loops the program zeroes its
        arrays in, which take the tag of the loop that stores them, are
        among them (``i_2`` in ``examples/l2p.py``'s ``on_a_gpu``). The
        steps that put them, by handle, are :attr:`history`.
        """
        return dict(self._tags)

    @property
    def reassociated(self) -> frozenset[str]:
        """Arrays whose accumulation has been marked reassociated."""
        return self._reassoc

    @property
    def buildable(self) -> tuple[bool, str]:
        """Can this target generate code for this schedule, and if not, why not?

        A pair, ``(ok, reason)``, with ``reason`` empty when it is buildable.
        The question is asked of every accepted step; see
        :func:`_unbuildable_reason` for the limits it knows about.
        """
        return (self._unbuildable is None, self._unbuildable or "")

    @property
    def unbuildable_step(self) -> str | None:
        """The exact step in :attr:`history` that flipped ``buildable`` to ``False``."""
        return self._unbuildable_step

    def require_buildable(self) -> None:
        """Raise :class:`UnbuildableSchedule` unless code can be generated.

        Called by everything that is about to ask loopy for code, so that the
        refusal names the schedule, the exact step that made it unbuildable,
        the target limit, and a suggested fix rather than arriving as a
        ``LoopyError`` from inside code generation.
        """
        if self._unbuildable is None:
            return
        step = self._unbuildable_step
        lines = [
            f"Error: {self!r} cannot be built for the {self._target} target: "
            f"{self._unbuildable}",
        ]
        if step:
            lines.append(f"Where: {step}")
        lines.append(
            f"Fix: {_unbuildable_fix_hint(self._unbuildable, self._target, step)}"
        )
        raise UnbuildableSchedule(
            "\n".join(lines),
            reason=self._unbuildable,
            fact=next(
                (fact for fact in self._facts if fact.kind == "buildable"), None
            ),
            step=step,
        )

    def retarget(self, target: str) -> Schedule:
        """The same transformations, checked again against another target.

        A schedule is written against a target: the lowering it starts from has
        that target's dtypes and its code generator, and the question of what
        can be built is a question about that target. So retargeting is not a
        relabelling; it lowers the term again and replays every step, which
        re-checks every cast and re-asks the buildability question. The casts
        will answer the same way, because they are about meaning; the third
        question need not.

        This is what ``loopty run --target opencl`` uses on a file whose
        schedules are written for ``"c"``, rather than running them on C and
        reporting a device run that never happened.
        """
        if target == self._target:
            return self
        if self._workgroup_plan is not None:
            plan = self._workgroup_plan
            base_ret = plan.base.retarget(target)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base_ret.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
            if self._examples is not None:
                out = out.example(**self._examples)
            return out
        out = Schedule(self._source, target=target, sizes=dict(self._sizes))
        out._made_at = self._made_at
        out = _replaying(out, self._steps, self._steps_at)
        if self._examples is not None:
            out = out.example(**self._examples)
        return out

    def example(self, **arrays: Any) -> Schedule:
        """Record example inputs for ``loopty run``; returns a new schedule.

        They are the first inputs a refusal reads a pair off, too (see
        :meth:`_example_logs`), so the new schedule logs them afresh.
        """
        other = self._clone()
        other._examples = dict(arrays)
        other._logged = {}
        # Example inputs change diagnostics and sampling, not the symbolic
        # kernel or its transformation evidence. Retargeting also uses this.
        other._storage_binding = self._storage_binding
        other._workgroup_plan = self._workgroup_plan
        return other

    @property
    def examples(self) -> dict[str, Any] | None:
        """The example inputs recorded with :meth:`example`, if any."""
        return None if self._examples is None else dict(self._examples)

    @property
    def key(self) -> str:
        """The schedule, as the ids of its facts name it.

        The kernel's name, the target in brackets, and every step as it was
        called, with every argument it was given::

            spmv[c].split(spmv.j, 2).realize(spmv.y, tree=True)

        The steps are the recipes :meth:`retarget` replays, so two schedules
        with one key are one schedule; a handle is written as its path, as
        the step was written. :attr:`history` and the repr are for reading,
        and write a window :meth:`contract` found out in full. The facts are
        not named by this key, which names the kernel by its name, and two
        kernels can share a name; see :meth:`fact_id`.
        """
        return _key(self._term.name, self._target, self._steps)

    def fact_id(self, kind: str, detail: str = "") -> str:
        """The id of a fact of ``kind`` about this schedule.

        :func:`lanky.ledger.fact_id` over the kernel's definition, the module
        its file's path gives it, its qualified name and its line, with the
        target and the steps as :attr:`key` writes them, and ``detail``
        after them::

            agreement:spmv.spmv@102:[c].split(spmv.j, 2)

        That is the id of the agreement a run of the schedule records
        (:func:`loopty.executor.agreement`). A cast fact's is ``cast:`` and
        the steps up to the one it is about, without the target, then its
        kind: ``cast:spmv.spmv@102:split(spmv.j, 2):bijective``, the same for
        the schedule on every target; a ``buildable`` fact's names the
        target. Keyed by the definition, as every fact of the kernel itself
        is, so that two
        kernels of one name scheduled in one file, one defined there and one
        imported, keep their facts apart (#75); a term scheduled with no
        kernel behind it is named by its name.
        """
        return self._fact_id(kind, self._steps, detail)

    def _fact_id(
        self,
        kind: str,
        steps: Sequence[tuple[str, tuple, dict]],
        detail: str = "",
        *,
        target: bool = True,
    ) -> str:
        """:meth:`fact_id`, over the steps given rather than the schedule's.

        ``target=False`` leaves the target out, for a claim about meaning,
        which is the same on every target (see "Fact ids" in the module
        docstring).
        """
        text = _steps_text(self._target if target else None, steps)
        return fact_id(
            kind, **self._definition, detail=f"{text}:{detail}" if detail else text
        )

    def __repr__(self) -> str:
        steps = "".join(f".{step}" for step in self._history)
        # the kernel it was made from, even where a rewrite into a program
        # named the arrays from the program (``_names_from``)
        name = getattr(self._source, "__name__", None) or self._handles.name
        return f"Schedule({name}, target={self._target!r}){steps}"

    # }}}

    # {{{ handles

    @property
    def loops(self) -> Any:
        """The loops a map of :meth:`affine` named, by name: ``diamond.loops.a``.

        A loop a step made of a loop of the source is that loop's handle's
        child (``h.outer`` after a split) or the handle itself (after a
        fusion); a loop a map named that no loop had been named is the
        schedule's own, and this is where its handle is.
        """
        return _MadeLoops(self)

    def _loop_names(self, handle: Any, text: str, what: str = "loop") -> tuple:
        """The loops of the kernel a loop handle names now, by the steps so far.

        Refused with a ``TypeError`` for what is no loop handle, a string
        among them, naming the handle to write (:meth:`_wanted`); with a
        ``ValueError`` for a handle of another kernel, a name that names
        several (``p.scale.k`` where ``scale`` is called twice), and a
        loop a step replaced or took out, naming the step.
        """
        if isinstance(handle, _Several):
            raise ValueError(f"{text}: {handle.message}")
        if not isinstance(handle, Loop):
            raise TypeError(self._wanted(handle, text, "loop", what))
        self._own(handle, text)
        key = (handle.binder, handle.made, handle.part)
        found = self._loops.get(key)
        if found is None and handle.sums and not handle.part:
            found = self._array_sums(handle.binder) or None
        if isinstance(found, tuple):
            return found
        if isinstance(found, _Gone):
            raise ValueError(f"{text}: {self._gone_text(handle, found)}")
        # a child of a loop no split made, or of one a step replaced
        for depth in range(len(handle.part) - 1, -1, -1):
            parent = (handle.binder, handle.made, handle.part[:depth])
            above = self._loops.get(parent)
            shown = Loop(self._handles, handle.binder, handle.part[:depth], handle.made)
            if isinstance(above, _Gone):
                raise ValueError(f"{text}: {self._gone_text(shown, above)}")
            if isinstance(above, tuple):
                raise ValueError(
                    f"{text}: {handle!r} is a loop a split of {shown!r} makes, and "
                    f"{shown!r} is not split; split it first, split({shown!r}, ...)"
                )
        if handle.made is not None:
            index = self._handles
            raise ValueError(
                f"{text}: {index.name} has no loop {handle.made}, "
                f"{index.contents(())}, and no map of affine(...) in {self!r} "
                "named one"
            )
        raise ValueError(
            f"{text}: {handle!r} runs no statement of {self._handles.name}, so "
            "it is no loop of its kernel"
        )

    def _loop(self, handle: Any, text: str, what: str = "loop") -> str:
        """The one loop of the kernel a loop handle names now; see :meth:`_loop_names`.

        A sum's binder bound in two statements is a loop of each, and a step
        that takes one loop is refused it, naming them.
        """
        names = self._loop_names(handle, text, what)
        if len(names) > 1:
            raise ValueError(
                f"{text}: {handle!r} binds a sum that {len(names)} statements "
                "compute, each in a loop of its own, and the step takes one loop"
            )
        return names[0]

    def _array(self, handle: Any, text: str) -> str:
        """The term's array an array handle names: a string is refused naming it.

        An array a math step keeps is one too, ``factored.r_pass``
        (:meth:`rewrite`).
        """
        if isinstance(handle, _Several):
            raise ValueError(f"{text}: {handle.message}")
        if isinstance(handle, Kept):
            self._own(handle, text)
            return handle.name
        if not isinstance(handle, Array):
            raise TypeError(self._wanted(handle, text, "array", "array"))
        self._own(handle, text)
        return handle.name

    def _own(self, handle: Handle, text: str) -> None:
        """Refuse a handle of another kernel, naming this schedule's own."""
        root = handle.root
        if root is self._source or _term_of(root) is self._term:
            return
        # Accept handles from the unspecialized origin kernel/program, or from
        # an enclosing LaunchPlan's source program.
        source_origin = getattr(self._source, "_origin", None)
        root_origin = getattr(root, "_origin", None)
        if (
            (source_origin is not None and root is source_origin)
            or (root_origin is not None and root_origin is self._source)
            or (
                source_origin is not None
                and root_origin is not None
                and source_origin is root_origin
            )
        ):
            return
        parent = getattr(self, "_parent_source", None)
        if parent is not None:
            parent_origin = getattr(parent, "_origin", None)
            if (
                root is parent
                or (parent_origin is not None and root is parent_origin)
                or (root_origin is not None and root_origin is parent)
                or (
                    parent_origin is not None
                    and root_origin is not None
                    and parent_origin is root_origin
                )
            ):
                return
        mine = self._handles.name
        suggestion = ""
        if isinstance(handle, Loop) and handle.binder is not None:
            same = [
                Loop(self._handles, binder).path
                for binder in self._handles.binders
                if binder.binder == handle.binder.binder
            ]
            if same:
                suggestion = f"; write {_joined(same, 'or')}"
        elif isinstance(handle, Array):
            same = [
                self._handles.array_path((), name)
                for name in self._handles.root_arrays
                if name == handle.name
            ]
            if same:
                suggestion = f"; write {same[0]}"
        theirs = getattr(root, "__name__", None) or _term_of(root).name
        if theirs == mine:
            # two kernels of one name: a file loaded twice, or a factory's
            theirs = f"another {theirs}{_defined_at(root)}"
            mine = f"the {mine}{_defined_at(self._source)}"
        raise ValueError(
            f"{text}: {handle!r} names something of {theirs}, and this "
            f"schedule is of {mine}: a handle is a path from what is scheduled"
            f"{suggestion}"
        )

    def _wanted(self, value: Any, text: str, kind: str, what: str) -> str:
        """Why ``value`` is refused where a handle of ``kind`` is taken, with one.

        The handle suggested is computed from what the schedule has: for a
        string, the loops or arrays the string names in the source; for a
        handle of another kind, one of the right kind.
        """
        method = text.split("(", 1)[0]
        if isinstance(value, str):
            found = self._named_like(value, kind)
            example = _joined(found, "or") if found else self._an_example(kind, method)
            given = f"the string {value!r}"
        else:
            found = []
            example = self._an_example(kind, method)
            given = (
                f"the {type(value).__name__.lower()} {value!r}"
                if isinstance(value, Handle)
                else f"{type(value).__name__} {value!r}"
            )
        if not example:
            return f"{method}() takes {_article(what)} {what} handle, not {given}"
        return (
            f"{method}() takes {_article(what)} {what} handle such as {example}, "
            f"not {given}"
        )

    def _named_like(self, name: str, kind: str) -> list[str]:
        """The handles of this schedule a string names: the loops or arrays called so.

        A loop by its binder or by the name the kernel has for it now, and an
        array by its name, each printed as its handle is.
        """
        if kind == "array":
            # the term's own array by that name, or else each call's
            index = self._handles
            if name in index.root_arrays:
                return [index.array_path((), name)]
            out = [
                index.array_path(labels, param)
                for labels, site in index.sites.items()
                for param, _array in site.arrays
                if param == name
            ]
            return list(dict.fromkeys(out))
        out: dict[tuple[str, ...], str] = {}
        for key, names in self._loops.items():
            if not isinstance(names, tuple):
                continue
            binder, made, part = key
            spelled = made if binder is None else binder.binder
            if (
                name in names
                or (not part and spelled == name)
                or (part and name == f"{spelled}_{'_'.join(part)}")
            ):
                # one loop, after a fusion, is named once, as it is printed
                out.setdefault(names, self._shown(names[0]))
        return list(dict.fromkeys(out.values()))

    def _an_example(self, kind: str, method: str = "") -> str:
        """A handle of ``kind`` this schedule has, to name in a refusal.

        For ``contract`` and ``substitute``, which store an array a program
        makes, one the program makes, where it has one.
        """
        if kind == "array":
            index = self._handles
            names = list(index.root_arrays)
            if method in ("contract", "substitute"):
                made = {name for name, _typ in self._term.temporaries}
                names.sort(key=lambda name: name not in made)
            for name in names:
                return index.array_path((), name)
            return ""
        for key, names in self._loops.items():
            if isinstance(names, tuple):
                return Loop(self._handles, key[0], key[2], key[1]).path
        return ""

    def _gone_text(self, handle: Loop, gone: _Gone) -> str:
        """``split(h, 16) replaced l2p.reconstruct.a by ...``: why a loop is gone."""
        if gone.made:
            made = _joined([repr(child) for child in gone.made])
            return f"{gone.step} replaced {handle!r} by {made}"
        return f"{handle!r} is no loop after {gone.step}: {gone.why}"

    def _shown(self, name: str, loops: Mapping[tuple, Any] | None = None) -> str:
        """A loop of the kernel by its path, as everything printed names it.

        The first handle that reaches it, the producer's after a fusion, or a
        loop's own name where the handle's binder named it; a loop the
        program made to zero an array it makes, which no source wrote, by
        the array, ``l2p.R.zeros``. ``loops`` are the loops after a step,
        the schedule's own by default.
        """
        loops = self._loops if loops is None else loops
        best = None
        for key, names in loops.items():
            if not isinstance(names, tuple) or name not in names:
                continue
            binder, made, part = key
            own = (made if binder is None else binder.name) == name and not part
            if best is None or (own and not best[0]):
                best = (own, key)
        if best is not None:
            binder, made, part = best[1]
            return Loop(self._handles, binder, part, made).path
        for stmt in self._term.stmts:
            if stmt.id.endswith(".zeros") and name in stmt.inames:
                array = stmt.assignee.array
                path = f"{self._handles.array_path((), array)}.zeros"
                if len(stmt.inames) > 1:
                    path += f"[{stmt.inames.index(name)}]"
                return path
        for prefix in ("_outer", "_inner"):
            if name.endswith(prefix):
                return f"{self._shown(name[: -len(prefix)], loops)}.{prefix[1:]}"
        return name

    def _statement_names(self) -> Named:
        """The term's statements as a message names them, by the schedule's paths."""
        return statement_names(self._term, self._handles)

    def _stmt_shown(self, stmt_id: str) -> str:
        """A statement as the source writes it, with its line, or its id.

        A statement loopty adds by what it is (:class:`loopty.source.Named`).
        """
        return self._statement_names()(stmt_id)

    def _mapped_shown(self, stmt_id: str) -> str:
        """A statement a map names by its id, with its text: ``S0 (u[t + 1, i] =
        ..., stencil_skew.py:62)``, which tells the reader which one it is."""
        shown = self._stmt_shown(stmt_id)
        if shown == stmt_id or not shown.endswith(")"):
            return stmt_id
        text, _, where = shown[:-1].rpartition(" (")
        return f"{stmt_id} ({text}, {where})"

    def _stmts_shown(self, stmt_ids: Iterable[str], word: str = "or") -> str:
        """Statements as a reader knows them: by their call, or as written.

        A statement of a program's call is named by the call's path,
        ``l2p.reconstruct``, once for all of the call's; a statement of the
        kernel's own body as the source writes it, with its line.
        """
        calls: dict[str, tuple[str, ...]] = {}
        for scope in self._term.scopes:
            for stmt_id in scope.statements:
                calls[stmt_id] = (scope.call,)
        for call in self._term.calls:
            for stmt_id in call.statements:
                calls.setdefault(stmt_id, (*call.within, call.label))
        out: list[str] = []
        for stmt_id in stmt_ids:
            if stmt_id in calls:
                out.append(self._handles.scope_path(calls[stmt_id]))
            else:
                out.append(self._stmt_shown(stmt_id))
        return _joined(list(dict.fromkeys(out)), word)

    def _shown_array(self, name: str) -> str:
        """An array of the term by its path: ``l2p.R``.

        The flag a program's checked point sets is no array of the source:
        it is the check's flag.
        """
        kept = self._kept_path(name)
        if kept:
            return kept
        if name in self._handles.root_arrays:
            return self._handles.array_path((), name)
        if any(flag == name for flag, _message in self._term.checks):
            return "the check's flag"
        return name

    def _moved_loops(self, draft: _Draft, text: str) -> dict[tuple, Any]:
        """The loops each loop of the source is after a step, from the draft.

        A loop the step renamed is the new name (the consumer's loops after
        a fusion are the producer's), a loop it replaced by two is gone,
        naming the two, which are its handle's children, and a loop that no
        statement runs in any more, as after a substitution, is gone. A loop
        a map named that no loop had been is the schedule's own
        (:attr:`loops`).
        """
        live = set(draft.order) | set(draft.reductions)
        out: dict[tuple, Any] = {}
        for key, names in self._loops.items():
            if not isinstance(names, tuple):
                out[key] = names
                continue
            binder, made, part = key
            handle = Loop(self._handles, binder, part, made)
            moved = tuple(dict.fromkeys(draft.renamed.get(n, n) for n in names))
            split = [name for name in moved if name in draft.children]
            if split:
                out[key] = _Gone(text, (handle.outer, handle.inner))
                for side, position in (("outer", 0), ("inner", 1)):
                    out[(binder, made, (*part, side))] = tuple(
                        draft.children[name][position] for name in split
                    )
                continue
            kept = tuple(name for name in moved if name in live)
            if kept:
                out[key] = kept
            elif any(name in draft.renamed or name not in live for name in moved):
                replaced = [
                    Loop(self._handles, None, (), name)
                    for name in draft.made
                ]
                out[key] = (
                    _Gone(text, tuple(replaced))
                    if replaced and text.startswith("affine(")
                    else _Gone(text, why="no statement that still runs runs in it")
                )
        for name in draft.made:
            out.setdefault((None, name, ()), (name,))
        return out

    # }}}

    # {{{ transformations

    def tag(self, loop: Any = None, tag: str | None = None, **names: Any) -> Schedule:
        """Put a loop on a target coordinate, loopy's tag: ``tag(spmv.r, "g.0")``.

        ``loop`` is a loop handle (:mod:`loopty.handles`) and ``tag`` the
        coordinate in loopy's words: ``"g.0"`` a work group axis, ``"l.0"``
        a work item axis, ``"ilp"``, ``"vec"``, ``"unr"``. Several loops are
        tagged in one step as loopy's ``tag_inames`` takes them, a dict:
        ``tag({h.outer: "g.0", h.inner: "l.0"})``. :meth:`on_groups` and
        :meth:`on_items` are the same step, for the two hardware axes.

        On C, ``tag(h.inner, "omp_simd")`` requests OpenMP SIMD on the
        inner loop of a fixed-width split. Each active block must contain
        every lane. Use :meth:`simd` when partial blocks are allowed.

        A tag is a coordinate in the target's execution type, and the parallel
        ones are the interesting case: they remove the loop from the order, so
        tagging a loop that carries a dependence is rejected here rather than
        producing a race at run time. A hardware axis (``g.*``, ``l.*``) is
        the launch grid besides. Apart from a two-phase local scratchpad
        exchange with checked fences, a dependence across items is rejected,
        whichever loop carries it: ``i`` on ``g.0`` in a stencil whose step
        ``t + 1`` reads the neighbours of step ``t``, and every dependence to
        or from a statement with no loop on the axis, which runs on every
        work item of it (see "Work items" in the module docstring).

        The zeros of an array a program makes go where the array is stored:
        ``fused.tag(l2p.unpack.box, "g.0")`` zeroes each box's cells of ``C``
        on the work item that stores them, since every statement that stores
        ``C`` stores it along that loop (:func:`_zeros_tags`). So a device
        schedule of a program names only the loops its file wrote, and its
        steps and facts say ``tag(l2p.unpack.box, 'g.0')``, as written.

        A loop handle a step replaced, and a tag loopy cannot read, are
        refused with a ``ValueError`` before anything else, as :meth:`split`
        refuses one; a string where a handle is taken is a ``TypeError``
        naming the handle. loopy's own ``tag_inames`` refuses an unknown tag
        too, but it is not asked once a step has left the schedule with no
        kernel (see :attr:`kernel`), and the steps after that one are still
        checked, so that their facts say what the schedule is.

        A tag goes on after the steps that replace its loop: :meth:`split`,
        :meth:`tile` and :meth:`affine` refuse a loop that carries one, and
        the loops they make are tagged for themselves.

        loopty 0.3's keywords, ``tag(i="g.0")``, and loopy's own string,
        ``tag("i:g.0")``, are a ``TypeError`` that writes the step with the
        loop's handle, ``tag(l2p.unpack.box, 'g.0')``.
        """
        if names or (isinstance(loop, str) and tag is None and ":" in loop):
            raise TypeError(self._tag_spelled(loop, names))
        return self._tag(loop, tag)

    def _tag_spelled(self, loop: Any, names: Mapping[str, Any]) -> str:
        """Why ``tag(i="g.0")`` or ``tag("i:g.0")`` is refused, with the step to write.

        Each name is a loop's as the kernel or 0.3 named it, which the loops
        of this schedule called so are written for, by their handles
        (:meth:`_named_like`); a name none is called is given an example.
        """
        if names:
            pairs = list(names.items())
            given = "the keyword" + ("s " if len(pairs) > 1 else " ") + ", ".join(
                f"{name}={value!r}" for name, value in pairs
            )
        else:
            name, _colon, value = loop.partition(":")
            pairs = [(name.strip(), value.strip())]
            given = f"the string {loop!r}"
        found = [self._named_like(name, "loop") for name, _value in pairs]
        example = self._an_example("loop") or "k.i"
        if len(pairs) == 1:
            ((_name, value),) = pairs
            written = _joined(
                [f"tag({path}, {value!r})" for path in found[0] or [example]], "or"
            )
        else:
            written = (
                "tag({"
                + ", ".join(
                    f"{(paths or [example])[0]}: {value!r}"
                    for paths, (_name, value) in zip(found, pairs, strict=True)
                )
                + "})"
            )
        if all(found):
            return (
                f"tag() takes a loop handle and its tag, not {given}: write {written}"
            )
        return (
            f"tag() takes a loop handle and its tag, such as {written}, not {given}"
        )

    def _tag(
        self,
        loop: Any,
        tag: str | None,
        text: str | None = None,
        recipe: tuple[str, tuple, dict] | None = None,
    ) -> Schedule:
        """:meth:`tag`, written as ``text`` and ``recipe`` where they are given.

        :meth:`on_groups` and :meth:`on_items` are this step written in
        words, and their facts and history say it as they were written.
        """

        if isinstance(loop, Mapping):
            if tag is not None:
                raise TypeError(
                    "tag() takes a loop and its tag, or a dict of loops and tags, "
                    "not both"
                )
            pairs = list(loop.items())
            recipe = recipe or ("tag", (dict(loop),), {})
            text = text or "tag({" + ", ".join(f"{h!r}: {t!r}" for h, t in pairs) + "})"
        else:
            if tag is None:
                if isinstance(loop, str):
                    raise TypeError(self._wanted(loop, "tag()", "loop", "loop"))
                raise TypeError(
                    f"tag({loop!r}) names no tag; tag(loop, 'g.0') puts a loop on "
                    "a work group axis, as loopy's tags read"
                )
            pairs = [(loop, tag)]
            recipe = recipe or ("tag", (loop, tag), {})
            text = text or f"tag({loop!r}, {tag!r})"
        if not pairs:
            raise ValueError("tag({}) names no loop to tag")
        draft = self._draft()
        inames: dict[str, str] = {}
        given: dict[str, Any] = {}
        for handle, value in pairs:
            if not isinstance(value, str):
                raise TypeError(
                    f"{text}: a tag is loopy's text, such as 'g.0', not {value!r}"
                )
            for name in self._loop_names(handle, text):
                if name in inames and inames[name] != value:
                    # two handles of one loop, as after a fusion, given two tags
                    raise ValueError(
                        f"{text}: {given[name]!r} and {handle!r} are one loop, "
                        f"{self._shown(name)}, which takes one tag, not "
                        f"{inames[name]!r} and {value!r}"
                    )
                inames[name] = value
                given.setdefault(name, handle)
        for name, value in inames.items():
            try:
                _loopy_tag(value)
            except ValueError as exc:
                if value in _C_SIMD_TAGS:
                    raise ValueError(
                        f"{text}: the installed loopy backend does not implement "
                        f"the C SIMD tag {value!r}"
                    ) from exc
                raise ValueError(
                    f"{text}: loopy cannot read the tag {value!r} of "
                    f"{self._shown(name)}: {exc}"
                ) from exc
        for name, value in inames.items():
            previous = draft.tags.get(name)
            if (previous is not None and previous != value
                    and (previous in _HOST_TAGS or value in _HOST_TAGS)):
                raise ValueError(
                    f"{text}: {self._shown(name)} already has tag {previous!r}; "
                    "apply one host tag to an untagged loop"
                )
            if value in _HOST_TAGS and draft.target not in _C_TARGETS:
                raise ValueError(
                    f"{text}: the host's threads and lanes are the C target's; "
                    f"on {draft.target!r} put {self._shown(name)} on a hardware "
                    f"axis, on_groups({given[name]!r})"
                )
            if value in _HOST_SIMD_TAGS and self._atomic and draft.target in _C_TARGETS:
                raise ValueError(
                    f"{text}: the C target makes updates atomic in one thread "
                    f"only, and {', '.join(sorted(self._atomic))} is updated "
                    "atomically; run its updates in sequence"
                )
            if value == "threads" and name in draft.reductions:
                raise ValueError(
                    f"{text}: {self._shown(name)} is the loop of a sum, whose "
                    "iterations add into one accumulator; run the loop of the "
                    "statement around it on the host's threads instead"
                )
        for name, value in inames.items():
            if name not in draft.reductions or not parallel_tag(value):
                continue
            # Running the pieces of a reduction at the same time sums them in an
            # order the source did not write, which is a reassociation and needs
            # the accumulation's permission. The permission belongs to the
            # reduction this iname is an iname *of*: two reductions can write
            # one array with different exactness, and consulting the first one
            # found would read the wrong contract.
            key = draft.reductions[name]
            if key in self._term.integer_accumulations:
                continue
            accumulated, exactness = draft.reduction_info[key]
            if exactness == "exact":
                shown = self._shown_array(accumulated)
                message = (
                    f"{text} illegal: it would run the pieces of the "
                    f"accumulation into {shown} at the same time, which "
                    "reassociates an exact reduction. To allow parallel "
                    "reduction, declare it with exactness='reassoc' "
                    "(e.g. reduce_sum(..., exactness='reassoc')), or keep "
                    "this reduction loop sequential"
                )
                raise IllegalCast(
                    message,
                    witness=None,
                    fact=self._fact(
                        "exactness",
                        f"the accumulation into {shown} may be reassociated",
                        status="refuted",
                        witness=None,
                        detail=f"the accumulation into {accumulated} is exact",
                        step=recipe,
                        reason=message,
                        about=accumulated,
                    ),
                )
            draft.reassoc.add(accumulated)
        draft.tags.update(inames)
        if draft.target in _GPU_TARGETS and self._term.scoped_temporaries:
            self._check_local_scoped_tags(
                draft.tags, self._iname_origin, text, recipe=recipe
            )
        # the zeros of an array the program makes go where it is stored
        zeros = _zeros_tags(draft, self._term, self._lowering.insn_ids)
        draft.tags.update(zeros)
        if draft.parallel_reduce_temps:
            from loopy.kernel.data import LocalInameTag

            from loopty.backend import privatize_parallel_reduce_temps

            for name, value in inames.items():
                if isinstance(_loopy_tag(value), LocalInameTag):
                    draft.kernel = _transformed(
                        draft.kernel,
                        privatize_parallel_reduce_temps,
                        name,
                        draft.parallel_reduce_temps,
                    )
        draft.kernel = _transformed(
            draft.kernel,
            lp.tag_inames,
            {
                name: _loopy_tag(value) if value in _HOST_TAGS else value
                for name, value in {**dict(inames), **zeros}.items()
            },
        )
        if any(value in _HOST_TAGS for value in inames.values()):
            draft.kernel = _transformed(draft.kernel, with_host_flags)
        if (
            draft.target in _C_TARGETS
            and draft.atomic
            and any(value == "threads" for value in inames.values())
        ):
            reordered_any = False
            for array in sorted(draft.atomic):
                updates = [
                    stmt
                    for stmt in self._term.stmts
                    if stmt.assignee.array == array and stmt.exactness is not None
                ]
                ids = {self._lowering.insn_ids[stmt.id] for stmt in updates}
                draft.kernel = _transformed(draft.kernel, _atomic_kernel, array, ids)
                if len(updates) > 1:
                    reordered_any = True
            if reordered_any and draft.kernel is not None:
                draft.kernel = self._ordered_by_dependences(draft)
        draft.kernel = _transformed(
            draft.kernel, _replicate_row_lengths, self._lowering.row_length_inits
        )
        if any(value == "c_vec" or value.split(".")[0] in ("ilp", "vec")
               for value in inames.values()):
            draft.kernel = _transformed(draft.kernel, _expecting_v1_scheduler)
        return self._commit(draft, text, recipe)

    def parallel(self, loop: Any) -> Schedule:
        """Run a loop's iterations on the host's threads: ``parallel(k.box)``.

        The C target's parallel loop, ``#pragma omp parallel for`` before it,
        each temporary its iterations write private to each thread, and the
        kernel built with ``-fopenmp``; ``OMP_NUM_THREADS`` sets how many
        threads run it. It is checked as a work group axis is on a device:
        two iterations of the loop run in no order, so a dependence between
        two of them, through any array, is refused with the pair. A sum's
        loop is refused, since its iterations add into one accumulator; the
        loop of the statement the sum is in is the one to run in parallel.
        On a device, :meth:`on_groups` is the same step.
        """
        if isinstance(loop, Mapping):
            raise TypeError("parallel() takes one loop handle")
        return self._tag(
            loop, "threads", text=f"parallel({loop!r})",
            recipe=("parallel", (loop,), {}),
        )

    def simd(self, loop: Any) -> Schedule:
        """Run a loop's iterations in the host's vector lanes: ``simd(k.b)``.

        ``#pragma omp simd`` before the loop, each temporary its iterations
        write private to each lane, the kernel built with ``-fopenmp-simd``.
        Checked as :meth:`parallel` is: the lanes run in no order. Pair it with
        :meth:`with_host_isa` where the kernel's types allow contraction, so
        the compiler has the host's vector instructions to use.
        """
        if isinstance(loop, Mapping):
            raise TypeError("simd() takes one loop handle")
        return self._tag(
            loop, "lanes", text=f"simd({loop!r})", recipe=("simd", (loop,), {})
        )

    def unroll(self, loop: Any, factor: int | None = None) -> Schedule:
        """Unroll ``loop`` completely (``factor=None``) or by ``factor``.

        * ``unroll(k.j)`` tags ``k.j`` with ``"unr"`` (requires a numeric
          extent at codegen time, checked by :attr:`buildable`).
        * ``unroll(k.j, factor=4)`` splits ``k.j`` by ``4`` and tags the
          inner tile ``k.j.inner`` with ``"unr"``.
        """
        if isinstance(loop, Mapping):
            raise TypeError("unroll() takes one loop handle")
        if factor is None:
            return self._tag(
                loop, "unr", text=f"unroll({loop!r})", recipe=("unroll", (loop,), {})
            )
        _check_factor(factor)
        token = _REPLAYED_AT.set(_called_at())
        try:
            split_sched = self.split(loop, factor)
            return split_sched.tag(loop.inner, "unr")
        finally:
            _REPLAYED_AT.reset(token)

    def vectorize(
        self,
        loop: Any,
        width: int | None = None,
        *,
        pattern: str | None = None,
    ) -> Schedule:
        """Portably vectorize ``loop`` on C or OpenCL.

        * On C targets: ``width=None`` delegates to :meth:`simd`
          (``#pragma omp simd``, safe with tails); a positive ``width`` splits
          ``loop`` by ``width`` and applies ``omp_simd`` when every active
          block has full lanes (or :meth:`simd` when tails are possible).
        * On OpenCL: validates ``width in (2, 4, 8, 16)`` (default ``4``),
          splits ``loop`` by ``width``, and tags ``loop.inner`` with ``"vec"``.
          Contiguous unit-stride access on vectorized arrays is checked by
          :attr:`buildable`.
        * Optional ``pattern`` (e.g. ``"widening_dot"``, ``"wasm_simd128"``,
          ``"wasm_relaxed_simd"``, ``"x86_avx2"``, ``"x86_avx_vnni"``,
          ``"arm_neon"``, ``"cuda_dp4a"``) formally verifies widening integer
          dot-product range & non-overflow obligations on ``loop`` via
          :mod:`loopty.dot_isa` before applying vectorization.
        """
        if isinstance(loop, Mapping):
            raise TypeError("vectorize() takes one loop handle")
        if width is not None and (
            isinstance(width, bool) or not isinstance(width, int)
        ):
            raise TypeError("vectorize() width must be a positive integer or None")
        if pattern is not None:
            from lanky.ledger import Status

            from loopty.dot_isa import (
                SUPPORTED_ISAS,
                check_dot_obligations,
                detect_widening_dots,
            )

            isa_for_pattern = (
                ("wasm_simd128" if self._target == "wasm" else "x86_avx2")
                if pattern in ("widening_dot", "dot")
                else pattern
            )
            if isa_for_pattern not in SUPPORTED_ISAS and pattern not in (
                "widening_dot",
                "dot",
            ):
                known = ", ".join(("widening_dot", *SUPPORTED_ISAS))
                raise ValueError(
                    f"unknown vectorize pattern {pattern!r}; expected one of: {known}"
                )
            loop_name = self._loop(loop, f"vectorize({loop!r}, pattern={pattern!r})")
            dots = detect_widening_dots(self, isa=isa_for_pattern)
            matched = [d for d in dots if d.reduction_iname == loop_name]
            if not matched:
                raise ValueError(
                    f"vectorize(..., pattern={pattern!r}): no widening integer "
                    f"dot reduction found on loop {loop_name!r}"
                )
            for dot in matched:
                for fact in check_dot_obligations(dot.spec):
                    if fact.status is Status.REFUTED:
                        raise IllegalCast(
                            fact.statement,
                            witness=fact.provenance.get("witness"),
                            fact=fact,
                        )
        if self._target in _C_TARGETS:
            if width is None:
                return self.simd(loop)
            _check_factor(width)
            token = _REPLAYED_AT.set(_called_at())
            try:
                split_sched = self.split(loop, width)
                inner_name = split_sched._loop(
                    loop.inner, f"vectorize({loop!r}, width={width})"
                )
                entry = (
                    None
                    if split_sched._kernel is None
                    else split_sched._kernel.default_entrypoint
                )
                if entry is not None and _full_simd_lanes(entry, inner_name, width):
                    return split_sched.tag(loop.inner, "omp_simd")
                return split_sched.simd(loop.inner)
            finally:
                _REPLAYED_AT.reset(token)
        vec_width = 4 if width is None else width
        if vec_width not in (2, 4, 8, 16):
            raise ValueError(
                f"vectorize() on {self._target!r} requires width in "
                f"(2, 4, 8, 16), got {vec_width!r}"
            )
        token = _REPLAYED_AT.set(_called_at())
        try:
            split_sched = self.split(loop, vec_width)
            return split_sched.tag(loop.inner, "vec")
        finally:
            _REPLAYED_AT.reset(token)

    def with_host_isa(self, *, contract: bool | None = None) -> Schedule:
        """Build for the host's own instruction set: ``-march=native``.

        Use ``contract=False`` for separate multiply and add roundings.
        The default follows the output types. Explicit ``contract=True``
        requires all outputs to permit contraction.

        loopy builds C with ``-O3`` for a generic processor, so the compiler
        has neither the host's widest vectors nor its fused multiply-add.
        This step adds ``-march=native``, ``-fno-trapping-math`` (no
        floating-point operation traps, so a loop whose ``where`` holds a
        division may compute both arms in vector lanes and keep one; it
        changes no value), and, where every output's class allows a
        contraction (see :func:`loopty.lower.allows_contraction`),
        ``-ffp-contract=fast``, so ``a * b + c`` may be one rounding; a
        kernel with an ``exact`` output keeps ``-ffp-contract=off``. Every C
        build already has ``-fno-math-errno`` (:data:`loopty.lower.C_FLAGS`),
        which this step keeps once. The flags
        are part of the kernel's build and of the code cache's key, and a
        build for one host is not a build for another. It moves no instance
        and is checked as the steps around it are.
        """
        from loopty.lower import (
            NO_CONTRACTION_FLAG,
            _no_contraction_preambles,
            allows_contraction,
        )

        if contract is not None and type(contract) is not bool:
            raise TypeError("contract must be True, False or None")
        permitted = allows_contraction(self._term)
        if contract and not permitted:
            raise ValueError("an exact output forbids floating-point contraction")
        options = {} if contract is None else {"contract": contract}
        text = (
            "with_host_isa()" if not options else f"with_host_isa(contract={contract})"
        )
        recipe = ("with_host_isa", (), options)
        draft = self._draft()
        if draft.target not in ("c", "c-source"):
            raise ValueError(
                f"{text}: a host build is the C target's; {draft.target!r} "
                "builds for its device"
            )
        flags = ["-march=native", "-fno-math-errno", "-fno-trapping-math"]
        fuse = permitted and contract is not False
        flags.append("-ffp-contract=fast" if fuse else NO_CONTRACTION_FLAG)

        def built(kernel: Any) -> Any:
            entry = kernel.default_entrypoint
            options = [
                flag for flag in (entry.options.build_options or ())
                if not flag.startswith("-ffp-contract=")
            ]
            pragmas = _no_contraction_preambles(draft.target)
            preserved = tuple(p for p in entry.preambles if p not in pragmas)
            kernel = kernel.with_kernel(entry.copy(
                preambles=preserved if fuse else (*pragmas, *preserved)
            ))
            added = [flag for flag in flags if flag not in options]
            return lp.set_options(kernel, build_options=[*options, *added])

        draft.kernel = _transformed(draft.kernel, built)
        return self._commit(draft, text, recipe, cast=False)

    def on_groups(self, *loops: Any, axis: int = 0) -> Schedule:
        """Run each value of a loop in a work group of its own: ``tag(loop, "g.0")``.

        The same step as :meth:`tag` with ``"g.<axis>"``, in words: the loop
        is the launch grid's axis ``axis`` across work groups, which nothing
        orders, so a dependence between two of its values is refused. Its
        facts and :attr:`history` say it as it is written,
        ``on_groups(l2p.unpack.box)``. Several loops, one of each call, go on
        the axis in one step, ``on_groups(p.first.i, p.second.j)``.
        """
        return self._on_axis("on_groups", "g", loops, axis)

    def on_items(self, *loops: Any, axis: int = 0) -> Schedule:
        """Run each value of a loop on a work item of its own: ``tag(loop, "l.0")``.

        The same step as :meth:`tag` with ``"l.<axis>"``: the loop is the
        axis ``axis`` of the work items of a group, which a barrier can order
        only through local memory, so a dependence between two of its values
        through global memory is refused. Its facts and :attr:`history` say it
        as it is written, ``on_items(spmv.j.inner)``.

        Several loops go on the axis in one step, one of each call, as the
        calls :meth:`beside` places need: ``on_items(p.first.j, p.second.c)``.
        One at a time, the first step would leave the other call's statements
        on every work item of the axis, and their dependences between work
        items would refuse it.
        """
        return self._on_axis("on_items", "l", loops, axis)

    def _on_axis(
        self, method: str, letter: str, loops: Sequence[Any], axis: int
    ) -> Schedule:
        """:meth:`on_groups` and :meth:`on_items`, with one loop or several."""
        if not loops:
            raise TypeError(f"{method}() names a loop to put on the axis")
        number = _axis(axis, method, loops[0])
        kwargs = {"axis": number} if number else {}
        recipe = (method, tuple(loops), kwargs)
        if len(loops) == 1:
            return self._tag(loops[0], f"{letter}.{number}", _call_text(recipe), recipe)
        return self._tag(
            {loop: f"{letter}.{number}" for loop in loops},
            None,
            _call_text(recipe),
            recipe,
        )

    def split(self, loop: Any, factor: int, **names: Any) -> Schedule:
        """Split a loop by ``factor`` into two: ``loop.outer`` and ``loop.inner``.

        ``split(spmv.j, 2)`` runs ``j = 2 * j.outer + j.inner``, and the two
        loops it makes are the handle's children, ``spmv.j.outer`` and
        ``spmv.j.inner``, which the steps after it name (:mod:`loopty.handles`);
        a split of one of them makes grandchildren, ``spmv.j.inner.outer``.

        A loop that carries a tag is refused with a ``ValueError``, a sum's
        loop as well, whether or not the schedule still has a kernel: split
        it before tagging the loops it makes (see :meth:`_refuse_tagged`).
        loopty 0.3's ``inner=`` and ``outer=`` are a ``TypeError``: the two
        loops are the handle's.

        A sum named through the array it is in, ``split(f.o.j, 4)``, is split
        in the math instead: each sum over ``j`` in ``o``'s statement becomes
        a sum over blocks of a sum within a block, which :meth:`running` then
        keeps as it runs (:mod:`loopty.streaming`).
        """
        if names:
            shown = (
                [repr(loop)]
                if isinstance(loop, Loop)
                else self._named_like(loop, "loop")
                if isinstance(loop, str)
                else []
            )
            path = shown[0] if len(shown) == 1 else "loop"
            given = ", ".join(f"{name}=" for name in names)
            raise TypeError(
                f"split() takes no {given}: the loops a split makes are the "
                f"handle's, {path}.outer and {path}.inner"
            )
        if isinstance(loop, Loop) and loop.sums and not loop.part:
            return self._split_sums(loop, factor)
        text = f"split({loop!r}, {factor})"
        recipe = ("split", (loop, factor), {})
        iname = self._loop(loop, text)
        inner = f"{iname}_inner"
        outer = f"{iname}_outer"
        self._refuse_tagged(
            (iname,), text, "split it before tagging the loops it makes"
        )
        if iname in self._reductions:
            return self._split_reduction(iname, factor, inner, outer, text, recipe)
        _check_factor(factor)
        mapping = _reindexing(
            (iname,),
            (outer, inner),
            [f"a0 = {factor} * b0 + b1", f"0 <= b1 < {factor}"],
        )
        shared = self._move_visible_zeros(
            mapping, text, recipe, {iname: (outer, inner)}
        )
        if shared is not None:
            return shared
        draft = self._draft()
        self._check_new_names(draft, (outer, inner), (iname,), text)
        self._reindex_into(draft, mapping, text)
        position = draft.order.index(iname)
        draft.order[position : position + 1] = [outer, inner]
        draft.children[iname] = (outer, inner)
        draft.kernel = _transformed(
            draft.kernel,
            lp.split_iname,
            iname,
            factor,
            inner_iname=inner,
            outer_iname=outer,
        )
        return self._commit(draft, text, recipe)

    def _reindex_into(
        self,
        draft: _Draft,
        mapping: isl.Map,
        text: str,
        pieces: Mapping[str, isl.Map] | None = None,
        *,
        fusion: bool = False,
    ) -> None:
        """Record ``mapping`` as the draft's reindexing, and rename its loops.

        ``mapping`` goes from the loops it replaces to the loops that replace
        them, by name. Every statement that runs in those loops gets the
        outputs in place of the inputs, as one block where the first input
        was: the coordinates of an instance are a canonical order, not the
        loop order, which each transformation sets for itself. A statement in
        some of the loops and not the others gets the part of the map over its
        own loops when the map has one (see :func:`_part`), as a statement in
        one of two tiled loops is split and not tiled, and is refused when the
        map mixes its loops, because the map has no meaning for it then. An
        output spelled like a loop, a size, an array or another name of the
        kernel that the map does not replace is refused too, since it would
        make two things one.

        ``pieces``, when given, is a map per statement, by statement id, and
        ``mapping`` is one of them. The statements of a loop share its loops
        in the kernel before the step and after it, so maps that take a loop
        in common take the same loops to the same new ones, and every
        statement that runs in those loops has to run in all of them and be
        given a map. A fusion supplies one translation per call, which also
        moves a statement that shares only some of those loops by its own
        part. Maps of statements in different loops may take those loops to the same new
        ones, which fuses them (see :meth:`fuse`); each statement then gets
        the new loops in place of its own.

        A loop whose extent comes from an array passes that property to each
        new loop whose value depends on it (see :func:`_inherited`): both
        halves of a split ragged loop, and neither half of the dense loop it
        is tiled with.
        """
        inputs = _dim_names(mapping, isl.dim_type.in_)
        outputs = _dim_names(mapping, isl.dim_type.out)
        if pieces is not None:
            inputs = _taken_loops(pieces.values(), draft.order)
            self._check_pieces(draft, pieces, inputs, outputs, text, fusion=fusion)
        if not inputs:
            raise ValueError(f"{text}: the map names no loop to replace")
        every = [mapping] if pieces is None else list(pieces.values())
        for piece in every:
            for side, kind in (
                ("input", isl.dim_type.in_),
                ("output", isl.dim_type.out),
            ):
                names = _dim_names(piece, kind)
                doubled = sorted({name for name in names if names.count(name) > 1})
                if doubled:
                    raise ValueError(
                        f"{text}: {', '.join(doubled)} is named twice among the "
                        f"map's {side}s"
                    )
        folded = [name for name in inputs if name in draft.reductions]
        if folded:
            raise ValueError(
                f"{text}: {', '.join(folded)} is the loop of a reduction, which "
                "runs inside one statement instance and has no instances to "
                "rename; split it instead"
            )
        unknown = [name for name in inputs if name not in draft.order]
        if unknown:
            raise ValueError(
                f"{text}: not loops of {self._term.name}: {', '.join(unknown)}"
            )
        self._check_new_names(draft, outputs, inputs, text)
        foreign = sorted(
            {
                name
                for piece in every
                for name in piece.get_var_names(isl.dim_type.param)
            }
            - set(self._params)
            - set(self._term.sizes)
        )
        if foreign:
            raise ValueError(
                f"{text}: the map's parameters {', '.join(foreign)} are not "
                f"sizes of {self._term.name}"
            )
        mappings: dict[str, isl.Map] = {}
        for stmt_id, coords in list(draft.coords.items()):
            inside = [name for name in inputs if name in coords]
            if not inside or stmt_id in self._gone:
                # A statement a substitution took out has no instances, and
                # keeps the loops it had, which are no loops of the kernel.
                continue
            own = mapping if pieces is None else pieces[stmt_id]
            own_inputs = _dim_names(own, isl.dim_type.in_)
            if (pieces is None or fusion) and len(inside) != len(own_inputs):
                # A preceding fusion may have put a third call in just the
                # outer loops. Move its instances along those coordinates.
                part = _part(own, inside)
                if part is None:
                    outside = [name for name in own_inputs if name not in coords]
                    raise ValueError(
                        f"{text}: {self._stmt_shown(stmt_id)} runs in "
                        f"{', '.join(inside)} but not in {', '.join(outside)}, "
                        "and the map mixes them, so it has no part that moves "
                        "the loops of that statement alone"
                    )
                own = part
            first = min(coords.index(name) for name in inside)
            kept = [name for name in coords if name not in inside]
            new = _dim_names(own, isl.dim_type.out)
            draft.coords[stmt_id] = (*kept[:first], *new, *kept[first:])
            mappings[stmt_id] = own
        for name, placed in list(draft.outside.items()):
            # A loop a sum runs outside of is replaced by the loops that
            # replace it, and the sum runs outside those.
            if placed & set(inputs):
                draft.outside[name] = (placed - set(inputs)) | set(outputs)
        dependent = draft.data_dependent & set(inputs)
        if dependent:
            inherited = {name: set() for name in outputs}
            for piece in every:
                for name, olds in _inherited(piece).items():
                    inherited[name] |= olds
            draft.data_dependent -= set(inputs)
            draft.data_dependent |= {
                name for name in outputs if inherited[name] & dependent
            }
        draft.mappings = mappings

    def _check_pieces(
        self,
        draft: _Draft,
        pieces: Mapping[str, isl.Map],
        inputs: Sequence[str],
        outputs: Sequence[str],
        text: str,
        *,
        fusion: bool,
    ) -> None:
        """Refuse maps per statement that the statements' loops cannot take.

        See :meth:`_reindex_into`: the maps name statements of the kernel and
        make the same new loops; two maps that take a loop in common take the
        same loops; and every statement that runs in a loop some map takes is
        given a map, which takes every such loop it runs in and only those.
        Two maps that take different loops to the same new ones fuse those
        loops (see :meth:`fuse`). ``inputs`` are every loop the maps take, and
        ``outputs`` the loops they make.
        """
        unknown = sorted(set(pieces) - set(draft.coords))
        if unknown:
            verb = "is not a statement" if len(unknown) == 1 else "are not statements"
            raise ValueError(
                f"{text}: {', '.join(unknown)} {verb} of {self._term.name}"
            )
        gone = sorted(set(pieces) & self._gone)
        if gone:
            raise ValueError(
                f"{text}: {', '.join(gone)} runs no more: a substitution took it "
                "out of the kernel"
            )
        first = next(iter(pieces))
        first_ins = _dim_names(pieces[first], isl.dim_type.in_)
        taken: dict[str, tuple[str, tuple[str, ...]]] = {}
        for stmt_id, piece in pieces.items():
            ins = _dim_names(piece, isl.dim_type.in_)
            outs = _dim_names(piece, isl.dim_type.out)
            shared = next((taken[name] for name in ins if name in taken), None)
            if outs != tuple(outputs) or (shared is not None and shared[1] != ins):
                other, other_ins = shared if shared is not None else (first, first_ins)
                other_outs = _dim_names(pieces[other], isl.dim_type.out)
                why = (
                    "the statements of one loop share their loops in the kernel, "
                    "so their maps have to take the same loops to the same new "
                    "ones"
                    if set(ins) & set(other_ins)
                    else "the statements the maps fuse share the loops the maps "
                    "make, so their maps have to make the same new ones"
                )
                raise ValueError(
                    f"{text}: the map of {self._mapped_shown(stmt_id)} takes "
                    f"[{', '.join(ins)}] to [{', '.join(outs)}] and the map of "
                    f"{self._mapped_shown(other)} takes [{', '.join(other_ins)}] "
                    f"to [{', '.join(other_outs)}]; {why}"
                )
            for name in ins:
                taken.setdefault(name, (stmt_id, ins))
        for stmt_id, coords in draft.coords.items():
            if stmt_id in self._gone:
                continue
            inside = [name for name in inputs if name in coords]
            piece = pieces.get(stmt_id)
            ins = () if piece is None else _dim_names(piece, isl.dim_type.in_)
            if not inside:
                if piece is not None:
                    raise ValueError(
                        f"{text}: {self._mapped_shown(stmt_id)} does not run in "
                        f"{', '.join(ins)}, so its map has no loop of it to move"
                    )
                continue
            if piece is None:
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(inside)} and is given no map; with a map per "
                    "statement, every statement in the loops the maps name "
                    "needs one"
                )
            outside = [name for name in ins if name not in coords]
            if outside and not fusion:
                mine = [name for name in ins if name in coords]
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(mine)} but not in {', '.join(outside)}, and a "
                    "map per statement moves statements that run in every loop "
                    "it names"
                )
            extra = [name for name in inside if name not in ins]
            if extra:
                owner = taken[extra[0]][0]
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(extra)} as well, which the map of "
                    f"{self._mapped_shown(owner)} moves and its own does not; a "
                    "statement's map moves every loop of the step it runs in"
                )

    def _check_new_names(
        self,
        draft: _Draft,
        names: Sequence[str],
        replaced: Sequence[str],
        text: str,
    ) -> None:
        """Refuse a new loop name that generated code cannot use as one.

        It has to be an identifier C does not reserve, and it may not be the
        name of anything else in the kernel: a loop or a reduction loop that
        stays, a size, an array, a domain parameter, or an argument or
        temporary the lowering added (the offsets of a ragged array, say).
        Taking one of those would make two things one, which loopy and isl
        otherwise report from inside. The loops being replaced may be reused.
        """
        entry = self._lowering.kernel.default_entrypoint
        taken = (
            set(draft.order)
            | set(draft.reductions)
            | set(self._params)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
            | (set(entry.all_variable_names()) - set(entry.all_inames()))
        ) - set(replaced)
        for name in names:
            if not name.isidentifier() or is_reserved(name):
                raise ValueError(
                    f"{text}: {name!r} cannot name a loop in generated code"
                )
            if name in taken:
                raise ValueError(
                    f"{text}: the new loop {name!r} would share its name with "
                    f"a loop, a size, an array or another name of "
                    f"{self._term.name}"
                )

    def _refuse_tagged(self, inames: Sequence[str], text: str, fix: str) -> None:
        """Refuse a step that replaces a loop carrying a tag, naming ``fix``.

        A tag belongs to a loop, and a split or a tiling replaces the loop by
        new ones, which no tag names. loopy refuses to split a loop with any
        tag but ``for``, with a ``LoopyError`` that named no fix, and splits a
        loop tagged ``for`` into two with no tag. Once a step had left the
        schedule with no kernel (see :attr:`kernel`) nothing refused, and
        either way the tag stayed on a loop the schedule no longer has, so
        the checker read the loops that replaced it as untagged (#93): the
        order made them sequential, and a loop on a hardware axis was no
        longer one. So the step is refused here, before loopy is asked, with
        a kernel or without one, as :meth:`affine` refuses a map over a
        tagged loop. A sum's loop is refused the same way, and any tag,
        ``for`` included, since the loops the step makes are to be tagged for
        themselves.
        """
        tagged = [name for name in inames if name in self._tags]
        if not tagged:
            return
        carried = " and ".join(
            f"{self._shown(name)} carries the tag {self._tags[name]!r}"
            for name in tagged
        )
        raise ValueError(f"{text}: {carried}; {fix}")

    def _split_reduction(
        self,
        iname: str,
        factor: int,
        inner: str,
        outer: str,
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> Schedule:
        """Split a reduction iname: the instances are untouched, the sum is not.

        Splitting the reduced domain is the first half of realizing a reduction
        as a tree; on its own it changes nothing about exactness, because the
        pieces still run in order. Tagging the inner piece parallel is what
        reassociates, and that is checked in :meth:`tag`.
        """
        _check_factor(factor)
        draft = self._draft()
        self._check_new_names(draft, (outer, inner), (iname,), text)
        draft.children[iname] = (outer, inner)
        key = draft.reductions.pop(iname)
        draft.reductions[inner] = key
        draft.reductions[outer] = key
        position = draft.sums[key].index(iname)
        draft.sums[key] = (
            *draft.sums[key][:position],
            outer,
            inner,
            *draft.sums[key][position + 1 :],
        )
        if iname in draft.outside:
            placed = draft.outside.pop(iname)
            draft.outside[outer] = draft.outside[inner] = placed
        if iname in draft.data_dependent:
            draft.data_dependent.discard(iname)
            draft.data_dependent.update((inner, outer))
        draft.kernel = _transformed(
            draft.kernel,
            lp.split_iname,
            iname,
            factor,
            inner_iname=inner,
            outer_iname=outer,
        )
        return self._commit(draft, text, recipe)

    def interchange(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Reorder the named loops into the order given: ``interchange(k.b, k.a)``.

        With two names this is the familiar interchange; with more it is a
        permutation. The instances are untouched, so the bijection is trivial and
        the whole question is whether the dependences still run forward. As an
        affine map it is the identity, with a new order; :meth:`affine` given
        the permutation of the loops that keeps their names makes the same
        cast, and this is the spelling that leaves the kernel alone.

        A loop of a sum may be named too, before loops of its statement, and
        then runs outside them: sumpy's CPU tile of a layer potential,

            (Schedule(lpot, target="opencl")
             .split(lpot.t, 16)
             .tag({lpot.t.outer: "g.0", lpot.t.inner: "l.0"})
             .split(lpot.s, 256)
             .prioritize(lpot.s.outer, lpot.t.inner))

        adds 256 sources at a time to the sum of each of 16 targets. Two loops
        of the same sum may also be reordered when the reduction is an integer
        accumulation or its exactness allows reassociation (``"reassoc"`` or
        ``"approx"``); floating-point ``"exact"`` reductions refuse reordering
        with a refuted ``exactness`` fact.

        When ``accumulate=True`` and a reduction binder is ordered outside a
        sequential statement loop, :meth:`expand_reduction` is invoked
        automatically to rewrite the reduction into explicit accumulation
        loops before applying the requested order.
        """
        return self._reorder(loops, "interchange", accumulate=accumulate)

    def reorder(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Ergonomic alias of :meth:`interchange`."""
        return self._reorder(loops, "reorder", accumulate=accumulate)

    def prioritize(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Alias of :meth:`interchange`, in loopy's vocabulary."""
        return self._reorder(loops, "prioritize", accumulate=accumulate)

    def _maybe_expand_for_interchange(
        self, handles: Sequence[Any], inames: Sequence[str], method: str
    ) -> Schedule | None:
        """Expand reductions when ``accumulate=True`` moves a binder outside a loop."""
        keys: list[str] = []
        for pos, iname in enumerate(inames):
            if iname not in self._reductions:
                continue
            key = self._reductions[iname]
            if key in keys or key in self._nested_in:
                continue
            stmt_id = key.rsplit(":", 1)[0]
            nest = [n for n in self._order if n in self._layout.coords[stmt_id]]
            after = [n for n in inames[pos + 1 :] if n in nest]
            seq_after = [
                n
                for n in after
                if not _hardware_axis(self._tags.get(n) or "for")
                and self._tags.get(n) not in ("ilp", "ilp.seq")
            ]
            if seq_after:
                keys.append(key)
        if not keys:
            return None

        token = _REPLAYED_AT.set(_called_at())
        try:
            sched = self
            for key in keys:
                stmt_id = key.rsplit(":", 1)[0]
                nest = [
                    n for n in sched._order if n in sched._layout.coords[stmt_id]
                ]
                red_positions = [
                    i
                    for i, n in enumerate(inames)
                    if sched._reductions.get(n) == key
                ]
                first_red = min(red_positions)
                after = [n for n in inames[first_red + 1 :] if n in nest]
                first = min(nest.index(n) for n in after)
                inner_names = tuple(nest[first:])
                inner_handles = tuple(sched._handle_of(n) for n in inner_names)
                red_handle = handles[first_red]
                sched = sched.expand_reduction(red_handle, over=inner_handles)
            resolved = [
                sched._loop(h, f"{method}(...)")
                for h in handles
            ]
            current = [n for n in sched._order if n in resolved]
            if current != resolved:
                sched = sched._reorder(handles, method, accumulate=False)
            return sched
        finally:
            _REPLAYED_AT.reset(token)

    def _reorder(
        self, handles: Sequence[Any], method: str, *, accumulate: bool = False
    ) -> Schedule:
        if not isinstance(accumulate, bool):
            raise TypeError(f"{method}(): accumulate must be a bool")
        kwargs = {"accumulate": True} if accumulate else {}
        text = (
            _call_text((method, tuple(handles), kwargs))
            if accumulate
            else f"{method}({', '.join(repr(handle) for handle in handles)})"
        )
        recipe = (method, tuple(handles), kwargs)
        inames = [self._loop(handle, text) for handle in handles]
        twice = [name for name in dict.fromkeys(inames) if inames.count(name) > 1]
        if twice:
            raise ValueError(
                f"{text}: {', '.join(self._shown(name) for name in twice)} is "
                "named twice"
            )
        if accumulate:
            expanded = self._maybe_expand_for_interchange(handles, inames, method)
            if expanded is not None:
                return expanded
        loops = [iname for iname in inames if iname in self._order]
        draft = self._draft()
        positions = sorted(draft.order.index(iname) for iname in loops)
        for position, iname in zip(positions, loops, strict=True):
            draft.order[position] = iname
        if len(loops) < len(inames):
            self._place_sums(draft, inames, text, recipe)
        if draft.kernel is not None:
            draft.kernel = _detach_independent_params(draft.kernel, draft.order)
        return self._commit(draft, text, recipe)

    def _place_sums(
        self,
        draft: _Draft,
        inames: Sequence[str],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> None:
        """Record where each loop of a sum in ``inames`` runs; see :meth:`interchange`.

        A sum's loop named before loops of its statement runs outside the
        first of them in the statement's nest, and every loop of the
        statement inside that one; one named after them all runs inside
        every loop of its statement, where a sum's loops run unless they are
        placed. Two loops of one sum may be reordered when the reduction is an
        integer accumulation or permits reassociation (``"reassoc"`` or
        ``"approx"``); floating-point ``"exact"`` reductions refuse reordering
        with an :class:`IllegalCast` carrying a refuted ``exactness`` fact.
        """
        show = self._shown
        reordered_keys: set[str] = set()
        for iname in inames:
            if iname not in draft.reductions:
                continue
            key = draft.reductions[iname]
            stmt_id = key.rsplit(":", 1)[0]
            stmt = self._stmt_shown(stmt_id)
            binders = ", ".join(show(name) for name in draft.sums[key])
            if key in draft.nested_in:
                raise ValueError(
                    f"{text}: {show(iname)} is a loop of a sum nested in another "
                    f"sum of {stmt}, which runs inside that sum's loops; only "
                    "the loops of an outermost sum are ordered against the "
                    "loops of their statement"
                )
            named = [name for name in inames if draft.reductions.get(name) == key]
            if (
                key not in reordered_keys
                and named != [name for name in draft.sums[key] if name in named]
            ):
                if key not in self._term.integer_accumulations:
                    accumulated, exactness = draft.reduction_info[key]
                    if exactness == "exact":
                        shown_arr = self._shown_array(accumulated)
                        named_text = ", ".join(show(name) for name in named)
                        message = (
                            f"{text} illegal: {named_text} "
                            f"are loops of one sum of {stmt}, which adds its terms "
                            f"outermost first ({binders}); reordering them "
                            f"reassociates an exact reduction into {shown_arr}"
                        )
                        stmt_text = (
                            f"the accumulation into {shown_arr} may be reassociated"
                        )
                        raise IllegalCast(
                            message,
                            witness=None,
                            fact=self._fact(
                                "exactness",
                                stmt_text,
                                status="refuted",
                                witness=None,
                                detail=f"the accumulation into {accumulated} is exact",
                                step=recipe,
                                reason=message,
                                about=accumulated,
                            ),
                        )
                    draft.reassoc.add(accumulated)
                updated = list(draft.sums[key])
                pos = sorted(updated.index(name) for name in named)
                for p, name in zip(pos, named, strict=True):
                    updated[p] = name
                draft.sums[key] = tuple(updated)
                reordered_keys.add(key)
            after = [
                name
                for name in inames[inames.index(iname) + 1 :]
                if name in draft.order
            ]
            nest = [name for name in draft.order if name in draft.coords[stmt_id]]
            foreign = [name for name in after if name not in nest]
            if foreign:
                raise ValueError(
                    f"{text}: {show(iname)} is a loop of the sum over {binders} "
                    f"in {stmt}, which does not run in "
                    f"{', '.join(show(name) for name in foreign)}"
                )
            if after:
                first = min(nest.index(name) for name in after)
                draft.outside[iname] = frozenset(nest[first:])
            else:
                draft.outside.pop(iname, None)
        for key, loops in draft.sums.items():
            for outer, inner in itertools.pairwise(loops):
                missing = draft.outside.get(inner, frozenset()) - draft.outside.get(
                    outer, frozenset()
                )
                if missing:
                    stmt = self._stmt_shown(key.rsplit(":", 1)[0])
                    raise ValueError(
                        f"{text}: {show(inner)} runs inside {show(outer)} in the "
                        f"sum over {', '.join(show(name) for name in loops)} in "
                        f"{stmt}, so it can run outside "
                        f"{', '.join(show(name) for name in sorted(missing))} only "
                        f"where {show(outer)} does; name {show(outer)} first"
                    )

    def tile(
        self,
        first: Any,
        second: Any,
        first_factor: int,
        second_factor: int,
    ) -> Schedule:
        """Split two loops and interchange the pieces, tiling the nest.

        ``tile(jacobi.t, jacobi.i, 8, 8)`` makes the four loops a split of
        each makes, ``jacobi.t.outer``, ``jacobi.i.outer``, ``jacobi.t.inner``
        and ``jacobi.i.inner`` in that order, which the steps after it name.
        One cast, not three: the tiles are what the user asked for, so the
        witness of a rejection names the tiling and not the interchange inside
        it. The reindexing is one affine map, the two splits side by side,
        and the kernel is split with loopy's own ``split_iname``, whose loop
        bounds loopy knows how to simplify. So a loop that carries a tag is
        refused, as :meth:`split` refuses one: tile the loops before tagging
        the loops the tiling makes.
        """
        text = f"tile({first!r}, {second!r}, {first_factor}, {second_factor})"
        recipe = ("tile", (first, second, first_factor, second_factor), {})
        names = [self._loop(first, text), self._loop(second, text)]
        for name in names:
            if name not in self._order:
                raise ValueError(
                    f"{text}: {self._shown(name)} is a loop of a sum, which runs "
                    "inside one instance of its statement; a tiling takes two loops "
                    "of the statements"
                )
        if names[0] == names[1]:
            raise ValueError(
                f"{text}: a tiling needs two different loops, and "
                f"{first!r} and {second!r} are one loop"
            )
        first_name, second_name = names
        for factor in (first_factor, second_factor):
            _check_factor(factor)
        self._refuse_tagged(
            (first_name, second_name),
            text,
            "tile before tagging the loops the tiling makes",
        )
        draft = self._draft()
        outer_first, inner_first = f"{first_name}_outer", f"{first_name}_inner"
        outer_second, inner_second = f"{second_name}_outer", f"{second_name}_inner"
        if self._has_device_zeros():
            mapping = _reindexing(
                (first_name, second_name),
                (outer_first, outer_second, inner_first, inner_second),
                [
                    f"a0 = {first_factor} * b0 + b2",
                    f"0 <= b2 < {first_factor}",
                    f"a1 = {second_factor} * b1 + b3",
                    f"0 <= b3 < {second_factor}",
                ],
            )
            shared = self._move_visible_zeros(
                mapping,
                text,
                recipe,
                {
                    first_name: (outer_first, inner_first),
                    second_name: (outer_second, inner_second),
                },
            )
            if shared is not None:
                return shared
        self._reindex_into(
            draft,
            _reindexing(
                (first_name, second_name),
                (outer_first, inner_first, outer_second, inner_second),
                [
                    f"a0 = {first_factor} * b0 + b1",
                    f"0 <= b1 < {first_factor}",
                    f"a1 = {second_factor} * b2 + b3",
                    f"0 <= b3 < {second_factor}",
                ],
            ),
            text,
        )
        for iname, factor, outer, inner in (
            (first_name, first_factor, outer_first, inner_first),
            (second_name, second_factor, outer_second, inner_second),
        ):
            position = draft.order.index(iname)
            draft.order[position : position + 1] = [outer, inner]
            draft.children[iname] = (outer, inner)
            draft.kernel = _transformed(
                draft.kernel,
                lp.split_iname,
                iname,
                factor,
                inner_iname=inner,
                outer_iname=outer,
            )
        wanted = [outer_first, outer_second, inner_first, inner_second]
        positions = sorted(draft.order.index(iname) for iname in wanted)
        for position, iname in zip(positions, wanted, strict=True):
            draft.order[position] = iname
        return self._commit(draft, text, recipe)

    def tile_image(
        self, coordinates: Mapping, factors: Mapping, *, within: Sequence[Loop]
    ) -> Schedule:
        """Tile transformed coordinates and visit each tile in source coordinates.

        The keys of each coordinate map name the new tile loops. Give a
        positive integer size for each in ``factors``. ``within`` gives the
        current loops to run inside the tiles, in their existing order. The
        same source handles, per-call and per-write selectors, legality checks
        and independent equations are available as for :meth:`affine`.
        """
        from loopty.affine_handles import scoped_map

        if not isinstance(coordinates, Mapping) or not isinstance(factors, Mapping):
            raise TypeError("tile_image takes coordinate and tile-size mappings")
        inner = tuple(within)
        coords = {
            k: dict(v) if isinstance(v, Mapping) else v for k, v in coordinates.items()
        }
        sizes = dict(factors)
        text = f"tile_image({coords!r}, {sizes!r}, within={inner!r})"
        names = [self._loop(loop, text) for loop in inner]
        if not names or names != [name for name in self.order if name in names]:
            raise ValueError(f"{text}: within needs distinct loops in nest order")
        if not sizes or any(not isinstance(key, Loop) for key in sizes):
            raise ValueError(f"{text}: tile sizes must name the new tile loops")
        for size in sizes.values():
            if not isinstance(size, int) or isinstance(size, bool):
                raise TypeError(f"{text}: a tile size must be a positive integer")
            _check_factor(size)

        def tiled(axes: Mapping) -> dict:
            if not isinstance(axes, Mapping) or axes.keys() != sizes.keys():
                raise ValueError(f"{text}: each coordinate needs a matching tile size")
            if axes.keys() & set(inner):
                raise ValueError(f"{text}: tile and within coordinates share a name")
            for value in axes.values():
                if isinstance(value, bool) or not isinstance(
                    value, (int, Loop, LoopExpression, SizeExpression)
                ):
                    raise TypeError(f"{text}: a tile coordinate needs an index")
            return {k: axes[k] // size for k, size in sizes.items()} | {
                k: k for k in inner
            }

        if any(isinstance(v, Mapping) for v in coords.values()):
            combined = {key: tiled(axes) for key, axes in coords.items()}
        else:
            combined = tiled(coords)
        recorded, pieces, _, _ = scoped_map(self, combined)
        recipe = ("tile_image", (coords, sizes), {"within": inner})
        return self._moved(recorded, pieces, text, recipe)

    def skew(self, loop: Any, by: Any, factor: int = 1) -> Schedule:
        """Skew a loop by ``factor`` times another, making tiling legal.

        ``skew(jacobi.i, by=jacobi.t)`` runs ``i + t`` where ``i`` ran, and
        both loops keep their handles. The instances are renamed, so this is
        the one transformation whose bijectivity is a real question, and the
        reason a skew makes a rectangular tiling legal is visible in the map:
        the dependence vectors it adds to every instance are exactly what
        stops a tile boundary from running a sink before its source.

        A skew is the affine map ``(by, loop) -> (by, loop + factor * by)``
        with both loops keeping their names, and it is checked and applied to
        the kernel exactly as :meth:`affine` would apply that map. The loop
        order is unchanged.
        """
        text = f"skew({loop!r}, by={by!r}" + (
            f", factor={factor})" if factor != 1 else ")"
        )
        recipe = ("skew", (loop,), {"by": by, "factor": factor})
        iname = self._loop(loop, text)
        other = self._loop(by, text)
        for name in (iname, other):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {self._shown(name)} is a loop of a sum, which runs "
                    "inside one instance of its statement; a skew takes loops of "
                    "the statements"
                )
        if iname == other:
            raise ValueError(
                f"{text}: a skew needs two different loops, and {loop!r} and "
                f"{by!r} are one loop"
            )
        draft = self._draft()
        mapping = _reindexing(
            (other, iname), (other, iname), ["b0 = a0", f"b1 = a1 + {factor} * a0"]
        )
        self._reindex_into(draft, mapping, text)
        self._affine_into(draft, mapping)
        return self._commit(draft, text, recipe)

    def affine(self, mapping: Any) -> Schedule:
        """Reindex loops along an injective affine map, checked like every cast.

        Name the output coordinates with loop handles and write their values
        using the current loops and sizes::

            schedule.affine({
                acoustic.loops.a: acoustic.t + acoustic.i,
                acoustic.loops.b: acoustic.t - acoustic.i,
            })

        A mapping from calls or written arrays to such coordinate maps moves
        selected statements independently. Use ``array.writes[0]`` to name
        one of several writes. Their ``where`` gives the source line. Current
        loops mentioned by the values or reused as output coordinates are
        the input dimensions. Other loops keep their position. The original
        isl map and text forms are also accepted::

            schedule.affine("{ [t, i] -> [a, b] : a = t + i and b = t - i }")

        Every statement that runs in the loops named on the left gets the loops
        named on the right instead, which take the places of the old ones in
        the loop order (one for one when there are as many; as one block where
        the first was otherwise). A statement in only some of those loops gets
        the part of the map over them, when the map is that part side by side
        with the rest, and is refused otherwise. A new loop may keep the name
        of one it replaces, which is how :meth:`skew` is this method with a
        particular map, and its parameters, if any, are sizes of the kernel.

        The statements of a loop can also move by maps of their own. Name each
        statement's input tuple, in one union map or its text::

            schedule.affine(
                "{ S0[t, i] -> [a, b] : a = t + i and b = t - i; "
                "S1[t, i] -> [a, b] : a = t + i and b = t - i + 1 }"
            )

        puts ``S1`` half a step after ``S0`` along the diamond, which is what a
        diamond tiling of a pair of statements that feed each other needs. A
        program's statements are named after their calls, ``flux.S0`` and
        ``step@2.S0`` (:mod:`loopty.compose`), which isl cannot read as tuple
        names, so a tuple names a statement by its id with every character
        other than a letter, a digit or an underscore spelled ``_`` as well,
        ``flux_S0`` and ``step_2_S0``, which is the id loopy gives its
        instruction, and so names one statement. The
        statements still share their loops, so every map has to take the same
        loops to the same new ones, and every statement in those loops has to
        run in all of them and be given one map, and only one; each of those
        is a ``ValueError`` naming the statement. The two questions below are
        asked of the maps together, over the dependences between the
        statements as well as within each, and the kernel runs the shared
        loops over the union of the images, each statement at its own points
        only (see :func:`_affine_kernel`).

        The map is untrusted like any other transformation. It has to be
        defined on every instance and send no two of them to one point (the
        ``bijective`` fact, refuted with the instance it misses or the pair it
        merges), and the new order has to run every dependence forward (the
        ``monotone`` fact, refuted with the pair of instances and the array
        cell between them). It need not be unimodular: the image of the diamond
        above is only the points of equal parity, and the kernel is rewritten
        over that image, and loops over it without visiting the holes, as the
        module docstring describes.

        What the kernel rewrite cannot express, such as loops that more than
        one loopy domain defines, is a ``refuted`` ``buildable`` fact with the
        reason, and the schedule then has no kernel.
        """
        if isinstance(mapping, Mapping):
            from loopty.affine_handles import scoped_map

            recorded, pieces, text, recipe = scoped_map(self, mapping)
            return self._moved(recorded, pieces, text, ("affine", (recipe,), {}))
        try:
            recorded, pieces = _as_maps(mapping)
        except ValueError as exc:
            hint = self._spelling_hint(mapping)
            if hint is None:
                raise
            raise ValueError(f"{exc}\n{hint}") from exc
        text = f"affine({recorded})"
        if pieces is not None:
            pieces = self._statements_named(pieces)
        return self._moved(recorded, pieces, text, ("affine", (recorded,), {}))

    def _moved(
        self,
        recorded: Any,
        pieces: Mapping[str, isl.Map] | None,
        text: str,
        recipe: tuple[str, tuple, dict],
        renamed: Mapping[str, str] | None = None,
        children: Mapping[str, tuple[str, str]] | None = None,
    ) -> Schedule:
        """The step that moves loops along one map, or a map per statement.

        :meth:`affine` and :meth:`fuse` are this step, the first with the
        map it is given and the second with the maps it builds; ``recorded``
        is the map as the step is written, and ``recipe`` how it is replayed.
        ``renamed`` says which loop each loop the step replaces is now, for
        the handles (:meth:`_moved_loops`): a fusion's consumer's loops are
        the producer's. Without it, a loop the map keeps the name of is that
        loop still, as after a skew, the others are gone, and the loops the
        map names that no loop had been are the schedule's own
        (:attr:`loops`).
        """
        mapping = recorded if pieces is None else next(iter(pieces.values()))
        if pieces is None and self._has_device_zeros():
            shared = self._move_visible_zeros(mapping, text, recipe)
            if shared is not None:
                return shared
        draft = self._draft()
        self._reindex_into(draft, mapping, text, pieces, fusion=recipe[0] == "fuse")
        inputs = (
            _dim_names(mapping, isl.dim_type.in_)
            if pieces is None
            else _taken_loops(pieces.values(), draft.order)
        )
        outputs = _dim_names(mapping, isl.dim_type.out)
        tagged = sorted(name for name in inputs if name in draft.tags)
        if tagged:
            raise ValueError(
                f"{text}: {', '.join(self._shown(name) for name in tagged)} "
                "carries a tag; apply the map before tagging the loops it makes"
            )
        if children:
            draft.children.update(children)
        elif renamed is not None:
            draft.renamed.update(renamed)
        else:
            draft.made.extend(name for name in outputs if name not in inputs)
        positions = sorted(draft.order.index(name) for name in inputs)
        if len(outputs) == len(inputs):
            for position, name in zip(positions, outputs, strict=True):
                draft.order[position] = name
        else:
            kept = [name for name in draft.order if name not in inputs]
            first = positions[0]
            draft.order = [*kept[:first], *outputs, *kept[first:]]
        self._affine_into(draft, mapping, pieces)
        if (
            pieces is not None
            and len({_dim_names(piece, isl.dim_type.in_) for piece in pieces.values()})
            > 1
        ):
            draft.kernel = self._ordered_by_dependences(draft)
        return self._commit(draft, text, recipe)

    def _has_device_zeros(self) -> bool:
        return (
            self._target in _GPU_TARGETS
            and self._kernel is not None
            and bool(set(_zeros_ids(self._term)) - self._gone)
        )

    def _move_visible_zeros(
        self,
        mapping: isl.Map,
        text: str,
        recipe: tuple,
        children: Mapping[str, tuple[str, str]] | None = None,
    ) -> Schedule | None:
        """Apply the same coordinate map to visible padding and its actual writers.

        A zero's cell coordinates determine its owners only if every actual
        writer stores along the same distinct loop axes. The resulting union
        map still has to preserve every original dependence, including reads
        of a boundary cell written only by initialization.
        """
        if not self._has_device_zeros():
            return None
        entry = self._kernel.default_entrypoint
        inputs = _dim_names(mapping, isl.dim_type.in_)
        description = map_text_of(mapping)
        if description is None:
            return None
        pieces = {}
        for sid, coords in self._layout.coords.items():
            if sid in self._gone or not set(inputs).intersection(coords):
                continue
            if not set(inputs).issubset(coords):
                return None
            pieces[sid] = mapping

        def positions(insn):
            assignee = getattr(insn, "assignee", None)
            if not isinstance(assignee, prim.Subscript):
                return ()
            index = assignee.index_tuple
            # Require each transformed input loop to appear uniquely as a
            # direct coordinate axis; allow indirect indices (e.g. idx[k]) on
            # unrelated axes of scatter-add intermediates.
            direct: dict[str, list[int]] = {}
            for pos, expr in enumerate(index):
                if isinstance(expr, prim.Variable):
                    direct.setdefault(expr.name, []).append(pos)
            slots: list[int] = []
            for inp in inputs:
                found = direct.get(inp)
                if not found or len(found) != 1:
                    return ()
                slots.append(found[0])
            return tuple(slots)

        changed = False
        for sid, array in _zeros_ids(self._term).items():
            if sid in self._gone or sid in pieces:
                continue
            zero = entry.id_to_insn.get(self._lowering.insn_ids[sid])
            if not isinstance(getattr(zero, "assignee", None), prim.Subscript):
                continue
            writers = [
                insn
                for insn in entry.instructions
                if insn.id != zero.id and array in insn.assignee_var_names()
            ]
            axes = {positions(writer) for writer in writers}
            if len(axes) != 1 or () in axes:
                continue
            slots = axes.pop()
            index = zero.assignee.index_tuple
            if max(slots) >= len(index) or any(
                not isinstance(index[i], prim.Variable) for i in slots
            ):
                continue
            own = tuple(index[i].name for i in slots)
            if len(set(own)) != len(own) or not set(own) <= zero.within_inames:
                continue
            piece = mapping
            for k, name in enumerate(own):
                piece = piece.set_dim_name(isl.dim_type.in_, k, name)
            pieces[sid] = describe(piece, dataclasses.replace(description, inputs=own))
            changed = True
        if not changed:
            return None
        try:
            result = self._moved(mapping, pieces, text, recipe, children=children)
        except (IllegalCast, ValueError):
            return None
        return result if result._kernel is not None else None

    def _ordered_by_dependences(self, draft: _Draft) -> Any:
        """The draft's kernel, its statements ordered as the dependences order them.

        The lowering draws an instruction's dependencies by array, in the
        order of the term: a statement depends on every earlier one that
        writes what it reads, whatever the cells. While the loops run as the
        term runs them that is enough, and two steps change that. A fusion
        puts two loops in one, and a statement between them in the term can
        then be ordered after the loop by the cells and before it by an
        array the second reads at cells it never writes: loopy, given both,
        finds no order (a ``CycleError`` from code generation). A
        substitution takes out the producer, and a later write of what it
        read depended on the producer and on nothing that now reads it: loopy
        may then run the write first.

        So every dependency between two statements is drawn again from the
        dependences the casts are checked against, the ones of the program as
        it runs now (see :meth:`substitute`): one statement's instruction
        depends on another's where a dependence joins an instance of one to
        an instance of the other, in either direction, and in the order the
        schedule puts the two in a step of the loops they share, which is
        the order of their constants in the time map (see
        :func:`_coefficients`). Two that touch one variable and that no
        dependence joins are said to need no order (loopy's ``no_sync_with``,
        which loopy asks for), and no barrier either. The instructions that
        compute a ragged row's length keep their dependencies, and so do the
        statements' on them.
        """
        kernel = draft.kernel
        if kernel is None:
            return None
        total = self._deps_total
        statement_of = {insn: stmt for stmt, insn in self._lowering.insn_ids.items()}
        layout = self._origin_layout
        instances = {
            stmt_id: _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            for stmt_id in layout.stmt_ids
        }
        joined: set[frozenset[str]] = set()
        if total is not None:
            for first in layout.stmt_ids:
                for second in layout.stmt_ids:
                    if first == second:
                        continue
                    pairs = total.intersect_domain(
                        instances[first].align_params(total.get_space().domain())
                    ).intersect_range(
                        instances[second].align_params(total.get_space().range())
                    )
                    if not pairs.is_empty():
                        joined.add(frozenset((first, second)))
        current = _Layout(
            stmt_ids=self._layout.stmt_ids,
            coords=dict(draft.coords),
            order_ids=self._layout.order_ids,
        )
        position = _coefficients(
            current.ordered_stmt_ids, _nests(current, draft.order, {})
        )
        entry = kernel.default_entrypoint
        present = {
            statement_of[insn.id]: insn
            for insn in entry.instructions
            if insn.id in statement_of
        }
        touched = {
            stmt_id: (
                set(insn.assignee_var_names()),
                set(insn.assignee_var_names()) | set(insn.read_dependency_names()),
            )
            for stmt_id, insn in present.items()
        }
        insns = []
        for insn in entry.instructions:
            mine = statement_of.get(insn.id)
            if mine is None:
                insns.append(insn)
                continue
            kept = {other for other in insn.depends_on if other not in statement_of}
            free: set[str] = set()
            for theirs, other in present.items():
                if theirs == mine:
                    continue
                if frozenset((mine, theirs)) in joined:
                    if position[theirs] < position[mine]:
                        kept.add(other.id)
                    continue
                writes, reads = touched[mine]
                their_writes, their_reads = touched[theirs]
                if writes & their_reads or their_writes & reads:
                    free.add(other.id)
            insns.append(
                insn.copy(
                    depends_on=frozenset(kept),
                    no_sync_with=frozenset(
                        item for item in insn.no_sync_with if item[0] not in free
                    )
                    | frozenset((other, "any") for other in free),
                )
            )
        return kernel.with_kernel(entry.copy(instructions=insns))

    def fuse(
        self, *loops: Any, shift: int | Sequence[int] = 0, **spelled: Any
    ) -> Schedule:
        """Run the calls of the named loops in one loop nest, along those loops.

        Each handle names a loop of one call (or of one loop nest of a
        kernel), and the fusion fuses, in each, the loops from the
        outermost down to and including the named one, which has to be at
        the same depth in every call::

            fuse(l2p.unpack.box, l2p.reconstruct.box, l2p.evaluate.box)

        runs each box's stored coefficients, its triangle and its targets
        before the next box's. The calls run in the order the program calls
        them, so the loops are named in that order, and inside the fused
        loops each call's statements come after those of the call before it,
        so a value a later call reads in the step it is written is already
        there. After the step the handles are one loop, which every later
        step can name by any of them, and which is printed by the first.

        The step is :meth:`affine` with a map per statement that this method
        builds, and it is checked as that is. The first call's loops keep
        their names and their values; each later call's loops become the
        first's, ``shift`` steps behind the call before it::

            { flux_S0[j] -> [j]; divergence_S0[i] -> [j] : j = i + 1 }

        is ``fuse(burgers_rhs.flux.j, burgers_rhs.divergence.i, shift=1)``.
        Every other statement in those loops moves with the call whose loops
        it runs in. One shift per fused loop, outermost first, or one number
        for a single loop.

        Naming a loop above the innermost fuses only the loops down to it,
        and leaves the loops inside them one after the other, the first
        call's first. Two passes over elements, the second of which reads
        every cell of the element the first wrote, fuse on the element loop
        and no deeper::

            Schedule(weak_grad).fuse(weak_grad.along_r.e, weak_grad.along_s.e)

        runs, for each element, all of ``along_r`` and then all of
        ``along_s``; fusing both loops would read a cell of the element
        before ``along_r`` stores it, and is refused with that pair.

        The calls' loops have to be in sequence, not one inside the other.
        The fused loops are the outer loops of each call's nest, and a nest
        the lowering wrote as one domain is cut after them (see
        :func:`_cut_for`); a fusion the kernel rewrite cannot write otherwise
        leaves the casts decided and the kernel refused as unbuildable, as
        :meth:`affine` leaves a map it cannot write. A fusion that runs a
        dependence backwards is refused with the pair of instances and the
        cell between them, as every cast is, and the message names the
        fusions it checked that are accepted, by their handles: the least
        shift that runs every dependence forward, when a number per loop
        gives it, and the deepest fusion of fewer loops.

        A program's checked point (where nothing decided what a call
        requires of an array an earlier call wrote) runs before the call in a
        loop of its own, the call's ``checks``: fused with the loop that
        writes the array, ``fuse(p.reverse_quiet.i, p.gather.checks.idx)``,
        each cell is checked as it is written, and the call still runs after
        the whole check.

        loopty 0.3's spellings, calls by name and ``loops=``,
        ``fuse("unpack", "reconstruct", loops=1)``, are a ``TypeError`` that
        writes the step with handles, ``fuse(l2p.unpack.box,
        l2p.reconstruct.box)``.
        """
        if spelled or any(isinstance(item, str | Call) for item in loops):
            raise TypeError(self._fuse_spelled(loops, spelled))
        return self._fuse(loops, shift, hint=True)

    def fuse_stages(
        self,
        loops: Sequence[Any],
        *,
        shared: Sequence[Any] = (),
        memory: str = "auto",
        group_axis: int | None = 0,
        local_size: int | bool | None = None,
        alias_shared: bool = False,
    ) -> Schedule:
        """Fuse sequential stages over a shared outer loop and contract intermediates.

        A high-level wrapper over checked :meth:`fuse`, :meth:`contract`,
        :meth:`on_groups` / :meth:`parallel`, :meth:`split`, :meth:`on_items`,
        and (optionally) :meth:`alias_scratchpads` steps::

            sched = Schedule(prog, target="opencl").fuse_stages(
                (prog.s0.b, prog.s1.b, prog.s2.b),
                shared=(prog.t1, prog.t2),
                memory="local",
                group_axis=0,
                local_size=None,
                alias_shared=False,
            )

        Parameters
        ----------
        loops:
            Ordered sequence of two or more outer loop handles (one per stage)
            to fuse together via :meth:`fuse`.
        shared:
            Intermediate program arrays (or a single array handle) to contract
            along the fused outer loop(s).
        memory:
            ``"local"`` (OpenCL ``__local`` work-group scratchpads with
            verified uniform barriers), ``"private"`` (per-work-item / thread
            private storage on C or OpenCL), or ``"auto"`` (``"local"`` on
            OpenCL, ``"private"`` on C).
        group_axis:
            Outer parallel axis for the fused loop: ``0`` (default) maps to
            ``g.0`` on OpenCL or OpenMP :meth:`parallel` on C; higher integers
            map to ``g.<axis>`` on OpenCL; ``None`` leaves the fused loop
            sequential.
        local_size:
            Work-item mapping on OpenCL ``l.0``. ``None`` (default) maps each
            stage's innermost spatial loop directly to ``l.0`` when
            ``memory="local"`` and every stage has a constant-extent inner
            loop. A positive integer ``WG`` splits each stage's innermost
            spatial loop by ``WG`` and maps all inner tiles to ``l.0`` (giving
            a uniform work-group size across stages even when inner extents
            differ or are symbolic). ``False`` or ``0`` skips automatic ``l.0``
            mapping so custom :meth:`on_items` / :meth:`tag` steps can follow.
        alias_shared:
            When ``True`` on OpenCL with ``memory="local"``, alias strictly
            non-overlapping scratchpad buffers of matching dtype into shared
            ``__local`` storage via :meth:`alias_scratchpads`.
        """
        from loopy.diagnostic import StaticValueFindingError

        from loopty.storage import UnsupportedStoragePlan

        stage_loops = tuple(loops)
        if len(stage_loops) < 2:
            raise ValueError(
                "fuse_stages() requires a sequence of at least two stage loops"
            )
        if isinstance(shared, Array | Kept):
            shared_handles: tuple[Any, ...] = (shared,)
        else:
            shared_handles = tuple(shared)
        if memory not in ("auto", "local", "private"):
            raise ValueError(
                "fuse_stages() memory must be 'auto', 'local', or 'private'"
            )
        resolved_memory = (
            ("local" if self._target in _GPU_TARGETS else "private")
            if memory == "auto"
            else memory
        )
        if resolved_memory == "local" and self._target not in _GPU_TARGETS:
            raise UnsupportedStoragePlan(
                "work-group local storage requires OpenCL or CUDA"
            )
        if group_axis is not None:
            if isinstance(group_axis, bool) or not isinstance(group_axis, int):
                raise TypeError("group_axis must be a non-negative integer or None")
            if group_axis < 0:
                raise ValueError("group_axis must be non-negative")
            if self._target == "c" and group_axis != 0:
                raise ValueError(
                    "C target supports only group_axis=0 (OpenMP parallel) or None"
                )
        skip_local = local_size is False or local_size == 0
        if not skip_local and local_size is not None:
            if isinstance(local_size, bool) or not isinstance(local_size, int):
                raise TypeError(
                    "local_size must be a positive integer, None, or False"
                )
            if local_size < 1:
                raise ValueError("local_size must be positive")
            if self._target not in _GPU_TARGETS:
                raise UnsupportedStoragePlan("local_size requires OpenCL or CUDA")
        if not isinstance(alias_shared, bool):
            raise TypeError("alias_shared must be a bool")

        token = _REPLAYED_AT.set(_called_at())
        try:
            sched = self.fuse(*stage_loops)
            for arr_handle in shared_handles:
                sched = sched.contract(arr_handle, memory=resolved_memory)
            if group_axis is not None:
                if self._target in _GPU_TARGETS:
                    sched = sched.on_groups(stage_loops[0], axis=group_axis)
                else:
                    sched = sched.parallel(stage_loops[0])

            if self._target in _GPU_TARGETS and not skip_local and (
                local_size is not None or resolved_memory == "local"
            ):
                fused_iname = sched._loop(stage_loops[0], "fuse_stages")
                live_stmts = [
                    sid
                    for sid in sched._layout.stmt_ids
                    if sid not in sched._gone
                    and fused_iname in sched._layout.coords[sid]
                ]
                inner_names: list[str] = []
                all_have_inner = bool(live_stmts)
                for sid in live_stmts:
                    coords = [
                        loop
                        for loop in sched._order
                        if loop in sched._layout.coords[sid]
                    ]
                    pos = coords.index(fused_iname)
                    inner = [
                        loop
                        for loop in coords[pos + 1 :]
                        if loop not in sched._tags
                    ]
                    if not inner:
                        all_have_inner = False
                        continue
                    if inner[-1] not in inner_names:
                        inner_names.append(inner[-1])

                if local_size is not None:
                    if not all_have_inner or not inner_names:
                        raise ValueError(
                            "fuse_stages(..., local_size=...) requires an untagged "
                            "inner spatial loop in every fused stage"
                        )
                    handles = [sched._handle_of(name) for name in inner_names]
                    for h in handles:
                        sched = sched.split(h, local_size)
                    sched = sched.on_items(*(h.inner for h in handles), axis=0)
                elif (
                    all_have_inner
                    and inner_names
                    and sched._kernel is not None
                ):
                    entry = sched._kernel.default_entrypoint
                    all_const = True
                    for name in inner_names:
                        try:
                            length = entry.get_constant_iname_length(name)
                            if not isinstance(length, int) or length < 1:
                                all_const = False
                                break
                        except StaticValueFindingError:
                            all_const = False
                            break
                    if all_const:
                        handles = [sched._handle_of(name) for name in inner_names]
                        sched = sched.on_items(*handles, axis=0)

            if (
                alias_shared
                and self._target in _GPU_TARGETS
                and resolved_memory == "local"
                and len(shared_handles) >= 2
            ):
                sched = sched.alias_scratchpads(*shared_handles)
            return sched
        finally:
            _REPLAYED_AT.reset(token)

    def alias_scratchpads(self, *handles: Any) -> Schedule:
        """Alias strictly non-overlapping GPU ``__local``/``__shared__`` scratchpads.

        Scratchpad windows whose live statement intervals in the current
        schedule order are strictly disjoint (no statement reads one while
        writing or reading another) and that share the same element dtype are
        grouped onto shared work-group storage via ``loopy.alias_temporaries``
        and re-verified by the cooperative barrier checker.
        """
        from loopty.storage import UnsupportedStoragePlan

        if self._target not in _GPU_TARGETS:
            raise UnsupportedStoragePlan(
                "alias_scratchpads requires OpenCL or CUDA"
            )
        if len(handles) < 2:
            return self
        recipe = ("alias_scratchpads", tuple(handles), {})
        text = _call_text(recipe)
        if self._kernel is None:
            return self
        entry = self._kernel.default_entrypoint

        # Resolve each handle to
        # (array_name, temp_name, first_stmt_idx, last_stmt_idx, dtype).
        records_info: list[tuple[str, str, int, int, Any]] = []
        seen_arrays: set[str] = set()
        for handle in handles:
            arr = self._array(handle, text)
            if arr in seen_arrays:
                continue
            seen_arrays.add(arr)
            window = self._windows.get(arr)
            if window is None or not window.scratchpad:
                raise UnsupportedStoragePlan(
                    f"{text}: {handle!r} is not an OpenCL local scratchpad window"
                )
            temp_name = None
            for cp in reversed(self._storage_checkpoints):
                if cp.request.array == arr and cp.result.evidence is not None:
                    temp_name = cp.result.evidence.storage_name
                    break
            if temp_name is None:
                ids = self._lowering.insn_ids
                for prod in window.producers:
                    iid = ids.get(prod.id)
                    if iid in entry.id_to_insn:
                        for v in entry.id_to_insn[iid].assignee_var_names():
                            if (
                                v in entry.temporary_variables
                                and entry.temporary_variables[v].address_space
                                == lp.AddressSpace.LOCAL
                            ):
                                temp_name = v
                                break
                    if temp_name is not None:
                        break
            if temp_name is None or temp_name not in entry.temporary_variables:
                continue
            tv = entry.temporary_variables[temp_name]
            if tv.address_space != lp.AddressSpace.LOCAL:
                continue
            touches = [
                self._layout.index(stmt.id)
                for stmt in (*window.producers, *window.readers)
                if stmt.id not in self._gone
            ]
            if not touches:
                continue
            records_info.append(
                (arr, temp_name, min(touches), max(touches), tv.dtype)
            )

        def _is_inplace_boundary(
            prev_arr: str,
            prev_tname: str,
            next_arr: str,
            next_tname: str,
            stmt_idx: int,
        ) -> bool:
            """True iff ``stmt_idx`` is a single elementwise in-place handoff A -> B."""
            tv_a = entry.temporary_variables.get(prev_tname)
            tv_b = entry.temporary_variables.get(next_tname)
            if tv_a is None or tv_b is None or tv_a.shape != tv_b.shape:
                return False
            win_a = self._windows.get(prev_arr)
            win_b = self._windows.get(next_arr)
            if win_a is None or win_b is None:
                return False
            a_prods = {
                self._layout.index(s.id)
                for s in win_a.producers
                if s.id not in self._gone
            }
            b_prods = {
                self._layout.index(s.id)
                for s in win_b.producers
                if s.id not in self._gone
            }
            b_reads = {
                self._layout.index(s.id)
                for s in win_b.readers
                if s.id not in self._gone
            }
            if stmt_idx in a_prods or b_prods != {stmt_idx} or stmt_idx in b_reads:
                return False
            (b_prod_stmt,) = [s for s in win_b.producers if s.id not in self._gone]
            insn_id = self._lowering.insn_ids.get(b_prod_stmt.id)
            if insn_id not in entry.id_to_insn:
                return False
            insn = entry.id_to_insn[insn_id]
            if insn.reduction_inames():
                return False
            if not isinstance(insn.assignee, prim.Subscript):
                return False
            if (
                not isinstance(insn.assignee.aggregate, prim.Variable)
                or insn.assignee.aggregate.name != next_tname
            ):
                return False
            from loopy.symbolic import WalkMapper

            write_idx = insn.assignee.index
            found_read = False
            mismatch = False

            class _InPlaceCheck(WalkMapper):
                def map_subscript(self, expr: Any) -> None:
                    nonlocal found_read, mismatch
                    if (
                        isinstance(expr.aggregate, prim.Variable)
                        and expr.aggregate.name == prev_tname
                    ):
                        if expr.index != write_idx:
                            mismatch = True
                        else:
                            found_read = True
                        return
                    super().map_subscript(expr)

                def map_variable(self, expr: Any) -> None:
                    nonlocal mismatch
                    if expr.name == prev_tname:
                        mismatch = True

            _InPlaceCheck()(insn.expression)
            return found_read and not mismatch

        # Greedy interval coloring: alias strictly disjoint intervals (last < first)
        # or verified in-place elementwise handoffs (last == first) of matching dtype.
        records_info.sort(key=lambda item: (item[2], item[3], item[0]))
        groups: list[tuple[Any, int, bool, list[tuple[str, str]]]] = []
        for arr, tname, first, last, dtype in records_info:
            placed = False
            for idx_g, (g_dtype, g_last, g_inplace, members) in enumerate(groups):
                if g_dtype != dtype:
                    continue
                if g_last < first:
                    members.append((arr, tname))
                    groups[idx_g] = (g_dtype, last, g_inplace, members)
                    placed = True
                    break
                if g_last == first and _is_inplace_boundary(
                    members[-1][0], members[-1][1], arr, tname, first
                ):
                    members.append((arr, tname))
                    groups[idx_g] = (g_dtype, last, True, members)
                    placed = True
                    break
            if not placed:
                groups.append((dtype, last, False, [(arr, tname)]))

        alias_groups = [
            (members, inplace) for _, _, inplace, members in groups if len(members) >= 2
        ]
        if not alias_groups:
            return self

        draft = self._draft()
        assert draft.kernel is not None
        from pytools import UniqueNameGenerator

        cur_entry = draft.kernel.default_entrypoint
        vng = UniqueNameGenerator(
            cur_entry.all_variable_names()
            | {
                tv.base_storage
                for tv in cur_entry.temporary_variables.values()
                if tv.base_storage is not None
            }
        )
        new_tvs = dict(cur_entry.temporary_variables)
        for members, inplace in alias_groups:
            base_name = vng(f"{members[0][0]}_shared")
            for _, tname in members:
                tv = new_tvs[tname]
                new_tvs[tname] = tv.copy(
                    base_storage=base_name,
                    _base_storage_access_may_be_aliasing=inplace,
                )
        draft.kernel = draft.kernel.with_kernel(
            cur_entry.copy(temporary_variables=new_tvs)
        )
        alloc_fn = getattr(lp, "allocate_temporaries_for_base_storage", None)
        if alloc_fn is None:
            import loopy.transform.data as lp_data

            alloc_fn = getattr(lp_data, "allocate_temporaries_for_base_storage", None)
        if alloc_fn is not None:
            from loopty.isl_reading import declining

            with declining():
                inferred = lp.infer_unknown_types(
                    draft.kernel, expect_completion=False
                )
            draft.kernel = alloc_fn(inferred)
        return self._commit_storage(draft, text, recipe, [])

    def _fuse_spelled(self, items: Sequence[Any], spelled: Mapping[str, Any]) -> str:
        """Why 0.3's ``fuse("unpack", "reconstruct", loops=1)`` is refused.

        A call, by its name or its handle, is fused down to its innermost
        loop every call named has, or to its ``loops``-th, and each loop is
        written by its handle.
        """
        unknown = [name for name in spelled if name != "loops"]
        if unknown:
            return f"fuse() got an unexpected keyword argument {unknown[0]!r}"
        depth = spelled.get("loops")
        nests = [self._nest_of(item) for item in items]
        written = ""
        if items and all(nests):
            count = depth if isinstance(depth, int) else min(len(n) for n in nests)
            if 1 <= count <= min(len(nest) for nest in nests):
                handles = [repr(self._handle_of(nest[count - 1])) for nest in nests]
                written = f"fuse({', '.join(handles)})"
        bad = next((item for item in items if isinstance(item, str | Call)), None)
        if bad is None:
            head = (
                "fuse() takes no loops=: it fuses each call's loops down to the loop "
                "named of it"
            )
        else:
            given = (
                f"the string {bad!r}" if isinstance(bad, str) else f"the call {bad!r}"
            )
            head = (
                "fuse() takes a loop handle of each call, the loop it fuses down to, "
                f"not {given}"
            )
        if written:
            return f"{head}: write {written}"
        example = self._an_example("loop")
        return f"{head}, such as {example}" if example else head

    def _nest_of(self, item: Any) -> list[str]:
        """The loops around every statement of a call or of a loop, outermost first.

        ``item`` is a loop handle, a call's handle, or a call by the name of
        its kernel or its label, as 0.3 named one; ``[]`` for anything else.
        """
        stmts: list[str] = []
        if isinstance(item, Loop):
            try:
                stmts = self._fused_side(self._loop(item, "fuse()"))
            except (TypeError, ValueError):
                return []
        else:
            labels: tuple[str, ...] | None = None
            if isinstance(item, Call) and item.root is self._handles.root:
                labels = item._labels
            elif isinstance(item, str):
                index = self._handles
                sites = [
                    site
                    for site in index.sites
                    if site[-1] == item
                    or (
                        index.sites[site].kernel == item
                        and len(index.calls.get(site[:-1], {}).get(item, ())) == 1
                    )
                ]
                labels = sites[0] if len(sites) == 1 else None
            if labels is None:
                return []
            calls = {(scope.call,): scope.statements for scope in self._term.scopes}
            for call in self._term.calls:
                calls.setdefault((*call.within, call.label), call.statements)
            stmts = [
                stmt_id
                for stmt_id in calls.get(labels, ())
                if stmt_id not in self._gone
            ]
        nests = [
            [loop for loop in self._order if loop in self._layout.coords[stmt_id]]
            for stmt_id in stmts
        ]
        common: list[str] = []
        for loops in zip(*nests, strict=False):
            if any(loop != loops[0] for loop in loops):
                break
            common.append(loops[0])
        return common if nests else []

    def _fuse(
        self,
        handles: Sequence[Any],
        shift: int | Sequence[int],
        hint: bool,
    ) -> Schedule:
        """:meth:`fuse`, with ``hint`` saying whether a refusal names a fix."""
        given = shift if isinstance(shift, int) else tuple(shift)
        options = [f"shift={given!r}"] if given else []
        text = f"fuse({', '.join([*(repr(h) for h in handles), *options])})"
        kwargs: dict[str, Any] = {"shift": given} if given else {}
        recipe = ("fuse", tuple(handles), kwargs)
        if len(handles) < 2:
            raise ValueError(
                f"{text}: a fusion names a loop of each of two calls or more, the "
                "loop each is fused down to"
            )
        named = [self._loop(handle, text) for handle in handles]
        for handle, name in zip(handles, named, strict=True):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {handle!r} is a loop of a sum, which runs inside one "
                    "instance of its statement; a fusion fuses loops of statements"
                )
        sides = [self._fused_side(name) for name in named]
        nests = [
            self._fused_nest(side, name, handle, text)
            for side, name, handle in zip(sides, named, handles, strict=True)
        ]
        depths = [len(nest) for nest in nests]
        if len(set(depths)) > 1:
            listed = _joined(
                f"{handle!r} at depth {depth}"
                for handle, depth in zip(handles, depths, strict=True)
            )
            raise ValueError(
                f"{text}: a fusion fuses each call's loops down to the loop named, "
                f"at one depth in every call, and the loops named are {listed}"
            )
        depth = depths[0]
        prefix_len = 0
        while prefix_len < depth and len({nest[prefix_len] for nest in nests}) == 1:
            prefix_len += 1
        if prefix_len == depth:
            raise ValueError(
                f"{text}: {handles[0]!r} and {handles[1]!r} run in one "
                f"loop already, {self._shown(nests[0][0])}"
            )
        suffixes = [nest[prefix_len:] for nest in nests]
        suffix_depth = depth - prefix_len
        for k in range(1, len(handles)):
            for j in range(k):
                common = sorted(set(sides[j]) & set(sides[k]))
                shared = [name for name in suffixes[j] if name in suffixes[k]]
                if common or shared:
                    loop = shared[0] if shared else named[k]
                    raise ValueError(
                        f"{text}: {handles[j]!r} and {handles[k]!r} run in one "
                        f"loop already, {self._shown(loop)}"
                    )
        position = self._layout.index
        for k in range(1, len(handles)):
            if max(position(s) for s in sides[k - 1]) > min(
                position(s) for s in sides[k]
            ):
                raise ValueError(
                    f"{text}: {handles[k]!r} runs before {handles[k - 1]!r} in "
                    f"{self._handles.name}; name the loops in the order their "
                    "calls run"
                )
        shifts = _shifts(given, suffix_depth, text)
        first = suffixes[0]
        identity = _reindexing(
            first, first, [f"b{k} = a{k}" for k in range(suffix_depth)]
        )
        maps = [identity]
        for k, suffix in enumerate(suffixes[1:], start=1):
            maps.append(
                _reindexing(
                    suffix,
                    first,
                    [f"b{j} = a{j} + ({k * shifts[j]})" for j in range(suffix_depth)],
                )
            )
        pieces: dict[str, isl.Map] = {}
        for stmt_id, coords in self._layout.coords.items():
            if stmt_id in self._gone:
                continue
            for suffix, piece in zip(suffixes, maps, strict=True):
                if set(coords) & set(suffix):
                    pieces[stmt_id] = piece
                    break
        renamed = {
            suffix[j]: first[j]
            for suffix in suffixes[1:]
            for j in range(suffix_depth)
        }
        try:
            return self._moved(identity, pieces, text, recipe, renamed=renamed)
        except IllegalCast as exc:
            if not hint or exc.fact is None or exc.fact.kind != "monotone":
                raise
            accepted = self._accepted_fusions(sides, suffixes, shifts)
            checked = self._fused_check(handles, exc.witness)
            if not accepted and checked is None:
                raise
            fixes = []
            if accepted:
                fixes.append(
                    f"{accepted[0]} runs every dependence between them "
                    + (
                        "forward"
                        if len(accepted) == 1
                        else f"forward, and so does {accepted[1]}"
                    )
                )
            if checked is not None:
                fixes.append(checked)
            message = f"{exc.summary}; " + "; ".join(fixes)
            provenance = {**exc.fact.provenance, "reason": message}
            fact = dataclasses.replace(exc.fact, provenance=provenance)
            raise IllegalCast(
                message,
                witness=exc.witness,
                fact=fact,
                instances=exc.instances,
                fix="; ".join(fixes),
            ) from None

    def _fused_check(self, handles: Sequence[Any], witness: Any) -> str | None:
        """The fusion of a checked point that a refused fusion ran past, or ``None``.

        Where the program checks, between two calls, what the second requires
        of an array the first wrote, the second reads the check's flag, so it
        runs after the whole check and fusing the two calls is refused with
        that read. The check itself fuses with the first call's loop,
        ``fuse(p.reverse_quiet.i, p.gather.checks.idx)``, checking each cell
        as it is written; it is named when the checker accepts it.
        """
        if (
            not witness
            or not isinstance(witness, tuple)
            or len(witness) != 3
            or not isinstance(witness[0], tuple)
            or len(witness[0]) != 2
            or not isinstance(witness[0][0], str)
        ):
            return None
        (source_id, _coords), _sink, _sizes = witness
        found = self._handles.check_stmts.get(source_id)
        if found is None:
            return None
        inames = self._term.stmt(source_id).inames
        loops = [
            binder for binder in self._handles.check_binders if binder.name in inames
        ]
        for producer in handles:
            try:
                name = self._loop(producer, "fuse()")
                depth = len(
                    self._fused_nest(self._fused_side(name), name, producer, "fuse()")
                )
            except (TypeError, ValueError):
                continue
            if depth > len(loops):
                continue
            check = Loop(self._handles, loops[depth - 1])
            try:
                self._fuse([producer, check], 0, hint=False)
            except (IllegalCast, ValueError):
                continue
            return (
                f"fuse({producer!r}, {check!r}) runs the check in {producer!r}, "
                "each cell as it is written"
            )
        return None

    def _accepted_fusions(
        self,
        sides: Sequence[Sequence[str]],
        nests: Sequence[Sequence[str]],
        shifts: tuple[int, ...],
    ) -> list[str]:
        """The fusions of a refused one that the checker accepts, as written.

        First the same loops at the least shift per loop that runs the
        dependences between each two calls forward, when there is one (see
        :meth:`_least_shift`); then the deepest fusion of fewer loops, at no
        shift, or at its own least shift. Each is checked before it is named,
        by the handles of the loops it fuses down to.
        """
        depth = len(nests[0])
        out: list[str] = []

        def handles_at(count: int) -> list[Loop]:
            return [self._handle_of(nest[count - 1]) for nest in nests]

        def accepted(shift: tuple[int, ...], count: int) -> bool:
            value: int | tuple[int, ...] = shift[0] if len(shift) == 1 else shift
            try:
                self._fuse(handles_at(count), value, hint=False)
            except (IllegalCast, ValueError):
                return False
            return True

        def written(shift: tuple[int, ...], count: int) -> str:
            options = [repr(handle) for handle in handles_at(count)]
            if any(shift):
                value = shift[0] if len(shift) == 1 else shift
                options.append(f"shift={value!r}")
            return f"fuse({', '.join(options)})"

        def least(count: int) -> tuple[int, ...] | None:
            found = [0] * count
            for k in range(1, len(nests)):
                pair = self._least_shift(
                    sides[k - 1], sides[k], nests[k - 1][:count], nests[k][:count]
                )
                if pair is None:
                    return None
                found = [max(a, b) for a, b in zip(found, pair, strict=True)]
            return tuple(found)

        smallest = least(depth)
        if smallest is not None and smallest != shifts and accepted(smallest, depth):
            out.append(written(smallest, depth))
        for count in range(depth - 1, 0, -1):
            candidates = [(0,) * count]
            fewer = least(count)
            if fewer is not None and any(fewer):
                candidates.append(fewer)
            found = next(
                (shift for shift in candidates if accepted(shift, count)), None
            )
            if found is not None:
                out.append(written(found, count))
                break
        return out

    def _handle_of(self, name: str) -> Loop:
        """The handle a loop of the kernel is printed by (see :meth:`_shown`)."""
        best = None
        for key, names in self._loops.items():
            if not isinstance(names, tuple) or name not in names:
                continue
            binder, made, part = key
            own = (made if binder is None else binder.name) == name and not part
            if best is None or (own and not best[0]):
                best = (own, key)
        if best is None:
            raise ValueError(f"{name} is no loop of the source of {self!r}")
        binder, made, part = best[1]
        return Loop(self._handles, binder, part, made)

    def beside(self, *loops: Any, share: Sequence[int] | None = None) -> Schedule:
        """Run independent calls at once, on separate work groups of one launch.

        Each handle names the outermost loop of one call (or of one loop nest
        of a kernel): the loop over its pieces of work. The step runs every
        piece of every call in one launch, and each work group runs pieces of
        one call only::

            s.beside(k.twice.i, k.bump.r, share=(5, 3))

        reads "run the rows of ``twice`` beside the rows of ``bump`` in one
        launch, five groups of ``twice`` for every three groups of ``bump``".
        ``share`` gives each call's number of groups in every round of
        ``sum(share)`` consecutive groups; one each when it is left out. The
        groups of one round are next to each other in the launch, so the calls'
        groups are mixed through the whole launch and run on the device side
        by side: one call can fill what the other leaves idle. Two calls each
        put on a group axis of their own, or launched one after the other, do
        not mix this way.

        The step is a map per statement, checked as :meth:`affine` checks
        one, onto two new loops that it puts on the launch grid: ``slot`` on
        group axis 0, the group's place in its round, and ``block`` on group
        axis 1, the round. The ``k``-th call's piece ``i`` runs in round
        ``i // share[k]`` at slot ``offset + i % share[k]``, where ``offset``
        is the sum of the shares before it. The steps after it name the two
        loops ``s.loops.block`` and ``s.loops.slot``, and the inner loops of
        each call as before (put them on work items with :meth:`on_items`).

        Three facts are recorded, besides the cast's:

        * ``independent``: no cell one of the calls writes is read or written
          by another, decided by isl over the dependences of the program.
          Then every interleaving of their pieces computes what the program
          computes. A dependence between two of them refuses the step with
          the pair of instances and the cell, as a cast is refused.
        * ``placement``: every group runs pieces of exactly one call, chosen
          by its group index alone: the calls' slots are disjoint ranges of
          one round. So every barrier inside a call is reached by its whole
          group, and a call's pieces never share a group with another's.
        * the cast's ``bijective`` fact: each call's pieces go to their
          slots one for one.

        A loop that is not the outermost of its call's statements, a loop of
        a sum, a loop that carries a tag already (``beside`` puts the loops
        on the groups itself), two loops that run in one loop already, a
        share that is not a positive integer per loop, and a target that
        has no work groups (C) are each refused with a ``ValueError``.
        The calls' work items are not changed: the launch's group is as
        large as the larger call's along each local axis, and the smaller
        call's statements run on the work items their own loops cover. Every
        call needs a loop of its own on each local axis the launch uses;
        loopy runs every instruction on every hardware axis of the kernel, so
        a call with none there is reported unbuildable, with that reason.
        """
        given = tuple(share) if share is not None else (1,) * len(loops)
        options = [f"share={given!r}"] if share is not None else []
        text = f"beside({', '.join([*(repr(h) for h in loops), *options])})"
        recipe = ("beside", tuple(loops), {"share": given} if share is not None else {})
        if len(loops) < 2:
            raise ValueError(
                f"{text}: beside places the loops of two calls or more, the "
                "outermost loop of each"
            )
        if len(given) != len(loops):
            raise ValueError(
                f"{text}: share gives one number per loop, {len(loops)} here, "
                f"not {len(given)}"
            )
        for number in given:
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError(
                    f"{text}: a share is a positive number of groups, not {number!r}"
                )
        if self._target in _C_TARGETS:
            raise ValueError(
                f"{text}: the C target runs no work groups; write the schedule for "
                "a device target, Schedule(..., target='opencl')"
            )
        named = [self._loop(handle, text) for handle in loops]
        for handle, name in zip(loops, named, strict=True):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {handle!r} is a loop of a sum, which runs inside one "
                    "instance of its statement; beside places loops of statements"
                )
        if len(set(named)) < len(named):
            raise ValueError(f"{text}: a loop is named twice")
        tagged = [handle for handle, name in zip(loops, named, strict=True)
                  if name in self._tags]
        if tagged:
            raise ValueError(
                f"{text}: {tagged[0]!r} carries a tag already; beside puts the "
                "loops on the work groups itself, so place the loops beside each "
                "other before tagging them"
            )
        sides = [self._fused_side(name) for name in named]
        for side, name, handle in zip(sides, named, loops, strict=True):
            nest = self._fused_nest(side, name, handle, text)
            if len(nest) != 1:
                raise ValueError(
                    f"{text}: {handle!r} runs inside {self._shown(nest[0])}; beside "
                    "places the outermost loop of each call, its loop over pieces "
                    "of work"
                )
        for k in range(1, len(sides)):
            for j in range(k):
                if set(sides[j]) & set(sides[k]):
                    raise ValueError(
                        f"{text}: {loops[j]!r} and {loops[k]!r} run in one loop "
                        "already"
                    )
        independent = self._beside_independent(sides, loops, text, recipe)

        draft = self._draft()
        taken = (
            set(draft.order)
            | set(draft.reductions)
            | set(self._params)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
        )
        entry = self._lowering.kernel.default_entrypoint
        taken |= set(entry.all_variable_names())

        def fresh(base: str) -> str:
            name = base
            while name in taken:
                name += "_"
            taken.add(name)
            return name

        block, slot = fresh("block"), fresh("slot")
        rounds = sum(given)
        maps = []
        offset = 0
        for name, number in zip(named, given, strict=True):
            maps.append(
                _reindexing(
                    (name,),
                    (block, slot),
                    [
                        f"a0 = {number} * b0 + b1 - {offset}",
                        f"{offset} <= b1 < {offset + number}",
                    ],
                )
            )
            offset += number
        pieces: dict[str, isl.Map] = {}
        for side, piece in zip(sides, maps, strict=True):
            for stmt_id in side:
                pieces[stmt_id] = piece
        slots = []
        offset = 0
        for handle, number in zip(loops, given, strict=True):
            slots.append(f"{handle!r} at slots {offset} to {offset + number - 1}")
            offset += number
        placement = self._fact(
            "placement",
            f"each work group after {text} runs pieces of one call only, chosen "
            "by its group index: in every round of "
            f"{rounds} consecutive groups, " + _joined(slots, "and"),
            status="decided",
            witness=None,
            detail="the calls' slots are disjoint ranges of a round by "
            "construction, and each call's map onto its slots is one for one "
            "(the bijective fact of this step)",
            step=recipe,
        )

        mapping = maps[0]
        self._reindex_into(draft, mapping, text, pieces)
        inputs = _taken_loops(pieces.values(), draft.order)
        draft.made.extend([block, slot])
        positions = sorted(draft.order.index(name) for name in inputs)
        kept = [name for name in draft.order if name not in inputs]
        first = positions[0]
        draft.order = [*kept[:first], block, slot, *kept[first:]]
        self._affine_into(draft, mapping, pieces)
        draft.kernel = self._ordered_by_dependences(draft)
        placed = {slot: "g.0", block: "g.1"}
        draft.tags.update(placed)
        zeros = _zeros_tags(draft, self._term, self._lowering.insn_ids)
        draft.tags.update(zeros)
        draft.kernel = _transformed(draft.kernel, lp.tag_inames, {**placed, **zeros})
        draft.kernel = _transformed(
            draft.kernel, _replicate_row_lengths, self._lowering.row_length_inits
        )
        return self._commit(draft, text, recipe, leading=(independent, placement))

    def _beside_independent(
        self,
        sides: Sequence[Sequence[str]],
        loops: Sequence[Any],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> Any:
        """The ``independent`` fact of :meth:`beside`, or its refusal.

        ``sides`` are the statements of each call. Every dependence of the
        program (a read after a write, a write after a read or a write, and a
        pair of updates of one cell) that joins statements of two different
        calls refuses the step, with a pair of instances isl gives and the
        cell they share; none, and the calls touch no cell another writes.
        """
        part = {stmt_id: k for k, side in enumerate(sides) for stmt_id in side}
        checked = 0
        for dep in (*self._deps, *self._updates):
            first, second = part.get(dep.source), part.get(dep.sink)
            if first is None or second is None:
                continue
            checked += 1
            if first == second:
                continue
            witness = self._pair_in(dep.relation)
            source_verb, sink_verb = dep.verbs()
            cell = self._shown_array(dep.array)
            if witness:
                (_source, source_coords), _sink, params = witness
                cell, _at, _note = self._cell_and_sizes(
                    dep, source_coords, params, None
                )
            message = (
                f"{text} illegal: {loops[first]!r} {source_verb} "
                f"{cell}, which {loops[second]!r} "
                f"{'reads' if sink_verb == 'read' else 'writes'}; calls placed "
                "beside each other run in no order, so they may not touch a cell "
                "another of them writes"
            )
            if witness:
                (s_id, s_at), (t_id, t_at), _params = witness
                message += f" (for example {s_id} at {s_at} and {t_id} at {t_at})"
            fact = self._fact(
                "independent",
                f"the calls placed by {text} touch no cell another of them writes",
                status="refuted",
                witness=witness,
                detail=f"a {dep.kind} dependence on {dep.array} joins two of them",
                step=recipe,
                reason=message,
            )
            raise IllegalCast(
                message,
                witness=witness,
                fact=fact,
                instances=self._witnessed(witness),
            )
        return self._fact(
            "independent",
            f"the calls placed by {text} touch no cell another of them writes",
            status="decided",
            witness=None,
            detail=f"no dependence of the program joins two of them ({checked} "
            "dependences of theirs checked)",
            step=recipe,
        )

    def _fused_side(self, name: str) -> list[str]:
        """The statements that run in a loop, in term order, which :meth:`fuse` moves.

        Those a substitution took out run no more, and are left out.
        """
        return [
            stmt_id
            for stmt_id in self._layout.stmt_ids
            if stmt_id not in self._gone and name in self._layout.coords[stmt_id]
        ]

    def _fused_nest(
        self, stmts: Sequence[str], name: str, handle: Any, text: str
    ) -> tuple[str, ...]:
        """The loops from the outermost down to ``name``, around every statement."""
        nests = [
            [loop for loop in self._order if loop in self._layout.coords[stmt_id]]
            for stmt_id in stmts
        ]
        if not nests:
            raise ValueError(f"{text}: no statement runs in {handle!r}")
        prefixes = {tuple(nest[: nest.index(name) + 1]) for nest in nests}
        if len(prefixes) > 1:
            raise ValueError(
                f"{text}: the statements in {handle!r} run in different loops "
                "around it, and a fusion moves the loops around them"
            )
        return next(iter(prefixes))

    def _least_shift(
        self,
        first: Sequence[str],
        second: Sequence[str],
        mine: Sequence[str],
        theirs: Sequence[str],
    ) -> tuple[int, ...] | None:
        """The least shift per loop that runs the dependences of two sides forward.

        For each fused loop, the largest distance, the producer's value less
        the consumer's, over the dependences from a statement of ``first`` to
        one of ``second``, at the loops as they are now; ``None`` when one of
        them is not a number for every value of the sizes. Each loop is asked
        on its own, which is enough for a shift to be legal for these
        dependences, and :meth:`fuse` asks the checker before it names one.
        """
        layout = self._layout
        width = layout.width + 1
        source = ", ".join(f"a{k}" for k in range(width))
        target = ", ".join(f"b{k}" for k in range(width))
        least: list[int] = []
        for mine_loop, their_loop in zip(mine, theirs, strict=True):
            best: int | None = None
            for dep in self._deps:
                if dep.source not in first or dep.sink not in second:
                    continue
                relation = dep.relation.apply_domain(self._reindex).apply_range(
                    self._reindex
                )
                a = layout.coords[dep.source].index(mine_loop) + 1
                b = layout.coords[dep.sink].index(their_loop) + 1
                distance = isl.Map(
                    f"{{ [{source}, {target}] -> [d] : d = a{a} - b{b} }}"
                ).align_params(relation.get_space())
                values = relation.wrap().flatten().apply(distance)
                if values.is_empty():
                    continue
                for _piece, value in values.dim_max(0).get_pieces():
                    if not value.is_cst():
                        return None
                    found = value.get_constant_val().to_python()
                    best = found if best is None else max(best, found)
            least.append(0 if best is None else int(best))
        return tuple(least)

    def _statements_named(self, pieces: Mapping[str, isl.Map]) -> dict[str, isl.Map]:
        """The maps per statement of :meth:`affine`, by statement id.

        A tuple name that is a statement's id names it. One that is not is
        read as a statement's id spelled as an isl name, every character other
        than a letter, a digit or an underscore written ``_`` (``flux_S0`` for
        the program statement ``flux.S0``). That is the id of the statement's
        instruction in the lowered kernel, and loopy refuses two instructions
        of one id, so in a term that lowers the spelling names one statement.
        A name that is neither is passed on as it is, and refused as not a
        statement of the kernel (:meth:`_check_pieces`).
        """
        spelled = {insn: stmt_id for stmt_id, insn in self._lowering.insn_ids.items()}
        ids = {stmt.id for stmt in self._term.stmts}
        # isl reads no id that differs from its spelling, so no two names
        # given here are one statement's.
        return {
            name if name in ids else spelled.get(name, name): piece
            for name, piece in pieces.items()
        }

    def _spelling_hint(self, mapping: Any) -> str | None:
        """What to write for a statement whose id isl cannot read, if one is.

        For the text of a map that isl refused, when the text names a
        statement of the term by an id that is not an isl name, as a
        program's statement ids are (``flux.S0``).
        """
        if not isinstance(mapping, str):
            return None
        named = [
            stmt.id
            for stmt in self._term.stmts
            if _sanitize(stmt.id) != stmt.id and f"{stmt.id}[" in mapping
        ]
        if not named:
            return None
        spellings = ", ".join(f"{stmt_id} as {_sanitize(stmt_id)}" for stmt_id in named)
        return (
            "A statement whose id isl cannot read as a tuple name is named with "
            "every character other than a letter, a digit or an underscore "
            f"spelled _: {spellings}"
        )

    def _affine_into(
        self,
        draft: _Draft,
        mapping: isl.Map,
        pieces: Mapping[str, isl.Map] | None = None,
    ) -> None:
        """Rewrite the draft's kernel along ``mapping``, or record why not.

        ``pieces`` is a map per statement, by statement id, as
        :meth:`_reindex_into` takes it; the rewrite is told them by the
        instruction each statement lowered to.
        """
        if draft.kernel is None:
            return
        if pieces is not None:
            ids = self._lowering.insn_ids
            pieces = {ids[stmt_id]: piece for stmt_id, piece in pieces.items()}
        kernel, reason = _affine_kernel(
            draft.kernel, mapping, pieces, self._term.sizes
        )
        if reason is None:
            draft.kernel = kernel
        else:
            draft.kernel = None
            draft.unbuildable = reason

    def pack(self, *handles: Any) -> Schedule:
        """Store arrays over a polyhedral domain packed, a row at a time.

        An array over ``Where[...]``, ``Sigma[...]`` or a union is boxed unless
        a schedule says otherwise: the box of its binders, with the cells
        outside the domain wasted. Packed, its cells are kept in lexicographic
        order and ``L[i, j]`` is read through a table of row starts,
        ``L[off_L[i] + j]`` (see :mod:`loopty.domain`), which the executor
        computes from the domain and passes in.

        Not a cast: no instance moves, the facts are about cells and not
        about where they are kept, and the step emits none. The schedule is
        lowered again from its kernel with the arrays packed, and every step
        so far is replayed, so each one is checked again against the kernel
        that stores them so. A domain with a row that is not an interval
        cannot be packed and is refused when it is lowered.
        """
        text = f"pack({', '.join(repr(handle) for handle in handles)})"
        if not handles:
            raise ValueError("pack() names the arrays to store packed")
        arrays = [self._array(handle, text) for handle in handles]
        for handle, name in zip(handles, arrays, strict=True):
            if name not in self._lowering.storage:
                raise ValueError(
                    f"{text}: {handle!r} is not an array over a Where, Sigma or "
                    f"union domain of {self._handles.name}, and a dense or "
                    "ragged array is stored one way"
                )
        layouts = {**self._layouts, **dict.fromkeys(arrays, "packed")}
        out = Schedule(
            self._source, target=self._target, sizes=self._sizes, _layouts=layouts
        )
        out._made_at = self._made_at
        out = _replaying(out, self._steps, self._steps_at)
        out = out._clone()
        out._steps = (*out._steps, ("pack", tuple(handles), {}))
        out._steps_at = (*out._steps_at, _called_at())
        out._history = (*out._history, text)
        out._examples = None if self._examples is None else dict(self._examples)
        return out

    def substitute(self, handle: Any) -> Schedule:
        """Compute an array the program makes where it is read, and store none of it.

        A table :meth:`precompute` made is computed where it is read again,
        the converse step: each read of it replaced by what its fill
        stores, and the fill and the table taken out. A term step, before
        any cast, with a row of its own (:class:`loopty.precompute.RecomputeRows`).
        What follows is the substitution of an array a program makes.

        ``f = Arr.zeros_like(u)`` in a program is a temporary of its kernel
        (:mod:`loopty.compose`), stored in full between the call that writes
        it and the calls that read it. When one statement writes it, one
        value per cell at the cell its loop variables name (``f[j] = 0.5 *
        u[j] * u[j]``), every read ``f[i + 1]`` can be that value instead,
        computed where it is read: ``0.5 * u[i + 1] * u[i + 1]``. The kernel
        is rewritten with loopy's own ``assignment_to_subst``, which turns the
        statement into a substitution rule and drops it and the temporary,
        once the statement that zeroes the array where the program made it
        is dropped too. Each read gets the value converted to the array's
        element type, as storing it converted it (a ``float32`` array rounds
        what it stores; see :func:`_substituted_kernel`).

        That is a storage decision and not a reordering, and it is legal when
        three things hold, each asked before anything is rewritten:

        * the array is the program's own, which no caller sees, and one
          statement writes it besides the zeros: a ``ValueError`` names what
          stands in the way otherwise, as it does a statement that is not
          pointwise (a cell other than its loop variables, each once, a sum,
          a guard isl cannot state, a read of the array itself);
        * every cell of the array any statement reads, that statement wrote
          before the read, so no read sees the zeros: the ``definedness``
          fact, decided by isl, or refuted with the cell, and the read, that
          shows otherwise, or assumed, and refused all the same, where a read
          cannot be listed. That is a stricter claim than the program's own
          ``definedness`` fact, which counts the zeros the array was made
          with as stored (:func:`loopty.typing.definedness_facts`): a
          program may read them as padding, and once the array is computed
          where it is read there are none;
        * nothing writes what the statement read between its run and a
          read of what it stored, in the order the schedule has now: each
          dependence of the statement's reads is carried over to the reads
          that compute it again, and the order has to run every one of them
          forward, which is the ``monotone`` fact, refuted with the pair of
          instances and the cell between them, as every cast is.

        The statements it no longer runs have no instances left, and the
        loops only they ran in are no loops of the schedule, so no later step
        can name them, and every later step is checked against the
        dependences of the program as it now runs: the reads of the array are
        gone, and the reads that replace them are there. The kernel's
        instructions are ordered by those too
        (:meth:`_ordered_by_dependences`). Through two dense floating-point
        intermediates, the reads carry the original producers' versions all
        the way to their final consumers. Each stored conversion is retained
        in the independently checked expanded kernel. The wider case of
        read-only inputs also applies to grudge's ``v.n`` from the normals,
        read by the flux and then the lift in ``examples/advection.py``.
        Keeping an array in the
        window of cells that are live at once (:meth:`contract`) is the other
        way of storing it less, and an array is stored one way or the other.
        """
        found = self._precomputed(handle)
        if found is not None:
            return self._recompute(handle, *found)
        text = f"substitute({handle!r})"
        recipe = ("substitute", (handle,), {})
        array = self._array(handle, text)
        term = self._term
        name = self._handles.name
        if array not in dict(term.temporaries) or array in dict(term.checks):
            what = (
                f"a parameter of {name}, which its caller passes and sees"
                if array in term.param_names
                else f"the flag of a checked point of {name}"
                if array in dict(term.checks)
                else f"no array of {name}"
            )
            raise ValueError(
                f"{text}: {handle!r} is {what}, and only an array the program "
                "makes with Arr.zeros_like or Arr.zeros is its own to store or not"
            )
        if array in self._substituted:
            raise ValueError(f"{text}: {handle!r} is substituted already")
        if array in self._windows:
            raise ValueError(
                f"{text}: {handle!r} is kept in a window, "
                f"{self._windows[array].placement}, and a window is computed once"
            )
        zeros = f"{array}.zeros"
        writers = [stmt for stmt in term.stmts if stmt.assignee.array == array]
        producers = [stmt for stmt in writers if stmt.id != zeros]
        if len(producers) != 1:
            which = (
                self._stmts_shown((stmt.id for stmt in producers), "and")
                if producers
                else "no statement"
            )
            raise ValueError(
                f"{text}: {handle!r} is written by {which}, and a substitution "
                "computes the value of the one statement that stores it"
            )
        (producer,) = producers
        why = _not_pointwise(producer, array, term, self._statement_names())
        if why is not None:
            raise ValueError(f"{text}: {why}")
        # The reads of the producer move to the readers, and a window is
        # decided over the reads where they are made (#229).
        windowed = sorted(
            {
                name
                for kind, name, _indices, _part in _accesses(producer, term)
                if kind == "read" and name in self._windows
            }
        )
        if windowed:
            # Rebuild an immediately preceding modulo window over the reads
            # this substitution actually moves. Keep its original placement,
            # including an inferred one-cell window which may now be unsafe.
            if len(windowed) == 1 and self._steps[-1][0] == "contract":
                from loopty.storage_evidence import StorageOracle

                if self._storage_checkpoints:
                    checkpoint = self._storage_checkpoints[-1]
                    check = StorageOracle().establish(checkpoint.fact(self))
                    if (
                        checkpoint.request.array == windowed[0]
                        and checkpoint.result.evidence is not None
                        and check.status.value == "decided"
                    ):
                        prior = checkpoint.input_schedule
                        kept = self._steps[-1][1][0]
                        options = dict(self._steps[-1][2], registers=False)
                        return prior.substitute(handle).contract(
                            kept, checkpoint.request.placement, **options
                        )
            placement = self._windows[windowed[0]].placement
            kept = self._shown_array(windowed[0])
            raise ValueError(
                f"{text}: {self._stmts_shown([producer.id])} computes {handle!r} "
                f"from {kept}, which is kept in a window, {placement}, so "
                f"computing {handle!r} where it is read would read {kept} where "
                f"its slot may hold another cell; keep {kept} in a window or "
                f"compute {handle!r} where it is read, not both"
            )
        readers = [
            stmt
            for stmt in term.stmts
            if stmt not in writers
            and any(
                kind == "read" and name == array
                for kind, name, _indices, _part in _accesses(stmt, term)
            )
        ]
        if not readers:
            raise ValueError(
                f"{text}: nothing in {self._handles.name} reads {handle!r}"
            )
        # The dependences carried over are those of what the producer reads,
        # at the instances that read the array; a statement an earlier
        # substitution took out reads nothing, and an array it computes is
        # read through what its own producer reads. Both are refused.
        taken = [stmt.id for stmt in readers if stmt.id in self._gone]
        # Through an array computed where it is read from arrays nothing in
        # the term writes, there is nothing to carry over: its value at a
        # cell is the same wherever it is computed.
        through = sorted(
            {
                name
                for kind, name, _indices, _part in _accesses(producer, term)
                if kind == "read"
                and name in self._substituted
                and not self._computed_from_inputs(name)
            }
        )
        names = {
            name
            for kind, name, _indices, _part in _accesses(producer, term)
            if kind == "read" and name in self._substituted
        }
        composed = False
        if (taken or names) and len(self._substituted) == 1:
            from loopty.storage_input import (
                UnsupportedInput,
                check_substituted_kernel,
                composed_source,
            )

            try:
                check_substituted_kernel(self)
            except UnsupportedInput:
                # The previous read-only shortcut has no writable operands
                # whose versions could move. Keep it for its wider inputs.
                if taken or through:
                    raise
            else:
                if names and self._steps[-1][0] == "substitute":
                    # Resolve the downstream producer first. Then all of its
                    # consumers explicitly read the upstream producer, whose
                    # original instance is the version each must see.
                    previous = self._substitution_input
                    if previous is not None:
                        earlier = self._steps[-1][1][0]
                        result = previous.substitute(handle).substitute(earlier)
                        # Keep the author's steps for display and retargeting.
                        # The cast records retain the checked version order.
                        result._steps = (*self._steps, recipe)
                        result._steps_at = (*self._steps_at, _called_at())
                        result._history = (*self._history, text)
                        result._substituted = (*self._substituted, array)
                        result._examples = self._examples
                        check_substituted_kernel(result)
                        return result
                if taken:
                    effective = composed_source(term, self._substituted)
                    readers = [
                        stmt
                        for stmt in effective.stmts
                        if stmt.id not in self._gone
                        and stmt.id != producer.id
                        and any(
                            k == "read" and name == array
                            for k, name, _, _ in _accesses(stmt, term)
                        )
                    ]
                    if not readers:
                        raise ValueError(
                            f"{text}: no composed consumer reads {handle!r}"
                        )
                    taken = []
                    composed = True
        if taken or through:
            how = (
                f"{self._stmts_shown(taken[:1])} reads {handle!r} and runs no more"
                if taken
                else f"{self._stmts_shown([producer.id])} reads "
                f"{self._shown_array(through[0])}, which is computed where it is "
                "read"
            )
            raise ValueError(
                f"{text}: {how}, after an earlier substitution; a substitution "
                "through two arrays is not done, so substitute only one of them"
            )

        # the zeros no read sees were dropped where the schedule was made, on
        # the fact a substitution asks, which it rests on as it stands
        unseen = None if composed else self._unseen.get(array)
        fact = unseen or self._definedness_fact(
            [producer], readers, array, text, recipe
        )
        if fact.status.value != "decided":
            raise IllegalCast(
                fact.provenance["reason"],
                witness=fact.provenance.get("witness"),
                fact=fact,
                instances=self._witnessed(fact.provenance.get("witness")),
            )
        gone = {stmt.id for stmt in writers}
        staged = self._clone()
        staged._substitution_input = self
        staged._substituted = (*self._substituted, array)
        staged._gone = self._gone | gone
        # The statements taken out have no instances left, and the loops
        # only they ran in are no loops of the kernel any more, so no later
        # step can name them.
        layout = self._origin_layout
        removed = [
            _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            for stmt_id in sorted(gone)
        ]
        origin = self._origin
        for instances in removed:
            instances = instances.align_params(origin.get_space())
            origin = origin.align_params(instances.get_space()).subtract(instances)
        staged._origin = origin.coalesce()
        staged._deps, staged._within = self._carried_over(
            producer, gone, readers, array
        )
        staged._updates = tuple(
            dep
            for dep in self._updates
            if dep.source not in gone and dep.sink not in gone
        )
        # The dependences the schedule was checked against join the
        # statements that still run as they did, since only the reads of the
        # array change, and they include what loopy.flow found besides the
        # ones listed here (see _cross_check); the carried ones go with them.
        kept = (
            None
            if self._deps_total is None
            else self._deps_total.intersect_domain(staged._origin).intersect_range(
                staged._origin
            )
        )
        staged._deps_total = _union(
            relation
            for relation in (
                *(dep.relation for dep in staged._deps),
                *(() if kept is None or kept.is_empty() else (kept,)),
            )
        )
        staged._flow_note = (
            f"those of {term.name} with {array} computed where it is read: the "
            f"dependences of {', '.join(sorted(gone))} dropped, and those of "
            f"{self._stmt_shown(producer.id)}'s reads carried over to the reads "
            f"of {array}"
        )
        staged._reindex = self._reindex.intersect_domain(staged._origin)
        staged._instances = staged._reindex.range().coalesce()
        live = {
            loop
            for stmt_id, coords in self._layout.coords.items()
            if stmt_id not in staged._gone
            for loop in coords
        }
        staged._order = [loop for loop in self._order if loop in live]
        draft = staged._draft()
        if draft.kernel is not None:
            if composed:
                draft.kernel = lp.expand_subst(draft.kernel)
            ids = self._lowering.insn_ids
            removed = [
                ids[stmt.id]
                for stmt in writers
                if stmt.id == zeros and zeros not in self._gone
            ]
            kernel, reason = _substituted_kernel(
                draft.kernel,
                array,
                removed,
                ids[producer.id],
                _computed_in(term, producer),
            )
            draft.kernel = kernel
            if reason is not None:
                draft.unbuildable = reason
            draft.kernel = staged._ordered_by_dependences(draft)
        result = staged._commit(
            draft,
            text,
            recipe,
            leading=() if unseen is not None else (fact,),
            gone=frozenset(gone),
            substituted=(array, producer, tuple(readers)),
        )
        if composed:
            check_substituted_kernel(result)
        return result

    @property
    def substituted(self) -> tuple[str, ...]:
        """The arrays :meth:`substitute` computes where they are read, in order."""
        return self._substituted

    def explain(
        self, *, point: Mapping[str, int], sizes: Mapping[str, int] | None = None,
        of: Any = None,
    ) -> Any:
        """Trace a statement's original loop indices through the schedule edits.

        Use source names in ``point``, give concrete ``sizes`` and, for
        multiple statements, select a writer with ``of=``. See
        :func:`loopty.explain.explain` for storage lifetime support.
        """
        from loopty.explain import explain

        return explain(self, point=point, sizes=sizes, of=of)

    def storage(self, value: Any) -> Any:
        """Build an experimental scoped storage plan without changing this schedule.

        For a part, a stage can request a full table or a private window
        scoped to a prefix of its axes. Inspect the plan to see which
        controls are supported before calling :meth:`materialize`.
        """
        from loopty.storage import StoragePlan

        return StoragePlan(self, value)

    def materialize(self, *plans: Any) -> Schedule:
        """Validate and apply one or more storage plans bound to this snapshot."""
        from loopty.storage import StoragePlan, UnsupportedStoragePlan

        if not plans:
            raise TypeError(
                "materialize takes at least one plan built by schedule.storage(value)"
            )
        for plan in plans:
            if not isinstance(plan, StoragePlan):
                raise TypeError(
                    "materialize takes a plan built by schedule.storage(value)"
                )
            if plan._schedule is not self:
                raise ValueError(
                    "storage plan belongs to a different schedule snapshot; rebuild it"
                )
            reason = plan._limit()
            if reason is not None:
                raise UnsupportedStoragePlan(reason)
        token = _REPLAYED_AT.set(_called_at())
        try:
            current = self
            for plan in plans:
                current = plan._apply_unchecked(current)
            return current
        finally:
            _REPLAYED_AT.reset(token)

    def _align_window_zeros(self, handle: Any) -> Schedule:
        """Align each retained dense zero with its update, as a checked cast."""
        from loopty import idx
        from loopty import window as win

        text = f"initialize each cell of {handle!r} before its update"
        array = self._array(handle, text)
        sid = f"{array}.zeros"
        update = win.point_update(self._term, array)
        if update is None or sid not in self._layout.coords or sid in self._gone:
            return self
        if array in self._atomic:
            raise win.WindowError(
                f"{text}: atomic updates require a full array; keep {handle!r} whole"
            )
        refuse = f"{text}: the initialization and update need one dense translated axis"
        if self._kernel is None:
            raise win.WindowError(refuse)
        entry = self._kernel.default_entrypoint
        bindings = []
        for statement in (sid, update.id):
            coords = self._layout.coords[statement]
            insn = entry.id_to_insn.get(self._lowering.insn_ids[statement])
            lhs = getattr(insn, "assignee", None)
            if (
                len(coords) != 1 or not isinstance(lhs, prim.Subscript)
                or lhs.aggregate != prim.Variable(array) or len(lhs.index_tuple) != 1
            ):
                raise win.WindowError(refuse)
            (axis,) = coords
            try:
                offset = idx.translation_offset(lhs.index_tuple[0], axis)
            except ValueError:
                raise win.WindowError(refuse) from None
            bindings.append((axis, offset))
        (own, zero), (axis, updated) = bindings
        if own == axis:
            return self
        shift = zero - updated
        move = _reindexing((own,), (axis,), [f"b0 = a0 + ({shift})"])
        keep = _reindexing((axis,), (axis,), ["b0 = a0"])
        pieces = {sid: move}
        for stmt_id, coords in self._layout.coords.items():
            if axis in coords:
                if coords != (axis,):
                    raise win.WindowError(refuse)
                pieces[stmt_id] = keep
        return self._moved(
            move, pieces, text, ("_align_window_zeros", (handle,), {}),
            renamed={own: axis},
        )

    def contract(
        self,
        handle: Any,
        placement: Any = None,
        *,
        registers: bool | None = None,
        memory: str = "auto",
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        """Keep an array the program makes in the cells live at once: a window.

        Once a fusion runs a reader a few steps behind the call that stores
        an array, only a few cells of the array are live at any step, and the
        array can be kept in that many::

            fused = Schedule(burgers_rhs).fuse(
                burgers_rhs.flux.j, burgers_rhs.divergence.i, shift=1
            )
            fused.contract(burgers_rhs.f)

        reads ``f[j]`` and ``f[j - 2]`` at step ``j``, so ``f`` is kept in
        three slots, ``f[j]`` in slot ``j % 3``, and no flux is computed
        twice, which :meth:`substitute` would do. ``placement`` says where
        each cell is kept, as a Python function from a cell's indices to its
        slot's, ``lambda j: j % 3``; without it the smallest window along the
        order as it stands is found, axis by axis, outermost first (see
        :func:`loopty.window.infer`): one row of ``v`` per element and row
        after a fusion on both, ``lambda e, a, b: b``. A placement is
        quasi-affine, a sum of the indices times numbers with ``//`` and ``%``
        by a number. An array over a domain is placed by the domain's
        binders: sumpy's L2P, fused box by box, keeps one box's triangle,
        ``contract(l2p.R)`` finds ``lambda box, a, b: (a, b)``.

        That is a storage decision and not a reordering, and it is legal when
        three things hold, each asked before anything is rewritten:

        * the array is the program's own, made with ``Arr.zeros_like`` or
          ``Arr.zeros``, which no caller sees; the statements that store it
          besides the zeros, one or several, store values, at indices isl
          reads exactly, and every statement that reads it, one that stores
          it included (a recurrence), reads it in values, at indices isl reads
          exactly: a ``ValueError`` names what stands in the way otherwise,
          as it does a loop of theirs with a tag that runs its instances in no
          order (``g.0``, ``l.0``, ``ilp``): contract first, and the tag is
          then checked against the window;
        * every cell read has an earlier source store. An ordinary assignment
          can drop unused initial zeros. A single dense pointwise FP64
          addition keeps the source zero and moves it onto the updating
          iteration before the addition. The checked cast orders the original
          reads and writes, and definedness includes the initialization;
        * no read sees its slot overwritten. For a repeatedly written
          dense axis, each read selects the last source store at its cell.
          That store must run before the read, with no intervening write
          to the same physical slot. Other affine accesses compare every
          producer with stores of different cells in its slot. That is
          the ``no-clobber`` fact, decided by isl and refuted with the read,
          the cell it reads and the instance that overwrote its slot; Lean
          proves it from loopty's own description (see
          :mod:`loopty.window`).

        From then on the window is part of the schedule: every pair of
        accesses that touch one slot, at least one a write, is a dependence
        in the order they run now, so a later step that runs one backwards
        is refused with its pair. A window of a number of cells is each work
        item's own, as on C any window is, so a pair on two work items
        touches two windows and needs no order, and a read is refused where
        the store of its cell runs on another work item: the boxes of the
        L2P on ``g.0`` each keep their triangle. A window of a size on
        OpenCL is one for every work item, and a pair of one slot on two
        work items is refused with the pair.

        The kernel keeps the array as a temporary of the window's shape,
        ``double f_window[3]`` on the C target, and drops the statement that
        zeroed it when no read observes that initialization. The two lowerings
        use modulo addressing, ``f_window[j % 3]``, and, with ``registers=True``,
        a shift register. Every access has a constant index, ``f_window[2]``
        and ``f_window[0]``, the window
        shifted down by one at each step of its loop, which a device keeps in
        registers. ``registers`` is ``True`` by default on OpenCL where the
        window is one along a loop with every access at a fixed distance from
        it, and ``False`` otherwise; asked for where it cannot be, it is a
        ``ValueError`` with the reason. A window whose shape is a size, not a
        number, is a global temporary on OpenCL, and a private one on C.
        With ``memory="local"``, an OpenCL work group shares a scratchpad.
        Map work items only after contraction. Every writer must cover
        each local axis. A single fill and reader may exchange values
        across a work group when the backend inserts uniform local fences.

        With ``memory="private"``, every work item owns its symbolic row.
        C uses the row's runtime extent. OpenCL needs a fixed physical array
        and derives its capacity from checked size assumptions, for example
        ``assume(program.n <= 8)``. A size supplied only as a diagnostic
        hint gives no such bound.
        """
        from loopty import window as win

        if memory not in ("auto", "private", "local"):
            raise ValueError("contract memory must be 'auto', 'private' or 'local'")
        scratchpad = memory == "local"
        if scratchpad:
            from loopty.storage import UnsupportedStoragePlan

            if self.target not in _GPU_TARGETS:
                raise UnsupportedStoragePlan(
                    "work-group local storage requires OpenCL or CUDA"
                )
            if registers:
                raise UnsupportedStoragePlan(
                    "a scratchpad cannot use private shift registers"
                )
            if any((_grid_axis(tag, name) or "").startswith("l.")
                   for name, tag in self._tags.items()):
                raise UnsupportedStoragePlan(
                    "place the scratchpad before mapping work items"
                )
        array = self._array(handle, f"contract({handle!r})")
        term = self._term
        arrtype = term.array_types.get(array)
        # an array over a domain has the domain's points as its cells, one
        # index per binder (#244), and is stored in the box they span
        domain = None if arrtype is None else arrtype.domain
        rank = (
            0
            if arrtype is None
            else len(arrtype.axes)
            if domain is None
            else domain.ndim
        )
        head = f"contract({handle!r})"
        given = (
            None
            if placement is None
            else win.placement_of(placement, rank, array, head)
        )
        kwargs: dict[str, Any] = {}
        if registers is not None:
            kwargs["registers"] = registers
        if memory != "auto":
            kwargs["memory"] = memory
        explicit_pad = pad if (isinstance(pad, int) and pad != 0) or (
            isinstance(pad, tuple | list) and any(pad)
        ) else None
        if explicit_pad is not None:
            kwargs["pad"] = tuple(pad) if isinstance(pad, list) else pad
        elif not isinstance(pad, int) or isinstance(pad, bool) or pad < 0:
            # Validate invalid pad types/values eagerly (including bool or negative)
            if not (isinstance(pad, tuple | list) and all(
                isinstance(x, int) and not isinstance(x, bool) and x == 0 for x in pad
            )):
                win.normalize_pad(pad, 1, head)
        recipe = (
            "contract", (handle,) if given is None else (handle, given), kwargs
        )
        text = _call_text(recipe)
        if array in self._substituted:
            raise ValueError(
                f"{text}: {handle!r} is computed where it is read already, so no "
                "cell of it is kept"
            )
        if array in self._windows:
            raise ValueError(
                f"{text}: {handle!r} is kept in a window already, "
                f"{self._windows[array].placement}"
            )
        # Source expressions are expanded independently of Loopy's rules.
        # Each resulting read retains the guard, domain and coordinates of
        # its actual consumer, including its displacement through the producer.
        composed = False
        for record in self._records:
            if record.substituted is None:
                continue
            _computed, through, _readers = record.substituted
            if any(
                kind == "read" and name == array
                for kind, name, _indices, _part in _accesses(through, term)
            ):
                from loopty.storage_input import composed_source

                term = composed_source(self._term, self._substituted)
                composed = True
                if self._kernel is None or registers is True:
                    raise ValueError(f"{text}: composed reads require a modulo kernel")
                registers = False
                break
        producers, readers = win.preconditions(
            term,
            array,
            self._gone,
            text,
            self._stmt_shown,
            shown=self._shown_array,
            owner=self._handles.name,
        )
        if any(p.id == f"{array}.zeros" for p in producers):
            aligned = self._align_window_zeros(handle)
            if aligned is not self:
                return aligned.contract(handle, placement, **kwargs)
        statements = {
            *(producer.id for producer in producers),
            *(reader.id for reader in readers),
        }
        tagged = sorted(
            {
                loop
                for stmt_id in statements
                for loop in self._layout.coords[stmt_id]
                if parallel_tag(self._tags.get(loop, ""))
            }
            | {
                loop
                for loop, key in self._reductions.items()
                if key.rsplit(":", 1)[0] in statements
                and parallel_tag(self._tags.get(loop, ""))
            }
        )
        if tagged:
            tags = ", ".join(
                f"{self._shown(loop)} on {self._tags[loop]}" for loop in tagged
            )
            raise ValueError(
                f"{text}: {tags} runs its instances in no order, and a window is "
                f"taken over an order; contract {handle!r} before tagging, and the "
                "tag is then checked against the window"
            )
        # a loop a sum runs outside of orders none of its instances either
        # (see prioritize)
        outside = sorted(
            {
                loop
                for loops in self._outside.values()
                for loop in loops
                if any(loop in self._layout.coords[sid] for sid in statements)
            }
        )
        if outside:
            raise ValueError(
                f"{text}: a sum runs outside "
                f"{', '.join(self._shown(loop) for loop in outside)}, which then "
                f"orders none of its instances, and a window is taken over an "
                f"order; contract {handle!r} before prioritize"
            )

        # as for a substitution: the zeros dropped where the schedule was made
        unseen = None if composed else self._unseen.get(array)
        fact = unseen or self._definedness_fact(
            producers, readers, array, text, recipe, losing="a window would not"
        )
        if fact.status.value != "decided":
            raise IllegalCast(
                fact.provenance["reason"],
                witness=fact.provenance.get("witness"),
                fact=fact,
                instances=self._witnessed(fact.provenance.get("witness")),
            )

        layout = self._origin_layout
        width = layout.width
        writes = self._stores(producers, array)
        found = [
            access
            for access in win.accesses(term, array, readers)
            if access.kind == "read"
        ]
        reads = [
            win.uniform_access(
                access.stmt,
                layout.index(access.stmt.id),
                width,
                access.inames,
                access.domain,
                access.indices,
            )
            for access in found
        ]
        unordered = frozenset().union(*self._outside.values())
        time = _time_map(self._layout, self._order, self._tags, unordered)
        schedule = self._reindex.apply_range(time).intersect_domain(self._origin)
        before = win.earlier(schedule, self._origin)
        # A dense translated store has one possible writing instance per
        # statement and cell. Select its last original source time; reuse that
        # one relation for both the proposed placement and a refusal's fix.
        selected: list[isl.Map | None] = [None] * len(reads)
        versioned = (
            not writes.is_injective() and win.source_offsets(producers) is not None
        )
        if versioned:
            from loopty.flow import schedule_of

            source = schedule_of(term)
            source, instances = win._aligned(source, self._origin)
            source = source.intersect_domain(instances)
            selected = [win.last_writers(read, writes, source) for read in reads]
        if domain is None:
            sizes = tuple(_plain(size) for size in arrtype.axes)
            names = _cell_names(
                [p for p in producers if p.id != f"{array}.zeros"],
                rank, {*term.sizes, *term.param_names, *self._params},
            )
        else:
            # the box the domain's binders span, which the array is stored in
            sizes = tuple(_plain(size) for size in domain.box())
            names = tuple(domain.names)

        def smallest() -> Any:
            """The window found along the order, or ``None``: none is smaller."""
            pairs = None
            for read, last in zip(reads, selected, strict=True):
                live = win.live_pairs(read, writes, before, selected=last)
                if pairs is None:
                    pairs = live
                else:
                    pairs, live = win._aligned(pairs, live)
                    pairs = pairs.union(live)
            found = win.infer(pairs, rank, sizes, names)
            if all(
                isinstance(slot, prim.Variable) for slot in found.slots
            ) and len(found.slots) == rank:
                return None
            return found

        if given is None:
            chosen = smallest()
            if chosen is None:
                raise ValueError(
                    f"{text}: every cell of {handle!r} is still to be read while "
                    "the others are stored, in the order as it stands, so no "
                    f"window is smaller than {handle!r}; fuse its readers with "
                    f"{self._stmts_shown((stmt.id for stmt in producers), 'and')} "
                    "first, so that fewer cells are live at once"
                )
        else:
            chosen = given
        from loopty.flow import cell_set

        extents = win.extents_of(chosen, cell_set(arrtype), sizes, text, array)
        effective_pad = pad
        if (
            (isinstance(pad, int) and pad == 0)
            or (isinstance(pad, tuple | list) and not any(pad))
        ) and chosen.pad:
            effective_pad = chosen.pad
        pad_tuple = win.normalize_pad(effective_pad, len(extents), text)
        if any(pad_tuple) and registers:
            raise win.WindowError(
                f"{text}: pad= cannot be combined with registers=True"
            )
        # the step as it reads, the window it keeps the array in written out
        shown = _call_text(("contract", (handle, chosen), kwargs))
        literal = all(isinstance(extent, int) for extent in extents)
        window = Window(
            array=array,
            placement=chosen,
            extents=extents,
            producers=tuple(producers),
            readers=tuple(readers),
            schedule=self._first(),
            steps=self._records,
            private=not scratchpad and (literal or memory == "private"),
            scratchpad=scratchpad,
            versioned=versioned,
            pad=pad_tuple if any(pad_tuple) else (),
        )
        clobbered = self._clobbered(
            window, found, reads, writes, before, shown, selected
        )
        if clobbered is not None and given is not None:
            # the refusal names the fix: the window that keeps every read
            fix = (
                f"; no window of {handle!r} is smaller than {handle!r} in the "
                "order as it stands"
            )
            try:
                other = smallest()
            except (isl.Error, ValueError):  # the refusal stands without a fix
                other = given
            if other is not None and other != given:
                safe = self._clobbered(
                    dataclasses.replace(window, placement=other),
                    found,
                    reads,
                    writes,
                    before,
                    shown,
                    selected,
                )
                fix = (
                    f"; contract({handle!r}) finds the smallest window that keeps "
                    f"every read, {other}"
                    if safe is None
                    else ""
                )
            elif other is not None:
                fix = ""
            k, triple, message = clobbered
            clobbered = (k, triple, message + fix)
        facts = [] if unseen is not None else [fact]
        no_clobber = self._no_clobber_fact(window, clobbered, shown, recipe, fact)
        facts.append(no_clobber)
        if no_clobber.status.value != "decided":
            raise IllegalCast(
                no_clobber.provenance["reason"],
                witness=no_clobber.provenance.get("witness"),
                fact=no_clobber,
                instances=self._witnessed(no_clobber.provenance.get("witness")),
            )

        zeros = f"{array}.zeros"
        retains_zero = any(stmt.id == zeros for stmt in producers)
        gone = (
            {zeros} if not retains_zero and zeros in layout.coords
            and zeros not in self._gone else set()
        )
        staged = self._clone()
        staged._windows = {**self._windows, array: window}
        staged._gone = self._gone | gone
        origin = self._origin
        for stmt_id in sorted(gone):
            instances = _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            instances = instances.align_params(origin.get_space())
            origin = origin.align_params(instances.get_space()).subtract(instances)
        staged._origin = origin.coalesce()
        slots = self._slot_dependences(window, staged._origin, before)
        staged._deps = (
            *(
                dep
                for dep in self._deps
                if dep.source not in gone and dep.sink not in gone
            ),
            *slots,
        )
        staged._within = tuple(dep for dep in self._within if dep.source not in gone)
        kept = (
            None
            if self._deps_total is None
            else self._deps_total.intersect_domain(staged._origin).intersect_range(
                staged._origin
            )
        )
        staged._deps_total = _union(
            relation
            for relation in (
                *(() if kept is None or kept.is_empty() else (kept,)),
                *(dep.relation for dep in slots),
            )
        )
        staged._flow_note = (
            f"{self._flow_note}; with {array} kept in a window, the pairs of "
            "accesses to one of its slots, in the order they ran when it was taken"
        )
        staged._reindex = self._reindex.intersect_domain(staged._origin)
        staged._instances = staged._reindex.range().coalesce()
        live = {
            loop
            for stmt_id, coords in self._layout.coords.items()
            if stmt_id not in staged._gone
            for loop in coords
        }
        staged._order = [loop for loop in self._order if loop in live]
        draft = staged._draft()
        checkpoint = None
        if composed:
            draft.kernel = lp.expand_subst(draft.kernel)
        if draft.kernel is not None:
            from loopty.backend import WindowRequest, lower_window
            from loopty.storage_evidence import StorageCheckpoint
            from loopty.storage_input import InputEvidence

            ids = self._lowering.insn_ids
            request = WindowRequest(
                kernel=draft.kernel,
                array=array,
                removed=tuple(ids[stmt_id] for stmt_id in sorted(gone)),
                placement=chosen,
                extents=tuple(extents),
                private=window.private,
                scratchpad=window.scratchpad,
                target=self._target,
                registers=registers,
                producers=tuple(ids[producer.id] for producer in producers),
                shown={insn: self._stmt_shown(sid) for sid, insn in ids.items()},
                strides=frozenset(self._strides),
                nest=tuple(
                    loop for loop in staged._order
                    if loop in self._layout.coords[producers[0].id]
                ),
                description=shown,
                pad=window.pad,
            )
            result = lower_window(request)
            from loopy.tools import LoopyKeyBuilder

            input_key = LoopyKeyBuilder()(request.kernel)
            reading = fact_id("trace-faithful", **self._definition)
            input_record = InputEvidence.capture(self, request, reading)
            if composed:
                # An accepted composition binds the effective typed source
                # to the actual expanded instructions and the modulo rewrite.
                input_record.verify(self._term, request, self)
                if result.evidence is None:
                    raise ValueError(
                        f"{text}: cannot verify modulo rewrite of moved reads"
                    )
                result.evidence.verify(request, result.kernel)
            input_id = self._fact_id(
                "storage-input", self._steps, input_record.key or input_key
            )
            checkpoint = StorageCheckpoint(
                request=request,
                result=result,
                source=self._term,
                prerequisites=(
                    fact.id, no_clobber.id,
                    reading, input_id,
                    *self._assumption_ids,
                ),
                input_record=input_record, input_schedule=self, input_id=input_id,
                identifier=self._fact_id(
                    "storage-correspondence", (*self._steps, recipe),
                    LoopyKeyBuilder()((
                        input_key, input_id, result.kernel,
                        None if result.evidence is None else (
                            result.evidence.request_key,
                            result.evidence.schema,
                            result.evidence.versions,
                        ),
                    )),
                ),
                where=_called_at() or self._kernel_where(),
                owner=self._term.name,
            )
            draft.kernel = result.kernel
            if result.reason is not None:
                draft.unbuildable = result.reason
            draft.kernel = staged._ordered_by_dependences(draft)
        out = staged._commit_storage(
            draft, shown, recipe, facts, gone=frozenset(gone), window=window
        )
        if checkpoint is not None:
            out._storage_checkpoints = (
                *out._storage_checkpoints, checkpoint.bind(out),
            )
        return out

    def scheduled_facts(self, *, precise: bool = False) -> tuple[Any, ...]:
        """Opt-in evidence for execution order in the actual linearized kernel.

        The first supported fragment is one fused sequential loop carrying a
        checked modulo window. Its input and caller prerequisites are available
        from ``storage_facts(include_inputs=True)``. With ``precise=True``,
        transport and verify the guarded writer-to-reader instance pairs
        on a separately linearized backend kernel.
        """
        from lanky.check import establish
        from lanky.plugins import registry

        from loopty.execution_evidence import SequentialScheduleCheck

        registry.load_entry_points()
        check = SequentialScheduleCheck.capture(self, precise=precise)
        return (establish(check.fact()),)

    def storage_facts(self, *, include_inputs: bool = False) -> tuple[Any, ...]:
        """Opt-in facts about retained storage phases, rechecked when requested.

        These complement :meth:`facts`; they do not establish final scheduling
        or code generation. With ``include_inputs=True``, also check the
        source-to-input links and expose the caller's argument contracts.
        Changed snapshots explicitly decline inherited
        checkpoints; retargeting replays transformations and captures new ones.
        """
        from lanky.check import establish
        from lanky.plugins import registry

        registry.load_entry_points()
        facts = [
            establish(checkpoint.fact(self)) for checkpoint in self._storage_checkpoints
        ]
        if include_inputs:
            contracts = {}
            for checkpoint in self._storage_checkpoints:
                facts.append(establish(checkpoint.input_fact(self)))
                caller = checkpoint.caller_fact()
                contracts[caller.id] = caller
            facts.extend(contracts.values())
        return tuple(facts)

    @property
    def windows(self) -> dict[str, Any]:
        """The arrays :meth:`contract` keeps in a window, and each window."""
        return dict(self._windows)

    def _stores(self, producers: Sequence[Stmt], array: str) -> isl.Map:
        """``{ instance -> [cell] }``: the cells of ``array`` ``producers`` store."""
        from loopty import window as win

        layout = self._origin_layout
        out: isl.Map | None = None
        for producer in producers:
            stores = win.uniform_access(
                producer,
                layout.index(producer.id),
                layout.width,
                producer.inames,
                producer.domain,
                producer.assignee.indices,
            )
            if out is None:
                out = stores
            else:
                out, stores = win._aligned(out, stores)
                out = out.union(stores)
        assert out is not None, f"nothing stores {array}"
        return out.coalesce()

    def _clobbered(
        self,
        window: Window,
        found: Sequence[Any],
        reads: Sequence[isl.Map],
        writes: isl.Map,
        before: isl.Map,
        text: str,
        selected: Sequence[isl.Map | None],
    ) -> tuple[Any, tuple, str] | None:
        """The first read whose slot is overwritten before it, or ``None``.

        Returns the read's position among ``found``, the triple of instances
        (the read, the instance that stored its cell, the one that overwrote
        the slot) with the sizes they were read at, and the message.
        """
        from loopty import window as win

        mapping = window.placement.isl_map()
        for k, (access, read, last) in enumerate(
            zip(found, reads, selected, strict=True)
        ):
            bad = win.clobbers(read, writes, mapping, before, selected=last)
            if bad.is_empty():
                continue
            triple = self._triple_in(bad)
            (reader, at), (stored_by, stored), (writer, other), params = triple
            by_id = {producer.id: producer for producer in window.producers}
            producer = by_id[stored_by]
            # the cell the read reads is the one the producer stored, named
            # so where the read is in a sum, whose binders isl does not give
            cell = _cell_text(producer.assignee.indices, stored, params)
            theirs = _cell_text(by_id[writer].assignee.indices, other, params)
            slot = "its slot"
            try:
                from pymbolic import evaluate

                values = [
                    evaluate(_plain(index), {**params, **stored})
                    for index in producer.assignee.indices
                ]
                found_slot = [
                    evaluate(expr, {}) for expr in window.placement.at(values)
                ]
                slot = "slot " + _slot_index(found_slot)
            except Exception:  # noqa: BLE001 - the slot is said in words then
                pass
            reading, storing, overwriting = self._named(
                (reader, at), (producer.id, stored), (writer, other)
            )
            message = (
                f"{text} illegal: {reading} reads {window.array}[{cell}], which "
                f"{storing} stored in {slot}, after {overwriting} stored "
                f"{window.array}[{theirs}] there"
                f"{self._sizes_shown(params)}"
            )
            if (stored_by, stored) == (writer, other):
                message = (
                    f"{text} illegal: {reading} reads {window.array}[{cell}] before "
                    f"its selected source writer {storing} runs"
                    f"{self._sizes_shown(params)}"
                )
            return k, triple, message
        return None

    def _triple_in(self, relation: isl.Map) -> tuple:
        """One ``r -> [w -> w']`` of ``relation``, each instance named, with sizes."""
        bad = self._at_hint(relation)
        n_params = bad.dim(isl.dim_type.param)
        points = bad.wrap().flatten()
        if n_params:
            points = points.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(points)
        if point is None:  # pragma: no cover - the relation is known to be non-empty
            return ()
        params = dict(
            zip(bad.get_var_names(isl.dim_type.param), point[:n_params], strict=False)
        )
        width = self._origin_layout.width + 1
        values = point[n_params:]
        return (
            self._name_instance(values[:width]),
            self._name_instance(values[width : 2 * width]),
            self._name_instance(values[2 * width : 3 * width]),
            params,
        )

    def _no_clobber_fact(
        self,
        window: Window,
        clobbered: tuple[Any, tuple, str] | None,
        text: str,
        recipe: tuple[str, tuple, dict],
        definedness: Any,
    ) -> Any:
        """The ``no-clobber`` fact of a window, decided or refuted with its triple."""
        from loopty import window as win

        shown = self._shown_array(window.array)
        kept = win.statement_text(window.array, window.placement, window.extents)
        statement = (
            f"no read of {shown} sees its slot overwritten after {text}: "
            f"{shown}{kept[len(window.array):]}"
        )
        if clobbered is None:
            return self._fact(
                "no-clobber",
                statement,
                status="decided",
                witness=None,
                detail=(
                    "each read sees the last source writer at its cell, with "
                    "no intervening store to its physical slot"
                    if window.versioned else
                    "no instance stores another cell into a slot between the "
                    "write of a cell and a read of it"
                ),
                step=recipe,
                about=window.array,
                rests_on=(definedness.id,),
                term=window,
            )
        k, triple, message = clobbered
        refused = dataclasses.replace(window, refusal=(k, triple), refuted=True)
        return self._fact(
            "no-clobber",
            statement,
            status="refuted",
            witness=triple,
            detail=(
                "a read misses its last source value in the physical slot"
                if window.versioned else
                "a read sees its slot overwritten by another cell"
            ),
            step=recipe,
            reason=message,
            about=window.array,
            rests_on=(definedness.id,),
            term=refused,
        )

    def _slot_dependences(
        self, window: Window, instances: isl.Set, before: isl.Map
    ) -> tuple[_Dep, ...]:
        """The pairs of accesses to one slot of ``window``, as dependences.

        Every pair of accesses of the array, at least one of them a write,
        whose cells the placement puts in one slot, in the order they run
        now (``before``): a later step keeps that order, or is refused with
        the pair, and so the window stays safe.
        """
        from loopty import window as win

        layout = self._origin_layout
        width = layout.width
        mapping = window.placement.isl_map()
        found = win.window_accesses(self._term, window)
        relations = [
            win.uniform_access(
                access.stmt,
                layout.index(access.stmt.id),
                width,
                access.inames,
                access.domain,
                access.indices,
            )
            for access in found
        ]
        identity = isl.Map.identity(instances.get_space().map_from_set())
        out: list[_Dep] = []
        for a, first in zip(found, relations, strict=True):
            for b, second in zip(found, relations, strict=True):
                if a.kind == "read" and b.kind == "read":
                    continue
                pairs, order, same, within = win._aligned(
                    win.same_slot(first, second, mapping), before, identity, instances
                )
                relation = (
                    pairs.intersect(order)
                    .subtract(same)
                    .intersect_domain(within)
                    .intersect_range(within)
                    .coalesce()
                )
                if relation.is_empty():
                    continue
                kind = {
                    ("write", "read"): "raw",
                    ("read", "write"): "war",
                    ("write", "write"): "waw",
                }[a.kind, b.kind]
                out.append(
                    _Dep(
                        kind=kind,
                        array=window.array,
                        source=a.stmt.id,
                        sink=b.stmt.id,
                        source_indices=a.indices,
                        sink_indices=b.indices,
                        relation=relation,
                        source_part=a.part,
                        sink_part=b.part,
                        window=window.placement,
                    )
                )
        return tuple(out)

    def _commit_storage(
        self,
        draft: _Draft,
        text: str,
        recipe: tuple[str, tuple, dict],
        facts: list[Any],
        gone: frozenset[str] = frozenset(),
        window: Window | None = None,
    ) -> Schedule:
        """Record a step that keeps an array otherwise and moves no instance.

        No cast: the instances and the order stay as they are, and the step's
        own facts (``facts``) say why it is legal. The step is recorded for
        the casts after it (see :class:`Step`), and the target is asked
        again whether it can build the schedule.
        """
        unordered = frozenset().union(*draft.outside.values())
        record = Step(
            text=text,
            recipe=recipe,
            old=dict(self._layout.coords),
            new=dict(self._layout.coords),
            maps={},
            isl_maps={},
            order=tuple(draft.order),
            tags=dict(draft.tags),
            parent=self,
            assumptions=self._assumptions,
            gone=gone,
            window=window,
            exchange=self._records[-1].exchange if self._records else (),
            unordered=unordered,
        )
        loops = self._moved_loops(draft, text)
        draft.shown = functools.partial(self._shown, loops=loops)
        other = self._clone()
        other._loops = loops
        other._kernel = _transformed(
            draft.kernel,
            _with_priority,
            [
                *_codegen_nests(self._layout, draft).values(),
                *_sum_priorities(draft),
            ],
        )
        other._code, other._strides = _stepped(other._kernel, draft.order, draft.tags)
        if self._target in _GPU_TARGETS:
            other._code = _prepare_opencl_local(other._code)
        earlier = self._buildable_into(other, draft, text, recipe, facts)
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._records = (*self._records, record)
        other._facts = (*earlier, *facts)
        other._bind_exchange(unchanged_order_from=self)
        return other

    def _drop_unseen_zeros(self) -> None:
        """Take out the zeros of each array the program makes that no read sees.

        A program zeroes every array it makes (``C = Arr.zeros(...)``, ``f =
        Arr.zeros_like(u)``) in a statement of its own, ``C.zeros``, which
        its code runs too. Where every cell a statement reads, a statement
        that stores the array stored before the read, in the program's
        order, no read sees those zeros, and they are work and nothing
        else: a pass over every cell before the calls run, which a run on C
        makes twice, since the executor allocates the array as zeros, and
        which a device makes on every work item unless a tag can place it
        (:func:`_zeros_tags`, #289). That is the ``definedness`` fact
        :meth:`substitute` and :meth:`contract` ask before they drop the
        zeros (:meth:`_definedness_fact`), asked here of the program as it
        is, before any step; where isl decides it, the zeros are dropped as
        those steps drop them, and the fact is the schedule's first, placed
        at the line that makes the array, the same on every target and
        after any step, which a later window or substitution rests on
        (#290). Where a read may see the zeros (padding the program means,
        an update that starts from them) or isl cannot tell, they are kept,
        and why is kept for a refusal that meets them.
        """
        from lanky.ledger import Fact, Status

        term = self._term
        checks = dict(term.checks)
        name = self._handles.name
        gone: set[str] = set()
        for array, _typ in term.temporaries:
            zeros = f"{array}.zeros"
            if array in checks or zeros not in self._layout.coords:
                continue
            producers = [
                stmt
                for stmt in term.stmts
                if stmt.assignee.array == array and stmt.id != zeros
            ]
            readers = [
                stmt
                for stmt in term.stmts
                if stmt.id != zeros
                and any(
                    kind == "read" and touched == array
                    for kind, touched, _indices, _part in _accesses(stmt, term)
                )
            ]
            if not producers or not readers:
                continue
            found = self._defined(producers, readers, array, "they are kept")
            if found.status != "decided":
                self._kept[array] = (found.status, found.why)
                continue
            shown = self._shown_array(array)
            stored_by = self._stmts_shown(producer.id for producer in producers)
            self._unseen[array] = Fact(
                id=fact_id(
                    "definedness", **self._definition, detail=f"zeros:{array}"
                ),
                kind="definedness",
                statement=(
                    f"every cell of {shown} that {name} reads, {stored_by} has "
                    f"stored by the time it is read, so {name} runs without "
                    f"the zeros {shown} is made with"
                ),
                term=found.term,
                status=Status.DECIDED,
                decided_by="isl",
                provenance={
                    "oracle": "isl",
                    "detail": found.detail,
                    "dependences": self._flow_note,
                    "array": array,
                },
                where=term.stmt(zeros).where or self._kernel_where(),
                owner=term.name,
            )
            gone.add(zeros)
        if not gone:
            return
        layout = self._layout
        origin = self._origin
        for stmt_id in sorted(gone):
            instances = _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            instances = instances.align_params(origin.get_space())
            origin = origin.align_params(instances.get_space()).subtract(instances)
        self._gone = frozenset(gone)
        self._origin = origin.coalesce()
        self._instances = self._origin
        self._reindex = self._reindex.intersect_domain(self._origin)
        self._deps = tuple(
            dep for dep in self._deps if dep.source not in gone and dep.sink not in gone
        )
        self._updates = tuple(
            dep
            for dep in self._updates
            if dep.source not in gone and dep.sink not in gone
        )
        self._within = tuple(dep for dep in self._within if dep.source not in gone)
        if self._deps_total is not None:
            self._deps_total = self._deps_total.intersect_domain(
                self._origin
            ).intersect_range(self._origin)
        arrays = _joined(sorted(self._shown_array(array) for array in self._unseen))
        self._flow_note = (
            f"{self._flow_note}; without the zeros of {arrays}, which no read sees"
        )
        live = {
            loop
            for stmt_id, coords in layout.coords.items()
            if stmt_id not in gone
            for loop in coords
        }
        self._order = [loop for loop in self._order if loop in live]
        ids = self._lowering.insn_ids
        removed = {ids[stmt_id] for stmt_id in gone}
        entry = self._kernel.default_entrypoint
        loops = {
            loop
            for insn in entry.instructions
            if insn.id in removed
            for loop in insn.within_inames
        }
        kernel = lp.remove_instructions(self._kernel, removed)
        kernel = lp.remove_unused_inames(kernel, loops)
        # and the zeros' nest from the lowering's priorities, which loopy
        # refuses with a loop it does not know
        entry = kernel.default_entrypoint
        left = entry.all_inames()
        self._kernel = _with_priority(
            kernel,
            [
                [loop for loop in nest if loop in left]
                for nest in entry.loop_priority
            ],
        )
        self._code = self._kernel
        self._facts = tuple(self._unseen.values())

    def _kept_zeros_hint(self, array: str, axis: str) -> str:
        """Why the zeros of ``array`` run on every work item of ``axis``, and the fix.

        The zeros go on the work item that stores each cell where the
        statements that store the array store it along a loop of their own
        on the axis (:func:`_zeros_tags`), and they are there at all only
        where a read may see them (:meth:`_drop_unseen_zeros`), which the
        hint says, with the read.
        """
        shown = self._shown_array(array)
        placed = (
            f". The zeros {shown} is made with run on the work item that stores "
            f"each cell only where every statement that stores {shown} stores "
            f"it along a loop of its own on {axis}, and none does here"
        )
        status, why = self._kept.get(array, ("", ""))
        if status == "refuted":
            return (
                f"{placed}; and {why}: store every cell a call reads in a call "
                "before it, and they are dropped"
            )
        if status == "assumed":
            return (
                f"{placed}; and they are kept, since isl cannot tell that no "
                f"read sees them: {why}"
            )
        return placed

    def _definedness_fact(
        self,
        producers: Sequence[Stmt],
        readers: Sequence[Stmt],
        array: str,
        text: str,
        recipe: tuple[str, tuple, dict],
        losing: str = "computing it again would not",
    ) -> Any:
        """The ``definedness`` fact of :meth:`substitute`, decided or refuted.

        Three questions about the reads of ``array``: are their cells cells
        ``producers`` write (:func:`loopty.flow.definedness`, asked without
        the zeros, which the substitution takes away); does any read come
        before the write of its cell, a dependence from the read to a
        producer, which would read the zeros; and does a producer read a
        cell it stores itself, at the same instance, which it reads before
        it stores it: ``f[i] = 2 * f[i - k]`` at ``k = 0``. The first
        refutation is the fact's, under what the schedule assumes of the
        sizes (:meth:`assume`). A read isl cannot list (an index that is not
        affine, a guard it cannot state) leaves the first question open: the
        step is refused all the same, and the fact is ``assumed``, not
        refuted. ``losing`` says what the step does without the zeros, for
        the message: ``computing it again would not`` (see them) for a
        substitution, ``a window would not`` for a contraction, and ``they
        are kept`` where the schedule asks it of the zeros as the program
        makes them (:meth:`_drop_unseen_zeros`).

        Lean states a decided one from loopty's description (:class:`Defined`):
        every read is of a cell a producer stored before it, in the
        program's order, with isl's last writer as the witness. A read
        before some store of its cell is refused by the second question, so
        that is the claim isl decided as two questions.
        """
        # led by the step, so that two steps' facts, a substitution's and a
        # window's after one fusion, read apart in a ledger that lists both
        stored_by = self._stmts_shown(producer.id for producer in producers)
        statement = (
            f"for {text}, every cell of {self._shown_array(array)} that "
            f"{self._handles.name} reads, {stored_by} has stored by the time it "
            "is read"
        )
        found = self._defined(producers, readers, array, losing)
        return self._fact(
            "definedness",
            statement,
            status=found.status,
            witness=found.witness,
            detail=found.detail,
            step=recipe,
            reason=f"{text} illegal: {found.why}" if found.why else "",
            about=array,
            term=found.term,
        )

    def _defined(
        self,
        producers: Sequence[Stmt],
        readers: Sequence[Stmt],
        array: str,
        losing: str,
    ) -> _Definedness:
        """The three questions of :meth:`_definedness_fact`, answered."""
        from loopty.flow import definedness

        verdict = definedness(self._term, array, list(producers), readers)
        why = ""
        witness: Any = None
        detail = "every read of the array is of a cell the statement stores, after it"
        if verdict.ok is not True:
            witness = verdict.witness
            detail = verdict.detail
            # the statements by their text and line, as the detail names them
            said = verdict.detail
            why = (
                f"{said}, so the read would see the zeros the array was made "
                f"with, and {losing}"
                if verdict.ok is False
                else said
            )
        else:
            ids = {producer.id for producer in producers}
            early = next(
                (
                    dep
                    for dep in self._deps
                    if dep.kind == "war"
                    and dep.array == array
                    and dep.sink in ids
                    and dep.window is None
                    # none where the sizes are as assumed
                    and not dep.relation.is_empty()
                ),
                None,
            )
            if early is not None:
                witness = self._pair_in(early.relation)
                (reader, coords), (writer, stored), params = witness
                cell = _cell_text(early.source_indices, coords, params)
                detail = (
                    f"{self._stmt_shown(reader)} reads {array} before "
                    f"{self._stmt_shown(writer)} stores it"
                )
                reading, storing = self._named((reader, coords), (writer, stored))
                why = (
                    f"{reading} reads {array}[{cell}] before {storing} stores it"
                    f"{self._sizes_shown(params)}, so the read sees the zeros "
                    f"the array was made with, and {losing}"
                )
            else:
                own = self._read_before_own_store(producers, readers, array)
                if own is not None:
                    witness, indices = own
                    (reader, coords), _same, params = witness
                    cell = _cell_text(indices, coords, params)
                    detail = (
                        f"{self._stmt_shown(reader)} reads {array} at the cell "
                        "it stores"
                    )
                    (reading,) = self._named((reader, coords))
                    why = (
                        f"{reading} reads {array}[{cell}], the cell it stores, "
                        f"before it stores it{self._sizes_shown(params)}, so "
                        f"the read sees the zeros the array was made with, and "
                        f"{losing}"
                    )
        if why and verdict.ok is True and len(producers) > 1:
            # A later write to this cell does not imply that the reader saw
            # zeros. Ask for a strictly earlier source writer at every read.
            claim = Defined(self._term, array, tuple(producers), tuple(readers))
            _places, _writers, found = claim.written_before()
            if found is not None:
                why, witness = "", None
                detail = "every cell read has a strictly earlier source writer"
        return _Definedness(
            status=(
                "decided" if not why else "assumed" if verdict.ok is None else "refuted"
            ),
            witness=witness,
            detail=detail,
            why=why,
            term=(
                None
                if verdict.ok is None
                else Defined(self._term, array, tuple(producers), tuple(readers))
                if not why
                else IslOnly(
                    "isl refuted it with a read, which a counterexample of a "
                    "∀∃ claim cannot name for Lean"
                )
            ),
        )

    def _read_before_own_store(
        self, producers: Sequence[Stmt], readers: Sequence[Stmt], array: str
    ) -> tuple[tuple, tuple[Any, ...]] | None:
        """A producer's read of a cell its own instance stores, and the read's indices.

        One instance reads before it stores, so the read sees what an earlier
        instance stored there or the zeros, and no dependence pairs it with
        its own store, since a dependence joins two instances. ``None`` where
        no producer among ``readers`` reads so; otherwise the instance, as
        :meth:`_pair_in` names a pair (the instance twice), and the indices
        of its read.
        """
        term = self._term
        layout = self._origin_layout
        ids = {producer.id for producer in producers}
        for stmt in readers:
            if stmt.id not in ids:
                continue
            accesses = [
                (kind, indices)
                for kind, name, indices, _part in _accesses(stmt, term)
                if name == array
            ]
            for kind, read in accesses:
                if kind != "read":
                    continue
                for other, stored in accesses:
                    if other != "write" or len(stored) != len(read):
                        continue
                    pairs = _same_cell(
                        stmt,
                        stmt,
                        _scoped_indices(term, array, read),
                        _scoped_indices(term, array, stored),
                        layout,
                        self._params,
                    )
                    pairs = pairs.intersect(isl.Map.identity(pairs.get_space()))
                    origin = self._origin.align_params(pairs.get_space())
                    pairs = pairs.align_params(origin.get_space()).intersect_domain(
                        origin
                    )
                    if not pairs.is_empty():
                        return self._pair_in(pairs), read
        return None

    def _computed_from_inputs(self, array: str) -> bool:
        """Whether ``array``, computed where it is read, reads only what nothing writes.

        Its statement no longer runs, and the dependences of what it read
        were carried over to the statements that read ``array``. Where those
        are arrays no statement of the term writes, such as the program's
        inputs, there were none, and a later substitution through ``array``
        drops nothing.
        """
        term = self._term
        written = {stmt.assignee.array for stmt in term.stmts}
        return all(
            name not in written
            for stmt in term.stmts
            if stmt.id in self._gone and stmt.assignee.array == array
            for kind, name, _indices, _part in _accesses(stmt, term)
            if kind == "read"
        )

    def _carried_over(
        self, producer: Stmt, gone: set[str], readers: Sequence[Stmt], array: str
    ) -> tuple[tuple[_Dep, ...], tuple[_Dep, ...]]:
        """The dependences of the program once ``array`` is computed where it is read.

        Those of the statements that no longer run (``gone``: the producer and
        the zeros) are dropped, and the reads of ``array`` are reads of what
        the producer read, at the cells the producer read at the instance
        that stored the cell: ``f[i + 1]`` read for ``f[j] = 0.5 * u[j] *
        u[j]`` reads ``u[i + 1]``. Each of those reads has a dependence with
        every write of its cell, in the direction the producer's read had:
        after a write that came before the producer's instance (``raw``), and
        before one that came after it (``war``), since the value read has to
        be the one the producer read. A statement whose sum reads such a cell
        that its own instruction writes has the pair :func:`_within_instances`
        lists, as it would for a read written out.
        """
        term = self._term
        layout = self._origin_layout
        instances = self._origin
        params = set(self._params)
        identity = isl.Map.identity(instances.get_space().map_from_set())
        kept = [
            dep for dep in self._deps if dep.source not in gone and dep.sink not in gone
        ]
        within = [dep for dep in self._within if dep.source not in gone]
        stored = producer.assignee.indices
        reads = [
            (name, indices, part)
            for kind, name, indices, part in _accesses(producer, term)
            if kind == "read"
        ]
        writes = [
            (stmt, name, indices, part)
            for stmt in term.stmts
            if stmt.id not in gone
            for kind, name, indices, part in _accesses(stmt, term)
            if kind == "write"
        ]
        carried: list[_Dep] = []
        for reader in readers:
            for kind, name, at, part in _accesses(reader, term):
                if kind != "read" or name != array:
                    continue
                renaming = {
                    index.name: _plain(value)
                    for index, value in zip(stored, at, strict=True)
                }
                to_producer = (
                    _same_cell(
                        reader,
                        producer,
                        _scoped_indices(term, array, at),
                        _scoped_indices(term, array, stored),
                        layout,
                        params,
                    )
                    .intersect_domain(instances)
                    .intersect_range(instances)
                )
                later = to_producer.apply_range(self._before)
                earlier = to_producer.apply_range(self._before.reverse())
                for read, indices, _producer_part in reads:
                    carried_read = _CarriedRead(producer.id, tuple(indices), tuple(at))
                    moved = tuple(
                        substitute(_plain(index), renaming) for index in indices
                    )
                    for writer, written, cells, writer_part in writes:
                        if written != read or len(cells) != len(moved):
                            continue
                        same = (
                            _same_cell(
                                reader,
                                writer,
                                _scoped_indices(term, read, moved),
                                _scoped_indices(term, written, cells),
                                layout,
                                params,
                            )
                            .intersect_domain(instances)
                            .intersect_range(instances)
                        )
                        after = same.intersect(later).subtract(identity).coalesce()
                        if not after.is_empty():
                            carried.append(
                                _Dep(
                                    kind="war",
                                    array=read,
                                    source=reader.id,
                                    sink=writer.id,
                                    source_indices=moved,
                                    sink_indices=cells,
                                    relation=after,
                                    source_part=part,
                                    sink_part=writer_part,
                                    carried_read=carried_read,
                                    through=array,
                                )
                            )
                        before = same.intersect(earlier).subtract(identity).coalesce()
                        if not before.is_empty():
                            carried.append(
                                _Dep(
                                    kind="raw",
                                    array=read,
                                    source=writer.id,
                                    sink=reader.id,
                                    source_indices=cells,
                                    sink_indices=moved,
                                    relation=before.reverse(),
                                    source_part=writer_part,
                                    sink_part=part,
                                    carried_read=carried_read,
                                    through=array,
                                )
                            )
                        if writer is reader and part == "sum" and writer_part == "":
                            mine = same.intersect(identity)
                            if not mine.is_empty():
                                within.append(
                                    _Dep(
                                        kind="war",
                                        array=read,
                                        source=reader.id,
                                        sink=reader.id,
                                        source_indices=cells,
                                        sink_indices=cells,
                                        relation=mine.coalesce(),
                                        source_part="sum",
                                        sink_part="",
                                        carried_read=carried_read,
                                        through=array,
                                        within_read=moved,
                                    )
                                )
        return (*kept, *carried), tuple(within)

    # {{{ math steps

    def rewrite(
        self,
        where: Any,
        by: Any,
        *,
        keep: Any = None,
        into: Any = None,
        equal_reads: bool = False,
    ) -> Schedule:
        """Compute what ``where`` stores by a theorem: its left side becomes its right.

        ``Schedule(single_layer).rewrite(single_layer.out, by=conjugate_form)``
        reads "the single layer, with out rewritten by the conjugate form":
        wherever what the kernel stores in ``out`` contains the theorem's left
        side, the schedule computes its right side instead. ``by=(f, g)``
        applies the theorems in order, each once, to the statement as the one
        before left it. A theorem is stated as "what the kernel says == what
        it should compute", and its variables bind terms of their own sorts
        (:mod:`loopty.rewriting`).

        A math step changes the expression, where a cast changes only the
        order, so it comes before the loops: one after a cast is refused,
        with where to put it. The kernel's body stays the math as written
        and the reference (:attr:`traced`); the schedule compiles the
        rewritten term (:attr:`term`), lowered as any other.

        With ``equal_reads=True``, repeated scalar variables can bind reads
        at different indices if isl establishes equality on this statement's
        domain. Each such index equality becomes a rewrite prerequisite.

        Each theorem's step is a row, proved by Lean over the reals or the
        complex numbers where Mathlib is, and tested on drawn inputs
        otherwise; each condition the theorem needs at the kernel is a row,
        decided by isl for indices and tested on the example inputs for
        data; ``where``'s class is ``approx`` after the step (an ``exact``
        output is refused); and the compiled schedule is compared with the
        native kernel, on its example inputs and at magnitude extremes. The
        rows are made when :meth:`facts` is first asked, never on import.
        """
        from loopty.rewriting import IllegalRewrite, Rows, identity_of, rewrite_term

        theorems = tuple(by) if isinstance(by, tuple | list) else (by,)
        kwargs: dict[str, Any] = {"by": by}
        if equal_reads:
            if keep is not None or into is not None:
                raise IllegalRewrite("equal_reads requires a scalar rewrite")
            kwargs["equal_reads"] = True
        if keep is not None:
            kwargs["keep"] = keep
        if into is not None:
            kwargs["into"] = into
        recipe = ("rewrite", (where,), kwargs)
        text = _call_text(recipe)
        array = self._array(where, text)
        shown = self._shown_array(array)
        taken = list(self._history[self.__dict__.get("_term_steps", 0) :])
        if taken:
            raise IllegalRewrite(
                f"{text} comes after {taken[0]}: a math step changes what the "
                "instances compute, and the steps after it are checked on what it "
                f"leaves, so it comes before the loops; put rewrite({shown}, ...) "
                f"before {taken[0]}"
            )
        if not theorems:
            raise IllegalRewrite(f"{text}: by= names no claim")
        from loopty.tolerance import output_class

        was = output_class(self._term, array, self._reassoc)
        if was == "exact":
            raise IllegalRewrite(
                f"{text}: {shown} is compared exact, bit for bit, and a claim "
                "rewrites it into another expression, which rounds otherwise; a "
                "math step is for an output whose class allows it, approx, as "
                "realize(...) is for one whose sum may be reordered"
            )
        cite = into is not None
        identities = [identity_of(theorem, text, cite=cite) for theorem in theorems]
        rewritten = rewrite_term(
            self._term,
            array,
            identities,
            text,
            shown,
            equal_reads=equal_reads,
            cite=cite,
        )
        if keep is not None or into is not None:
            from loopty.rewriting import structural

            rewritten = structural(
                rewritten,
                self._source,
                keep=keep,
                into=into,
                text=text,
                shown=shown,
                at=_called_at(),
            )
        if rewritten.into is None:
            from loopty.rewriting import set_aside

            rewritten = dataclasses.replace(
                rewritten, after=set_aside(self._term, rewritten.after)
            )
        out = Schedule(
            self._source,
            target=self._target,
            sizes=dict(self._sizes),
            _layouts=dict(self._layouts),
            _term=rewritten.after,
            _names_from=(
                rewritten.into
                if rewritten.into is not None
                else self.__dict__.get("_names_from")
            ),
        )
        out._traced = self.traced
        out._made_at = self._made_at
        out._examples = self._examples
        out._history = (*self._history, text)
        out._steps = (*self._steps, recipe)
        at = _called_at()
        out._steps_at = (*self._steps_at, at)
        out._precomputes = self.__dict__.get("_precomputes", ())
        out._tabulates = self.__dict__.get("_tabulates", ())
        out._implementations = self.__dict__.get("_implementations", ())
        out._term_steps = len(out._steps)
        for name in ("_blocks", "_walk", "_made_by", "_expanded_aliases"):
            if name in self.__dict__:
                out.__dict__[name] = self.__dict__[name]
        for orig_binder, loop_name in out.__dict__.get("_expanded_aliases", ()):
            if loop_name in out._order:
                out._loops.setdefault((orig_binder, None, ()), (loop_name,))
        if out.__dict__.get("_blocks") is not None:
            out._sums_loops(out._blocks, out.__dict__.get("_walk"))
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("math", steps, detail, target=False)

        rows = Rows(
            rewritten,
            out,
            self._source,
            at or self._kernel_where(),
            identifier,
            out._fact_id("math", steps, "compared"),
        )
        out._rewrites = (*self.__dict__.get("_rewrites", ()), rows)
        return out

    @property
    def rewrites(self) -> tuple[Any, ...]:
        """The math steps taken, each a :class:`loopty.rewriting.Rewritten`."""
        return tuple(rows.rewritten for rows in self.__dict__.get("_rewrites", ()))

    # {{{ term steps: precompute, recompute, tabulate

    def _term_step_refused(self, text: str, put: str) -> None:
        """Refuse a term step taken after any other step, saying where to put it.

        A term step changes what the instances compute or which arrays there
        are, and every later step is checked on the term it leaves, so it
        comes first, as :meth:`rewrite` does.
        """
        from loopty.precompute import IllegalPrecompute

        taken = self._history[self.__dict__.get("_term_steps", 0) :]
        if taken:
            raise IllegalPrecompute(
                f"{text} comes after {taken[0]}: a term step changes what the "
                "instances compute or which arrays there are, and the steps after "
                "it are checked on what it leaves, so it comes before the loops; "
                f"put {put} before {taken[0]}"
            )

    def implement(self, where: Any, *, using: Any, inputs: tuple[Any, ...]) -> Schedule:
        """Implement a final assignment or one expression in it by a library call.

        Pass an output array or a selector such as ``k.y.call(exp, reading=k.x)``.
        Give the input arrays in the order the declared reference takes them.
        Its expansion must match the selected expression exactly. The symbol's
        numerical agreement remains an assumption in :meth:`facts`. A nested
        call also requires a separate assumption about the complete output.
        """
        from loopty.implementation import implement

        return implement(self, where, using, inputs)

    def _from_term(
        self, after: Term, text: str, recipe: tuple[str, tuple, dict]
    ) -> Schedule:
        """The schedule built again from the term a term step left, as :meth:`rewrite`.

        The kernel's body stays the math as written (:attr:`traced`), and
        the steps, the examples and the rows of the term steps so far come
        along.
        """
        out = Schedule(
            self._source,
            target=self.__dict__.get("_raw_target", self._target),
            sizes=dict(self._sizes),
            _layouts=dict(self._layouts),
            _term=after,
            _names_from=self.__dict__.get("_names_from"),
        )
        out._traced = self.traced
        out._made_at = self._made_at
        out._examples = self._examples
        out._history = (*self._history, text)
        out._steps = (*self._steps, recipe)
        out._steps_at = (*self._steps_at, _called_at())
        out._rewrites = self.__dict__.get("_rewrites", ())
        out._precomputes = self.__dict__.get("_precomputes", ())
        out._tabulates = self.__dict__.get("_tabulates", ())
        out._implementations = self.__dict__.get("_implementations", ())
        out._term_steps = len(out._steps)
        out._reassoc = frozenset(self._reassoc)
        out._facts = tuple(self._facts)
        for name in ("_blocks", "_walk", "_made_by", "_expanded_aliases"):
            if name in self.__dict__:
                out.__dict__[name] = self.__dict__[name]
        for orig_binder, loop_name in out.__dict__.get("_expanded_aliases", ()):
            if loop_name in out._order:
                out._loops.setdefault((orig_binder, None, ()), (loop_name,))
        return out

    def _axis_items(
        self, over: Any, text: str
    ) -> tuple[tuple[str, str, str, str], ...]:
        """``over=`` as ``(kind, name, spelled, shown)``: loops and index arrays."""
        items = tuple(over) if isinstance(over, tuple | list) else (over,)
        out = []
        for item in items:
            if isinstance(item, _Several):
                raise ValueError(f"{text}: {item.message}")
            if isinstance(item, Loop):
                self._own(item, text)
                binder = item.binder
                if binder is None or item.part or item.made is not None:
                    raise ValueError(
                        f"{text}: over= takes loops of the source, and {item!r} is "
                        "one a step made"
                    )
                out.append(("loop", binder.name, binder.binder, repr(item)))
            elif isinstance(item, Array | Kept):
                name = self._array(item, text)
                out.append(("array", name, name, repr(item)))
            else:
                raise TypeError(
                    self._wanted(item, text, "loop", "loop or index array")
                )
        return tuple(out)

    def _part_array(self, where: Any, text: str) -> str:
        array = where.array if isinstance(where, Expression) else where
        return self._array(array, text)

    # {{{ streaming, derived: split a sum, keep it running, offset it

    def _array_sums(self, key: Any) -> tuple[str, ...]:
        """The loops of the sums ``f.o.j`` names, before a step made others of them."""
        from loopty.handles import binders_of

        arrays = self._handles.arrays(key.labels)
        array = arrays.get(key.array, key.array)
        spelled = {
            binder.name: binder.binder
            for binder in binders_of(self._term)
            if binder.sum
        }
        found: list[str] = []
        for stmt in self._term.stmts:
            if stmt.assignee.array != array:
                continue
            for position, (reduction, _enclosing) in enumerate(
                _reduction_nesting(stmt.expr)
            ):
                lowered = self._lowering.reduction_inames.get(
                    f"{stmt.id}:{position}", reduction.inames
                )
                for name, low in zip(reduction.inames, lowered, strict=False):
                    if spelled.get(name, name) == key.binder and low not in found:
                        found.append(low)
        return tuple(found)

    def _derivation_order(self, text: str, put: str) -> None:
        """Refuse a derivation step after a cast, as a math step is refused."""
        from loopty.streaming import IllegalStreaming

        taken = self._history[self.__dict__.get("_term_steps", 0) :]
        if taken:
            raise IllegalStreaming(
                f"{text} comes after {taken[0]}: a math step changes what the "
                "instances compute, and the steps after it are checked on what it "
                f"leaves, so it comes before the loops; put {put} before {taken[0]}"
            )

    def _derive(
        self,
        after: Term,
        text: str,
        recipe: tuple[str, tuple, dict],
        array: str,
        step: Any,
        kept: tuple[Any, ...] = (),
    ) -> Schedule:
        """The schedule built again from the term a derivation step left, rows too."""
        from loopty.rewriting import Rewritten
        from loopty.streaming import Derived

        out = self._from_term(after, text, recipe)
        rewritten = Rewritten(
            array=array,
            shown=self._shown_array(array),
            text=text,
            before=self._term,
            after=after,
            steps=(),
            kept=tuple(kept),
        )
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("math", steps, detail, target=False)

        rows = Derived(
            rewritten,
            step,
            out,
            self._source,
            out._steps_at[-1] or self._kernel_where(),
            identifier,
            out._fact_id("math", steps, "compared"),
        )
        out._rewrites = (*out._rewrites, rows)
        return out

    def _sums_loops(self, blocks: Any, walk: Any) -> None:
        """Name the loops the derivation made by the sums' handle: ``f.o.j.outer``.

        After a split the outer sums are the blocks and the inner ones the
        keys; after ``running`` the outer is the walk's loop.
        """
        from loopty.handles import SumsKey

        key = SumsKey((), blocks.array, blocks.spelled)
        outer: list[str] = []
        inner: list[str] = []
        for stmt in self._term.stmts:
            for position, (reduction, _enclosing) in enumerate(
                _reduction_nesting(stmt.expr)
            ):
                lowered = self._lowering.reduction_inames.get(
                    f"{stmt.id}:{position}", reduction.inames
                )
                for name, low in zip(reduction.inames, lowered, strict=False):
                    if name == blocks.t and low not in outer:
                        outer.append(low)
                    if name in blocks.j and low not in inner:
                        inner.append(low)
        if walk is not None:
            outer = [walk.t]
        root = Loop(self._handles, key)
        self._loops[(key, None, ())] = _Gone(
            f"split({root!r}, {blocks.factor})", (root.outer, root.inner)
        )
        if outer:
            self._loops[(key, None, ("outer",))] = tuple(outer)
        if inner:
            self._loops[(key, None, ("inner",))] = tuple(inner)

    def _split_sums(self, loop: Loop, factor: int) -> Schedule:
        """``split(f.o.j, 4)``: o's sums over j, a block at a time, in the math."""
        from loopty.streaming import IllegalStreaming, Step, split_sums
        from loopty.tolerance import output_class

        text = f"split({loop!r}, {factor})"
        recipe = ("split", (loop, factor), {})
        self._own(loop, text)
        key = loop.binder
        array = self._handles.arrays(key.labels).get(key.array, key.array)
        self._derivation_order(text, text)
        if self.__dict__.get("_blocks") is not None:
            raise IllegalStreaming(
                f"{text}: {self.__dict__['_blocks'].array}'s sums are split already; "
                "a schedule derives one walk"
            )
        was = output_class(self._term, array, self._reassoc)
        shown = self._shown_array(array)
        if was == "exact":
            raise IllegalStreaming(
                f"{text}: {shown} is compared exact, bit for bit, and splitting its "
                "sums into block sums adds them in another order; a split in the "
                "math is for an output whose class allows it, approx, as "
                "realize(...) is for one whose sum may be reordered"
            )
        after, blocks = split_sums(self._term, array, key.binder, factor, text)
        stmt = after.stmt(blocks.stmt)
        reductions = [
            node
            for node in _reduction_nesting(stmt.expr)
            if node[0].inames == (blocks.t,)
        ]
        decided = []
        for reduction, _enclosing in reductions:
            inner = reduction.body
            seen = _streaming_project(inner.domain, blocks.t, inner.inames)
            decided.append(
                (
                    f"{text}: every block t of {shown}'s sums over {key.binder} "
                    f"has a key, {key.binder} // {factor} == t",
                    reduction.domain.subtract(
                        seen.align_params(reduction.domain.get_space())
                    ),
                )
            )
        step = Step(
            kind="split",
            words=(
                f"{text}: over the reals, each of {shown}'s sums over {key.binder} is "
                f"the sum over its blocks t of the sum over the {key.binder} of "
                f"block t, {key.binder} // {factor} == t; each {key.binder} is in "
                "one block (fiber_exchange)"
            ),
            reason="lanky.known.fiber_exchange",
            decided=tuple(decided[:1]),
            blocks=blocks,
        )
        out = self._derive(after, text, recipe, array, step)
        out._blocks = blocks
        out._walk = None
        out._made_by = {blocks.stmt: "split"}
        out._sums_loops(blocks, None)
        return out

    def running(
        self, sums: Any, *, keep: Any, dtype: Any | None = None
    ) -> Schedule:
        """Keep each sum ``sums`` names running, one cell per block, in ``keep``.

        ``running(f.o.j.outer, keep=("O", "l"))`` reads "keep o's sums over
        the blocks running, in O and l". Each sum becomes a state: what is
        added beside the sum is its start, stored in the cell before a row's
        first block, each block's cell is the cell before plus the block, and
        the statement reads the cell after its row's last block. A sink,
        ``exp(sink[h]) + reduce_sum(...)``, is just the start of its state.
        All of a statement's states share one walk over the blocks, inside
        the loops every state reads, and are the schedule's own arrays,
        ``streamed.O``, which ``contract`` takes.

        isl decides that the blocks of every row are consecutive, so each
        cell but the first is stored by the block before it, and that every
        row has a block; a sum whose blocks have a gap is refused with isl's
        witness. Over the reals the last cell holds the start plus every
        block (lanky's ``running_sum``), tested on drawn inputs.

        ``running(f.o.j, keep=...)`` keeps the sums over the keys
        themselves running, one cell per key. Pass ``dtype=np.float32`` to
        accumulate running states in a wider precision than the output array.
        """
        from loopty.streaming import IllegalStreaming, Step, running_term

        names = (keep,) if isinstance(keep, str) else tuple(keep)
        options = [f"keep={_keep_text(names)}"]
        kwargs: dict[str, Any] = {"keep": keep}
        if dtype is not None:
            options.append(f"dtype={dtype!r}")
            kwargs["dtype"] = dtype
        text = f"running({sums!r}, {', '.join(options)})"
        recipe = ("running", (sums,), kwargs)
        if not isinstance(sums, Loop) or not sums.sums:
            raise IllegalStreaming(
                f"{text}: running keeps an array's sums running, named through the "
                "array, f.o.j, or after a split, the sums over its blocks, "
                f"f.o.j.outer; {sums!r} is no array's sums"
            )
        self._own(sums, text)
        self._derivation_order(text, text)
        key = sums.binder
        array = self._handles.arrays(key.labels).get(key.array, key.array)
        blocks = self.__dict__.get("_blocks")
        if self.__dict__.get("_walk") is not None:
            raise IllegalStreaming(
                f"{text}: {array}'s sums are kept running already; a schedule "
                "derives one walk"
            )
        if sums.part == ("outer",):
            if blocks is None or blocks.spelled != key.binder:
                raise IllegalStreaming(
                    f"{text}: {sums!r} is the sums over the blocks a split makes, and "
                    f"{key.binder} is not split; split it first, "
                    f"split({Loop(self._handles, key)!r}, ...)"
                )
            wanted = blocks.t

            def targets(stmt: Stmt) -> list[Any]:
                return [
                    reduction
                    for reduction in _streaming_top(stmt.expr)
                    if reduction.inames == (wanted,)
                ]

        elif not sums.part:
            if blocks is not None and blocks.spelled == key.binder:
                raise IllegalStreaming(
                    f"{text}: {sums!r} is split into blocks; keep the sums over the "
                    f"blocks running, running({sums!r}.outer, ...)"
                )
            from loopty.handles import binders_of

            spelled = {
                binder.name: binder.binder
                for binder in binders_of(self._term)
                if binder.sum
            }

            def targets(stmt: Stmt) -> list[Any]:
                return [
                    reduction
                    for reduction in _streaming_top(stmt.expr)
                    if len(reduction.inames) == 1
                    and spelled.get(reduction.inames[0], reduction.inames[0])
                    == key.binder
                ]

        else:
            raise IllegalStreaming(
                f"{text}: running keeps the sums over the blocks running, "
                f"{Loop(self._handles, key)!r}.outer, and not {sums!r}"
            )
        from loopty.tolerance import output_class

        if output_class(self._term, array, self._reassoc) == "exact":
            raise IllegalStreaming(
                f"{text}: {self._shown_array(array)} is compared exact, bit for "
                "bit, and a running sum adds its start and its terms in another "
                "order; running is for an output whose class allows it, approx, "
                "as realize(...) is for one whose sum may be reordered"
            )
        at = _called_at() or self._kernel_where()
        after, walk, kept = running_term(
            self._term, array, targets, names, text, at, "running", dtype=dtype
        )
        shown = self._shown_array(array)
        loops = walk.loops
        spelled_rows = ", ".join(
            dict(zip(after.stmt(walk.stmts[0]).inames,
                     after.stmt(walk.stmts[0]).spelled, strict=False)).get(n, n)
            for n in walk.rows
        )
        made = dict(self.__dict__.get("_made_by", {}))
        made.update(dict(walk.made))
        for identifier in walk.stmts:
            made[identifier] = "split, running" if blocks is not None else "running"
        output = after.stmt(walk.stmts[0])
        named = dict(zip(output.inames, output.spelled, strict=False))
        starts = ", ".join(
            f"{state.name} from "
            + (
                "0"
                if state.start_value is None
                else _streaming_shown(state.start_value, named)
            )
            for state in walk.states
        )
        step = Step(
            kind="running",
            words=(
                f"{text}: over the reals, after a row's last block each state holds "
                f"its start and the sum over the row's blocks, {starts}, as "
                f"{shown}'s statement adds them (running_sum_between)"
            ),
            reason="lanky.known.running_sum_between",
            walk=walk,
            decided=(
                (
                    f"{text}: the blocks of each row ({spelled_rows}) are one after "
                    "another, so every cell but the first is stored by the block "
                    "before it",
                    None,
                ),
                (
                    (
                        f"{text}: every instance of {shown}'s statement has a block, "
                        "so a running state reaches it"
                    )
                    if not walk.empty
                    else (
                        f"{text}: an instance of {shown}'s statement with no block "
                        "stores what is added beside its sums, a sum over nothing "
                        "being 0, and every other has a block"
                    ),
                    None,
                ),
                _one_first_cell(text, shown, after, walk),
            ),
            needs=(2,),
            kept=kept,
            stmts=tuple(
                identifier
                for state in walk.states
                for identifier in (*state.start, state.step)
            )
            + walk.stmts,
        )
        del loops
        out = self._derive(after, text, recipe, array, step, kept)
        out._blocks = blocks
        out._walk = walk
        out._made_by = made
        if blocks is not None:
            out._sums_loops(blocks, walk)
        return out

    def offset(
        self,
        where: Any,
        *,
        by: Any,
        keep: Any,
        weights: str | None = None,
        rescale: str | None = None,
        dtype: Any | None = None,
    ) -> Schedule:
        """Take an offset of ``where`` out of every exponential of the running states.

        ``offset(f.s, by=running_max, keep="m")`` reads "offset the scores s
        by their running max, kept in m". Each running state whose block adds
        ``exp(x) * f``, ``x`` reading ``s``, is kept scaled by ``exp(-m)``:
        the running maximum ``m`` starts at the exponent of the states' start
        (a sink's ``sink[h]``) or, where there is none, at the largest ``x``
        of the row's first block, and moves to the largest ``x`` of each
        block; each block rescales what came before by ``exp(m_old - m_new)``.
        The output reads the states as a ratio, where the factor cancels, or
        through ``log(l)``, which becomes ``m + log(l)`` (a log-sum-exp); an
        output that reads them otherwise is refused.

        When ``weights`` is named (e.g. ``weights="P"``), one assignment
        materializes ``exp(x - m_new)`` per block and every running state
        reads it instead of recomputing the exponential. When ``rescale`` is
        named (e.g. ``rescale="alpha"``), one pinned assignment materializes
        ``exp(m_old - m_new)`` per block and every running state reuses it.
        Pass ``dtype=np.float32`` to store the offset, weights, and rescale
        arrays in a chosen precision.

        Over the reals a running sum kept at any scale is the running sum
        times its last scale (lanky's ``rescaled_running_sum``), so every
        offset gives the same output: the running maximum needs no reason of
        its own, and only the float range depends on it. Every weight of a
        block is then at most one.
        """
        from loopty.streaming import IllegalStreaming, RunningMax, Step, offset_term

        options = [f"by={by!r}", f"keep={keep!r}"]
        kwargs: dict[str, Any] = {"by": by, "keep": keep}
        if weights is not None:
            options.append(f"weights={weights!r}")
            kwargs["weights"] = weights
        if rescale is not None:
            options.append(f"rescale={rescale!r}")
            kwargs["rescale"] = rescale
        if dtype is not None:
            options.append(f"dtype={dtype!r}")
            kwargs["dtype"] = dtype
        text = f"offset({where!r}, {', '.join(options)})"
        recipe = ("offset", (where,), kwargs)
        x_array = self._array(where, text)
        self._derivation_order(text, text)
        if not isinstance(by, RunningMax):
            raise IllegalStreaming(
                f"{text}: by= is the offset to take, and the one loopty takes is the "
                "running maximum, by=running_max (from loopty import running_max)"
            )
        walk = self.__dict__.get("_walk")
        if walk is None:
            raise IllegalStreaming(
                f"{text}: no running sum holds exp({self._shown_array(x_array)}) yet; "
                "keep the sums running first, running(...)"
            )
        at = _called_at() or self._kernel_where()
        after, walk2, kept = offset_term(
            self._term,
            walk,
            x_array,
            keep,
            text,
            at,
            "offset",
            weights=weights,
            rescale=rescale,
            dtype=dtype,
        )
        made = dict(self.__dict__.get("_made_by", {}))
        made.update(dict(walk2.made))
        for state in walk2.states:
            made[state.step] = f"{made.get(state.step, '')}, offset".strip(", ")
            for identifier in state.start:
                made[identifier] = f"{made.get(identifier, '')}, offset".strip(", ")
        shown = self._shown_array(walk.array)
        states = " and ".join(state.name for state in walk.states)
        kept_as = "is" if len(walk.states) == 1 else "are"
        if walk2.read_as == "log":
            logs = (
                f"log({states}) is read as {keep} + log({states})"
                if len(walk.states) == 1
                else f"a log of them is read as {keep} + the log"
            )
            through = (
                f"log({states})" if len(walk.states) == 1 else "a log, or as a ratio"
            )
            words = (
                f"{text}: over the reals, {shown} after the last block is unchanged "
                f"when {states} {kept_as} kept scaled by exp(-{keep}[t]), whatever "
                f"{keep} holds, and {logs} "
                "(rescaled_running_sum_between, exp_of_a_sum, distribute, "
                "log_of_a_product)"
            )
            how = (
                f"{text}: {shown} reads {states} through {through}, so the "
                f"factor exp(-{keep}) comes out of the log as + {keep}"
            )
        else:
            words = (
                f"{text}: over the reals, {shown} after the last block is unchanged "
                f"when {states} {kept_as} kept scaled by exp(-{keep}[t]), whatever "
                f"{keep} holds (rescaled_running_sum_between, exp_of_a_sum, distribute)"
            )
            how = (
                f"{text}: {shown} reads {states} as a ratio, so the factor "
                f"exp(-{keep}) cancels"
            )
        step = Step(
            kind="offset",
            words=words,
            reason="lanky.known.rescaled_running_sum_between",
            decided=(
                _one_first_cell(text, shown, after, walk2),
                (how, None, "structure"),
            ),
            needs=(0,),
            walk=walk2,
            walk_before=walk,
            kept=kept,
            stmts=(
                *walk2.offset.start,
                *walk2.offset.copies,
                walk2.offset.step,
                *((walk2.weights_stmt,) if walk2.weights_stmt is not None else ()),
                *((walk2.rescale_stmt,) if walk2.rescale_stmt is not None else ()),
                *(
                    identifier
                    for state in walk2.states
                    for identifier in (*state.start, state.step)
                ),
                *walk2.stmts,
            ),
        )
        out = self._derive(after, text, recipe, walk.array, step, kept)
        out._blocks = self.__dict__.get("_blocks")
        out._walk = walk2
        out._made_by = made
        if out._blocks is not None:
            out._sums_loops(out._blocks, walk2)
        return out

    def split_reduce(
        self,
        walk_loop: Any,
        *,
        parts: int,
        keep: Any = None,
    ) -> Schedule:
        """Split a streaming walk into ``parts`` parallel slices plus an associative
        merge.

        ``split_reduce(attn.o.j.outer, parts=4, keep=("O_part", "l_part", "m_part"))``
        partitions the streaming walk dimension into ``parts`` disjoint slices
        ``p in Fin[parts]`` (``t = parts * q + p``):

        * **Stage 1** runs an independent streaming accumulation per slice
          ``p`` in parallel across work-groups and writes the partial
          accumulators ``keep`` (e.g. ``O_part``, ``l_part``, ``m_part``).
        * **Stage 2** runs in a separate top-level loop nest with fresh output
          loops, merging the partial states (and any additive/sink start term
          such as ``sink[h]``) via the associative merge operator into the
          final output.

        For online-softmax walks (``running(...).offset(...)``), the ledger
        cites ``("loopty.stdlib.attention", "merged_parts")`` (and
        ``("loopty.stdlib.attention", "sink_merge")`` when a sink/start term
        is present), verified through ``lanky``'s ``AttentionLemmaLibrary``
        plugin. On OpenCL, ``launch_plan(sched, ...)`` lowers Stage 1 and
        Stage 2 directly into a 2-kernel :class:`~loopty.launches.LaunchPlan`
        with pooled device buffers and event chaining.
        """
        from loopty.streaming import (
            IllegalStreaming,
            Step,
            _over,
            split_reduce_term,
        )

        options = [f"parts={parts!r}"]
        kwargs: dict[str, Any] = {"parts": parts}
        if keep is not None:
            options.append(f"keep={keep!r}")
            kwargs["keep"] = keep
        text = f"split_reduce({walk_loop!r}, {', '.join(options)})"
        recipe = ("split_reduce", (walk_loop,), kwargs)
        if not isinstance(walk_loop, Loop):
            raise IllegalStreaming(
                f"{text}: split_reduce expects a streaming walk loop handle "
                f"(such as o.j.outer), got {walk_loop!r}"
            )
        self._own(walk_loop, text)
        self._derivation_order(text, text)
        if self.__dict__.get("_split_reduce") is not None:
            raise IllegalStreaming(
                f"{text}: the streaming walk has already been split by split_reduce"
            )
        walk = self.__dict__.get("_walk")
        if walk is None:
            raise IllegalStreaming(
                f"{text}: no streaming walk to split yet; derive a walk with "
                "running(...) (and optionally offset(...)) first"
            )
        walk_iname = self._loop(walk_loop, text)
        if walk_iname != walk.t:
            raise IllegalStreaming(
                f"{text}: {walk_loop!r} resolves to loop {walk_iname}, not the "
                f"streaming walk loop {walk.t}"
            )
        at = _called_at() or self._kernel_where()
        after, sr, kept = split_reduce_term(
            self._term, walk, parts, keep, text, at, "split_reduce"
        )
        made = dict(self.__dict__.get("_made_by", {}))
        made.update(dict(sr.made))

        # ISL check: mapping slice_blocks back via t = parts * q + p covers
        # walk.blocks exactly.
        s_dims = list(sr.slice_blocks.get_var_names(isl.dim_type.set))
        s_params = ", ".join(sr.slice_blocks.get_var_names(isl.dim_type.param))
        t_name = walk.t
        img_dims = [d for d in s_dims if d not in (sr.p, sr.q)]
        # Reconstruct walk.loops order: (*rows, t, *rest)
        target_dims = [*sr.rows, t_name, *sr.rest]
        eqs = [
            f"{d}_ = {d}" for d in img_dims
        ] + [f"{t_name}_ = {parts} * {sr.q} + {sr.p}"]
        target_str = ", ".join(f"{d}_" for d in target_dims)
        back_map = isl.Map(
            f"[{s_params}] -> {{ [{', '.join(s_dims)}] -> [{target_str}] : "
            f"{' and '.join(eqs)} }}"
        )
        reconstructed = sr.slice_blocks.apply(
            back_map.align_params(sr.slice_blocks.get_space())
        )
        for idx_d, dname in enumerate(target_dims):
            reconstructed = reconstructed.set_dim_name(isl.dim_type.set, idx_d, dname)
        orig_blocks = _over(walk.blocks, target_dims)
        reconstructed = reconstructed.align_params(orig_blocks.get_space())
        orig_blocks = orig_blocks.align_params(reconstructed.get_space())
        cover_diff = orig_blocks.subtract(reconstructed).union(
            reconstructed.subtract(orig_blocks)
        ).coalesce()

        # Verify zero shared loops between Stage 1 and Stage 2.
        s1_inames = {
            iname
            for sid in sr.stage1_stmts
            for iname in after.stmt(sid).inames
        }
        s2_inames = {
            iname
            for sid in sr.stage2_stmts
            for iname in after.stmt(sid).inames
        }
        if s1_inames & s2_inames:
            raise IllegalStreaming(
                f"{text}: internal error: Stage 1 and Stage 2 share loops "
                f"{sorted(s1_inames & s2_inames)}"
            )

        shown = self._shown_array(walk.array)
        partials_shown = ", ".join(sr.partial_names)
        if walk.offset is not None:
            if sr.has_sink:
                cited: tuple[str | tuple[str, str], ...] = (
                    ("loopty.stdlib.attention", "merged_parts"),
                    ("loopty.stdlib.attention", "sink_merge"),
                )
                reason = (
                    "loopty.stdlib.attention.merged_parts, "
                    "loopty.stdlib.attention.sink_merge"
                )
                words = (
                    f"{text}: over the reals, merging {parts} disjoint partial "
                    f"states ({partials_shown}) with the start/sink term leaves "
                    f"{shown} unchanged (merged_parts, sink_merge)"
                )
            else:
                cited = (("loopty.stdlib.attention", "merged_parts"),)
                reason = "loopty.stdlib.attention.merged_parts"
                words = (
                    f"{text}: over the reals, merging {parts} disjoint partial "
                    f"states ({partials_shown}) leaves {shown} unchanged "
                    "(merged_parts)"
                )
        else:
            cited = ()
            reason = "associative sum over disjoint slices"
            words = (
                f"{text}: over the reals, summing {parts} disjoint partial "
                f"accumulators ({partials_shown}) leaves {shown} unchanged"
            )

        step = Step(
            kind="split_reduce",
            words=words,
            reason=reason,
            decided=(
                (
                    f"{text}: the {parts} slices partition every row's blocks "
                    "disjointly and exhaustively (t = parts * q + p)",
                    cover_diff,
                ),
                (
                    f"{text}: each non-empty slice's blocks are consecutive and "
                    "every output row has at least one non-empty slice",
                    None,
                ),
                (
                    f"{text}: Stage 1 ({partials_shown}) and Stage 2 ({shown}) "
                    "share no loop, separating into two independent phases",
                    None,
                    "structure",
                ),
            ),
            kept=kept,
            stmts=(*sr.stage1_stmts, *sr.stage2_stmts),
            cited=cited,
            split_reduce=sr,
        )
        out = self._derive(after, text, recipe, walk.array, step, kept)
        out._blocks = self.__dict__.get("_blocks")
        out._walk = None
        out._split_reduce = sr
        out._made_by = made
        return out

    def listing(self) -> str:
        """The program the schedule compiles, as loops and statements.

        After ``split``, ``running`` and ``offset`` it is the loop they
        derived, each statement with the step that made it, so a reader sees
        the state FlashAttention keeps without writing it.
        """
        from loopty.streaming import FIRST_BLOCK, listing

        roles: dict[str, str] = {}
        walk = self.__dict__.get("_walk")
        if walk is not None:
            states = [*walk.states, *([walk.offset] if walk.offset else [])]
            for state in states:
                for identifier in state.start:
                    roles[identifier] = "the cell before the row's first block"
                for identifier in state.copies:
                    roles[identifier] = FIRST_BLOCK.format(keep=state.name)
                roles[state.step] = "each block of the row, after the one before"
            if walk.weights_stmt is not None:
                roles[walk.weights_stmt] = "each block of the row, after the one before"
            if walk.rescale_stmt is not None:
                roles[walk.rescale_stmt] = "each block of the row, after the one before"
            for identifier in walk.stmts:
                roles[identifier] = "after the row's last block"
        return listing(
            self._term, self.__dict__.get("_made_by", {}), repr(self), roles
        )

    # }}}

    def expand_reduction(
        self,
        stmt_or_out: Any,
        *,
        over: Any = None,
    ) -> Schedule:
        """Expand a ``reduce_sum`` statement into explicit accumulation loops.

        Rewrites a statement of the form::

            for ti, h:
                out[ti, h] = reduce_sum(body for p in ... for m in ...)

        into a two-statement :class:`~loopty.term.Term`::

            for ti:
                for h_zero:
                    out[ti, h_zero] = 0
                for p:
                    for m:
                        for h:
                            out[ti, h] += body

        When the original statement already accumulates (``+=``), no zeroing
        statement is emitted. Supports dense and ragged reduction binders as
        well as multi-binder reductions.

        Parameters
        ----------
        stmt_or_out:
            An output array handle (``k.u_H``), a statement handle
            (``k.u_H.writes[0]``), or a reduction binder loop handle
            (``k.p``) identifying the reduction statement to expand.
        over:
            Optional loop handle or tuple of loop handles. When naming
            statement loop(s) (e.g. ``over=k.h``), those loops move inside the
            expanded reduction binders; when naming reduction binder(s) (e.g.
            ``over=(k.m, k.p)`` or ``over=k.p``), those reduction binders are
            expanded in the given order. When ``None``, all reduction binders
            are expanded outside the trailing independent statement loop(s).
        """
        from loopty.term import Reduction, expand_reduction_term

        kwargs: dict[str, Any] = {}
        if over is not None:
            kwargs["over"] = over
        recipe = ("expand_reduction", (stmt_or_out,), kwargs)
        text = _call_text(recipe)
        self._term_step_refused(text, text)

        # Resolve target statement id.
        if isinstance(stmt_or_out, Statement):
            self._own(stmt_or_out, text)
            stmt_id = stmt_or_out.id
        elif isinstance(stmt_or_out, Loop):
            iname = self._loop(stmt_or_out, text)
            if iname not in self._reductions:
                raise ValueError(
                    f"{text}: {stmt_or_out!r} is not a reduction binder loop"
                )
            key = self._reductions[iname]
            if key in self._nested_in:
                raise ValueError(
                    f"{text}: {stmt_or_out!r} belongs to a nested reduction; "
                    "only outermost reduce_sum statements can be expanded"
                )
            stmt_id = key.rsplit(":", 1)[0]
        elif isinstance(stmt_or_out, Array | Kept):
            array = self._array(stmt_or_out, text)
            candidates = [
                s
                for s in self._term.stmts
                if s.assignee.array == array
                and (
                    (isinstance(s.expr, Reduction) and s.expr.op == "sum")
                    or (
                        isinstance(s.expr, prim.Sum)
                        and len(s.expr.children) == 2
                        and any(
                            isinstance(c, Reduction) and c.op == "sum"
                            for c in s.expr.children
                        )
                    )
                )
            ]
            if not candidates:
                raise ValueError(
                    f"{text}: no statement writing {stmt_or_out!r} has a "
                    "top-level reduce_sum(...)"
                )
            if len(candidates) > 1:
                raise ValueError(
                    f"{text}: multiple statements write {stmt_or_out!r} with "
                    "reduce_sum(...); pass a statement handle such as "
                    f"{stmt_or_out!r}.writes[0]"
                )
            stmt_id = candidates[0].id
        else:
            raise TypeError(
                f"{text}: expected an output array, statement, or reduction "
                f"loop handle, not {stmt_or_out!r}"
            )

        stmt = self._term.stmt(stmt_id)
        inner_loops: tuple[str, ...] | None = None
        binders: tuple[str, ...] | None = None
        if over is not None:
            raw_over = tuple(over) if isinstance(over, tuple | list) else (over,)
            if not raw_over:
                raise ValueError(f"{text}: over= cannot be empty")
            resolved_over = tuple(self._loop(h, text) for h in raw_over)
            in_stmt = [n for n in resolved_over if n in stmt.inames]
            in_red = [
                n
                for n in resolved_over
                if self._reductions.get(n) == f"{stmt_id}:0"
            ]
            if len(in_stmt) == len(resolved_over):
                inner_loops = resolved_over
            elif len(in_red) == len(resolved_over):
                # Map lowered reduction inames back to term reduction binder names.
                red_map: dict[str, str] = {}
                key0 = f"{stmt_id}:0"
                lowered_names = self._lowering.reduction_inames.get(key0)
                red_node = (
                    stmt.expr
                    if isinstance(stmt.expr, Reduction)
                    else next(
                        c
                        for c in stmt.expr.children
                        if isinstance(c, Reduction) and c.op == "sum"
                    )
                )
                if lowered_names is not None:
                    for orig, low in zip(
                        red_node.inames, lowered_names, strict=True
                    ):
                        red_map[low] = orig
                binders = tuple(red_map.get(n, n) for n in resolved_over)
            else:
                raise ValueError(
                    f"{text}: over= must name either statement loops of "
                    f"{self._stmt_shown(stmt_id)} or reduction binders of its "
                    "reduce_sum, not a mix or unrelated loops"
                )

        expanded = expand_reduction_term(
            self._term,
            stmt_id,
            inner_loops=inner_loops,
            binders=binders,
        )

        # Apply the exactness gate when expanding reassociates floating-point sums.
        if expanded.reassociates and not expanded.is_integer:
            if expanded.exactness == "exact":
                shown = self._shown_array(expanded.array)
                message = (
                    f"{text} illegal: expanding the reduction into {shown} "
                    "changes its accumulation order, which reassociates an "
                    "exact reduction"
                )
                raise IllegalCast(
                    message,
                    witness=None,
                    fact=self._fact(
                        "exactness",
                        f"the accumulation into {shown} may be reassociated",
                        status="refuted",
                        witness=None,
                        detail=f"the accumulation into {expanded.array} is exact",
                        step=recipe,
                        reason=message,
                        about=expanded.array,
                    ),
                )

        out = self._from_term(expanded.after, text, recipe)
        valid_names = set(out._order) | set(out._reductions)
        for key, names in self._loops.items():
            if isinstance(names, tuple) and names and all(
                n in valid_names for n in names
            ):
                out._loops.setdefault(key, names)
        aliases = (
            *self.__dict__.get("_expanded_aliases", ()),
            *expanded.aliased_binders,
        )
        out._expanded_aliases = aliases
        for orig_binder, loop_name in aliases:
            if loop_name in out._order:
                out._loops.setdefault((orig_binder, None, ()), (loop_name,))
        for loop_name in out._order:
            if loop_name not in self._order:
                out._loops.setdefault((None, loop_name, ()), (loop_name,))
        if expanded.reassociates and not expanded.is_integer:
            if expanded.array not in out._reassoc:
                out._reassoc = frozenset((*out._reassoc, expanded.array))
                shown = self._shown_array(expanded.array)
                out._facts = (
                    *out._facts,
                    out._fact(
                        "exactness",
                        f"the accumulation into {shown} is reassociated by "
                        f"{text}, so its result is compared at 'reassoc'",
                        status="decided",
                        witness=None,
                        detail=f"exactness of {expanded.array} lowered to reassoc",
                        step=recipe,
                        about=expanded.array,
                    ),
                )
        return out

    def cache_local(
        self,
        handle: Any,
        *,
        at: Any = None,
        axes: Any = None,
        name: str | None = None,
        placement: Any = None,
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        """Cache ``handle`` in OpenCL ``__local`` memory scoped to ``at``.

        * For a :class:`~loopty.precompute.Part` or program-local intermediate
          array, lowers through :meth:`storage` and :meth:`materialize` with
          ``memory="local"``, verified by the cooperative barrier checker.
        * For a read-only input array (e.g. a small ``(p, q)`` matrix or box
          slice) or read handle ``out.read(inp)``, inserts a verified scoped
          fill inside ``at`` and contracts it into OpenCL ``__local`` storage.
        * Pass ``pad=1`` or ``pad=(0, 1)`` to pad physical ``__local`` storage
          extents against 32-way bank conflicts without changing logical bounds.
        """
        return self._cache(
            handle, "local", at=at, axes=axes, name=name, placement=placement, pad=pad
        )

    def cache_private(
        self,
        handle: Any,
        *,
        at: Any = None,
        axes: Any = None,
        name: str | None = None,
        placement: Any = None,
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        """Cache ``handle`` in per-work-item / thread-private memory scoped to ``at``.

        * For a :class:`~loopty.precompute.Part` or program-local intermediate
          array, lowers through :meth:`storage` and :meth:`materialize` with
          ``memory="private"``.
        * For a read-only input array or read handle ``out.read(inp)``, inserts
          a verified scoped fill inside ``at`` and contracts it into private
          storage.
        """
        return self._cache(
            handle, "private", at=at, axes=axes, name=name, placement=placement, pad=pad
        )

    def _fresh_cache_name(self, stem: str) -> str:
        taken = {
            *(n for n, _ in self._term.params),
            *(n for n, _ in self._term.temporaries),
            *self._term.sizes,
            *(n for n, _ in self._term.reflected),
            *vars(self),
            *dir(type(self)),
        }
        candidate = stem
        suffix = 0
        while (
            not candidate.isidentifier()
            or candidate.startswith("_")
            or candidate in taken
        ):
            candidate = f"{stem}_{suffix}"
            suffix += 1
        return candidate

    def _cache(
        self,
        handle: Any,
        memory: str,
        *,
        at: Any = None,
        axes: Any = None,
        name: str | None = None,
        placement: Any = None,
        pad: int | Sequence[int] = 0,
    ) -> Schedule:
        from loopty.precompute import Part, statement_of
        from loopty.storage import UnsupportedStoragePlan
        from loopty.term import _expr_var_names
        from loopty.trace import accesses_in

        method = "cache_local" if memory == "local" else "cache_private"
        text = f"{method}({handle!r})"
        if memory == "local":
            if self._target not in _GPU_TARGETS:
                raise UnsupportedStoragePlan(
                    "work-group local storage requires OpenCL or CUDA"
                )
            if any(
                (_grid_axis(tag, lname) or "").startswith("l.")
                for lname, tag in self._tags.items()
            ):
                raise UnsupportedStoragePlan(
                    "place the scratchpad before mapping work items"
                )
        if name is not None and (not isinstance(name, str) or not name.isidentifier()):
            raise ValueError(f"{text}: name must be a Python identifier")

        at_tuple: tuple[Any, ...] = (
            ()
            if at is None
            else (at,)
            if isinstance(at, Loop)
            else tuple(at)
        )

        # Case A1: Part handle -> ergonomic wrapper over storage() + materialize().
        if isinstance(handle, Part):
            if handle.schedule is not self:
                raise ValueError(
                    "the part belongs to a different schedule snapshot; take it "
                    "again with schedule.part(...)"
                )
            if axes is not None:
                raise ValueError(
                    f"{text}: axes= is already specified by the Part's over="
                )
            arr_hint = self._part_array(handle.where, text)
            stage_name = name or self._fresh_cache_name(f"{arr_hint}_{memory}")
            token = _REPLAYED_AT.set(_called_at())
            try:
                plan = self.storage(handle)
                if (
                    isinstance(handle.where, Expression)
                    and handle.where.function is None
                    and handle.where.reading.name in dict(self._term.params)
                ):
                    src = plan.stage(
                        name=self._fresh_cache_name(f"{stage_name}_src"),
                        memory="global",
                    )
                    plan.stage(
                        name=stage_name,
                        source=src,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                else:
                    plan.stage(
                        name=stage_name,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                return self.materialize(plan)
            finally:
                _REPLAYED_AT.reset(token)

        # Case A2: Intermediate / program-local array -> fuse at= + materialize.
        if isinstance(handle, Array | Kept):
            arr_name = self._array(handle, text)
            if arr_name in dict(self._term.temporaries):
                if axes is not None:
                    raise ValueError(
                        f"{text}: axes= applies when caching a read-only input, "
                        "not an intermediate array"
                    )
                token = _REPLAYED_AT.set(_called_at())
                try:
                    sched = self
                    if len(at_tuple) >= 2:
                        resolved = [sched._loop(h, text) for h in at_tuple]
                        if len(set(resolved)) > 1:
                            sched = sched.fuse(*at_tuple)
                    elif len(at_tuple) == 1:
                        sched._loop(at_tuple[0], text)
                    stage_name = name or sched._fresh_cache_name(
                        f"{arr_name}_{memory}"
                    )
                    plan = sched.storage(handle)
                    plan.stage(
                        name=stage_name, memory=memory, placement=placement, pad=pad
                    )
                    return sched.materialize(plan)
                finally:
                    _REPLAYED_AT.reset(token)

        # Case B: Read-only input Array or Expression (e.g. out.read(M)).
        if not at_tuple:
            raise ValueError(
                f"{text}: caching a read-only input requires at= naming the "
                "enclosing loop(s)"
            )
        at_inames = tuple(self._loop(h, text) for h in at_tuple)
        if isinstance(handle, Expression):
            where = handle
            consumer_array = self._part_array(handle, text)
            input_name = (
                handle.reading.name
                if getattr(handle, "reading", None) is not None
                else consumer_array
            )
            reader_stmt = statement_of(self._term, consumer_array, text, repr(handle))
        elif isinstance(handle, Array):
            input_name = self._array(handle, text)
            written = {s.assignee.array for s in self._term.stmts}
            if input_name in written or input_name not in dict(self._term.params):
                raise ValueError(
                    f"{text}: {handle!r} is written by the kernel; only read-only "
                    "inputs or intermediate arrays can be cached"
                )
            readers = [
                s
                for s in self._term.stmts
                if any(a.array == input_name for a in accesses_in(s.expr))
                and all(an in self._layout.coords.get(s.id, ()) for an in at_inames)
            ]
            if not readers:
                raise ValueError(
                    f"{text}: no statement inside "
                    f"{', '.join(repr(h) for h in at_tuple)} reads {handle!r}"
                )
            if len(readers) > 1:
                raise ValueError(
                    f"{text}: multiple statements read {handle!r} inside "
                    f"{', '.join(repr(h) for h in at_tuple)}; pass an explicit "
                    f"read handle such as <out>.read({handle!r})"
                )
            (reader_stmt,) = readers
            arr_out = reader_stmt.assignee.array
            out_handle = Array(self._handles, (), arr_out, arr_out)
            where = Expression(out_handle, None, handle)
        else:
            raise TypeError(
                f"{text}: expected an array, read expression, or Part handle, "
                f"not {handle!r}"
            )

        # Build over= axes: at_tuple prefix followed by tile axes.
        term_steps = self.__dict__.get("_term_steps", 0)
        use_post_split = False
        if len(self._steps) > term_steps:
            # Check if any at_tuple handle was created by split/running or
            # if reader_stmt belongs to a multi-writer streaming state or
            # has split/fused loops that cannot be resolved on self._loops.
            if any(
                isinstance(h, Loop) and (bool(h.part) or h.made is not None)
                for h in at_tuple
            ):
                use_post_split = True
            else:
                writers_of_reader = [
                    s
                    for s in self._term.stmts
                    if s.assignee.array == reader_stmt.assignee.array
                    and s.id != f"{reader_stmt.assignee.array}.zeros"
                ]
                if len(writers_of_reader) > 1:
                    use_post_split = True

        cache_name = name or self._fresh_cache_name(f"{input_name}_{memory}")
        if not use_post_split:
            if axes is not None:
                raw_axes = (
                    (axes,)
                    if isinstance(axes, Loop | Array | Kept)
                    else tuple(axes)
                )
                over_handles = (
                    *at_tuple,
                    *(a for a in raw_axes if a not in at_tuple),
                )
            else:
                used_vars: set[str] = set()
                for acc in accesses_in(reader_stmt.expr):
                    if acc.array == input_name:
                        for ix in acc.indices:
                            used_vars |= _expr_var_names(ix)
                # Order candidate axes by statement loops then reduction binders.
                stmt_red_inames: list[str] = []
                for red, _enc in _reduction_nesting(reader_stmt.expr):
                    for b in red.inames:
                        if b not in stmt_red_inames:
                            stmt_red_inames.append(b)
                at_source_names = {
                    h.binder.name
                    for h in at_tuple
                    if isinstance(h, Loop) and h.binder is not None
                }
                candidate_names = [
                    n
                    for n in (*reader_stmt.inames, *stmt_red_inames)
                    if n in used_vars and n not in at_source_names
                ]
                # Resolve source handles for each candidate loop.
                inner_handles: list[Any] = []
                for cname in candidate_names:
                    try:
                        inner_handles.append(self._handle_of(cname))
                    except ValueError:
                        # Fallback for reduction binders renamed during lowering.
                        low_names = [
                            low
                            for low, key in self._reductions.items()
                            if key.startswith(f"{reader_stmt.id}:")
                        ]
                        matched = None
                        for low in low_names:
                            h = self._handle_of(low)
                            if h.binder is not None and h.binder.name == cname:
                                matched = h
                                break
                        if matched is None:
                            if len(self._steps) > term_steps:
                                use_post_split = True
                                break
                            raise
                        inner_handles.append(matched)
                if not use_post_split:
                    over_handles = (*at_tuple, *inner_handles)

        if use_post_split:
            return self._cache_post_split(
                handle,
                input_name,
                reader_stmt,
                memory,
                at_tuple,
                at_inames,
                axes=axes,
                cache_name=cache_name,
                placement=placement,
                pad=pad,
                text=text,
            )

        token = _REPLAYED_AT.set(_called_at())
        try:
            if term_steps == len(self._steps):
                part = Part(self, where, over_handles, allow_redundant=True)
                plan = self.storage(part)
                if (
                    isinstance(where, Expression)
                    and where.function is None
                    and where.reading.name in dict(self._term.params)
                ):
                    src = plan.stage(
                        name=self._fresh_cache_name(f"{cache_name}_src"),
                        memory="global",
                    )
                    plan.stage(
                        name=cache_name,
                        source=src,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                else:
                    plan.stage(
                        name=cache_name,
                        memory=memory,
                        at=at_tuple,
                        placement=placement,
                        pad=pad,
                    )
                return self.materialize(plan)

            # Cast steps have already been taken (e.g. chaining cache_local calls).
            # Insert the precompute at the term-step boundary and replay cast steps,
            # then fuse and contract the newly precomputed buffer.
            base = Schedule(
                self._source,
                target=self._target,
                sizes=dict(self._sizes),
                _layouts=dict(self._layouts),
            )
            base = _replaying(
                base, self._steps[:term_steps], self._steps_at[:term_steps]
            )
            staged = base.precompute(
                where,
                over=over_handles,
                name=cache_name,
                _allow_redundant=True,
            )
            staged = _replaying(
                staged, self._steps[term_steps:], self._steps_at[term_steps:]
            )
            kept = getattr(staged, cache_name)
            inner = at_tuple[-1]
            fill = getattr(kept.loops, inner.binder.binder)
            staged = staged.fuse(fill, inner)
            return staged.contract(kept, placement, memory=memory, pad=pad)
        finally:
            _REPLAYED_AT.reset(token)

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
        """Stage a read-only input tile into local/private memory after split/fuse.

        Resolves tile axes directly from the current transformed kernel inside
        ``at_inames`` (including split/fused loops and affine/GQA index
        expressions such as ``h // GROUP``), creates an ISL-verified cooperative
        fill statement over ``(*scope_loops, *fill_inames)`` with bank-conflict
        padding ``pad``, rewrites the consumer read, and exposes the fill nest
        as ``schedule.<cache_name>``.
        """
        from loopy.isl_helpers import static_max_of_pw_aff
        from loopy.symbolic import (
            SubstitutionMapper,
            get_dependencies,
            pw_aff_to_expr,
        )
        from pymbolic.mapper.substitutor import make_subst_func

        from loopty.named import as_isl, as_isl_set, to_named
        from loopty.storage import UnsupportedStoragePlan
        from loopty.term import Access, Binder, Callsite, Stmt
        from loopty.window import normalize_pad, placement_of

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
            if isinstance(node, prim.Subscript):
                if (
                    isinstance(node.aggregate, prim.Variable)
                    and node.aggregate.name == input_name
                ):
                    found_subs.append(node)
                for ix in node.index_tuple:
                    _collect_subs(ix)
                return
            if isinstance(node, lp.Reduction):
                _collect_subs(node.expr)
                return
            if isinstance(node, prim.ExpressionNode):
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
                        max_d = as_isl(
                            static_max_of_pw_aff(to_named(diff_pw), constants_only=True)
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
                max_off_val = as_isl(
                    static_max_of_pw_aff(to_named(span_pw), constants_only=True)
                ).get_constant_val()
                if not max_off_val.is_int():
                    raise ValueError("non-integer tile extent")
                extent = int(max_off_val.to_python()) + 1
            except Exception as exc:
                raise UnsupportedStoragePlan(
                    f"{text}: tile axis {v} of {input_name} needs a constant "
                    "extent (add schedule.assume(...) for symbolic dimensions)"
                ) from exc
            lb_expr = pw_aff_to_expr(to_named(lb_pw_const))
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
        if inp_arg is not None and isinstance(fill_expr, prim.Subscript):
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
                    from loopty.named import aff_from_expr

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
        new_entry = with_domains(
            entry,
            [*domains_of(entry), fill_root_dom],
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
        # block (before the first statement whose loop order starts with
        # scope_loops) so it never splits a shared inner-loop subtree (such as
        # an i_inner block) and always precedes its consumers in _coefficients.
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
        # scope_loops[-1] (same enclosing outer loops) so ISL tracks scratchpad
        # reuse cleanly without blowing up cross-batch/head Cartesian unions.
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
        other._term = new_term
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
        earlier = self._buildable_into(other, draft, text, recipe, facts)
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
        other._steps_at = (*self._steps_at, at_where)
        other._records = (*self._records, record)
        other._facts = (*earlier, *facts)
        other._bind_exchange(unchanged_order_from=self)
        return other

    def precompute(
        self,
        where: Any,
        *,
        over: Any,
        name: Any = None,
        _allow_redundant: bool = False,
    ) -> Schedule:
        """Store a part of what ``where`` stores in a table over ``over``, once.

        ``Schedule(pairs).precompute(pairs.y, over=(pairs.cls, pairs.q,
        pairs.s), name="G")`` reads "precompute, for ``y``, the part that
        depends only on ``cls``, ``q`` and ``s``, as ``G``": the largest
        subterms of the statement that read no loop but those axes (an
        index array of ``Fin[m]`` elements, ``cls``, counting as an axis of
        ``m`` cells where the part reads it) are stored by a statement of
        their own, over the box of the axes, before every other statement,
        and the statement reads ``G[cls[e, k], q, s]`` where it computed
        them (:mod:`loopty.precompute`). ``name=`` names one table per part,
        a tuple where there are several; a single part is named after the
        array when no name is given.

        For just one call or read, pass an expression handle such as
        ``pairs.y.call(exp, reading=pairs.x)`` or ``pairs.y.read(pairs.x)``.
        Select one call or one distinct load before checking the axes.

        A term step, as :meth:`rewrite` is: it comes before any cast, and
        one after a cast is refused, with where to put it. The kernel's
        body stays the reference (:attr:`traced`). Its rows, made when
        :meth:`facts` is first asked: the statement reads what it computed,
        over the reals, decided by a structural check and proved by Lean
        with Mathlib; the tables are stored once, in bounds, before they
        are read; and ``precompute-bits``, what the compiled code computes
        (:meth:`artifact_facts`).

        Refused, before anything is rewritten, where no part reads only
        those axes (naming what each subterm reads besides), a part reads
        two cells of one index array, a table's extent names a loop, or an
        axis is no loop of the statement and no index array.
        """
        from loopty.precompute import PrecomputeRows, precompute_term

        kwargs: dict[str, Any] = {"over": over}
        if name is not None:
            kwargs["name"] = name
        if _allow_redundant:
            kwargs["_allow_redundant"] = True
        recipe = ("precompute", (where,), kwargs)
        text = _call_text(recipe)
        array = self._part_array(where, text)
        selector = where if isinstance(where, Expression) else None
        shown = self._shown_array(array)
        self._term_step_refused(text, f"precompute({shown}, ...)")
        items = self._axis_items(over, text)
        names = (
            None
            if name is None
            else (name,)
            if isinstance(name, str)
            else tuple(name)
        )
        at = _called_at()
        done = precompute_term(
            self._term,
            array,
            items,
            names,
            text,
            shown,
            at,
            selector=selector,
            allow_redundant=_allow_redundant,
        )
        out = self._from_term(done.after, text, recipe)
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("precompute", steps, detail, target=False)

        rows = PrecomputeRows(done, self, identifier, at or self._kernel_where())
        out._precomputes = (*out._precomputes, rows)
        return out

    def part(self, where: Any, *, over: Any) -> Any:
        """The part of what ``where`` stores over ``over``, as a value stored nowhere.

        A value that lives nowhere is computed where it is used; given to
        :meth:`storage`, a stage gives it a residence, and
        a global stage lowers to :meth:`precompute`. A scoped stage can
        also fuse the fill with its reader and contract the table to a window.
        Refused here as :meth:`precompute` refuses it.
        """
        from loopty.precompute import Part, precompute_term

        text = _call_text(("part", (where,), {"over": over}))
        array = self._part_array(where, text)
        selector = where if isinstance(where, Expression) else None
        shown = self._shown_array(array)
        items = self._axis_items(over, text)
        precompute_term(self._term, array, items, None, text, shown, selector=selector)
        axes = tuple(over) if isinstance(over, tuple | list) else (over,)
        return Part(self, where, axes)

    @property
    def precomputed(self) -> tuple[Any, ...]:
        """The tables :meth:`precompute` stores, while they are stored.

        Each a :class:`loopty.precompute.Table`: its name, its axes and
        shape, the part it holds and the statement that reads it.
        """
        stored = {name for name, _typ in self._term.temporaries}
        return tuple(
            table
            for rows in self.__dict__.get("_precomputes", ())
            for table in getattr(getattr(rows, "done", None), "tables", ())
            if table.name in stored
        )

    def _precomputed(self, handle: Any) -> tuple[Any, Any] | None:
        """The precompute that made the table ``handle`` names, while it is stored."""
        from loopty.precompute import PrecomputeRows

        if not isinstance(handle, Kept):
            return None
        stored = {name for name, _typ in self._term.temporaries}
        if handle.name not in stored:
            return None
        for rows in self.__dict__.get("_precomputes", ()):
            if not isinstance(rows, PrecomputeRows):
                continue
            for table in rows.tables:
                if table.name == handle.name:
                    return rows, table
        return None

    def _recompute(self, handle: Any, rows: Any, table: Any) -> Schedule:
        """:meth:`substitute` of a table :meth:`precompute` made: the converse step."""
        from loopty.precompute import RecomputeRows, inline_term

        text = f"substitute({handle!r})"
        recipe = ("substitute", (handle,), {})
        self._term_step_refused(text, text)
        after = inline_term(self._term, (table,))
        out = self._from_term(after, text, recipe)
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("recompute", steps, detail, target=False)

        support = tuple(
            rows.identifier(f"{kind}:{table.name}")
            for kind in ("single-assignment", "definedness", "monotone")
        )
        at = _called_at() or self._kernel_where()
        recomputed = RecomputeRows(
            self._term, after, (table,), text, support, identifier, at
        )
        out._precomputes = (*out._precomputes, recomputed)
        return out

    def tabulate(
        self,
        where: Any,
        function: Any,
        *,
        domain: tuple[float, float],
        degree: int = 10,
        panels: int | None = None,
        within: float | None = None,
    ) -> Schedule:
        """Read ``function`` in what ``where`` stores from a piecewise polynomial table.

        ``Schedule(pairs).tabulate(pairs.y, exp, domain=(-30.0, 0.0),
        degree=10, panels=64)`` reads "tabulate exp in y over [-30, 0],
        degree 10 on 64 panels": each call ``exp(x)`` in the statement
        becomes a polynomial of the panel ``x`` falls in where ``x`` is in
        the domain, and the call itself elsewhere, a NaN and the infinities
        included (:mod:`loopty.tabulate`). ``within=`` instead of
        ``panels=`` takes the fewest power-of-two panels whose sampled
        bound meets it.

        An approximate step: it changes the value, never claims equality,
        and ``where``'s class becomes ``approx``, with that of every array
        whose statement reads it, to any depth; where any of them is
        ``exact`` the step is refused, as :meth:`rewrite` refuses it. A table
        a precompute made, ``tabulate(fast.G, exp, ...)``, is refused where
        the output that reads it is compared bit for bit. A term step, before any
        cast. Its rows: the bound, ``tested`` on the binary64 polynomial at
        the panels' extrema, their ends and drawn points against mpmath, with
        the number of points it reached; the coefficients, ``decided`` by
        computing them again.
        """
        from loopty.tabulate import (
            IllegalTabulate,
            TabulateRows,
            function_name,
            reached_from,
            tabulate_term,
        )
        from loopty.tolerance import output_class

        named = function_name(function)
        kwargs: dict[str, Any] = {"domain": tuple(domain), "degree": degree}
        if panels is not None:
            kwargs["panels"] = panels
        if within is not None:
            kwargs["within"] = within
        recipe = ("tabulate", (where, named), kwargs)
        text = _call_text(recipe)
        array = self._array(where, text)
        shown = self._shown_array(array)
        self._term_step_refused(text, f"tabulate({shown}, ...)")
        reached = tuple(
            (name, output_class(self._term, name, self._reassoc, self.rewritten))
            for name in reached_from(self._term, array)
        )
        was = reached[0][1]
        if was == "exact":
            raise IllegalTabulate(
                f"{text}: {shown} is compared exact, bit for bit, and a table "
                "approximates; tabulate is for an output whose class is approx, "
                "as rewrite is"
            )
        exact = [name for name, of in reached[1:] if of == "exact"]
        if exact:
            readers = _joined([self._shown_array(name) for name in exact])
            raise IllegalTabulate(
                f"{text}: {readers} {'reads' if len(exact) == 1 else 'read'} "
                f"{shown} and {'is' if len(exact) == 1 else 'are'} compared exact, "
                "bit for bit, and a table approximates what reaches "
                f"{'it' if len(exact) == 1 else 'them'}; tabulate where every "
                "array the table reaches is approx"
            )
        from loopty.lower import allows_contraction

        at = _called_at()
        done = tabulate_term(
            self._term,
            array,
            named,
            tuple(domain),
            degree,
            panels,
            within,
            text,
            shown,
            contraction=allows_contraction(self._term),
        )
        out = self._from_term(done.after, text, recipe)
        steps = out._steps

        def identifier(detail: str) -> str:
            return out._fact_id("tabulate", steps, detail, target=False)

        rows = TabulateRows(
            done, identifier, at or self._kernel_where(), was, reached
        )
        out._tabulates = (*out._tabulates, rows)
        return out

    # }}}

    def _bound_name(self) -> str:
        """The name the kernel's file binds this schedule to, or ``""``."""
        fn = getattr(self.__dict__.get("_source"), "fn", None)
        for name, value in list((getattr(fn, "__globals__", None) or {}).items()):
            if value is self and not name.startswith("_"):
                return name
        return ""

    def _kept_path(self, name: str) -> str:
        """``streamed.m``: an array a math step keeps, by the schedule the file names.

        The schedule is one the kernel's file binds whose last step is a math
        step and whose steps kept the array; ``""`` for an array no math step
        keeps, or none the file names.
        """
        rewrites = self.__dict__.get("_rewrites", ())
        kept_names = {kept.name for rows in rewrites for kept in rows.rewritten.kept}
        if name not in kept_names:
            return ""
        fn = getattr(self.__dict__.get("_source"), "fn", None)
        for bound, value in list((getattr(fn, "__globals__", None) or {}).items()):
            if bound.startswith("_") or not isinstance(value, Schedule):
                continue
            steps = value.__dict__.get("_steps", ())
            math = ("rewrite", "split", "running", "offset")
            if not steps or steps[-1][0] not in math:
                continue
            if value.__dict__.get("_source") is not self.__dict__.get("_source"):
                continue
            held = value.__dict__.get("_rewrites", ())
            if any(kept.name == name for rows in held for kept in rows.rewritten.kept):
                return f"{bound}.{name}"
        return ""

    def __getattr__(self, name: str) -> Any:
        """An array a math step kept, and its nest: ``factored.r_pass``, ``.r_pass.c``.

        :meth:`rewrite` with ``keep=`` stores a nested sum in an array of the
        schedule's own, which no line of the source makes, so its handle is
        the schedule's; so does :meth:`precompute`, ``fast.G``, while the
        table is stored. Every other attribute is the class's.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        steps = self.__dict__.get("_rewrites", ())
        kept = [kept.name for rows in steps for kept in rows.rewritten.kept]
        term = self.__dict__.get("_term")
        stored = {held for held, _typ in getattr(term, "temporaries", ())}
        kept += [
            table.name
            for rows in self.__dict__.get("_precomputes", ())
            for table in getattr(getattr(rows, "done", None), "tables", ())
            if table.name in stored
        ]
        kept += list(self.__dict__.get("_cached_inputs", ()))
        if term is not None:
            param_and_temp = {n for n, _ in (*term.params, *term.temporaries)}
            seen_kept = set(kept)
            for cs in getattr(term, "callsites", ()):
                if (
                    len(cs.labels) == 1
                    and cs.labels[0] in param_and_temp
                    and cs.labels[0] not in seen_kept
                ):
                    kept.append(cs.labels[0])
                    seen_kept.add(cs.labels[0])
            for stmt in getattr(term, "stmts", ()):
                arr = stmt.assignee.array
                if arr in stored and arr not in seen_kept:
                    kept.append(arr)
                    seen_kept.add(arr)
        if name in kept:
            path = self._kept_path(name)
            shown = path.rsplit(".", 1)[0] if path else self._bound_name()
            return Kept(self.__dict__["_handles"], (name,), name, shown)
        hint = f"; the arrays its math steps keep are {_joined(kept)}" if kept else ""
        raise AttributeError(f"'Schedule' object has no attribute {name!r}{hint}")

    # }}}

    def assume(self, condition: Any) -> Schedule:
        """Take ``condition`` of the sizes as given: loopy's ``assume``, checked.

        ``condition`` is a condition of the kernel's sizes, written with
        their handles (:class:`loopty.handles.Condition`): a comparison or
        several joined with ``&``, each side an affine expression with ``//``
        and ``%`` by a number, ``assume(mass_action.nc % 4 == 0)``,
        ``assume(k.n >= 8)``, or ``assume((k.e - k.s) % 4 == 0)`` for PyOP2's
        ``exists zz: end = 4 zz + start``. It is not a cast, since no
        instance moves. Three things follow:

        - loopy is told (``lp.assume``), so a loop split by a factor that
          divides its extent needs no remainder, and code generation may use
          it;
        - every later cast is decided by isl where the sizes are as assumed,
          and stated for Lean with the condition among its hypotheses as it
          is written: a divisibility is the remainder ``n % 4 = 0``, which is
          ``∃ z, n = 4 * z`` and which ``omega`` reads as it is;
        - an ``assumption`` fact records it, ``assumed`` on the caller's
          word, and the later casts rest on it. Where the schedule runs, the
          sizes of the call are read off its arrays and checked against it
          first, and a call that breaks it is refused, naming the sizes.

        A condition that is not affine is refused with a ``ValueError``, and
        a string, which named the sizes before they had handles, with a
        ``TypeError`` that writes it with them.
        """
        from lanky.ledger import Fact, Status
        from pymbolic import parse

        if isinstance(condition, str):
            raise TypeError(self._condition_wanted(condition))
        if not isinstance(condition, Condition):
            raise TypeError(
                f"assume() takes a condition of the sizes, written with their "
                f"handles, such as {self._a_condition()}, not "
                f"{type(condition).__name__} {condition!r}"
            )
        root = condition.root
        source_origin = getattr(self._source, "_origin", None)
        root_origin = getattr(root, "_origin", None)
        parent_source = getattr(self, "_parent_source", None)
        parent_origin = getattr(parent_source, "_origin", None)
        same_family = (
            root is self._source
            or _term_of(root) is self._term
            or (parent_source is not None and root is parent_source)
            or (parent_origin is not None and root is parent_origin)
            or (source_origin is not None and root is source_origin)
            or (root_origin is not None and root_origin is self._source)
            or (
                source_origin is not None
                and root_origin is not None
                and source_origin is root_origin
            )
        )
        if not same_family:
            raise ValueError(
                f"assume({condition!r}) is a condition of the sizes of "
                f"{getattr(root, '__name__', None) or _term_of(root).name}, and "
                f"this schedule is of {self._handles.name}"
            )
        shown = repr(condition)
        written = condition.text
        expr = parse(written)
        sizes = set(self._term.sizes) | set(self._params)
        text = _assumption_text(expr, sizes, shown)
        names = sorted(sizes & set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text)))
        assumed = isl.Set(f"[{', '.join(names)}] -> {{ : {text} }}")
        other = self._clone()

        def narrowed(obj: Any) -> Any:
            if obj is None:
                return None
            context = assumed.align_params(obj.get_space())
            return obj.align_params(context.get_space()).intersect_params(context)

        other._instances = narrowed(self._instances)
        other._origin = narrowed(self._origin)
        other._reindex = narrowed(self._reindex)
        other._before = narrowed(self._before)
        other._deps_total = narrowed(self._deps_total)
        other._deps = tuple(
            dataclasses.replace(dep, relation=narrowed(dep.relation))
            for dep in self._deps
        )
        other._updates = tuple(
            dataclasses.replace(dep, relation=narrowed(dep.relation))
            for dep in self._updates
        )
        other._kernel = _transformed(self._kernel, lp.assume, text)
        other._code = _transformed(self._code, lp.assume, text)
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            other._kernel = _materialize_scoped_temps(
                other._kernel, self._term, other._scoped_memory
            )
            other._code = _materialize_scoped_temps(
                other._code, self._term, other._scoped_memory
            )
        recipe = ("assume", (condition,), {})
        fact = Fact(
            id=self._fact_id("assumption", (*self._steps, recipe), target=False),
            kind="assumption",
            statement=f"{shown}, which {self._handles.name} is scheduled assuming",
            term=None,
            status=Status.ASSUMED,
            provenance={
                "condition": written,
                "reason": (
                    "the caller's word, checked against the sizes of every call "
                    "the schedule runs"
                ),
                # how a cast that rests on it names it in the ledger's status
                "label": f"assume({shown})",
            },
            where=_called_at() or self._kernel_where(),
            owner=self._term.name,
        )
        other._assumptions = (*self._assumptions, expr)
        other._assumption_ids = (*self._assumption_ids, fact.id)
        other._facts = (*self._facts, fact)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._history = (*self._history, f"assume({shown})")
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            other._refresh_scoped_buildability(f"assume({shown})", recipe)
        other._bind_exchange(unchanged_order_from=self)
        return other

    def set_memory(self, array: Any, memory: str) -> Schedule:
        """Override the memory space of a ``scratch(...)`` array.

        ``memory`` is ``"auto"``, ``"private"``, or ``"local"`` (OpenCL
        work-group local memory). On OpenCL, a ``"local"`` scratch array is
        shared across work-items in each work-group, so loops in its enclosing
        scope may run on groups (``on_groups``) or sequentially, never on
        work-items (``l.*``).
        """
        if memory not in ("auto", "private", "local"):
            raise ValueError(
                f"set_memory() memory must be 'auto', 'private' or 'local', "
                f"got {memory!r}"
            )
        text = f"set_memory({array!r}, {memory!r})"
        name = self._array(array, text)
        scoped = self._term.scoped_temp(name)
        if scoped is None:
            raise ValueError(
                f"{text}: {self._shown_array(name)} is not a scratch(...) array"
            )
        recipe = ("set_memory", (array, memory), {})
        other = self._clone()
        other._scoped_memory = {**self._scoped_memory, name: memory}
        if self._target in _GPU_TARGETS:
            if memory == "local":
                other._check_local_scoped_tags(
                    other._tags, other._iname_origin, text, recipe=None
                )
            other._kernel = _materialize_scoped_temps(
                other._kernel, self._term, other._scoped_memory
            )
            other._code = _materialize_scoped_temps(
                other._code, self._term, other._scoped_memory
            )
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._history = (*self._history, text)
        if self._target in _GPU_TARGETS:
            other._refresh_scoped_buildability(text, recipe)
        other._bind_exchange(unchanged_order_from=self)
        return other

    def _check_local_scoped_tags(
        self,
        tags: Mapping[str, str],
        iname_origin: Mapping[str, str],
        text: str,
        *,
        recipe: tuple[str, tuple, dict] | None,
    ) -> None:
        """Refuse mapping a ``local`` scratch's scope loop onto work-items ``l.*``."""
        for st in self._term.scoped_temporaries:
            mem = self._scoped_memory.get(st.name, st.memory)
            if mem != "local" or not st.scope:
                continue
            for iname, tag in tags.items():
                if not tag.startswith("l."):
                    continue
                origin = iname_origin.get(iname, iname)
                if origin in st.scope:
                    shown = self._shown_array(st.name)
                    message = (
                        f"{text} illegal: local scratch array {shown} is scoped to "
                        f"{st.scope}, so {self._shown(iname)} cannot be tagged {tag!r} "
                        "(work-items in one work-group share local memory); map the "
                        "scope loop to groups with on_groups(...) or use "
                        "memory='private'"
                    )
                    if recipe is None:
                        raise ValueError(message)
                    raise IllegalCast(
                        message,
                        witness=None,
                        fact=self._fact(
                            "local-scope",
                            f"local scratch {shown} is not shared across work-items "
                            "of its enclosing scope",
                            status="refuted",
                            witness=None,
                            detail=message,
                            step=recipe,
                            reason=message,
                            about=st.name,
                        ),
                    )

    def _refresh_scoped_buildability(
        self, text: str, recipe: tuple[str, tuple, dict]
    ) -> None:
        """Re-evaluate OpenCL buildability for scoped scratch bounds and memory."""
        reason = _scoped_opencl_reason(self._code or self._kernel, self._term)
        if (
            reason is None
            and self._unbuildable
            and "scratch array" in self._unbuildable
        ):
            self._unbuildable = None
            self._unbuildable_step = None
            self._facts = tuple(f for f in self._facts if f.kind != "buildable")
        elif reason is not None and reason != self._unbuildable:
            self._unbuildable = reason
            self._unbuildable_step = text
            self._facts = (
                *(f for f in self._facts if f.kind != "buildable"),
                self._fact(
                    "buildable",
                    f"{self._target} code can be generated for "
                    f"{self._term.name} after {text}",
                    status="refuted",
                    witness=None,
                    detail=reason,
                    step=recipe,
                    oracle="loopy-target",
                    reason=reason,
                ),
            )

    def _condition_wanted(self, condition: str) -> str:
        """Why a string is refused by :meth:`assume`, with it written in handles."""
        from pymbolic import parse
        from pymbolic.mapper.substitutor import substitute

        example = self._a_condition()
        try:
            expr = parse(condition)
            names = {
                var.name
                for var in _variables(expr)
                if var.name in self._term.sizes
            }
            rewritten = substitute(
                expr,
                {name: prim.Variable(self._handles.size_path(name)) for name in names},
            )
            if names:
                example = str(rewritten).replace(" and ", " & ")
        except Exception:  # noqa: BLE001 - the example stands
            pass
        return (
            f"assume() takes a condition of the sizes, written with their handles, "
            f"such as {example}, not the string {condition!r}"
        )

    def _a_condition(self) -> str:
        """A condition of this schedule's sizes, to name in a refusal."""
        sizes = list(self._term.sizes)
        if not sizes:
            return f"{self._handles.name}.n >= 1"
        return f"{self._handles.size_path(sizes[0])} >= 1"

    @property
    def assumptions(self) -> tuple[Any, ...]:
        """What :meth:`assume` was told of the sizes, as terms."""
        return self._assumptions

    def realize(
        self, handle: Any, tree: bool = True, *, exactness: str | None = None
    ) -> Schedule:
        """Realize an accumulation or set transcendental exactness: ``realize(spmv.y)``.

        A floating-point tree needs permission to reassociate and records a
        ``reassoc`` comparison. An exact floating-point accumulation keeps
        its source order. Fixed-width integer sums may use a tree with an
        exact, bitwise comparison. Pass ``exactness="approx"`` to allow
        approximate hardware transcendental intrinsics (such as OpenCL
        ``native_exp2`` for single-precision ``exp2``), recorded as an
        explicit ``exactness`` fact in the ledger. The step moves no instance
        and changes no order, so, as :meth:`atomic`, it records no
        ``bijective`` or ``monotone`` fact of its own (#203).
        """
        if exactness is not None and exactness not in ("exact", "reassoc", "approx"):
            raise ValueError(
                f"realize(): exactness must be 'exact', 'reassoc', or 'approx', "
                f"not {exactness!r}"
            )
        kwargs: dict[str, Any] = {"tree": tree}
        if exactness is not None:
            kwargs["exactness"] = exactness
            text = f"realize({handle!r}, tree={tree}, exactness={exactness!r})"
        else:
            text = f"realize({handle!r}, tree={tree})"
        recipe = ("realize", (handle,), kwargs)
        var = self._array(handle, text)
        acc_exactness = self._exactness_of(var)
        if exactness is None and acc_exactness is None:
            raise ValueError(
                f"{text}: {handle!r} is not accumulated by {self._handles.name}"
            )
        floating = self._exactness_of(var, include_integers=False)
        if tree and floating == "exact":
            message = (
                f"{text} illegal: the accumulation into {handle!r} is exact, and a "
                "reduction tree reassociates it; ask for the accumulation at "
                "'reassoc' if the bits may change "
                "(e.g. reduce_sum(..., exactness='reassoc')), or keep the "
                "reduction sequential with tree=False"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {handle!r} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {var} is exact",
                step=recipe,
                reason=message,
                about=var,
            )
            raise IllegalCast(message, witness=None, fact=fact)
        leading: list[Any] = []
        draft = self._draft()
        if tree and floating is not None:
            draft.reassoc.add(var)
        if exactness == "approx":
            from loopty.tolerance import output_class

            current_class = output_class(self._term, var, self._reassoc)
            if current_class == "exact":
                message = (
                    f"{text} illegal: {handle!r} is compared exact, bit for bit, "
                    "and exactness='approx' allows approximate device intrinsics "
                    "(such as native_exp2)"
                )
                fact = self._fact(
                    "exactness",
                    f"{handle!r} may use approximate transcendental intrinsics",
                    status="refuted",
                    witness=None,
                    detail=f"exactness of {var} is exact",
                    step=recipe,
                    reason=message,
                    about=var,
                )
                raise IllegalCast(message, witness=None, fact=fact)
            leading.append(
                self._fact(
                    "exactness",
                    f"{handle!r} lowers transcendental intrinsics at "
                    "exactness='approx' (native_exp2 on OpenCL float32)",
                    status="decided",
                    witness=None,
                    detail=(
                        f"exactness of {var} lowered to approx for hardware "
                        "transcendental intrinsics"
                    ),
                    step=recipe,
                    about=var,
                )
            )
            if self._target in _GPU_TARGETS and draft.kernel is not None:
                from loopty.backend import lower_native_exp2

                ids = self._lowering.insn_ids
                target_stmts = {
                    stmt.id
                    for stmt in self._term.stmts
                    if stmt.assignee.array == var
                }
                walk = self.__dict__.get("_walk")
                if walk is not None and walk.array == var:
                    for state in walk.states:
                        target_stmts.update((*state.start, state.step))
                    if walk.weights_stmt is not None:
                        target_stmts.add(walk.weights_stmt)
                    if walk.rescale_stmt is not None:
                        target_stmts.add(walk.rescale_stmt)
                    target_stmts.update(walk.stmts)
                selected_insns = {
                    ids[sid] for sid in target_stmts if sid in ids
                }
                draft.kernel = lower_native_exp2(
                    draft.kernel, selected_insns, target=self._target
                )
        return self._commit(draft, text, recipe, cast=False, leading=tuple(leading))

    def atomic(self, handle: Any) -> Schedule:
        """Make every update of ``array`` atomic, so two may run at the same time.

        An update, ``y[cell[c, j]] += v`` (:attr:`loopty.term.Stmt.exactness`),
        needs no order with another update of its cell, since either order
        gives the sum, but two that run at the same time can lose one of the
        two values: each reads the cell, adds, and stores. So a step that
        leaves two updates of one cell in no order, or puts them on two work
        items, is refused with the pair, read off an example input where the
        cell is read from an array. After ``atomic(mass_action.y)`` it is
        accepted. Integer sums keep their bitwise comparison. Floating-point
        sums are compared at ``reassoc`` or weaker, as after a tree
        (:meth:`realize`).

        On OpenCL each update becomes loopy's ``AtomicUpdate``, a
        compare-and-swap loop, and ``y`` is declared for atomics; the other
        statements that write ``y`` initialize it atomically and those that
        read it load it atomically, as loopy asks of every access to such an
        array. loopy has atomic updates of ``int32``, ``int64``, ``float32``
        and ``float64`` only, and any other array is a ``buildable`` fact
        refuted. On the C target, serial schedules leave the code unchanged,
        while OpenMP-parallel schedules emit atomic updates (``#pragma omp
        atomic`` / GCC atomic CAS builtins for ``add``, ``min``, ``max``, and
        ``or``) so concurrent threads do not race.

        Refused with a ``ValueError`` when nothing updates ``array``, naming
        what each statement that writes it does instead, and with an
        :class:`IllegalCast` when its floating-point accumulation is ``exact`
        and asks for the bits of the source's order, as :meth:`realize` refuses a
        tree. The step moves no instance, so it records no cast of its own;
        a second ``atomic`` of the same array changes nothing.
        """
        text = f"atomic({handle!r})"
        recipe = ("atomic", (handle,), {})
        array = self._array(handle, text)
        if array in self._atomic:
            return self
        if array in self._windows and any(
            p.kind == "accumulate" for p in self._windows[array].producers
        ):
            raise ValueError(
                f"{text}: atomic updates require a full array; keep {handle!r} whole"
            )
        updates = [
            stmt
            for stmt in self._term.stmts
            if stmt.assignee.array == array and stmt.exactness is not None
        ]
        name = self._handles.name
        if not updates:
            writers = [
                stmt for stmt in self._term.stmts if stmt.assignee.array == array
            ]
            if not writers:
                raise ValueError(f"{text}: {name} does not write {handle!r}")
            raise ValueError(
                f"{text}: {name} does not update {handle!r}: "
                + "; ".join(
                    _no_update_text(stmt, self._statement_names()) for stmt in writers
                )
                + f". An update adds to the cell it writes a value that reads "
                f"nothing else of {array}, {array}[...] += v, and atomic makes "
                "two such updates safe to run at the same time"
            )
        exact = [stmt.id for stmt in updates if not commutes(stmt, self._term)]
        if exact:
            message = (
                f"{text} illegal: the accumulation into {handle!r} is exact, and "
                "updates that run at the same time are applied in an order the "
                "source did not write, which reassociates it. Use a sort or "
                "update permitting exactness='reassoc' (e.g. Real), or keep "
                "the updates sequential"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {handle!r} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {array} is exact",
                step=recipe,
                reason=message,
                about=array,
            )
            raise IllegalCast(message, witness=None, fact=fact)
        draft = self._draft()
        simd_host = sorted(
            name for name, tag in draft.tags.items() if tag in _HOST_SIMD_TAGS
        )
        if simd_host and draft.target in _C_TARGETS:
            raise ValueError(
                f"{text}: the C target's updates are atomic in one thread only, "
                f"and {', '.join(map(self._shown, simd_host))} runs on the host's "
                "threads or lanes. Run in sequence or update distinct cells"
            )
        draft.atomic.add(array)
        has_c_threads = draft.target in _C_TARGETS and any(
            tag == "threads" for tag in draft.tags.values()
        )
        if draft.target not in _C_TARGETS or has_c_threads:
            ids = {self._lowering.insn_ids[stmt.id] for stmt in updates}
            draft.kernel = _transformed(draft.kernel, _atomic_kernel, array, ids)
            # Two statements that update one cell are ordered by no
            # dependence once their updates are atomic, so the order the
            # lowering gave them goes: loopy would otherwise ask for a global
            # barrier between two work items that update one cell.
            if len(updates) > 1 and draft.kernel is not None:
                draft.kernel = self._ordered_by_dependences(draft)
        return self._commit(draft, text, recipe, cast=False)

    @property
    def atomics(self) -> frozenset[str]:
        """The arrays whose updates :meth:`atomic` made atomic."""
        return self._atomic

    def _exactness_of(self, var: str, *, include_integers: bool = True) -> str | None:
        """The strictest exactness class of any accumulation into ``var``.

        ``realize`` is a statement about the whole accumulation into an array,
        so when several reductions write one array it has to answer for all of
        them. Taking the strictest is the conservative join: one ``exact``
        floating-point reduction among a dozen ``approx`` ones still forbids a tree,
        which is the direction a refusal has to err in. :meth:`tag` asks a
        narrower question and gets a narrower answer, through
        ``_Draft.reduction_info``.
        """
        exclude = frozenset() if include_integers else self._term.integer_accumulations
        classes: list[str] = []
        for stmt in self._term.stmts:
            if stmt.assignee.array != var:
                continue
            reductions = reductions_of(stmt.expr)
            classes.extend(
                reduction.exactness
                for position, reduction in enumerate(reductions)
                if f"{stmt.id}:{position}" not in exclude
            )
            if not reductions and stmt.kind == "accumulate" and stmt.id not in exclude:
                classes.append(
                    stmt.exactness or _element_exactness(self._term, var)
                )
        known = [name for name in classes if name in _EXACTNESS_ORDER]
        if not known:
            return classes[0] if classes else None
        return min(known, key=_EXACTNESS_ORDER.index)

    # }}}

    # {{{ the checker

    def _commit(
        self,
        draft: _Draft,
        text: str,
        recipe: tuple[str, tuple, dict],
        leading: Sequence[Any] = (),
        gone: frozenset[str] = frozenset(),
        substituted: tuple[str, Any, tuple[Any, ...]] | None = None,
        cast: bool = True,
    ) -> Schedule:
        """Check one transformation and return the schedule it produces.

        ``recipe`` is how the transformation would be written in Python, as
        ``(method, args, kwargs)``, kept so that :meth:`retarget` can replay it,
        and so that the facts about this step name it (see :attr:`key`).
        ``leading`` are facts the step decided before it came here, which go
        before the ones decided here (see :meth:`substitute`). ``cast`` is
        false for a step that moves no instance and changes no order
        (:meth:`atomic`, :meth:`realize`): it is checked all the same, and its
        ``bijective`` and ``monotone`` facts, which would say nothing, are not
        recorded.
        """
        # the loops each loop of the source is after the step, which the
        # step's messages and the schedule's after it name loops by
        loops = self._moved_loops(draft, text)
        draft.shown = functools.partial(self._shown, loops=loops)
        layout = _Layout(
            stmt_ids=self._layout.stmt_ids,
            coords=dict(draft.coords),
            order_ids=self._layout.order_ids,
        )
        unordered = frozenset().union(*draft.outside.values())
        unchanged_schedule = (
            not cast
            and not gone
            and substituted is None
            and not draft.mappings
            and not draft.children
            and draft.coords == self._layout.coords
            and list(draft.order) == self._order
            and draft.tags == self._tags
            and draft.outside == self._outside
            and draft.atomic == self._atomic
            and {k: frozenset(v) for k, v in draft.parallel_reduce_axes.items()}
            == self._parallel_reduce_axes
        )
        if unchanged_schedule:
            prev_record = self._records[-1] if self._records else None
            record = Step(
                text=text,
                recipe=recipe,
                old=dict(self._layout.coords),
                new=dict(self._layout.coords),
                maps={},
                isl_maps={},
                order=tuple(draft.order),
                tags=dict(draft.tags),
                parent=self,
                assumptions=self._assumptions,
                exchange=prev_record.exchange if prev_record is not None else (),
                work=prev_record.work if prev_record is not None else None,
                unordered=unordered,
            )
            records = (*self._records, record)
            facts: list[Any] = list(leading)
            other = self._clone()
            other._loops = loops
            other._kernel = _transformed(
                draft.kernel,
                _with_priority,
                [
                    *_codegen_nests(self._layout, draft).values(),
                    *_sum_priorities(draft),
                ],
            )
            other._code, other._strides = _stepped(
                other._kernel, draft.order, draft.tags
            )
            if self._target in _GPU_TARGETS:
                other._code = _prepare_opencl_local(other._code)
            other._reassoc = frozenset(draft.reassoc)
            other._atomic = frozenset(draft.atomic)
            other._reductions = dict(draft.reductions)
            other._reduction_info = dict(draft.reduction_info)
            other._sums = dict(draft.sums)
            other._outside = dict(draft.outside)
            other._data_dependent = frozenset(draft.data_dependent)
            other._parallel_reduce_temps = tuple(draft.parallel_reduce_temps)
            other._parallel_reduce_axes = {
                stmt: frozenset(axes)
                for stmt, axes in draft.parallel_reduce_axes.items()
            }
            other._parallel_reduce_lanes = dict(draft.parallel_reduce_lanes)
            earlier = self._buildable_into(other, draft, text, recipe, facts)
            leading_exact = {
                fact.id for fact in leading if fact.kind == "exactness"
            }
            for accumulated in sorted(set(draft.reassoc) - set(self._reassoc)):
                expected_id = self._fact_id(
                    "cast",
                    (*self._steps, recipe),
                    f"exactness:{accumulated}",
                    target=False,
                )
                if expected_id in leading_exact:
                    continue
                shown = self._shown_array(accumulated)
                facts.append(
                    self._fact(
                        "exactness",
                        f"the accumulation into {shown} is reassociated by "
                        f"{text}, so its result is compared at 'reassoc'",
                        status="decided",
                        witness=None,
                        detail=f"exactness of {accumulated} lowered to reassoc",
                        step=recipe,
                        about=accumulated,
                    )
                )
            other._history = (*self._history, text)
            other._steps = (*self._steps, recipe)
            other._steps_at = (*self._steps_at, _called_at())
            other._records = records
            other._facts = (*earlier, *facts)
            other._bind_exchange(unchanged_order_from=self)
            return other

        step = _step_map(self._layout, layout, draft.mappings)
        # Where each instance runs on the launch grid, which the order leaves
        # out (see "Work items" in the module docstring).
        sums: dict[str, list[str]] = {}
        for name, key in draft.reductions.items():
            sums.setdefault(key.rsplit(":", 1)[0], []).append(name)
        work = _work_items(
            layout,
            draft.tags,
            draft.kernel,
            set(self._params) | set(self._term.sizes),
            sums,
            self._lowering.insn_ids,
            draft.parallel_reduce_axes,
        )
        if work is not None:
            # A missing local axis would duplicate a store across the group.
            # A local fence can order a read but cannot repair a write race.
            for window in self._windows.values():
                if window.scratchpad:
                    for axis in work.axes:
                        if axis.startswith("l.") and any(
                            work.loops[p.id][axis] is None
                            and axis not in work.summed.get(p.id, ())
                            for p in window.producers
                        ):
                            from loopty.storage import UnsupportedStoragePlan

                            raise UnsupportedStoragePlan(
                                f"{text}: scratchpad writer must cover "
                                f"local axis {axis}"
                            )
        record = Step(
            text=text,
            recipe=recipe,
            old=dict(self._layout.coords),
            new=dict(draft.coords),
            maps={
                stmt_id: map_text_of(mapping)
                for stmt_id, mapping in draft.mappings.items()
            },
            isl_maps=dict(draft.mappings),
            order=tuple(draft.order),
            tags=dict(draft.tags),
            parent=self,
            substitution=recipe[0] == "substitute",
            assumptions=self._assumptions,
            gone=gone,
            substituted=substituted,
            work=work,
            unordered=unordered,
        )
        records = (*self._records, record)

        facts: list[Any] = list(leading)

        # Defined on every instance, and one for one there: a map that misses
        # an instance drops it from the program as surely as one that merges
        # two, and only a caller's map (``affine``) can do either.
        verdict = isl_oracle.is_bijection_on(step, self._instances)
        step = step.intersect_domain(self._instances)
        message = (
            ""
            if verdict.ok
            else f"{text} illegal: the reindexing is not a bijection on the "
            f"instances of {self._term.name}; {verdict.detail}"
        )
        facts.append(
            self._fact(
                "bijective",
                f"{text} renames the instances of {self._term.name} one for one",
                status="decided" if verdict.ok else "refuted",
                witness=verdict.witness,
                detail=verdict.detail,
                step=recipe,
                reason=message,
                term=Cast(
                    self._first(), records, "bijective", refuted=verdict.ok is False
                ),
            )
        )
        if not verdict.ok:
            raise IllegalCast(
                message,
                witness=verdict.witness,
                fact=facts[-1],
                instances=self._witnessed(verdict.witness),
            )

        reindex = self._reindex.apply_range(step)
        instances = step.range()
        # A loop a sum runs outside of interleaves the sum's terms of every
        # instance in it, so it orders none of them (see :meth:`prioritize`).
        time = _time_map(layout, draft.order, draft.tags, unordered)
        schedule = reindex.apply_range(time).intersect_domain(self._origin)

        # The order leaves the loops on hardware axes out, which is right for
        # two instances on one work item. A dependence between two work items
        # needs a separate barrier check (see "Work items" in the module
        # docstring). A window each work item keeps its own of orders only
        # the accesses on one work item.
        deps, total = self._per_work_item(reindex, work)
        deps, total = self._per_host_private(layout, draft, reindex, deps, total)
        overall = (
            isl_oracle.is_monotone(schedule, total)
            if total is not None
            else isl_oracle.Verdict(True, None, "no dependences to violate")
        )
        # Attribution costs one isl question per dependence, and is only needed
        # to explain a refusal, so it is asked only when there is one to explain.
        bad = None if overall.ok else self._first_violation(schedule, deps)
        refused = bad is not None or not overall.ok
        refusal = None if bad is None else (bad[0], bad[1])
        witness = overall.witness if bad is None else bad[1]
        detail = overall.detail if bad is None else bad[2]
        if bad is not None:
            message = self._render_violation(text, *bad, step=recipe[0])
        elif refused:
            message = f"{text} illegal: {overall.detail}"
        else:
            message = ""
        exchanges: set[str] = set()
        if not refused and work is not None:
            crossing = self._first_crossing(
                text, reindex, work, deps, total, exchanges=exchanges
            )
            if crossing is not None:
                refused = True
                message, witness, detail, refusal = crossing
        within = "" if work is None else ", within one work item"
        support = self._layout_ids
        if exchanges and not refused:
            arrays = tuple(sorted(exchanges))
            record = dataclasses.replace(record, exchange=arrays)
            records = (*self._records, record)
            within = ", within a group for the exchange and one item otherwise"
            # A candidate is never returned without checking and retaining
            # its Loopy linearization in _bind_exchange below.
            fence = self._exchange_fact(arrays, text, recipe, self._assumption_ids)
            facts.append(fence)
            support = (*support, fence.id)
        facts.append(
            self._fact(
                "monotone",
                f"the order after {text} runs every dependence of "
                f"{self._term.name} forward{within}",
                status="refuted" if refused else "decided",
                witness=witness,
                detail=detail,
                step=recipe,
                reason=message,
                rests_on=support,
                term=Cast(
                    self._first(),
                    records,
                    "monotone",
                    refusal=refusal,
                    refuted=refused,
                ),
            )
        )
        if refused:
            raise IllegalCast(
                message,
                witness=witness,
                fact=facts[-1],
                instances=self._witnessed(witness),
            )
        self._check_host_iterations(text, recipe, layout, draft, reindex, deps, total)
        concurrent = self._concurrent_updates(text, schedule, reindex, work, draft)
        if concurrent is not None:
            message, witness, detail, oracle, array = concurrent
            facts.append(
                self._fact(
                    "disjoint-writes",
                    f"two updates of {self._shown_array(array)} that run at the "
                    f"same time after {text} update distinct cells",
                    status="refuted",
                    witness=witness,
                    detail=detail,
                    step=recipe,
                    oracle=oracle,
                    reason=message,
                    about=array,
                    term=(
                        Cast(
                            self._first(), records, "disjoint-writes",
                            refusal=(array, witness), refuted=True,
                        )
                        if oracle == "isl"
                        else IslOnly(
                            "the updates select a cell read from an array on this "
                            "input, witnessed by the native trace"
                        )
                    ),
                )
            )
            raise IllegalCast(
                message,
                witness=witness,
                fact=facts[-1],
                instances=self._witnessed(witness),
            )

        other = self._clone()
        other._loops = loops
        other._layout = layout
        other._instances = instances
        other._reindex = reindex
        other._order = list(draft.order)
        other._tags = dict(draft.tags)
        if draft.children:
            origins = dict(self._iname_origin)
            for parent, kids in draft.children.items():
                root_origin = origins.get(parent, parent)
                for kid in kids:
                    origins[kid] = root_origin
            other._iname_origin = origins
        other._kernel = _transformed(
            draft.kernel,
            _with_priority,
            [
                *_codegen_nests(layout, draft).values(),
                *_sum_priorities(draft),
            ],
        )
        other._code, other._strides = _stepped(
            other._kernel, draft.order, draft.tags
        )
        if self._target in _GPU_TARGETS:
            other._code = _prepare_opencl_local(other._code)
        other._reassoc = frozenset(draft.reassoc)
        other._atomic = frozenset(draft.atomic)
        other._reductions = dict(draft.reductions)
        other._reduction_info = dict(draft.reduction_info)
        other._sums = dict(draft.sums)
        other._outside = dict(draft.outside)
        other._data_dependent = frozenset(draft.data_dependent)
        other._parallel_reduce_temps = tuple(draft.parallel_reduce_temps)
        other._parallel_reduce_axes = {
            stmt: frozenset(axes)
            for stmt, axes in draft.parallel_reduce_axes.items()
        }
        other._parallel_reduce_lanes = dict(draft.parallel_reduce_lanes)
        earlier = self._buildable_into(other, draft, text, recipe, facts)
        leading_exact = {
            fact.id
            for fact in leading
            if fact.kind == "exactness"
        }
        for accumulated in sorted(set(draft.reassoc) - set(self._reassoc)):
            expected_id = self._fact_id(
                "cast",
                (*self._steps, recipe),
                f"exactness:{accumulated}",
                target=False,
            )
            if expected_id in leading_exact:
                continue
            shown = self._shown_array(accumulated)
            statement = (
                f"atomic updates of {shown} run at the same time after "
                f"{text}, so their sum is reassociated and compared at 'reassoc'"
                if accumulated in draft.concurrent
                else f"the accumulation into {shown} is reassociated by "
                f"{text}, so its result is compared at 'reassoc'"
            )
            facts.append(
                self._fact(
                    "exactness",
                    statement,
                    status="decided",
                    witness=None,
                    detail=f"exactness of {accumulated} lowered to reassoc",
                    step=recipe,
                    about=accumulated,
                )
            )
        if not cast:
            facts = [
                fact for fact in facts if fact.kind not in ("bijective", "monotone")
            ]
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._records = records
        other._facts = (*earlier, *facts)
        other._bind_exchange()
        return other

    def _exchange_fact(
        self,
        arrays: tuple[str, ...],
        text: str,
        recipe: tuple[str, tuple, dict],
        assumptions: tuple[str, ...],
    ) -> Any:
        names = ", ".join(arrays)
        detail = (
            "two uniform phases in one linearized OpenCL launch"
            if len(arrays) == 1
            else (
                f"uniform cooperative phases for {names} "
                "in one linearized OpenCL launch"
            )
        )
        return self._fact(
            "local-barriers",
            f"the launch after {text} fences {names} before read and any reuse",
            status="decided",
            witness=None,
            detail=detail,
            step=recipe,
            oracle="loopy-linearization",
            rests_on=assumptions,
        )

    def _bind_exchange(self, *, unchanged_order_from: Schedule | None = None) -> None:
        """Check the exact backend schedule passed to code generation."""
        arrays = self._records[-1].exchange if self._records else ()
        pr_temps = (
            self._parallel_reduce_temps
            if (
                self._target in _GPU_TARGETS
                and self._code is not None
                and self.buildable[0]
            )
            else ()
        )
        if not arrays and not pr_temps:
            return
        from loopty.cooperative import verify_local_barriers

        self._checked_exchange = verify_local_barriers(
            self, arrays=arrays, local_temps=pr_temps
        )
        self._hoisted = (self._code, self._checked_exchange.unit)
        # An assumption or storage step has no new monotone cast, but
        # its code needs a fresh check under the current assumptions.
        if unchanged_order_from is not None and arrays:
            fence = unchanged_order_from._exchange_fact(
                arrays, self._history[-1], self._steps[-1], self._assumption_ids
            )
            self._facts = (*self._facts, fence)
        elif pr_temps and not arrays:
            step_recipe = self._steps[-1] if self._steps else None
            parent = self._records[-1].parent if self._records else None
            if (
                parent is not None
                and self._history
                and step_recipe is not None
            ):
                expected_id = parent._fact_id(
                    "cast",
                    (*parent._steps, step_recipe),
                    "local-barriers",
                    target=True,
                )
                already = any(fact.id == expected_id for fact in self._facts)
                if not already:
                    names = ", ".join(pr_temps)
                    n_bars = len(self._checked_exchange.barrier_positions)
                    fence = parent._fact(
                        "local-barriers",
                        f"the launch after {self._history[-1]} fences local "
                        f"reduction buffer {names} with {n_bars} uniform "
                        "barrier(s)",
                        status="decided",
                        witness=None,
                        detail=(
                            "verified uniform CLK_LOCAL_MEM_FENCE barriers and "
                            f"race-free tree stages for {names}"
                        ),
                        step=step_recipe,
                        oracle="loopy-linearization",
                        rests_on=self._assumption_ids,
                    )
                    self._facts = (*self._facts, fence)

    def _buildable_into(
        self,
        other: Schedule,
        draft: _Draft,
        text: str,
        recipe: tuple[str, tuple, dict],
        facts: list[Any],
    ) -> tuple[Any, ...]:
        """Ask whether ``other`` can be built, and return the facts it keeps.

        The cast is legal; whether the target can build it is a separate
        question, about the schedule as it now stands, so it is asked again
        at every step. A kernel the rewrite could not write stays unwritten;
        anything else is read off the draft, and a later step can put right
        what an earlier one broke, such as an order loopy cannot keep. The
        one ``buildable`` fact a schedule carries is about its current
        reason, and is the fact ``require_buildable`` raises with, so it goes
        when the reason goes or changes; a new one is added to ``facts``.
        Returns this schedule's facts that ``other`` keeps.
        """
        if draft.kernel is None:
            reason = draft.unbuildable or self._unbuildable
        else:
            reason = _unbuildable_reason(
                draft,
                code_kernel=(
                    other._code if self._target in _GPU_TARGETS else None
                ),
            )
            if reason is None and draft.target in _GPU_TARGETS:
                reason = _scoped_opencl_reason(
                    other._code or other._kernel, self._term
                )
            for iname, tag in draft.tags.items():
                if reason or tag not in _C_SIMD_TAGS:
                    continue
                width = None
                for step, args, _ in reversed(self._steps):
                    if step != "split":
                        continue
                    try:
                        inner = other._loop(args[0].inner, text)
                    except ValueError:
                        continue
                    if inner == iname:
                        width = args[1]
                        break
                if draft.target not in _C_TARGETS or width is None:
                    reason = f"{tag} needs the inner half of a fixed-width split on C"
                elif tag == "omp_simd" and width == 1:
                    reason = "omp_simd needs at least two lanes"
                elif not _full_simd_lanes(
                    draft.kernel.default_entrypoint, iname, width
                ):
                    reason = f"{tag} needs all {width} lanes in each active split block"

        other._unbuildable = reason
        if reason is None:
            other._unbuildable_step = None
        elif reason != self._unbuildable or self._unbuildable_step is None:
            other._unbuildable_step = text
        else:
            other._unbuildable_step = self._unbuildable_step
        earlier = self._facts
        if reason != self._unbuildable:
            earlier = tuple(fact for fact in earlier if fact.kind != "buildable")
            if reason is not None:
                facts.append(
                    self._fact(
                        "buildable",
                        f"{self._target} code can be generated for "
                        f"{self._term.name} after {text}",
                        status="refuted",
                        witness=None,
                        detail=reason,
                        step=recipe,
                        oracle="loopy-target",
                        reason=reason,
                    )
                )
        return earlier

    def _first(self) -> Schedule:
        """The schedule the steps start from: this one, before any step."""
        return self._records[0].parent if self._records else self

    def _private_windows(self) -> frozenset[str]:
        """The arrays kept in a window every work item has its own of."""
        return frozenset(
            name for name, window in self._windows.items() if window.private
        )

    def _shared(
        self, dep: _Dep, reindex: isl.Map, work: _WorkItems, axis: str
    ) -> isl.Map:
        """``{ a -> b }``: the pairs whose two accesses share a work item of ``axis``.

        A statement with no loop on the axis runs on every work item of it,
        and so shares one with any other. Over the parameters that stand for
        a start loopy cannot say (:attr:`_WorkItems.hidden`), which the caller
        quantifies.
        """
        a, b = work.placements(dep, axis)
        src_idx = self._layout.index(dep.source)
        sink_idx = self._layout.index(dep.sink)
        first = reindex.fix_val(isl.dim_type.in_, 0, src_idx).apply_range(a)
        second = reindex.fix_val(isl.dim_type.in_, 0, sink_idx).apply_range(b)
        return first.apply_range(second.reverse())

    @staticmethod
    def _some_start(relation: isl.Map, work: _WorkItems) -> isl.Map:
        """``relation`` for some start of each loop loopy cannot say the start of."""
        for name in work.hidden:
            names = relation.get_var_names(isl.dim_type.param)
            if name in names:
                at = names.index(name)
                relation = relation.project_out(isl.dim_type.param, at, 1)
        return relation

    def _per_host_private(
        self,
        layout: _Layout,
        draft: _Draft,
        reindex: isl.Map,
        deps: tuple[_Dep, ...],
        total: isl.Map | None,
    ) -> tuple[tuple[_Dep, ...], isl.Map | None]:
        """Drop cross-iteration slot conflicts on host-privatized OpenMP windows.

        On the C target, :func:`loopty.lower._host_pragma` privatizes any
        temporary written and read strictly inside an OpenMP ``parallel`` or
        ``simd`` loop (``private(...)``). Storage reuse conflicts (window slot
        WAW/WAR) between distinct iterations therefore touch distinct copies;
        RAW value dependences remain intact for :meth:`_check_host_iterations`.
        """
        if (
            self._target != "c"
            or total is None
            or not self._windows
            or not any(tag in _HOST_TAGS for tag in draft.tags.values())
        ):
            return deps, total
        private = self._private_windows()
        if not private:
            return deps, total
        cur_deps = deps
        cur_total = total
        for name, _siblings, same in _host_iterations(
            layout, draft.order, draft.tags, reindex
        ):
            local = {
                array
                for array, window in self._windows.items()
                if array in private
                and all(
                    name in layout.coords[s.id]
                    for s in (*window.producers, *window.readers)
                )
            }
            if not local or cur_total is None:
                continue
            kept: list[_Dep] = []
            removed: isl.Map | None = None
            for dep in cur_deps:
                if dep.array not in local or (
                    dep.window is None and dep.kind == "raw"
                ):
                    kept.append(dep)
                    continue
                same_aligned = same.align_params(dep.relation.get_space())
                rel_aligned = dep.relation.align_params(same_aligned.get_space())
                mine = rel_aligned.intersect(same_aligned).coalesce()
                apart = rel_aligned.subtract(same_aligned).coalesce()
                if not mine.is_empty():
                    kept.append(dataclasses.replace(dep, relation=mine))
                if not apart.is_empty():
                    removed = apart if removed is None else removed.union(apart)
            if removed is None:
                continue
            needed = _union(dep.relation for dep in kept)
            if needed is not None:
                removed = removed.subtract(needed)
            cur_deps = tuple(kept)
            cur_total = cur_total.align_params(removed.get_space())
            removed = removed.align_params(cur_total.get_space())
            cur_total = cur_total.subtract(removed).coalesce()
        return cur_deps, cur_total

    def _check_host_iterations(
        self, text, recipe, layout, draft, reindex, deps, total
    ) -> None:
        """Enforce OpenMP independence beyond logical serial time."""
        if total is None and not self._updates:
            return
        for name, siblings, same in _host_iterations(
            layout, draft.order, draft.tags, reindex
        ):
            # Host temporaries written and read entirely in the loop are
            # private to that invocation. Even the same lane in a later
            # invocation cannot consume a value from an earlier one.
            local = {
                array
                for array, window in self._windows.items()
                if all(
                    name in layout.coords[s.id]
                    for s in (*window.producers, *window.readers)
                )
            }
            conflict = None if total is None else total.intersect(siblings)
            if (
                not local
                and not self._updates
                and (conflict is None or conflict.is_empty())
            ):
                continue
            for dep in (*deps, *self._updates, None):
                lost = False
                if dep is None:
                    if conflict is None or conflict.is_empty():
                        break
                    pairs = conflict
                else:
                    if (
                        dep.kind == "update"
                        and draft.tags.get(name) == "threads"
                        and dep.array in draft.atomic
                    ):
                        if not dep.relation.intersect(siblings).is_empty() and (
                            dep.source not in self._term.integer_accumulations
                            or dep.sink not in self._term.integer_accumulations
                        ):
                            draft.reassoc.add(dep.array)
                        continue
                    pairs = dep.relation.intersect(siblings)
                    if (
                        pairs.is_empty()
                        and dep.kind == "raw"
                        and dep.window is None
                        and dep.array in local
                    ):
                        pairs = dep.relation.subtract(same)
                        lost = True
                    if pairs.is_empty():
                        continue
                witness = self._pair_in(pairs)
                instances = self._witnessed(witness)
                if dep is None:
                    reason = "a required dependence crosses iterations"
                else:
                    first, second = dep.verbs()
                    reason = (
                        f"{instances[0]} {first} {self._shown_array(dep.array)}, "
                        f"{second} by {instances[1]}"
                    )
                why = (
                    "the private window does not survive between invocations"
                    if lost
                    else (
                        "different iterations run in no order; make the updates "
                        f"atomic, with atomic({draft.show_array(dep.array)}) "
                        "before this step"
                        if dep is not None
                        and dep.kind == "update"
                        and draft.tags.get(name) == "threads"
                        else "different iterations run in no order"
                    )
                )
                detail = f"{reason}. On {draft.show(name)}, {why}"
                message = f"{text} illegal: {detail}"
                raise IllegalCast(
                    message,
                    witness=witness,
                    instances=instances,
                    fact=self._fact(
                        "host-independence",
                        f"iterations of {draft.show(name)} are independent",
                        status="refuted",
                        witness=witness,
                        detail=detail,
                        step=recipe,
                        reason=message,
                        term=IslOnly("OpenMP iteration and private storage scope"),
                    ),
                )

    def _per_work_item(
        self, reindex: isl.Map, work: _WorkItems | None
    ) -> tuple[tuple[_Dep, ...], isl.Map | None]:
        """The dependences a step is checked against, and their union.

        Those of the schedule, but for an array kept in a window every work
        item has its own of (:attr:`Window.private`): two accesses on two
        work items touch two windows, so a pair of accesses to one slot, and
        a store after a read or another store of one cell, need an order
        only where the two may run on one work item along every axis. A loop
        whose start loopy cannot say may start anywhere, so such a pair stays
        wherever some start puts the two on one work item. A read of a cell
        stays as it is: it has to be on a work item that stored the cell,
        which :meth:`_first_crossing` asks (:meth:`_stored_elsewhere`). The
        pairs that go stay in the union where another dependence needs them.
        """
        deps, total = self._deps, self._deps_total
        private = self._private_windows()
        if work is None or total is None or not self._windows:
            return deps, total
        # A work-group scratchpad separates groups, never lanes of a group.
        groups = tuple(axis for axis in work.axes if axis.startswith("g."))
        scratch = {w.array for w in self._windows.values() if w.scratchpad}
        kept: list[_Dep] = []
        changed = False
        removed: isl.Map | None = None
        need_subtract = bool(self._flow_note)
        shared_cache: dict[tuple[str, str, str, str, tuple[str, ...]], isl.Map] = {}
        for dep in deps:
            axes = work.axes if dep.array in private else (
                groups if dep.array in scratch else ()
            )
            if not axes or (dep.window is None and dep.kind == "raw"):
                kept.append(dep)
                continue
            cache_key = (
                dep.source,
                dep.sink,
                dep.source_part,
                dep.sink_part,
                axes,
            )
            shared = shared_cache.get(cache_key)
            if shared is None:
                for axis in axes:
                    one = self._shared(dep, reindex, work, axis)
                    shared = one if shared is None else shared.intersect(one)
                assert shared is not None  # there is an axis
                shared = self._some_start(shared, work)
                shared_cache[cache_key] = shared
            mine = dep.relation.intersect(shared).coalesce()
            if not mine.is_empty():
                kept.append(dataclasses.replace(dep, relation=mine))
            if need_subtract:
                apart = dep.relation.subtract(shared).coalesce()
                if not apart.is_empty():
                    changed = True
                    removed = apart if removed is None else removed.union(apart)
            elif not dep.relation.is_subset(shared):
                changed = True
        if not changed:
            return deps, total
        needed = _union(dep.relation for dep in kept)
        if not need_subtract:
            return tuple(kept), needed
        assert removed is not None
        if needed is not None:
            removed = removed.subtract(needed)
        return tuple(kept), total.subtract(removed).coalesce()

    def _stored_elsewhere(
        self, dep: _Dep, reindex: isl.Map, work: _WorkItems, axis: str
    ) -> isl.Map:
        """The reads of a cell of a work item's own window that its store is not on.

        ``dep`` is a read after a store of one cell of an array every work
        item keeps a window of, and the read sees the store only on a work
        item the store runs on too. A store in no loop on the axis runs on
        every work item of it, and one in a loop on it on one, so a read on
        every work item (in no loop on the axis) of a cell a loop on it
        stored misses it on all work items but one. The pairs with a work
        item of ``axis`` the read runs on and the store does not, for some
        start loopy cannot say, are those the read would not see.
        """
        a, b = work.placements(dep, axis)
        src_idx = self._layout.index(dep.source)
        sink_idx = self._layout.index(dep.sink)
        stores = reindex.fix_val(isl.dim_type.in_, 0, src_idx).apply_range(a)
        reads = reindex.fix_val(isl.dim_type.in_, 0, sink_idx).apply_range(b)
        elsewhere = isl.Map.universe(stores.get_space()).subtract(stores)
        missed = elsewhere.apply_range(reads.reverse())
        return self._some_start(dep.relation.intersect(missed), work).coalesce()

    def _first_violation(
        self, schedule: isl.Map, deps: Sequence[_Dep] | None = None
    ) -> tuple[_Dep, tuple, str, Any] | None:
        """The first dependence the new order runs backwards, with its witness.

        Checking dependence by dependence rather than on the union is what lets
        the message name the array cell: the pair of instances alone does not say
        which access made them dependent. A dependence through a subscript isl
        cannot read is over every cell, and its witness is a pair that touches
        one cell on an example input where there is one (:meth:`_real_pair`),
        returned last with the cell; ``None`` there otherwise. Such a
        dependence with no pair on the inputs the caller gave defers to a
        later one that has one, or whose cells isl reads, before a drawn
        input is asked: the refusal names the caller's data where it can.
        """
        deferred: list[tuple[_Dep, isl.Map, str]] = []
        for dep in self._deps if deps is None else deps:
            verdict = isl_oracle.is_monotone(schedule, dep.relation)
            if verdict.ok:
                continue
            violating = self._violating(schedule, dep)
            if not _widened(dep):
                return dep, self._pair_in(violating), verdict.detail, None
            real = self._real_pair(dep, violating, drawn=False)
            if real is not None:
                return dep, real[0], verdict.detail, real[1]
            deferred.append((dep, violating, verdict.detail))
        for dep, violating, detail in deferred:
            real = self._real_pair(dep, violating, drawn=True)
            if real is not None:
                return dep, real[0], detail, real[1]
        if deferred:
            dep, violating, detail = deferred[0]
            return dep, self._pair_in(violating), detail, None
        return None

    def _violating(self, schedule: isl.Map, dep: _Dep) -> isl.Map:
        """The pairs of ``dep`` that ``schedule`` runs the other way round."""
        relation = dep.relation.subtract(
            isl.Map.identity(dep.relation.get_space().domain().map_from_set())
        )
        timed = relation.apply_domain(schedule).apply_range(schedule)
        lex = isl.Map.lex_lt(timed.get_space().domain())
        violating_times = timed.subtract(lex)
        inverse = schedule.reverse()
        return (
            violating_times.apply_domain(inverse)
            .apply_range(inverse)
            .intersect(relation)
        )

    def _witness(self, schedule: isl.Map, dep: _Dep) -> tuple:
        """A concrete violating pair, with the size parameters instantiated.

        The verdict is decided with the sizes free; the witness is printed with
        them fixed, because "instance ``S[t=0, i=8]``" is a sentence and
        "instance ``S[t=0, i=n-8]``" is a puzzle. The hint given to the schedule
        is preferred, and isl chooses when there is none.
        """
        return self._pair_in(self._violating(schedule, dep))

    # {{{ updates, and witnesses read off the example inputs

    def _concurrent_updates(
        self,
        text: str,
        schedule: isl.Map,
        reindex: isl.Map,
        work: _WorkItems | None,
        draft: _Draft,
    ) -> tuple[str, tuple, str, str, str] | None:
        """Updates of one cell the step runs at the same time, or reorders.

        Two updates of one cell (:func:`_updates`) need no order, since
        either order gives the sum, but they may not run at the same time:
        on two work items, or with the same time in the new order, which a
        loop tagged ``ilp`` or ``vec`` or on a hardware axis gives them,
        unless their array's updates are atomic (:meth:`atomic`). Returns
        the refusal of a pair that does (:meth:`_render_concurrent`), as
        ``(message, witness, detail, oracle, array)``, ``oracle`` being
        ``native`` when the pair was read off an example input. Otherwise
        ``None``, and every array whose updates the step runs at once or in
        another order than the source's is added to ``draft.reassoc``: its
        sum is reassociated.
        """
        if not self._updates:
            return None
        same = schedule.apply_range(schedule.reverse())
        offending: list[tuple[_Dep, list[tuple[str | None, isl.Map]]]] = []
        for dep in self._updates:
            relation = dep.relation
            timed = relation.apply_domain(schedule).apply_range(schedule)
            later = isl.Map.lex_gt(timed.get_space().domain())
            reordered = not timed.intersect(later).is_empty()
            together = relation.intersect(same)
            apart: list[tuple[str, isl.Map]] = []
            if work is not None:
                src_idx = self._layout.index(dep.source)
                sink_idx = self._layout.index(dep.sink)
                for axis in work.axes:
                    crossing = relation.intersect(
                        _apart(
                            reindex,
                            work.placed("", axis),
                            source_index=src_idx,
                            sink_index=sink_idx,
                        )
                    )
                    if not crossing.is_empty():
                        apart.append((axis, crossing))
            concurrent = not together.is_empty() or bool(apart)
            if concurrent and dep.array not in draft.atomic:
                ways: list[tuple[str | None, isl.Map]] = list(apart)
                if not together.is_empty():
                    ways.append((None, together))
                offending.append((dep, ways))
                continue
            if concurrent:
                draft.concurrent.add(dep.array)
            if (concurrent or reordered) and (
                dep.source not in self._term.integer_accumulations
                or dep.sink not in self._term.integer_accumulations
            ):
                draft.reassoc.add(dep.array)
        if offending:
            return self._render_concurrent(text, offending, draft, work)
        return None

    def _render_concurrent(
        self,
        text: str,
        offending: Sequence[tuple[_Dep, Sequence[tuple[str | None, isl.Map]]]],
        draft: _Draft,
        work: _WorkItems | None,
    ) -> tuple[str, tuple, str, str, str]:
        """The refusal of two updates of one cell that a step runs at once.

        ``offending`` are the pairs of statements whose updates the step runs
        at once, each with the ways it does: on a hardware axis, or (``None``)
        with the same time in its order. Two work items are named before an
        order: a pair on two of them has the same time too, since the order
        leaves a hardware axis out. A pair read off the inputs the caller gave
        is named before one isl picks, then one off a drawn input, as
        :meth:`_first_violation` chooses.
        """
        chosen: tuple[_Dep, Sequence[tuple[str | None, isl.Map]], Any] | None = None
        for drawn in (False, True):
            for dep, ways in offending:
                if not _widened(dep):
                    if not drawn:
                        chosen = (dep, ways, None)
                        break
                    continue
                real = self._real_pair(
                    dep, *(relation for _, relation in ways), drawn=drawn
                )
                if real is not None:
                    chosen = (dep, ways, real)
                    break
            if chosen is not None:
                break
        if chosen is None:
            dep, ways = offending[0]
            chosen = (dep, ways, None)
        dep, ways, real = chosen
        axis, violating = ways[0]
        found = None
        if real is not None:
            witness, found = real
            axis = ways[found.relation][0]
        else:
            witness = self._pair_in(violating)
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        oracle = "isl" if found is None else "native"
        if axis is None:
            loops = []
            for stmt_id in dict.fromkeys((source_id, sink_id)):
                for name in draft.coords.get(stmt_id, ()):
                    tag = draft.tags.get(name, "")
                    shown = f"{draft.show(name)} ({tag})"
                    if parallel_tag(tag) and shown not in loops:
                        loops.append(shown)
            how = (
                f"the {'loop' if len(loops) == 1 else 'loops'} "
                f"{' and '.join(loops)} {'leaves' if len(loops) == 1 else 'leave'} "
                "them in no order"
            )
        else:
            assert work is not None
            names = [
                draft.show(name)
                for name in dict.fromkeys(
                    (work.loops[source_id][axis], work.loops[sink_id][axis])
                )
                if name is not None
            ]
            how = (
                f"the {'loop' if len(names) == 1 else 'loops'} "
                f"{' and '.join(names) or 'of the statements'} on {axis} "
                f"{'runs' if len(names) == 1 else 'run'} them on two work items"
            )
        first, second = self._named(
            (source_id, source_coords), (sink_id, sink_coords)
        )
        if second.startswith("the same statement at "):
            # one statement's two instances: R[...] = ... (f.py:3) at c=0
            # and at c=1
            second = second.removeprefix("the same statement ")
        message = (
            f"{text} illegal: {first} and {second} both update {cell}{at}, and "
            f"{how}, so one can overwrite what the other added; make the "
            f"updates atomic, with atomic({draft.show_array(dep.array)}) before "
            f"this step{note}"
        )
        detail = f"two updates of {draft.show_array(dep.array)} run at the same time"
        return message, witness, detail, oracle, dep.array

    def _real_pair(
        self, dep: _Dep, *violating: isl.Map, drawn: bool | None = None
    ) -> tuple[tuple, Any] | None:
        """A pair of ``violating`` that touches one cell on an example input.

        ``violating`` may be several relations, each a way the step can be
        wrong (an axis of work items, an order). The inputs are taken in
        turn, and on each the pairs that touched one cell in the order the
        run reached them, each asked of the relations in turn; the found
        collision's ``relation`` is the position of the one it is in. At
        most :data:`_PAIRS_ASKED` pairs are asked of an input, which keeps a
        refusal quick on a large one: past them the next input is tried,
        and where none has a pair, the refusal names isl's.

        Only for a dependence through a subscript isl cannot read
        (:func:`_widened`), whose relation pairs every two instances: the
        pair isl picks out of it need not touch one cell, and one that
        does, on an input, is the collision the refusal is about,
        ``cell[0, 1] = cell[1, 2] = 1``. For a carried read, follow the
        consumer's read of the intermediate to the producer that stored that
        version and compare the producer's original read with the write. The inputs are
        the schedule's example inputs, then the module's
        ``example_inputs()``, then the drawn ones (:meth:`_example_logs`);
        ``drawn`` asks the drawn ones alone (``True``) or the others alone
        (``False``). Returns the witness, as :meth:`_pair_in` gives one, and
        the :class:`~loopty.faithful.Collision`, or ``None``.
        """
        if not _widened(dep):
            return None
        from loopty.faithful import carried_collisions, collisions

        kinds = {
            "raw": ("write", "read"),
            "war": ("read", "write"),
            "waw": ("write", "write"),
            "update": ("write", "write"),
        }[dep.kind]

        def wanted(first: Any, second: Any) -> bool:
            return (first.stmt, second.stmt) == (dep.source, dep.sink) and (
                first.kind,
                second.kind,
            ) == kinds

        for logged in self._example_logs(drawn):
            fixed = [_at_sizes(relation, logged.sizes) for relation in violating]
            found_pairs = (
                carried_collisions(self._term, logged, dep)
                if dep.through else collisions(self._term, logged, dep.array, wanted)
            )
            for found in itertools.islice(found_pairs, _PAIRS_ASKED):
                for position, relation in enumerate(fixed):
                    if self._holds(relation, found.first, found.second):
                        witness = (
                            (found.first[0], dict(found.first[1])),
                            (found.second[0], dict(found.second[1])),
                            dict(logged.sizes),
                        )
                        return witness, dataclasses.replace(found, relation=position)
        return None

    def _holds(
        self,
        relation: isl.Map,
        first: tuple[str, Mapping[str, int]],
        second: tuple[str, Mapping[str, int]],
    ) -> bool:
        """Whether ``relation``, at an input's sizes, holds of two instances."""
        layout = self._origin_layout
        ctx = relation.get_ctx()

        def point(space: Any, instance: tuple[str, Mapping[str, int]]) -> Any:
            stmt_id, coords = instance
            values = [layout.index(stmt_id), *coords.values()]
            values += [0] * (layout.width + 1 - len(values))
            out = isl.Set.universe(space)
            for position, value in enumerate(values):
                out = out.fix_val(
                    isl.dim_type.set, position, isl.Val.int_from_si(ctx, int(value))
                )
            return out

        try:
            pairs = relation.intersect_domain(
                point(relation.domain().get_space(), first)
            ).intersect_range(point(relation.range().get_space(), second))
            return not pairs.is_empty()
        except isl.Error:
            return False

    def _example_logs(self, drawn: bool | None = None) -> Iterator[Any]:
        """What the term touched on each example input, logged once.

        The inputs are the schedule's own (:meth:`example`), the module's
        ``example_inputs()`` and the inputs drawn from the declared types,
        as the faithfulness fact takes them (:mod:`loopty.faithful`), each
        interpreted with a log of the cells it touched
        (:func:`loopty.interpret.interpret`). ``drawn`` keeps the drawn ones
        alone (``True``) or the others alone (``False``). An input the term
        cannot be interpreted on is passed over. Every schedule built from
        this one shares the logs.
        """
        cache = self._logged
        if "logs" not in cache:
            cache["logs"] = self._log_inputs()
        for logged, sampled in cache["logs"]:
            if drawn is None or drawn == sampled:
                yield logged

    def _log_inputs(self) -> list[tuple[Any, bool]]:
        """Each input of :meth:`_example_logs`, logged, and whether it was drawn."""
        from loopty.faithful import MAX_INSTANCES, Logged, _copy, _inputs, _sizes_of
        from loopty.interpret import interpret

        sources: list[tuple[str, Any, bool]] = []
        if self._examples is not None:
            sources.append(
                ("the schedule's example inputs", dict(self._examples), False)
            )
        if hasattr(self._source, "fn"):
            try:
                for label, arguments, record in _inputs(self._source, self._term):
                    if not isinstance(arguments, str):
                        sources.append((label, arguments, record is not None))
            except Exception:  # noqa: BLE001 - an input not made is passed over
                pass
        logs: list[tuple[Any, bool]] = []
        for label, arguments, sampled in sources:
            log: list[Any] = []
            copies = {name: _copy(value) for name, value in arguments.items()}
            try:
                with np.errstate(all="ignore"):
                    interpret(self._term, copies, limit=MAX_INSTANCES, log=log)
            except Exception:  # noqa: BLE001 - an input not interpreted is passed over
                continue
            logs.append((Logged(label, _sizes_of(self._term, arguments), log), sampled))
        return logs

    # }}}

    def _pair_in(self, relation: isl.Map) -> tuple:
        """One pair of instances ``relation`` holds, named, and its sizes.

        Read off at the size hint where the relation has a pair there, as a
        witness is (see :meth:`_witness`), and at isl's choice otherwise.
        """
        bad = self._at_hint(relation)
        n_params = bad.dim(isl.dim_type.param)
        n_in = bad.dim(isl.dim_type.in_)
        wrapped = bad.wrap()
        if n_params:
            wrapped = wrapped.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(wrapped)
        if point is None:  # pragma: no cover - the map is known to be non-empty
            return ()
        params = dict(
            zip(
                bad.get_var_names(isl.dim_type.param),
                point[:n_params],
                strict=False,
            )
        )
        source = point[n_params : n_params + n_in]
        sink = point[n_params + n_in :]
        return (self._name_instance(source), self._name_instance(sink), params)

    def _statements(self) -> dict[str, Stmt]:
        """The term's statements by id, which a refusal names its instances by."""
        return {stmt.id: stmt for stmt in self._term.stmts}

    def _named(self, *instances: tuple[str, dict[str, int]]) -> list[str]:
        """Instances as a refusal names them (:func:`loopty.source.instances_text`).

        A statement of a call by the call's path, where two calls of one
        kernel need telling apart, and an array by its path.
        """
        return instances_text(self._statement_names(), *instances)

    def _witnessed(self, witness: Any) -> tuple[str, ...]:
        """A refusal's witness, its instances as its message names them.

        ``(('S0', {'t': 0, 'i': 8}), ('S0', {'t': 1, 'i': 7}), {'nt': 16})``
        is ``('u[t + 1, i] = ... (f.py:3) at t=0, i=8', 'the same statement at
        t=1, i=7')`` (:meth:`_named`); a witness of another shape, a point of
        isl's, has none.
        """
        if not isinstance(witness, tuple) or len(witness) < 2:
            return ()
        *instances, sizes = witness
        if not isinstance(sizes, Mapping) or not all(
            isinstance(instance, tuple)
            and len(instance) == 2
            and isinstance(instance[0], str)
            and isinstance(instance[1], Mapping)
            for instance in instances
        ):
            return ()
        try:
            return tuple(self._named(*instances))
        except Exception:  # noqa: BLE001 - the witness by its ids still stands
            return ()

    def _name_instance(self, point: Sequence[int]) -> tuple[str, dict[str, int]]:
        """A uniform-space point read back as ``(statement id, coordinates)``."""
        stmt_id = self._origin_layout.stmt_ids[int(point[0])]
        coords = self._origin_layout.coords[stmt_id]
        return stmt_id, {
            iname: int(value)
            for iname, value in zip(coords, point[1:], strict=False)
        }

    def _render_violation(
        self,
        text: str,
        dep: _Dep,
        witness: tuple,
        _: str,
        found: Any = None,
        step: str = "",
    ) -> str:
        """The rejection message: which instance, which cell, which way round.

        The sizes are part of the message, not decoration. The verdict is
        decided with them free, so the witness is one violating pair out of
        many, and which one isl picks depends on the ``sizes`` hint (and, when
        the hint makes the violating set empty, is isl's own choice instead).
        A reader comparing two runs of the same demo needs to see at which sizes
        the pair was read off, or the numbers look unstable.
        """
        if not witness:  # pragma: no cover - a violation always has a witness
            return f"{text} illegal: {dep.kind} on {dep.array} runs backwards"
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        source_verb, sink_verb = dep.verbs()
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        if dep.window is not None:
            # a window's pair, and the fix: take the window after the step,
            # which a tag that drops the order it is kept over has none of
            pair = _slot_pair_text(dep, witness, self._statements(), now=True)
            window = self._windows.get(dep.array)
            fix = (
                "a window keeps the order it was taken in, so take it after this "
                "step"
                if step not in ("tag", "on_groups", "on_items")
                else f"{self._shown_array(dep.array)} is kept in a window over the "
                "order this tag drops"
                if window is None or window.private
                else f"{self._shown_array(dep.array)} is kept in a window over the "
                "order this tag "
                "drops, one for every work item since its size is not a number "
                "(in global memory on OpenCL); a window of a number of cells is "
                "each work item's own"
            )
            if window is not None and window.scratchpad:
                fix = "work items in one group share this scratchpad slot"
            return f"{text} illegal: {pair}{at}; {fix}"
        first, second = self._named(
            (source_id, source_coords), (sink_id, sink_coords)
        )
        return (
            f"{text} illegal: {first} {source_verb} {cell}, {sink_verb} by "
            f"{second}, scheduled earlier{at}{note}"
        )

    def _cell_and_sizes(
        self, dep: _Dep, coords: dict[str, int], params: dict[str, int], found: Any
    ) -> tuple[str, str, str]:
        """The cell a refusal names, where its pair was read off, and a note.

        From the example input it was found on, with what the subscript read
        there, when there is one (:meth:`_real_pair`); from isl's pair at the
        sizes otherwise, and then, when the subscript is one isl cannot read,
        a note for the end of the message that says the pair is isl's. The
        flag a checked point sets is the check's flag, a name no line of the
        source wrote.
        """
        if dep.array in dict(self._term.checks):
            # the flag a checked point sets, which no line of the source names
            cell = "the check's flag"
            if found is not None:
                return cell, f" on {found.at}{found.where}", ""
            return cell, self._sizes_shown(params), ""
        if found is not None:
            return found.cell_text, f" on {found.at}{found.where}", ""
        cell = f"{dep.array}[{_cell_text(dep.source_indices, coords, params)}]"
        if any(flag == dep.array for flag, _message in self._term.checks):
            # a checked point's flag, one cell no line of the file names
            cell = self._shown_array(dep.array)
        at = self._sizes_shown(params)
        note = ""
        if _widened(dep):
            why = (
                f"no example input connects that read of {dep.through} to a "
                f"producer read and a conflicting write of {dep.array}"
                if dep.through
                else "no example input has two such instances on one cell"
            )
            note = (
                f". The pair is isl's: the cell {_subscript_text(dep, self._term)} "
                f"is read from an array, which isl cannot follow, and {why}"
            )
        return cell, at, note

    def _sizes_shown(self, params: dict[str, int]) -> str:
        """`` (at nb=1, isl's choice)``: the sizes a pair was read off at.

        The parameters that stand for an array's cell, a row's length, are
        left out: they are no size of the user's.
        """
        return _sizes_text(params, self._sizes, dict(self._term.reflected))

    def _at_hint(self, obj: Any) -> Any:
        """``obj`` with the sizes fixed at the hint, if it has a point there.

        A witness is read off at the sizes the schedule was given when it
        can be (see :meth:`_witness`), and at isl's choice when the hint
        leaves nothing to read.
        """
        if not self._sizes:
            return obj
        names = obj.get_var_names(isl.dim_type.param)
        fixed = obj
        for name, value in self._sizes.items():
            if name in names:
                fixed = fixed.fix_val(
                    isl.dim_type.param,
                    names.index(name),
                    isl.Val.int_from_si(obj.get_ctx(), value),
                )
        return obj if fixed.is_empty() else fixed

    def _first_crossing(
        self,
        text: str,
        reindex: isl.Map,
        work: _WorkItems,
        deps: Sequence[_Dep] | None = None,
        total: isl.Map | None = None,
        *,
        exchanges: set[str] | None = None,
    ) -> tuple[str, tuple, str, _WorkItemRefusal | None] | None:
        """A dependence the schedule puts on two work items, or ``None``.

        Asked of the union of the dependences first, with every part of a
        statement where any part of it runs (:attr:`_WorkItems.spread`),
        which is what the verdict is about when nothing crosses. When
        something might, each dependence and each axis is asked with the
        work items its two accesses run on (:meth:`_WorkItems.placed`), and
        what ``loopy.flow`` finds besides with the union's. The pairs within
        one instance that only work items separate (see
        :func:`_within_instances`) are asked as dependences are. Returns the
        message, the witness, the detail and any attributed proof witness.
        ``reindex`` takes
        the term's instances to the schedule's; ``deps`` and ``total`` are the
        dependences and their union, the schedule's where not given (see
        :meth:`_per_work_item`).
        """
        if deps is None:
            deps, total = self._deps, self._deps_total
        crossed = False
        spread: dict[str, isl.Map] = {}
        if total is not None:
            total = total.subtract(
                isl.Map.identity(total.get_space().domain().map_from_set())
            )
            spread = {
                axis: _apart(reindex, work.spread[axis]) for axis in work.axes
            }
            crossed = any(
                not total.intersect(spread[axis]).is_empty() for axis in work.axes
            )
        private = self._private_windows()
        # The zeros of a program's array go where the statements that store
        # it run (see _zeros_tags), so a statement's own crossing is the one
        # to name where there is one, and the zeros' pairs are asked last.
        zeros = _zeros_ids(self._term)
        ordered = sorted(
            deps if crossed else (),
            key=lambda dep: dep.source in zeros or dep.sink in zeros,
        )
        for dep in (*ordered, *self._within):
            for axis in work.axes:
                if dep.array in private:
                    # two work items keep two windows: only a read can miss
                    # a store, made on a work item it is not on
                    if dep.window is not None or dep.kind != "raw":
                        continue
                    elsewhere = self._stored_elsewhere(dep, reindex, work, axis)
                    if elsewhere.is_empty():
                        continue
                    return self._render_crossing(
                        text, dataclasses.replace(dep, relation=elsewhere), axis,
                        reindex, work,
                    )
                apart = _apart(
                    reindex,
                    *work.placements(dep, axis),
                    source_index=self._layout.index(dep.source),
                    sink_index=self._layout.index(dep.sink),
                )
                if dep.relation.intersect(apart).is_empty():
                    continue
                # Defer only inter-statement, intra-group scratchpad
                # communication (including reductions reading/reusing __local).
                # The backend must exhibit uniform local fences.
                window = self._windows.get(dep.array)
                if (
                    exchanges is not None
                    and window is not None
                    and window.scratchpad
                    and axis.startswith("l.")
                    and dep.source != dep.sink
                    and dep.source_part in ("", "sum")
                    and dep.sink_part in ("", "sum")
                ):
                    exchanges.add(dep.array)
                    continue
                return self._render_crossing(text, dep, axis, reindex, work)
        if not crossed or total is None:
            return None
        mine = _union(dep.relation for dep in deps)
        others = total if mine is None else total.subtract(mine)
        for axis in work.axes:
            crossing = others.intersect(spread[axis])
            if crossing.is_empty():
                continue
            return self._unattributed_crossing(  # pragma: no cover - see below
                text, crossing, axis, reindex, work
            )
        return None

    def _unattributed_crossing(
        self,
        text: str,
        relation: isl.Map,
        axis: str,
        reindex: isl.Map,
        work: _WorkItems,
    ) -> tuple[str, tuple, str, None]:  # pragma: no cover - loopy.flow agrees here
        """A crossing only ``loopy.flow``'s dependences have, which name no cell.

        The schedule is checked against the union of both (see
        :func:`_cross_check`), so a dependence only the other finds is refused
        too, with the pair of instances and no array cell.
        """
        spread = work.spread[axis]
        witness, _, _ = self._crossing_witness(
            relation, axis, reindex, work, spread, spread
        )
        message = (
            f"{text} illegal: a dependence loopty.flow finds joins two work "
            f"items of {axis}, and nothing in a kernel orders two work items "
            "through global memory"
        )
        return message, witness, f"a dependence joins two work items of {axis}", None

    def _crossing_witness(
        self,
        relation: isl.Map,
        axis: str,
        reindex: isl.Map,
        work: _WorkItems,
        source: isl.Map,
        sink: isl.Map,
    ) -> tuple[tuple, tuple[int, int], dict[str, int]]:
        """A pair of ``relation`` on two work items of ``axis``, and the two.

        ``source`` and ``sink`` give the work items each end runs on (see
        :meth:`_WorkItems.placed`). The pair and its work items are sampled
        together, at the size hint where there is a point there, and the
        parameters that stand for a start loopy could not say, or for the
        work item a sum's statement runs on, are dropped first, since a
        witness is read at sizes and not at those. Then recover their concrete
        values at that exact point for the proof's independently bound variables.
        """
        pairs = (
            reindex.apply_range(source)
            .product(reindex.apply_range(sink))
            .intersect_domain(relation.wrap())
            .intersect_range(isl.Map(_OTHER_WORK_ITEM).wrap())
        )
        full = pairs.wrap().flatten()
        points = full
        for name in work.hidden:
            names = points.get_var_names(isl.dim_type.param)
            if name in names:
                points = points.project_out(isl.dim_type.param, names.index(name), 1)
        points = self._at_hint(points)
        n_params = points.dim(isl.dim_type.param)
        names = points.get_var_names(isl.dim_type.param)
        if n_params:
            points = points.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(points)
        if point is None:  # pragma: no cover - the pairs are known to be there
            return (), (0, 0), {}
        params = dict(zip(names, point[:n_params], strict=True))
        width = self._origin_layout.width + 1
        values = point[n_params:]
        source_instance = self._name_instance(values[:width])
        sink_instance = self._name_instance(values[width : 2 * width])
        hidden = {}
        if work.hidden:
            fixed = full
            for k, value in enumerate(values):
                fixed = fixed.fix_val(isl.dim_type.set, k, value)
            for name, value in params.items():
                k = fixed.find_dim_by_name(isl.dim_type.param, name)
                fixed = fixed.fix_val(isl.dim_type.param, k, value)
            hidden = {
                name: value
                for name, value in isl_oracle.sample_parameters(fixed).items()
                if name in work.hidden
            }
        items = values[2 * width], values[2 * width + 1]
        return (source_instance, sink_instance, params), items, hidden

    def _render_crossing(
        self, text: str, dep: _Dep, axis: str, reindex: isl.Map, work: _WorkItems
    ) -> tuple[str, tuple, str, _WorkItemRefusal]:
        """The refusal of a dependence between two work items, and its witness.

        Which instance, which cell, and why the two run on two work items:
        the loop on the axis puts them there, by its values, or one of the
        statements has no loop on the axis and runs on every work item of it,
        or a sum on the axis runs the access on every work item of it and the
        statement's own instruction on one.
        """
        witness, (first, second), hidden = self._crossing_witness(
            dep.relation,
            axis,
            reindex,
            work,
            *work.placements(dep, axis),
        )
        refusal = _WorkItemRefusal(dep, witness, axis, (first, second), hidden)
        apart = dep.relation.intersect(
            _apart(
                reindex,
                *work.placements(dep, axis),
            )
        )
        real = self._real_pair(dep, apart)
        found = None
        if real is not None:
            witness, found = real
            first = second = None
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        source_loop = work.loops[source_id][axis]
        sink_loop = work.loops[sink_id][axis]
        hints: list[str] = []
        if source_loop is None or sink_loop is None:
            # each access by what it does, as the pair named them: "the
            # write is in a sum", where the pair said who writes and where
            roles = {
                "raw": ("the write", "the read"),
                "war": ("the read", "the write"),
                "waw": ("the first write", "the second write"),
            }[dep.kind]
            everywhere: list[str] = []
            # the statements of those, for the zeros among them
            everywhere_ids: list[str] = []
            parts: list[str] = []
            body_a, body_b = work.body_items(dep, axis)
            for stmt_id, loop, part, role, body in (
                (source_id, source_loop, dep.source_part, roles[0], body_a),
                (sink_id, sink_loop, dep.sink_part, roles[1], body_b),
            ):
                if loop is not None:
                    continue
                if axis not in work.summed[stmt_id]:
                    if not everywhere:
                        parts.append("")
                    everywhere.append(role)
                    everywhere_ids.append(stmt_id)
                elif part == "":
                    item = work.result_items.get((stmt_id, axis))
                    where = "one work item" if item is None else f"work item {item}"
                    parts.append(
                        f"{role} is on {where} of {axis}, once its sum "
                        f"on {axis} is done"
                    )
                elif body is not None:
                    parts.append(
                        f"{role} of the shared cell runs on work item {body} of {axis}"
                    )
                elif part == "sum":
                    parts.append(f"{role} is in a sum, on every work item of {axis}")
                else:
                    parts.append(
                        f"{role} is for the length of a row, on every work item "
                        f"of {axis}"
                    )
            if everywhere:
                both = len(everywhere) > 1
                parts[parts.index("")] = (
                    f"{' and '.join(everywhere)} {'are' if both else 'is'} in no "
                    f"loop on {axis}, so on every work item of it"
                )
                # zeros the tag could not place (see _zeros_tags): why, and
                # why they are there at all (see _drop_unseen_zeros)
                zeros = _zeros_ids(self._term)
                for stmt_id in dict.fromkeys(everywhere_ids):
                    if stmt_id in zeros:
                        hints.append(self._kept_zeros_hint(zeros[stmt_id], axis))
            how = "; ".join(parts)
        else:
            one = source_loop == sink_loop
            loops = (
                self._shown(source_loop)
                if one
                else f"{self._shown(source_loop)} and {self._shown(sink_loop)}"
            )
            which = (
                f"work items {first} and {second} of it"
                if {source_loop, sink_loop} <= work.known and first is not None
                else "two work items of it"
            )
            how = (
                f"the {'loop' if one else 'loops'} {loops} on {axis} "
                f"{'runs' if one else 'run'} them on {which}"
            )
        source_verb, sink_verb = dep.verbs()
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        window = self._windows.get(dep.array)
        if dep.window is None:
            first, second = self._named(
                (source_id, source_coords), (sink_id, sink_coords)
            )
            pair = f"{first} {source_verb} {cell}, {sink_verb} by {second}"
            why = (
                f"each work item keeps a window of {self._shown_array(dep.array)} "
                "of its own, which no other work item sees"
                if window is not None and window.private
                else "nothing in a kernel orders two work items through global "
                "memory"
            )
        else:
            pair = _slot_pair_text(dep, witness, self._statements())
            why = (
                f"a window of {self._shown_array(dep.array)} whose size is not a "
                "number is one for every work item (in global memory on OpenCL), "
                "so its slots are "
                "shared by them, which nothing orders; a window of a number of "
                "cells is each work item's own"
            )
        if window is not None and window.scratchpad:
            why = "scratchpad transfers between work items require synchronization"
        message = (
            f"{text} illegal: {pair} on another work item{at}: {how}, and {why}"
            f"{note}{''.join(hints)}"
        )
        detail = (
            f"a {dep.kind} dependence on {dep.array} joins two work items of {axis}"
        )
        return message, witness, detail, refusal

    # }}}

    def _fact(
        self,
        kind: str,
        statement: str,
        status: str,
        witness: Any,
        detail: str,
        step: tuple[str, tuple, dict],
        oracle: str = "isl",
        reason: str = "",
        about: str = "",
        rests_on: tuple[str, ...] = (),
        term: Any = None,
    ) -> Any:
        """One ledger entry for one question about one step.

        ``step`` is the step's recipe, ``(method, args, kwargs)``, and the
        fact's id is :meth:`fact_id` with it as the last step: the steps up to
        this one, and not a count of them, because two schedules of one kernel
        both have a first step and keep facts in one ledger. ``about`` tells
        apart two facts of one kind about one step, such as the exactness of
        two accumulations one ``tag`` reassociates, and is the array's name.

        ``oracle`` is who answered: ``isl`` for the two questions about meaning,
        ``loopy-target`` for the one about what the backend can generate.

        ``status`` is ``"decided"``, ``"refuted"``, or ``"assumed"`` for a
        question the oracle could not answer, which a step that refuses all
        the same records (see :meth:`_definedness_fact`), with no oracle.

        ``detail`` is the answer in the oracle's own words, and every fact
        keeps it. A refuted fact also carries ``reason``, the explanation a
        reader is owed: for a refused cast, the message of the
        :class:`IllegalCast` it raises, and for a schedule the target cannot
        build, the limit in words. ``reason`` is what lanky prints under a
        ``REFUTED`` line (``lanky.cli.refutation_lines``), and ``detail``
        reaches only the JSON ledger, so a refutation explained by ``detail``
        alone reads as unexplained on the screen. A refuted fact given no
        ``reason`` falls back on its ``detail``, so none is left without one.

        ``witness`` is recorded when isl gave one, which is for the two
        questions about meaning: an instance a reindexing misses, or a pair of
        instances that shows it is not one for one, or the dependence a new
        order runs backwards.
        Exactness and buildability are not questions for isl, and their facts
        have none.

        ``rests_on`` names the facts the answer takes for granted, which for a
        ``monotone`` cast of a kernel that rewrites its layout are the layout's
        facts (see :attr:`_layout_ids`).

        ``term`` is the claim for Lean, a :class:`Cast` for the two questions
        about meaning, which Lean states from the steps' records and proves
        when it is asked (see :func:`prove`).
        """
        from lanky.ledger import Fact, Status

        provenance: dict[str, Any] = {
            "oracle": oracle,
            "detail": detail,
            "dependences": self._flow_note,
            "target": self._target,
        }
        if witness:
            provenance["witness"] = witness
        if status in ("refuted", "assumed"):
            provenance["reason"] = reason or detail
        suffix = f":{about}" if about else ""
        if kind in ("bijective", "monotone"):
            # decided where the sizes are as assumed (see assume)
            rests_on = (*rests_on, *self._assumption_ids)
        return Fact(
            # what a step means is the same on every target, and a schedule
            # retargeted shares those facts; what the target builds is not
            id=self._fact_id(
                "cast",
                (*self._steps, step),
                f"{kind}{suffix}",
                target=kind in ("buildable", "local-barriers"),
            ),
            kind=kind,
            statement=statement,
            term=term,
            status=(
                Status.REFUTED
                if status == "refuted"
                else Status.ASSUMED
                if status == "assumed"
                else Status.DECIDED
            ),
            decided_by=None if status == "assumed" else oracle,
            provenance=provenance,
            where=_called_at() or self._kernel_where(),
            owner=self._term.name,
            rests_on=rests_on,
        )

    def facts(self) -> tuple:
        """The facts of the steps taken so far: the term steps' rows, then the casts'.

        A math step's rows (:meth:`rewrite`), a precompute's and a
        tabulation's (:meth:`precompute`, :meth:`tabulate`) are made when
        they are first asked for, under ``lanky check`` and ``loopty run``,
        since they may run the kernel: never when the file is imported.
        """
        steps = (
            *self.__dict__.get("_rewrites", ()),
            *self.__dict__.get("_precomputes", ()),
            *self.__dict__.get("_tabulates", ()),
            *self.__dict__.get("_implementations", ()),
        )
        rows = tuple(fact for step in steps for fact in step.facts(self))
        return (*rows, *self._facts)

    def artifact_facts(self, arguments: Mapping[str, Any] | None = None) -> tuple:
        """What the compiled library of this schedule does, read off the build.

        Opt-in, as :meth:`storage_facts` is: the schedule is compiled on
        ``arguments`` (its example inputs, or its file's, when none are
        given), and the build's intermediate code, machine code, flags and
        imports are read (:mod:`loopty.artifact`). One ``compiled-artifact``
        fact, ``decided`` at the trust class of a decision procedure for
        the fragment it reads, ``refuted`` with the line that breaks it, or
        ``assumed`` where it declines; and the ``assumption`` about the
        compiler's semantics it rests on.
        """
        from loopty.artifact import artifact_facts

        return artifact_facts(self, arguments)

    def quantize(
        self,
        arg: Any,
        scheme: Any = "Q8_0",
        *,
        name: str | None = None,
    ) -> Any:
        """Lower a floating-point weight matrix ``arg`` into a block-quantized schedule.

        Delegates to :func:`loopty.quantize.quantize_kernel`, returning a
        :class:`~loopty.quantize.QuantizedSchedule` with offline weight packer,
        dynamic Q8_0 activation quantizer, ISL-proved 4-row packed kernel
        (``0 REFUTED``), ``dot_isa`` non-overflow proofs, and a ``DECIDED``
        quantization error-bound fact.
        """
        from loopty.quantize import quantize_kernel

        arg_name = arg if isinstance(arg, str) else getattr(arg, "name", str(arg))
        return quantize_kernel(self, arg_name, scheme, target=self.target, name=name)

    def tile_waterfall(
        self,
        loop: Any,
        widths: Sequence[int] = (8, 4, 1),
        *,
        hoist: str | Sequence[str] | None = None,
        name: str | None = None,
    ) -> Any:
        """Decompose ``loop`` into ISL-proved disjoint, exhaustive greedy strips.

        Delegates to :func:`loopty.waterfall.tile_waterfall`, returning a
        :class:`~loopty.waterfall.WaterfallSchedule` with zero padding waste
        for arbitrary dynamic trip counts ``T >= 0``.
        """
        from loopty.waterfall import tile_waterfall

        return tile_waterfall(
            self, loop, widths=widths, hoist=hoist, target=self.target, name=name
        )


def _assumption_text(expr: Any, sizes: set[str], condition: str) -> str:
    """An assumption as isl text, or a ``ValueError`` saying why it cannot be one."""
    from loopty.flow import NonAffine, expr_text

    if isinstance(expr, prim.LogicalAnd):
        return " and ".join(
            _assumption_text(child, sizes, condition) for child in expr.children
        )
    if not isinstance(expr, prim.Comparison) or expr.operator == "!=":
        raise ValueError(
            f"assume({condition}): an assumption is a comparison of sizes, "
            "==, <, <=, > or >=, or several joined with &"
        )
    names = {
        node.name for side in (expr.left, expr.right) for node in _variables(side)
    }
    unknown = sorted(names - sizes)
    if unknown:
        raise ValueError(
            f"assume({condition}): {', '.join(unknown)} is not a size of the "
            "kernel, and an assumption is about its sizes"
        )
    try:
        left = expr_text(expr.left, None, None)
        right = expr_text(expr.right, None, None)
    except NonAffine as exc:
        raise ValueError(
            f"assume({condition}): isl states affine expressions of the sizes, "
            "with // and % by a number, and nothing else"
        ) from exc
    operator = "=" if expr.operator == "==" else expr.operator
    return f"{left} {operator} {right}"


def _variables(expr: Any) -> list[Any]:
    """Every variable of a pymbolic expression."""
    if isinstance(expr, prim.Variable):
        return [expr]
    if isinstance(expr, prim.ExpressionNode):
        from lanky.terms import init_args

        return [found for arg in init_args(expr) for found in _variables(arg)]
    if isinstance(expr, tuple | list):
        return [found for item in expr for found in _variables(item)]
    return []


def _key(name: str, target: str, steps: Sequence[tuple[str, tuple, dict]]) -> str:
    """``spmv[c].split(spmv.j, 2)``: :attr:`Schedule.key`."""
    return name + _steps_text(target, steps)


def _steps_text(target: str | None, steps: Sequence[tuple[str, tuple, dict]]) -> str:
    """``[c].split(spmv.j, 2)``: a key after the name.

    With no target, the steps alone, ``split(spmv.j, 2)``, which is what a
    cast's fact is keyed by. A handle is written as its path.
    """
    calls = [_call_text(step) for step in steps]
    if target is None:
        return ".".join(calls)
    return f"[{target}]" + "".join(f".{call}" for call in calls)


def _call_text(step: tuple[str, tuple, dict]) -> str:
    """One recipe as the call it is, every argument written out.

    An isl map or union map, which is what :meth:`Schedule.affine` records,
    is written as its text, which is what ``affine`` also accepts.
    """
    method, args, kwargs = step

    def shown(value: Any) -> str:
        if isinstance(value, isl.Map | isl.BasicMap | isl.UnionMap):
            return repr(str(value))
        if type(value) is tuple and value and any(map(_is_theorem, value)):
            items = ", ".join(shown(item) for item in value)
            return f"({items},)" if len(value) == 1 else f"({items})"
        if method == "implement":
            from loopty.library import LibraryFunction

            if isinstance(value, LibraryFunction):
                return value.name
        if _is_theorem(value):
            # a theorem a math step cites, by its name, as the step was written
            return value.__name__
        return repr(value)

    parts = [shown(arg) for arg in args]
    parts += [f"{name}={shown(value)}" for name, value in kwargs.items()]
    return f"{method}({', '.join(parts)})"


def _is_theorem(value: Any) -> bool:
    """Whether ``value`` is a theorem or a program a math step names, by its name."""
    name = getattr(value, "__name__", None)
    return isinstance(name, str) and (
        isinstance(getattr(value, "fact_id", None), str)
        or hasattr(value, "goal")
        or type(value).__name__ == "Program"
    )


def _sizes_text(
    params: dict[str, int], hint: dict[str, int], hidden: Iterable[str] = ()
) -> str:
    """`` at n=16, nx=16`` (`` hinted``), or nothing when there are no sizes.

    ``hidden`` are parameters that are no size of the user's: those that
    stand for an array's cell, ``nl_cnt_i`` for the row length ``cnt[i]``
    (see :class:`loopty.idx.Reflections`), whose value isl picked for a
    row the pair need not be in.
    """
    params = {name: value for name, value in params.items() if name not in hidden}
    if not params:
        return ""
    inner = ", ".join(f"{name}={value}" for name, value in sorted(params.items()))
    honoured = all(hint.get(name, value) == value for name, value in params.items())
    how = "as hinted" if hint and honoured else "isl's choice"
    return f" (at {inner}, {how})"


def _no_update_text(stmt: Stmt, named: Named) -> str:
    """What a statement that writes an array does instead of updating it.

    ``y[cell[c, k]] = y[cell[c, k]] * yl[c, k] (f.py:12), which is not
    y[cell[c, k]] plus a value that reads nothing else of y``, for
    :meth:`Schedule.atomic`, the statement named as ``named`` names it, with
    what it writes where its text is shortened (``y[cell[c, k]] = ... (f.py:12)
    writes y[cell[c, k]] = ...``) or where it has none; the sum of a value
    that is not an integer into an integer array is named as such (see
    :func:`loopty.trace.update_exactness`).
    """
    from lanky.terms import render

    from loopty.trace import update_operands

    array = stmt.assignee.array
    indices = named.spelled(stmt, *stmt.assignee.indices)
    (value,) = named.spelled(stmt, stmt.expr)
    cell = f"{array}[{', '.join(render(i) for i in indices)}]"
    written = named(stmt.id)
    if not stmt.text or "..." in stmt.text:
        written = f"{written} writes {cell} = {render(value)}"
    if stmt.kind != "accumulate":
        return f"{written}, which replaces the cell's value"
    if update_operands(stmt.expr, stmt.assignee, stmt.guard) is not None:
        return (
            f"{written}, which adds a value that is not an integer to an integer "
            "array: each partial sum is truncated when it is stored, so the "
            "order of the updates changes the result"
        )
    return (
        f"{written}, which is not {cell} plus a value that reads nothing else "
        f"of {array}"
    )


#: How many pairs that touch one cell a refusal asks of one example input
#: before it tries the next (see :meth:`Schedule._real_pair`).
_PAIRS_ASKED = 200


def _at_sizes(relation: isl.Map, sizes: Mapping[str, int]) -> isl.Map:
    """``relation`` with the sizes of one input fixed."""
    names = relation.get_var_names(isl.dim_type.param)
    ctx = relation.get_ctx()
    for name, value in sizes.items():
        if name in names:
            relation = relation.fix_val(
                isl.dim_type.param,
                names.index(name),
                isl.Val.int_from_si(ctx, int(value)),
            )
    return relation


def _subscript_text(dep: _Dep, term: Term | None = None) -> str:
    """``y[cell[c, j]]``: the cell an end of ``dep`` reads from an array, as written.

    The source's, unless only the sink's subscript is one isl cannot read
    (:func:`_widened`): ``y[i]`` written and ``y[p[j]]`` read names the read.
    Its loops as the source spells them, ``i`` where a program named the
    loop ``i_0`` (:attr:`loopty.term.Stmt.spelled`), when ``term`` is given.
    """
    from lanky.terms import render

    sink = _unread(dep.sink_indices) and not _unread(dep.source_indices)
    indices = dep.sink_indices if sink else dep.source_indices
    if term is not None:
        try:
            stmt = term.stmt(dep.sink if sink else dep.source)
        except KeyError:
            stmt = None
        if stmt is not None:
            indices = as_spelled(stmt, *indices, binders=term.binders)
    return f"{dep.array}[{', '.join(render(i) for i in indices)}]"


def _cell_text(
    indices: Sequence[Any], coords: dict[str, int], params: dict[str, int]
) -> str:
    """The array cell an instance touches, evaluated where it can be."""
    from pymbolic import evaluate

    context = {**params, **coords}
    out = []
    for index in indices:
        try:
            out.append(str(evaluate(_plain(index), context)))
        except Exception:
            out.append(str(index))
    return ", ".join(out)


def _set_over(stmt: Stmt) -> isl.Set:
    """A statement's domain with its set dimensions named after its inames."""
    domain = stmt.domain
    for k, iname in enumerate(stmt.inames):
        domain = domain.set_dim_name(isl.dim_type.set, k, iname)
    return domain


#: Exactness classes, strictest first. ``exact`` is a request for the bits;
#: ``approx`` promises only a few digits.
_EXACTNESS_ORDER = ("exact", "reassoc", "approx")


def _element_exactness(term: Term, name: str) -> str:
    """The exactness class of an array's element type.

    A program's temporaries are arrays with element sorts too
    (:attr:`loopty.term.Term.temporaries`), and are asked like parameters.
    """
    for param, typ in (*term.params, *term.temporaries):
        if param != name:
            continue
        dtype = getattr(typ, "dtype", typ)
        try:
            from lanky.prelude import exactness_of

            return exactness_of(dtype)
        except Exception:
            break
    return "approx"


def _slot_pair_text(
    dep: _Dep, witness: tuple, stmts: Mapping[str, Stmt], now: bool = False
) -> str:
    """Two accesses to one slot of a window, in words, ``source`` first.

    ``div[i] = f[i + 1] - f[i] (fusion.py:40) at i=1 reads f[0] from slot 0
    of the window lambda j: j % 3, which f[j] = ... (fusion.py:31) at j=3
    overwrites with f[3]``, each instance named as :func:`~loopty.source.instances_text`
    names it. With ``now``, the second is what a step would run first:
    ``which ... would now overwrite with f[3] first``.
    """
    (source_id, source_coords), (sink_id, sink_coords), params = witness
    mine = _cell_text(dep.source_indices, source_coords, params)
    theirs = _cell_text(dep.sink_indices, sink_coords, params)
    source, sink = instances_text(
        stmts, (source_id, source_coords), (sink_id, sink_coords)
    )
    slot = _slot_text(dep, source_coords, params)
    window = f"{slot} of the window {dep.window}"
    if dep.kind == "raw":
        later = (
            f"would now read {dep.array}[{theirs}] first"
            if now
            else f"reads {dep.array}[{theirs}]"
        )
        return (
            f"{source} stores {dep.array}[{mine}] in {window}, from which "
            f"{sink} {later}"
        )
    later = (
        f"would now overwrite with {dep.array}[{theirs}] first"
        if now
        else f"overwrites with {dep.array}[{theirs}]"
    )
    verb, where = ("reads", "from") if dep.kind == "war" else ("stores", "in")
    return (
        f"{source} {verb} {dep.array}[{mine}] {where} {window}, which "
        f"{sink} {later}"
    )


def _slot_text(dep: _Dep, coords: dict[str, int], params: dict[str, int]) -> str:
    """``slot 0``: the slot of the window the source of ``dep`` touches."""
    from pymbolic import evaluate

    try:
        values = [
            evaluate(_plain(index), {**params, **coords})
            for index in dep.source_indices
        ]
        slot = [evaluate(expr, {}) for expr in dep.window.at(values)]
    except Exception:  # noqa: BLE001 - a binder of a sum, say: no number
        return "a slot"
    return "slot " + _slot_index(slot)


def _slot_index(values: Sequence[Any]) -> str:
    """``0``, or ``(1, 0)``: a slot's indices, as the placement returns them."""
    shown = ", ".join(str(value) for value in values)
    return shown if len(values) == 1 else f"({shown})"


def _cell_names(
    producers: Sequence[Stmt], rank: int, taken: Collection[str] = ()
) -> tuple[str, ...]:
    """Names for the indices of a cell, as a placement names them.

    The loop variables the first producer stores at, ``j`` for ``f[j]``, when
    it stores at its loop variables, each once; ``i0``, ``i1``, ...
    otherwise.
    """
    producer = producers[0]
    indices = producer.assignee.indices
    names = [
        index.name if isinstance(index, prim.Variable) else None for index in indices
    ]
    if None in names or len(set(names)) != len(names) or len(names) != rank:
        return tuple(f"i{k}" for k in range(rank))
    # as the source spells them, j where a program named the loop j_0
    spelled = dict(zip(producer.inames, producer.spelled or producer.inames,
                       strict=False))
    shown = [spelled.get(name, name) for name in names if name is not None]
    if len(set(shown)) == len(shown) and not set(shown) & set(taken):
        return tuple(shown)
    return tuple(name for name in names if name is not None)


def _joined(names: Iterable[str], word: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``: names in a sentence."""
    shown = list(names)
    if len(shown) < 2:
        return "".join(shown)
    return f"{', '.join(shown[:-1])} {word} {shown[-1]}"


def _not_pointwise(
    stmt: Stmt, array: str, term: Term, named: Named | None = None
) -> str | None:
    """Why :meth:`Schedule.substitute` cannot compute ``stmt`` where it is read.

    ``None`` when it can: an assignment of one cell per instance, at its own
    loop variables, each once (``f[j]``, or ``f[k, j]`` in loops ``j`` and
    ``k``), of an expression with no sum in it, under no guard isl cannot
    state, and reading nothing of ``array``. Then each read ``f[e]`` is the
    expression with the loop variables replaced by ``e``, which is what
    loopy's ``assignment_to_subst`` writes.
    """
    named = named or statement_names(term)
    said = named(stmt.id)
    indices = stmt.assignee.indices
    names = [
        index.name if isinstance(index, prim.Variable) else None for index in indices
    ]
    if stmt.kind != "assign":
        return (
            f"{said} accumulates into {array}, and a substitution computes a "
            "value stored once"
        )
    if None in names or len(set(names)) != len(names) or set(names) != set(stmt.inames):
        shown = ", ".join(str(index) for index in named.spelled(stmt, *indices))
        loops = named.spelled(stmt, *(prim.Variable(name) for name in stmt.inames))
        return (
            f"{said} stores {array}[{shown}], and a substitution computes a "
            "statement that stores one cell per instance, at its own loop "
            f"variables ({', '.join(str(loop) for loop in loops)}), each once"
        )
    if reductions_of(stmt.expr):
        return (
            f"{said} stores a sum, which a substitution would compute again "
            "at every read of it; only a pointwise statement is substituted"
        )
    if stmt.unnarrowed:
        conjuncts = ", ".join(conjunct for conjunct, _why in stmt.unnarrowed)
        return (
            f"{said} runs under a guard isl cannot state ({conjuncts}), so "
            "which cells it stores is not known"
        )
    if any(
        kind == "read" and name == array
        for kind, name, _indices, _part in _accesses(stmt, term)
    ):
        return f"{said} reads {array} as well as storing it"
    return None


def _computed_in(term: Term, producer: Stmt) -> Any:
    """The dtype the lowered code computes ``producer``'s value in, or ``None``.

    :class:`loopty.promotion.Promotion`'s, the one the lowering plans every
    operation of the value by, or ``None`` where it is not known there;
    :func:`_substituted_kernel` compares it with the dtype the array is
    stored in.
    """
    from loopty.promotion import Promotion

    _native, computed = Promotion(term).types(producer.expr)
    return computed


def _loopy_dtype(kernel: Any, insn_id: str) -> Any:
    """The dtype loopy reads the value of instruction ``insn_id`` as, or ``None``."""
    from loopy.type_inference import TypeReader

    try:
        typed = lp.infer_unknown_types(kernel, expect_completion=True)
        entry = typed.default_entrypoint
        (found,) = TypeReader(entry, typed.callables_table)(
            entry.id_to_insn[insn_id].expression
        )
        return found.numpy_dtype
    except Exception:  # noqa: BLE001 - any doubt is read as a conversion
        return None


def _widens(value: Any, stored: Any) -> bool:
    """Whether storing an integer of dtype ``value`` as ``stored`` keeps it.

    A wider integer holds every value of a narrower one, and an unsigned one
    every value of a narrower unsigned one; ``np.can_cast`` with ``"safe"``
    says exactly that, and nothing of a float.
    """
    import numpy as np

    return (
        value is not None
        and value.kind in "iu"
        and stored.kind in "iu"
        and np.can_cast(value, stored, casting="safe")
    )


def _unconverted_in_subscripts(kernel: Any, rules: Mapping[str, Any]) -> Any:
    """``kernel``, each rule of ``rules`` read in a subscript without its cast.

    ``rules`` maps the name of a substitution rule whose body is a widening
    (loopy's ``TypeCast`` to a wider integer) to the name of a rule with the
    same arguments and the body inside the cast. An invocation of the first
    inside a subscript becomes one of the second; a read used as a value
    keeps the conversion. The walk is loopy's uncached mapper: its cached
    one keys a result by the expression alone, so a read used as a value
    after the same read in a subscript, ``x[q[i]] + q[i] * q[i]``, was given
    the subscript's rule, and ``q[i] * q[i]`` of a 32-bit ``t[i]`` stored in
    64 bits was computed in 32.
    """
    from loopy.kernel.data import SubstitutionRule
    from loopy.symbolic import UncachedIdentityMapper

    entry = kernel.default_entrypoint
    substitutions = dict(entry.substitutions)
    for name, index_name in rules.items():
        rule = substitutions[name]
        substitutions[index_name] = SubstitutionRule(
            name=index_name, arguments=rule.arguments, expression=rule.expression.child
        )

    class _InSubscripts(UncachedIdentityMapper):
        def __init__(self) -> None:
            super().__init__()
            self.depth = 0

        def map_subscript(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            aggregate = self.rec(expr.aggregate, *args, **kwargs)
            self.depth += 1
            try:
                index = self.rec(expr.index, *args, **kwargs)
            finally:
                self.depth -= 1
            return type(expr)(aggregate, index)

        def map_call(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
            function = expr.function
            parameters = tuple(self.rec(p, *args, **kwargs) for p in expr.parameters)
            if (
                self.depth
                and isinstance(function, prim.Variable)
                and function.name in rules
            ):
                function = prim.Variable(rules[function.name])
            return type(expr)(function, parameters)

    mapper = _InSubscripts()
    entry = entry.copy(
        substitutions=substitutions,
        instructions=[
            insn.with_transformed_expressions(mapper) for insn in entry.instructions
        ],
    )
    return kernel.with_kernel(entry)


def _substituted_kernel(
    kernel: Any,
    array: str,
    removed: Sequence[str],
    producer: str,
    computed: Any = None,
) -> tuple[Any, str | None]:
    """``kernel`` with ``array`` computed where it is read, or why not.

    The instructions ``removed`` go first: they zero the array where the
    program made it, and loopy's ``assignment_to_subst`` takes an array
    whose every read has one writer before it. That writer, the instruction
    ``producer``, becomes a substitution rule, and loopy drops it, the
    temporary and the loops it leaves empty once no read is left; the loops
    the zeros leave empty go too, which loopy would otherwise warn of.

    A store converts the value to the array's element type: ``u[j] * 0.1``
    of a ``Real`` ``u`` is a double, which a ``float32`` cell rounds, and a
    ``Real`` stored in a ``Nat`` cell is truncated. The rule would hand
    every read the value unconverted. So where the dtype the value is
    computed in (``computed``, from :func:`_computed_in`, or loopy's own
    reading of the instruction where that is not known) is not the array's,
    the producer's value is cast to the array's dtype first (loopy's
    ``TypeCast``), which C converts exactly as it converts a store. A read
    in a subscript gets it too, and loopy generates the subscript with the
    cast, since its isl reader declines one (:mod:`loopty.isl_reading`):
    ``x[(int16_t) (t[i])]`` of a 32-bit value stored in sixteen bits. But a
    widening, an integer stored in a wider integer, keeps the value it
    converts, and is the last thing done to it, so a read in a subscript
    reads the value inside it (#145): ``x[t[i]]`` of a ``Fin[n]`` entry
    stored in a ``Nat`` array, and ``x[n - 1 - i]`` of an index computed in
    32 bits, which loopy reads as affine. A conversion inside the value
    (``(t[j] + 1) % n`` of a ``Fin[n]`` entry is computed in 64 bits, with
    ``t[j]`` cast) widens the arithmetic, not the value, and is kept
    everywhere. Returns the kernel, or ``None`` and the reason in words.
    """
    from loopy.symbolic import TypeCast

    value = computed
    try:
        entry = kernel.default_entrypoint
        dtype = entry.temporary_variables[array].dtype
        stored = None if dtype is None or dtype is lp.auto else dtype.numpy_dtype
        if value is None:
            value = _loopy_dtype(kernel, producer)
        converts = stored is not None and value != stored
        if converts:
            entry = entry.copy(
                instructions=[
                    insn.copy(expression=TypeCast(dtype, insn.expression))
                    if insn.id == producer
                    else insn
                    for insn in entry.instructions
                ]
            )
            kernel = kernel.with_kernel(entry)
        if removed:
            loops = {
                name
                for insn in entry.instructions
                if insn.id in removed
                for name in insn.within_inames
            }
            kernel = lp.remove_instructions(kernel, set(removed))
            kernel = lp.remove_unused_inames(kernel, loops)
        before = set(kernel.default_entrypoint.substitutions)
        kernel = lp.assignment_to_subst(kernel, array)
        if converts and _widens(value, stored):
            entry = kernel.default_entrypoint
            taken = set(entry.substitutions) | entry.all_variable_names()
            rules: dict[str, str] = {}
            for name in sorted(set(entry.substitutions) - before):
                if not isinstance(entry.substitutions[name].expression, TypeCast):
                    continue
                index_name = f"{name}_index"
                while index_name in taken:
                    index_name = f"{index_name}_"
                taken.add(index_name)
                rules[name] = index_name
            kernel = _unconverted_in_subscripts(kernel, rules)
    except Exception as exc:  # noqa: BLE001 - loopy's refusals are of many kinds
        return None, (
            f"loopy could not compute {array} where it is read: "
            f"{type(exc).__name__}: {exc}"
        )
    return kernel, None


def _shifts(shift: int | tuple[int, ...], depth: int, text: str) -> tuple[int, ...]:
    """The shift of each loop :meth:`Schedule.fuse` fuses, as it was given.

    A number shifts the one loop of a fusion of one loop, and ``0`` every
    loop of any fusion; otherwise there is one number per loop, outermost
    first.
    """
    if isinstance(shift, bool):
        raise TypeError(f"{text}: a shift is a whole number, not {shift!r}")
    if isinstance(shift, int):
        if depth == 1 or shift == 0:
            return (shift,) * depth
        raise ValueError(
            f"{text}: the fusion fuses {depth} loops, so it takes one shift per "
            f"loop, outermost first, such as shift=({shift}, 0)"
        )
    values = tuple(shift)
    if len(values) != depth or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in values
    ):
        raise ValueError(
            f"{text}: the fusion fuses {depth} loop{'s' if depth > 1 else ''}, "
            f"so it takes {depth} whole number{'s' if depth > 1 else ''} as its "
            f"shift, outermost first, not {shift!r}"
        )
    return values


def _check_factor(factor: int) -> None:
    """A split or tile factor has to be a positive integer."""
    if factor < 1:
        raise ValueError(f"a split factor must be positive, not {factor}")


class _Inexpressible(ValueError):
    """A reindexing the kernel rewrite cannot write for loopy, and why."""


def _nested_domain_maps(
    entry: Any, mapping: isl.Map
) -> tuple[isl.Map, isl.Map] | None:
    """Factor a total two-coordinate map along an actual loopy domain nest.

    The new row must depend on the old row alone. At a fixed old row, the
    new fiber coordinate can depend on both; the old row is a parameter of
    that map. Separate bijectivity makes each inverse available to loopy.
    Coverage of the backend row domain keeps its length lookup even when
    the fiber is empty.
    """
    source = _dim_names(mapping, isl.dim_type.in_)
    target = _dim_names(mapping, isl.dim_type.out)
    if len(source) != 2 or len(target) != 2 or not set(source) <= entry.all_inames():
        return None
    # An intermediate rewrite must not capture the other source coordinate.
    if target[1] == source[0] or target[0] == source[1]:
        return None
    row_home, fiber_home = (entry.get_home_domain_index(name) for name in source)
    if row_home == fiber_home:
        return None
    if row_home not in entry.all_parents_per_domain()[fiber_home]:
        return None
    row = mapping.project_out(isl.dim_type.in_, 1, 1).project_out(
        isl.dim_type.out, 1, 1
    )
    fiber = mapping.project_out(isl.dim_type.out, 0, 1).move_dims(
        isl.dim_type.param, mapping.dim(isl.dim_type.param), isl.dim_type.in_, 0, 1
    )
    if not row.is_bijective() or not fiber.is_bijective():
        return None

    def covers(names: Sequence[str], domain: isl.Set) -> bool:
        if domain.plain_is_universe():
            return True
        actual = _as_set(as_isl(entry.get_inames_domain(frozenset(names))))
        dims = actual.get_var_names(isl.dim_type.set)
        axes = _picking(len(dims), [dims.index(name) for name in names])
        return actual.apply(axes).is_subset(domain)

    if not covers(source, mapping.domain()) or not covers(source[:1], row.domain()):
        return None
    return fiber, row


def _affine_kernel(
    kernel: Any,
    mapping: isl.Map,
    pieces: Mapping[str, isl.Map] | None = None,
    sizes: Sequence[str] = (),
) -> tuple[Any, str | None]:
    """The loopy kernel reindexed along ``mapping``, or why it cannot be.

    ``lp.map_domain`` would be the obvious call, and it is what the skew used
    to make. It solves the map for each old iname and accepts only an equation
    with a unit coefficient, so it refuses every map that is not unimodular,
    the diamond among them ("No suitable equation for 't' found"), and some
    that are, depending on the order in which isl eliminates. The same rewrite
    is done here from what isl says about the map directly:

    * the domain that defines the mapped loops becomes its image under the
      map (the identity on its other loops), which isl states exactly, with an
      existentially quantified constraint where the image has holes;
    * a domain nested in it, which names mapped loops as parameters (the fiber
      of a ragged loop, the domain of a reduction), becomes its image too, with
      the new loops as its parameters;
    * each old loop variable is replaced, in every instruction, by the
      quasi-affine expression of the new ones that isl gives for the inverse on
      that domain, such as ``floor((a + b)/2)``, which is exact on the image.

    ``pieces``, when given, maps each instruction in the mapped loops to a
    map of its own, all of them over the loops ``mapping`` names on both
    sides. Maps that are all one map are that map. Otherwise loopy still
    gives the new loops one domain, since the statements share them, and the
    rewrite gives each instruction back its own part of it (see
    :func:`_shared_image`): the domain is the union of the images, or the
    polyhedral hull of the union when that is not one basic set, and in each
    instruction the old loops are replaced by its own inverse, and it is
    predicated on its own image, such as ``(1 + a + b) mod 2 = 0`` for a
    statement moved half a step along the diamond. A domain nested in the
    loops moves along the map of the instructions that run in it, and has to
    have one, and so does the instruction that computes a ragged row's length
    for the fiber of those instructions (see :func:`_with_bound_maps`).

    A total two-coordinate map over a row and a nested fiber may factor
    into one bijection on the row and one on each fiber, parameterized by
    its row. Both steps then rewrite actual loopy domains, including the
    instruction that reads the fiber length (see :func:`_nested_domain_maps`).

    Maps per statement that take different loops to the same new ones fuse
    those loops (see :meth:`Schedule.fuse`), and each statement's loops are
    then a domain of their own: two loops in sequence. The new loops get one
    domain all the same, the union of every statement's image as above, in
    place of the domains the maps take, and a domain nested in one of those
    moves along the map of the statements in it (see :func:`_fused_plan`).

    The map is the same object the checker reasons about, so the two cannot
    drift apart. What cannot be written this way comes back as the reason, and
    the kernel unchanged: loops that no one domain defines, an image that is
    not one basic set, an inverse that is piecewise, an instruction in some of
    the mapped loops and not the others, and, with maps per statement, a
    nested domain whose instructions move by different maps, a row's length
    that bounds fibers whose statements do, or an instruction in the loops
    that is no statement's and bounds none of their loops; and, for maps
    that fuse, loops that share a domain with a loop no map takes, and that
    are not its outer ones (see :func:`_cut_for`).
    """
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
    # mentions, and the old priority names loops that no longer exist. The
    # caller sets the priority to the nest it has just checked.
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


#: What a plan of :func:`_affine_kernel` gives: the new domains, the
#: instructions in their new loops, each instruction's substitution of its old
#: loops (``None`` for every instruction), and the predicate of each that runs
#: at fewer points than the loops it shares.
_Plan = tuple[list[Any], list[Any], dict[Any, dict[str, Any]], dict[str, Any]]


def _shared_plan(
    entry: Any,
    mapping: isl.Map,
    pieces: Mapping[str, isl.Map] | None,
    sizes: Sequence[str] = (),
) -> _Plan:
    """The rewrite along one map, or maps per statement over the same loops.

    One domain defines every loop the map takes, and the new loops replace
    them there; see :func:`_affine_kernel`. Raises :class:`_Inexpressible`
    with what cannot be written.
    """
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    mapped = set(inputs)
    loops = ", ".join(inputs)

    current = domains_of(entry)
    homes = [
        k
        for k, domain in enumerate(current)
        if mapped & set(domain.get_var_names(isl.dim_type.set))
    ]
    if len(homes) != 1 or not mapped <= set(
        current[homes[0]].get_var_names(isl.dim_type.set)
    ):
        raise _Inexpressible(
            f"the loops {loops} are not all defined by one loopy domain, and "
            "the map does not factor into separate bijections covering a row "
            "and its nested fiber"
        )
    home = homes[0]
    before = current[home]
    if pieces is not None:
        first = next(iter(pieces.values()))
        if all(piece.is_equal(first) for piece in pieces.values()):
            mapping, pieces = first, None

    insns = []
    for insn in entry.instructions:
        inside = mapped & insn.within_inames
        if inside and inside != mapped:
            raise _Inexpressible(
                f"instruction {insn.id} runs in {', '.join(sorted(inside))} "
                f"and not in all of {loops}"
            )
        if inside:
            insn = insn.copy(
                within_inames=(insn.within_inames - mapped) | set(outputs)
            )
        insns.append(insn)

    if pieces is not None:
        pieces = _with_bound_maps(entry, mapped, pieces)
    domains = list(current)
    predicates: dict[str, Any] = {}
    substitutions: dict[Any, dict[str, Any]]
    if pieces is None:
        domains[home] = _image(before, mapping)
        substitutions = {None: _substitution(mapping, before)}
    else:
        images = {key: _image_set(before, piece) for key, piece in pieces.items()}
        domains[home], predicates = _shared_image(images, before, sizes)
        substitutions = {
            key: _substitution(piece, before) for key, piece in pieces.items()
        }
    for k, domain in enumerate(current):
        if k != home and mapped & set(domain.get_var_names(isl.dim_type.param)):
            moved = mapping if pieces is None else _governing(entry, domain, pieces)
            domains[k] = _image_of_params(domain, moved)
    return domains, insns, substitutions, predicates


def _fused_plan(
    entry: Any, pieces: Mapping[str, isl.Map], sizes: Sequence[str] = ()
) -> _Plan:
    """The rewrite along maps per statement that fuse loops of two domains.

    The maps take different loops to the same new ones, and the statements
    of each take loops that one domain defines and no other loop: two loops
    the lowering wrote one after the other, ``{ [j] }`` and ``{ [i] }``, or
    the outer loops of a domain, which is cut after them first
    (:func:`_cut_for`).
    Each such domain goes, and the new loops get one domain in place of the
    first of them, the union of every statement's image under its own map,
    or its polyhedral hull, with each statement predicated on its own image
    and given its own inverse, as for maps per statement over one domain
    (see :func:`_shared_image`). A domain nested in the loops a map takes
    moves along that map; the list is then nested again, since a domain
    nested in the second loop now hangs from the first
    (:func:`loopty.lower._nest_domains`). Raises :class:`_Inexpressible`
    with what cannot be written.
    """
    from loopty.lower import _nest_domains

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
    """``domains``, with each one whose outer loops a map takes cut after them.

    A fusion of the outer loop of a nest, ``{ [i, j] }``, with a loop of one
    level, ``{ [w] }``, takes ``i`` and not ``j``, and the two share one
    domain because no statement of the kernel left the nest between them.
    The domain is cut as the lowering cuts it when one does
    (:func:`loopty.lower._statement_domains`): ``{ [i] }`` over the loops the
    map takes, and ``[i] -> { [j] }``, nested in it, with every constraint of
    the domain. The loops a map takes are the outer ones of its statements'
    nest, and are found in the domain by name: a domain's order of loops is
    not the nest's (loopy main keeps a domain's loops in namedisl's order, so
    a tile of ``r`` and ``c`` gives ``[r_inner, r_outer, c_outer, c_inner]``,
    and loopy 2025.2 puts the two loops of a split after the others,
    ``[j, i_outer, i_inner]``), so they are put first (:func:`_leading`)
    before the cut. A domain that does not have every loop a map takes is
    left as it is, and refused by :func:`_fused_plan`.
    """
    from loopty.lower import _outer_part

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


def _leading(domain: Any, first: Sequence[str]) -> Any:
    """``domain`` with the loops ``first`` as its first dimensions, in that order.

    The other loops follow in the order the domain has them. Only the order
    of the dimensions changes, not the points, and a basic set stays one.
    """
    names = list(domain.get_var_names(isl.dim_type.set))
    order = [*first, *(name for name in names if name not in first)]
    if order == names:
        return domain
    out = _as_set(domain).apply(
        _picking(len(names), [names.index(name) for name in order])
    )
    for k, name in enumerate(order):
        out = out.set_dim_name(isl.dim_type.set, k, name)
    if isinstance(domain, isl.BasicSet):
        return _one_basic_set(out, domain)
    return out


def _first(own: Any, others: frozenset[Any]) -> frozenset[Any]:
    """The predicates ``own`` and ``others``, with ``own`` evaluated first.

    loopy joins an instruction's predicates with ``&&`` in no particular
    order, and a condition of an ``if`` among them may read an array. At a point of
    the shared loops that is another statement's, this instruction's inverse
    names a loop value it does not have, so each other predicate that could
    fault there, by reading an array, calling a function or dividing by
    something that is not a number, becomes ``own and it``, which C
    evaluates left to right; one that only compares loop variables and sizes
    is safe anywhere and stays as it is. ``own`` stays a predicate of its
    own: loopy's bounds check reads the instruction's domain off the
    predicates it can turn into sets, and skips one it cannot, such as a
    conjunction with a guard that reads an array.
    """
    from loopty.lower import walk

    def could_fault(node: Any) -> bool:
        if isinstance(node, prim.Subscript | prim.Call):
            return True
        return isinstance(
            node, prim.FloorDiv | prim.Quotient | prim.Remainder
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


def _substitution(mapping: isl.Map, domain: Any) -> dict[str, Any]:
    """Each old loop as the expression of the new ones that ``mapping`` gives."""
    from loopy.symbolic import pw_aff_to_expr

    inverse = _inverse(mapping, domain)
    out = {}
    for k, name in enumerate(_dim_names(mapping, isl.dim_type.in_)):
        piece = inverse.get_pw_aff(k).coalesce()
        if piece.n_piece() != 1:
            raise _Inexpressible(
                f"the inverse of the map is piecewise in {name} ({piece}), "
                "and a loop variable is replaced by one expression"
            )
        out[name] = pw_aff_to_expr(to_named(piece))
    return out


def _common_strides(images: isl.Set, hull: isl.BasicSet) -> isl.BasicSet:
    """Keep each lattice shared by all images at a fixed outer-loop prefix."""
    from math import gcd

    kind = isl.dim_type.set
    rank = images.dim(kind)
    for axis in range(rank):
        # Inner coordinates cannot establish a stride of an outer loop.
        inner = rank - axis - 1
        prefix = images.project_out(kind, axis + 1, inner) if inner else images
        pieces = [
            part.to_set().get_stride_info(axis) for part in prefix.get_basic_sets()
        ]
        stride = gcd(*(piece.get_stride().to_python() for piece in pieces))
        if stride <= 1:
            continue
        space = isl.LocalSpace.from_space(prefix.get_space())
        offset = pieces[0].get_offset()
        difference = isl.Aff.var_on_domain(space, kind, axis) - offset
        while stride > 1:
            # Different pieces may be cosets of one larger stride. A point
            # excluded by that candidate gives an actual displacement that
            # every common stride must divide. Each retry strictly reduces it.
            lattice = difference.mod_val(stride).zero_basic_set()
            missed = prefix.subtract(lattice.to_set())
            if missed.is_empty():
                shared = lattice.add_dims(kind, inner) if inner else lattice
                hull = hull.intersect(shared)
                break
            delta = difference.eval(missed.sample_point())
            stride = gcd(stride, delta.to_python()) if delta.is_int() else 1
    return hull


def _shared_image(
    images: Mapping[str, isl.Set], before: Any, sizes: Sequence[str] = ()
) -> tuple[isl.BasicSet, dict[str, Any]]:
    """One domain for loops whose statements move by maps of their own.

    loopy gives a loop one domain, and a statement one set of loops, so two
    statements that interleave in the new loops have to share them, and the
    loops have to run over every point either statement has. The domain is
    the union of the images when isl coalesces it into one basic set, which
    keeps a lattice both images lie on (the diamond's parity, say) for
    :func:`_stepped` to step over. Otherwise the polyhedral hull is
    intersected with each stride shared by every image at a fixed prefix.
    Each instruction whose image is less than that domain gets it back as
    a predicate, the gist of its image
    in the domain as loopy writes a condition, as the lowering cuts back a
    statement an ``if`` narrows; a gist loopy cannot write is refused rather
    than dropped, since the instruction would then run at points it does not
    have.

    The hull of two loops that run to two sizes, ``{ [j] : 0 <= j < n }``
    and ``{ [j] : 0 <= j < m }`` fused, has no upper bound where a size may
    be negative, and loopy can write no loop over it. ``sizes``, the
    program's sizes, are never negative (the contract refuses an argument
    that would make one so, :func:`loopty.contract.sizes_not_negative`), and
    the hull is taken where they are not: ``j < n + m``, the statements
    predicated on their own images within it. A hull that is unbounded all
    the same is refused, with the union.

    Returns the domain and the predicate of each instruction that needs one.
    """
    from loopy.symbolic import set_to_cond_expr

    union: isl.Set | None = None
    for image in images.values():
        union = image if union is None else union.union(image)
    assert union is not None
    union = union.coalesce()
    if union.n_basic_set() == 1:
        (shared,) = union.get_basic_sets()
    else:
        shared = union.polyhedral_hull()
        known = [
            name
            for name in sizes
            if name in union.get_var_names(isl.dim_type.param)
        ]
        if not shared.is_bounded() and known:
            context = isl.Set(
                f"[{', '.join(known)}] -> "
                f"{{ : {' and '.join(f'{name} >= 0' for name in known)} }}"
            )
            union = union.intersect_params(context.align_params(union.get_space()))
            shared = union.polyhedral_hull()
        if not shared.is_bounded():
            raise _Inexpressible(
                f"the new loops run over every point of the images, {union}, "
                "and no one loopy domain bounds them: their hull is unbounded"
            )
        shared = _common_strides(union, shared)
    wide = _as_set(shared)
    predicates: dict[str, Any] = {}
    for key, image in images.items():
        narrow = image.align_params(wide.get_space())
        if narrow.is_equal(wide.align_params(narrow.get_space())):
            continue
        extra = narrow.gist(wide.align_params(narrow.get_space()))
        try:
            predicates[key] = set_to_cond_expr(to_named(extra))
        except Exception as exc:  # noqa: BLE001 - loopy's words for it vary
            raise _Inexpressible(
                f"the image of the domain {before} for {key} is {image}, "
                f"narrower than the domain its loops share, {shared}, and the "
                f"difference cannot be written as a condition ({exc})"
            ) from exc
    return shared, predicates


def _with_bound_maps(
    entry: Any, mapped: set[str], pieces: Mapping[str, isl.Map]
) -> dict[str, isl.Map]:
    """``pieces``, with a map for every other instruction in the mapped loops.

    Such an instruction is no statement's: it computes the length of a
    ragged row, which bounds the fiber of the statements inside it, in the
    row's loop, once per row. It moves along the map of the statements whose
    loops it bounds, which is where the checker counts its read, as part of
    each statement over the loops up to the row, and it has to have one. An
    instruction that bounds nothing is refused, and so is one whose
    statements move by different maps.
    """
    out = dict(pieces)
    for insn in entry.instructions:
        if insn.id in out or not mapped & insn.within_inames:
            continue
        # a statement's sum held once in a private temporary, ``m_step_sum0``
        # (loopty.lower), is computed at the statement's instance and moves
        # with it
        owners = [key for key in pieces if insn.id.startswith(f"{key}_sum")]
        if owners:
            out[insn.id] = pieces[max(owners, key=len)]
            continue
        written = set(insn.assignee_var_names())
        bounded = [
            domain
            for domain in domains_of(entry)
            if written & set(domain.get_var_names(isl.dim_type.param))
        ]
        if not bounded:
            raise _Inexpressible(
                f"instruction {insn.id} runs in {', '.join(sorted(mapped))} "
                "and belongs to no statement, so it has no map of its own, "
                "and the statements in those loops move by different maps"
            )
        maps = [_governing(entry, domain, pieces) for domain in bounded]
        if not all(m.is_equal(maps[0]) for m in maps):
            # Two fibers of one row, whose statements move apart.
            raise _Inexpressible(
                f"instruction {insn.id} bounds loops whose statements move by "
                "different maps, and it runs once per row"
            )
        out[insn.id] = maps[0]
    return out


def _governing(entry: Any, domain: Any, pieces: Mapping[str, isl.Map]) -> isl.Map:
    """The map a domain nested in the mapped loops moves along.

    The one map of the instructions that run in it, as loops or as the loops
    of a reduction; a domain that holds instructions moving by different maps
    would have to be two domains, one per map, which is refused.
    """
    names = set(domain.get_var_names(isl.dim_type.set))
    users = [
        insn.id
        for insn in entry.instructions
        if names & (set(insn.within_inames) | set(insn.reduction_inames()))
    ]
    if not users:  # pragma: no cover - a domain holds a loop some instruction runs in
        return next(iter(pieces.values()))
    maps = [pieces[user] for user in users if user in pieces]
    if len(maps) != len(users) or not all(m.is_equal(maps[0]) for m in maps):
        raise _Inexpressible(
            f"the domain {domain} is nested in the mapped loops and holds "
            f"{', '.join(users)}, which move by different maps, and loopy "
            "gives the loops it defines one domain"
        )
    return maps[0]


def _picking(count: int, positions: Sequence[int]) -> isl.Map:
    """The map that keeps the dimensions at ``positions`` of a ``count``-tuple.

    Placeholder names, so that a loop variable spelled like an isl keyword
    never reaches the parser; isl matches the tuple by its length.
    """
    source = ", ".join(f"d{k}" for k in range(count))
    target = ", ".join(f"d{k}" for k in positions)
    return isl.Map(f"{{ [{source}] -> [{target}] }}")


def _alongside(mapping: isl.Map, count: int) -> isl.Map:
    """``mapping`` on the first dimensions, the identity on ``count`` more."""
    if not count:
        return mapping
    rest = ", ".join(f"r{k}" for k in range(count))
    return mapping.flat_product(isl.Map(f"{{ [{rest}] -> [{rest}] }}"))


def _one_basic_set(image: isl.Set, before: Any) -> isl.BasicSet:
    """``image`` as the basic set loopy wants a domain to be."""
    pieces = image.coalesce().get_basic_sets()
    if len(pieces) != 1:
        raise _Inexpressible(
            f"the image of the domain {before} is {image}, which is not one "
            "basic set, and loopy wants each domain to be one"
        )
    return pieces[0]


def _image(domain: Any, mapping: isl.Map) -> isl.BasicSet:
    """The domain that defines the mapped loops, moved along ``mapping``."""
    return _one_basic_set(_image_set(domain, mapping), domain)


def _image_set(domain: Any, mapping: isl.Map) -> isl.Set:
    """:func:`_image`, as the set isl computes, one basic set or not."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    names = list(domain.get_var_names(isl.dim_type.set))
    rest = [name for name in names if name not in inputs]
    positions = [names.index(name) for name in (*inputs, *rest)]
    image = (
        _as_set(domain)
        .apply(_picking(len(names), positions))
        .apply(_alongside(mapping, len(rest)))
    )
    for k, name in enumerate((*outputs, *rest)):
        image = image.set_dim_name(isl.dim_type.set, k, name)
    return image


def _image_of_params(domain: Any, mapping: isl.Map) -> isl.BasicSet:
    """A domain nested in the mapped loops, with the new loops as parameters.

    The mapped loops are moved from its parameters to the front of its own
    dimensions (a mapped loop it does not name is added, unconstrained), the
    map is applied to them, and the loops that replace them are moved back to
    the parameters, which is where loopy reads the nesting from.
    """
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    own = list(domain.get_var_names(isl.dim_type.set))
    moved = _as_set(domain)
    for name in inputs:
        if name not in moved.get_var_names(isl.dim_type.param):
            moved = moved.add_dims(isl.dim_type.param, 1)
            moved = moved.set_dim_name(
                isl.dim_type.param, moved.dim(isl.dim_type.param) - 1, name
            )
    for k, name in enumerate(inputs):
        position = moved.get_var_names(isl.dim_type.param).index(name)
        moved = moved.move_dims(isl.dim_type.set, k, isl.dim_type.param, position, 1)
    image = moved.apply(_alongside(mapping, len(own)))
    for name in outputs:
        last = image.dim(isl.dim_type.param)
        image = image.move_dims(isl.dim_type.param, last, isl.dim_type.set, 0, 1)
        image = image.set_dim_name(isl.dim_type.param, last, name)
    for k, name in enumerate(own):
        image = image.set_dim_name(isl.dim_type.set, k, name)
    return _one_basic_set(image, domain)


def _inverse(mapping: isl.Map, domain: Any) -> isl.PwMultiAff:
    """The old loops as functions of the new ones, on the loops that exist.

    Restricted to the domain first, because a map need only be one for one
    on the instances: ``(i, j) -> 10 i + j`` merges points, and is invertible
    wherever ``j`` stays below 10.
    """
    inputs = _dim_names(mapping, isl.dim_type.in_)
    names = list(domain.get_var_names(isl.dim_type.set))
    reached = _as_set(domain).apply(
        _picking(len(names), [names.index(name) for name in inputs])
    )
    return isl.PwMultiAff.from_map(mapping.intersect_domain(reached).reverse())


def _as_set(domain: Any) -> isl.Set:
    """A loopy domain, which is a basic set, as a set."""
    if isinstance(domain, isl.BasicSet):
        return isl.Set.from_basic_set(domain)
    return domain


# {{{ loops over a lattice


def _ranked(names: Sequence[str], order: Sequence[str]) -> list[str]:
    """``names`` outermost first: in ``order``, then the rest as they come."""
    rank = {name: k for k, name in enumerate(order)}
    return sorted(
        names, key=lambda name: (rank.get(name, len(order)), names.index(name))
    )


def _stride_of(domain: Any, name: str, inner: Sequence[str]) -> tuple[int, Any]:
    """The stride of ``name`` in ``domain`` given its outer loops, and its offset.

    The loops inside it are projected out first, so that the offset is an
    affine function of the parameters and the loops outside it only; isl's
    ``get_stride_info`` would otherwise express it in any of the others.
    """
    projected = _as_set(domain)
    for other in inner:
        dims = projected.get_var_names(isl.dim_type.set)
        if other in dims:
            projected = projected.project_out(
                isl.dim_type.set, dims.index(other), 1
            )
    info = projected.get_stride_info(
        projected.get_var_names(isl.dim_type.set).index(name)
    )
    return info.get_stride().to_python(), info.get_offset()


def _stepped(
    kernel: Any, order: Sequence[str], tags: Mapping[str, str]
) -> tuple[Any, dict[str, str]]:
    """``kernel`` with each loop over a lattice written as a count of steps.

    The image of a map that is not unimodular has holes: the diamond's is the
    points where ``a + b`` is even, which isl states as an existentially
    quantified constraint. loopy loops over such a domain's bounding box and
    tests the constraint with an ``if`` in the innermost loop, so that half
    the iterations of that loop do nothing (note 13 of
    ``docs/loopy-notes.md``). Here every loop is asked, outermost first,
    whether isl finds a stride for it given the loops outside it: ``b`` steps
    by 2 from ``-a``. Such a loop is replaced by a counter, ``b = 2*b_step -
    a``, in the domain (whose preimage has no holes left) and in every
    instruction, and the new loop runs over the counter. For fixed values of
    the loops outside it, the counter and the loop it replaces increase
    together and meet the same points, so the kernel runs the same instances
    in the same order: the change of variables is the one the order the
    checker approved already fixes, and isl confirms, for each loop, that the
    new domain maps back onto the old one exactly.

    Done last, on the kernel code is generated from, and not in the kernel
    later steps transform: a tile of ``b`` splits the loop the checker knows,
    not the counter. A loop is left as loopy has it when it carries a tag
    (a hardware axis is not a loop loopy steps through), is the loop of a
    reduction, is named by another domain as a parameter (a fiber nested in
    it), or has a stride whose offset involves a loop that does not run
    around every instruction in it.

    Returns the kernel, and for each loop replaced the expression it became,
    as text: ``{"b": "2*b_step - a"}``.
    """
    if kernel is None:
        return None, {}
    from loopy.match import parse_stack_match
    from loopy.symbolic import (
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
        aff_to_expr,
        get_dependencies,
    )
    from pymbolic.mapper.substitutor import make_subst_func

    entry = kernel.default_entrypoint
    within: dict[str, set[str]] = {}
    folded: set[str] = set()
    for insn in entry.instructions:
        for name in insn.within_inames:
            within.setdefault(name, set()).add(insn.id)
        folded |= set(insn.reduction_inames())
    domains = domains_of(entry)
    nested: set[str] = set()
    for domain in domains:
        nested |= set(domain.get_var_names(isl.dim_type.param))
    fresh = entry.get_var_name_generator()
    substitution: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    shown: dict[str, str] = {}
    for position, domain in enumerate(domains):
        params = set(domain.get_var_names(isl.dim_type.param))
        ranked = _ranked(list(domain.get_var_names(isl.dim_type.set)), order)
        for k, name in enumerate(ranked):
            if name in tags or name not in within or name in folded | nested:
                continue
            try:
                stride, offset = _stride_of(domain, name, ranked[k + 1 :])
            except isl.Error:  # pragma: no cover - isl finds no stride
                continue
            if stride <= 1:
                continue
            around = {
                renamed.get(outer, outer)
                for outer in ranked[:k]
                if within[name] <= within.get(outer, set())
            }
            value = aff_to_expr(to_named(offset))
            if not set(get_dependencies(value)) - params <= around:
                continue
            counter = fresh(f"{name}_step")
            value = stride * prim.Variable(counter) + value
            counted = _counted(domain, name, counter, value)
            if counted is None:
                continue
            domain = counted
            substitution[name] = value
            renamed[name] = counter
            shown[name] = _stepped_text(stride, counter, offset, order)
        domains[position] = domain
    if renamed:
        insns = [
            insn.copy(
                within_inames=frozenset(renamed.get(n, n) for n in insn.within_inames)
            )
            if insn.within_inames & set(renamed)
            else insn
            for insn in entry.instructions
        ]
        priority = frozenset(
            tuple(renamed.get(name, name) for name in nest)
            for nest in entry.loop_priority
        )
        entry = with_domains(
            entry, domains, instructions=insns, loop_priority=priority
        )
        context = SubstitutionRuleMappingContext(
            entry.substitutions, entry.get_var_name_generator()
        )
        mapper = RuleAwareSubstitutionMapper(
            context, make_subst_func(substitution), within=parse_stack_match(None)
        )
        entry = context.finish_kernel(
            mapper.map_kernel(entry, map_args=False, map_tvs=False)
        )
        kernel = kernel.with_kernel(entry)
    return _zero_base_unrolled(kernel), shown


def _zero_base_unrolled(kernel: Any) -> Any:
    """Zero-base unrolled/vectorized loops that have parametric affine lower bounds.

    When a loop tagged ``unr``/``ilp``/``vec`` has domain
    ``L(outer) <= j < L(outer) + W`` for constant ``W``, substitute
    ``j = L(outer) + j_unr`` (``0 <= j_unr < W``) so Loopy's unroller or
    vectorizer sees constant bounds ``[0, W)``.
    """
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff
    from loopy.kernel.data import UnrolledIlpTag, UnrollTag, VectorizeTag
    from loopy.match import parse_stack_match
    from loopy.symbolic import (
        IdentityMapper,
        RuleAwareSubstitutionMapper,
        SubstitutionRuleMappingContext,
    )
    from pymbolic.mapper.substitutor import make_subst_func

    entry = kernel.default_entrypoint
    unroll_types = (UnrollTag, UnrolledIlpTag, VectorizeTag)
    targets: list[tuple[str, Any, frozenset[Any]]] = []
    for name in sorted(entry.all_inames()):
        itags = entry.inames[name].tags if name in entry.inames else frozenset()
        if not any(isinstance(t, unroll_types) for t in itags):
            continue
        try:
            size = entry.get_iname_bounds(name, constants_only=True).size
            static_max_of_pw_aff(size, constants_only=True)
            continue
        except (isl.Error, StaticValueFindingError):
            pass
        found = _constant_width_offset(entry, name)
        if found is None:
            continue
        lo_expr, _width = found
        targets.append((name, lo_expr, itags))

    if not targets:
        return kernel

    fresh = entry.get_var_name_generator()
    domains = list(domains_of(entry))
    substitution: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    new_tags: dict[str, frozenset[Any]] = {}
    for name, lo_expr, itags in targets:
        off = fresh(f"{name}_unr")
        val = lo_expr + prim.Variable(off)
        updated_doms = list(domains)
        applied = False
        for pos, dom in enumerate(domains):
            if _as_set(dom).find_dim_by_name(isl.dim_type.set, name) >= 0:
                counted = _counted(dom, name, off, val)
                if counted is None:
                    applied = False
                    break
                updated_doms[pos] = counted
                applied = True
        if not applied:
            continue
        domains = updated_doms
        substitution[name] = val
        renamed[name] = off
        new_tags[off] = itags

    if not renamed:
        return kernel

    class _RenameRedInames(IdentityMapper):
        def map_reduction(self, expr: Any) -> Any:
            new_inames = tuple(renamed.get(n, n) for n in expr.inames)
            return type(expr)(
                expr.operation,
                new_inames,
                self.rec(expr.expr),
                allow_simultaneous=expr.allow_simultaneous,
            )

    renamer = _RenameRedInames()
    insns = []
    for insn in entry.instructions:
        if insn.within_inames & set(renamed):
            insn = insn.copy(
                within_inames=frozenset(renamed.get(n, n) for n in insn.within_inames)
            )
        if insn.reduction_inames() & set(renamed):
            insn = insn.with_transformed_expressions(renamer)
        insns.append(insn)

    priority = frozenset(
        tuple(renamed.get(name, name) for name in nest)
        for nest in entry.loop_priority
    )
    entry = with_domains(
        entry, domains, instructions=insns, loop_priority=priority
    )
    context = SubstitutionRuleMappingContext(
        entry.substitutions, entry.get_var_name_generator()
    )
    mapper = RuleAwareSubstitutionMapper(
        context, make_subst_func(substitution), within=parse_stack_match(None)
    )
    entry = context.finish_kernel(
        mapper.map_kernel(entry, map_args=False, map_tvs=False)
    )
    out = kernel.with_kernel(entry)
    for off, itags in new_tags.items():
        for tag in itags:
            out = lp.tag_inames(out, {off: tag})
    return out


def _prepare_opencl_local(kernel: Any) -> Any:
    """Normalize local-tagged domains and replicate private-only instructions.

    On OpenCL kernels with ``LocalInameTag`` axes:
    1. Detach any local-tagged inner iname whose domain sits under a sequential
       ancestor into its own root bounding-box domain ``0 <= loc < width``,
       moving any remaining data- or outer-loop-dependent constraints (such as
       causal/window masks) onto predicates of instructions running in ``loc``.
       This prevents ``CannotBranchDomainTree`` when multiple sibling stages
       inside a sequential loop share a local axis.
    2. When every non-private instruction already covers every local axis and
       each local axis has a positive constant extent, replicate any
       private-temporary-only instruction missing a local axis onto a fresh
       root domain for that axis so every work item maintains its own private
       copy without data races.
    """
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff
    from loopy.kernel.data import GroupInameTag, LocalInameTag
    from loopy.symbolic import constraint_to_cond_expr, get_dependencies

    from loopty.named import as_isl, as_isl_set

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
            lo_aff = as_isl(
                static_min_of_pw_aff(bnds.lower_bound_pw_aff, constants_only=True)
            )
            lo_val = lo_aff.get_constant_val()
            if not lo_val.is_int():
                return None
            lo = int(lo_val.to_python())
            try:
                width = entry.get_constant_iname_length(iname)
            except StaticValueFindingError:
                hi_aff = as_isl(
                    static_max_of_pw_aff(bnds.size, constants_only=True)
                )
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
    # multiple inames share that local axis, or partial-tile local inames above
    # a sequential loop in a kernel with __local memory so every work-item
    # reaches barriers uniformly.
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
                [*updated_domains, *new_root_domains],
                instructions=insns,
            )
            kernel = kernel.with_kernel(entry)

    # Pass 1.5: widen sequential loop domains whose bounds depend on a local
    # work-item axis (e.g. sliding_window / causal j_outer depending on i_inner)
    # to the work-group union range and move per-row bounds onto instruction
    # predicates so local barriers inside the sequential loop are uniform.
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
        # tile loop `i_inner_inner` of extent R_r) that loop_priority orders
        # inside a sequential outer loop (`j_outer`) whose domain mentions them
        # (such as banded sliding-window / causal masks).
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
                        dom.find_dim_by_name(isl.dim_type.param, p),
                        1,
                    )
                ]
                if not seq_inames or not dep_param_locs:
                    widened_domains.append(dom)
                    continue
                try:
                    # Move dependent local params to set dims, intersect with
                    # work-group box bounds, then project them out. Avoid
                    # intersect_params(assumptions) before simple_hull() so
                    # divisibility assumptions (e.g. n % B == 0) do not inject
                    # existential divs into the widened domain.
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
                            ebset.find_dim_by_name(isl.dim_type.set, loc)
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
    from loopty.lower import _detach_branching_domains

    entry = kernel.default_entrypoint
    raw_doms = [as_isl_set(d) for d in entry.domains]
    detached = _detach_branching_domains(raw_doms, entry.instructions)
    if detached is not raw_doms:
        bdoms = [
            d.get_basic_sets()[0] if d.n_basic_set() == 1 else d.simple_hull()
            for d in detached
        ]
        kernel = kernel.with_kernel(with_domains(entry, bdoms))

    return _collapse_private_hw_axes(_shrink_private_local_axes(kernel))


def _collapse_private_hw_axes(kernel: Any) -> Any:
    """Collapse OpenCL ``__private`` temporary axes indexed solely by hw axes.

    Each OpenCL work-item has its own private address space, and every iname
    tagged with ``LocalInameTag`` or ``GroupInameTag`` is constant within one
    work-item. If every access to a ``PRIVATE`` temporary uses the same
    work-item-constant expression along an axis (no sequential/reduction loop
    variables), that axis only ever touches one cell per work-item and can be
    collapsed to extent ``1`` (index ``0``) to keep accumulators in registers.
    """
    from loopy.kernel.data import GroupInameTag, LocalInameTag, ValueArg
    from loopy.symbolic import SubstitutionMapper, get_dependencies
    from pymbolic.mapper.substitutor import make_subst_func

    entry = kernel.default_entrypoint
    hw_inames: set[str] = set()
    for iname in entry.all_inames():
        if entry.iname_tags_of_type(
            iname, (LocalInameTag, GroupInameTag)
        ):
            hw_inames.add(iname)
    if not hw_inames:
        return kernel

    param_names = {
        arg.name for arg in entry.args if isinstance(arg, ValueArg)
    }
    allowed_vars = hw_inames | param_names

    candidates = {
        tname: tv
        for tname, tv in entry.temporary_variables.items()
        if tv.address_space == lp.AddressSpace.PRIVATE
        and tv.initializer is None
        and tv.base_storage is None
        and isinstance(tv.shape, tuple)
        and len(tv.shape) >= 1
        and any(ext != 1 for ext in tv.shape)
    }
    if not candidates:
        return kernel

    accesses: dict[str, list[tuple[Any, ...]]] = {name: [] for name in candidates}

    def _collect(node: Any) -> None:
        if isinstance(node, prim.Subscript):
            if (
                isinstance(node.aggregate, prim.Variable)
                and node.aggregate.name in accesses
            ):
                accesses[node.aggregate.name].append(node.index_tuple)
            for ix in node.index_tuple:
                _collect(ix)
            return
        if isinstance(node, lp.Reduction):
            _collect(node.expr)
            return
        if isinstance(node, prim.ExpressionNode):
            for f in dataclasses.fields(node):
                _collect(getattr(node, f.name))
        elif isinstance(node, tuple | list):
            for item in node:
                _collect(item)

    for insn in entry.instructions:
        if isinstance(insn, lp.Assignment):
            _collect(insn.assignee)
            _collect(insn.expression)
        for pred in insn.predicates:
            _collect(pred)

    collapse_map: dict[str, set[int]] = {}
    for tname, tv in candidates.items():
        subs = accesses[tname]
        ndim = len(tv.shape)
        if not subs or any(len(ix_t) != ndim for ix_t in subs):
            continue
        collapsible: set[int] = set()
        for ax_i in range(ndim):
            if tv.shape[ax_i] == 1:
                continue
            first_ix = subs[0][ax_i]
            if not all(ix_t[ax_i] == first_ix for ix_t in subs[1:]):
                continue
            deps = get_dependencies(first_ix)
            if deps and deps <= allowed_vars and (deps & hw_inames):
                collapsible.add(ax_i)
        if collapsible:
            collapse_map[tname] = collapsible

    if not collapse_map:
        return kernel

    class _RewritePrivateSub(SubstitutionMapper):
        def map_subscript(self, expr: Any) -> Any:
            if (
                isinstance(expr.aggregate, prim.Variable)
                and expr.aggregate.name in collapse_map
            ):
                axes_to_drop = collapse_map[expr.aggregate.name]
                new_ix = tuple(
                    0 if i in axes_to_drop else self.rec(ix)
                    for i, ix in enumerate(expr.index_tuple)
                )
                return prim.Subscript(
                    expr.aggregate,
                    new_ix[0] if len(new_ix) == 1 else new_ix,
                )
            return super().map_subscript(expr)

    rewriter = _RewritePrivateSub(make_subst_func({}))
    new_temps = dict(entry.temporary_variables)
    for tname, axes_to_drop in collapse_map.items():
        tv = new_temps[tname]
        new_shape = tuple(
            1 if i in axes_to_drop else ext for i, ext in enumerate(tv.shape)
        )
        new_temps[tname] = tv.copy(shape=new_shape, dim_tags=None)

    new_insns = []
    for insn in entry.instructions:
        if isinstance(insn, lp.Assignment):
            new_insns.append(
                insn.copy(
                    assignee=rewriter(insn.assignee),
                    expression=rewriter(insn.expression),
                    predicates=frozenset(rewriter(p) for p in insn.predicates),
                )
            )
        else:
            new_insns.append(insn)

    new_entry = entry.copy(
        temporary_variables=new_temps,
        instructions=new_insns,
    )
    return kernel.with_kernel(new_entry)


def _linear_terms(expr: Any) -> tuple[dict[str, int], int] | None:
    """Decompose an integer linear expression into ``({var: coeff}, const)``."""
    if isinstance(expr, int | np.integer) and not isinstance(expr, bool):
        return {}, int(expr)
    if isinstance(expr, prim.Variable):
        return {expr.name: 1}, 0
    if isinstance(expr, prim.Sum):
        terms: dict[str, int] = {}
        const = 0
        for child in expr.children:
            sub = _linear_terms(child)
            if sub is None:
                return None
            c_terms, c_const = sub
            const += c_const
            for k, v in c_terms.items():
                nv = terms.get(k, 0) + v
                if nv:
                    terms[k] = nv
                else:
                    terms.pop(k, None)
        return terms, const
    if isinstance(expr, prim.Product):
        scale = 1
        lin_child = None
        for child in expr.children:
            if isinstance(child, int | np.integer) and not isinstance(child, bool):
                scale *= int(child)
            elif lin_child is None:
                lin_child = child
            else:
                return None
        if lin_child is None:
            return {}, scale
        sub = _linear_terms(lin_child)
        if sub is None:
            return None
        c_terms, c_const = sub
        return (
            {k: v * scale for k, v in c_terms.items() if v * scale},
            c_const * scale,
        )
    return None


def _shrink_private_local_axes(kernel: Any) -> Any:
    """Project local work-item axes out of per-thread ``PRIVATE`` temporary arrays.

    Because each work item owns an independent private copy of any
    ``AddressSpace.PRIVATE`` temporary, indexing an axis by a local axis
    ``loc`` (e.g. ``O_window[R_r * lid(1) + r, wg_x * c + lid(0)]``) wastes
    ``wg_size`` times more registers than the ``(R_r, R_d)`` slice that each
    work item actually touches. When every access to a private temporary agrees
    on a bijective per-thread projection along an axis, shrink that axis and
    eliminate the dead register footprint.
    """
    if kernel is None:
        return None
    from loopy.diagnostic import StaticValueFindingError
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff
    from loopy.kernel.data import LocalInameTag
    from loopy.symbolic import IdentityMapper, WalkMapper

    from loopty.named import as_isl

    entry = kernel.default_entrypoint
    local_axes: dict[str, int] = {}
    for iname in entry.all_inames():
        ltags = entry.iname_tags_of_type(iname, LocalInameTag)
        if ltags:
            local_axes[iname] = next(iter(ltags)).axis
    if not local_axes:
        return kernel

    bounds_cache: dict[str, tuple[int, int] | None] = {}

    def _const_bounds(iname: str) -> tuple[int, int] | None:
        if iname in bounds_cache:
            return bounds_cache[iname]
        try:
            bnds = entry.get_iname_bounds(iname)
            lo_aff = as_isl(
                static_min_of_pw_aff(bnds.lower_bound_pw_aff, constants_only=True)
            )
            lo_val = lo_aff.get_constant_val()
            if not lo_val.is_int():
                bounds_cache[iname] = None
                return None
            lo = int(lo_val.to_python())
            try:
                width = entry.get_constant_iname_length(iname)
            except StaticValueFindingError:
                hi_aff = as_isl(
                    static_max_of_pw_aff(bnds.size, constants_only=True)
                )
                hi_val = hi_aff.get_constant_val()
                if not hi_val.is_int():
                    bounds_cache[iname] = None
                    return None
                width = int(hi_val.to_python())
            res = (lo, width) if (isinstance(width, int) and width >= 1) else None
        except Exception:
            res = None
        bounds_cache[iname] = res
        return res

    wg_size: dict[int, int] = {}
    for iname, ax in local_axes.items():
        bnds = _const_bounds(iname)
        if bnds is None or bnds[0] != 0:
            return kernel
        wg_size[ax] = max(wg_size.get(ax, 0), bnds[1])

    def _project_index(expr: Any) -> tuple[tuple[Any, ...], Any, int] | None:
        """Return ``(signature, projected_index, new_extent)`` if local-sliced."""
        if (
            isinstance(expr, prim.Remainder)
            and isinstance(expr.denominator, int | np.integer)
            and not isinstance(expr.denominator, bool)
            and int(expr.denominator) > 0
        ):
            mod = int(expr.denominator)
            lin = _linear_terms(expr.numerator)
            if lin is None:
                return None
            raw_terms, const = lin
            if const % mod != 0:
                return None
            terms = {k: v % mod for k, v in raw_terms.items() if v % mod != 0}
            # Verify 0 <= sum(coeff * var) < mod so the modulo is exact.
            max_sum = 0
            for var_name, coeff in terms.items():
                vb = _const_bounds(var_name)
                if vb is None or vb[0] < 0 or coeff < 0:
                    return None
                max_sum += coeff * (vb[0] + vb[1] - 1)
            if max_sum >= mod:
                return None
        else:
            lin = _linear_terms(expr)
            if lin is None:
                return None
            terms, const = lin
            if const != 0:
                return None

        loc_vars = [v for v in terms if v in local_axes]
        if len(loc_vars) != 1:
            return None
        loc = loc_vars[0]
        loc_ax = local_axes[loc]
        c_loc = terms[loc]
        loc_len = wg_size[loc_ax]
        others = {v: k for v, k in terms.items() if v != loc}
        if not others:
            if c_loc == 1:
                return ("single", loc_ax, 1), 0, 1
            return None
        if len(others) != 1:
            return None
        ((other_v, c_other),) = others.items()
        ob = _const_bounds(other_v)
        if ob is None or ob[0] != 0:
            return None
        r_ext = ob[1]
        if c_other == 1 and c_loc == r_ext:
            return ("block", loc_ax, r_ext), prim.Variable(other_v), r_ext
        if c_loc == 1 and c_other >= loc_len:
            return ("cyclic", loc_ax, r_ext, c_other), prim.Variable(other_v), r_ext
        return None

    priv_candidates = {
        name: tv
        for name, tv in entry.temporary_variables.items()
        if tv.address_space == lp.AddressSpace.PRIVATE
        and not tv.base_storage
        and isinstance(tv.shape, tuple)
        and len(tv.shape) >= 1
        and all(isinstance(s, int) and s > 1 for s in tv.shape)
        or (
            tv.address_space == lp.AddressSpace.PRIVATE
            and not tv.base_storage
            and isinstance(tv.shape, tuple)
            and len(tv.shape) >= 1
            and all(isinstance(s, int) for s in tv.shape)
            and any(s > 1 for s in tv.shape)
        )
    }
    if not priv_candidates:
        return kernel

    accesses: dict[str, list[tuple[Any, ...]]] = {n: [] for n in priv_candidates}

    class _CollectSubs(WalkMapper):
        def map_subscript(self, expr: Any) -> None:
            if isinstance(expr.aggregate, prim.Variable):
                name = expr.aggregate.name
                if name in accesses:
                    idx_t = (
                        expr.index
                        if isinstance(expr.index, tuple)
                        else (expr.index,)
                    )
                    accesses[name].append(idx_t)
            super().map_subscript(expr)

    collector = _CollectSubs()
    for insn in entry.instructions:
        if isinstance(insn, lp.Assignment):
            collector(insn.assignee)
            collector(insn.expression)
        for pred in insn.predicates:
            collector(pred)

    shrink_plan: dict[str, dict[int, int]] = {}
    for name, tv in priv_candidates.items():
        acc_list = accesses[name]
        if not acc_list:
            continue
        ndim = len(tv.shape)
        if any(len(idx_t) != ndim for idx_t in acc_list):
            continue
        axis_new_ext: dict[int, int] = {}
        for ax_i in range(ndim):
            if tv.shape[ax_i] <= 1:
                continue
            sigs: set[tuple[Any, ...]] = set()
            new_ext: int | None = None
            ok_ax = True
            for idx_t in acc_list:
                proj = _project_index(idx_t[ax_i])
                if proj is None:
                    ok_ax = False
                    break
                sig, _new_idx, ext = proj
                sigs.add(sig)
                new_ext = ext
            if (
                ok_ax
                and len(sigs) == 1
                and new_ext is not None
                and new_ext < tv.shape[ax_i]
            ):
                axis_new_ext[ax_i] = new_ext
        if axis_new_ext:
            shrink_plan[name] = axis_new_ext

    if not shrink_plan:
        return kernel

    class _RewriteSubs(IdentityMapper):
        def map_subscript(self, expr: Any) -> Any:
            agg = self.rec(expr.aggregate)
            if isinstance(expr.aggregate, prim.Variable):
                name = expr.aggregate.name
                ax_map = shrink_plan.get(name)
                if ax_map is not None:
                    is_tup = isinstance(expr.index, tuple)
                    idx_list = list(expr.index if is_tup else (expr.index,))
                    for ax_i in ax_map:
                        proj = _project_index(idx_list[ax_i])
                        assert proj is not None
                        idx_list[ax_i] = proj[1]
                    new_idx = tuple(self.rec(x) for x in idx_list)
                    return prim.Subscript(agg, new_idx if is_tup else new_idx[0])
            return prim.Subscript(agg, self.rec(expr.index))

    rewriter = _RewriteSubs()
    new_insns = [
        insn.with_transformed_expressions(rewriter) for insn in entry.instructions
    ]
    new_tvs = dict(entry.temporary_variables)
    for name, ax_map in shrink_plan.items():
        tv = new_tvs[name]
        new_shape = tuple(
            ax_map.get(ax_i, ext) for ax_i, ext in enumerate(tv.shape)
        )
        new_tvs[name] = tv.copy(shape=new_shape, dim_tags=None)
    new_entry = entry.copy(instructions=new_insns, temporary_variables=new_tvs)
    return kernel.with_kernel(new_entry)


def _counted(domain: Any, name: str, counter: str, value: Any) -> Any:
    """``domain`` over ``counter`` in place of ``name``, where ``name = value``.

    The preimage of the domain under the change of variables, which isl
    confirms maps back onto the domain exactly. ``None`` when it does not, or
    is not one basic set.
    """
    from loopty.named import aff_from_expr

    before = _as_set(domain)
    names = list(before.get_var_names(isl.dim_type.set))
    space = before.get_space().set_dim_name(
        isl.dim_type.set, names.index(name), counter
    )
    try:
        listed = isl.AffList.alloc(space.get_ctx(), len(names))
        for other in names:
            listed = listed.add(
                aff_from_expr(space, value if other == name else prim.Variable(other))
            )
        function = isl.MultiAff.from_aff_list(
            space.map_from_domain_and_range(before.get_space()), listed
        )
        after = before.preimage_multi_aff(function).coalesce()
        if not after.apply(isl.Map.from_multi_aff(function)).is_equal(before):
            return None  # pragma: no cover - isl's stride holds by construction
    except isl.Error:  # pragma: no cover - defensive against isl declining
        return None
    if after.n_basic_set() != 1:  # pragma: no cover - a preimage of a basic set
        return None
    (out,) = after.get_basic_sets()
    if out.dim(isl.dim_type.div):
        # Reindexing a tiled lattice can leave redundant existential integer
        # variables. Loopy's scheduler explores them even though they exclude
        # no integer points. Compare full sets at every parameter value before
        # giving it the simpler domain.
        simpler = out.remove_divs()
        if out.is_equal(simpler):
            return simpler
    return out


def _stepped_text(
    stride: int, counter: str, offset: Any, order: Sequence[str] = ()
) -> str:
    """``2*b_step - a``: a loop as its counter, the way a reader writes it.

    The loops in the offset come outermost first, in ``order``, and the
    sizes after them: loopy main keeps a domain's loops in an order of
    namedisl's, sorted by name after a split, and the text does not follow
    it.
    """
    from loopy.symbolic import aff_to_expr

    if offset.dim(isl.dim_type.div) or offset.get_denominator_val().to_python() != 1:
        return f"{stride}*{counter} + {aff_to_expr(to_named(offset))}"
    terms = [(stride, counter)]
    for kind in (isl.dim_type.in_, isl.dim_type.param):
        found = []
        for k in range(offset.dim(kind)):
            coefficient = offset.get_coefficient_val(kind, k).to_python()
            if coefficient:
                found.append((coefficient, offset.get_dim_name(kind, k)))
        if kind == isl.dim_type.in_:
            ranked = _ranked([name for _, name in found], order)
            found.sort(key=lambda term: ranked.index(term[1]))
        terms.extend(found)
    out = ""
    for coefficient, name in terms:
        magnitude = "" if abs(coefficient) == 1 else f"{abs(coefficient)}*"
        if not out:
            out = f"{'-' if coefficient < 0 else ''}{magnitude}{name}"
        else:
            out += f" {'-' if coefficient < 0 else '+'} {magnitude}{name}"
    constant = offset.get_constant_val().to_python()
    if constant:
        out += f" {'-' if constant < 0 else '+'} {abs(constant)}"
    return out


# }}}
