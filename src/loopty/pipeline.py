"""Asynchronous pipelines: race freedom under a happens-before order.

A pipelined loop keeps ``S`` tiles of its staged arrays in flight. A producer
starts the copy of tile ``k`` into a shared-memory slot while the consumers
compute on tiles before it, and two barriers per slot hand each slot back and
forth: the *full* barrier, whose phase the copy's bytes complete and on which
the consumers wait, and the *empty* barrier, on which every consumer
releases the slot and the producer waits before it copies into it again. This
is the TMA pipeline of CuTe (``PipelineTmaAsync``), and the protocol this
module checks is the one its calls run: ``producer_acquire``, the copy,
``consumer_wait``, the reads, ``consumer_release``.

The window check (:mod:`loopty.window`) asks whether a read sees its slot
overwritten under one total order, the order a schedule runs. Here there is no
such order: the producer and the consumers run at once, and what orders an
access of one against an access of another is a chain of barrier hand-offs.
So the question becomes race freedom over a partial order, *happens-before*:
program order within each role, and one edge per hand-off,

- from the landing of the copy of tile ``k`` to each consumer's wait for
  ``k``;
- from each consumer's release of ``k`` to the producer's acquire of
  ``k + S``, the next tile its slot holds.

Every instance is a point of an isl set over the pipelined loop's counter
and every edge a quasi-affine map, so happens-before is computed exactly by
composing them, with no transitive closure: for one producer and consumer
warpgroups that each run in program order, every ordering is witnessed by a
path of at most two hand-offs (a consumer reaches the producer through its
first release after it; the producer reaches a consumer through the first
landing that consumer waits for after it). The check composes until one more
hand-off adds nothing, which it decides as an isl equality, and stops at
four; the relation it uses is contained in the true order, so a pair it
calls ordered is ordered.

On that order, for each slot of each staged array, isl decides:

1. every read waits for the copy that filled it;
2. no tile is overwritten before every consumer warpgroup has read it;
3. each copy into a slot starts after the previous copy into it landed;
4. no two accesses to a slot race (the general form of the three above);
5. every read sees the tile its wait named: the window question of
   :func:`loopty.window.clobbers`, asked with happens-before as its order.

Beside them, the arithmetic the hand-offs rest on: each barrier call names
its tile's stage and each wait its tile's round (decided for the stage and
phase expressions a protocol gives, and assumed by construction for the
canonical ones it leaves out), each fill expects the bytes its copies bring,
each round of releases brings the arrivals the empty barrier counts, every
warpgroup waits for and releases every tile once, and no warpgroup waits for
a tile before releasing the slot that tile needs. A failed one withdraws the
edges it licensed, and the race it allows is the refusal's witness: two
instances, named in the loop's own variable.

Each row is decided for every trip count at once: isl decides that the set of
bad instances is empty as a set over the trip count ``N``, and a refusal's
witness is its least point with ``N`` taken first, so the smallest case is
found however late a defect first shows.

That a one-bit wait names the right phase at all is not a question about one
schedule but about every interleaving: on each slot, the producer is never
more than one round ahead of the slowest consumer warpgroup. It is proved
once, by induction over steps, in :mod:`loopty.proofs.pipeline_protocol`, the
theorem a pipelined schedule cites. Liveness, that no wait blocks forever, is
not claimed.

A protocol is written as two short programs, what the producer and what each
consumer warpgroup does in one iteration of the pipelined loop, with the
steps after the loop; :func:`mainloop` and :func:`attention` write the two
patterns loopty lowers to, and the seeded bugs of the tests are one-line
edits of them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id
from pymbolic.mapper.substitutor import substitute

from loopty import idx, window

__all__ = [
    "Buffer",
    "PipelineError",
    "PipelineReport",
    "Protocol",
    "Step",
    "acquire",
    "attention",
    "buffer",
    "check",
    "copy",
    "mainloop",
    "proved_by_lean",
    "read",
    "release",
    "require",
    "retire",
    "wait",
]

# {{{ the description

ACQUIRE, COPY, LAND, WAIT, READ, RETIRE, RELEASE = range(7)
_ACTIONS = {
    "acquire": ACQUIRE,
    "copy": COPY,
    "wait": WAIT,
    "read": READ,
    "retire": RETIRE,
    "release": RELEASE,
}
#: The actions that act on one array of a buffer; the others act on the buffer.
_PER_ARRAY = (COPY, READ)
#: The actions that name a barrier stage, and those that also name a phase bit.
_STAGED = (ACQUIRE, COPY, WAIT, RELEASE)
_PHASED = (ACQUIRE, WAIT)


@dataclass(frozen=True)
class Step:
    """One statement of a role's program, acting on one tile of a buffer.

    ``action`` is what CuTe's call does: ``"acquire"`` (``producer_acquire``,
    with the expected bytes), ``"copy"`` (the TMA copy of one array),
    ``"wait"`` (``consumer_wait``), ``"read"`` (the reads of one array, a
    ``wgmma`` or loads), ``"retire"`` (the ``wgmma.wait_group`` that retires
    those reads) and ``"release"`` (``consumer_release``). ``array`` names
    the array, or for the barrier calls any array of the buffer. In the
    iteration ``k`` of the loop the step acts on tile ``k - behind``.

    ``stage`` and ``phase`` are what the emitted code computes for the
    barrier, as functions of the loop's variable (``lambda p: (p // 4) %
    2``), and isl decides them against the tile's stage and round. Left out,
    they are the canonical ones, those of CuTe's ``PipelineState``, and the
    row that would compare them is assumed by construction: no emitted code
    is compared until it is given. ``skip`` is an isl condition on the tile,
    in the loop's own names (``"p = n - 1"``), where the step is not run.
    ``where`` is the statement's ``file:line`` for messages.
    """

    action: str
    array: str
    behind: int = 0
    stage: Callable[[Any], Any] | None = None
    phase: Callable[[Any], Any] | None = None
    skip: str = ""
    where: str = ""

    def __post_init__(self) -> None:
        if self.action not in _ACTIONS:
            raise ValueError(
                f"a pipeline step is one of {', '.join(_ACTIONS)}, not {self.action!r}"
            )
        if self.behind < 0:
            raise ValueError(
                f"{self.action} of {self.array} acts {self.behind} tiles behind its "
                "iteration; a step acts on its own tile or one before it"
            )

    @property
    def kind(self) -> int:
        return _ACTIONS[self.action]


def acquire(
    array: str, *, stage: Any = None, phase: Any = None, where: str = ""
) -> Step:
    """``producer_acquire``: wait for the slot to be empty, then expect its bytes."""
    return Step("acquire", array, 0, stage, phase, "", where)


def copy(array: str, *, stage: Any = None, where: str = "") -> Step:
    """The TMA copy of one tile of ``array`` into its slot."""
    return Step("copy", array, 0, stage, None, "", where)


def wait(
    array: str,
    *,
    behind: int = 0,
    stage: Any = None,
    phase: Any = None,
    skip: str = "",
    where: str = "",
) -> Step:
    """``consumer_wait``: wait for the copy of the tile to land."""
    return Step("wait", array, behind, stage, phase, skip, where)


def read(array: str, *, behind: int = 0, skip: str = "", where: str = "") -> Step:
    """The reads of one tile of ``array`` from its slot."""
    return Step("read", array, behind, None, None, skip, where)


def retire(array: str, *, behind: int = 0, where: str = "") -> Step:
    """``wgmma.wait_group``: the reads of the tile have completed."""
    return Step("retire", array, behind, None, None, "", where)


def release(
    array: str,
    *,
    behind: int = 0,
    stage: Any = None,
    skip: str = "",
    where: str = "",
) -> Step:
    """``consumer_release``: arrive on the slot's empty barrier."""
    return Step("release", array, behind, stage, None, skip, where)


@dataclass(frozen=True)
class Buffer:
    """Staged arrays that share one pair of barriers per stage.

    ``tile_bytes`` is each array's tile in bytes, ``stages`` the barrier
    stages (CuTe's ``Stages``), ``slots`` the shared-memory slots each array
    has (the stages, unless said otherwise), ``expect`` the bytes the
    acquire expects (their sum, unless said otherwise) and ``count`` the
    arrivals the empty barrier counts, in threads (every consumer
    warpgroup's threads, unless said otherwise).
    """

    arrays: tuple[str, ...]
    tile_bytes: tuple[int, ...]
    stages: int
    slots: int | None = None
    expect: int | None = None
    count: int | None = None

    @property
    def name(self) -> str:
        """``a and b``: the buffer as a sentence names it."""
        return _joined(self.arrays, "and")

    @property
    def either(self) -> str:
        """``a or b``: one tile of the buffer, as a sentence names it."""
        return _joined(self.arrays, "or")

    @property
    def nslots(self) -> int:
        return self.stages if self.slots is None else self.slots

    @property
    def brought(self) -> int:
        return sum(self.tile_bytes)


def buffer(
    *arrays: str,
    bytes: int | Mapping[str, int],
    stages: int,  # noqa: A002 - the word
    slots: int | None = None,
    expect: int | None = None,
    count: int | None = None,
) -> Buffer:
    """A :class:`Buffer`; ``bytes`` is one tile's bytes, the same for each array or
    per array."""
    if not arrays:
        raise ValueError("a buffer stages at least one array")
    sizes = (
        tuple(bytes[a] for a in arrays)
        if isinstance(bytes, Mapping)
        else (bytes,) * len(arrays)
    )
    if stages < 1:
        raise ValueError(f"a pipeline has at least one stage, not {stages}")
    return Buffer(tuple(arrays), sizes, stages, slots, expect, count)


@dataclass(frozen=True)
class Protocol:
    """A pipelined loop as its barriers see it: who does what, per iteration.

    ``loop`` is the pipelined loop's variable and ``count`` its trip count,
    as the user's code names them. ``producer`` and ``consumer`` are what the
    producer warp and each consumer warpgroup do in one iteration, in order,
    and the ``*_tail`` steps run after the loop for the tiles a step
    ``behind`` left. ``warpgroups`` consumer warpgroups of ``threads``
    threads run ``consumer``; ``override`` gives one of them a program of
    its own, as ``{1: (body, tail)}``.
    """

    loop: str
    count: str
    buffers: tuple[Buffer, ...]
    producer: tuple[Step, ...]
    consumer: tuple[Step, ...]
    consumer_tail: tuple[Step, ...] = ()
    producer_tail: tuple[Step, ...] = ()
    warpgroups: int = 2
    threads: int = 128
    override: Mapping[int, tuple[tuple[Step, ...], tuple[Step, ...]]] = field(
        default_factory=dict
    )

    def program(self, warpgroup: int) -> tuple[tuple[Step, ...], tuple[Step, ...]]:
        """The body and tail warpgroup ``warpgroup`` runs."""
        if warpgroup in self.override:
            body, tail = self.override[warpgroup]
            return tuple(body), tuple(tail)
        return self.consumer, self.consumer_tail


def mainloop(
    loop: str = "p",
    count: str = "n",
    arrays: Mapping[str, int] | None = None,
    *,
    stages: int = 4,
    warpgroups: int = 2,
    threads: int = 128,
    in_flight: int = 1,
    where: Mapping[str, str] | None = None,
) -> Protocol:
    """The protocol of a warp-specialized GEMM mainloop, as CUTLASS's sm90 one runs it.

    The producer acquires a stage and copies one tile of each array into it.
    Each consumer warpgroup waits for the stage, issues the MMA that reads
    every array, retires the MMA ``in_flight`` iterations later
    (``warpgroup_wait<in_flight>``) and then releases that stage; after the
    loop, ``warpgroup_wait<0>`` retires the rest and releases them.
    """
    arrays = dict(arrays or {"a": 16384, "b": 16384})
    names = tuple(arrays)
    first = names[0]
    at = dict(where or {})
    producer = (
        acquire(first, where=at.get("acquire", "")),
        *(copy(a, where=at.get(f"copy {a}", at.get("copy", ""))) for a in names),
    )
    consumer = (
        wait(first, where=at.get("wait", "")),
        *(read(a, where=at.get(f"read {a}", at.get("read", ""))) for a in names),
        retire(first, behind=in_flight, where=at.get("retire", "")),
        release(first, behind=in_flight, where=at.get("release", "")),
    )
    tail: tuple[Step, ...] = ()
    if in_flight:
        tail = (
            retire(first, where=at.get("tail retire", "")),
            release(first, where=at.get("tail release", "")),
        )
    return Protocol(
        loop,
        count,
        (buffer(*names, bytes=arrays, stages=stages),),
        producer,
        consumer,
        tail,
        warpgroups=warpgroups,
        threads=threads,
    )


def attention(
    loop: str = "j",
    count: str = "n",
    *,
    k_bytes: int = 16384,
    v_bytes: int = 16384,
    stages: int = 2,
    warpgroups: int = 2,
    threads: int = 128,
    where: Mapping[str, str] | None = None,
) -> Protocol:
    """The K and V pipelines of an attention forward pass, in FlashAttention-3's order.

    The producer copies the K tile of key block ``j`` and then its V tile,
    each into its own buffer. Each consumer warpgroup, in iteration ``j``:
    waits for K of ``j`` and issues ``S = Q K^T``; waits for V of ``j - 1``
    and issues ``O += P V`` with the probabilities of ``j - 1``;
    ``wait_group 1`` retires ``Q K^T`` and K of ``j`` is released; then the
    softmax of ``j``; ``wait_group 0`` retires ``P V`` and V of ``j - 1`` is
    released. After the loop, the last V tile is waited for, read, retired
    and released.
    """
    at = dict(where or {})
    producer = (
        acquire("k", where=at.get("acquire k", "")),
        copy("k", where=at.get("copy k", "")),
        acquire("v", where=at.get("acquire v", "")),
        copy("v", where=at.get("copy v", "")),
    )
    consumer = (
        wait("k", where=at.get("wait k", "")),
        read("k", where=at.get("read k", "")),
        wait("v", behind=1, where=at.get("wait v", "")),
        read("v", behind=1, where=at.get("read v", "")),
        retire("k", where=at.get("retire k", "")),
        release("k", where=at.get("release k", "")),
        retire("v", behind=1, where=at.get("retire v", "")),
        release("v", behind=1, where=at.get("release v", "")),
    )
    tail = (
        wait("v", where=at.get("tail wait v", "")),
        read("v", where=at.get("tail read v", "")),
        retire("v", where=at.get("tail retire v", "")),
        release("v", where=at.get("tail release v", "")),
    )
    return Protocol(
        loop,
        count,
        (
            buffer("k", bytes=k_bytes, stages=stages),
            buffer("v", bytes=v_bytes, stages=stages),
        ),
        producer,
        consumer,
        tail,
        warpgroups=warpgroups,
        threads=threads,
    )


def _joined(names: Sequence[str], word: str) -> str:
    names = list(names)
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" {word} " + names[-1]


# }}}


# {{{ the model: instances, program order, hand-offs

#: Every instance is a point E[g, x, a, c, t]: buffer, action, array (0 for
#: the barrier calls), consumer warpgroup (0 for the producer and the
#: landings) and tile. N is the trip count.
_E = "E[g, x, a, c, t]"
_E2 = "E[g2, x2, a2, c2, t2]"
#: The largest number of hand-offs the check composes.
MAX_HANDOFFS = 4


def _set(constraints: str) -> isl.Set:
    return isl.Set(f"[N] -> {{ {_E} : {constraints} }}")


def _map(constraints: str) -> isl.Map:
    return isl.Map(f"[N] -> {{ {_E} -> {_E2} : {constraints} }}")


def _empty_set() -> isl.Set:
    return isl.Set(f"[N] -> {{ {_E} : 1 = 0 }}")


def _empty_map() -> isl.Map:
    return isl.Map(f"[N] -> {{ {_E} -> {_E2} : 1 = 0 }}")


@dataclass(frozen=True)
class _Placed:
    """A step as one statement of one role: where its instances are and when they
    run."""

    step: Step
    role: int
    g: int
    a: int
    c: int
    position: int
    tail: bool
    behind: int

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.g, self.step.kind, self.a, self.c)

    def tiles(self) -> str:
        """The tiles it acts on, in E's names."""
        d = self.behind
        if self.tail:
            return f"t >= 0 and t >= N - {d} and t < N"
        return f"t >= 0 and t + {d} < N"


class PipelineError(ValueError):
    """A protocol that cannot be asked about: a step names no buffer, or two steps
    one instance."""


class _Model:
    """The protocol's instances and orders as isl objects."""

    def __init__(self, protocol: Protocol) -> None:
        self.protocol = protocol
        self.buffer_of: dict[str, int] = {}
        self.array_of: dict[str, int] = {}
        for g, buf in enumerate(protocol.buffers):
            for a, name in enumerate(buf.arrays):
                if name in self.buffer_of:
                    raise PipelineError(f"{name} is staged in two buffers")
                self.buffer_of[name] = g
                self.array_of[name] = a
        self.placed: list[_Placed] = []
        roles = [(0, protocol.producer, protocol.producer_tail, 0)]
        for c in range(protocol.warpgroups):
            body, tail = protocol.program(c)
            roles.append((1 + c, body, tail, c))
        for role, body, tail, c in roles:
            self._place(role, body, tail, c)

    def _place(
        self, role: int, body: Sequence[Step], tail: Sequence[Step], c: int
    ) -> None:
        seen: dict[tuple[int, int, int, int], _Placed] = {}
        producer = role == 0
        for position, step in enumerate(body):
            placed = self._placed(step, role, c, position, False, step.behind, producer)
            if placed.key in seen:
                raise PipelineError(
                    f"{self._who(c, producer)} runs {step.action} of {step.array} "
                    f"twice "
                    "in one iteration; each tile is acted on once"
                )
            seen[placed.key] = placed
            self.placed.append(placed)
        for position, step in enumerate(tail):
            probe = self._placed(step, role, c, position, True, 0, producer)
            matching = seen.get(probe.key)
            if matching is None or matching.behind == 0:
                raise PipelineError(
                    f"after the loop {self._who(c, producer)} runs {step.action} of "
                    f"{step.array}, which no step in the loop leaves tiles for"
                )
            if step.stage is not None or step.phase is not None:
                raise PipelineError(
                    f"after the loop, {step.action} of {step.array} takes the "
                    f"canonical "
                    "stage and phase; give them in the loop"
                )
            self.placed.append(replace(probe, behind=matching.behind))

    def _placed(
        self,
        step: Step,
        role: int,
        c: int,
        position: int,
        tail: bool,
        behind: int,
        producer: bool,
    ) -> _Placed:
        if step.array not in self.buffer_of:
            raise PipelineError(
                f"{step.action} names {step.array}, which no buffer stages"
            )
        kind = step.kind
        if producer != (kind in (ACQUIRE, COPY)):
            raise PipelineError(
                f"{step.action} is a {'consumer' if producer else 'producer'}'s step, "
                f"and {self._who(c, producer)} runs it"
            )
        g = self.buffer_of[step.array]
        a = self.array_of[step.array] if kind in _PER_ARRAY else 0
        return _Placed(step, role, g, a, 0 if producer else c, position, tail, behind)

    def _who(self, c: int, producer: bool) -> str:
        return "the producer" if producer else f"consumer warpgroup {c}"

    # the names of the user's loop, in isl

    def user_condition(self, text: str) -> str:
        """An isl condition in the loop's names, in E's names."""
        import re

        out = re.sub(rf"\b{re.escape(self.protocol.loop)}\b", "t", text)
        return re.sub(rf"\b{re.escape(self.protocol.count)}\b", "N", out)

    def instances_of(self, placed: _Placed) -> isl.Set:
        g, x, a, c = placed.key
        out = _set(f"g = {g} and x = {x} and a = {a} and c = {c} and {placed.tiles()}")
        if placed.step.skip:
            out = out.subtract(
                _set(
                    f"g = {g} and x = {x} and a = {a} and c = {c} and "
                    f"({self.user_condition(placed.step.skip)})"
                )
            )
        return out

    def time_of(self, placed: _Placed) -> isl.Map:
        """``{ E -> [i, q, u] }``: the iteration, the position, and the tile after
        the loop."""
        g, x, a, c = placed.key
        if placed.tail:
            when = f"i = N and q = {placed.position} and u = t"
        else:
            when = f"i = t + {placed.behind} and q = {placed.position} and u = 0"
        piece = isl.Map(
            f"[N] -> {{ {_E} -> [i, q, u] : g = {g} and x = {x} and a = {a} and c = "
            f"{c} "
            f"and {placed.tiles()} and {when} }}"
        )
        return piece.intersect_domain(self.instances_of(placed))

    @cached_property
    def instances(self) -> isl.Set:
        out = _empty_set()
        for placed in self.placed:
            out = out.union(self.instances_of(placed))
        return out.union(self.landings).coalesce()

    def of(self, kind: int, g: int | None = None) -> isl.Set:
        """The instances of one action (of one buffer)."""
        out = _empty_set()
        for placed in self.placed:
            if placed.step.kind == kind and (g is None or placed.g == g):
                out = out.union(self.instances_of(placed))
        return out.coalesce()

    @cached_property
    def landings(self) -> isl.Set:
        """One landing per copy: E[g, LAND, a, 0, t]."""
        copies = _empty_set()
        for placed in self.placed:
            if placed.step.kind == COPY:
                copies = copies.union(self.instances_of(placed))
        to_land = _map(
            f"x = {COPY} and g2 = g and x2 = {LAND} and a2 = a and c2 = 0 and t2 = t"
        )
        return copies.apply(to_land).coalesce()

    @cached_property
    def program_order(self) -> isl.Map:
        """``po``: within each role, the time its program runs, as
        :func:`window.earlier` orders it."""
        out = _empty_map()
        for role in sorted({p.role for p in self.placed}):
            pieces = [p for p in self.placed if p.role == role]
            schedule = self.time_of(pieces[0])
            domain = self.instances_of(pieces[0])
            for placed in pieces[1:]:
                schedule = schedule.union(self.time_of(placed))
                domain = domain.union(self.instances_of(placed))
            out = out.union(window.earlier(schedule.coalesce(), domain.coalesce()))
        return out.coalesce()

    @cached_property
    def reflexive_order(self) -> isl.Map:
        identity = isl.Map.identity(self.instances.get_space().map_from_set())
        return self.program_order.union(
            identity.intersect_domain(self.instances)
        ).coalesce()

    # what the barriers license

    def emitted(self, placed: _Placed) -> isl.Set:
        """The instances whose emitted stage and phase are the canonical ones."""
        step = placed.step
        stages = self.protocol.buffers[placed.g].stages
        canonical_stage = f"t % {stages}"
        if step.kind == ACQUIRE:
            canonical_phase = f"(floord(t, {stages}) + 1) % 2"
        else:
            canonical_phase = f"floord(t, {stages}) % 2"
        iteration = prim.Variable("t") + placed.behind
        conditions = []
        for given, canonical in (
            (step.stage, canonical_stage),
            (step.phase, canonical_phase),
        ):
            if given is None or (given is step.phase and step.kind not in _PHASED):
                continue
            expr = given(prim.Variable(self.protocol.loop))
            expr = (
                substitute(expr, {self.protocol.loop: iteration})
                if not isinstance(expr, int)
                else expr
            )
            conditions.append(f"{idx.isl_expr(expr)} = {canonical}")
        if not conditions:
            return self.instances_of(placed)
        return self.instances_of(placed).intersect(_set(" and ".join(conditions)))

    @cached_property
    def wrong_bits(self) -> isl.Set:
        out = _empty_set()
        for placed in self.placed:
            if placed.step.kind in _STAGED:
                out = out.union(
                    self.instances_of(placed).subtract(self.emitted(placed))
                )
        return out.coalesce()

    def given_bits(self, g: int) -> bool:
        """Whether a staged call of buffer ``g`` gives its own stage or phase: only
        then is there emitted arithmetic to compare."""
        return any(
            placed.step.stage is not None
            or (placed.step.phase is not None and placed.step.kind in _PHASED)
            for placed in self.placed
            if placed.g == g and placed.step.kind in _STAGED
        )

    def byte_shortfall(self, g: int) -> tuple[int, ...]:
        """The arrays whose bytes the expected count leaves out, in the order they
        are copied."""
        buf = self.protocol.buffers[g]
        expect = buf.brought if buf.expect is None else buf.expect
        if expect >= buf.brought:
            return ()
        total, out = 0, []
        for a, size in enumerate(buf.tile_bytes):
            total += size
            if total > expect:
                out.append(a)
        return tuple(out)

    def releasers(self, g: int) -> tuple[int, ...]:
        return tuple(
            sorted({p.c for p in self.placed if p.g == g and p.step.kind == RELEASE})
        )

    def counted(self, g: int) -> int:
        """The warpgroups whose releases complete a phase of the empty barrier, in
        thread order."""
        buf = self.protocol.buffers[g]
        releasing = len(self.releasers(g)) * self.protocol.threads
        count = releasing if buf.count is None else buf.count
        if count >= releasing:
            return self.protocol.warpgroups
        return count // self.protocol.threads

    @cached_property
    def handoffs(self) -> isl.Map:
        """Every synchronizes-with edge the barriers license: landing or copy to
        wait, release to acquire."""
        out = _empty_map()
        wrong = self.wrong_bits
        for g, buf in enumerate(self.protocol.buffers):
            S = buf.stages
            copies = self.of(COPY, g).subtract(wrong)
            lands = copies.apply(
                _map(f"g2 = g and x2 = {LAND} and a2 = a and c2 = 0 and t2 = t")
            )
            for a in self.byte_shortfall(g):
                lands = lands.subtract(_set(f"a = {a}"))
            waits = self.of(WAIT, g).subtract(wrong)
            full = _map(f"x = {LAND} and g2 = g and x2 = {WAIT} and t2 = t")
            full = full.intersect_domain(lands).intersect_range(waits)
            releases = (
                self.of(RELEASE, g)
                .subtract(wrong)
                .intersect(_set(f"c < {self.counted(g)}"))
            )
            acquires = self.of(ACQUIRE, g).subtract(wrong)
            empty = _map(
                f"x = {RELEASE} and g2 = g and x2 = {ACQUIRE} and t2 = t + {S}"
            )
            empty = empty.intersect_domain(releases).intersect_range(acquires)
            landing = _map(
                f"x = {COPY} and g2 = g and x2 = {LAND} and a2 = a and c2 = 0 and t2 = "
                f"t"
            )
            landing = landing.intersect_domain(self.of(COPY, g))
            # A landing is entered only from its copy and left only through the
            # waits it completes, so copy-to-wait is one hand-off, as is
            # landing-to-wait; a bare copy-to-landing edge would count the
            # landing as a hand-off of its own and add nothing to the order
            # between accesses.
            out = out.union(full).union(empty).union(landing.apply_range(full))
        return out.coalesce()

    # happens-before, from where accesses end

    @cached_property
    def accesses(self) -> isl.Set:
        return self.of(COPY).union(self.of(READ)).coalesce()

    @cached_property
    def ends(self) -> isl.Map:
        """``{ access -> its last instance }``: a copy's landing, a read's
        retirement."""
        copies = _map(
            f"x = {COPY} and g2 = g and x2 = {LAND} and a2 = a and c2 = 0 and t2 = t"
        )
        out = copies.intersect_domain(self.of(COPY))
        reads = self.of(READ)
        retired = _empty_map()
        retiring = {(p.g, p.c) for p in self.placed if p.step.kind == RETIRE}
        for g, c in retiring:
            retired = retired.union(
                _map(
                    f"x = {READ} and g = {g} and c = {c} and g2 = g and x2 = {RETIRE} "
                    f"and a2 = 0 and c2 = c and t2 = t"
                )
            )
        retired = retired.intersect_domain(reads).intersect_range(self.of(RETIRE))
        unretired = reads
        for g, c in retiring:
            unretired = unretired.subtract(_set(f"x = {READ} and g = {g} and c = {c}"))
        identity = isl.Map.identity(reads.get_space().map_from_set()).intersect_domain(
            unretired
        )
        return out.union(retired).union(identity).coalesce()

    @cached_property
    def reach(self) -> tuple[isl.Map, int, bool]:
        """From the end of each access, what happens after it; the hand-offs used;
        exact or not."""
        starts = self.ends.range()
        step = self.handoffs.apply_range(self.reflexive_order)
        current = self.reflexive_order.intersect_domain(starts)
        current = current.union(current.apply_range(step)).coalesce()
        for m in range(2, MAX_HANDOFFS + 1):
            more = current.union(current.apply_range(step)).coalesce()
            if more.is_equal(current):
                return current, m - 1, True
            current = more
        return current, MAX_HANDOFFS, False

    @cached_property
    def order(self) -> isl.Map:
        """``ord``: ``{ X -> Y }`` over accesses, the end of ``X`` happens before the
        start of ``Y``."""
        reach, _, _ = self.reach
        return self.ends.apply_range(reach).intersect_range(self.accesses).coalesce()

    # the cells

    def cells(self, kind: int) -> isl.Map:
        """``{ access -> [a', t'] }``: the array (numbered across buffers) and tile
        it touches."""
        out = isl.Map(f"[N] -> {{ {_E} -> [ga, tt] : 1 = 0 }}")
        for g, buf in enumerate(self.protocol.buffers):
            base = sum(len(b.arrays) for b in self.protocol.buffers[:g])
            out = out.union(
                isl.Map(
                    f"[N] -> {{ {_E} -> [ga, tt] : g = {g} and x = {kind} and ga = "
                    f"{base} + a and tt = t }}"
                )
            )
        return out.intersect_domain(self.of(kind)).coalesce()

    @cached_property
    def placement(self) -> isl.Map:
        out = isl.Map("[N] -> { [ga, tt] -> [ga2, s] : 1 = 0 }")
        base = 0
        for buf in self.protocol.buffers:
            for _ in buf.arrays:
                out = out.union(
                    isl.Map(
                        f"[N] -> {{ [ga, tt] -> [ga2, s] : ga = {base} and ga2 = ga "
                        f"and "
                        f"s = tt % {buf.nslots} }}"
                    )
                )
                base += 1
        return out.coalesce()


# }}}


# {{{ the facts


@dataclass(frozen=True)
class _Row:
    """One fact of the ledger, before it is a lanky fact."""

    name: str
    buffer: int | None
    sentence: str
    decided_by: str
    status: Status
    witness: tuple[Any, ...] | None = None
    count: int | None = None
    reason: str = ""
    extra: dict = field(default_factory=dict)


#: The order refusals are reported in: what licenses an edge first, then
#: what the order decides.
_PRIORITY = (
    "phase-bits",
    "bytes",
    "arrivals",
    "covering",
    "fill-before-read",
    "read-before-refill",
    "copy-after-copy",
    "race",
    "no-clobber",
    "no-stall",
)


#: A non-empty set of bad instances whose least point isl does not find: the row
#: is refused, without a witness.
_NO_CASE: tuple[None, tuple[int, ...]] = (None, ())


def _smallest_case(
    obj: isl.Set | isl.Map,
) -> tuple[int | None, tuple[int, ...]] | None:
    """``None`` when ``obj`` is empty at every trip count; otherwise the smallest
    trip count where it is not, and its lexicographic minimum there.

    Emptiness is decided on the set over the parameter ``N``, for every trip
    count at once. The witness is the least point of the set with ``N`` moved
    in as its first coordinate, so no trip count bounds the search. Should isl
    find no least point of a non-empty set, the answer is :data:`_NO_CASE`:
    the row is still refused.
    """
    if obj.is_empty():
        return None
    wrapped = obj.wrap() if isinstance(obj, isl.Map) else obj
    at = wrapped.find_dim_by_name(isl.dim_type.param, "N")
    if at < 0:
        return _NO_CASE
    try:
        flat = wrapped.move_dims(isl.dim_type.set, 0, isl.dim_type.param, at, 1)
        least = flat.lexmin()
        if least.is_empty():
            return _NO_CASE
        point = least.sample_point()
    except isl.Error:
        return _NO_CASE
    dims = point.get_space().dim(isl.dim_type.set)
    values = tuple(
        int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
        for k in range(dims)
    )
    return values[0], values[1:]


def _unwitnessed(name: str, g: int, sentence: str, by: str = "isl") -> _Row:
    """A row refuted for some trip count, with no smallest case to name."""
    return _Row(
        name,
        g,
        sentence,
        by,
        Status.REFUTED,
        reason=(
            "isl finds instances that break it for some trip count, but no least "
            "one to name."
        ),
    )


def _event(values: Sequence[int]) -> tuple[int, int, int, int, int]:
    g, x, a, c, t = (int(v) for v in values[:5])
    return g, x, a, c, t


class _Renderer:
    """Instances in the user's words: ``consumer warpgroup 1's read of b at p = 0
    from slot 0``."""

    def __init__(self, model: _Model) -> None:
        self.model = model
        self.protocol = model.protocol

    def placed_for(
        self, event: tuple[int, int, int, int, int], n: int
    ) -> _Placed | None:
        g, x, a, c, t = event
        if x == LAND:
            x = COPY
        candidates = [p for p in self.model.placed if p.key == (g, x, a, c)]
        for placed in candidates:
            if placed.tail and t >= n - placed.behind:
                return placed
            if not placed.tail and t + placed.behind < n:
                return placed
        return candidates[0] if candidates else None

    def instance(self, event: tuple[int, int, int, int, int], n: int) -> str:
        g, x, a, c, t = event
        buf = self.protocol.buffers[g]
        loop = self.protocol.loop
        array = buf.arrays[a] if x in (*_PER_ARRAY, LAND) else buf.name
        slot = t % buf.nslots
        stage = t % buf.stages
        who = f"consumer warpgroup {c}"
        text = {
            ACQUIRE: f"the producer's acquire of stage {stage} for {array} at {loop} = "
                f"{t}",
            COPY: f"the copy of {array} at {loop} = {t} into slot {slot}",
            LAND: f"the landing of the copy of {array} at {loop} = {t}",
            WAIT: f"{who}'s wait for {array} at {loop} = {t}",
            READ: f"{who}'s read of {array} at {loop} = {t} from slot {slot}",
            RETIRE: f"{who}'s retirement of its reads of {array} at {loop} = {t}",
            RELEASE: f"{who}'s release of {array} at {loop} = {t}",
        }[x]
        placed = self.placed_for(event, n)
        notes = []
        if placed is not None:
            if placed.tail:
                notes.append("after the loop")
            elif placed.behind:
                notes.append(f"iteration {loop} = {t + placed.behind}")
            if placed.step.where:
                notes.append(placed.step.where)
        return text + (f" ({', '.join(notes)})" if notes else "")

    def named(
        self, event: tuple[int, int, int, int, int]
    ) -> tuple[str, dict[str, int]]:
        """``('read of a', {'warpgroup': 1, 'p': 0, 'slot': 0})``: an instance as a
        witness names it."""
        g, x, a, c, t = event
        buf = self.protocol.buffers[g]
        array = buf.arrays[a] if x in (*_PER_ARRAY, LAND) else buf.name
        action = {
            ACQUIRE: "acquire",
            COPY: "copy",
            LAND: "landing",
            WAIT: "wait",
            READ: "read",
            RETIRE: "retirement",
            RELEASE: "release",
        }[x]
        where: dict[str, int] = {}
        if x in (WAIT, READ, RETIRE, RELEASE):
            where["warpgroup"] = c
        where[self.protocol.loop] = t
        if x in (COPY, READ, LAND):
            where["slot"] = t % buf.nslots
        return f"{action} of {array}", where

    def case(self, n: int) -> str:
        noun = "tile" if n == 1 else "tiles"
        return (
            f"Smallest case: {n} {noun} of {self.protocol.loop} ({self.protocol.count} "
            f"= {n})."
        )


class PipelineReport:
    """What the check found: the ledger's rows, and the refusal if any row is
    refuted."""

    def __init__(
        self, protocol: Protocol, rows: list[_Row], model: _Model, owner: str
    ) -> None:
        self.protocol = protocol
        self.rows = rows
        self.model = model
        self.owner = owner

    @property
    def ok(self) -> bool:
        return not self.refuted

    @property
    def refuted(self) -> list[_Row]:
        bad = [row for row in self.rows if row.status is Status.REFUTED]
        return sorted(bad, key=lambda row: (_PRIORITY.index(row.name), row.buffer or 0))

    def refuted_names(self) -> set[str]:
        return {row.name for row in self.refuted}

    @property
    def facts(self) -> list[Fact]:
        """The rows as lanky facts, for a schedule's ledger."""
        out = []
        for row in self.rows:
            detail = row.name if row.buffer is None else f"{row.name}:{row.buffer}"
            provenance: dict[str, Any] = dict(row.extra)
            if row.witness is not None:
                provenance["witness"] = row.witness
                provenance["witness_params"] = {self.protocol.count: row.count}
            if row.reason:
                provenance["reason"] = row.reason
            rests_on = tuple(row.extra.get("rests_on", ()))
            out.append(
                Fact(
                    id=fact_id("pipeline", self.owner, detail=detail),
                    kind="pipeline",
                    statement=row.sentence,
                    status=row.status,
                    decided_by=row.decided_by,
                    provenance=provenance,
                    owner=self.owner,
                    rests_on=rests_on,
                )
            )
        return out

    def ledger(self) -> str:
        """The rows as a ledger prints them: status, decider, sentence."""
        lines = []
        for row in self.rows:
            if row.name == "not-claimed":
                lines.append(f"{'not claimed':<18}{row.sentence}")
                continue
            status = row.status.value
            lines.append(f"{status:<10}{row.decided_by:<8}{row.sentence}")
        return "\n".join(lines)

    @property
    def handoffs(self) -> int:
        """How many barrier hand-offs the order composes before one more adds
        nothing."""
        return self.model.reach[1]

    @property
    def exact(self) -> bool:
        """Whether one more hand-off adds nothing: the order is all the barriers
        give."""
        return self.model.reach[2]

    def witness(self, row: _Row) -> Any:
        """A row's witness in the loop's own names, as
        :class:`~loopty.schedule.IllegalCast` carries it."""
        if row.witness is None:
            return None
        render = _Renderer(self.model)
        params = {self.protocol.count: row.count}
        named = []
        for entry in row.witness:
            if len(entry) == 1:
                named.append(("tile", {self.protocol.loop: int(entry[0])}))
            else:
                named.append(render.named(_event(entry)))
        return (*named, params)

    def refusal(self) -> Any:
        """The :class:`~loopty.schedule.IllegalCast` the first refuted row raises, or
        ``None``."""
        if not self.refuted:
            return None
        from loopty.schedule import IllegalCast

        row = self.refuted[0]
        lines = [f"refused: {row.sentence}."]
        if row.reason:
            lines += [f"  {line}" for line in row.reason.splitlines()]
        others = [r.sentence for r in self.refuted[1:]]
        if others:
            lines.append("  Also refused: " + "; ".join(others) + ".")
        fact = next(
            f
            for f in self.facts
            if f.statement == row.sentence and f.status is Status.REFUTED
        )
        instances = tuple(row.extra.get("instances", ()))
        return IllegalCast(
            "\n".join(lines), witness=self.witness(row), fact=fact, instances=instances
        )


def _sentences(protocol: Protocol, buf: Buffer) -> dict[str, str]:
    every = {1: "the consumer warpgroup", 2: "both consumer warpgroups"}.get(
        protocol.warpgroups, f"all {protocol.warpgroups} consumer warpgroups"
    )
    sizes = ", ".join(
        f"{a} {b}" for a, b in zip(buf.arrays, buf.tile_bytes, strict=True)
    )
    expect = buf.brought if buf.expect is None else buf.expect
    count = protocol.warpgroups * protocol.threads if buf.count is None else buf.count
    groups = "warpgroup" if protocol.warpgroups == 1 else "warpgroups"
    return {
        "fill-before-read": f"every read of a slot of {buf.name} waits for the copy "
            f"that filled it",
        "read-before-refill": (
            f"no {buf.either} tile is overwritten before {every} "
            f"{'has' if protocol.warpgroups == 1 else 'have'} read it"
        ),
        "copy-after-copy": (
            f"each copy into a slot of {buf.name} starts after the previous copy into "
            f"it has landed"
        ),
        "race": f"no two accesses to a slot of {buf.either} race",
        "no-clobber": (
            f"every read of {buf.name} sees the tile its wait named "
            "(the window question under the pipeline's order)"
        ),
        "phase-bits": (
            f"every barrier call on {buf.name} names its tile's stage, and every "
            f"wait its tile's round ({buf.stages} stages)"
        ),
        "phase-bits by construction": (
            f"every barrier call on {buf.name} names its tile's stage, and every "
            f"wait its tile's round ({buf.stages} stages; by construction, the "
            "canonical PipelineState: no emitted code compared)"
        ),
        "bytes": (
            f"each fill of a slot of {buf.name} expects exactly the bytes its copies "
            f"bring "
            f"({expect}" + (f": {sizes}" if len(buf.arrays) > 1 else "") + ")"
        ),
        "arrivals": (
            f"each round of releases of {buf.name} brings the {count} arrivals the "
            f"slot's "
            f"barrier counts ({protocol.warpgroups} {groups} of {protocol.threads} "
            f"threads)"
        ),
        "covering": f"every warpgroup waits for every {buf.either} tile once and "
            f"releases it once",
        "no-stall": (
            f"no warpgroup waits for a tile of {buf.either} before releasing the slot "
            f"that "
            "tile needs (no stall of this kind)"
        ),
    }


def check(
    protocol: Protocol, *, owner: str = "pipeline", prove: bool = False
) -> PipelineReport:
    """Decide every fact of ``protocol``; the report holds the rows and the refusal.

    ``prove`` runs ``lanky check`` on :mod:`loopty.proofs.pipeline_protocol`
    once per process and writes the bounded-lead row ``proved`` when Lean
    proves it; otherwise that row cites the theorem, ``assumed`` until it is
    checked.
    """
    model = _Model(protocol)
    render = _Renderer(model)
    rows: list[_Row] = []
    reach, handoffs, exact = model.reach
    order = model.order
    for g, buf in enumerate(protocol.buffers):
        said = _sentences(protocol, buf)
        rows += _arithmetic_rows(model, render, g, said)
        rows += _order_rows(model, render, g, said, order, handoffs, exact)
    first = _first_order_witness(rows)
    rows = [_with_consequence(row, first, render) for row in rows]
    rows += _cited_rows(protocol, prove)
    return PipelineReport(protocol, rows, model, owner)


def require(
    protocol: Protocol, *, owner: str = "pipeline", prove: bool = False
) -> PipelineReport:
    """:func:`check`, raising the refusal as an
    :class:`~loopty.schedule.IllegalCast`."""
    report = check(protocol, owner=owner, prove=prove)
    refusal = report.refusal()
    if refusal is not None:
        raise refusal
    return report


def _decided(name: str, g: int, sentence: str, by: str = "isl", **extra: Any) -> _Row:
    return _Row(name, g, sentence, by, Status.DECIDED, extra=extra)


def _arithmetic_rows(
    model: _Model, render: _Renderer, g: int, said: dict[str, str]
) -> list[_Row]:
    protocol = model.protocol
    buf = protocol.buffers[g]
    rows = []

    # phase bits: every staged call of this buffer emits the canonical stage and
    # phase. With no expressions given there is nothing to compare: the canonical
    # bits are the ones the check uses, so the row is assumed by construction.
    given = model.given_bits(g)
    wrong = model.wrong_bits.intersect(_set(f"g = {g}"))
    found = _smallest_case(wrong) if given else None
    if not given:
        rows.append(
            _Row(
                "phase-bits",
                g,
                said["phase-bits by construction"],
                "loopty",
                Status.ASSUMED,
            )
        )
    elif found is None:
        rows.append(_decided("phase-bits", g, said["phase-bits"]))
    elif found[0] is None:
        rows.append(_unwitnessed("phase-bits", g, said["phase-bits"]))
    else:
        n, values = found
        event = _event(values)
        rows.append(
            _Row(
                "phase-bits",
                g,
                said["phase-bits"],
                "isl",
                Status.REFUTED,
                witness=(event,),
                count=n,
                reason=_phase_reason(model, render, event, n),
            )
        )

    # bytes: what the acquire expects against what the copies bring
    expect = buf.brought if buf.expect is None else buf.expect
    if expect == buf.brought:
        rows.append(_decided("bytes", g, said["bytes"], "loopty"))
    else:
        if expect < buf.brought:
            late = ", ".join(buf.arrays[a] for a in model.byte_shortfall(g))
            reason = (
                f"each fill of a slot of {buf.name} expects {expect} bytes but its "
                f"copies "
                f"bring {buf.brought}: the phase can complete before the copy of "
                f"{late} lands."
            )
        else:
            reason = (
                f"each fill of a slot of {buf.name} expects {expect} bytes but its "
                f"copies "
                f"bring {buf.brought}: the phase never completes, and every wait for "
                f"it stalls."
            )
        rows.append(
            _Row("bytes", g, said["bytes"], "loopty", Status.REFUTED, reason=reason)
        )

    # arrivals: the releasing threads against the empty barrier's count
    releasing = len(model.releasers(g)) * protocol.threads
    count = releasing if buf.count is None else buf.count
    if count == releasing:
        rows.append(_decided("arrivals", g, said["arrivals"], "loopty"))
    else:
        counted = model.counted(g)
        if count < releasing:
            reason = (
                f"the empty barrier of each slot of {buf.name} counts {count} "
                f"arrivals, but "
                f"{len(model.releasers(g))} warpgroups release it ({releasing} "
                f"threads), so "
                f"its phase can complete on the release of warpgroup"
                f"{'s' if counted > 1 else ''} "
                f"{_joined([str(c) for c in range(counted)], 'and')} alone."
            )
        else:
            reason = (
                f"the empty barrier of each slot of {buf.name} counts {count} "
                f"arrivals, but "
                f"only {releasing} threads release it: its phase never completes, and "
                f"the "
                "producer stalls."
            )
        rows.append(
            _Row(
                "arrivals", g, said["arrivals"], "loopty", Status.REFUTED, reason=reason
            )
        )

    # covering: each warpgroup waits for every tile loaded, reads only what it waited
    # for,
    # retires what it read, and releases what it waited for
    rows.append(_covering_row(model, render, g, said["covering"]))
    return rows


def _phase_reason(model: _Model, render: _Renderer, event: tuple, n: int) -> str:
    g, x, a, c, t = event
    buf = model.protocol.buffers[g]
    placed = render.placed_for(event, n)
    stage, rnd = t % buf.stages, t // buf.stages
    bit = rnd % 2 if x == WAIT else (rnd + 1) % 2
    emitted_stage, emitted_bit = stage, bit
    if placed is not None:
        iteration = t + placed.behind
        if placed.step.stage is not None:
            emitted_stage = _value(placed.step.stage, iteration)
        if placed.step.phase is not None:
            emitted_bit = _value(placed.step.phase, iteration)
    who = render.instance(event, n)
    if emitted_stage != stage:
        return (
            f"{who} names stage {emitted_stage}, but tile {t} is in stage {stage}: "
            "it synchronizes with another tile's barrier."
        )
    if x == WAIT:
        if rnd == 0:
            meaning = (
                "the phase before round 0, which counts as complete, and passes at once"
            )
        else:
            meaning = (
                f"the phase of round {rnd - 1}, which has completed, and can pass early"
            )
        return (
            f"{who} tests phase bit {emitted_bit}, but tile {t} is round {rnd} of "
            f"stage "
            f"{stage} (bit {bit}): it tests {meaning}, before the copy lands."
        )
    return (
        f"{who} tests phase bit {emitted_bit}, but tile {t} is round {rnd} of stage "
        f"{stage} "
        f"(bit {bit}): it can pass before the consumers release the slot."
    )


def _value(given: Callable[[Any], Any], at: int) -> int:
    expr = given(prim.Variable("_k"))
    if isinstance(expr, int):
        return expr
    from pymbolic import evaluate

    return int(evaluate(expr, {"_k": at}))


def _covering_row(model: _Model, render: _Renderer, g: int, sentence: str) -> _Row:
    tile = isl.Map(f"[N] -> {{ {_E} -> [tt] : tt = t }}")
    loaded = model.of(COPY, g).apply(tile)
    acquired = model.of(ACQUIRE, g).apply(tile)
    problems: list[tuple[isl.Set, str]] = [
        (
            loaded.subtract(acquired),
            "the producer copies {array} at {loop} = {t} without acquiring its stage",
        ),
        (
            acquired.subtract(loaded),
            "the producer acquires a stage for {array} at {loop} = {t} and copies "
            "nothing into it",
        ),
    ]
    retiring = {p.c for p in model.placed if p.g == g and p.step.kind == RETIRE}
    for c in range(model.protocol.warpgroups):
        mine = _set(f"c = {c}")
        waited = model.of(WAIT, g).intersect(mine).apply(tile)
        released = model.of(RELEASE, g).intersect(mine).apply(tile)
        read_ = model.of(READ, g).intersect(mine).apply(tile)
        who = f"consumer warpgroup {c}"
        problems += [
            (loaded.subtract(waited), who + " never waits for {array} at {loop} = {t}"),
            (
                waited.subtract(loaded),
                who + " waits for {array} at {loop} = {t}, which is never loaded",
            ),
            (
                waited.subtract(released),
                who + " waits for {array} at {loop} = {t} and never releases it",
            ),
            (
                released.subtract(waited),
                who + " releases {array} at {loop} = {t} without waiting for it",
            ),
            (
                read_.subtract(waited),
                who + " reads {array} at {loop} = {t} without waiting for it",
            ),
        ]
        if c in retiring:
            retired = model.of(RETIRE, g).intersect(mine).apply(tile)
            problems.append(
                (
                    read_.subtract(retired),
                    who + " never retires its reads of {array} at {loop} = {t}",
                )
            )
    best: tuple[int, int, str] | None = None
    unnamed = False
    for missing, words in problems:
        found = _smallest_case(missing.coalesce())
        if found is None:
            continue
        n, values = found
        if n is None:
            unnamed = True
            continue
        if best is None or (n, values[0]) < best[:2]:
            best = (n, values[0], words)
    if best is None:
        if unnamed:
            return _unwitnessed("covering", g, sentence)
        return _decided("covering", g, sentence)
    n, t, words = best
    buf = model.protocol.buffers[g]
    reason = words.format(array=buf.name, loop=model.protocol.loop, t=t)
    if "never releases" in words:
        reason += (
            "; the producer's acquire of the next tile in that slot, or its drain, "
            "waits for it forever"
        )
    reason += ". " + render.case(n)
    return _Row(
        "covering",
        g,
        sentence,
        "isl",
        Status.REFUTED,
        witness=((t,),),
        count=n,
        reason=reason,
    )


def _order_rows(
    model: _Model,
    render: _Renderer,
    g: int,
    said: dict[str, str],
    order: isl.Map,
    handoffs: int,
    exact: bool,
) -> list[_Row]:
    buf = model.protocol.buffers[g]
    mine = _set(f"g = {g}")
    reads = model.of(READ, g)
    writes = model.of(COPY, g)
    S = buf.nslots
    same = "g2 = g and a2 = a and t2 = t"
    stored = (
        _map(f"x = {COPY} and x2 = {READ} and {same}")
        .intersect_domain(writes)
        .intersect_range(reads)
    )
    refill = (
        _map(f"x = {READ} and x2 = {COPY} and g2 = g and a2 = a and t2 = t + {S}")
        .intersect_domain(reads)
        .intersect_range(writes)
    )
    recopy = (
        _map(f"x = {COPY} and x2 = {COPY} and g2 = g and a2 = a and t2 = t + {S}")
        .intersect_domain(writes)
        .intersect_range(writes)
    )
    slot = f"g2 = g and a2 = a and t2 % {S} = t % {S}"
    conflicts = (
        _map(f"x = {COPY} and x2 = {COPY} and {slot} and t2 > t")
        .intersect_domain(writes)
        .intersect_range(writes)
        .union(
            _map(f"x = {COPY} and x2 = {READ} and {slot}")
            .intersect_domain(writes)
            .intersect_range(reads)
        )
    )
    either = order.union(order.reverse())
    exactness = (
        f"happens-before within {handoffs} hand-off{'s' if handoffs != 1 else ''}; "
        + (
            "exact for this pipeline"
            if exact
            else f"no order found within {MAX_HANDOFFS} hand-offs"
        )
    )
    rows = []
    for name, pairs, against in (
        ("fill-before-read", stored, order),
        ("read-before-refill", refill, order),
        ("copy-after-copy", recopy, order),
        ("race", conflicts, either),
    ):
        bad = pairs.subtract(against).coalesce()
        sentence = said[name]
        if name == "race":
            sentence += f" ({exactness})"
        found = _smallest_case(bad)
        if found is None:
            rows.append(_decided(name, g, sentence, handoffs=handoffs, exact=exact))
            continue
        n, values = found
        if n is None:
            rows.append(_unwitnessed(name, g, sentence))
            continue
        first, second = _event(values[:5]), _event(values[5:10])
        rows.append(
            _Row(
                name,
                g,
                sentence,
                "isl",
                Status.REFUTED,
                witness=(first, second),
                count=n,
                reason=_why(model, render, name, first, second, n),
                extra={
                    "instances": (render.instance(first, n), render.instance(second, n))
                },
            )
        )

    # the window question, with happens-before as its order
    reads_cells = model.cells(READ).intersect_domain(mine)
    write_cells = model.cells(COPY).intersect_domain(mine)
    clobbered = window.clobbers(
        reads_cells, write_cells, model.placement, order
    ).coalesce()
    found = _smallest_case(clobbered)
    if found is None:
        rows.append(_decided("no-clobber", g, said["no-clobber"]))
    elif found[0] is None:
        rows.append(_unwitnessed("no-clobber", g, said["no-clobber"]))
    else:
        n, values = found
        r, w, w2 = _event(values[:5]), _event(values[5:10]), _event(values[10:15])
        rows.append(
            _Row(
                "no-clobber",
                g,
                said["no-clobber"],
                "isl",
                Status.REFUTED,
                witness=(r, w, w2),
                count=n,
                reason=(
                    f"{render.instance(w2, n)} lands after {render.instance(w, n)} and "
                    f"before "
                    f"{render.instance(r, n)}. {render.case(n)}"
                ),
            )
        )

    # a certain stall: a warpgroup waits for tile t + S before releasing tile t
    stall = (
        _map(
            f"x = {WAIT} and x2 = {RELEASE} and g2 = g and c2 = c and t = t2 + "
            f"{buf.stages}"
        )
        .intersect_domain(model.of(WAIT, g))
        .intersect_range(model.of(RELEASE, g))
    )
    stuck = stall.intersect(model.program_order).coalesce()
    found = _smallest_case(stuck)
    if found is None:
        rows.append(_decided("no-stall", g, said["no-stall"]))
    elif found[0] is None:
        rows.append(_unwitnessed("no-stall", g, said["no-stall"]))
    else:
        n, values = found
        w, r = _event(values[:5]), _event(values[5:10])
        rows.append(
            _Row(
                "no-stall",
                g,
                said["no-stall"],
                "isl",
                Status.REFUTED,
                witness=(w, r),
                count=n,
                reason=(
                    f"{render.instance(w, n)} comes before {render.instance(r, n)}, "
                    f"and the copy it "
                    f"waits for needs that release first: it waits forever. "
                    f"{render.case(n)}"
                ),
            )
        )
    return rows


def _runs_before(model: _Model, first: tuple, second: tuple, n: int) -> bool:
    """Whether ``first`` runs before ``second`` in their role's program, at ``n``
    tiles."""
    g, x, a, c, t = first
    g2, x2, a2, c2, t2 = second
    pair = isl.Map(
        f"[N] -> {{ {_E} -> {_E2} : N = {n} and g = {g} and x = {x} and a = {a} and c "
        f"= {c} "
        f"and t = {t} and g2 = {g2} and x2 = {x2} and a2 = {a2} and c2 = {c2} and t2 = "
        f"{t2} }}"
    )
    return not pair.intersect(model.program_order).is_empty()


def _why(
    model: _Model, render: _Renderer, name: str, first: tuple, second: tuple, n: int
) -> str:
    """The step of the protocol that leaves the pair unordered, where one is to
    blame."""
    buf = model.protocol.buffers[first[0]]
    if name == "fill-before-read":
        g, _, _, c, t = second
        wait_ = (g, WAIT, 0, c, t)
        if _runs_before(model, second, wait_, n):
            return (
                f"{render.instance(second, n)} comes before "
                f"{render.instance(wait_, n)}."
            )
    if name in ("read-before-refill", "race") and buf.nslots != buf.stages:
        slot = first[4] % buf.nslots
        later = second[4] if second[1] == COPY else first[4]
        return (
            f"slot {slot} of {buf.name} is reused every {buf.nslots} tiles but its "
            f"barriers "
            f"every {buf.stages}: the copy at {model.protocol.loop} = {later} waits on "
            f"stage "
            f"{later % buf.stages}, which no read of slot {slot} releases."
        )
    if name == "read-before-refill":
        g, _, _, c, t = first
        release_, retire_ = (g, RELEASE, 0, c, t), (g, RETIRE, 0, c, t)
        if _runs_before(model, release_, retire_, n):
            return (
                f"{render.instance(release_, n)} comes before "
                f"{render.instance(retire_, n)}: "
                "the slot is handed back while the reads are in flight."
            )
    return ""


def _first_order_witness(rows: list[_Row]) -> _Row | None:
    for name in ("fill-before-read", "read-before-refill", "copy-after-copy", "race"):
        for row in rows:
            if (
                row.name == name
                and row.status is Status.REFUTED
                and row.witness is not None
            ):
                return row
    return None


def _with_consequence(row: _Row, first: _Row | None, render: _Renderer) -> _Row:
    """Each refuted row's reason, ending on the pair of instances it leaves
    unordered."""
    if row.status is not Status.REFUTED or row.name in (
        "covering",
        "no-clobber",
        "no-stall",
    ):
        return row
    if row.name in ("phase-bits", "bytes", "arrivals"):
        if first is None:
            return row
        pair = first
    else:
        pair = row
    if "instances" not in pair.extra:
        return row
    one, two = pair.extra["instances"]
    lines = [row.reason] if row.reason else []
    lead = "So " if row.reason else ""
    lines += [
        f"{lead}{one}",
        f"and {two}",
        f"are not ordered. {render.case(pair.count)}",
    ]
    extra = dict(row.extra)
    extra["instances"] = (one, two)
    witness = row.witness if row.name not in ("bytes", "arrivals") else pair.witness
    if row.name == "phase-bits":
        extra["wrong_instance"] = row.witness
        witness = pair.witness
    return replace(
        row,
        reason="\n".join(lines),
        extra=extra,
        witness=witness,
        count=pair.count
        if row.count is None or row.name == "phase-bits"
        else row.count,
    )


# }}}


# {{{ what is cited, assumed, and not claimed

#: The claims of :mod:`loopty.proofs.pipeline_protocol` by consumer warpgroups.
_THEOREMS = {1: "bounded_lead_one_warpgroup", 2: "bounded_lead"}
_PROVED: dict[str, str] = {}


def _theorem_path() -> Path:
    return Path(__file__).resolve().parent / "proofs" / "pipeline_protocol.py"


def proved_by_lean() -> dict[str, str]:
    """Run ``lanky check`` on the protocol's theorems once; each claim's status by
    its name."""
    if _PROVED:
        return dict(_PROVED)
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "ledger.json"
        command = [
            sys.executable,
            "-m",
            "lanky.cli",
            "check",
            "--json",
            str(out),
            str(_theorem_path()),
        ]
        subprocess.run(
            command, capture_output=True, text=True, check=False, env=dict(os.environ)
        )
        try:
            facts = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    for entry in facts:
        if entry.get("kind") in ("faithful", "condition"):
            continue
        owner = str(entry.get("owner", "")).rsplit(".", 1)[-1]
        _PROVED[owner] = str(entry.get("status", ""))
    return dict(_PROVED)


def _cited_rows(protocol: Protocol, prove: bool) -> list[_Row]:
    lead = (
        "on each slot, the producer is never more than one round ahead of the "
        "slowest warpgroup"
    )
    shape = {1: "one consumer warpgroup", 2: "two consumer warpgroups"}.get(
        protocol.warpgroups
    )
    rows = []
    theorem = _THEOREMS.get(protocol.warpgroups)
    if theorem is None:
        rows.append(
            _Row(
                "bounded-lead",
                None,
                f"{lead} ({protocol.warpgroups} consumer warpgroups: not yet proved "
                f"for this count)",
                "-",
                Status.ASSUMED,
            )
        )
    else:
        sentence = (
            f"{lead}, so every parity wait tests the phase it means ({shape}; "
            f"induction over steps)"
        )
        status = proved_by_lean().get(theorem, "") if prove else ""
        proved = status in ("proved", "certified")
        rows.append(
            _Row(
                "bounded-lead",
                None,
                sentence,
                "lean" if proved else "-",
                Status.PROVED if proved else Status.ASSUMED,
                extra={
                    "cites": f"loopty.proofs.pipeline_protocol.{theorem}",
                    "checked": status or "not checked in this process",
                },
            )
        )
    rows.append(
        _Row(
            "mechanism",
            None,
            "an mbarrier phase completes when its arrivals and bytes are in; a parity "
            "wait "
            "returns once the phase of the other parity has completed (CUTLASS 4.9.0 "
            "PipelineTmaAsync; PTX ISA 9.5)",
            "cute",
            Status.ASSUMED,
        )
    )
    rows.append(
        _Row(
            "memory-model",
            None,
            "a wait that sees a phase complete sees the bytes counted in it, and a "
            "read retired "
            "before a release is ordered before the next copy into the slot",
            "ptx",
            Status.ASSUMED,
        )
    )
    rows.append(
        _Row(
            "not-claimed",
            None,
            "the pipeline never stalls; device runs are under a watchdog",
            "-",
            Status.ASSUMED,
        )
    )
    return rows


# }}}

# vim: foldmethod=marker
