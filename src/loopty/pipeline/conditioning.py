"""Scale cliffs between the stages of a pipeline, and their removal.

A cliff is a place where a producer's table is tiny and its consumer's table is
huge, or the reverse: the buffer between them holds numbers that are out of
proportion for no reason. ``Pipeline.audit_conditioning`` finds cliffs, and
``Pipeline.equilibrate_edges`` moves powers of two from one table to the other.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from lanky.ledger import Fact, Status, fact_id

from loopty.pipeline import edge_scales
from loopty.pipeline.edge_scales import Unscalable
from loopty.pipeline.stage_rewrites import label, source_term, with_stages, with_term
from loopty.pipeline.value_ranges import Leaves, Ranges, power_text, ranges_of

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.pipeline.arena import Pipeline, _FlatStage

__all__ = ["PipelineConditioning", "ScaleEdge"]


@dataclass(frozen=True)
class ScaleEdge:
    """How far a producer's and a consumer's tables are apart at one buffer axis."""

    buffer: str
    axis: int
    producers: tuple[str, ...]
    consumers: tuple[str, ...]
    #: The index along the axis where the two are farthest apart.
    index: int
    #: The largest entries there, of the producers' and the consumers' tables.
    made: float
    used: float
    #: ``log2`` of how many times one is the other.
    apart: float
    #: Why the buffer cannot be scaled, or ``""``.
    why_not: str = ""

    def __str__(self) -> str:
        return (
            f"{self.buffer}, from {', '.join(self.producers)} to "
            f"{', '.join(self.consumers)}: at index {self.index} of axis {self.axis} "
            f"the producer's table has {self.made:.1e} and the consumer's "
            f"{self.used:.1e}, a factor {power_text(self.apart)} apart"
        )


@dataclass(frozen=True)
class PipelineConditioning:
    """What ``audit_conditioning`` found, or what ``equilibrate_edges`` did."""

    name: str
    stages: Mapping[str, Any]
    edges: tuple[ScaleEdge, ...]
    threshold: float
    #: Results that may be subnormal or too large, given ``magnitudes``.
    leaves: tuple[Leaves, ...] = ()
    #: What has no bound; empty means that every result was bounded.
    unknown: tuple[str, ...] = ()
    #: The cliffs that ``equilibrate_edges`` scaled, as they were.
    scaled: tuple[ScaleEdge, ...] = ()
    #: The powers of two, by buffer and axis.
    powers: Mapping[tuple[str, int], np.ndarray] = field(default_factory=dict)
    facts: tuple[Fact, ...] = ()
    #: Whether both pipelines were shown to compute the same bits.
    same_bits: bool = False

    @property
    def cliffs(self) -> tuple[ScaleEdge, ...]:
        """The edges that are farther apart than the threshold."""
        return tuple(e for e in self.edges if e.apart > math.log2(self.threshold))

    @property
    def ok(self) -> bool:
        """No cliff, no result out of range, and no complaint about a table."""
        return not self.cliffs and not self.leaves and all(
            report.ok for report in self.stages.values()
        )

    def summary(self) -> str:
        lines = [f"{self.name}: {len(self.cliffs) or 'no'} scale cliff"
                 f"{'' if len(self.cliffs) == 1 else 's'}"]
        for edge in self.cliffs:
            lines.append(f"  {edge}")
            lines.append(
                f"    it cannot be moved: {edge.why_not}" if edge.why_not
                else "    equilibrate_edges() divides the difference between the two"
            )
        for edge in self.scaled:
            lines.append(f"  scaled: {edge}")
        for stage, report in self.stages.items():
            lines += [f"  {stage}: {text}" for text in report.errors]
        lines += [f"  {leaf}" for leaf in self.leaves]
        if self.scaled:
            lines.append(f"  {self._promise()}")
        elif self.unknown:
            lines.append(f"  not judged: {'; '.join(self.unknown)}")
        return "\n".join(lines)

    __str__ = summary

    def _promise(self) -> str:
        if self.same_bits:
            return "the results are the same bits as before"
        if self.unknown:
            return (
                "assumed: no product or sum overflows or is subnormal. Then the "
                "results are the same bits as before. Not known: "
                + "; ".join(self.unknown)
            )
        return (
            "a result was subnormal or too large before, so the numbers may "
            "differ from the old ones, by the digits that those lost"
        )


# {{{ reading a pipeline


def _users(pipeline: Pipeline, buffer: str) -> list[tuple[_FlatStage, frozenset[str]]]:
    """The stages that use ``buffer``, each with its parameters for it."""
    from loopty.pipeline.arena import _binding_target

    found = []
    for flat in pipeline._flat_stages:
        params = frozenset(
            name for name, binding in flat.resolved_args.items()
            if _binding_target(binding)[0] == buffer
        )
        if params and buffer in flat.read_buffers | flat.written_buffers:
            found.append((flat, params))
    return found


@dataclass(frozen=True)
class _Plan:
    edge: ScaleEdge
    #: The largest table entry of each side, along the axis; 0 for no entry.
    made: np.ndarray
    used: np.ndarray
    #: For each stage, its parameters for the buffer.
    params: Mapping[int, frozenset[str]]
    #: The powers each table can take, by index along the axis.
    room: tuple[np.ndarray, np.ndarray]


def _reason(pipeline: Pipeline, buffer: str, users: Sequence) -> str:
    """Why nobody may change what ``buffer`` holds, or ``""``."""
    if buffer in pipeline.outputs:
        return f"{buffer} is an output, and the caller would get the scaled values"
    if buffer in pipeline.inputs:
        return f"{buffer} is an input, and the caller fills it"
    for flat, params in users:
        for name in sorted(params):
            if not isinstance(flat.resolved_args[name], str):
                return (
                    f"{label(flat.stage)} uses {buffer} through a "
                    f"{type(flat.resolved_args[name]).__name__}"
                )
    return ""


def _plan(pipeline: Pipeline, buffer: str, axis: int, users: Sequence) -> _Plan | None:
    """What the tables at one axis say, or ``None`` where one side has none."""
    why = _reason(pipeline, buffer, users)
    near: dict[int, list[tuple[Term, str, int, str]]] = {1: [], -1: []}
    room = []
    for flat, params in users:
        name = label(flat.stage)
        try:
            term = source_term(flat.stage)
        except TypeError as error:
            term, why = flat.term, why or str(error)
        if not why:
            try:
                _stmts, markers = edge_scales.marked(term, params, buffer, axis)
            except Unscalable as refusal:
                why = f"in {name}, {refusal}"
            else:
                room.append((term, tuple(markers.values())))
                for absorber in markers.values():
                    for at, sign in absorber.axes:
                        near[sign].append((term, absorber.table, at, name))
    if why:
        near, room = {1: [], -1: []}, []
        for flat, params in users:
            for sign, tables in edge_scales.beside(flat.term, params, axis).items():
                near[sign] += [
                    (flat.term, table, at, label(flat.stage)) for table, at in tables
                ]
    if not near[1] or not near[-1]:
        return None
    size = max(
        dict(term.tables)[table].shape[at]
        for side in near.values() for term, table, at, _name in side
    )
    largest = {}
    for sign, side in near.items():
        largest[sign] = np.zeros(size)
        for term, table, at, _name in side:
            here = edge_scales.sizes_at(dict(term.tables)[table].values, at)
            largest[sign][: len(here)] = np.maximum(largest[sign][: len(here)], here)
    made, used = largest[1], largest[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        apart = np.where(
            (made > 0) & (used > 0), np.abs(np.log2(used) - np.log2(made)), 0.0
        )
    index = int(np.argmax(apart))
    low, high = np.full(size, -4000), np.full(size, 4000)
    for term, absorbers in room:
        least, most = edge_scales.shifts(dict(term.tables), absorbers, size)
        low, high = np.maximum(low, least), np.minimum(high, most)
    edge = ScaleEdge(
        buffer, axis,
        tuple(dict.fromkeys(name for *_rest, name in near[1])),
        tuple(dict.fromkeys(name for *_rest, name in near[-1])),
        index, float(made[index]), float(used[index]), float(apart[index]), why,
    )
    return _Plan(
        edge, made, used, {flat.index: params for flat, params in users}, (low, high)
    )


def _plans(pipeline: Pipeline) -> list[_Plan]:
    """Every buffer that one stage writes and one reads, at its worst axis."""
    found = []
    for buffer in pipeline.buffer_specs:
        users = _users(pipeline, buffer)
        if not any(buffer in f.written_buffers for f, _ in users) or not any(
            buffer in f.read_buffers for f, _ in users
        ):
            continue
        ranks = {
            f.term.array_types[name].ndim for f, names in users for name in names
        }
        if len(ranks) != 1:  # a view of another rank: the axes do not match up
            continue
        plans = [
            plan for axis in range(ranks.pop())
            if (plan := _plan(pipeline, buffer, axis, users)) is not None
        ]
        if plans:
            found.append(max(plans, key=lambda plan: plan.edge.apart))
    return found


def _tables(pipeline: Pipeline) -> dict[str, Any]:
    """``check_conditioning`` of each stage's tables, each in its own type."""
    from loopty.verify.precision import check_conditioning

    out: dict[str, Any] = {}
    for flat in pipeline._flat_stages:
        tables = {n: t for n, t in flat.term.tables if t.dtype.kind in "fc"}
        if not tables:
            continue
        name, count = label(flat.stage), 1
        while name in out:
            count += 1
            name = f"{label(flat.stage)} ({count})"
        out[name] = check_conditioning(tables, name=name, compute_svd_cond=False)
    return out


def _judged(
    pipeline: Pipeline, magnitudes: Any, sizes: Mapping[str, int] | None
) -> Ranges:
    return ranges_of(
        pipeline, dict(magnitudes or {}), {**pipeline.size_hints, **dict(sizes or {})}
    )


def _threshold(value: float) -> float:
    if not (isinstance(value, int | float) and 1 <= value < math.inf):
        raise ValueError(
            f"threshold={value!r}: write how many times one table may be the other, "
            "such as 1e8"
        )
    return float(value)


# }}}


def audit(
    pipeline: Pipeline,
    *,
    threshold: float = 1e8,
    magnitudes: Mapping[str, tuple[float, float]] | None = None,
    sizes: Mapping[str, int] | None = None,
) -> PipelineConditioning:
    """See :meth:`loopty.Pipeline.audit_conditioning`."""
    found = _judged(pipeline, magnitudes, sizes)
    return PipelineConditioning(
        pipeline.name, _tables(pipeline),
        tuple(plan.edge for plan in _plans(pipeline)), _threshold(threshold),
        leaves=found.leaves, unknown=found.unknown,
    )


def _powers(plan: _Plan) -> np.ndarray:
    """``k`` with ``2**k[j]`` times the buffer, which both tables can hold exactly."""
    from loopty.derive.accuracy import equilibrate_operator_pair

    both = (plan.made > 0) & (plan.used > 0)
    # The largest entry stands for its slice: the tables may be large.
    balanced = equilibrate_operator_pair(
        np.where(both, plan.used, 1.0)[None, :],
        np.where(both, plan.made, 1.0)[:, None],
        norm="linf", name=plan.edge.buffer,
    )
    wanted = np.where(both, np.round(np.log2(balanced.inv_scale)), 0).astype(np.int64)
    return np.clip(wanted, *plan.room)


def _scaled(pipeline: Pipeline, plan: _Plan, powers: np.ndarray) -> Pipeline:
    """``pipeline`` with one buffer scaled, each kernel checked against the old one."""
    from loopty.schedule.helpers import IllegalCast

    stages = {}
    for index, params in plan.params.items():
        flat = pipeline._flat_stages[index]
        old = source_term(flat.stage)
        new, claims = edge_scales.rewrite(
            old, params, plan.edge.buffer, plan.edge.axis, powers
        )
        try:
            edge_scales.check(old, new, params, plan.edge.axis, powers, claims)
        except Unscalable as why:
            raise IllegalCast(
                f"equilibrate_edges cannot scale {plan.edge.buffer}: in "
                f"{label(flat.stage)}, {why}"
            ) from None
        stages[index] = with_term(flat.stage, new, "equilibrate_edges")
    return with_stages(pipeline, stages)


def _worse(before: Ranges, after: Ranges, stages: set[int]) -> Leaves | None:
    """A result of a changed stage that is farther out of range than it was."""
    sides = []
    for ranges in (before, after):
        found: dict[tuple[int, str, bool], list[Leaves]] = {}
        for leaf in ranges.leaves:
            if leaf.index in stages:
                key = (leaf.index, leaf.statement, leaf.large)
                found.setdefault(key, []).append(leaf)
        for leaves in found.values():
            leaves.sort(key=lambda leaf: -abs(leaf.exponent))
        sides.append(found)
    was, now = sides
    for key, leaves in now.items():
        old = was.get(key, [])
        for at, leaf in enumerate(leaves):
            farther = at >= len(old) or (
                abs(leaf.exponent) - abs(old[at].exponent) > 1e-3
            )
            if farther:
                return leaf
    return None


def equilibrate(
    pipeline: Pipeline,
    *,
    threshold: float = 1e8,
    buffers: Sequence[str] | None = None,
    magnitudes: Mapping[str, tuple[float, float]] | None = None,
    sizes: Mapping[str, int] | None = None,
    radix2: bool = True,
) -> Pipeline:
    """See :meth:`loopty.Pipeline.equilibrate_edges`."""
    from loopty.schedule.helpers import IllegalCast

    if not radix2:
        raise ValueError(
            "equilibrate_edges scales by powers of two only: any other factor "
            "rounds every entry of a table. Leave radix2 out"
        )
    limit = math.log2(_threshold(threshold))
    plans = {plan.edge.buffer: plan for plan in _plans(pipeline)}
    if buffers is not None:
        for name in buffers:
            if name not in plans:
                raise ValueError(
                    f"no table of a producer meets one of a consumer at {name!r}; "
                    f"they do at {', '.join(plans) or 'no buffer'}"
                )
    before = _judged(pipeline, magnitudes, sizes)
    out = pipeline
    scaled, facts, all_powers, touched = [], [], {}, set()
    for name in plans if buffers is None else buffers:
        # An edge before this one may have changed a table that it shares.
        plan = next(p for p in _plans(out) if p.edge.buffer == name)
        edge = plan.edge
        if edge.apart <= limit:
            continue
        if edge.why_not:
            others = [n for n, p in plans.items() if n != name and not p.edge.why_not
                      and p.edge.apart > limit]
            raise IllegalCast(
                f"equilibrate_edges cannot scale {edge.buffer}: {edge.why_not}",
                fix=f"Pass buffers={others!r} to scale the others only." if others
                else f"Raise threshold above {power_text(edge.apart)} to leave it.",
            )
        powers = _powers(plan)
        if not powers.any():
            continue
        out = _scaled(out, plan, powers)
        scaled.append(edge)
        all_powers[edge.buffer, edge.axis] = powers
        touched |= set(plan.params)
        facts.append(Fact(
            id=fact_id("edge-scale", pipeline.name, detail=edge.buffer),
            kind="edge-scale",
            statement=(
                f"every write of {edge.buffer} stores 2**k times the old value, and "
                "every read is multiplied by a table that is 2**-k times the old one"
            ),
            status=Status.DECIDED,
            decided_by="isl and a comparison of the entries",
            provenance={"axis": edge.axis, "powers": powers.tolist()},
            owner=pipeline.name,
        ))
    if not scaled:
        return pipeline
    after = _judged(out, magnitudes, sizes)
    leaf = _worse(before, after, touched)
    if leaf is not None:
        raise IllegalCast(
            f"equilibrate_edges would push a result out of range: {leaf}",
            fix="Leave this buffer out with buffers=[...], or compute in float64.",
        )
    if after.unknown:
        facts.append(Fact(
            id=fact_id("assumption", pipeline.name, detail="edge-scale"),
            kind="assumption",
            statement=(
                f"no product or sum of {pipeline.name} overflows or is subnormal, "
                "before or after the scaling"
            ),
            status=Status.ASSUMED,
            provenance={"unknown": list(after.unknown)},
            owner=pipeline.name,
        ))
    here = [e for e in (*before.leaves, *after.leaves) if e.index in touched]
    out._conditioning = PipelineConditioning(
        pipeline.name, _tables(out), tuple(plan.edge for plan in _plans(out)),
        threshold,
        leaves=tuple(e for e in after.leaves if e.index in touched),
        unknown=after.unknown, scaled=tuple(scaled), powers=all_powers,
        facts=tuple(facts), same_bits=not here and not after.unknown,
    )
    return out


