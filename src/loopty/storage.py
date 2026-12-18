"""Experimental scoped storage plans; lowering support is deliberately explicit.

A Stage is a residence of a logical value, not a new source array. Plans are
bound to a schedule snapshot and validate handles when constructed. The current
released backend realizes the single-window subset; richer requests can be
inspected but cannot silently degrade to contraction.

A value may also be a part of a statement's value, which lives nowhere until
a stage gives it one (:meth:`loopty.schedule.Schedule.part`). An unscoped
stage precomputes a table. A stage at a shared prefix of the table and
consumer loops fuses the fill there and contracts the table to a window.
For an input read, a global source stage names the existing residence and
a scoped private or OpenCL local stage copies it into a window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loopty.handles import Call, Expression
from loopty.transfers import Space
from loopty.window import Placement, placement_of


class UnsupportedStoragePlan(ValueError):
    """A valid request whose lowering is not implemented on this backend."""


@dataclass(frozen=True, eq=False)
class Stage:
    name: str
    value: Any
    uses: tuple[Call, ...] | None
    at: tuple[Any, ...]
    per: tuple[Any, ...]
    memory: str | Space
    reuse_over: tuple[Any, ...]
    source: Stage | None
    placement: Placement | None
    registers: bool | None
    _owner: object = field(repr=False)
    pad: int | tuple[int, ...] = 0

    def __repr__(self) -> str:
        return f"{self.value!r}.storage.{self.name}"


class StoragePlan:
    """A builder scoped to one value and one unchanged schedule snapshot.

    Constructing or inspecting a plan never changes the schedule. Applying a
    supported plan returns another schedule; an invalid or unsupported plan
    leaves both the source and the builder available for correction.
    """

    def __init__(self, schedule: Any, value: Any):
        from loopty.precompute import Part

        self._part = value if isinstance(value, Part) else None
        if self._part is not None:
            if self._part.schedule is not schedule:
                raise ValueError(
                    "the part belongs to a different schedule snapshot; take it "
                    "again with schedule.part(...)"
                )
            self._array = None
        else:
            self._array = schedule._array(value, "storage")
        self._schedule = schedule
        self._value = value
        self._owner = object()
        self._stages: list[Stage] = []
        self._routes: dict[Call, Stage] = {}

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages)

    @property
    def rank(self) -> int:
        """Number of logical indices before placement."""
        if self._part is not None:
            return len(self._part.over)
        typ = self._schedule.term.array_types[self._array]
        return len(typ.axes) if typ.domain is None else typ.domain.ndim

    def _member(self, stage: Stage) -> None:
        if not isinstance(stage, Stage) or stage._owner is not self._owner:
            raise ValueError("the storage stage belongs to another plan")
        if not any(stage is member for member in self._stages):
            raise ValueError("the storage stage is not a declared member of this plan")

    def _uses(self, uses: Any) -> tuple[Call, ...] | None:
        if uses is None:
            return None
        found = (uses,) if isinstance(uses, Call) else tuple(uses)
        if not found:
            raise ValueError("uses must name a consumer, or be None for all consumers")
        for use in found:
            if not isinstance(use, Call):
                raise TypeError(
                    "uses takes scoped call handles, not names or internal IDs"
                )
            self._schedule._own(use, "storage uses")
        if len(set(found)) != len(found):
            raise ValueError("a consumer was selected more than once")
        return found

    def _coordinates(self, handles: Any, label: str) -> tuple[tuple, frozenset[str]]:
        handles = tuple(handles)
        resolved = [self._schedule._loop(h, f"storage {label}") for h in handles]
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"storage {label} names the same resolved loop twice")
        return handles, frozenset(resolved)

    def stage(
        self,
        *,
        name: str,
        uses: Any = None,
        at: tuple = (),
        per: tuple = (),
        memory: str | Space = "auto",
        reuse_over: tuple = (),
        source: Stage | None = None,
        placement: Any = None,
        registers: bool | None = None,
        pad: int | tuple[int, ...] = 0,
    ) -> Stage:
        """Declare a stage; memory and sharing do not imply backend support.

        ``uses`` requests a footprint. :meth:`serve` selects the stage supplying
        those uses; an intermediate stage may instead supply another stage.
        ``auto`` retains current contraction's target-dependent memory choice.
        A single ``private`` stage gives every work item its own storage.
        For a part, ``at=(i,)`` requests a window filled per iteration of i.
        Its placement takes one index per axis of the part, including i.
        For a selected input read, a global stage can serve as the explicit
        source of that window. Its name labels the existing input.
        OpenCL `local` storage belongs to a work group. Pass a Space for
        an external adapter using loopty.transfers.transfers.
        """
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("a stage name must be a Python identifier")
        if any(s.name == name for s in self._stages):
            raise ValueError(f"storage stage {name!r} is already declared")
        if not isinstance(memory, Space) and memory not in {
            "auto",
            "global",
            "local",
            "private",
        }:
            raise ValueError("memory must be auto, global, local, private or a Space")
        if registers is not None and not isinstance(registers, bool):
            raise TypeError("registers must be True, False, or None")
        if source is not None:
            self._member(source)
        at, contexts = self._coordinates(at, "at")
        per, owners = self._coordinates(per, "per")
        reuse_over, reuse = self._coordinates(reuse_over, "reuse_over")
        if not owners <= contexts or not reuse <= contexts:
            raise ValueError("per and reuse_over must name coordinates in at")
        if owners & reuse:
            raise ValueError(
                "a coordinate cannot both distinguish owners and reuse storage"
            )
        uses = self._uses(uses)
        placed = None
        if placement is not None:
            if self._part is not None:
                if not at:
                    raise ValueError(
                        "a placement needs a window of the table. Give at= the "
                        "outer loops shared by the part and its reader"
                    )
                array = name
            else:
                array = self._array
            placed = placement_of(placement, self.rank, array, f"storage stage {name}")
        stage = Stage(
            name,
            self._value,
            uses,
            at,
            per,
            memory,
            reuse_over,
            source,
            placed,
            registers,
            self._owner,
            pad=pad,
        )
        self._stages.append(stage)
        return stage

    def serve(self, uses: Any, *, from_: Stage) -> None:
        self._member(from_)
        selected = self._uses(uses)
        if selected is None:
            raise ValueError("serve names explicit consumer calls")
        if from_.uses is not None and not set(selected) <= set(from_.uses):
            raise ValueError("the stage did not request a footprint for this consumer")
        if any(
            use in self._routes and self._routes[use] is not from_ for use in selected
        ):
            raise ValueError("a consumer already has a different supplying stage")
        self._routes.update(dict.fromkeys(selected, from_))

    def inspect(self) -> dict[str, Any]:
        """Requested controls only: no inferred footprint or proof is fabricated."""
        return {
            "value": repr(self._value),
            "stages": [
                {
                    "name": s.name,
                    "memory": s.memory
                    if isinstance(s.memory, str)
                    else {
                        "name": s.memory.name,
                        "scope": s.memory.scope,
                        "capacity": s.memory.capacity,
                    },
                    "registers": s.registers,
                    "source": None if s.source is None else s.source.name,
                    "uses": None if s.uses is None else [repr(u) for u in s.uses],
                    "at": [repr(h) for h in s.at],
                    "per": [repr(h) for h in s.per],
                    "reuse_over": [repr(h) for h in s.reuse_over],
                    "placement": None if s.placement is None else str(s.placement),
                }
                for s in self._stages
            ],
            "routes": {repr(use): stage.name for use, stage in self._routes.items()},
            "lowering_limit": self._limit(),
        }

    def _coverage(self, stage: Stage) -> str | None:
        """The released single-window rewrite serves every source read."""
        from loopty.flow import statement_accesses
        from loopty.handles import _call_statements

        if self._schedule.substituted:
            return "routed stages need the consumer scopes of substituted reads"
        term = self._schedule.term
        readers = {
            stmt.id
            for stmt in (*term.stmts, *term.evaluations)
            if any(
                array == self._array and mode == "read"
                for array, _, mode, _, _ in statement_accesses(stmt, term)
            )
        }
        routed = set(self._routes)
        if stage.uses is not None and routed != set(stage.uses):
            return f"stage {stage.name} needs an explicit route for each consumer"
        covered = set()
        for use in routed:
            selected = readers & _call_statements(term, use._labels)
            if not selected:
                return f"{use!r} reads no {self._array} for stage {stage.name}"
            if covered & selected:
                return (
                    f"overlapping consumer scopes route a read of {self._array} twice"
                )
            covered.update(selected)
        missing = sorted(readers - covered)
        if missing:
            sites = ", ".join(missing)
            return f"stage {stage.name} leaves {self._array} unrouted at {sites}"
        return None

    def _limit(self) -> str | None:
        for stage in self._stages:
            if isinstance(stage.memory, Space):
                return "custom spaces require an external transfer adapter"
            if self._local(stage) and stage.registers:
                return "a scratchpad cannot use private shift registers"
        if self._part is not None:
            return self._part_limit()
        if len(self._stages) == 2:
            source, stage = self._stages
            if (
                stage.source is source
                and source.memory == "global"
                and not source.at
                and source.uses is None
                and source.registers is None
            ):
                pass
            else:
                return (
                    "the released backend currently lowers exactly one window stage"
                )
        elif len(self._stages) == 1:
            stage = self._stages[0]
        else:
            return "the released backend currently lowers exactly one window stage"
        if (
            (len(self._stages) == 1 and stage.source is not None)
            or stage.at
            or stage.per
            or stage.reuse_over
        ):
            return "explicit fill contexts and storage owners need a richer backend"
        if stage.uses is not None or self._routes:
            missing = self._coverage(stage)
            if missing is not None:
                return missing
        if self._local(stage):
            return None
        if stage.memory not in {"auto", "private"}:
            return "explicit memory placement is not yet implemented for storage plans"
        return None

    def _local(self, stage: Stage) -> bool:
        return stage.memory == "local" and self._schedule.target in ("opencl", "cuda")

    def _part_limit(self) -> str | None:
        """What a part's plan asks that a table cannot give, or ``None``."""
        if len(self._stages) == 2:
            source, stage = self._stages
            where = self._part.where
            if stage.source is not source:
                return "connect the destination to its input with source="
            if (
                not isinstance(where, Expression)
                or where.function is not None
                or where.reading.name not in dict(self._schedule.term.params)
            ):
                return "a source stage requires a selected input read, e.g. y.read(x)"
            if (
                source.memory != "global"
                or source.at
                or source.uses is not None
                or source.registers is not None
            ):
                return "the input already lives in an unscoped global stage"
            if (stage.memory != "private" and not self._local(stage)) or not stage.at:
                return "use a private destination with at=, or OpenCL local storage"
        elif len(self._stages) == 1:
            stage = self._stages[0]
        else:
            return "a part needs one destination and at most one source stage"
        if stage.per or stage.reuse_over:
            return "explicit storage owners and reuse axes need a richer backend"
        if stage.uses is not None or self._routes:
            return "a table is read by the statement it was taken from, unrouted"
        if not stage.at:
            if stage.memory not in {"auto", "global"}:
                return (
                    "an unscoped table lives in global memory. Give at= the "
                    "outer loops shared by the part and its reader for a window"
                )
            if stage.registers is not None:
                return "registers needs a window. Give a fill context with at="
            return None

        from loopty.precompute import statement_of

        if stage.memory not in {"auto", "private"} and not self._local(stage):
            return "a scoped table window supports memory='auto' or 'private'"
        if (
            stage.name.startswith("_")
            or stage.name in vars(self._schedule)
            or hasattr(type(self._schedule), stage.name)
        ):
            return f"{stage.name!r} is unavailable as a public table name"
        depth = len(stage.at)
        if self._part.over[:depth] != stage.at:
            return "at must be an ordered prefix of the part's over axes"
        where = self._part.where
        array = self._schedule._part_array(where, "storage")
        reader = statement_of(self._schedule.term, array, "storage", repr(where))
        if tuple(h.binder.name for h in stage.at) != reader.inames[:depth]:
            return f"at must be an ordered prefix of the loops writing {where!r}"
        return None

    def apply(self, schedule: Any) -> Any:
        if schedule is not self._schedule:
            raise ValueError(
                "storage plan belongs to a different schedule snapshot; rebuild it"
            )
        reason = self._limit()
        if reason is not None:
            raise UnsupportedStoragePlan(reason)
        return self._apply_unchecked(schedule)

    def _apply_unchecked(self, schedule: Any) -> Any:
        # The optional source is the existing input selected by the part.
        # Only the destination needs allocation and a fill.
        stage = self._stages[-1]
        value = self._value
        if self._part is not None:
            pre_kwargs: dict[str, Any] = {
                "over": self._part.over,
                "name": stage.name,
            }
            if getattr(self._part, "allow_redundant", False):
                pre_kwargs["_allow_redundant"] = True
            schedule = schedule.precompute(self._part.where, **pre_kwargs)
            if not stage.at:
                return schedule
            # Fuse includes every outer loop. The prefix check above ensures
            # this introduces precisely the requested fill context.
            value = getattr(schedule, stage.name)
            inner = stage.at[-1]
            fill = getattr(value.loops, inner.binder.binder)
            schedule = schedule.fuse(fill, inner)
        return schedule.contract(
            value,
            stage.placement,
            registers=stage.registers,
            memory=stage.memory,
            pad=stage.pad,
        )
