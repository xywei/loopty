"""Certificate data structures: Place, Image, Reason, Seen, Move, Certificate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from loopty.ir.lean_program import LeanProgram, _quoted
from loopty.schedule.certificate.reader import _read, _said, _sites

#: Lean's count of steps for each definition and theorem of a certificate. It stops at
#: the same place on every machine. Lean's kernel, which checks the finished proof,
#: counts none, so the seconds ``certify`` allows stay as a guard.
HEARTBEATS = 4_000_000


class NoRule(ValueError):
    """A step that no theorem covers yet, with the part that stops it."""


# {{{ the certificate


@dataclass(frozen=True)
class Place:
    """The old assignment that a new one runs, and the old loops there.

    ``site`` counts the assignments of the old program as they are written, and
    ``loops`` has Lean expressions in the sizes and the new loops.
    """

    site: int
    loops: tuple[str, ...]


@dataclass(frozen=True)
class Image:
    """Where the instances of an old assignment run now, where ``when`` holds."""

    when: str
    site: int
    loops: tuple[str, ...]


@dataclass(frozen=True)
class Reason:
    """Why two new assignments keep the order of their uses of ``array``.

    One of ``levels`` decides it, counted in the time of an instance: a position
    in a sequence, or the value of a loop. With none, the two never need an order.
    """

    first: int
    second: int
    array: str
    levels: tuple[int, ...]


@dataclass(frozen=True)
class Seen:
    """The assignments that store what an old one reads, by the count of its reads."""

    site: int
    read: int
    images: tuple[Image, ...]


@dataclass(frozen=True)
class Move:
    """A sum in the scratch array ``name`` that is added up in ``array`` instead, where
    it was stored. With ``exact`` that regroups it."""

    name: str
    array: str
    exact: bool


@dataclass(frozen=True)
class Certificate:
    """What one step says of two programs, for every size that ``given`` allows.

    The maps are quasi-affine: ``places`` has the old instance of each new
    assignment, and ``images`` the new instances of each old one, a case for each
    piece. ``reasons`` has every pair of assignments that have to keep their order at
    a cell in common.

    Before the order changes, the old program loses the assignments with the labels
    ``gone``, which store into the scratch arrays ``fills``, and the sums of ``moves``
    are added up where they are stored. Assignments are counted after that, except in
    ``seen``. The terms of the sums in ``sums`` are added in another order.
    """

    step: str
    source: LeanProgram
    target: LeanProgram
    given: str
    places: tuple[Place, ...]
    images: tuple[tuple[Image, ...], ...]
    reasons: tuple[Reason, ...]
    gone: tuple[int, ...] = ()
    fills: tuple[str, ...] = ()
    seen: tuple[Seen, ...] = ()
    moves: tuple[Move, ...] = ()
    sums: tuple[str, ...] = ()
    atomic: tuple[str, ...] = ()

    @property
    def exact(self) -> tuple[str, ...]:
        """The arrays whose sums have to be exact for the claim to hold."""
        moved = [x.array for x in self.moves if x.exact]
        return tuple(dict.fromkeys([*moved, *self.sums, *self.atomic]))

    def lean(self) -> str:
        """The programs, the certificate and the theorem, as a Lean file."""
        places = [f"⟨{p.site}, [{', '.join(p.loops)}]⟩" for p in self.places]

        def cases(images: Sequence[Image]) -> str:
            return "[" + ", ".join(
                f"⟨{x.when}, {x.site}, [{', '.join(x.loops)}]⟩" for x in images
            ) + "]"

        images = [cases(each) for each in self.images]
        reasons = [
            f"⟨{r.first}, {r.second}, {_quoted(r.array)}, {list(r.levels)}⟩"
            for r in self.reasons
        ]
        seen = [f"⟨{x.site}, {x.read}, {cases(x.images)}⟩" for x in self.seen]
        moves = [
            f"⟨{_quoted(x.name)}, {_quoted(x.array)}, {str(x.exact).lower()}⟩"
            for x in self.moves
        ]
        n = len(self.source.sizes)
        changed = [
            *([f"  gone := {list(self.gone)}",
               f"  fills := [{', '.join(map(_quoted, self.fills))}]",
               f"  seen := [{_lines(seen)}]"] if self.gone else []),
            *([f"  moves := [{_lines(moves)}]"] if moves else []),
            *([f"  sums := [{', '.join(map(_quoted, self.sums))}]"]
              if self.sums else []),
            *([f"  atomic := [{', '.join(map(_quoted, self.atomic))}]"]
              if self.atomic else []),
        ]
        allowed = "    (allowed : certificate.Allows I)" if changed else "   "
        return "\n".join([
            "import Certify",
            "open Loopty",
            f"set_option maxHeartbeats {HEARTBEATS}",
            f"/-- Sizes: {', '.join(self.source.sizes)}. -/",
            f"def source : Code :=\n{self.source.code}",
            f"def target : Code :=\n{self.target.code}",
            "def certificate : Certificate where",
            f"  sizes := {n}",
            f"  given := {self.given}",
            f"  origins := [{_lines(places)}]",
            f"  images := [{_lines(images)}]",
            f"  reasons := [{_lines(reasons)}]",
            *changed,
            "theorem proved : AllOpen (certificate.obligations source target) := by",
            "  certify",
            "theorem same_memory {e : Env} (sizes : e.length = certificate.sizes)",
            "    (given : certificate.given.eval e = true) {V : Type} (I : Interp V)",
            f"{allowed} {{l : List (Time × Event)}} (runs : Linearisation target e l)",
            *([
                "    (m : Mem V) :",
                "    Mem.Same certificate.scratch (runAll I l m)",
                "      (source.exec I e m) :=",
                "  Certificate.same_memory_but (holds_of_open proved) sizes given I",
                "    allowed runs m",
            ] if changed else [
                "    (m : Mem V) : runAll I l m = source.exec I e m :=",
                "  Certificate.same_memory (holds_of_open proved) sizes given",
                "    (by decide) I runs m",
            ]),
            "#print axioms same_memory",
            "",
        ])

    def __str__(self) -> str:
        """The maps and the reasons, in words."""
        sizes = self.source.sizes
        old, new = dict(self.source.loops), dict(self.target.loops)
        sites = _sites(self.target)
        said = [self.step]

        def name(k: int) -> str:
            label = sites[k].label
            stmt, role = self.source.statements[label]
            return stmt if role == "store" else f"{stmt} ({role})"

        for label in self.gone:
            stmt = self.source.statements[label][0]
            said.append(f"  {stmt} is left out: no read sees what it stores")
        for move in self.moves:
            said.append(f"  the sum in {move.array} is added up where it is stored")
        for array in self.sums:
            said.append(f"  the terms of the sum in {array} may take any order")
        for array in self.atomic:
            said.append(
                f"  updates to the sum in {array} are atomic and may run in parallel"
            )
        for k, place in enumerate(self.places):
            label = sites[k].label
            names = (*sizes, *new[label])
            at = ", ".join(
                f"{loop} = {_said(_read(value), names)}"
                for loop, value in zip(old[label], place.loops, strict=True)
            )
            said.append(f"  {name(k)} at {at or 'its one instance'}")
        for reason in self.reasons:
            pair = f"{name(reason.first)}, then {name(reason.second)}"
            by = [
                _said(time[1], (*sizes, *new[sites[reason.first].label]))
                if time[1][0] == "var" else "their place in the text"
                for time in (sites[reason.first].time[k] for k in reason.levels)
            ]
            said.append(f"  {reason.array}: {pair}: " + (
                f"kept by {', '.join(by)}" if by else "never the same cell"
            ))
        return "\n".join(said)


def _lines(parts: Sequence[str]) -> str:
    return "" if not parts else "\n    " + ",\n    ".join(parts)

