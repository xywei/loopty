"""A schedule as a statement about every size, which Lean checks.

A step of a schedule says where each new instance comes from
(:class:`~loopty.schedule.rewrites.Rewrite`). From that record alone,
:func:`written` makes a :class:`Certificate`: both programs in the syntax of
``verified/Program.lean``, the map from new to old instances and back, and for
each pair of statements that share an array the loops that keep its order. isl
finds the maps and the loops. ``verified/Certificate.lean`` turns all of it into
linear statements about integers with the sizes left open, and proves that they
are enough. Lean's ``omega`` has to prove each one, so a wrong proposal of isl is
refused, not believed.

:func:`certify` does this for a schedule, one step after another. A step no rule
covers is *not certified*, by name. ``docs/lean-meaning.md`` says what this rests
on: that the programs written here are the kernel and its schedule, and that the
generated code runs the schedule.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import islpy as isl

from loopty.ir.lean_program import (
    LeanProgram,
    NotExpressible,
    Placed,
    _constraints,
    _Export,
    _ix,
    _joined,
    _membership,
    _of_aff,
    _quoted,
    export,
)
from loopty.schedule.rewrites import Added, Origin, Rewrite, evidence_of

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term
    from loopty.schedule import Schedule

__all__ = [
    "Certificate",
    "Certified",
    "Image",
    "Move",
    "NoRule",
    "Place",
    "Reason",
    "RoundingBound",
    "Seen",
    "Verdict",
    "certify",
    "check",
    "written",
]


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
            "set_option maxHeartbeats 0",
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


# }}}


# {{{ reading a program


#: A Lean term: a constructor with its arguments, a list, a string or an integer.
_Node = Any

_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[()\[\]⟨⟩,]|[^\s()\[\]⟨⟩,"]+')


def _read(text: str) -> _Node:
    """The Lean text of a program or an expression, as nested tuples and lists."""
    tokens = _TOKEN.findall(text)
    at = 0

    def node() -> _Node:
        nonlocal at
        token = tokens[at]
        at += 1
        if token in ("[", "⟨"):
            close = "]" if token == "[" else "⟩"
            out = []
            while tokens[at] != close:
                if tokens[at] == ",":
                    at += 1
                out.append(node())
            at += 1
            return out
        if token == "(":
            parts = []
            while tokens[at] != ")":
                parts.append(node())
            at += 1
            return parts[0] if len(parts) == 1 else tuple(parts)
        if token[0] == '"':
            return token
        if token[0] == ".":
            return token[1:]
        if token in ("true", "false"):
            return token == "true"
        return int(token)

    return node()


@dataclass(frozen=True)
class _Site:
    """An assignment and what is around it, as ``Site`` of ``Certificate.lean`` has it
    but for the ends of loops that a guard says again."""

    depth: int
    conds: tuple[_Node, ...]
    time: tuple[tuple[bool, _Node], ...]
    label: int
    point: tuple[_Node, ...]
    reads: tuple[tuple[str, tuple[_Node, ...]], ...]
    write: tuple[str, tuple[_Node, ...]]
    adds: bool = False


def _sites(program: LeanProgram, code: _Node | None = None) -> list[_Site]:
    """The assignments of ``program``, or of ``code`` made from it."""

    def access(node: _Node) -> tuple[str, tuple[_Node, ...]]:
        return node[0], tuple(node[1])

    def reads(node: _Node) -> Iterator[tuple[str, tuple[_Node, ...]]]:
        if node[0] == "read":
            yield access(node[1])
        elif node[0] in ("un", "bin", "tern"):
            for child in node[2:]:
                yield from reads(child)

    def walk(node: _Node, n: int, depth: int, conds: tuple, time: tuple) -> Iterator:
        if node == "skip":
            return
        kind = node[0]
        if kind == "seq":
            for k in (0, 1):
                step = (False, ("const", k))
                yield from walk(node[1 + k], n, depth, conds, (*time, step))
        elif kind == "loop":
            _, parallel, low, high, body = node
            var = ("var", n)
            inside = [("le", low, var), ("le", ("add", var, ("const", 1)), high)]
            # An end that is the least or largest of several is said again by the
            # guard of each statement, and isl takes long to split it into cases.
            inside = [end for end in inside if not _splits(end)]
            yield from walk(
                body, n + 1, depth + 1, (*conds, *inside), (*time, (parallel, var))
            )
        elif kind == "guard":
            yield from walk(node[2], n, depth, (*conds, node[1]), time)
        else:
            label, point, value, write = node[1]
            yield _Site(
                depth, conds, time, label, tuple(point), tuple(reads(value)),
                access(write), _adds(node),
            )

    code = _read(program.code) if code is None else code
    return list(walk(code, len(program.sizes), 0, (), ()))


def _adds(assign: _Node) -> bool:
    """Whether an assignment adds a term to the cell it writes."""
    _, _, value, write = assign[1]
    return value[:2] == ("bin", _quoted("+")) and value[2] == ("read", write) and (
        write[0] not in _arrays(value[3])
    )


def _arrays(value: _Node) -> set[str]:
    if value[0] == "read":
        return {value[1][0]}
    if value[0] in ("un", "bin", "tern"):
        return set().union(*map(_arrays, value[2:]))
    return set()


# What Code.without and Code.inPlace of Sums.lean do. Lean does it again, so a slip here
# is refused.


def _without(node: _Node, gone: Set[int]) -> _Node:
    if node == "skip":
        return node
    if node[0] == "assign":
        return "skip" if node[1][0] in gone else node
    if node[0] == "seq":
        return ("seq", _without(node[1], gone), _without(node[2], gone))
    return (*node[:-1], _without(node[-1], gone))


def _in_place(node: _Node, name: str) -> _Node:
    if node == "skip" or node[0] == "assign":
        return node
    if node[0] != "seq":
        return (*node[:-1], _in_place(node[-1], name))
    first, rest = node[1:]
    if first[0] != "assign" or first[1][3][0] != name:
        return ("seq", _in_place(first, name), _in_place(rest, name))
    (label, point, zero, cell), (_, body, store) = first[1], rest
    _, _, value, target = store[1]
    start: _Node = ("assign", [label, point, zero, target])
    if value != ("read", cell):
        added = value[3] if value[2] == ("read", cell) else value[2]
        start = "skip" if added == ("read", target) else (
            "assign", [label, point, added, target]
        )
    return ("seq", start, ("seq", _added_to(body, cell, target), "skip"))


def _added_to(node: _Node, cell: _Node, target: _Node) -> _Node:
    if node == "skip":
        return node
    if node[0] == "seq":
        return ("seq", *(_added_to(part, cell, target) for part in node[1:]))
    if node[0] != "assign":
        return (*node[:-1], _added_to(node[-1], cell, target))
    label, point, value, write = node[1]
    if write != cell:
        return node
    return ("assign", [label, point, (*value[:2], ("read", target), value[3]), target])


def _splits(node: _Node) -> bool:
    return isinstance(node, tuple) and (
        node[0] in ("min", "max") or any(map(_splits, node[1:]))
    )


def _said(node: _Node, names: Sequence[str]) -> str:
    """An integer expression or a condition, in isl's syntax."""

    def said(child: _Node) -> str:
        return _said(child, names)

    kind, *rest = node
    if kind == "var":
        return names[rest[0]]
    if kind == "const":
        return str(rest[0])
    if kind == "mul":
        inside = said(rest[1])
        if rest[1][0] == "add" or inside[0] == "-":
            inside = f"({inside})"
        return f"-{inside}" if rest[0] == -1 else f"{rest[0]}*{inside}"
    if kind == "div":
        return f"floor(({said(rest[0])})/{rest[1]})"
    if kind == "mod":
        return f"(({said(rest[0])}) mod {rest[1]})"
    if kind == "not":
        return f"not ({said(rest[0])})"
    left, right = map(said, rest)
    if kind in ("min", "max"):
        return f"{kind}({left}, {right})"
    if kind == "add":
        return f"{left} - {right[1:]}" if right[0] == "-" else f"{left} + {right}"
    op = {"le": "<=", "eq": "="}.get(kind, kind)
    return f"({left} {op} {right})"


# }}}


# {{{ writing a certificate


class _Unordered(NoRule):
    """Two assignments that do not keep their order at an array. ``sum`` is the array
    where all they do is add to one cell of it."""

    def __init__(self, why: str, sum: str | None) -> None:
        super().__init__(why)
        self.sum = sum


class _Writer:
    """What isl proposes for two programs that share their labels."""

    def __init__(
        self,
        step: str,
        source: LeanProgram,
        target: LeanProgram,
        given: str,
        gone: Sequence[int] = (),
        fills: Sequence[str] = (),
        moves: Sequence[Move] = (),
        atomic: Sequence[str] = (),
        identity: bool = False,
    ) -> None:
        self.step = step
        self.source = source
        self.target = target
        self.given = given
        self.gone, self.fills, self.moves = tuple(gone), tuple(fills), tuple(moves)
        self.atomic = tuple(atomic)
        self.identity = identity
        self.first = _sites(source)
        middle = _without(_read(source.code), set(gone))
        for move in moves:
            middle = _in_place(middle, _quoted(move.name))
        self.old = _sites(source, middle)
        self.new = _sites(target)
        #: The arrays whose sums are found to be added up in another order.
        self.sums: list[str] = []
        self.sizes = [f"n{k}" for k in range(len(source.sizes))]
        labels = {site.label: k for k, site in enumerate(self.old)}
        self.places = [labels[site.label] for site in self.new]

    def _point(self, site: _Site) -> tuple[Any, ...]:
        if self.identity:
            n = len(self.sizes)
            return tuple(("var", n + d) for d in range(site.depth))
        return site.point

    def run(self) -> Certificate:
        places = tuple(
            Place(self.places[k], tuple(_text(value) for value in self._point(site)))
            for k, site in enumerate(self.new)
        )
        images = tuple(self.images(k) for k in range(len(self.old)))
        while True:
            try:
                reasons = tuple(self.reasons())
                break
            except _Unordered as exc:
                if exc.sum is None:
                    raise
                self.sums.append(exc.sum)
        return Certificate(
            self.step, self.source, self.target, self.given, places, images, reasons,
            self.gone, self.fills, tuple(self.seen()), self.moves,
            tuple(map(_name, self.sums)), self.atomic,
        )

    def seen(self) -> Iterator[Seen]:
        """Who stored what the statements read from arrays that are no longer filled."""
        gone, fills = set(self.gone), set(map(_quoted, self.fills))
        for k, reader in enumerate(self.first):
            if reader.label in gone:
                continue
            for n, (array, cell) in enumerate(reader.reads):
                if array not in fills:
                    continue
                # Each store into the cell before the read, as a map from the read.
                stores = {
                    j: self.later(site, reader, site.write[1], cell).reverse()
                    for j, site in enumerate(self.first)
                    if site.write[0] == array and len(site.write[1]) == len(cell)
                }
                loops = self.names("b", reader)
                left = self.set(loops, self.conds(reader, loops))
                images: list[Image] = []
                for j, found in stores.items():
                    if self.first[j].label in gone:
                        continue
                    for i, lost in stores.items():
                        if self.first[i].label in gone:
                            before = self.later(self.first[j], self.first[i]).reverse()
                            found = found.subtract(lost.apply_range(before))
                    found = found.intersect_domain(left)
                    if found.is_empty():
                        continue
                    if not found.is_single_valued():
                        found = found.lexmax()
                    images += self.cases(found, loops, left, j)
                    left = left.subtract(found.domain())
                if not left.is_empty():
                    raise NoRule(f"a read of {_name(array)} may see what is left out")
                yield Seen(k, n, tuple(images))

    def later(
        self, first: _Site, second: _Site,
        cell: Sequence[_Node] = (), other: Sequence[_Node] = (),
    ) -> isl.Map:
        """The instances of ``first`` to the later ones of ``second`` with ``cell`` of
        the one equal to ``other`` of the other."""
        x, y = self.names("a", first), self.names("b", second)
        before, after = [*self.sizes, *x], [*self.sizes, *y]
        return self.map(x, y, [
            *self.conds(first, x), *self.conds(second, y),
            *(f"{_said(p, before)} = {_said(q, after)}"
              for p, q in zip(cell, other, strict=True)),
            _any(_earlier(
                [_said(value, before) for _, value in first.time],
                [_said(value, after) for _, value in second.time],
            )),
        ])

    def cases(
        self, found: isl.Map, loops: Sequence[str], known: isl.Set, site: int
    ) -> Iterator[Image]:
        """The cases of a single-valued map to the assignment ``site``."""
        scope = {name: n for n, name in enumerate([*self.sizes, *loops])}
        for piece, values in _pieces(found):
            pieces = _constraints(
                piece.intersect(known).gist(known), scope, "a piece of the map"
            )
            at = tuple(
                _ix(_of_aff(values.get_aff(n), scope, "the map"))
                for n in range(values.dim(isl.dim_type.out))
            )
            yield Image(_membership(pieces, frozenset()) or _ALWAYS, site, at)

    def names(self, letter: str, site: _Site) -> list[str]:
        return [f"{letter}{k}" for k in range(site.depth)]

    def conds(self, site: _Site, loops: Sequence[str]) -> list[str]:
        names = [*self.sizes, *loops]
        return [_said(cond, names) for cond in (_read(self.given), *site.conds)]

    def images(self, k: int) -> tuple[Image, ...]:
        """The new instances of an old assignment, by the inverse of the map."""
        old = self.old[k]
        v = self.names("v", old)
        runs = self.set(v, self.conds(old, v))
        own = [i for i, place in enumerate(self.places) if place == k]
        out = []
        for i in own:
            new = self.new[i]
            w = self.names("w", new)
            at = [
                f"{name} = {_said(value, [*self.sizes, *w])}"
                for name, value in zip(v, self._point(new), strict=True)
            ]
            # Without what depends on the sizes the map is often a single simple
            # piece, i // 8 and i % 8 for a tile, where isl writes one for each end.
            inverse = self.map(v, w, [
                *at,
                *(_said(cond, [*self.sizes, *w]) for cond in _conjuncts(new.conds)
                  if not _uses_below(cond, len(self.sizes))),
            ])
            simple = (
                len(own) == 1
                and inverse.is_single_valued()
                and runs.is_subset(inverse.domain())
            )
            if simple and len(_pieces(inverse)) > 1:
                loops = self.one_by_one(inverse, v, w)
                if loops:
                    return (Image(_ALWAYS, i, loops),)
            if not simple:
                inverse = self.map(v, w, [*at, *self.conds(new, w)])
                inverse = inverse.intersect_domain(runs)
            if inverse.is_empty():
                continue
            if not inverse.is_single_valued():
                raise NoRule("an instance of the old kernel runs more than once")
            out += self.cases(inverse, v, runs, i)
        return tuple(out)

    def one_by_one(
        self, inverse: isl.Map, v: Sequence[str], w: Sequence[str]
    ) -> tuple[str, ...] | None:
        """The new loops at an old instance, each found with those outside it known:
        ``a = i // 32``, then ``b = (i - 32*a) // 4``. isl has many cases for all at
        once. None where one loop still has more than one."""
        scope = {name: n for n, name in enumerate([*self.sizes, *v, *w])}
        known: list[_Node] = []
        for n in range(len(w)):
            one = inverse.project_out(isl.dim_type.out, n + 1, len(w) - n - 1)
            one = one.move_dims(isl.dim_type.in_, len(v), isl.dim_type.out, 0, n)
            pieces = _pieces(one) if one.is_single_valued() else []
            if len(pieces) != 1:
                return None
            loop = _read(_ix(_of_aff(pieces[0][1].get_aff(0), scope, "the map")))
            known.append(_put(loop, len(self.sizes) + len(v), known))
        return tuple(map(_text, known))

    def map(
        self, before: Sequence[str], after: Sequence[str], conds: Sequence[str]
    ) -> isl.Map:
        return isl.Map(
            f"[{', '.join(self.sizes)}] -> {{ [{', '.join(before)}] -> "
            f"[{', '.join(after)}] : {_all(conds)} }}"
        )

    def set(self, names: Sequence[str], conds: Sequence[str]) -> isl.Set:
        return isl.Set(
            f"[{', '.join(self.sizes)}] -> {{ [{', '.join(names)}] : {_all(conds)} }}"
        )

    def reasons(self) -> Iterator[Reason]:
        """For each two assignments with an array in common, what keeps them."""
        for i, first in enumerate(self.new):
            for j, second in enumerate(self.new):
                shared: dict[str, list[str]] = {}
                a, b = self.names("a", first), self.names("b", second)
                before, after = [*self.sizes, *a], [*self.sizes, *b]
                pairs = [(first.write, second.write)]
                pairs += [(first.write, read) for read in second.reads]
                pairs += [(read, second.write) for read in first.reads]
                for (array, left), (other, right) in dict.fromkeys(pairs):
                    if array == other and len(left) == len(right):
                        shared.setdefault(array, []).append(_all([
                            f"{_said(x, before)} = {_said(y, after)}"
                            for x, y in zip(left, right, strict=True)
                        ]))
                atomic_quoted = set(map(_quoted, self.atomic))
                for array, cells in shared.items():
                    adding = first.adds and second.adds and second.write[0] == array
                    if array in atomic_quoted and adding and first.write[0] == array:
                        continue
                    if array in self.sums and adding and first.write[0] == array:
                        self.apart(i, j, array, cells)
                        continue
                    levels = self.levels(i, j, array, cells)
                    yield Reason(i, j, _name(array), levels)

    def levels(
        self, i: int, j: int, array: str, cells: Sequence[str]
    ) -> tuple[int, ...]:
        """The levels that decide the order of the pairs which had one."""
        first, second = self.new[i], self.new[j]
        a, b = self.names("a", first), self.names("b", second)
        before, after = [*self.sizes, *a], [*self.sizes, *b]
        left = self.time(self.old[self.places[i]], self._point(first), before)
        right = self.time(self.old[self.places[j]], self._point(second), after)
        rest = self.set([*a, *b], [
            *self.conds(first, a), *self.conds(second, b),
            _any(cells), _any(_earlier(left, right)),
        ])
        levels = []
        for k, ((parallel, x), (other, y)) in enumerate(
            zip(first.time, second.time, strict=False)
        ):
            if rest.is_empty():
                break
            x, y = _said(x, before), _said(y, after)
            lost = f"{x} != {y}" if parallel or other else f"{x} > {y}"
            if not rest.intersect(self.set([*a, *b], [lost])).is_empty():
                break
            if not parallel and not rest.intersect(
                self.set([*a, *b], [f"{x} < {y}"])
            ).is_empty():
                levels.append(k)
            rest = rest.intersect(self.set([*a, *b], [f"{x} = {y}"]))
        if not rest.is_empty():
            statements = " and ".join(dict.fromkeys(
                self.source.statements[site.label][0] for site in (first, second)
            ))
            adding = first.adds and second.adds and first.write[0] == second.write[0]
            raise _Unordered(
                f"the loops alone do not keep the order of {statements} at "
                f"{_name(array)}",
                array if adding and array == first.write[0] else None,
            )
        return tuple(levels)

    def apart(self, i: int, j: int, array: str, cells: Sequence[str]) -> None:
        """Refuses two that add to one cell at the same time."""
        first, second = self.new[i], self.new[j]
        a, b = self.names("a", first), self.names("b", second)
        rest = self.set([*a, *b], [
            *self.conds(first, a), *self.conds(second, b), _any(cells),
        ])
        for (parallel, x), (other, y) in zip(first.time, second.time, strict=False):
            x, y = _said(x, [*self.sizes, *a]), _said(y, [*self.sizes, *b])
            if (parallel or other) and not rest.intersect(
                self.set([*a, *b], [f"{x} != {y}"])
            ).is_empty():
                raise NoRule(f"terms are added to one cell of {_name(array)} at once")
            rest = rest.intersect(self.set([*a, *b], [f"{x} = {y}"]))

    def time(
        self, site: _Site, loops: Sequence[_Node], names: Sequence[str]
    ) -> list[str]:
        """The time of the old instance whose loops are ``loops``, in ``names``."""
        at = [f"({_said(value, names)})" for value in loops]
        return [_said(value, [*self.sizes, *at]) for _, value in site.time]


_ALWAYS = "(.le (.const 0) (.const 0))"


def _earlier(first: Sequence[str], second: Sequence[str]) -> list[str]:
    """The cases in which one time is before another, given as isl expressions."""
    return [
        _all([f"{x} = {y}" for x, y in zip(first[:k], second, strict=False)]
             + [f"{first[k]} < {second[k]}"])
        for k in range(min(len(first), len(second)))
    ]


def _conjuncts(conds: Sequence[_Node]) -> Iterator[_Node]:
    for cond in conds:
        if cond[0] == "and":
            yield from _conjuncts(cond[1:])
        else:
            yield cond


def _uses_below(node: _Node, n: int) -> bool:
    """Whether an expression uses one of the first ``n`` variables, the sizes."""
    if isinstance(node, int):
        return False
    if node[0] == "var":
        return node[1] < n
    return any(_uses_below(child, n) for child in node[1:])


def _put(node: _Node, n: int, values: Sequence[_Node]) -> _Node:
    """``node`` with ``values`` in place of the variables from ``n`` on."""
    if not isinstance(node, tuple):
        return node
    if node[0] == "var":
        return values[node[1] - n] if node[1] >= n else node
    return (node[0], *(_put(child, n, values) for child in node[1:]))


def _pieces(mapping: isl.Map) -> list[tuple[isl.Set, isl.MultiAff]]:
    """The cases of a single-valued map: where each holds, and the values there."""
    out: list[tuple[isl.Set, isl.MultiAff]] = []
    isl.PwMultiAff.from_map(mapping).foreach_piece(
        lambda where, values: out.append((where, values))
    )
    return out


def _all(conds: Sequence[str]) -> str:
    return " and ".join(f"({cond})" for cond in conds) or "0 = 0"


def _any(conds: Sequence[str]) -> str:
    return " or ".join(f"({cond})" for cond in conds) or "0 = 1"


def _text(node: _Node) -> str:
    """An integer expression as Lean text again."""
    if isinstance(node, int):
        return str(node) if node >= 0 else f"({node})"
    return f"(.{node[0]} {' '.join(map(_text, node[1:]))})"


def _name(quoted: str) -> str:
    return json.loads(quoted)


def written(
    old: Term,
    new: Term,
    record: Rewrite,
    *,
    parallel: frozenset[str] = frozenset(),
    unchanged: bool = False,
    assumptions: Sequence[Any] = (),
    atomic: Sequence[str] = (),
) -> Certificate:
    """The certificate of a step that only reorders, from its record.

    ``unchanged`` says that the statements of ``new`` have the domains of the new
    loops and still the expressions of the old ones, and ``parallel`` has the
    loops that promise no order. :class:`NoRule` or
    :class:`~loopty.ir.lean_program.NotExpressible` says what has no place in one.
    """
    placed = {}
    expanded = set()
    for name, said in record.stmts:
        if isinstance(said, Added):
            raise NoRule(f"it adds {name}: {said.why}")
        for origin in said:
            if origin.part != "whole":
                expanded.add(origin.stmt)
            elif origin.law.kind != "same":
                by = f" by {origin.law.by}" if origin.law.by else ""
                raise NoRule(f"it changes what {name} computes, {origin.law.kind}{by}")
        if len(said) != 1:
            raise NoRule(f"{name} runs {len(said)} statements of the old kernel")
        source = next(stmt for stmt in old.stmts if stmt.id == said[0].stmt)
        inames, at = source.inames, dict(said[0].at)
        if said[0].part == "step":
            inames, at = (*inames, *_binders(source)), at | dict(said[0].over)
            if set(inames) - set(at):
                raise NoRule(f"it takes a part of the sum of {source.id} out of it")
        missing = [iname for iname in inames if iname not in at]
        if missing:
            raise NoRule(f"the record leaves out {', '.join(missing)} of {name}")
        placed[name] = Placed(
            source.id, tuple((iname, at[iname]) for iname in inames), unchanged,
            said[0].part,
        )
    scratch = {name for name, _ in old.temporaries} - {old.result}
    removed = {name for name, _ in record.removed}
    fills = {s.assignee.array for s in old.stmts if s.id in removed}
    if removed and not fills <= scratch:
        raise NoRule(f"it removes {', '.join(sorted(removed))}")
    for field, what in (
        ("arrays", "makes the array"),
        ("dropped", "drops the array"), ("split", "splits the array"),
        ("contracted", "contracts the array"), ("renamed", "renames the array"),
        ("lanes", "batches"),
        ("retyped", "changes the type of"), ("laid", "lays out in another way"),
    ):
        for entry in getattr(record, field):
            name = entry if isinstance(entry, str) else entry[0]
            raise NoRule(f"it {what} {name}")
    if old.sizes != new.sizes:
        raise NoRule("the two kernels have other sizes")
    source = export(old)
    moves = [_move(source, stmt) for stmt in old.stmts if stmt.id in expanded]
    target = export(new, source, placed, parallel)
    if moves:
        before = {site[0]: site[2] for site in _assigns(_read(source.code))}
        for label, _, value, (array, _) in _assigns(_read(target.code)):
            role = source.statements[label][1]
            if role == "add" and _chooses(value) and not _chooses(before[label]):
                raise NoRule(
                    f"a term that the sum in {_name(array)} skips is added as zero"
                )
    sizes = {name: k for k, name in enumerate(old.sizes)}
    given = [f"(.le (.const 0) (.var {k}))" for k in sizes.values()]
    writer = _Export(old)
    given += [
        writer.condition(condition, sizes, old.stmts[0])
        for condition in dict.fromkeys((*old.size_conditions, *assumptions))
    ]
    gone = [
        label for label, (name, _) in enumerate(source.statements) if name in removed
    ]
    return _Writer(
        record.step, source, target, _joined("and", given or [_ALWAYS]), gone,
        sorted(fills), moves, atomic,
    ).run()


def _chooses(value: _Node) -> bool:
    """Whether what is added to a sum is a value or another, by a condition."""
    return value[0] == "bin" and value[3][:2] == ("tern", _quoted("?:"))


def _binders(stmt: Stmt) -> list[str]:
    """The binders of the outer sum of ``stmt``, as the exported program nests them."""
    from loopty.ir.term import _extract_top_sum

    names = _extract_top_sum(stmt)[0].domain.get_var_names(isl.dim_type.set)
    return [name for name in names if name not in stmt.inames]


def _move(source: LeanProgram, stmt: Stmt) -> Move:
    """The sum of ``stmt``, which is written out where the statement stores it."""
    name = dict(source.accumulators)[stmt.id][0]
    start, add, store = [
        site for site in _assigns(_read(source.code))
        if source.statements[site[0]][0] == stmt.id
    ][-3:]
    if start[2] != ("index", ("const", 0)) or not _adds(("assign", add)):
        raise NoRule(f"the sum of {stmt.id} adds in a sort of its own")
    return Move(name, stmt.assignee.array, store[2][0] != "read")


def _assigns(node: _Node) -> Iterator[Any]:
    """The parts of each assignment: its label, point, value and access."""
    if node == "skip":
        return
    if node[0] == "assign":
        yield node[1]
    else:
        for child in node[1:]:
            if isinstance(child, tuple) and child[0] in (
                "seq", "loop", "guard", "assign"
            ):
                yield from _assigns(child)


# }}}


# {{{ the steps of a schedule


#: The steps that only choose loops, their order and where they run.
_LOOP_STEPS = frozenset({
    "affine", "assume", "atomic", "fuse", "interchange", "on_groups", "on_items",
    "parallel", "prioritize", "reorder", "simd", "skew", "split", "tag", "tile",
    "tile_image", "unroll", "with_host_isa",
})

#: The steps a certificate can be written for.
RULES = _LOOP_STEPS | {"batch", "contract", "expand_reduction", "rename"}

_CELLS = "it puts values in other cells"
_OTHER = "it computes with other operations"
_PARTS = "it adds up the parts of a sum on their own"
_CHOICE = "it makes several programs and a check that chooses one"
_CUDA = "it asks for a CUDA instruction that the Lean syntax does not have"

#: The steps without a rule, and why.
NO_RULE = {
    **dict.fromkeys((
        "alias_scratchpads", "cache_local", "cache_private",
        "materialize", "pack", "ring_buffer", "set_memory",
        "split_complex",
    ), _CELLS),
    **dict.fromkeys((
        "fold_symmetric", "implement", "offset", "precompute",
        "quantize", "quantize_storage",
        "realize", "rewrite", "running", "substitute", "tabulate",
    ), _OTHER),
    **dict.fromkeys(("parallel_reduce", "split_reduce"), _PARTS),
    **dict.fromkeys(("fast_path", "specialize_when"), _CHOICE),
    **dict.fromkeys(("mma_tile", "swizzle_local", "warp_specialize"), _CUDA),
    "use_tensor_core": "it asks for a processor instruction that the Lean syntax "
    "does not have",
    "beside": "it runs calls at the same time in groups of their own",
    "precision": "it computes with other types",
    "tile_sums": "it is an `expand_reduction` and steps on the loops, then a "
    "`contract` of the sums",
    "specialize": "it starts from another kernel",
    "tile_waterfall": "it gives a statement a loop for each part of its domain",
    "apply_preset": "it applies a preset of schedule and LIR steps",
    "chunk_ragged": "it transforms an enclosing LIR loop nest outside the Lean syntax",
    "double_buffer": (
        "it double-buffers a staged region inside an enclosing LIR loop nest"
    ),
    "equilibrate_edges": (
        "it rescales inter-stage buffers and tables across a multi-stage schedule"
    ),
    "fission": "it transforms an enclosing LIR loop nest outside the Lean syntax",
    "hoist_invariant": (
        "it transforms an enclosing LIR loop nest outside the Lean syntax"
    ),
    "on_region": "it transforms a named region inside an enclosing LIR loop nest",
    "optimize_lir": "it optimizes lowered LIR instructions outside the Lean syntax",
    "overlap_comm": (
        "it overlaps communication and compute across an enclosing LIR loop nest"
    ),
    "parallelize_disjoint": (
        "it parallelizes an enclosing LIR loop under a Lanky disjointness contract"
    ),
    "propagate_layouts": "it puts values in other cells across a multi-stage schedule",
    "prune_dead_slices": (
        "it leaves out slices that no output needs across a multi-stage schedule"
    ),
    "schedule_dynamic": (
        "it attaches dynamic OpenMP scheduling to an enclosing LIR loop nest"
    ),
    "split_roles": (
        "it splits producer and consumer roles inside an enclosing LIR loop nest"
    ),
    "stage_gather": "it stages indirect loads inside an enclosing LIR loop nest",
}

#: The steps that are short for steps with a rule.
SHORTHAND = {
    "auto_tile": ("split", "interchange", "unroll", "simd", "parallel"),
    "fuse_stages": ("fuse", "contract", "parallel", "on_groups", "on_items"),
    "parallel_for": ("split", "on_groups", "on_items"),
    "retarget": (),
    "vectorize": ("split", "simd"),
}


#: Steps that change where values are kept, and no loop. The loops are certified
#: without them, and the report names each on its own.
_STORAGE_STEPS = frozenset({"contract"})

#: Not a transform: it changes how loopy writes a loop, and not what runs.
_SPELLING_STEPS = frozenset({"_last_tile_apart"})


def _loops_moved(schedule: Schedule) -> tuple[Term, Rewrite, frozenset[str]]:
    """The loops of a schedule as a term, the record of them, and the parallel ones.

    The statements keep the expressions in the old loops: the record has those in
    the new ones.
    """
    from loopty.schedule.helpers import parallel_tag
    from loopty.schedule.space import _coefficients
    from loopty.verify.isl_bridge import aff_to_expr

    first = schedule._first()
    if getattr(schedule, "_workgroup_plan", None) is not None:
        raise NoRule("the size of a work group is chosen at the launch")
    if schedule._outside:
        raise NoRule("a sum runs outside the loops of its statement")
    if schedule._sums != first._sums:
        raise NoRule("it changes the loop of a sum")
    tagged = sorted(set(schedule._tags) & set(schedule._reductions))
    if tagged:
        raise NoRule(f"the loop {tagged[0]} of a sum is tagged")
    layout, before = schedule._layout, schedule._origin_layout
    nests = {
        name: tuple(iname for iname in schedule._order if iname in coords)
        for name, coords in layout.coords.items()
    }
    order = _coefficients(layout.ordered_stmt_ids, nests)
    stmts, said, gone = [], [], []
    for stmt in schedule._term.stmts:
        if stmt.id in schedule._gone:
            gone.append((stmt.id, "no read sees what it stores"))
            continue
        old, new = before.coords[stmt.id], layout.coords[stmt.id]
        moved = _own_map(schedule._reindex, layout.index(stmt.id), old, new)
        if moved.is_empty():
            raise NoRule(f"no instance of {stmt.id} is left, and no rule removes one")
        back = _pieces(moved.reverse())
        if len(back) != 1:
            raise NoRule(f"the map of {stmt.id} has {len(back)} pieces")
        (_, values), = back
        at = tuple(
            (iname, aff_to_expr(values.get_aff(k))) for k, iname in enumerate(old)
        )
        said.append((stmt.id, (Origin(stmt.id, at),)))
        nest = nests[stmt.id]
        domain = _named(moved.range(), new, nest)
        stmts.append(dataclasses.replace(
            stmt, inames=nest, domain=domain, loop_domain=None, order=order[stmt.id],
        ))
    parallel = frozenset(
        iname for iname, tag in schedule._tags.items() if parallel_tag(tag)
    )
    term = dataclasses.replace(schedule._term, stmts=tuple(stmts))
    text = _loop_text(
        schedule, [x for x in _loop_steps(schedule) if x[0] not in _STORAGE_STEPS]
    )
    record = Rewrite(text, tuple(said), removed=tuple(gone))
    return term, record, parallel


def _loop_steps(schedule: Schedule) -> tuple[tuple[str, str], ...]:
    """The name and the text of each step taken since the term was made."""
    steps = schedule._steps[schedule._term_steps:]
    said = schedule._history[len(schedule._history) - len(steps):]
    return tuple(
        (step[0], text) for step, text in zip(steps, said, strict=True)
        if step[0] not in _SPELLING_STEPS
    )


def _loop_text(schedule: Schedule, steps: Sequence[tuple[str, str]]) -> str:
    if not steps:
        return f"{schedule._term.name} without the zeros that no read sees"
    return ".".join(text for _name, text in steps)


def _own_map(
    reindex: isl.Map, index: int, old: Sequence[str], new: Sequence[str]
) -> isl.Map:
    """The old loops of one statement to its new ones, out of the map of all."""
    for kind, names in ((isl.dim_type.in_, old), (isl.dim_type.out, new)):
        reindex = reindex.fix_val(kind, 0, isl.Val(index))
        count = reindex.dim(kind) - 1 - len(names)
        reindex = reindex.project_out(kind, 1 + len(names), count)
        reindex = reindex.project_out(kind, 0, 1)
        for k, name in enumerate(names):
            reindex = reindex.set_dim_name(kind, k, name)
    return reindex


def _named(domain: isl.Set, names: Sequence[str], wanted: Sequence[str]) -> isl.Set:
    """``domain``, whose loops are ``names``, over them in the order ``wanted``."""
    at = [f"d{k}" for k in range(len(names))]
    picked = [at[names.index(name)] for name in wanted]
    domain = domain.apply(isl.Map(f"{{ [{', '.join(at)}] -> [{', '.join(picked)}] }}"))
    for k, name in enumerate(wanted):
        domain = domain.set_dim_name(isl.dim_type.set, k, name)
    return domain


# }}}


# {{{ Lean


#: Lean's own axioms, the only ones a proof here may rest on.
AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_MODULES = ("Program", "Reorder", "Sums", "Certificate", "Certify", "Remap", "Batch")


def _theorems() -> Path:
    """The directory of the Lean files, in an install or in a checkout."""
    here = Path(__file__).resolve()
    for place in (here.parents[1] / "_verified", here.parents[3] / "verified"):
        if place.joinpath("Certify.lean").is_file():
            return place
    raise FileNotFoundError("the Lean files of loopty are not installed")


def _run(command: Sequence[str], path: Path, cwd: Path, timeout: float) -> Any:
    return subprocess.run(
        command, cwd=cwd, env={**os.environ, "LEAN_PATH": str(path)},
        capture_output=True, text=True, timeout=timeout,
    )


def _compiled(lean: str, timeout: float) -> Path:
    """The compiled theorems, made once for each version of Lean."""
    from loopty.backends.disk_cache import cache_root

    source = _theorems()
    version = subprocess.run(
        [lean, "--version"], capture_output=True, text=True, timeout=60, check=True
    ).stdout
    digest = hashlib.sha256(version.encode())
    for name in _MODULES:
        digest.update(source.joinpath(f"{name}.lean").read_bytes())
    root = cache_root() or Path(tempfile.gettempdir()) / f"loopty-{os.getuid()}"
    done = root / "lean" / digest.hexdigest()[:24]
    if done.is_dir():
        return done
    done.parent.mkdir(parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(dir=done.parent))
    try:
        for name in _MODULES:
            out = _run(
                [lean, "-o", str(made / f"{name}.olean"), f"{name}.lean"],
                made, source, timeout,
            )
            if out.returncode:
                raise RuntimeError(f"{name}.lean: {out.stdout}{out.stderr}")
        try:
            made.rename(done)
        except OSError:  # another process was first
            if not done.is_dir():
                raise
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return done


@dataclass(frozen=True)
class RoundingBound:
    """Proved rounding difference bound for a regrouped sum or dot product (#755).

    Bounds ``|r_new - r_old|`` between two addition orders under the standard
    floating-point rounding model (``verified/Standard.lean``,
    ``verified/Within.lean``): relative error at most ``u = 2^-digits`` per
    operation, no overflow or underflow, and exact inputs.
    """

    array: str
    kind: str  # "sum" or "dot"
    precision: str
    digits: int
    unit: str
    terms: str
    expression: str
    theorem: str
    applies: bool = True
    inapplicable_reason: str = ""
    assumptions: str = (
        "standard rounding model (relative error at most u per operation, "
        "no overflow or underflow, exact inputs)"
    )

    def evaluate(
        self, magnitudes: Sequence[float] | Any, *, count: int | None = None
    ) -> float:
        """Numerical upper bound on ``|r_new - r_old|`` for concrete term magnitudes."""
        from fractions import Fraction

        if not self.applies:
            raise ValueError(
                self.inapplicable_reason
                or "rounding bound does not apply under these compiler flags"
            )
        vals = [abs(float(v)) for v in magnitudes]
        n = len(vals) if count is None else int(count)
        if n == 0:
            return 0.0
        exp = max(n - 1, 0) if self.kind == "sum" else n
        u = Fraction(1, 1 << self.digits)
        factor = 2 * ((1 + u) ** exp - 1)
        total_abs = sum(Fraction(v) for v in vals)
        return float(factor * total_abs)

    def __str__(self) -> str:
        if not self.applies:
            return (
                f"rounding bound for {self.array}: does not apply "
                f"({self.inapplicable_reason})"
            )
        return (
            f"rounding bound for {self.array} ({self.precision}, u = {self.unit}): "
            f"|r_new - r_old| <= {self.expression} "
            f"(proved in Lean: {self.theorem}; assumes {self.assumptions})"
        )


def _loose_flags(flags: Sequence[str] | str) -> tuple[str, ...]:
    """Return compiler flags in ``flags`` that break the standard rounding model."""
    from loopty.verify.right_value import _LOOSE

    tokens: list[str] = []
    if isinstance(flags, str):
        tokens.extend(flags.split())
    else:
        for item in flags:
            tokens.extend(str(item).split())
    return tuple(dict.fromkeys(tok for tok in tokens if tok in _LOOSE))


def _dtype_name(dtype: Any) -> str | None:
    """Canonical NumPy dtype name (e.g. ``'float32'``, ``'float64'``), or ``None``."""
    import numpy as np

    from loopty.ir.contract import native_storage

    try:
        return str(np.dtype(native_storage(dtype)).name)
    except Exception:  # noqa: BLE001
        return None


def _classify_sum_body(body: Any, types: dict[str, Any]) -> tuple[str, set[str]]:
    """Classify a reduction body as ``'sum'``, ``'dot'``, or ``'other'``."""
    from lanky.terms import Product as LankyProduct
    from lanky.terms import Subscript as LankySubscript
    from lanky.terms import Var as LankyVar

    from loopty.ir.expr import (
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import ArrType, ExplicitProduct

    def leaf_dtypes(node: Any) -> set[str] | None:
        if (
            isinstance(node, PRODUCT_TYPES | LankyProduct | ExplicitProduct)
            and len(node.children) == 2
            and type(node.children[0]) in (int, float)
            and node.children[0] in (-1, -1.0)
        ):
            return leaf_dtypes(node.children[1])
        if isinstance(node, SUBSCRIPT_TYPES | LankySubscript) and isinstance(
            node.aggregate, VAR_TYPES | LankyVar
        ):
            typ = types.get(node.aggregate.name)
            if isinstance(typ, ArrType):
                name = _dtype_name(typ.dtype)
                return {name} if name is not None else None
        if isinstance(node, VAR_TYPES | LankyVar):
            typ = types.get(node.name)
            if typ is not None and not isinstance(typ, ArrType):
                name = _dtype_name(typ)
                return {name} if name is not None else None
        return None

    plain = leaf_dtypes(body)
    if plain is not None:
        return "sum", plain
    if (
        isinstance(body, PRODUCT_TYPES | LankyProduct | ExplicitProduct)
        and len(body.children) == 2
    ):
        left = leaf_dtypes(body.children[0])
        right = leaf_dtypes(body.children[1])
        if left is not None and right is not None:
            return "dot", left | right
    return "other", set()


def _reduction_terms_text(stmt: Stmt, inames: Sequence[str]) -> str:
    """Symbolic or concrete count of terms over ``inames`` on ``stmt``."""
    from loopty.schedule.values import _loop_upper_extent

    if not inames:
        return "n"
    parts: list[str] = []
    const_prod = 1
    for name in inames:
        ext = _loop_upper_extent(stmt, name)
        if ext is None:
            parts.append(f"|{name}|")
        elif isinstance(ext, int):
            const_prod *= ext
        else:
            parts.append(str(ext))
    if not parts:
        return str(const_prod)
    if const_prod == 1:
        return " * ".join(parts)
    return f"{const_prod} * {' * '.join(parts)}"


def _rounding_bounds_for(
    term: Term, arrays: Sequence[str], flags: Sequence[str] | str
) -> tuple[RoundingBound, ...]:
    """Build proved :class:`RoundingBound` entries for regrouped ``arrays``."""
    from lanky.terms import Add as LankyAdd
    from lanky.terms import Subscript as LankySubscript
    from lanky.terms import Var as LankyVar

    from loopty.ir.expr import (
        ADD_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import ArrType, Reduction

    if not arrays:
        return ()
    loose = _loose_flags(flags)
    types = dict((*term.params, *term.temporaries, *term.tables))
    precisions = {"float32": (24, "2^-24"), "float64": (53, "2^-53")}
    out: list[RoundingBound] = []

    for array in dict.fromkeys(arrays):
        arr_typ = types.get(array)
        if not isinstance(arr_typ, ArrType):
            continue
        dtype_name = _dtype_name(arr_typ.dtype) or str(arr_typ.dtype)
        # Inspect statements writing `array` (either unexpanded reduce_sum or
        # accumulated steps) to classify sum vs dot product and term count.
        kind = "other"
        body_dtypes: set[str] = {dtype_name}
        terms_text = "n"
        for stmt in term.stmts:
            if stmt.assignee.array != array:
                continue
            red = None
            if isinstance(stmt.expr, Reduction) and stmt.expr.op == "sum":
                red = stmt.expr
            elif isinstance(stmt.expr, ADD_TYPES | LankyAdd):
                for child in stmt.expr.children:
                    if isinstance(child, Reduction) and child.op == "sum":
                        red = child
                        break
            if red is not None:
                kind, dts = _classify_sum_body(red.body, types)
                body_dtypes |= dts
                # Extract term count from the reduction's own domain.
                red_stmt = dataclasses.replace(
                    stmt, inames=tuple(red.inames), domain=red.domain, loop_domain=None
                )
                terms_text = _reduction_terms_text(red_stmt, red.inames)
                break
            if stmt.kind == "accumulate" and isinstance(
                stmt.expr, ADD_TYPES | LankyAdd
            ):
                # Expanded accumulation `arr[...] = arr[...] + term`.
                added = [
                    c
                    for c in stmt.expr.children
                    if not (
                        isinstance(c, SUBSCRIPT_TYPES | LankySubscript)
                        and isinstance(c.aggregate, VAR_TYPES | LankyVar)
                        and c.aggregate.name == array
                    )
                ]
                if len(added) == 1:
                    kind, dts = _classify_sum_body(added[0], types)
                    body_dtypes |= dts
                    # Loops not indexing the assignee are the reduction loops.
                    from loopty.ir.flow import free_names

                    idx_vars: set[str] = set()
                    for ix in stmt.assignee.indices:
                        idx_vars |= free_names(str(ix))
                    red_loops = [i for i in stmt.inames if i not in idx_vars]
                    terms_text = _reduction_terms_text(stmt, red_loops)
                    break

        if kind not in ("sum", "dot"):
            continue
        if dtype_name not in precisions or body_dtypes != {dtype_name}:
            label = (
                f"mixed precision ({', '.join(sorted(body_dtypes))})"
                if len(body_dtypes) > 1
                else dtype_name
            )
            out.append(
                RoundingBound(
                    array=array,
                    kind=kind,
                    precision=label,
                    digits=0,
                    unit="",
                    terms=terms_text,
                    expression="",
                    theorem="",
                    applies=False,
                    inapplicable_reason=(
                        f"no rounding bound is proved for {label} yet"
                    ),
                )
            )
            continue

        digits, unit = precisions[dtype_name]
        if kind == "sum":
            exp_text = f"({terms_text} - 1)" if terms_text != "1" else "0"
            expr = f"2 * ((1 + u)^{exp_text} - 1) * sum |term|"
            theorem = "Loopty.numbers_diff_within"
        else:
            expr = f"2 * ((1 + u)^{terms_text} - 1) * sum |a * b|"
            theorem = "Loopty.dot_diff_within"

        if loose:
            out.append(
                RoundingBound(
                    array=array,
                    kind=kind,
                    precision=dtype_name,
                    digits=digits,
                    unit=unit,
                    terms=terms_text,
                    expression=expr,
                    theorem=theorem,
                    applies=False,
                    inapplicable_reason=(
                        f"{loose[0]} breaks the standard rounding model, so the "
                        "rounding bound does not apply"
                    ),
                )
            )
        else:
            out.append(
                RoundingBound(
                    array=array,
                    kind=kind,
                    precision=dtype_name,
                    digits=digits,
                    unit=unit,
                    terms=terms_text,
                    expression=expr,
                    theorem=theorem,
                    applies=True,
                )
            )
    return tuple(out)


@dataclass(frozen=True)
class Verdict:
    """What Lean says of one step.

    ``verdict`` is ``"certified"``, ``"refused"`` where Lean did not prove the
    certificate, ``"not certified"`` where no rule covers the step, or
    ``"not checked"`` where there is no Lean, or it did not finish. ``reason`` says
    why it is not certified, and ``seconds`` is the time Lean took.
    """

    step: str
    verdict: str
    reason: str = ""
    certificate: Certificate | None = None
    seconds: float = 0.0
    rounding_bounds: tuple[RoundingBound, ...] = ()

    @property
    def certified(self) -> bool:
        return self.verdict == "certified"

    @property
    def exact(self) -> tuple[str, ...]:
        """The arrays whose sums are regrouped: the claim is about exact arithmetic."""
        return self.certificate.exact if self.certificate else ()

    def __str__(self) -> str:
        said = f"{self.step}: {self.verdict}"
        if self.certified and self.exact:
            said += (
                f" in exact arithmetic, since the sum in {', '.join(self.exact)} is "
                "regrouped; in floating point it may round otherwise"
            )
        said += f", {self.reason}" if self.reason else ""
        for bound in self.rounding_bounds:
            said += f"\n    {bound}"
        return said


def check(certificate: Certificate, *, timeout: float = 600) -> Verdict:
    """Lean's verdict on ``certificate``."""

    def said(verdict: str, reason: str = "", seconds: float = 0.0) -> Verdict:
        return Verdict(certificate.step, verdict, reason, certificate, seconds)

    lean = shutil.which("lean")
    if lean is None or os.environ.get("LANKY_LEAN_DISABLE"):
        return said("not checked", "Lean is disabled" if lean else "no lean on PATH")
    compiled = _compiled(lean, timeout)
    with tempfile.TemporaryDirectory() as directory:
        place = Path(directory)
        place.joinpath("Step.lean").write_text(certificate.lean(), encoding="utf-8")
        start = time.perf_counter()
        try:
            out = _run([lean, "Step.lean"], compiled, place, timeout)
        except subprocess.TimeoutExpired:
            return said("not checked", f"Lean did not finish in {timeout:g} s", timeout)
        seconds = time.perf_counter() - start
    text = out.stdout + out.stderr
    if out.returncode:
        found = re.search(r"not proved:\n((?:(?!\S+:\d+:\d+: |').+\n?)*)", text)
        lines = found[1].splitlines() if found else text.strip().splitlines()[:3]
        return said("refused", "; ".join(dict.fromkeys(lines)), seconds)
    axioms = re.search(r"'same_memory' depends on axioms: \[([^\]]*)\]", text)
    if axioms is None or not set(re.split(r",\s*", axioms[1])) <= AXIOMS:
        return said("refused", f"the proof rests on more than Lean: {text}", seconds)
    return said("certified", "", seconds)


#: What a certificate does not cover.
TRUSTED = (
    "the Lean programs say what the kernel and its schedule mean, and the "
    "generated code runs the schedule"
)


@dataclass(frozen=True)
class Certified:
    """The verdicts on a schedule: one for each step that made a new kernel, one
    for all the steps on the loops of the last, optional Lean rounding bounds,
    and an explicit separate C99 readback evidence report (Proof L3)."""

    name: str
    sizes: tuple[str, ...]
    steps: tuple[Verdict, ...]
    rounding_bounds: tuple[RoundingBound, ...] = ()
    c_readback: Any = None

    @property
    def certified(self) -> bool:
        """Whether Lean proved every step."""
        return all(step.certified for step in self.steps)

    @property
    def c_readback_checked(self) -> bool:
        """Whether emitted C99 was read back and verified against the schedule."""
        return self.c_readback is not None and bool(self.c_readback.accepted)

    @property
    def evidence(self) -> dict[str, str]:
        """Explicit evidence labels separating Lean proofs from C99 readback."""
        if not self.steps:
            lean_label = "no-steps"
        elif self.certified:
            lean_label = "Lean-proved"
        else:
            lean_label = "not certified"
        if self.c_readback is None:
            rb_label = "skipped"
        else:
            rb_label = str(self.c_readback.evidence_label)
        return {"lean": lean_label, "c_readback": rb_label}

    @property
    def certificate(self) -> Certificate | None:
        """The certificate of the last step."""
        return self.steps[-1].certificate if self.steps else None

    def __str__(self) -> str:
        sizes = ", ".join(self.sizes)
        said = [f"{self.name}, for all sizes" + (f" {sizes}" if sizes else "")]
        said += [f"  {step}" for step in self.steps]
        step_bound_arrays = {
            bound.array for step in self.steps for bound in step.rounding_bounds
        }
        extra_bounds = [
            b for b in self.rounding_bounds if b.array not in step_bound_arrays
        ]
        for bound in extra_bounds:
            said.append(f"  {bound}")
        if self.c_readback is not None:
            said.append(f"  {self.c_readback}")
        if not self.steps:
            said.append("  no step was taken")
        elif self.certified:
            moves = [x for step in self.steps for x in step.certificate.moves]
            alike = dict.fromkeys(x.array for x in moves if not x.exact)
            if self.c_readback_checked:
                trusted_note = (
                    "the Lean programs say what the kernel and its schedule mean; "
                    "generated C was readback-checked (not Lean-proved)"
                )
            else:
                trusted_note = TRUSTED
            said.append(f"  Not proved, but trusted: {trusted_note}" + "".join(
                f", and the old sum in {array} was added up in the type of {array}"
                for array in alike
            ) + ".")
        return "\n".join(said)


def _run_c_readback_for_schedule(
    schedule: Schedule,
    *,
    has_schedule_transforms: bool,
    c_code: str | None = None,
    backend: str = "auto",
) -> Any:
    """Run Proof L3 C99 readback for ``schedule`` with explicit evidence labels."""
    from loopty.verify.c_readback import (
        CReadbackReport,
        report_from_legacy_read_back,
        verify_c_readback,
    )

    name = schedule._term.name
    target = getattr(schedule, "target", "c")
    if isinstance(target, str) and target not in ("c", "c-source"):
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend=target,
            reason=f"target is {target!r}, not C",
            not_read_construct=f"non-C target {target}",
        )

    if backend not in ("auto", "lir", "loopy"):
        raise ValueError(
            f"certify(read_back_backend={backend!r}): "
            "expected 'auto', 'lir', or 'loopy'"
        )

    if backend == "lir":
        if has_schedule_transforms:
            try:
                from loopty.backends.lir_lower import lower_schedule_to_lir

                lir_kernel = lower_schedule_to_lir(schedule, check_soundness=False)
            except Exception as exc:
                return CReadbackReport(
                    name=name,
                    verdict="not read back",
                    evidence_label="not read back",
                    backend="lir-c99",
                    reason=f"cannot lower transformed schedule to LIR C99: {exc}",
                    not_read_construct=type(exc).__name__,
                )
            return verify_c_readback(lir_kernel, code=c_code)
        return verify_c_readback(schedule._term, code=c_code)

    if backend == "auto" and not has_schedule_transforms:
        # Prefer zero-loopy LIR C99 readback on untransformed C schedules unless
        # caller explicitly passed loopy-style C text or LIR cannot lower the term.
        lir_report = verify_c_readback(schedule._term, code=c_code)
        if lir_report.accepted or lir_report.refused:
            return lir_report
        # Fall through to loopy readback if available (e.g. CSR/complex/loopy C).

    try:
        from loopty.verify.read_back import read_back as legacy_read_back

        rb = legacy_read_back(schedule, code=c_code)
    except Exception as exc:
        if backend == "auto" and not has_schedule_transforms:
            return verify_c_readback(schedule._term, code=c_code)
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend="loopy-c99",
            reason=f"C readback unavailable: {exc}",
            not_read_construct=type(exc).__name__,
        )
    return report_from_legacy_read_back(rb)


def certify(
    schedule: Schedule,
    *,
    timeout: float = 600,
    flags: Sequence[str] | str = (),
    read_back: bool = True,
    c_code: str | None = None,
    read_back_backend: str = "auto",
) -> Certified:
    """The certificate of each step of ``schedule``, and what Lean says of it."""
    from loopty.verify.decided import Claim

    if isinstance(schedule, Claim):
        raise TypeError(
            f"{schedule.id} is a Claim, not a Schedule or DecidedFact; "
            "certify() requires a Schedule"
        )
    verdicts: list[Verdict] = []

    made = []
    term: Term | None = schedule._term
    while term is not None and (evidence := evidence_of(term)) is not None:
        made.append((term, evidence))
        term = evidence.source
    origin_term: Term = term if term is not None else schedule._term

    def one(step: str, write: Any, ref_term: Term) -> None:
        try:
            certificate = write()
        except (NoRule, NotExpressible) as exc:
            verdicts.append(Verdict(step, "not certified", str(exc)))
        else:
            verdict = check(certificate, timeout=timeout)
            if verdict.exact:
                bounds = _rounding_bounds_for(ref_term, verdict.exact, flags)
                if bounds:
                    verdict = dataclasses.replace(verdict, rounding_bounds=bounds)
            verdicts.append(verdict)

    from loopty.schedule.transform_certs import (
        apply_windows_to_program,
        written_batch,
        written_contract,
        written_rename,
    )

    for new, evidence in reversed(made):
        if evidence.record is None:
            verdicts.append(Verdict(
                evidence.by, "not certified",
                f"it makes another kernel, derived from {evidence.derived_from}",
            ))
            continue
        old, record = evidence.source, evidence.record
        if record.renamed:
            one(record.step, lambda: written_rename(old, new, record), old)  # noqa: B023
        elif record.lanes:
            one(record.step, lambda: written_batch(old, new, record), old)  # noqa: B023
        else:
            one(record.step, lambda: written(old, new, record), old)  # noqa: B023
    if schedule._precision_report is not None:  # a kernel of its own, with no record
        verdicts.append(Verdict(
            "precision", "not certified",
            f"no rule covers precision: {NO_RULE['precision']}",
        ))
    every = _loop_steps(schedule)
    steps = [step for step in every if step[0] not in _STORAGE_STEPS]
    storage = [step for step in every if step[0] in _STORAGE_STEPS]
    atomic = tuple(sorted(schedule._atomic))
    unknown = [
        name for name in dict.fromkeys(name for name, _ in steps)
        if name not in _LOOP_STEPS
    ]
    if unknown:
        verdicts.append(Verdict(
            _loop_text(schedule, steps), "not certified",
            "; ".join(
                f"no rule covers {name}: {NO_RULE.get(name, 'it is not in the table')}"
                for name in unknown
            ),
        ))
        verdicts += [
            Verdict(
                text, "not certified",
                "contract follows an uncertified loop step",
            )
            for _name, text in storage
        ]
    elif storage and schedule._windows:
        # 1. Certify loop moves sequentially before storage contraction.
        base_program: LeanProgram | None = None
        parallel_after: frozenset[str] = frozenset()
        term_after: Term | None = None
        record_after: Rewrite | None = None
        if steps or schedule._gone:
            def write_seq() -> Certificate:
                nonlocal base_program, parallel_after, term_after, record_after
                term_after, record_after, parallel_after = _loops_moved(schedule)
                cert_seq = written(
                    schedule._term, term_after, record_after,
                    parallel=frozenset(), unchanged=True,
                    assumptions=schedule._assumptions, atomic=atomic,
                )
                base_program = cert_seq.target
                return cert_seq

            one(_loop_text(schedule, steps), write_seq, origin_term)
        else:
            try:
                base_program = export(schedule._term)
            except NotExpressible as exc:
                verdicts.append(Verdict(
                    ".".join(text for _name, text in storage),
                    "not certified", str(exc),
                ))

        # 2. Certify storage contraction on the sequential program.
        contract_text = ".".join(text for _name, text in storage)
        contract_target: LeanProgram | None = None
        if base_program is not None:
            bp = base_program

            def write_contract() -> Any:
                nonlocal contract_target
                cert_c = written_contract(
                    bp, schedule._windows, schedule._term, contract_text,
                    assumptions=schedule._assumptions,
                )
                contract_target = cert_c.target
                return cert_c

            one(contract_text, write_contract, origin_term)

        # 3. If parallel tags are present, certify race-freedom on contracted cells.
        if (
            contract_target is not None
            and parallel_after
            and term_after is not None
            and record_after is not None
        ):
            ct = contract_target
            ta = term_after
            rec = record_after
            par = parallel_after

            def write_par() -> Certificate:
                par_raw = written(
                    schedule._term, ta, rec,
                    parallel=par, unchanged=True,
                    assumptions=schedule._assumptions, atomic=atomic,
                ).target
                par_prog = apply_windows_to_program(par_raw, schedule._windows)
                sizes = {name: k for k, name in enumerate(schedule._term.sizes)}
                given_list = [f"(.le (.const 0) (.var {k}))" for k in sizes.values()]
                writer_exp = _Export(schedule._term)
                given_list += [
                    writer_exp.condition(cond, sizes, schedule._term.stmts[0])
                    for cond in dict.fromkeys(
                        (*schedule._term.size_conditions, *schedule._assumptions)
                    )
                ]
                return _Writer(
                    f"parallel({', '.join(sorted(par))}) on contracted storage",
                    ct, par_prog, _joined("and", given_list or [_ALWAYS]),
                    atomic=atomic, identity=True,
                ).run()

            one(
                f"parallel({', '.join(sorted(par))}) on contracted storage",
                write_par,
                origin_term,
            )
    elif steps or schedule._gone:
        def write() -> Certificate:
            term, record, parallel = _loops_moved(schedule)
            return written(
                schedule._term, term, record, parallel=parallel, unchanged=True,
                assumptions=schedule._assumptions, atomic=atomic,
            )

        one(_loop_text(schedule, steps), write, origin_term)
    elif storage:
        verdicts += [
            Verdict(text, "not certified", "no active contracted window on schedule")
            for _name, text in storage
        ]
    # Collect rounding bounds from certified exact steps plus any schedule-level
    # reassociated sums (such as split_reduce, parallel_reduce, or vectorize).
    all_bounds: list[RoundingBound] = [
        bound for verdict in verdicts for bound in verdict.rounding_bounds
    ]
    covered = {bound.array for bound in all_bounds}
    regrouped_arrays: list[str] = list(sorted(schedule._reassoc))
    for new_term, evidence in reversed(made):
        record = evidence.record
        if record is None:
            continue
        if not record.step.startswith((
            "split(", "split_reduce(", "parallel_reduce(", "running(", "vectorize("
        )):
            continue
        old_stmts = {s.id: s for s in evidence.source.stmts}
        for _name, said in record.stmts:
            if isinstance(said, Added):
                continue
            for origin in said:
                if origin.law.kind in ("reassociated", "decided"):
                    src_stmt = old_stmts.get(origin.stmt)
                    if src_stmt is not None:
                        regrouped_arrays.append(src_stmt.assignee.array)
    extra_arrays = [
        arr for arr in dict.fromkeys(regrouped_arrays) if arr not in covered
    ]
    if extra_arrays:
        all_bounds.extend(_rounding_bounds_for(origin_term, extra_arrays, flags))
    c_readback_report: Any = None
    if read_back:
        has_transforms = bool(every) or bool(schedule._gone) or bool(schedule._windows)
        c_readback_report = _run_c_readback_for_schedule(
            schedule,
            has_schedule_transforms=has_transforms,
            c_code=c_code,
            backend=read_back_backend,
        )
    return Certified(
        schedule._term.name,
        tuple(schedule._term.sizes),
        tuple(verdicts),
        rounding_bounds=tuple(all_bounds),
        c_readback=c_readback_report,
    )


# }}}
