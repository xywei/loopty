"""ISL proposal writer for schedule certificates."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl

from loopty.ir.lean_program import (
    LeanProgram,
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
from loopty.schedule.certificate.reader import (
    _adds,
    _in_place,
    _Node,
    _read,
    _said,
    _Site,
    _sites,
    _without,
)
from loopty.schedule.certificate.types import (
    Certificate,
    Image,
    Move,
    NoRule,
    Place,
    Reason,
    Seen,
)
from loopty.schedule.rewrites import Added, Rewrite

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term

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

