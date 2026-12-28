"""A traced term written as a program of ``verified/Program.lean``.

:func:`export` writes a :class:`~loopty.ir.term.Term` as a Lean ``Kernel``: the
same loops, guards, reads and writes that :mod:`loopty.ir.interpret` runs. The
two readings are compared by a test, not by a proof, so this module is part of
what a user of the Lean theorems trusts. It refuses what the Lean syntax cannot
say, and names it: :class:`NotExpressible`.

A reduction becomes an accumulator of its own, set once and updated once for
each term, in the order the interpreter adds the terms. A scalar argument is an
array of one cell with no subscript. A condition that Python evaluated and no
statement uses changes no memory, and is left out.

A term made from another one is written beside it with the labels of the old
statements and, as the point of each instance, the old loops there: see
:class:`Placed`. :mod:`loopty.schedule.certificate` compares the two.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Abs, Extremum, render

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.promotion import _integer_literal, _subtrahend
from loopty.ir.term import Access, Reduction, Stmt, Term, subtracted
from loopty.ir.trace import Masked

__all__ = ["LeanProgram", "NotExpressible", "Placed", "export"]


class NotExpressible(ValueError):
    """A term the Lean syntax cannot say, with the part that stops it."""


@dataclass(frozen=True)
class LeanProgram:
    """A term as Lean text.

    Attributes:
        text: A Lean term of type ``Loopty.Kernel``.
        sizes: The size each of the first integer variables stands for.
        scratch: The arrays no caller sees, the accumulators among them.
        statements: For each label the statement it came from, and what it does
            there: ``"store"``, or ``"start"`` or ``"add"`` of an accumulator.
        code: The part of ``text`` of type ``Loopty.Code``.
        loops: The names of the loops and binders around the assignment with
            each label.
        accumulators: The accumulators of each statement.
    """

    text: str
    sizes: tuple[str, ...]
    scratch: tuple[str, ...]
    statements: tuple[tuple[str, str], ...]
    code: str = ""
    loops: tuple[tuple[int, tuple[str, ...]], ...] = ()
    accumulators: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def definition(self, name: str) -> str:
        """The Lean definition of this program under ``name``."""
        sizes = ", ".join(f"{k} = {size}" for k, size in enumerate(self.sizes))
        said = f"/-- Sizes: {sizes or 'none'}. -/"
        return f"{said}\ndef {name} : Kernel :=\n{self.text}\n"


@dataclass(frozen=True)
class Placed:
    """The old statement that a statement runs, and the old loops there.

    ``at`` gives each old loop, outermost first, in the new loops and the sizes.
    With ``unchanged`` the expressions of the statement are still written in the
    old loops, and only its domain is in the new ones. ``part`` is ``"start"`` or
    ``"step"`` where the statement runs that part of the old one's sum, and ``at``
    then ends with the binders of the sum at a step.
    """

    stmt: str
    at: tuple[tuple[str, Any], ...]
    unchanged: bool = False
    part: str = "whole"


def export(
    term: Term,
    source: LeanProgram | None = None,
    placed: Mapping[str, Placed] | None = None,
    parallel: Set[str] = frozenset(),
) -> LeanProgram:
    """``term`` as a Lean program, or :class:`NotExpressible`.

    With ``source``, the program of the term it was made from, ``placed`` has the
    old statement of each statement, and the two programs share their labels and
    accumulators. The loops in ``parallel`` promise no order.
    """
    return _Export(term, source, placed, parallel).program()


#: An affine expression: the coefficient of each atom's Lean text, and the
#: constant under the empty text.
_Affine = dict[str, int]
#: What each name in scope stands for: an integer variable, or an expression in them.
_Scope = Mapping[str, int | _Affine]

_COMPARED = ("==", "!=", "<", "<=", ">", ">=")

_BINARY = (
    (QUOTIENT_TYPES, "/"),
    (FLOORDIV_TYPES, "//"),
    (REMAINDER_TYPES, "%"),
)

_CHAINED = (
    (BITWISE_AND_TYPES, "&"),
    (BITWISE_OR_TYPES, "|"),
    (BITWISE_XOR_TYPES, "^"),
)


def _quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


# {{{ Lean text of integers and conditions


def _constant(value: int) -> str:
    return f"(.const {value})" if value >= 0 else f"(.const ({value}))"


def _ix(affine: _Affine) -> str:
    """The Lean ``Ix`` of an affine expression, its terms in one fixed order."""
    parts = []
    for atom, coefficient in sorted(affine.items()):
        if not atom or not coefficient:
            continue
        shown = str(coefficient) if coefficient > 0 else f"({coefficient})"
        parts.append(atom if coefficient == 1 else f"(.mul {shown} {atom})")
    constant = affine.get("", 0)
    if constant or not parts:
        parts.append(_constant(constant))
    out = parts[0]
    for part in parts[1:]:
        out = f"(.add {out} {part})"
    return out


def _plus(a: _Affine, b: _Affine, scale: int = 1) -> _Affine:
    out = dict(a)
    for atom, coefficient in b.items():
        out[atom] = out.get(atom, 0) + scale * coefficient
    return {atom: value for atom, value in out.items() if value}


def _joined(word: str, parts: Sequence[str]) -> str:
    out = parts[0]
    for part in parts[1:]:
        out = f"(.{word} {out} {part})"
    return out


def _nonnegative(affine: _Affine) -> str:
    return f"(.le (.const 0) {_ix(affine)})"


def _var(k: int) -> str:
    return f"(.var {k})"


# }}}


# {{{ isl sets


def _of_aff(aff: isl.Aff, scope: _Scope, what: str) -> _Affine:
    """An isl affine expression whose dimensions are all in ``scope``."""
    scale = aff.get_denominator_val()

    def whole(value: isl.Val) -> int:
        return value.mul(scale).to_python()

    out: _Affine = {"": whole(aff.get_constant_val())}
    for kind in (isl.dim_type.param, isl.dim_type.in_):
        for k in range(aff.dim(kind)):
            coefficient = whole(aff.get_coefficient_val(kind, k))
            if coefficient:
                name = aff.get_dim_name(kind, k)
                out = _plus(out, _in_scope(name, scope, what), coefficient)
    for k in range(aff.dim(isl.dim_type.div)):
        coefficient = whole(aff.get_coefficient_val(isl.dim_type.div, k))
        if coefficient:
            # isl's floor is taken by _of_aff of the div, whose own scale it is
            out = _plus(out, _of_aff(aff.get_div(k), scope, what), coefficient)
    if scale.is_one():
        return out
    return {f"(.div {_ix(out)} {scale.to_python()})": 1}


def _in_scope(name: str, scope: _Scope, what: str) -> _Affine:
    if name not in scope:
        raise NotExpressible(
            f"{what} uses {name}, which is neither a size nor a loop around it"
        )
    found = scope[name]
    return {_var(found): 1} if isinstance(found, int) else found


def _constraints(domain: isl.Set, scope: _Scope, what: str) -> list[list[str]]:
    """The conditions of each piece of ``domain``, a point being in one of them.

    isl keeps a condition that follows from the others, or not, by how the set was
    made. They are left out, so that equal domains give equal text.
    """
    pieces = []
    for basic in domain.compute_divs().get_basic_sets():
        conditions = []
        for constraint in basic.remove_redundancies().get_constraints():
            affine = _of_aff(constraint.get_aff(), scope, what)
            if constraint.is_equality():
                conditions.append(f"(.eq {_ix(affine)} (.const 0))")
            else:
                conditions.append(_nonnegative(affine))
        pieces.append(sorted(conditions))
    return pieces


def _membership(pieces: list[list[str]], implied: Set[str]) -> str | None:
    """Whether a point is in one of ``pieces``; ``None`` where the loops say so."""
    if not pieces:
        return "(.le (.const 1) (.const 0))"
    alternatives = []
    for piece in pieces:
        conditions = [text for text in piece if text not in implied]
        if not conditions:
            return None
        alternatives.append(_joined("and", conditions))
    return _joined("or", alternatives)


def _ends(
    domain: isl.Set, name: str, inside: Sequence[str], scope: _Scope, what: str
) -> tuple[list[_Affine], list[_Affine]]:
    """Every first and last value of the loop ``name``, one for each case.

    The loop may run past a case that does not hold, never short of one that
    does: each statement is guarded by its whole domain.
    """
    for inner in inside:
        domain = domain.project_out(
            isl.dim_type.set, domain.find_dim_by_name(isl.dim_type.set, inner), 1
        )
    position = domain.find_dim_by_name(isl.dim_type.set, name)
    after = domain.dim(isl.dim_type.set) - position - 1
    for start, count in ((position + 1, after), (0, position)):
        domain = domain.move_dims(
            isl.dim_type.param, domain.dim(isl.dim_type.param),
            isl.dim_type.set, start, count,
        )
    found: tuple[list[_Affine], list[_Affine]] = ([], [])
    try:
        for end, values in zip((domain.dim_min(0), domain.dim_max(0)), found,
                               strict=True):
            for _, aff in end.get_pieces():
                values.append(_of_aff(aff, scope, what))
    except isl.Error as exc:
        raise NotExpressible(f"{what} gives the loop {name} no bounds") from exc
    return found


def _range(
    ends: Sequence[tuple[list[_Affine], list[_Affine]]], var: str
) -> tuple[str, str, set[str]]:
    """The bounds of a loop shared by several domains, and what they imply."""
    lows = {_ix(low): low for found, _ in ends for low in found}
    highs = {
        _ix(_plus(high, {"": 1})): high for _, found in ends for high in found
    }
    if not lows or not highs:
        return "(.const 0)", "(.const 0)", set()
    implied = set()
    if len(lows) == 1:
        implied.update(_nonnegative(_plus({var: 1}, low, -1)) for low in lows.values())
    if len(highs) == 1:
        implied.update(
            _nonnegative(_plus(high, {var: 1}, -1)) for high in highs.values()
        )
    return _joined("min", sorted(lows)), _joined("max", sorted(highs)), implied


# }}}


class _Export:
    def __init__(
        self,
        term: Term,
        source: LeanProgram | None = None,
        placed: Mapping[str, Placed] | None = None,
        parallel: Set[str] = frozenset(),
    ) -> None:
        self.term = term
        self.source = source
        self.placed = placed or {}
        self.parallel = parallel
        self.statements: list[tuple[str, str]] = []
        self.accumulators: list[str] = []
        #: The accumulators and the assignments of each statement so far.
        self.own: dict[str, list[str]] = {}
        self.count: dict[str, int] = {}
        #: The loops and binders around what is being written, and around each
        #: assignment written.
        self.inside: tuple[str, ...] = ()
        self.loops: list[tuple[int, tuple[str, ...]]] = []
        self.around: Set[str] = frozenset()
        self.arrays = term.array_types
        self.scalars = {name for name, _ in term.params if name not in self.arrays}
        for name, typ in self.arrays.items():
            if any(typ.ragged):
                raise NotExpressible(
                    f"{name} is ragged: the length of a row is read from data"
                )
            if getattr(typ.domain, "union", False):
                raise NotExpressible(f"{name} is laid out over a union of domains")
        if term.checks:
            raise NotExpressible(
                f"{term.name} checks its data while it runs and may stop: "
                f"{term.checks[0][1]}"
            )

    def program(self) -> LeanProgram:
        sizes = tuple(self.term.sizes)
        scope = {name: k for k, name in enumerate(sizes)}
        members = [(stmt, scope, frozenset()) for stmt in self.term.stmts]
        code = self.block(members, 0, len(sizes), 1)
        scratch = (
            *(name for name, _ in self.term.temporaries if name != self.term.result),
            *self.accumulators,
        )
        named = ", ".join(map(_quoted, scratch))
        text = f"  {{ scratch := [{named}], code :=\n{code} }}"
        statements = tuple(self.statements)
        accumulators = tuple((name, tuple(own)) for name, own in self.own.items())
        if self.source is not None:
            scratch, statements = self.source.scratch, self.source.statements
            text = f"  {{ scratch := [{', '.join(map(_quoted, scratch))}], code :=\n"
            text += f"{code} }}"
        return LeanProgram(
            text, sizes, scratch, statements, code, tuple(self.loops), accumulators
        )

    # {{{ the loop tree

    def block(
        self,
        members: Sequence[tuple[Stmt, dict[str, int], frozenset[str]]],
        level: int,
        depth: int,
        indent: int,
    ) -> str:
        """The statements and loops of one level, in the interpreter's order."""
        groups: dict[tuple[int, bool], list] = {}
        for member in members:
            stmt = member[0]
            nested = len(stmt.inames) > level
            position = stmt.order[level] if level < len(stmt.order) else 0
            groups.setdefault((position, nested), []).append(member)
        out = []
        for (_, nested), group in sorted(groups.items(), key=lambda item: item[0]):
            if nested:
                out.append(self.loop(group, level, depth, indent))
            else:
                out.extend(self.statement(*member, depth, indent) for member in group)
        return _sequence(out, indent)

    def loop(self, members: Sequence, level: int, depth: int, indent: int) -> str:
        ends = []
        for stmt, scope, _ in members:
            ends.append(_ends(
                stmt.domain, stmt.inames[level], stmt.inames[level + 1:], scope,
                f"the domain of {self.said(stmt)}",
            ))
        low, high, implied = _range(ends, _var(depth))
        inside = [
            (stmt, {**scope, stmt.inames[level]: depth}, known | implied)
            for stmt, scope, known in members
        ]
        body = self.block(inside, level + 1, depth + 1, indent + 1)
        parallel = {stmt.inames[level] in self.parallel for stmt, _, _ in members}
        if len(parallel) > 1:
            raise NotExpressible("one loop is parallel for some of its statements")
        return _loop(low, high, body, indent, parallel.pop())

    # }}}

    # {{{ statements

    def said(self, stmt: Stmt) -> str:
        return stmt.text or stmt.id

    def statement(
        self, stmt: Stmt, scope: dict[str, int], implied: frozenset[str],
        depth: int, indent: int,
    ) -> str:
        what = f"the domain of {self.said(stmt)}"
        pieces = _constraints(stmt.domain, scope, what)
        conditions = [_membership(pieces, implied)]
        self.inside = stmt.inames
        placed = self.placed.get(stmt.id)
        # The loops around the statement, by their variables, or the old ones there.
        point = [_var(k) for k in range(len(self.term.sizes), depth)]
        if placed is not None:
            old = {
                name: self.integer(value, scope, f"the old loop {name}")
                for name, value in placed.at
            }
            point = [_ix(value) for value in old.values()]
            if placed.unchanged:
                scope = {name: scope[name] for name in self.term.sizes} | old
        if stmt.guard is not None:
            conditions.append(self.condition(stmt.guard, scope, stmt))
        # What holds around the reductions, which their domains say again.
        self.around = implied.union(*pieces) if len(pieces) == 1 else implied
        before: list[str] = []
        inner = indent + any(conditions)
        value = self.value(stmt.expr, scope, stmt, point, before, inner)
        target = self.access(stmt.assignee.array, stmt.assignee.indices, scope, stmt)
        store = self.assign(stmt, "store", point, value, target, inner)
        code = _sequence([*before, store], inner)
        return _guarded(conditions, code, indent)

    def assign(
        self, stmt: Stmt, role: str, point: Sequence[str], value: str, target: str,
        indent: int,
    ) -> str:
        label = len(self.statements)
        self.statements.append((stmt.id, role))
        if self.source is not None:
            count = self.count[stmt.id] = self.count.get(stmt.id, 0) + 1
            label = self.label(stmt, role, count - 1)
        self.loops.append((label, self.inside))
        pad = "  " * (indent + 1)
        return (
            f"{pad}(.assign ⟨{label}, [{', '.join(point)}],\n"
            f"{pad}  {value},\n{pad}  {target}⟩)"
        )

    def label(self, stmt: Stmt, role: str, k: int) -> int:
        """The label of the old assignment that this one, the ``k``-th, runs."""
        assert self.source is not None
        old, part = self.placed[stmt.id].stmt, self.placed[stmt.id].part
        labels = [
            label for label, (name, _) in enumerate(self.source.statements)
            if name == old
        ]
        if part != "whole" and role == "store":
            # The sum starts, takes a step and is stored last in its statement.
            return labels[-3 if part == "start" else -2]
        if k >= len(labels) or self.source.statements[labels[k]][1] != role:
            raise NotExpressible(
                f"{self.said(stmt)} has other reductions than the statement it runs"
            )
        return labels[k]

    def accumulator(self, stmt: Stmt, op: str) -> str:
        """The name of the next accumulator of a statement."""
        own = self.own.setdefault(stmt.id, [])
        name = f"{stmt.id}.{op}{len(self.accumulators)}"
        if self.source is not None:
            old = self.placed[stmt.id]
            names = dict(self.source.accumulators).get(old.stmt, ())
            # The sum that is written out has the first, and needs none now.
            names = names[old.part == "step":]
            if len(own) < len(names):
                name = names[len(own)]
        self.accumulators.append(name)
        own.append(name)
        return name

    def access(
        self, array: str, indices: Sequence[Any], scope: _Scope, stmt: Stmt
    ) -> str:
        if array not in self.arrays:
            raise NotExpressible(f"{array} is subscripted and is not an array")
        subscripts = [
            _ix(self.integer(
                index, scope,
                f"the subscript {array}[{', '.join(map(_shown, indices))}] "
                f"in {self.said(stmt)}",
            ))
            for index in indices
        ]
        return f"⟨{_quoted(array)}, [{', '.join(subscripts)}]⟩"

    # }}}

    # {{{ integers and conditions

    def integer(self, node: Any, scope: _Scope, what: str) -> _Affine:
        """An integer expression of the sizes and the loops."""
        if _integer_literal(node):
            return {"": int(node)} if node else {}
        if isinstance(node, VAR_TYPES):
            return _in_scope(node.name, scope, what)
        if isinstance(node, ADD_TYPES):
            out: _Affine = {}
            for child in node.children:
                out = _plus(out, self.integer(child, scope, what))
            return out
        if isinstance(node, PRODUCT_TYPES):
            out = {"": 1}
            for child in node.children:
                factor = self.integer(child, scope, what)
                if set(out) <= {""}:
                    out, factor = factor, out
                if not set(factor) <= {""}:
                    raise NotExpressible(f"{what} multiplies {_shown(node)}")
                out = _plus({}, out, factor.get("", 0))
            return out
        if isinstance(node, FLOORDIV_TYPES | REMAINDER_TYPES):
            divisor = node.denominator
            if _integer_literal(divisor) and divisor > 0:
                word = "div" if isinstance(node, FLOORDIV_TYPES) else "mod"
                inside = _ix(self.integer(node.numerator, scope, what))
                return {f"(.{word} {inside} {int(divisor)})": 1}
        if isinstance(node, Extremum | prim.Min | prim.Max):
            word, arguments = _extremum(node)
            parts = [_ix(self.integer(child, scope, what)) for child in arguments]
            return {_joined(word, parts): 1}
        if isinstance(node, Access | SUBSCRIPT_TYPES):
            raise NotExpressible(f"{what} depends on data, {_shown(node)}")
        raise NotExpressible(f"{what} computes {_shown(node)}")

    def condition(self, node: Any, scope: _Scope, stmt: Stmt) -> str:
        """A condition on the sizes and the loops."""
        what = f"the condition {_shown(node)} of {self.said(stmt)}"
        if isinstance(node, bool | np.bool_):
            return f"(.le (.const {0 if node else 1}) (.const 0))"
        if isinstance(node, COMPARISON_TYPES) and node.operator in _COMPARED:
            left = self.integer(node.left, scope, what)
            right = self.integer(node.right, scope, what)
            op = node.operator
            if op in (">", ">="):
                left, right, op = right, left, op.replace(">", "<")
            if op == "<":
                left = _plus(left, {"": 1})
            if op in ("<", "<="):
                return f"(.le {_ix(left)} {_ix(right)})"
            equal = f"(.eq {_ix(left)} {_ix(right)})"
            return equal if op == "==" else f"(.not {equal})"
        if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            word = "and" if isinstance(node, LOGICAL_AND_TYPES) else "or"
            parts = [self.condition(child, scope, stmt) for child in node.children]
            return _joined(word, parts)
        if isinstance(node, LOGICAL_NOT_TYPES):
            return f"(.not {self.condition(node.child, scope, stmt)})"
        raise NotExpressible(f"{what} is not one on sizes and loops")

    # }}}

    # {{{ values

    def value(
        self, node: Any, scope: dict[str, int], stmt: Stmt, point: Sequence[str],
        before: list[str], indent: int,
    ) -> str:
        """The Lean ``Expr`` of a value, grouped as the interpreter computes it.

        The code that fills the accumulators of the reductions in it is added to
        ``before``. ``point`` holds the loops and binders around ``node``.
        """

        def value(child: Any) -> str:
            return self.value(child, scope, stmt, point, before, indent)

        def chain(op: str, children: Sequence[Any]) -> str:
            out = value(children[0])
            for child in children[1:]:
                out = f"(.bin {_quoted(op)} {out} {value(child)})"
            return out

        if _integer_literal(node) and not isinstance(node, np.generic):
            return f"(.index {_constant(node)})"
        if isinstance(node, bool | int | float | complex | np.generic):
            return f"(.lit {_quoted(repr(node))})"
        if isinstance(node, VAR_TYPES):
            if node.name in scope:
                return f"(.index {_ix(_in_scope(node.name, scope, node.name))})"
            if node.name in self.scalars:
                return f"(.read ⟨{_quoted(node.name)}, []⟩)"
            raise NotExpressible(
                f"{self.said(stmt)} uses {node.name}, which is read from data"
            )
        if isinstance(node, Access):
            return f"(.read {self.access(node.array, node.indices, scope, stmt)})"
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            return f"(.read {self.access(node.aggregate.name, index, scope, stmt)})"
        if isinstance(node, Reduction):
            return self.reduction(node, scope, stmt, point, before, indent)
        if isinstance(node, ADD_TYPES):
            out = value(node.children[0])
            for k, child in enumerate(node.children[1:], start=1):
                op = "+"
                if subtracted(node, k):
                    # as the interpreter reads them: a - x, and a - 1 for a + -1
                    operand = _subtrahend(child)
                    if operand is not None:
                        op, child = "-", operand
                    elif _integer_literal(child):
                        op, child = "-", -child
                out = f"(.bin {_quoted(op)} {out} {value(child)})"
            return out
        if isinstance(node, PRODUCT_TYPES):
            negated = _subtrahend(node)
            if negated is not None:
                return f'(.un "-" {value(negated)})'
            return chain("*", node.children)
        for kind, op in _CHAINED:
            if isinstance(node, kind):
                return chain(op, node.children)
        for kind, op in _BINARY:
            if isinstance(node, kind):
                return chain(op, (node.numerator, node.denominator))
        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            op = "<<" if isinstance(node, LEFT_SHIFT_TYPES) else ">>"
            return chain(op, (node.shiftee, node.shift))
        if isinstance(node, POWER_TYPES):
            return chain("**", (node.base, node.exponent))
        if isinstance(node, COMPARISON_TYPES) and node.operator in _COMPARED:
            return chain(node.operator, (node.left, node.right))
        if isinstance(node, LOGICAL_AND_TYPES):
            return chain("&&", node.children)
        if isinstance(node, LOGICAL_OR_TYPES):
            return chain("||", node.children)
        if isinstance(node, LOGICAL_NOT_TYPES):
            return f'(.un "!" {value(node.child)})'
        if isinstance(node, IF_TYPES):
            parts = map(value, (node.condition, node.then, node.else_))
            return f'(.tern "?:" {" ".join(parts)})'
        if isinstance(node, Extremum | prim.Min | prim.Max):
            return chain(*_extremum(node))
        if isinstance(node, Abs):
            return f'(.un "abs" {value(node.operand)})'
        if isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
            word = {1: "un", 2: "bin", 3: "tern"}.get(len(node.parameters))
            if word is None:
                raise NotExpressible(
                    f"{_shown(node)} in {self.said(stmt)} is a call with "
                    f"{len(node.parameters)} arguments"
                )
            called = " ".join(map(value, node.parameters))
            return f"(.{word} {_quoted(node.function.name)} {called})"
        raise NotExpressible(
            f"{self.said(stmt)} computes {_shown(node)}, a {type(node).__name__}"
        )

    def reduction(
        self, node: Reduction, scope: dict[str, int], stmt: Stmt,
        point: Sequence[str], before: list[str], indent: int,
    ) -> str:
        """The read of an accumulator, filled by code added to ``before``."""
        if node.op not in ("sum", "max", "min"):
            raise NotExpressible(f"{self.said(stmt)} takes an {node.op}")
        name = self.accumulator(stmt, node.op)
        cell = f"⟨{_quoted(name)}, [{', '.join(point)}]⟩"
        if node.op == "sum":
            start, op = "(.index (.const 0))", "+"
        else:
            start = f'(.lit "{"-inf" if node.op == "max" else "inf"}")'
            op = f"reduce_{node.op}"
        kept = None
        if node.dtype is not None and node.op == "sum":
            from loopty.ir.contract import compiled_storage

            storage = compiled_storage(node.dtype)
            assert storage is not None
            kept = f'(.lit {_quoted(repr(storage.type(0)))})'
            start = kept

        around = self.around
        names = node.domain.get_var_names(isl.dim_type.set)
        free = [each for each in names if each not in scope]
        what = f"the domain of a {node.op} in {self.said(stmt)}"
        depth = len(self.term.sizes) + len(self.inside)
        inner_scope, bounds, implied = dict(scope), [], set(around)
        for k, each in enumerate(free):
            ends = _ends(node.domain, each, free[k + 1:], inner_scope, what)
            low, high, known = _range([ends], _var(depth + k))
            bounds.append((low, high))
            implied |= known
            inner_scope[each] = depth + k
        pieces = _constraints(node.domain, inner_scope, what)
        conditions = [_membership(pieces, implied)]
        body = node.body
        if isinstance(body, Masked):
            conditions.append(self.condition(body.condition, inner_scope, stmt))
            body = body.then
        inner_point = [*point, *(_var(depth + k) for k in range(len(free)))]
        inner = indent + len(free) + any(conditions)
        nested: list[str] = []
        outside = self.inside
        self.inside = (*outside, *free)
        self.around = implied.union(*pieces) if len(pieces) == 1 else implied
        item = self.value(body, inner_scope, stmt, inner_point, nested, inner)
        self.around = around
        if kept is not None:
            item = f'(.bin "cast" {item} {kept})'
        self.inside = outside
        first = self.assign(stmt, "start", point, start, cell, indent)
        self.inside = (*outside, *free)
        update = self.assign(
            stmt, "add", inner_point, f"(.bin {_quoted(op)} (.read {cell}) {item})",
            cell, inner,
        )
        self.inside = outside
        code = _sequence([*nested, update], inner)
        code = _guarded(conditions, code, inner - any(conditions))
        for k, (low, high) in reversed(list(enumerate(bounds))):
            code = _loop(low, high, code, indent + k)
        before.extend([first, code])
        return f"(.read {cell})"

    # }}}


def _extremum(node: Any) -> tuple[str, Sequence[Any]]:
    if isinstance(node, Extremum):
        return node.function, node.arguments
    return ("min" if isinstance(node, prim.Min) else "max"), node.children


def _shown(node: Any) -> str:
    try:
        return render(node)
    except Exception:  # noqa: BLE001 - only the words of a refusal
        return str(node)


# {{{ Lean text of code


def _sequence(parts: Sequence[str], indent: int) -> str:
    """``parts`` one after another, as nested pairs."""
    pad = "  " * (indent + 1)
    if not parts:
        return f"{pad}.skip"
    out = parts[-1]
    for part in reversed(parts[:-1]):
        out = f"{pad}(.seq\n{part}\n{out})"
    return out


def _loop(
    low: str, high: str, body: str, indent: int, parallel: bool = False
) -> str:
    said = "true" if parallel else "false"
    return f"{'  ' * (indent + 1)}(.loop {said} {low} {high}\n{body})"


def _guarded(conditions: Sequence[str | None], code: str, indent: int) -> str:
    said = [text for text in conditions if text is not None]
    if not said:
        return code
    return f"{'  ' * (indent + 1)}(.guard {_joined('and', said)}\n{code})"


# }}}
