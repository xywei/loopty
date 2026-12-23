"""The C that was read, and its schedule, as programs of ``verified/Program.lean``.

Lean's syntax has no product of two sizes, so both are written at given sizes. A
cell is an array and its address. The label of a statement is its place in the
pairing :mod:`loopty.verify.read_back` made. A wrong pairing can only make Lean
refuse.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import islpy as isl

from loopty.ir.lean_program import (
    NotExpressible,
    _Affine,
    _constraints,
    _ends,
    _guarded,
    _ix,
    _joined,
    _loop,
    _membership,
    _nonnegative,
    _plus,
    _quoted,
    _range,
    _sequence,
    _var,
)
from loopty.verify import c_reader as c

__all__ = ["programs"]

_Places = Mapping[str, int]


def programs(
    name: str, function: c.Function, pairs: Sequence[Any], sizes: Mapping[str, int]
) -> str:
    """The two Lean definitions, the schedule's first."""
    writer = _Writer(sizes, {id(pair.leaf.assign): k for k, pair in enumerate(pairs)})
    parts = {
        "kernel": writer.schedule(list(enumerate(pairs)), 0, 1),
        "c": writer.block(function.body, {}, 1),
    }
    shown = ", ".join(f"{size} = {value}" for size, value in sizes.items())
    return "\n".join(
        f"/-- Sizes: {shown or 'none'}. -/\ndef {name}_{side} : Kernel :=\n"
        f"  {{ scratch := [], code :=\n{code} }}\n"
        for side, code in parts.items()
    )


def _constant(value: _Affine) -> int | None:
    return value.get("", 0) if set(value) <= {""} else None


class _Writer:
    def __init__(self, sizes: Mapping[str, int], labels: dict[int, int]) -> None:
        self.sizes = sizes
        self.labels = labels

    # {{{ integers

    def index(self, node: c.Expr, places: _Places) -> _Affine:
        """An integer expression, its arithmetic on sizes done in C's types."""
        out = self._index(node, places)
        value = _constant(out)
        if value is not None:
            least, most = c.RANGES[node.type]
            if not least <= value <= most:
                raise NotExpressible(
                    f"{c.show(node)} is {value} at these sizes, past {node.type}"
                )
        return out

    def _index(self, node: c.Expr, places: _Places) -> _Affine:
        if node.type not in c.RANGES or isinstance(node, c.Read | c.Call | c.Choice):
            raise NotExpressible(f"{c.show(node)} is not an index of sizes and loops")
        if isinstance(node, c.Num):
            return {"": int(node.value)} if node.value else {}
        if isinstance(node, c.Var):
            if node.name in places:
                return {_var(places[node.name]): 1}
            if node.name not in self.sizes:
                raise NotExpressible(f"the size {node.name} is not given")
            return {"": int(self.sizes[node.name])}
        if isinstance(node, c.Cast):
            return self.index(node.arg, places)
        args = [self.index(arg, places) for arg in node.args]
        if node.op == "neg":
            return _plus({}, args[0], -1)
        if node.op in ("+", "-"):
            return _plus(args[0], args[1], 1 if node.op == "+" else -1)
        by = _constant(args[-1])
        if node.op == "*":
            if by is None:
                args.reverse()
                by = _constant(args[-1])
            if by is not None:
                return _plus({}, args[0], by)
        if node.op in ("/", "%", "//", "mod") and by is not None and by > 0:
            return self.divided(node.op, args[0], by)
        raise NotExpressible(f"{c.show(node)} is not linear at these sizes")

    @staticmethod
    def divided(op: str, over: _Affine, by: int) -> _Affine:
        """A quotient. C cuts toward zero, and Lean's ``div`` rounds down.

        So ``a / d`` is ``max(a, 0) / d - max(-a, 0) / d`` with Lean's division.
        """
        if op == "mod":
            return {f"(.mod {_ix(over)} {by})": 1}
        if op == "//":
            return {f"(.div {_ix(over)} {by})": 1}
        up, down = (
            f"(.div (.max {_ix(_plus({}, over, sign))} (.const 0)) {by})"
            for sign in (1, -1)
        )
        cut = {up: 1, down: -1}
        return cut if op == "/" else _plus(over, cut, -by)

    def condition(self, node: c.Expr, places: _Places) -> str:
        if not isinstance(node, c.Op) or node.op not in c.TESTS:
            raise NotExpressible(f"{c.show(node)} is not a condition on sizes")
        if node.op in ("&&", "||"):
            word = "and" if node.op == "&&" else "or"
            return _joined(word, [self.condition(arg, places) for arg in node.args])
        if node.op == "!":
            return f"(.not {self.condition(node.args[0], places)})"
        left, right = (self.index(arg, places) for arg in node.args)
        op = node.op
        if op in (">", ">="):
            left, right, op = right, left, op.replace(">", "<")
        if op == "<":
            left = _plus(left, {"": 1})
        if op in ("<", "<="):
            return f"(.le {_ix(left)} {_ix(right)})"
        equal = f"(.eq {_ix(left)} {_ix(right)})"
        return equal if op == "==" else f"(.not {equal})"

    # }}}

    # {{{ values

    def value(self, node: c.Expr, places: _Places) -> str:
        """The Lean ``Expr`` of a value, each operation named with its type."""
        if node.type in c.RANGES:
            try:
                return f"(.index {_ix(self.index(node, places))})"
            except NotExpressible:
                pass  # it reads data: an operation on values
        if isinstance(node, c.Num):
            return f"(.lit {_quoted(f'{node.value!r}:{node.type}')})"
        if isinstance(node, c.Read):
            return f"(.read {self.access(node, places)})"
        if isinstance(node, c.Var):
            return f"(.read ⟨{_quoted(node.name)}, []⟩)"
        if isinstance(node, c.Cast):
            name, args = "cast", (node.arg,)
        elif isinstance(node, c.Choice):
            name, args = "?:", (node.test, node.then, node.other)
        elif isinstance(node, c.Call):
            name, args = "**" if node.name == "pow" else node.name, node.args
            if name == "**":
                args = (args[0], _whole(args[1]))
        else:
            name, args = node.op, node.args
            if name in c.TESTS:
                name = f"{name} of {args[0].type}"
        literal = _negated(node)
        if literal is not None:
            return self.value(literal, places)
        word = {1: "un", 2: "bin", 3: "tern"}[len(args)]
        shown = " ".join(self.value(arg, places) for arg in args)
        return f"(.{word} {_quoted(f'{name}:{node.type}')} {shown})"

    def access(self, node: c.Read, places: _Places) -> str:
        if node.index is None:
            return f"⟨{_quoted(node.name)}, []⟩"
        return f"⟨{_quoted(node.name)}, [{_ix(self.index(node.index, places))}]⟩"

    def assign(
        self, label: int, target: c.Read, value: c.Expr, places: _Places, indent: int
    ) -> str:
        pad = "  " * (indent + 1)
        point = ", ".join(_var(k) for k in range(len(places)))
        return (
            f"{pad}(.assign ⟨{label}, [{point}],\n{pad}  {self.value(value, places)},"
            f"\n{pad}  {self.access(target, places)}⟩)"
        )

    # }}}

    # {{{ the C

    def block(self, body: Sequence[c.Stmt], places: _Places, indent: int) -> str:
        return _sequence([self.stmt(each, places, indent) for each in body], indent)

    def stmt(self, stmt: c.Stmt, places: _Places, indent: int) -> str:
        if isinstance(stmt, c.Assign):
            # a statement that was not paired runs nowhere, and has no label
            label = self.labels.setdefault(id(stmt), len(self.labels))
            return self.assign(label, stmt.target, stmt.value, places, indent)
        if isinstance(stmt, c.If):
            code = self.block(stmt.body, places, indent + 1)
            return _guarded([self.condition(stmt.test, places)], code, indent)
        inside = {**places, stmt.var: len(places)}
        counter = {_var(len(places)): 1}
        lows = list(self.cases(stmt.low, places, []))
        highs = list(self.cases(stmt.high, places, []))
        guards = []
        for ends, sign in ((lows, 1), (highs, -1)):
            if len(ends) > 1:
                past = [_plus(_plus({}, counter, sign), end, -sign) for _, end in ends]
                guards.append(_joined("or", [
                    _joined("and", [*tests, _nonnegative(over)])
                    for (tests, _), over in zip(ends, past, strict=True)
                ]))
        low = _joined("min", [_ix(end) for _, end in lows])
        high = _joined("max", [_ix(_plus(end, {"": 1})) for _, end in highs])
        code = self.block(stmt.body, inside, indent + 1 + bool(guards))
        return _loop(low, high, _guarded(guards, code, indent + 1), indent)

    def cases(
        self, node: c.Expr, places: _Places, tests: list[str]
    ) -> Iterator[tuple[list[str], _Affine]]:
        """The values of a bound, each with the conditions it is taken under."""
        if isinstance(node, c.Cast):
            yield from self.cases(node.arg, places, tests)
        elif isinstance(node, c.Choice):
            test = self.condition(node.test, places)
            yield from self.cases(node.then, places, [*tests, test])
            yield from self.cases(node.other, places, [*tests, f"(.not {test})"])
        else:
            yield tests, self.index(node, places)

    # }}}

    # {{{ the schedule

    def schedule(self, members: Sequence[Any], level: int, indent: int) -> str:
        """The paired instructions, under the loops of the schedule."""
        out, at = [], 0
        while at < len(members):
            _, pair = members[at]
            loops = pair.statement.loops
            if len(loops) == level:
                out.append(self.instruction(*members[at], indent))
                at += 1
                continue
            end = at
            while end < len(members) and (
                members[end][1].statement.loops[level:level + 1] == (loops[level],)
            ):
                end += 1
            ends = [
                _ends(
                    self.at_sizes(each.points), f"L{level}",
                    [f"L{k}" for k in range(level + 1, len(each.statement.loops))],
                    self.scope(each), each.statement.insn.id,
                )
                for _, each in members[at:end]
            ]
            low, high, _ = _range(ends, _var(level))
            body = self.schedule(members[at:end], level + 1, indent + 1)
            out.append(_loop(low, high, body, indent))
            at = end
        return _sequence(out, indent)

    def scope(self, pair: Any) -> dict[str, int]:
        return {f"L{k}": k for k in range(len(pair.statement.loops))}

    def at_sizes(self, points: isl.Set) -> isl.Set:
        param = isl.dim_type.param
        for name, value in self.sizes.items():
            at = points.find_dim_by_name(param, name)
            if at >= 0:
                points = points.fix_val(param, at, int(value))
                points = points.project_out(param, at, 1)
        if points.dim(param):
            raise NotExpressible(
                f"the loops depend on {points.get_dim_name(param, 0)}"
            )
        return points

    def instruction(self, label: int, pair: Any, indent: int) -> str:
        if pair.asked:
            raise NotExpressible(f"{c.show(pair.asked[0])} depends on data")
        pieces = _constraints(
            self.at_sizes(pair.points), self.scope(pair), pair.statement.insn.id
        )
        guard = _membership(pieces, frozenset())
        places = {loop.iname: k for k, loop in enumerate(pair.statement.loops)}
        code = self.assign(
            label, pair.target, pair.value, places, indent + (guard is not None)
        )
        return _guarded([guard], code, indent)

    # }}}


def _whole(node: c.Expr) -> c.Expr:
    """The exponent of a power, without the type it is passed in."""
    while isinstance(node, c.Cast):
        node = node.arg
    if isinstance(node, c.Num) and node.value == int(node.value):
        return c.Num("int32", int(node.value))
    return node


def _negated(node: c.Expr) -> c.Expr | None:
    from loopty.verify.read_back import _negated as negated

    found = negated(node)
    return found if isinstance(found, c.Num) else None
