"""Lean Program term parser and site/expression extractors for certificates."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass
from typing import Any

from loopty.ir.lean_program import LeanProgram, _quoted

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


