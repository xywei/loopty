"""Small changes to the kernels and schedules of a file, each as its whole new text.

A change replaces one expression or one statement and keeps every line where it
was, so that the ids of the file's facts, which hold their line, stay the same.
"""

from __future__ import annotations

import ast
import dis
import functools
import random
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from types import CodeType

__all__ = ["Change", "Outline", "changes_to", "choose", "outline"]

#: Where a change begins and ends, in bytes, what it is called, and the new text.
_Edit = tuple[int, int, str, str]

_OPERATORS = {ast.Add: "+-", ast.Sub: "-+", ast.Mult: "*+", ast.Div: "/*"}
_COMPARISONS = {
    ast.Lt: ("<", "<="),
    ast.LtE: ("<=", "<"),
    ast.Gt: (">", ">="),
    ast.GtE: (">=", ">"),
    ast.Eq: ("==", "!="),
    ast.NotEq: ("!=", "=="),
}
_SWAPPED_NAMES = {
    "min": "max",
    "max": "min",
    "reduce_min": "reduce_max",
    "reduce_max": "reduce_min",
}
_NARROWER = {
    "float64": "float32",
    "complex128": "complex64",
    "int64": "int32",
    "float32": "float16",
}
#: The steps of a schedule that are dropped or given other arguments.
_STEPS = frozenset(
    {
        "assume",
        "cache_local",
        "fission",
        "fuse",
        "interchange",
        "on_groups",
        "on_items",
        "pack",
        "parallel",
        "precompute",
        "realize",
        "reorder",
        "running",
        "skew",
        "split",
        "tile",
        "unroll",
        "vectorize",
    }
)


@dataclass(frozen=True)
class Change:
    """One small change to ``owner``, a kernel, a function or a schedule of the file."""

    owner: str
    line: int
    what: str
    #: The line that changed, as it was and as it became.
    before: str
    after: str
    #: The whole file, changed.
    source: str
    #: Whether a schedule was changed, and not what a kernel computes.
    schedule: bool = False

    def told(self, why: str = "") -> str:
        """The line as it was and as it became, as a diff shows it."""
        head = f"line {self.line}, {self.owner}: {self.what}"
        return "\n".join(
            (
                f"  {head}; {why}" if why else f"  {head}",
                f"    - {self.before}".rstrip(),
                f"    + {self.after}".rstrip(),
            )
        )

    __str__ = told


@dataclass(frozen=True)
class Outline:
    """What a file holds, by name, and which of its kernels each name leads to."""

    kernels: dict[str, ast.FunctionDef] = field(default_factory=dict)
    functions: dict[str, ast.FunctionDef] = field(default_factory=dict)
    #: The module-level assignments that bind a public name, by that name.
    values: dict[str, ast.stmt] = field(default_factory=dict)
    #: Every other statement that binds a name of the module, which is not changed.
    others: dict[str, list[ast.stmt]] = field(default_factory=dict)

    def reaches(self, name: str) -> set[str]:
        """Every name of the file that ``name`` leads to, itself included."""
        known: dict[str, ast.AST] = {**self.values, **self.functions, **self.kernels}
        pending, seen = {name}, set()
        while pending:
            at = pending.pop()
            nodes = [*self.others.get(at, []), *([known[at]] if at in known else [])]
            if at in seen or not nodes:
                continue
            seen.add(at)
            pending |= {
                inner.id
                for node in nodes
                for inner in ast.walk(node)
                if isinstance(inner, ast.Name)
            }
        return seen


def outline(tree: ast.Module) -> Outline:
    """The top-level kernels, plain functions and values of a file."""
    found = Outline()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            marks = {_called(mark) for mark in node.decorator_list}
            if "kernel" in marks:
                found.kernels[node.name] = node
            elif not marks & {"claim", "condition", "rewrite"}:
                found.functions[node.name] = node
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    found.values[target.id] = node
                else:
                    _bind(found, target, node)
        else:
            _bind(found, node, node)
    return found


def _bind(found: Outline, target: ast.AST, node: ast.stmt) -> None:
    for inner in ast.walk(target):
        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
            found.others.setdefault(inner.id, []).append(node)
        elif isinstance(inner, ast.ClassDef | ast.FunctionDef):
            found.others.setdefault(inner.name, []).append(node)


def _called(mark: ast.expr) -> str:
    mark = mark.func if isinstance(mark, ast.Call) else mark
    return mark.attr if isinstance(mark, ast.Attribute) else getattr(mark, "id", "")


def changes_to(source: str) -> list[Change]:
    """Every small change to the kernels and schedules of a file, in file order.

    A change that compiles to the code there was, or to that of an earlier change,
    is left out: it is the same program.
    """
    tree = ast.parse(source)
    file = outline(tree)
    imported = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    text = _Text(source)
    inlined = set().union(*(file.reaches(name) for name in file.kernels))
    bodies = [
        (name, node, False, _in_body(node, text, imported))
        for name, node in {**file.functions, **file.kernels}.items()
        if name in inlined
    ]
    built = set().union(*(file.reaches(name) for name in file.values))
    bodies += [
        (name, node, True, _in_schedules(node, text))
        for name, node in {**file.functions, **file.values}.items()
        if name in built
    ]
    seen = {(_program(compile(source, "<source>", "exec", dont_inherit=True)), "")}
    made = []
    for owner, _node, schedule, edits in sorted(bodies, key=lambda b: b[1].lineno):
        for edit in edits:
            for changed in text.changed(edit):
                try:
                    code = compile(changed, "<source>", "exec", dont_inherit=True)
                except (SyntaxError, ValueError):
                    continue
                # Python compiles no local annotation, which Loopty does read
                narrowed = edit[2] == "a type narrowed"
                program = (_program(code), changed if narrowed else "")
                if program in seen:
                    break
                seen.add(program)
                line, before, after = _difference(source, changed)
                made.append(
                    Change(owner, line, edit[2], before, after, changed, schedule)
                )
                break
    return made


def choose(changes: list[Change], budget: int, seed: int) -> list[Change]:
    """At most ``budget`` changes, spread over the functions and the kinds of change."""
    if len(changes) <= budget:
        return list(changes)
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[int]] = {}
    for index, change in enumerate(changes):
        groups.setdefault((change.owner, change.what), []).append(index)
    piles = list(groups.values())
    for pile in piles:
        rng.shuffle(pile)
    rng.shuffle(piles)
    taken: list[int] = []
    while len(taken) < budget:
        for pile in piles:
            if pile and len(taken) < budget:
                taken.append(pile.pop())
    return [changes[index] for index in sorted(taken)]


@functools.lru_cache(maxsize=4096)
def _program(code: CodeType) -> tuple:
    """The instructions of a code object and of those in it, wherever they stand.

    Each argument is read as the value it stands for. The table of constants is not
    compared: Python 3.14 leaves constants there that no instruction uses.
    """
    return tuple(
        (step.opname, _program(step.argval))
        if isinstance(step.argval, CodeType)
        else (step.opname, step.argrepr, type(step.argval).__name__, repr(step.argval))
        for step in dis.get_instructions(code)
    )


class _Text:
    """The text of a file, and the places of its nodes in it, in bytes."""

    def __init__(self, source: str) -> None:
        self.data = source.encode()
        self.starts = [0]
        for line in self.data.split(b"\n"):
            self.starts.append(self.starts[-1] + len(line) + 1)

    def begin(self, node: ast.AST) -> int:
        return self.starts[node.lineno - 1] + node.col_offset

    def end(self, node: ast.AST) -> int:
        return self.starts[node.end_lineno - 1] + node.end_col_offset

    def between(self, begin: int, end: int) -> str:
        return self.data[begin:end].decode()

    def of(self, node: ast.AST) -> str:
        return self.between(self.begin(node), self.end(node))

    def changed(self, edit: _Edit) -> Iterator[str]:
        """The text with one edit, on as many lines as before, in two spellings."""
        begin, end, _what, new = edit
        lost = "\n" * (self.data.count(b"\n", begin, end) - new.count("\n"))
        for text in (new + lost, f"({new}{lost})"):
            yield (self.data[:begin] + text.encode() + self.data[end:]).decode()


# {{{ the changes to a body


def _in_body(
    function: ast.FunctionDef, text: _Text, imported: Collection[str]
) -> Iterator[_Edit]:
    body = function.body
    if ast.get_docstring(function, clean=False) is not None:
        body = body[1:]
    for statement in body:
        yield from _below(statement, text, imported)


def _below(node: ast.AST, text: _Text, imported: Collection[str]) -> Iterator[_Edit]:
    # the text of an f-string is no arithmetic, and a signature stays as it is
    if isinstance(node, ast.JoinedStr | ast.arguments | ast.pattern):
        return
    if isinstance(node, ast.AnnAssign):
        yield from _narrowed(node.annotation, text, imported)
        if node.value is not None:
            yield from _below(node.value, text, imported)
        return
    yield from _at(node, text, imported)
    for child in ast.iter_child_nodes(node):
        yield from _below(child, text, imported)


def _at(node: ast.AST, text: _Text, imported: Collection[str]) -> Iterator[_Edit]:
    def whole(at: ast.AST, what: str, new: str) -> _Edit:
        return text.begin(at), text.end(at), what, new

    match node:
        case ast.Constant(value=int(value)) if not isinstance(value, bool):
            yield whole(node, "off by one", str(value + 1))
            if value >= 1:
                yield whole(node, "off by one", str(value - 1))
        case ast.Constant(value=float(value)):
            yield whole(node, "a constant changed", repr(value + 1))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _OPERATORS:
            old, new = _OPERATORS[type(op)]
            begin, end = text.end(left), text.begin(right)
            # closing parentheses of the left side, the operator, opening ones
            closing, _, opening = text.between(begin, end).partition(old)
            yield begin, end, "an operator changed", closing + new + opening
            if not isinstance(op, ast.Div):
                part = "factor" if isinstance(op, ast.Mult) else "term"
                what = f"a {part} dropped"
                sign = "-" if isinstance(op, ast.Sub) else ""
                yield begin, text.end(node), what, closing.rstrip()
                yield text.begin(node), end, what, sign + opening.lstrip()
        case ast.UnaryOp(op=ast.USub(), operand=operand) if not isinstance(
            operand, ast.Constant
        ):
            begin, end = text.begin(node), text.begin(operand)
            rest = text.between(begin, end).lstrip("- ")
            yield begin, end, "a sign dropped", rest
        case ast.Compare(left=left, ops=[op], comparators=[right]) if (
            type(op) in _COMPARISONS
        ):
            begin, end = text.end(left), text.begin(right)
            new = text.between(begin, end).replace(*_COMPARISONS[type(op)], 1)
            yield begin, end, "a comparison changed", new
        case ast.BoolOp(values=[first, *_rest] as values):
            for one, other in zip(values, values[1:], strict=False):
                if one is first:
                    yield text.begin(one), text.begin(other), "a guard weakened", ""
                yield text.end(one), text.end(other), "a guard weakened", ""
        case ast.If(test=test) | ast.IfExp(test=test):
            yield whole(test, "a guard removed", "True")
        case ast.For(target=ast.Name(), iter=over):
            yield from _shorter(over, text, imported)
        case ast.comprehension(target=target, iter=over, ifs=ifs):
            if isinstance(target, ast.Name):
                yield from _shorter(over, text, imported)
            for test in ifs:
                yield whole(test, "a guard removed", "True")
        case ast.Subscript(value=value, slice=index):
            if isinstance(value, ast.Name) and value.id == "Fin":
                yield from _bound(index, text)
            if isinstance(index, ast.Tuple):
                yield from _swaps(index.elts, "two indices swapped", text)
        case ast.Call(func=func, args=args):
            if isinstance(func, ast.Name):
                if func.id in _SWAPPED_NAMES:
                    yield whole(func, "min and max swapped", _SWAPPED_NAMES[func.id])
                if func.id == "range" and args:
                    yield from _bound(args[min(1, len(args) - 1)], text)
            if not any(isinstance(arg, ast.Starred) for arg in args):
                yield from _swaps(args, "two arguments swapped", text)
        case ast.AugAssign(target=target, op=op, value=value):
            if type(op) in _OPERATORS:
                begin, end = text.end(target), text.begin(value)
                new = text.between(begin, end).replace(*_OPERATORS[type(op)], 1)
                yield begin, end, "an operator changed", new
            yield whole(node, "an update dropped", "pass")
        case ast.Attribute(value=value, attr=attr) if attr in _NARROWER:
            narrow = f"{text.of(value)}.{_NARROWER[attr]}"
            yield whole(node, "a type narrowed", narrow)


def _bound(bound: ast.expr, text: _Text) -> Iterator[_Edit]:
    """A bound one less and one more; a written number is changed where it stands."""
    if not isinstance(bound, ast.Constant | ast.Slice | ast.Tuple | ast.Starred):
        for step in ("- 1", "+ 1"):
            new = f"{text.of(bound)} {step}"
            yield text.begin(bound), text.end(bound), "a bound off by one", new


def _shorter(over: ast.expr, text: _Text, imported: Collection[str]) -> Iterator[_Edit]:
    """``x.dom``, or ``x.dom[r]``, without its last point."""
    domain = over.value if isinstance(over, ast.Subscript) else over
    if isinstance(domain, ast.Attribute) and domain.attr == "dom" and "Fin" in imported:
        new = f"Fin[{text.of(over)}.size - 1]"
        yield text.begin(over), text.end(over), "a bound off by one", new


def _swaps(items: list[ast.expr], what: str, text: _Text) -> Iterator[_Edit]:
    for one, other in zip(items, items[1:], strict=False):
        comma = text.between(text.end(one), text.begin(other))
        new = text.of(other) + comma + text.of(one)
        yield text.begin(one), text.end(other), what, new


def _narrowed(
    annotation: ast.expr, text: _Text, imported: Collection[str]
) -> Iterator[_Edit]:
    """The element type of a kernel's own array, in less precision."""
    for node in ast.walk(annotation):
        new = ""
        if isinstance(node, ast.Attribute) and node.attr in _NARROWER:
            new = f"{text.of(node.value)}.{_NARROWER[node.attr]}"
        elif isinstance(node, ast.Name) and node.id == "Real" and "np" in imported:
            new = "np.float32"
        if new:
            yield text.begin(node), text.end(node), "a type narrowed", new


# }}}


def _in_schedules(node: ast.AST, text: _Text) -> Iterator[_Edit]:
    """The changes to the steps written after ``Schedule(...)``."""
    for call in ast.walk(node):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        root: ast.expr = call
        while isinstance(root, ast.Call) and isinstance(root.func, ast.Attribute):
            root = root.func.value
        started = isinstance(root, ast.Call) and _called(root) == "Schedule"
        if not started or call.func.attr not in _STEPS:
            continue
        yield text.end(call.func.value), text.end(call), "a step dropped", ""
        for arg in call.args:
            if isinstance(arg, ast.Constant) and type(arg.value) is int:
                larger = str(arg.value + 1)
                yield text.begin(arg), text.end(arg), "a size changed", larger
        if len(call.args) > 1 and all(
            isinstance(arg, ast.Attribute) for arg in call.args[:2]
        ):
            yield from _swaps(call.args[:2], "two loops swapped", text)


def _difference(source: str, changed: str) -> tuple[int, str, str]:
    """The first line that differs, counted from one, as it was and as it became."""
    pairs = zip(source.split("\n"), changed.split("\n"), strict=True)
    number, before, after = next(
        (number, *pair) for number, pair in enumerate(pairs, 1) if pair[0] != pair[1]
    )
    return number, _shown(before), _shown(after)


def _shown(line: str, room: int = 76) -> str:
    line = line.strip()
    return line if len(line) <= room else line[: room - 3] + "..."
