"""A statement's source text, as a message names the statement."""

from __future__ import annotations

import ast
import copy
import itertools
import linecache
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.term import Binder, Stmt

__all__ = [
    "LIMIT",
    "Named",
    "as_spelled",
    "checked_array",
    "frame_statement_text",
    "instance_text",
    "instances_text",
    "is_check",
    "is_zeros",
    "statement_text",
]

#: How long a statement's text may be before it is shortened.
LIMIT = 60

#: Each file's statements by their span, parsed once per version of its lines.
_PARSED: dict[str, tuple[list[str], list[ast.stmt]]] = {}


def frame_statement_text(frame: Any) -> str:
    """The text of the statement ``frame`` is executing; see :func:`statement_text`."""
    from loopty.ir.bytecode import normalize_offset

    code = frame.f_code
    # one entry per two-byte code unit, the instruction's at normalized f_lasti // 2
    lasti = normalize_offset(code, frame.f_lasti)
    positions = next(
        itertools.islice(code.co_positions(), lasti // 2, None),
        (frame.f_lineno, None, None, None),
    )
    line, _, column, _ = positions
    return statement_text(code.co_filename, line or frame.f_lineno, column)


def statement_text(filename: str, line: int, column: int | None = None) -> str:
    """The innermost statement at ``line`` of ``filename``, on one line."""
    statements = _statements(filename)
    if not statements:
        return ""
    found = None
    for node in statements:
        if not _contains(node, line, column):
            continue
        if found is None or _within(node, found):
            found = node
    if found is None:
        return ""
    return _text(found, linecache.getlines(filename))


def _statements(filename: str) -> list[ast.stmt]:
    """Every statement of ``filename`` that a message can name, parsed once."""
    lines = linecache.getlines(filename)
    if not lines:
        return []
    cached = _PARSED.get(filename)
    if cached is not None and cached[0] is lines:
        return cached[1]
    try:
        tree = ast.parse("".join(lines), filename)
    except (SyntaxError, ValueError):
        statements: list[ast.stmt] = []
    else:
        statements = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign | ast.Return)
        ]
    _PARSED[filename] = (lines, statements)
    return statements


def _contains(node: ast.stmt, line: int, column: int | None) -> bool:
    """Whether ``node`` spans the position ``line:column``, or starts on ``line``."""
    end = node.end_lineno or node.lineno
    if column is None:
        return node.lineno == line
    if not node.lineno <= line <= end:
        return False
    if line == node.lineno and column < node.col_offset:
        return False
    return not (
        line == end
        and node.end_col_offset is not None
        and column >= node.end_col_offset
    )


def _within(inner: ast.stmt, outer: ast.stmt) -> bool:
    """Whether ``inner`` starts no earlier than ``outer``: the innermost wins."""
    return (inner.lineno, inner.col_offset) >= (outer.lineno, outer.col_offset)


def _text(node: ast.stmt, lines: list[str]) -> str:
    """``node`` on one line, shortened when it is longer than :data:`LIMIT`."""
    source = "".join(lines)
    segment = ast.get_source_segment(source, node) or ""
    whole = segment.strip() if "\n" not in segment.strip() else _unparse(node)
    if whole and len(whole) <= LIMIT:
        return whole
    value = getattr(node, "value", None)
    if value is None:
        return whole
    shortened = _unparse(_with_value(node, _ElidedCalls().visit(_copy(value))))
    if len(shortened) <= LIMIT:
        return shortened
    return _unparse(_with_value(node, ast.Constant(Ellipsis)))


class _ElidedCalls(ast.NodeTransformer):
    """Every call's arguments as ``...``: ``reduce_sum(...)``."""

    def visit_Call(self, node: ast.Call) -> ast.Call:  # noqa: N802 - ast's name
        if node.args or node.keywords:
            node.args = [ast.Constant(Ellipsis)]
            node.keywords = []
        node.func = self.visit(node.func)
        return node


class _LoneGenerator(ast.NodeTransformer):
    """A call of one generator spelled as Python spells it, ``f(x for x in y)``."""

    def visit_Call(self, node: ast.Call) -> ast.Call:  # noqa: N802 - ast's name
        self.generic_visit(node)
        if (
            len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            inner = ast.unparse(node.args[0])
            if inner.startswith("(") and inner.endswith(")"):
                node.args = [ast.Name(id=inner[1:-1])]
        return node


def _unparse(node: ast.AST) -> str:
    """:func:`ast.unparse` of a copy of ``node``, a lone generator unparenthesized."""
    return ast.unparse(_LoneGenerator().visit(_copy(node)))


def _copy(node: ast.AST) -> Any:
    """A deep copy of ``node`` that the transformers may change."""
    return copy.deepcopy(node)


def _with_value(node: ast.stmt, value: ast.expr) -> ast.stmt:
    """``node`` with its right side ``value``: what it writes into, kept."""
    copied = _copy(node)
    copied.value = value
    return copied


# {{{ statements, as a message names them


def _label(stmt_id: str) -> str:
    """The call a program's statement is in, by its label: ``step@2``."""
    return stmt_id.rsplit(".", 1)[0]


def _same(name: str) -> str:
    """An array by its own name."""
    return name


def _nodes(expr: Any) -> Iterator[Any]:
    """Every node of an expression, parents before their children, in order."""
    from lanky.terms import init_args

    from loopty.ir.expr import EXPR_NODE_TYPES

    if isinstance(expr, tuple | list):
        for item in expr:
            yield from _nodes(item)
        return
    yield expr
    if isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            yield from _nodes(arg)


def checked_array(stmt: Stmt) -> str:
    """The array a checked point loopty puts before a call reads, or ``""``."""
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES

    for node in _nodes(stmt.guard):
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(node.aggregate, VAR_TYPES):
            return node.aggregate.name
    return ""


def as_spelled(
    stmt: Stmt, *exprs: Any, binders: Iterable[Binder] = ()
) -> tuple[Any, ...]:
    """``exprs`` with ``stmt``'s loops named as the source names them."""
    from loopty.ir.expr import VAR_TYPES

    spellings = {
        binder.name: binder.binder
        for binder in binders
        if binder.sum and binder.binder and binder.name not in stmt.inames
    }
    if stmt.spelled:
        spellings.update(zip(stmt.inames, stmt.spelled, strict=False))
    used = {node.name for node in _nodes(exprs) if isinstance(node, VAR_TYPES)}
    names = {
        name: spelling
        for name, spelling in spellings.items()
        if name in used and name != spelling
    }
    if not names:
        return exprs
    kept = used - set(names)
    shown = [names.get(name, name) for name in used]
    if kept & set(names.values()) or len(set(shown)) != len(shown):
        return exprs
    from loopty.ir.compose import rename_expr

    try:
        return tuple(rename_expr(expr, names, {}) for expr in exprs)
    except Exception:  # noqa: BLE001 - the term's names stand
        return exprs


def is_check(stmt_id: str) -> bool:
    """Whether a statement is a checked point a program puts before a call."""
    return ".check." in stmt_id


def is_zeros(stmt_id: str) -> bool:
    """Whether a statement zeroes an array a program makes (``R.zeros``)."""
    return stmt_id.endswith(".zeros")


class Named:
    """A term's statements, each named as a message names it."""

    def __init__(
        self,
        stmts: Mapping[str, Stmt] | Iterable[Stmt],
        *,
        called: Callable[[str], str] | None = None,
        calls: Callable[[str], str] | None = None,
        arrays: Callable[[str], str] | None = None,
        binders: Iterable[Binder] = (),
        inlined_at: Mapping[str, str] | None = None,
    ) -> None:
        if isinstance(stmts, Mapping):
            self.stmts = dict(stmts)
        else:
            self.stmts = {stmt.id: stmt for stmt in stmts}
        self.binders = tuple(binders)
        self.inlined_at = dict(inlined_at or {})
        self.called = called or _label
        self.calls = calls or _same
        self.arrays = arrays or _same
        self.places: dict[tuple[str, str], set[str]] = {}
        for stmt_id, stmt in self.stmts.items():
            if stmt.text:
                self.places.setdefault((stmt.text, stmt.where), set()).add(stmt_id)

    def __call__(self, stmt_id: str) -> str:
        """``y[r] += ... (spmv.py:114)``: one statement, by its text and line."""
        stmt = self.stmts.get(stmt_id)
        if stmt is None:
            return stmt_id
        if not stmt.text and is_zeros(stmt_id):
            return f"the zeros of {self.arrays(stmt.assignee.array)} ({stmt.where})"
        if not stmt.text and is_check(stmt_id):
            array = checked_array(stmt)
            call = self.calls(stmt_id.split(".check.", 1)[0])
            what = f"the check of {self.arrays(array)}" if array else "the check"
            return f"{what} before {call} ({stmt.where})"
        if not stmt.text:
            return stmt_id
        return f"{stmt.text} ({self.where(stmt_id)})"

    def where(self, stmt_id: str) -> str:
        """The source line, with the caller locations of an inlined statement."""
        stmt = self.stmts[stmt_id]
        if stmt_id in self.inlined_at:
            return f"{stmt.where}, {self.inlined_at[stmt_id]}"
        if len(self.places.get((stmt.text, stmt.where), ())) > 1:
            role = getattr(stmt, "role", "")
            if role:
                # a step's statements share the line the step was taken at
                return f"{stmt.where}, {role}"
            return f"{stmt.where}, {self.called(stmt_id)}"
        return stmt.where

    def spelled(self, stmt: Stmt, *exprs: Any) -> tuple[Any, ...]:
        """``exprs`` of ``stmt``, each loop and sum as the source names it."""
        return as_spelled(stmt, *exprs, binders=self.binders)

    def listed(self, stmt_ids: Iterable[str], word: str = "and") -> str:
        """Statements, each once, as one sentence lists them: ``a, b and c``."""
        names = list(dict.fromkeys(self(stmt_id) for stmt_id in stmt_ids))
        if len(names) < 3:
            return f" {word} ".join(names)
        return f"{', '.join(names[:-1])} {word} {names[-1]}"


# }}}


# {{{ instances, as a message names them


def instance_text(stmt_id: str, coords: Mapping[str, int]) -> str:
    """``S0[t=0, i=8]``: an instance by its statement's id, as a witness records it."""
    inner = ", ".join(f"{name}={value}" for name, value in coords.items())
    return f"{stmt_id}[{inner}]"


def instances_text(
    stmts: Mapping[str, Stmt] | Named,
    *instances: tuple[str, Mapping[str, int]],
    called: Any = None,
    arrays: Any = None,
) -> list[str]:
    """Instances as one message names them, in the order it names them."""
    named = (
        stmts
        if isinstance(stmts, Named)
        else Named(stmts, called=called, arrays=arrays)
    )
    out = []
    previous = None
    for stmt_id, coords in instances:
        stmt = named.stmts.get(stmt_id)
        if stmt is None or (
            not stmt.text and not is_zeros(stmt_id) and not is_check(stmt_id)
        ):
            out.append(instance_text(stmt_id, coords))
            previous = stmt_id
            continue
        at = _at_coords(stmt, coords) if stmt.text else _at_cell(stmt, coords)
        if stmt_id == previous:
            same = "check" if is_check(stmt_id) else "statement"
            out.append(f"the same {same}{at}")
            continue
        out.append(f"{named(stmt_id)}{at}")
        previous = stmt_id
    return out


def _at_cell(stmt: Stmt, coords: Mapping[str, int]) -> str:
    """`` at R[0, 1, 2]``: an instance of a statement loopty adds, by its cell."""
    values = [str(coords.get(name, name)) for name in stmt.inames]
    if not values:
        return ""
    if is_check(stmt.id) and stmt.id.endswith(".rows"):
        return f" at row {values[0]}"
    array = stmt.assignee.array if is_zeros(stmt.id) else checked_array(stmt)
    return f" at {array}[{', '.join(values)}]"


def _at_coords(stmt: Stmt, coords: Mapping[str, int]) -> str:
    """`` at i=0, a=3, b=7``: an instance's coordinates, by the source's names."""
    spelled = dict(zip(stmt.inames, stmt.spelled, strict=False))
    inner = ", ".join(
        f"{spelled.get(name, name)}={value}" for name, value in coords.items()
    )
    return f" at {inner}" if inner else ""


# }}}
