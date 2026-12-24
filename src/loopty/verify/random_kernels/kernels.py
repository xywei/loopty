"""Small random kernels as source text, and what each means in plain Python.

A kernel here is the text of one ``@kernel`` function. :func:`load` gives it to
loopty's tracer. :func:`plain` runs the same text without loopty: loops are
Python loops, arrays are dictionaries of exact fractions, and an access outside
an array, or of a local cell nothing wrote, raises :class:`Invalid`. So the
reference shares no code with the tracer, the interpreter or the backends.

Every number is a small integer or a small multiple of a power of two, so
float64 holds it exactly and every comparison is for equality.
"""

from __future__ import annotations

import ast
import builtins
import itertools
import linecache
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from loopty import DType

__all__ = [
    "ELEMENT", "Invalid", "Parts", "SIZES", "arguments", "load", "meaningful",
    "parts", "plain", "shrink", "tidy", "write",
]

#: The sizes ``(n, m)`` each kernel runs at: 0, 1, 2, an odd size, a larger one.
SIZES = ((0, 0), (0, 3), (2, 0), (1, 1), (2, 1), (2, 2), (1, 5), (5, 3), (5, 5), (8, 9))

#: No stored value may pass this, so that a sum taken in another order, or a
#: product of two stored values, is still exact in float64.
LARGEST = 2**24


class Invalid(Exception):
    """The kernel has no meaning at these arguments, so nothing can be compared."""


# {{{ the plain run


class _Array:
    """An array of numbers that refuses a cell it has not or knows not.

    The numbers are exact unless the array is ``rounded``.
    """

    def __init__(self, shape: tuple[int, ...], cells: dict, rounded: bool = False):
        self.shape = shape
        self.cells = cells
        self.rounded = rounded

    @property
    def dom(self) -> _Dom:
        return _Dom(self.shape)

    def _key(self, index: Any) -> tuple[int, ...]:
        index = index if isinstance(index, tuple) else (index,)
        if len(index) != len(self.shape):
            raise Invalid(f"{len(index)} indices into a rank-{len(self.shape)} array")
        for at, extent in zip(index, self.shape, strict=True):
            if not isinstance(at, int) or not 0 <= at < extent:
                raise Invalid(f"index {index} outside {self.shape}")
        return index

    def __getitem__(self, index: Any) -> Any:
        key = self._key(index)
        if key not in self.cells:
            raise Invalid(f"cell {key} is read before it is written")
        return self.cells[key]

    def __setitem__(self, index: Any, value: Any) -> None:
        if self.rounded:
            self.cells[self._key(index)] = float(value)
            return
        value = value if isinstance(value, complex) else Fraction(value)
        if abs(value) > LARGEST or getattr(value, "denominator", 1) > 2**12:
            raise Invalid("a value too large to compare exactly")
        self.cells[self._key(index)] = value


class _Dom:
    """``x.dom``: the indices of the first axis, and ``x.dom[i]`` of the next."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.size = shape[0]

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.shape[0]))

    def __getitem__(self, row: int) -> _Dom:
        return _Dom(self.shape[1:])


class _Fin:
    def __getitem__(self, bound: int) -> range:
        if bound < 0:
            raise Invalid(f"Fin[{bound}]")
        return range(bound)


class _Arr:
    @staticmethod
    def zeros_like(other: _Array) -> _Array:
        zeros = dict.fromkeys(np.ndindex(other.shape), Fraction(0))
        return _Array(other.shape, zeros)


class _Plain(ast.NodeTransformer):
    """The kernel's text with exact literals and its locals allocated."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        node.decorator_list = []
        for arg in node.args.args:
            arg.annotation = None
        node.body = [self.visit(stmt) for stmt in node.body]
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        text = ", ".join(_axes(node.annotation)[0])
        return ast.parse(f"{node.target.id} = _local(({text},))").body[0]

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, float):
            return ast.parse(f"_exact({node.value!r})", mode="eval").body
        return node


def _axes(annotation: ast.expr) -> tuple[list[str], str]:
    """The extents of ``Arr[Fin[n], Fin[m], T]`` as text, and the text of ``T``."""
    *axes, element = annotation.slice.elts
    return [ast.unparse(axis.slice) for axis in axes], ast.unparse(element)


def plain(
    source: str, given: dict[str, np.ndarray], sizes: dict[str, int], exact: bool = True
) -> dict:
    """What the kernel leaves in each array, computed by Python, exactly if asked."""

    def local(shape: tuple[int, ...], **_kept: Any) -> _Array:
        return _Array(tuple(shape), {}, not exact)

    tree = ast.fix_missing_locations(_Plain().visit(ast.parse(source)))
    scope = {
        "Fin": _Fin(), "np": np, "_exact": Fraction if exact else float,
        "_local": local, "scratch": local, "reduce_sum": builtins.sum, **sizes,
        "exp": math.exp,
        "Arr": _Arr, "reduce_max": lambda terms: max(terms, default=-LARGEST),
    }
    exec(compile(tree, "<plain>", "exec"), scope)  # noqa: S102 - our own text
    arrays = {}
    for name, value in given.items():
        number = complex if value.dtype.kind == "c" else Fraction if exact else float
        arrays[name] = _Array(value.shape, {
            at: number(value[at].item()) for at in np.ndindex(value.shape)
        }, not exact)
    scope[tree.body[-1].name](**arrays)
    out = {}
    for name, value in given.items():
        out[name] = np.empty_like(value)
        for at, cell in arrays[name].cells.items():
            if value.dtype.kind == "i" and cell.denominator != 1:
                raise Invalid("a fraction in an integer array")
            out[name][at] = complex(cell) if value.dtype.kind == "c" else (
                int(cell) if value.dtype.kind == "i" else float(cell)
            )
    return out


# }}}


# {{{ the tracer's run, and the arguments

_COUNT = itertools.count()
#: The element type of a kernel that is written for any floating one.
ELEMENT = DType("T", kind="floating")


def load(source: str, filename: str = "") -> Any:
    """The ``@kernel`` loopty makes of ``source``, through the real tracer.

    Two kernels with one text and one ``filename`` have one entry in the build cache.
    """
    import loopty
    import loopty.math

    filename = filename or f"<soundness-{next(_COUNT)}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    n, m = loopty.dims("n m")
    scope = {
        "Arr": loopty.Arr, "Fin": loopty.Fin, "Real": loopty.Real, "n": n, "m": m,
        "kernel": loopty.kernel, "program": loopty.program, "exp": loopty.math.exp,
        "T": ELEMENT, "np": np,
        "reduce_sum": loopty.reduce_sum, "reduce_max": loopty.reduce_max,
        "scratch": loopty.scratch, "__name__": "soundness_kernel",
    }
    exec(compile(source, filename, "exec"), scope)  # noqa: S102 - our own text
    return scope[ast.parse(source).body[-1].name]


@dataclass(frozen=True)
class Parts:
    """The names a transform can be pointed at, read off the text."""

    name: str
    arrays: tuple[tuple[str, tuple[str, ...], str], ...]
    locals: tuple[str, ...]
    #: Each loop, with the loops around it and the text of its bound.
    loops: tuple[tuple[str, tuple[str, ...], str], ...]
    #: The bound variables of the sums.
    sums: tuple[str, ...]
    #: Each of them with the array its sum is stored into.
    summed: tuple[tuple[str, str], ...]
    #: The arrays stored into, in the order of their first store.
    written: tuple[str, ...]

    @property
    def names(self) -> list[str]:
        return [name for name, _axes, _element in self.arrays]


def parts(source: str) -> Parts:
    """The names of the last function; a program's loops are ``call.loop``."""
    functions = {node.name: node for node in ast.parse(source).body}
    function = functions[next(reversed(functions))]
    arrays = tuple(
        (arg.arg, *(lambda axes: (tuple(axes[0]), axes[1]))(_axes(arg.annotation)))
        for arg in function.args.args
    )
    loops, sums, written, own, summed = [], [], [], [], []

    def walk(node: ast.AST, around: tuple[str, ...]) -> None:
        if isinstance(node, ast.For):
            loops.append((node.target.id, around, ast.unparse(node.iter)))
            around = (*around, node.target.id)
        elif isinstance(node, ast.AnnAssign):
            own.append(node.target.id)
        elif isinstance(node, ast.comprehension):
            sums.append(node.target.id)
        elif isinstance(node, ast.Assign | ast.AugAssign):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Subscript):
                written.append(target.value.id)
                summed.extend(
                    (sub.target.id, target.value.id) for sub in ast.walk(node.value)
                    if isinstance(sub, ast.comprehension)
                )
            elif isinstance(node.value, ast.Call):
                own.append(target.id)
        for child in ast.iter_child_nodes(node):
            walk(child, around)

    for stmt in function.body:
        walk(stmt, ())
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if not isinstance(call, ast.Call) or call.func.id not in functions:
            continue
        callee = parts(ast.unparse(functions[call.func.id]))
        loops += [
            (f"{callee.name}.{name}",
             tuple(f"{callee.name}.{up}" for up in around), text)
            for name, around, text in callee.loops
        ]
        sums += [f"{callee.name}.{name}" for name in callee.sums]
        formal = [name for name, _axes, _element in callee.arrays]
        written += [
            given.id for name, given in zip(formal, call.args, strict=True)
            if name in callee.written
        ]
    once = dict.fromkeys
    return Parts(
        function.name, arrays, tuple(own), tuple(loops), tuple(once(sums)),
        tuple(summed), tuple(once(written)),
    )


#: What the text of an element type stands for in the arguments.
_DTYPES = {"np": np, "Real": np.float64, "T": np.float64}


def arguments(source: str, sizes: dict[str, int], seed: int) -> dict[str, np.ndarray]:
    """Small exact inputs for every array, the outputs filled with known values."""
    rng = np.random.default_rng(seed)
    given = {}
    for name, axes, element in parts(source).arrays:
        shape = tuple(int(eval(text, dict(sizes))) for text in axes)  # noqa: S307
        if any(extent < 0 for extent in shape):
            raise Invalid(f"{name} has shape {shape}")
        value = rng.integers(-3, 4, shape)
        if element == "np.complex128":
            value = value + 1j * rng.integers(-3, 4, shape)
        given[name] = value.astype(eval(element, _DTYPES))  # noqa: S307
    return given


# }}}


# {{{ the generator

#: Names a backend may confuse with one of its own: a constant's prefix, a name
#: of C, a name loopy would build from another array's, a math function's.
AWKWARD = (
    "M", "DBL", "LONG", "INT", "FLT", "M_PI", "double", "restrict", "exp", "abs",
    "x_offset", "_x", "x_0", "i_outer", "lid0", "n_", "get_global_id", "acc",
    "stride", "size", "NULL", "main",
)


@dataclass
class _Scope:
    """The loops open here: each variable with the extent it runs below."""

    around: tuple[tuple[str, str], ...] = ()
    known: tuple[str, ...] = ()


class _Writer:
    """One random kernel, written top down as text."""

    def __init__(self, rng: random.Random, element: str, calm: bool = False):
        self.rng = rng
        self.element = element
        self.calm = calm
        #: For choices added later: the seeds keep the rest of their kernels.
        self.later = random.Random(repr(rng.getstate()))
        self.extents: dict[str, tuple[str, ...]] = {}
        self.stored: set[str] = set()
        self.inputs: list[str] = []
        self.free = [*"ijkpqrs"]
        self.lines: list[str] = []
        #: Whether a full range is written ``y.dom`` where an array has it,
        #: which is what a kernel called from Python needs.
        self.by_domain = rng.random() < 0.6

    def variable(self) -> str:
        return self.free.pop(0) if self.free else f"i{self.rng.randrange(10**6)}"

    def literal(self) -> str:
        if self.element == "np.int64":
            return self.rng.choice(("2", "3", "-1", "1"))
        return self.rng.choice(("0.5", "2.0", "-1.0", "3.0", "1.0"))

    def index(self, extent: str, scope: _Scope) -> str | None:
        """An index below ``extent`` in this scope, or ``None`` where none is."""
        runs = [name for name, below in scope.around if below == extent]
        if extent == "1":
            return "0"
        if extent == "2":
            return self.rng.choice(("0", "1"))
        if not runs:
            return None
        name = self.rng.choice(runs)
        roll = self.rng.random()
        if roll < 0.12:
            return f"{extent} - 1 - {name}"
        if roll < 0.2:
            return "0"
        return name

    def access(self, name: str, scope: _Scope) -> str | None:
        found = [self.index(extent, scope) for extent in self.extents[name]]
        return None if None in found else f"{name}[{', '.join(found)}]"

    def read(self, scope: _Scope) -> str:
        """A read of an array that has a value by now, or a number."""
        names = [*self.inputs, *scope.known, *scope.known]
        self.rng.shuffle(names)
        for name in names:
            found = self.access(name, scope)
            if found is not None:
                return found
        return self.literal()

    def value(self, scope: _Scope, depth: int = 0) -> str:
        roll = self.rng.random()
        if depth == 0 and roll < 0.3:
            return self.sum(scope)
        if depth >= 2 or roll < 0.35:
            if self.rng.random() < 0.15 and scope.around:
                return self.counted(scope, *self.rng.choice(scope.around))
            return self.read(scope)
        left, right = self.value(scope, depth + 1), self.value(scope, depth + 1)
        operator = self.rng.choice(("+", "+", "*", "-", "*"))
        if operator == "*" and self.rng.random() < 0.5:
            left = self.literal()
        return f"({left} {operator} {right})"

    def counted(self, scope: _Scope, name: str, extent: str) -> str:
        """A number times an integer computed from the loop variables."""
        other = self.later.choice(scope.around)[0]
        integer = self.later.choice((
            name, f"(1 - {name})", f"(3 - 2 * {name})", f"({extent} - 1 - {name})",
            f"({name} * {other} - 2)", f"({other} - {name} - 1)", f"(-{name})",
            f"({name} // 2 - 1)", f"({name} % 2 - 1)", f"(1 - ({name} << 1))",
            f"((1 - {name}) ** 2 - 3)",
        ))
        return f"{'1' if self.element == 'np.int64' else '1.0'} * {integer}"

    def sum(self, scope: _Scope) -> str:
        name = self.variable()
        self.free.append(name)
        bound, extent = self.bound(scope)
        inside = _Scope((*scope.around, (name, extent)), scope.known)
        body = f"{self.read(inside)} * {self.value(inside, 1)}"
        if self.rng.random() < 0.4:
            body = self.read(inside)
        only = f" if {name} != {scope.around[0][0]}" if (
            scope.around and self.rng.random() < 0.1
        ) else ""
        text = f"reduce_sum({body} for {name} in {self.range(bound)}{only})"
        return text if self.rng.random() < 0.7 else f"({text} + {self.read(scope)})"

    def bound(self, scope: _Scope) -> tuple[str, str]:
        """The text of a loop's bound, and the extent it stays within."""
        extent = self.rng.choice(("n", "n", "m"))
        inner = [name for name, below in scope.around if below == extent]
        if inner and self.rng.random() < 0.3:
            name = self.rng.choice(inner)
            return self.rng.choice(
                (f"{name} + 1", name, f"{extent} - {name}")
            ), extent
        return extent, extent

    def range(self, bound: str) -> str:
        """The text of a range below ``bound``: an array's axis, or ``Fin``."""
        if self.by_domain:
            for name in (*self.outputs, *self.inputs):
                if self.extents[name][0] == bound:
                    return f"{name}.dom"
        return f"Fin[{bound}]"

    def emit(self, depth: int, text: str) -> None:
        self.lines.append("    " * depth + text)

    def assign(self, depth: int, scope: _Scope) -> _Scope:
        rng = self.rng
        names = [*self.outputs, *self.own, *self.own]
        rng.shuffle(names)
        if self.calm:
            names = [name for name in names if name not in self.stored]
        for name in names:
            target = self.access(name, scope)
            if target is None:
                continue
            self.stored.add(name)
            known = name in scope.known or name in self.outputs
            if known and rng.random() < 0.3:
                self.emit(depth, f"{target} += {self.value(scope)}")
            else:
                self.emit(depth, f"{target} = {self.value(scope)}")
            if name not in scope.known:
                return _Scope(scope.around, (*scope.known, name))
            return scope
        return scope

    def block(self, depth: int, scope: _Scope, room: int) -> _Scope:
        """One to three statements, loops and branches at one level."""
        for _ in range(self.rng.choice((1, 2, 2, 3))):
            roll = self.rng.random()
            if room and roll < 0.35:
                scope = self.loop(depth, scope, room)
            elif roll < 0.5 and scope.around:
                self.branch(depth, scope)
            else:
                scope = self.assign(depth, scope)
        return scope

    def branch(self, depth: int, scope: _Scope) -> None:
        name, extent = self.rng.choice(scope.around)
        self.emit(depth, "if " + self.rng.choice((
            f"{name} > 0", f"{name} + 1 < {extent}", f"{name} % 2 == 0", f"{name} == 0",
        )) + ":")
        before = len(self.lines)
        self.assign(depth + 1, scope)
        if len(self.lines) == before:
            self.lines.pop()
        elif self.rng.random() < 0.4:
            self.emit(depth, "else:")
            before = len(self.lines)
            self.assign(depth + 1, scope)
            if len(self.lines) == before:
                self.lines.pop()

    def loop(self, depth: int, scope: _Scope, room: int) -> _Scope:
        name = self.variable()
        bound, extent = self.bound(scope)
        self.emit(depth, f"for {name} in {self.range(bound)}:")
        before = len(self.lines)
        inside = _Scope((*scope.around, (name, extent)), scope.known)
        inside = self.block(depth + 1, inside, room - 1)
        if len(self.lines) == before:
            self.lines.pop()
        return _Scope(scope.around, inside.known)

    def kernel(self) -> str:
        rng = self.rng
        shapes = [("n",), ("n",), ("m",)]
        shapes += [("n", "m"), ("n", "m"), ("n", "n"), ("m", "n")]
        inputs = [*"abcd"[: rng.choice((1, 2, 2, 3))]]
        outputs = [*"yz"[: rng.choice((1, 1, 2))]]
        own = [*"tw"[: rng.choice((0, 1, 1, 2))]]
        if rng.random() < 0.25:
            chosen = rng.sample(AWKWARD, 2)
            inputs[0] = chosen[0]
            (own or outputs)[0] = chosen[1]
        for name in (*inputs, *outputs):
            self.extents[name] = rng.choice(shapes)
        for name in own:
            self.extents[name] = rng.choice((("1",), ("1",), ("2",), ("n",), ("m",)))
        if not any("n" in self.extents[name] for name in (*inputs, *outputs)):
            self.extents[inputs[0]] = ("n",)
        if not any("m" in self.extents[name] for name in (*inputs, *outputs)):
            self.extents[outputs[0]] = ("n", "m")
        self.inputs, self.outputs, self.own = inputs, outputs, own
        held = not self.calm and rng.random() < 0.4
        scope = _Scope((), tuple(outputs) if held else ())
        for _ in range(rng.choice((1, 1, 2, 2, 3))):
            scope = self.loop(1, scope, rng.choice((1, 1, 2)))

        def typed(name: str) -> str:
            axes = ", ".join(f"Fin[{extent}]" for extent in self.extents[name])
            return f"{name}: Arr[{axes}, {self.element}]"

        head = ", ".join(typed(name) for name in (*inputs, *outputs))
        body = [f"    {typed(name)}" for name in own]
        return "\n".join(("@kernel", f"def f({head}):", *body, *self.lines, ""))


def write(rng: random.Random, element: str, *, calm: bool = False) -> str:
    """One random kernel. A ``calm`` one stores each array in one statement."""
    writer = _Writer(rng, element, calm)
    source = writer.kernel()
    if not writer.lines:
        raise Invalid("an empty kernel")
    return source


def meaningful(source: str) -> bool:
    """Whether the kernel stores something and has a meaning at every size."""
    found = parts(source)
    outputs = {name for name, _axes, _element in found.arrays} & set(found.written)
    if not outputs:
        return False
    try:
        for n, m in SIZES:
            sizes = {"n": n, "m": m}
            given = arguments(source, sizes, 0)
            plain(source, given, sizes)
    except Invalid:
        return False
    return True


def tidy(source: str) -> str:
    """The kernel without the arrays it never names."""
    tree = ast.parse(source)
    function = tree.body[-1]
    used = {node.id for node in ast.walk(ast.Module(
        [stmt for stmt in function.body if not isinstance(stmt, ast.AnnAssign)], []
    )) if isinstance(node, ast.Name)}
    kept = [arg for arg in function.args.args if arg.arg in used]
    sizes = {
        node.id for arg in kept for node in ast.walk(arg.annotation)
        if isinstance(node, ast.Name)
    }
    if not {"n", "m"} & used <= sizes:
        raise Invalid("a size no array gives")
    function.args.args = kept
    function.body = [
        stmt for stmt in function.body
        if not isinstance(stmt, ast.AnnAssign) or stmt.target.id in used
    ]
    return ast.unparse(tree) + "\n"


# }}}


# {{{ the shrinker


def _smaller(source: str) -> Iterator[str]:
    """The kernel with one part removed or replaced by a simpler one."""
    tree = ast.parse(source)
    count = sum(1 for _ in ast.walk(tree))
    for position in range(count):
        for choice in itertools.count():
            tree = ast.parse(source)
            edit = _Edit(position, choice)
            if not edit.apply(tree):
                break
            try:
                yield tidy(ast.unparse(ast.fix_missing_locations(tree)))
            except (Invalid, SyntaxError, ValueError, AttributeError):
                continue


class _Edit:
    """The ``choice``-th simplification of the ``position``-th node."""

    def __init__(self, position: int, choice: int):
        self.position, self.choice = position, choice

    def apply(self, tree: ast.Module) -> bool:
        node = next(itertools.islice(ast.walk(tree), self.position, None))
        edits: list[Any] = []
        for name in ("body", "orelse"):
            block = getattr(node, name, None)
            if not isinstance(block, list) or isinstance(node, ast.Module):
                continue
            for at, stmt in enumerate(block):
                if name == "orelse" or len(block) > 1:
                    edits.append((block, slice(at, at + 1), []))
                if isinstance(stmt, ast.If):
                    edits.append((block, slice(at, at + 1), stmt.body))
                if isinstance(stmt, ast.For):
                    zero = _At(stmt.target.id)
                    edits.append((block, slice(at, at + 1), lambda s=stmt, z=zero: [
                        z.visit(part) for part in s.body
                    ]))
        for name, value in ast.iter_fields(node):
            many = value if isinstance(value, list) else [value]
            for at, child in enumerate(many):
                for simple in _simpler(child):
                    if isinstance(value, list):
                        edits.append((value, slice(at, at + 1), [simple]))
                    else:
                        edits.append((node, name, simple))
        if self.choice >= len(edits):
            return False
        where, key, new = edits[self.choice]
        new = new() if callable(new) else new
        if isinstance(where, list):
            where[key] = new
        else:
            setattr(where, key, new)
        return True


class _At(ast.NodeTransformer):
    """A loop's body at its first iteration."""

    def __init__(self, name: str):
        self.name = name

    def visit_Name(self, node: ast.Name) -> Any:
        return ast.Constant(0) if node.id == self.name else node


def _simpler(node: Any) -> Iterator[ast.AST]:
    if isinstance(node, ast.BinOp):
        yield node.left
        yield node.right
    elif isinstance(node, ast.Call) and node.args and isinstance(
        node.args[0], ast.GeneratorExp
    ):
        for only in node.args[0].generators:
            if only.ifs:
                only = ast.comprehension(only.target, only.iter, [], 0)
                sum_ = ast.GeneratorExp(node.args[0].elt, [only])
                yield ast.Call(node.func, [sum_], [])
        yield _At(node.args[0].generators[0].target.id).visit(
            ast.parse(ast.unparse(node.args[0].elt), mode="eval").body
        )
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        if isinstance(node.value, ast.Name) and node.value.id not in ("Fin", "Arr"):
            yield ast.Constant(1.0)


def shrink(source: str, fails: Any, tries: int = 400) -> str:
    """The smallest kernel the edits reach for which ``fails`` still holds."""
    seen = {source}
    while tries > 0:
        for smaller in _smaller(source):
            if smaller in seen or len(smaller) > len(source) + 2:
                continue
            seen.add(smaller)
            try:
                if not meaningful(smaller):
                    continue
            except Exception:  # noqa: BLE001 - an edit that left no kernel
                continue
            tries -= 1
            if tries <= 0:
                return source
            if fails(smaller):
                source = smaller
                break
        else:
            return source
    return source


# }}}
