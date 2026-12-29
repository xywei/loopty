"""The kernels loopty ships, and what each is defined to compute.

:func:`library_kernels` reads the list from the source. A definition is a
function under :func:`defines`, which names the kernels it is about, runs them
with :func:`run` and compares the result with something that does not share
their formula: an exact fraction, a sum written out, the equation a solution
has to satisfy, or a reference in high precision.
"""

from __future__ import annotations

import ast
import functools
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DEFINED", "WRONG", "close", "defines", "library_kernels", "ran", "run", "sizes",
    "wrong",
]

#: The definitions by the kernels they are about.
DEFINED: dict[tuple[str, ...], Callable[[], None]] = {}
#: What a kernel gets wrong, with the issue: strict expected failures.
WRONG: list[tuple[int, Callable[[], None]]] = []
#: The kernels :func:`run` was given since it was last emptied.
ran: set[str] = set()


def _root() -> Path:
    import loopty

    return Path(loopty.__file__).parent


@functools.cache
def library_kernels() -> dict[tuple[str, int], str]:
    """``{(file, line): name}`` of every ``@kernel`` in the package.

    A name is ``module.function``, with ``#2`` where a module has two of a name.
    """
    found = {}
    names_by_module: dict[str, list[str]] = {}
    for path in sorted(_root().rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "@kernel" not in text:
            continue
        functions = [
            node for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.FunctionDef) and any(
                ast.unparse(mark).startswith("kernel") for mark in node.decorator_list
            )
        ]
        rel = path.relative_to(_root())
        module = rel.parts[1] if len(rel.parts) >= 3 else path.stem
        names = names_by_module.setdefault(module, [])
        for node in sorted(functions, key=lambda node: node.lineno):
            names.append(node.name)
            again = f"#{names.count(node.name)}" if names.count(node.name) > 1 else ""
            key = (str(rel), node.decorator_list[0].lineno)
            found[key] = f"{module}.{node.name.lstrip('_')}{again}"
    return found


def defines(*names: str) -> Callable:
    """The function defines the kernels of these names."""

    def keep(check: Callable[[], None]) -> Callable[[], None]:
        DEFINED[names] = check
        return check

    return keep


def wrong(issue: int) -> Callable:
    """The function fails until ``issue`` is fixed."""

    def keep(check: Callable[[], None]) -> Callable[[], None]:
        WRONG.append((issue, check))
        return check

    return keep


def _name_of(knl: Any) -> str:
    code = knl.fn.__code__
    path = Path(code.co_filename).relative_to(_root())
    return library_kernels()[str(path), code.co_firstlineno]


#: Below this many cells a kernel is also interpreted.
SMALL = 100
_COMPILED: dict[Any, Any] = {}


def run(knl: Any, interpreted: bool = True, **given: Any) -> dict[str, np.ndarray]:
    """The arrays after a compiled call, which the interpreter agrees with.

    ``interpreted=False`` is for a kernel that does much on few cells.
    """
    from loopty import Schedule
    from loopty.ir.interpret import interpret

    ran.add(_name_of(knl))
    if knl not in _COMPILED:
        _COMPILED[knl] = Schedule(knl, target="c").compiled()
    here = {name: np.array(value) for name, value in given.items() if np.ndim(value)}
    read = {}
    if interpreted and sum(value.size for value in here.values()) < SMALL:
        read = {name: value.copy() for name, value in here.items()}
        with np.errstate(all="ignore"):
            interpret(knl.term, {**given, **read})
    _COMPILED[knl](**{**given, **here})
    for name, value in read.items():
        close(here[name], value, 1e-4 if value.dtype == np.float32 else 1e-8)
    return here


def close(got: Any, want: Any, within: float = 1e-10) -> None:
    """The two agree within ``within`` of the largest value, or of one."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, f"{got.shape} and {want.shape}"
    if got.dtype.kind in "iu" and want.dtype.kind in "iu":
        assert np.array_equal(got, want), f"{got} and {want}"
        return
    size = max(1.0, float(np.max(np.abs(want), initial=0.0)))
    apart = float(np.max(np.abs(got - want), initial=0.0))
    assert apart <= within * size, f"{apart / size:g} apart: {got} and {want}"


def sizes(*more: int) -> Iterator[tuple[int, np.random.Generator]]:
    """0, 1, 2 and larger ones, each with its own numbers."""
    for n in (0, 1, 2, *more):
        yield n, np.random.default_rng(n)
