"""Trace error types, display helpers, and active tracer stack."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.trace import _Loop
    from loopty.ir.trace.proxies import SymDom

from lanky.terms import (
    render,
)

from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
)

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.per_thread import Stack
from loopty.ir.term import (
    subtracted,
)

#: The tracers of this thread's bodies, innermost last.
_TRACERS = Stack()


def current_tracer() -> Any:
    """The tracer of the innermost :func:`loopty.ir.trace.trace` call, or ``None``."""
    open_ = _TRACERS.items
    return open_[-1] if open_ else None


def _location(frame: Any) -> str:
    """``file:line`` of what ``frame`` is executing, the tracer's source map."""
    return f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}"


def _domain_text(dom: SymDom) -> str:
    """A symbolic domain the way the body spells it: ``x.dom`` or ``val.dom[r]``."""
    return f"{dom.array.name}.dom" + "".join(
        f"[{_shown(index)}]" for index in dom.prefix
    )


# }}}



def _abandoned_message(inames: Sequence[str]) -> str:
    """What to say about a loop the body left early."""
    names = ", ".join(repr(name) for name in inames)
    plural = "loops" if len(inames) > 1 else "loop"
    return (
        f"the {plural} over {names} was left early. Tracing runs the body once "
        "with every loop taking one generic point, and a 'break' or a 'return' "
        "inside a traced loop skips the point at which the loop level is "
        "closed, so every statement after it is recorded under a loop variable "
        "the body has already left. Put the part that should not run under an "
        "'if condition:' instead: the trace runs each branch and records the "
        "condition, which narrows the statement's domain."
    )


#: numpy's name of each function :mod:`loopty.math` has, as numpy's loop over
#: objects asks a value for it (``numpy.conj`` asks for ``conjugate``), and as
#: an attribute a value is asked for (``x.real``), with its name there.
_NUMPY_NAMES = {
    "sqrt": "sqrt",
    "exp": "exp",
    "exp2": "exp2",
    "log": "log",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "log2": "log2",
    "log10": "log10",
    "expm1": "expm1",
    "log1p": "log1p",
    "real": "real",
    "imag": "imag",
    "conjugate": "conj",
    "conj": "conj",
}

#: What numpy says when one of its functions meets a value it cannot compute
#: with: it asks the object for a method of the function's name.
_UFUNC_OF_AN_OBJECT = re.compile(
    r"loop of ufunc does not support argument \d+ of type \w+ which has no "
    r"callable (\w+) method"
)

#: What a ufunc with no loop over objects, such as scipy's, says of a traced
#: value: it cannot cast a term to a number.
_UFUNC_WITHOUT_OBJECTS = re.compile(r"ufunc '(\w+)' not supported for the input types")

#: What loopty.math has, for a message about a function it has not.
_MATH_HAS = (
    "sqrt, exp, exp2, log, log2, log10, sin, cos, tan, sinh, cosh, tanh, arcsin, "
    "arccos, arctan, arctan2, erf, erfc, floor, ceil, fmin, fmax, pow, real, imag, "
    "conj, abs, hypot, asinh, expm1, log1p, bessel_j and bessel_y"
)

#: The C library's functions :mod:`loopty.math` has and numpy has not, which a
#: body meets as scipy's ufuncs or Python's ``math`` functions.
_LIBRARY_NAMES = ("erf", "erfc")

#: The functions :mod:`loopty.stdlib.special` has, which no target's library has and
#: a body meets as scipy's ufuncs.
_SPECIAL_NAMES = ("exp1", "ein", "owens_t")


#: Python's message when ``range(n)`` (or another int-requiring builtin) meets a
#: symbolic size/expression node during tracing.
_NOT_AN_INTEGER = re.compile(
    r"'([^']+)' object cannot be interpreted as an integer"
)

#: Symbolic expression class names that cannot be passed to Python's ``range()``.
_SYMBOLIC_INT_TYPES = frozenset(
    {
        "Var",
        "Variable",
        "Dim",
        "Sum",
        "Add",
        "Product",
        "Quotient",
        "FloorDiv",
        "Remainder",
        "Subscript",
        "Access",
        "Call",
    }
)

_RANGE_CALL_RE = re.compile(r"\brange\s*\(([^)]*)\)")


def _range_message(exc: BaseException, at: str) -> str | None:
    """Friendly message when a kernel body writes ``for i in range(n):``."""
    match = _NOT_AN_INTEGER.search(str(exc))
    if match is None or match.group(1) not in _SYMBOLIC_INT_TYPES:
        return None
    from loopty.ir.trace.state import _machinery_module

    tb = exc.__traceback__
    last_tb = None
    while tb is not None:
        frame = tb.tb_frame
        filename = frame.f_code.co_filename
        module = frame.f_globals.get("__name__")
        if not _machinery_module(module, filename):
            last_tb = tb
        tb = tb.tb_next
    if last_tb is None:
        return None
    frame = last_tb.tb_frame
    filename = frame.f_code.co_filename
    lineno = last_tb.tb_lineno
    line = ""
    if not filename.startswith("<"):
        import linecache

        line = linecache.getline(filename, lineno).strip()
    range_match = _RANGE_CALL_RE.search(line) if line else None
    is_range_call = range_match is not None
    if not is_range_call and "range" in frame.f_code.co_names:
        import dis

        prev_global: str | None = None
        for instr in dis.get_instructions(frame.f_code):
            if instr.offset == last_tb.tb_lasti:
                if instr.opname.startswith("CALL") and prev_global == "range":
                    is_range_call = True
                break
            if instr.opname in ("LOAD_GLOBAL", "LOAD_BUILTIN", "LOAD_NAME"):
                prev_global = str(instr.argval)
            elif instr.opname.startswith("CALL"):
                prev_global = None
    if not is_range_call:
        return None
    if range_match is not None:
        arg_text = range_match.group(1).strip()
        if arg_text and "," not in arg_text:
            return (
                f"Cannot iterate with Python range({arg_text}) over symbolic size "
                f"{arg_text}{at}; use 'for i in Fin[{arg_text}]:' instead."
            )
        if arg_text:
            return (
                f"Cannot iterate with Python range({arg_text}) over a symbolic size"
                f"{at}; use 'for i in Fin[...]:' (or Where[...]) instead."
            )
    return (
        f"Cannot iterate with Python range(...) over a symbolic size{at}; "
        "use 'for i in Fin[n]:' instead."
    )


def _numbers_message(exc: BaseException) -> str | None:
    """What to say about numpy or Python's ``math`` given a traced value, or ``None``.
    """
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    if isinstance(exc, TypeError):
        range_msg = _range_message(exc, at)
        if range_msg is not None:
            return range_msg
        match = _UFUNC_OF_AN_OBJECT.search(str(exc))
        if match is None:
            match = _UFUNC_WITHOUT_OBJECTS.search(str(exc))
            if match is None:
                return None
            numpy_name = match.group(1)
            called = f"the ufunc {numpy_name}"
        else:
            numpy_name = match.group(1)
            library = numpy_name in _LIBRARY_NAMES
            called = numpy_name if library else f"numpy.{numpy_name}"
        return (
            f"{called} of a traced value{at}: numpy's functions "
            "compute on numbers, and while a kernel is traced its values are "
            f"terms. {_math_fix(numpy_name)}"
        )
    if isinstance(exc, AttributeError):
        name = getattr(exc, "name", None)
        value = getattr(exc, "obj", None)
        if name not in _NUMPY_NAMES or not isinstance(value, EXPR_NODE_TYPES):
            return None
        shown = _shown(value)
        math_name = _NUMPY_NAMES[name]
        return (
            f"{shown}.{name}{at}: while a kernel is traced {shown} is a term, "
            f"which has no attribute {name}. Write {math_name}({shown}), with "
            f"{math_name} from loopty.math (from loopty.math import "
            f"{math_name}), which is numpy's {math_name} when the body runs "
            "natively and the target's when it is compiled"
        )
    if _through_float(exc):
        return (
            f"a traced value was made a Python number{at}, as float() does, and "
            "math.sqrt and the other functions of Python's math and cmath "
            "modules: while a kernel is traced its values are terms, not "
            f"numbers. Call loopty.math's functions on them ({_MATH_HAS}; "
            "from loopty.math import sqrt), which compute on numbers when the "
            "body runs natively and are the target's when it is compiled"
        )
    return None


def _math_fix(numpy_name: str) -> str:
    """The function of :mod:`loopty.math` to write for numpy's ``numpy_name``."""
    math_name = _NUMPY_NAMES.get(numpy_name)
    if math_name is not None:
        return (
            f"Write {math_name}(...) from loopty.math (from loopty.math import "
            f"{math_name}), which is numpy.{numpy_name} when the body runs "
            "natively and the target's when it is compiled"
        )
    if numpy_name in _LIBRARY_NAMES:
        return (
            f"Write {numpy_name}(...) from loopty.math (from loopty.math import "
            f"{numpy_name}), which is the C library's {numpy_name} when the body "
            f"runs natively, through Python's math.{numpy_name}, and the "
            "target's when it is compiled"
        )
    if numpy_name in _SPECIAL_NAMES:
        return (
            f"Write {numpy_name}(...) from loopty.stdlib.special "
            "(from loopty.stdlib.special "
            f"import {numpy_name}), which is written in Python over loopty.math: "
            "it computes on numbers when the body runs natively, and the trace "
            "records its operations, which every target compiles"
        )
    return (
        f"loopty.math has {_MATH_HAS}, each computed on numbers when the body "
        f"runs natively and the target's when it is compiled, and no {numpy_name} "
        "yet. Until it has, declare it with @library (from loopty import library), "
        f"@library(c={numpy_name!r}, within=...) above a Python function that "
        "computes it natively: the symbol the target's library has, and the "
        "agreement it keeps with the function"
    )


def _body_location(exc: BaseException) -> str:
    """``file:line`` of the last frame of the kernel's code ``exc`` came through."""
    from loopty.ir.trace.state import _machinery_module

    where = ""
    tb = exc.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        filename = frame.f_code.co_filename
        module = frame.f_globals.get("__name__")
        # Code a library generates (a dataclass's methods) has no file.
        if not filename.startswith("<") and not _machinery_module(module, filename):
            where = f"{filename.rsplit('/', 1)[-1]}:{tb.tb_lineno}"
        tb = tb.tb_next
    return where


def _through_float(exc: BaseException) -> bool:
    """Whether ``exc`` was raised making a term a number, as ``float()`` does."""
    if isinstance(exc, TraceError):
        return False
    tb = exc.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        module = (frame.f_globals.get("__name__") or "").split(".", 1)[0]
        if frame.f_code.co_name in ("__float__", "__complex__") and module in (
            "pymbolic",
            "lanky",
        ):
            return True
        tb = tb.tb_next
    return False


#: The two ways to give loop-carried state an index, which is what both
#: loop-carried refusals end with.
_INDEX_THE_STATE = (
    "Give the state an index: loopty.reduce_sum({reduction}) when it is an "
    "accumulation, or an indexed cell that each iteration writes ({cell}, the "
    "way a prefix scan is written) when it is not."
)


#: How many items of a container a message prints before it writes ``...``.
_SHOWN_ITEMS = 6


def _shown(value: Any) -> str:
    """A value the way a message prints it: as the body spells it, where it can."""
    from loopty.ir.trace.proxies import SymArr, SymDom

    if isinstance(value, SymArr):
        return value.name
    if isinstance(value, SymDom):
        return _domain_text(value)
    if isinstance(value, EXPR_NODE_TYPES):
        try:
            return render(value)
        except Exception:  # pragma: no cover - mixed pymbolic/lanky or unprintable node
            try:
                from loopty.ir.expr import loopty_from_pymbolic

                return render(loopty_from_pymbolic(value))
            except Exception:
                return str(value)
    if isinstance(value, dict):
        items = itertools.islice(value.items(), _SHOWN_ITEMS)
        shown = [f"{_shown(key)}: {_shown(item)}" for key, item in items]
        return "{" + _items_text(shown, len(value)) + "}"
    if isinstance(value, list | tuple | set):
        shown = [_shown(item) for item in itertools.islice(value, _SHOWN_ITEMS)]
        text = _items_text(shown, len(value))
        if isinstance(value, list):
            return f"[{text}]"
        if isinstance(value, tuple):
            return f"({text},)" if len(value) == 1 else f"({text})"
        return f"{{{text}}}" if value else "set()"
    return repr(value)


def _written(value: Any) -> str:
    """A sum the way the body wrote it, ``u[i] + -1`` or ``u[i] - -7``."""

    if not isinstance(value, ADD_TYPES):
        return _shown(value)
    from loopty.ir.trace.proxies import _negated
    texts: list[str] = []
    for position, child in enumerate(value.children):
        if position and subtracted(value, position):
            subtrahend = _negated(child)
            if subtrahend is None and isinstance(child, int | float | complex):
                subtrahend = -child
            elif subtrahend is None:
                subtrahend = child
            text = _shown(subtrahend)
            if isinstance(subtrahend, ADD_TYPES):
                text = f"({text})"
            texts.append(f" - {text}")
            continue
        text = _shown(child)
        if position and isinstance(child, ADD_TYPES):
            text = f"({text})"
        texts.append(f" + {text}" if position else text)
    return "".join(texts)


def _items_text(shown: Sequence[str], total: int) -> str:
    """The items a message shows of a container of ``total``, comma separated."""
    return ", ".join(shown) + (", ..." if total > len(shown) else "")


def _loop_variable(loop: _Loop) -> str:
    """The name the body gives a loop's variable: its ``for`` target, if read."""
    return loop.target or loop.iname


def _loop_domain(loop: _Loop) -> str:
    """The domain a loop runs over, the way the body spells it."""
    from loopty.ir.trace.proxies import SymDom

    dom = getattr(loop.owner, "dom", None)
    return _domain_text(dom) if isinstance(dom, SymDom) else "its domain"


def _escaped_message(loops: Sequence[_Loop], what: str, where: str) -> str:
    """What to say about a write or a condition that mentions loops it is not in."""
    many = len(loops) > 1
    listed = " and ".join(
        f"{_loop_variable(loop)!r} of the loop at {loop.where}"
        + (
            ""
            if _loop_variable(loop) == loop.iname
            else f" ({loop.iname} in the trace)"
        )
        for loop in loops
    )
    variable = _loop_variable(loops[0])
    return (
        f"{what} at {where} mentions the loop "
        f"variable{'s' if many else ''} {listed}, outside "
        f"{'those loops' if many else 'that loop'}. Tracing runs the body once "
        "with every loop taking one generic point, so a value that a Python "
        "name carries out of a loop, or from one iteration into the next, is "
        "that point and not what the loop computes. "
        + _INDEX_THE_STATE.format(
            reduction=f"... for {variable} in {_loop_domain(loops[0])}",
            cell=f"s[{variable} + 1] = s[{variable}] + ...",
        )
    )


class _Unbound:
    """What a name deleted inside a loop holds after one iteration: nothing."""

    def __repr__(self) -> str:
        return "unbound"


#: The value :meth:`Tracer._carried` compares a name the iteration deleted by.
_UNBOUND = _Unbound()


@dataclass(frozen=True)
class _Carried:
    """One piece of state a loop carries from one iteration into the next."""

    holder: str
    name: str
    cell: str
    before: Any
    after: Any
    kind: str


#: What each kind of carried state should be when it is only per-iteration
#: scratch, which is how a false positive is answered.
_SCRATCH = {
    "name": (
        "If {name!r} is only a temporary that each iteration assigns before it "
        "reads it, give it a name that is not bound before the loop."
    ),
    "global": (
        "If {name!r} is only a temporary that each iteration assigns before it "
        "reads it, make it a local name that is first bound inside the loop."
    ),
    "container": (
        "If {name!r} is only scratch that each iteration fills before it reads "
        "it, create it inside the loop instead."
    ),
}


def _probe_message(loop: _Loop, probes: Sequence[str]) -> str:
    """What to say about a loop whose code can ask whether a name is bound."""
    variable = _loop_variable(loop)
    listed = " and ".join(f"{name}()" if name.islower() else name for name in probes)
    return (
        f"the code running the loop over {variable!r} at {loop.where} uses "
        f"{listed}, and a kernel body may not inspect which names are bound. "
        "Tracing runs the body once with the loop taking one generic point, so "
        "a name that one iteration binds or deletes for the next is seen only "
        "as the first iteration finds it, and a test on it takes one branch in "
        "the trace and another natively. "
        + _INDEX_THE_STATE.format(
            reduction=f"... for {variable} in {_loop_domain(loop)}",
            cell=f"s[{variable} + 1] = s[{variable}] + ...",
        )
        + " If the name is only a temporary, bind it in every iteration instead "
        "of testing for it."
    )


def _carried_message(loop: _Loop, carried: Sequence[_Carried]) -> str:
    """What to say about the state a loop carries from one iteration to the next."""
    variable = _loop_variable(loop)
    holders = ", ".join(entry.holder for entry in carried)
    values = "; ".join(
        f"{entry.cell!r} is {_shown(entry.before)} before the loop and "
        f"{_shown(entry.after)} after one iteration"
        for entry in carried
    )
    first = carried[0]
    return (
        f"the loop over {variable!r} at {loop.where} carries {holders} from one "
        f"iteration to the next ({values}). Tracing runs the body once with the "
        "loop taking one generic point, so it sees one iteration and not what "
        "the loop computes, and the polyhedral model has no cell for state that "
        "Python keeps outside the arrays. "
        + _INDEX_THE_STATE.format(
            reduction=f"... for {variable} in {_loop_domain(loop)}",
            cell=f"{first.name}[{variable} + 1] = {first.name}[{variable}] + ...",
        )
        + " "
        + _SCRATCH[first.kind].format(name=first.name)
    )


class TraceError(RuntimeError):
    """A body did something tracing cannot follow, with the fix in the message."""


class NonPolyhedralError(TraceError):
    """Raised when a plain ``@kernel`` uses a non-polyhedral construct.

    Plain ``@kernel`` stays strictly inside the ISL-decidable quasi-affine
    (Presburger) fragment lowered by ``loopy``. Opt in explicitly with
    ``@kernel(non_polyhedral=True)`` for ``while`` loops, data-dependent
    CSR/ragged loop bounds, indirect data-dependent indexing, scalar-carry
    recurrences, or calling ``@kernel(non_polyhedral=True)`` callees.
    """

    def __init__(
        self,
        message: str,
        *,
        construct: str = "non_polyhedral",
        kernel_name: str = "",
        where: str = "",
        lineno: int | None = None,
    ) -> None:
        super().__init__(message)
        self.construct = construct
        self.kernel_name = kernel_name
        self.where = where
        self.lineno = lineno



