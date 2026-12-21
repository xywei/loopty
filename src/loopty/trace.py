"""Tracing: run the body once per branch, record what it did.

Kernel bodies are not parsed. They are executed against symbolic arrays:
indexing a proxy builds a pymbolic subscript, assigning to one records a
:class:`~loopty.term.Stmt` tagged with the calling frame's file and line,
iterating a proxy's ``.dom`` yields a single fresh iname and pushes its bound
onto the enclosing domain, and ``loopty.reduce_sum`` over such a domain becomes
a :class:`~loopty.term.Reduction`. Source maps are frame line numbers, so there is
no AST pass and no span bookkeeping. The body that traces is the body that runs:
the same source, given real arrays, is the reference implementation.

``for box, a, b in R.dom:`` is the three loops ``for box in R.dom``, ``for a
in R.dom[box]`` and ``for b in R.dom[box, a]`` in one line: the iterator reads
the names off the ``for`` (:func:`loopty.bytecode.for_targets`) and opens a
loop level for each, as it does natively (:class:`loopty.arr.Dom`).

**Branches.** A Python ``if`` on a traced value, an ``elif``, ``and``, ``or``,
``not``, a conditional expression ``a if c else b`` and an ``assert`` each ask
a symbolic condition for its truth value. The answer comes from the tracer
(:meth:`Tracer.decide`), which runs the body again until every condition it
was asked has been answered both ways: one run per path through the body's
branches. A condition asked twice in one run gets the answer it got first, as
``x and y`` asks ``x`` twice when ``x`` is false. Each statement carries the
answers on its path, its *path condition*, which is its guard: intersected into
its domain where isl can state it, an affine comparison of integers (loop
variables, sizes, scalars of an integral sort), so a guarded access is in
bounds exactly where it is executed, and left to the statement's guard,
evaluated at run time, otherwise (:attr:`loopty.term.Stmt.unnarrowed`): a
condition on data, ``if x[i] > 0``, is such a guard. The native run executes
the real ``if``, so a branch not taken computes nothing.

Every run records the statements of its path, and the runs are joined into one
term (:meth:`Tracer.joined`). A statement after an ``if``/``else`` runs on
both paths and is recorded once: the two runs' records of it, with the paths
``g and c`` and ``g and not c``, are one statement under ``g``. A statement
whose value two paths choose between, ``f[i] = vn[i] * (a[i] if vn[i] > 0 else
b[i])``, is one statement too where the condition is on data, its value a
select, pymbolic's ``If``, which C computes with ``?:`` (#266). A path isl
shows to be empty (``a < 2 and a == 3``) is left at the condition that
emptied it, and records nothing. The runs are capped (:data:`MAX_RUNS`), since
``k`` conditions in sequence make ``2^k`` paths, and a ``while`` on a traced
condition is refused, since its paths have no bound.

``loopty.reduce_sum`` marks the reduction explicitly, so that the reduced domain
is known rather than guessed from an accumulator loop. It takes an ordinary
generator expression; internally Lanky's binder tracing supplies the bound
variable and its name, and this module only has to say what a symbolic ``.dom``
yields when the binder tracer asks it for a point. The generator's ``if``
clause is a constraint of the sum's domain where isl states it. A part it
cannot state, one that reads an array (``if active[e, n]``) or compares with
``!=`` or with a ``Real`` scalar, masks the sum's term instead, which is then
``t if c else 0`` (:class:`Masked`) and adds what skipping the point adds,
bit for bit. A branch inside the term, ``1.0 if abs(x - nodes[j]) < tol else
0.0``, ``min(a, b)`` or an ``if`` in a helper the term calls, is followed both
ways, as a branch of the body is: the runs differ only inside the sum's term,
and are joined into one sum whose term is a select (:func:`_select`). That
needs lanky to say which question is the generator's ``if`` clause
(``lanky.terms.asked_by_if_clause``); with a lanky that cannot, a branch
inside the term is refused, and the message names the clause to write, or a
``where``.

What the tracer produces is a :class:`~loopty.term.Term`: parameters with their
array types, the free size parameters, the statements with their isl domains,
and the postcondition. Nothing here decides anything; the obligations are read
off the term by :mod:`loopty.typing`.

One generic point per loop has a blind spot: state a Python name carries from
one iteration to the next. ``s = s + x[i]`` in a loop runs once, so the trace
sees ``s = 0.0 + x[i]`` and never the sum, and the polyhedral model has no cell
for such a name anyway. Two checks refuse the idiom, and the message names the
fix, which is to give the state an index. :meth:`Tracer.record` refuses a
statement that mentions the variable of a loop it is not inside, which is how
a value carried *out* of a loop shows up. :meth:`Tracer.leave_loop` compares
what the frame running the ``for`` holds with what it held when the loop
opened, which catches a carried value that mentions no loop variable at all,
such as ``s = s + 1.0``: its locals, the globals its code rebinds, and the
contents of the lists, dicts and sets it can reach, since ``acc[0] += 1.0``
leaves ``acc`` bound to the same list.

A body also has effects that are not array writes, and one trace records none
of them. So a symbolic array refuses to be used whole (``y[:] = ...``,
``x * 2``, ``for v in x``, a numpy function of it), with the loop nest that
does the same one cell at a time as the fix. And :func:`trace` copies the state
the body's code reaches by name outside itself (module globals, closure cells,
defaults, one level into the containers, arrays and objects they hold, and the
same for the helpers it calls) and compares it once the body has run; a change
is refused, and so is a call that prints, reads input, opens a file or draws a
random number, which :class:`_CallWatch` sees through ``sys.monitoring``. Code
is the kernel author's or a library's by its module (:func:`_library`), so a
kernel installed into site-packages is watched like one in a source tree.
State hidden deeper than that is what the faithfulness fact is for; see
:mod:`loopty.faithful`.
"""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import dis
import functools
import importlib.util
import inspect
import itertools
import os
import random
import re
import sys
import sysconfig
import threading
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from types import (
    BuiltinFunctionType,
    CodeType,
    FunctionType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
    SimpleNamespace,
)
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType, Refined, SumType
from lanky.terms import (
    Exists,
    Forall,
    Subscript,
    Sum,
    SymbolicBoolError,
    SymbolicMixin,
    Var,
    init_args,
    render,
    structurally_equal,
)

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.arr import Arr, ArrSpec, Ragged, RaggedSpec
from loopty.bytecode import (
    UNKNOWN_CALL,
    called_function,
    for_targets,
    loops_back,
    normalize_offset,
    overwritten_before_read,
)
from loopty.description import describe, description_of
from loopty.domain import Polyhedron, Union, index_domain
from loopty.flow import (
    ISL_KEYWORDS,
    NonAffine,
    access_relation,
    domain_set,
    expr_text,
    free_names,
    is_isl_keyword,
)
from loopty.idx import Reflections
from loopty.library import refuse_library_operands
from loopty.source import frame_statement_text, statement_text
from loopty.term import (
    Access,
    ArrType,
    Binder,
    Callsite,
    Difference,
    ExplicitProduct,
    FiberSelector,
    Reduction,
    ScopedTemp,
    Stmt,
    Term,
    subtracted,
)

__all__ = [
    "EXACTNESS_ORDER",
    "MAX_RUNS",
    "TraceError",
    "Tracer",
    "SymArr",
    "SymDom",
    "accesses_in",
    "current_tracer",
    "join_exactness",
    "mask_writes",
    "reduction_exactness",
    "reductions_in",
    "trace",
    "update_exactness",
    "update_operands",
    "when",
]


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


def _numbers_message(exc: BaseException) -> str | None:
    """What to say about numpy or Python's ``math`` given a traced value, or ``None``.

    A body that runs natively on numbers is free to call ``numpy.sqrt`` or
    ``math.sqrt`` on them, or to read ``x[i].real``; traced, each value is a
    term, and the three fail far from the body, with numpy's "loop of ufunc
    does not support argument 0 of type Subscript which has no callable sqrt
    method", pymbolic's ``UnknownVariableError: x`` (``math.sqrt`` asks
    ``float()`` of the term, which pymbolic answers by evaluating it), and
    "'Subscript' object has no attribute 'real'". Each is named here, at the
    body's line, with the function of :mod:`loopty.math` that is numpy's
    natively and a call of the target's when compiled.
    """
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    if isinstance(exc, TypeError):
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
        if name not in _NUMPY_NAMES or not isinstance(value, prim.ExpressionNode):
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
    """``file:line`` of the last frame of the kernel's code ``exc`` came through.

    The body, or a helper of it: the last frame that is not the machinery's
    (:func:`_machinery_module`) and has a file, which numpy's and Python's
    functions written in C have no frame for at all.
    """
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
    """Whether ``exc`` was raised making a term a number, as ``float()`` does.

    pymbolic answers ``float()`` of a term by evaluating it, which fails on
    the first array or loop variable it meets, ``UnknownVariableError``, or on
    a warning a test run turns into an error on the way there.
    """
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
    """A value the way a message prints it: as the body spells it, where it can.

    A term is rendered, a symbolic array is its name and a symbolic domain is
    ``x.dom`` (a ping-pong ``a, b = b, a`` swaps two arrays). A list, tuple,
    dict or set is written the way Python writes it, with its items shown the
    same way and cut off after the first few; anything else is its ``repr``.
    """
    if isinstance(value, SymArr):
        return value.name
    if isinstance(value, SymDom):
        return _domain_text(value)
    if isinstance(value, prim.ExpressionNode):
        try:
            return render(value)
        except Exception:  # pragma: no cover - a node lanky cannot print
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
    """A sum the way the body wrote it, ``u[i] + -1`` or ``u[i] - -7``.

    lanky prints a sum's negated term and its negative literal behind a minus
    and anything else behind a plus, so ``u[i] + -1`` reads ``u[i] - 1`` and
    ``u[i] - -7`` reads ``u[i] + 7``, the other spelling, which numpy computes
    otherwise (#151). Here only the last term of a
    :class:`~loopty.term.Difference` is behind a minus. A term inside is
    printed as :func:`_shown` prints it, and anything but a sum is too.
    """
    if not isinstance(value, prim.Sum):
        return _shown(value)
    texts: list[str] = []
    for position, child in enumerate(value.children):
        if position and subtracted(value, position):
            subtrahend = _negated(child)
            if subtrahend is None and isinstance(child, int | float | complex):
                subtrahend = -child
            elif subtrahend is None:
                subtrahend = child
            text = _shown(subtrahend)
            if isinstance(subtrahend, prim.Sum):
                text = f"({text})"
            texts.append(f" - {text}")
            continue
        text = _shown(child)
        if position and isinstance(child, prim.Sum):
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
    dom = getattr(loop.owner, "dom", None)
    return _domain_text(dom) if isinstance(dom, SymDom) else "its domain"


def _escaped_message(loops: Sequence[_Loop], what: str, where: str) -> str:
    """What to say about a write or a condition that mentions loops it is not in.

    ``what`` names it, ``the write to y[0]`` or ``the condition 'i > 0'``.
    Each loop is named by its ``for`` target and line rather than by its iname
    alone, which differs from the target when the target is reused: after
    ``for i in v.dom: for i in u.dom[i]: ...`` the ``i`` the outer body reads
    is the inner loop's, which the trace calls ``i_0``.
    """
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
    """One piece of state a loop carries from one iteration into the next.

    ``holder`` is how a message names it (``'s'``, ``the list 'acc'``, ``the
    global 'G'``) and ``name`` the Python name the body reaches it by, which
    the fixes are spelled with. ``cell`` is the name or the element whose value
    changed (``acc[0]``, or ``acc`` itself when its length did), and ``before``
    and ``after`` are that value when the loop opened and after one iteration.
    ``kind`` is ``"name"``, ``"global"`` or ``"container"``, which decides
    what the message suggests for a temporary.
    """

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
    """A body did something tracing cannot follow, with the fix in the message.

    A ``while`` on a traced condition, ``break`` or ``return`` out of a loop,
    more paths through the body's branches than :data:`MAX_RUNS`, a branch
    that raises, Python's builtin ``sum`` over a symbolic domain, state that a
    Python name, a global, or a list, dict or set carries from one loop
    iteration to the next, a loop whose code can ask which names are bound, an
    operation on a whole array, a reduction condition its domain cannot state,
    a change to Python state outside the arrays, and a call that prints,
    reads, opens a file or draws a random number are the cases.

    Two are raised by a native run as well as by a trace: ``with when(...)``,
    which loopty 0.4 replaced by a plain ``if``, and an integer stored into an
    array of truth values, which is what ``~`` makes of a Python bool.
    """


# {{{ the tracer


@dataclass
class _Loop:
    """One open loop level: its iname, the variable, and its exclusive bound.

    ``owner`` is the iterator that opened the level. A level is closed when
    *that* iterator is asked for its second point, so an iterator closing a
    level it did not open means a loop was abandoned; see
    :meth:`Tracer.leave_loop`.

    ``target`` is the name the ``for`` statement binds, when it could be read,
    and ``where`` the line of the ``for``. ``state`` is what the frame running
    the ``for`` held when the level opened, and so before the ``for`` bound its
    target: what the loop's first iteration started from, which the frame at
    the close is compared with.
    """

    iname: str
    var: Var
    bound: Any
    owner: Any = None
    target: str | None = None
    where: str = ""
    state: _Snapshot | None = None
    #: What else bounds the loop, beside ``0 <= iname < bound``: the
    #: constraints of a polyhedral domain's fiber (see
    #: :meth:`SymDom.constraints_for`), as terms and as the isl text they
    #: render to.
    constraints: tuple[Any, ...] = ()
    texts: tuple[str, ...] = ()
    #: Which loop of the source this is, the same in every run of the body
    #: (:meth:`Tracer.site`), and the loop it is inside, by its key.
    key: Any = None
    parent: Any = None
    #: Every name the ``for`` binds, ``box, a, b`` for each of the three
    #: loops ``for box, a, b in R.dom`` opens: none of them is state the loop
    #: carries, since the ``for`` binds them all before each iteration.
    together: tuple[str, ...] = ()


@dataclass
class _Held:
    """A list, dict or set a loop could carry state in, copied at the loop's open.

    ``label`` is how the body reaches it (``acc``, or ``pair[0]`` for a list
    kept in a tuple), ``root`` the name the label starts with, and ``scope``
    ``"local"`` or ``"global"``. ``copy`` is shallow: its elements are the very
    objects the container held, so a change is seen one level deep.
    """

    label: str
    root: str
    scope: str
    container: Any
    copy: Any


@dataclass
class _Snapshot:
    """What the frame running a ``for`` held when the loop level opened.

    ``names`` is a copy of its locals, and ``local`` every name its code keeps
    as a local, cell or free variable rather than as a global. ``namespace``
    is its module's globals, the live dictionary, and ``globals`` the values
    then of the names its code rebinds there with ``global G``. ``held`` is
    every list, dict and set
    reachable from a local or from a global the code names: a container
    mutated in place is the same object after the iteration, so comparing the
    names cannot see what changed in it. See :func:`_snapshot`.
    """

    names: dict[str, Any]
    local: frozenset[str]
    namespace: Mapping[str, Any]
    globals: dict[str, Any]
    held: list[_Held]


class Tracer:
    """The state of one trace: open loops, the path taken, recorded statements.

    There is one tracer per :func:`trace` call, pushed on a module-level stack
    so that a proxy reached from anywhere in the body can find it. The body
    runs once per path through its branches (:meth:`decide`), with every loop
    taking exactly one generic point, and each run's statements are appended
    in execution order, which is source order. What a run opens (its loops,
    its answers, its statements and calls) starts empty in each run
    (:meth:`begin_run`); the names the term gives (loop variables, binders,
    call labels, reflected parameters, tables) are kept across runs, each
    given once to a place in the source (:meth:`site`), so that the runs
    name one loop alike and can be joined (:meth:`joined`).
    """

    def __init__(self, name: str, params: Mapping[str, Any]) -> None:
        self.name = name
        self.params = dict(params)
        #: The array parameters with their resolved types, filled in by
        #: :func:`trace` as the proxies are built. A reduction needs them to
        #: read off the exactness class of what it accumulates.
        self.array_types: dict[str, ArrType] = {}
        self.temporaries: dict[str, ArrType] = {}
        self.scoped_temporaries: dict[str, ScopedTemp] = {}
        self._closed_scoped: dict[str, _Loop] = {}
        self.inherits: dict[str, str] = {}
        self.called_with_distinct: set[str] = set()
        #: The isl parameters this trace reflects its non-affine bounds into,
        #: allocated once for the whole term so that ``cnt[r]`` is one parameter
        #: in every domain and cannot collide with a size the kernel declares.
        self.reflections = Reflections(params)
        self.loops: list[_Loop] = []
        self.stmts: list[Stmt] = []
        self._inames: set[str] = set()
        #: The loop levels that have closed, by iname, so that a statement
        #: mentioning one of their variables can be told which loop it is.
        self._closed: dict[str, _Loop] = {}
        #: Position of each open block in its parent, outermost first.
        self._path: list[int] = []
        #: How many children each open block has produced so far.
        self._counters: list[int] = [0]
        #: The calls with an effect outside the arrays that the body made, as
        #: ``(call, file:line)``, recorded by :class:`_CallWatch` and refused
        #: once the body has run.
        self.effects: list[tuple[str, str]] = []
        #: The thread running the body; calls on any other are not its effects.
        self.thread = threading.get_ident()
        #: The names a guard may hand isl as integers: the sizes, the scalar
        #: parameters of an integral sort (filled in by :func:`trace` from the
        #: signature), and every loop variable, added as it is made. isl holds
        #: every name of a constraint as an integer, so a comparison naming
        #: anything else is not stated as one; see :func:`constraints_of`.
        self.integers: set[str] = set()
        #: The parameters the body read a ragged row's length as, by
        #: ``val.dom[r].size`` (:meth:`row_length`).
        self.lengths: set[str] = set()
        #: The kernel's own code, which is watched and followed wherever it is
        #: installed; see :class:`_Own`. :func:`trace` sets it.
        self.own: _Own | None = None
        #: The constant tables the body reads, by the name it reads each by,
        #: and the proxy each read goes through; see :meth:`table`.
        self.tables: dict[str, Any] = {}
        self._table_proxies: dict[str, SymArr] = {}
        #: The kernels the body calls, each inlined where it is called
        #: (:mod:`loopty.calls`), as :class:`loopty.term.Call` records.
        self.calls: list[Any] = []
        #: The calls being inlined now, outermost first: their labels, and the
        #: kernel with the code of each function it was passed, so that a
        #: kernel that calls itself is refused (:mod:`loopty.calls`).
        self.inlining: list[tuple[str, Any]] = []
        #: How many calls of each kernel the body has made, for their labels.
        self._call_counts: dict[str, int] = {}
        #: Every name a sum's binder has been given in this trace, and the
        #: binders of the generators being driven now, innermost last, each
        #: with the iterator that bound it and lanky's trace of its generator
        #: (see :meth:`bind`).
        self.binders: set[str] = set()
        self.open_binders: list[tuple[Any, Var, Any, Any]] = []
        #: The sums over a ``Fin`` of a number the body added up term by
        #: term, by the identity of the value each made; see
        #: :meth:`unrolled_sum`.
        self.unrolled: dict[int, tuple[Any, tuple[str, int]]] = {}
        #: Scalar expressions explicitly bound via :func:`loopty.let`, keyed by
        #: identity (holding a reference so object ids are not reused during
        #: tracing). Lowering hoists them once into ``PRIVATE`` temporaries.
        self.lets: dict[int, Any] = {}
        #: Every loop of the source as it was entered, a ``for`` or a sum's
        #: binder, with its line and the calls it is inside
        #: (:class:`loopty.term.Binder`), which the term keeps for the
        #: handles a schedule names its loops by (:mod:`loopty.handles`).
        self.binder_records: list[Binder] = []
        # {{{ the runs and their paths
        #: The frame that calls the body, where a place in the source is
        #: counted from (:meth:`site`); :func:`trace` sets it.
        self.root: Any = None
        #: The runs so far, and the answers this run gives the conditions it
        #: asks first, the rest being ``True`` (:meth:`decide`).
        self.runs = 0
        self._forced: list[bool] = []
        #: This run's answers, in the order they were given, each a
        #: condition's index (:meth:`condition_index`) and its truth value.
        self.answers: list[tuple[int, bool]] = []
        #: The answers the statements recorded now are under, each with the
        #: loops open when it was given: one given inside a loop that has
        #: closed is no condition of what follows the loop (:meth:`path`).
        self._literals: list[tuple[int, bool, tuple[int, ...], str]] = []
        #: How many truth values this run was asked for; see MAX_ASKS. And
        #: where, by the frame's code, its instruction and the open loops.
        self._asks = 0
        self._asked_at: set[Any] = set()
        #: The values this run asked the truth of, by identity, each with its
        #: condition's index: a value asked again is the same condition.
        self._asked_values: dict[int, tuple[Any, int]] = {}
        #: Every condition asked in any run, by index, as the trace computed
        #: it, with the line that asked it first.
        self.conditions: list[tuple[Any, str]] = []
        #: The conditions asked inside a sum's term, by index, each with the
        #: binders open where it was asked first, outermost first, and the
        #: line of the innermost sum's ``for`` clause: a branch there chooses
        #: between two terms of that sum, and the runs are joined into one
        #: sum whose term is a select (:meth:`joined`).
        self.in_sums: dict[int, tuple[tuple[str, ...], str]] = {}
        #: The line of the ``for`` clause each sum's binder was bound at.
        self._binder_lines: dict[str, str] = {}
        #: The write each condition is asked after, by index: the place of the
        #: last statement before the ask that writes an array the condition
        #: reads, or ``None``. ``if x[i] > 0:`` asked again after ``x[i] =
        #: -x[i]`` is another condition (:meth:`condition_index`).
        self._epochs: list[Any] = []
        #: The guard the term is being built under: ``None`` while a run
        #: records, since its statements are joined across runs first, and
        #: the joined path condition while each is built (:meth:`joined`).
        self.building: Any = None
        #: Whether the term is being built (:meth:`joined`), where a statement
        #: has its path, rather than recorded by a run, where it has none yet:
        #: a ``reduce_max`` asks isl for an empty domain only then.
        self.finishing = False
        #: The names given to places in the source, by the place, so that
        #: every run names a loop, a sum's binder and a call alike.
        self._named: dict[Any, str] = {}
        #: How many times this run has reached each place, by the loop it is
        #: in and the frames from the body down (:meth:`site`).
        self._reached: dict[Any, int] = {}
        #: Each loop of the source by its key: the loop it is inside.
        self._loop_parents: dict[Any, Any] = {}
        #: What this run recorded, and what every finished run did.
        self._run: _Run = _Run()
        self._done: list[_Run] = []
        # }}}

    # {{{ calls of other kernels

    def call_label(self, kernel: str) -> str:
        """The label of the next call of ``kernel``: ``dot``, then ``dot@2``.

        A call is labelled once, where the source makes it (:meth:`site`), so
        a call after an ``if`` is ``dot@2`` in every run, whether the branch
        before it called ``dot`` or not.
        """
        place = self.site("call")
        label = self._named.get(place)
        if label is not None:
            return label
        count = self._call_counts.get(kernel, 0) + 1
        self._call_counts[kernel] = count
        label = kernel if count == 1 else f"{kernel}@{count}"
        self._named[place] = label
        return label

    def bind(
        self, iterator: Any, binder_trace: Any, domain: Any, where: str = ""
    ) -> Var:
        """Bind a sum's binder over ``domain``, the next of ``binder_trace``'s.

        lanky names a binder after the generator's loop target (``k`` in
        ``reduce_sum(a[k] * b[k] for k in a.dom)``). Inside a kernel called
        from this body (:mod:`loopty.calls`) that name is the callee's, and
        may already be a loop, a size or another sum's binder of the caller,
        which isl would take for one dimension: such a binder gets a name of
        its own, ``k_0``, as a loop the call opens does. The body's own
        binders keep their names, and a clash among them is refused where
        the sum is recorded, naming both (:func:`lower_reductions`).

        The binder is open until its iterator is exhausted
        (:meth:`release`), which is where a call made inside the generator
        reads it as one of the points the call is made at. ``where`` is the
        line of the generator's ``for`` clause, which the binder's record
        keeps (:class:`loopty.term.Binder`).
        """
        position = len(binder_trace.binders)
        stem = None
        if position < len(binder_trace.names):
            stem = binder_trace.names[position]
        place = self.site("binder")
        named = self._named.get(place)
        if named is not None and stem is not None:
            # The name an earlier run gave this binder, so that the runs agree.
            binder_trace.names[position] = named
        elif named is not None and position == len(binder_trace.names):
            # A binder the generator names nothing for, which lanky would
            # name from a global counter, _i<k>, another in every run: the
            # place's name is canonical, so the runs' sums are alike where
            # their binders are (_select compares them by name).
            binder_trace.names.append(named)
        elif self.inlining and stem is not None and self._binder_clashes(stem):
            binder_trace.names[position] = self._fresh_binder(stem)
        var = binder_trace.bind(domain)
        self._named.setdefault(place, var.name)
        self.binders.add(var.name)
        self._binder_lines[var.name] = where
        self.binder_records.append(
            Binder(
                var.name,
                stem or var.name,
                where,
                sum=True,
                scope=tuple(label for label, _key in self.inlining),
            )
        )
        self.open_binders.append((iterator, var, domain, binder_trace))
        return var

    def release(self, iterator: Any) -> None:
        """The binder ``iterator`` bound is out of scope: its generator moved on."""
        self.open_binders = [
            entry for entry in self.open_binders if entry[0] is not iterator
        ]

    def _binder_clashes(self, name: str) -> bool:
        """Whether a binder named ``name`` would be taken for another name."""
        return (
            name in self._inames
            or name in self.binders
            or name in self.integers
            or name in self.params
            or name in self.tables
            or name in self.array_types
            or self.reflections.taken(name)
            or is_isl_keyword(name)
        )

    def _fresh_binder(self, stem: str) -> str:
        """A binder name like ``stem`` that nothing in the trace has."""
        suffix = 0
        name = f"{stem}_{suffix}"
        while self._binder_clashes(name):
            suffix += 1
            name = f"{stem}_{suffix}"
        return name

    # }}}

    def temporary(
        self, axes: tuple[Any, ...], dtype: Any, frame: Any, like: SymArr | None = None
    ) -> SymArr:
        """Allocate a dense array per invocation, recording ordinary zero writes."""
        from loopty.compose import _stored_name
        from loopty.contract import native_storage

        if self.loops or self.open_binders or self.answers or self.inlining:
            raise TraceError(
                "declare kernel-local arrays at the top of the kernel, "
                "outside loops, branches and inlined calls"
            )
        dimensions = [
            axis
            for typ in self.array_types.values()
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True)
            if not ragged
        ]
        if not axes or any(
            not (type(axis) is int and axis >= 0)
            and not any(structurally_equal(axis, known) for known in dimensions)
            for axis in axes
        ):
            raise TraceError(
                "kernel-local dimensions must be nonnegative integers or "
                "dense argument extents such as x.dom.size"
            )
        if like is not None and dtype is None:
            dtype = native_storage(like.type.dtype)
            if dtype is None:
                raise TraceError("give Arr.zeros_like an explicit dtype")
            inherited = self.inherits.get(
                like.name, like.name if like.name in self.params else None
            )
        else:
            inherited = None
        storage = np.dtype(dtype)
        if storage.type not in (
            np.float32, np.float64, np.complex64, np.complex128, np.int32, np.int64
        ) or not storage.isnative:
            raise TraceError(f"unsupported kernel-local storage {storage}")
        place = self.site("temporary")
        name = self._named.get(place)
        if name is None:
            stem = _stored_name(frame) or "tmp"
            name = self._fresh_binder(stem) if self._binder_clashes(stem) else stem
            self._named[place] = name
            self.reflections.reserve((name,))
            self.temporaries[name] = self.array_types[name] = ArrType(
                axes, storage.type, (False,) * len(axes)
            )
            if inherited is not None:
                self.inherits[name] = inherited
        indices = tuple(
            self.enter_loop(bound, f"{name}_zero_{i}") for i, bound in enumerate(axes)
        )
        self.record(Access(name, indices), 0, "assign", _location(frame))
        for _ in indices:
            self.leave_loop()
        return SymArr(name, self.temporaries[name], self)

    def scoped_temporary(
        self,
        axes: tuple[Any, ...],
        dtype: Any,
        frame: Any,
        *,
        like: SymArr | None = None,
        memory: str = "auto",
    ) -> SymArr:
        """Allocate a loop-scoped (or top-level) dense scratch array."""
        from loopty.compose import _stored_name
        from loopty.contract import native_storage

        if self.open_binders:
            raise TraceError(
                "scratch() cannot be declared inside a reduction expression "
                "(reduce_sum / reduce_max / reduce_min)"
            )
        if memory not in ("auto", "private", "local"):
            raise TraceError(
                f"scratch memory must be 'auto', 'private' or 'local', got {memory!r}"
            )
        known_sizes: set[str] = set()
        for typ in self.array_types.values():
            for dim in typ.shape_terms:
                known_sizes |= _free_size_names((dim,))
        known_sizes |= {
            pname
            for pname, ptyp in self.params.items()
            if not isinstance(ptyp, ArrType) and pname in self.integers
        }
        dimensions = [
            axis
            for typ in self.array_types.values()
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True)
            if not ragged
        ]
        if not axes:
            raise TraceError("scratch() needs at least one dimension")
        normalized_axes: list[Any] = []
        for axis in axes:
            if isinstance(axis, np.integer) and not isinstance(axis, bool | np.bool_):
                axis = int(axis)
            if type(axis) is int:
                if axis < 0:
                    raise TraceError(
                        f"scratch() dimension must be non-negative, got {axis}"
                    )
                normalized_axes.append(axis)
                continue
            if accesses_in(axis) or _variable_names(axis) & self.lengths:
                raise TraceError(
                    f"scratch() dimension {_shown(axis)} is ragged or data-dependent; "
                    "scratch extents must be constants or dense size expressions"
                )
            try:
                text = expr_text(axis, None, None)
            except (NonAffine, TypeError):
                raise TraceError(
                    f"scratch() dimension {_shown(axis)} must be a non-negative "
                    "integer or affine dense extent such as out.dom[ti].size"
                ) from None
            names = free_names(text)
            loop_names = names & (self._inames | self.binders)
            if loop_names:
                raise TraceError(
                    f"scratch() dimension {_shown(axis)} depends on loop variable "
                    f"{', '.join(sorted(loop_names))}; scratch extents must be "
                    "loop-invariant"
                )
            if not (
                any(structurally_equal(axis, known) for known in dimensions)
                or names <= known_sizes
            ):
                raise TraceError(
                    f"scratch() dimension {_shown(axis)} must be a non-negative "
                    "integer or dense size expression such as out.dom[ti].size"
                )
            normalized_axes.append(axis)
        resolved_axes = tuple(normalized_axes)
        if like is not None and dtype is None:
            dtype = native_storage(like.type.dtype)
            if dtype is None:
                raise TraceError("give scratch(like=...) an explicit dtype")
            inherited = self.inherits.get(
                like.name, like.name if like.name in self.params else None
            )
        else:
            inherited = None
        storage = np.dtype(dtype)
        if storage.type not in (
            np.float32,
            np.float64,
            np.complex64,
            np.complex128,
            np.int32,
            np.int64,
            np.uint32,
            np.uint64,
            np.int8,
            np.uint8,
            np.bool_,
        ) or not storage.isnative:
            raise TraceError(f"unsupported scratch storage dtype {storage}")
        scope = tuple(self.inames)
        place = self.site("scratch")
        name = self._named.get(place)
        if name is None:
            stem = _stored_name(frame) or "scratch"
            name = self._fresh_binder(stem) if self._binder_clashes(stem) else stem
            self._named[place] = name
            self.reflections.reserve((name,))
            arrtype = ArrType(
                resolved_axes, storage.type, (False,) * len(resolved_axes)
            )
            self.temporaries[name] = self.array_types[name] = arrtype
            self.scoped_temporaries[name] = ScopedTemp(name, arrtype, scope, memory)
            if inherited is not None:
                self.inherits[name] = inherited
        # Re-entering a branch run makes this scratch live again for this scope.
        self._closed_scoped.pop(name, None)
        indices = tuple(
            self.enter_loop(bound, f"{name}_zero_{i}")
            for i, bound in enumerate(resolved_axes)
        )
        self.record(Access(name, indices), 0, "assign", _location(frame))
        for _ in indices:
            self.leave_loop()
        return SymArr(name, self.temporaries[name], self)

    def _check_scoped_live(self, name: str, where: str) -> None:
        """Refuse any access to a ``scratch(...)`` array after its scope loop exited."""
        loop = self._closed_scoped.get(name)
        if loop is None:
            return
        variable = _loop_variable(loop)
        at = f" at {where}" if where else ""
        declared = f" at {loop.where}" if loop.where else ""
        raise TraceError(
            f"scratch array {name!r} escaped its enclosing loop {variable!r}"
            f"{declared} and cannot be accessed{at} after that loop exits"
        )

    # {{{ constant tables

    def table(self, values: Any, frame: Any, *, stem: str | None = None) -> SymArr:
        """The proxy a constant table is read through, recorded on first use.

        The table is named as it is declared, by the global of the module
        that reads it that holds that very object (``W = table([...])``), or
        else by the local or closure variable of the frame that reads it,
        the body's or a helper's; one no frame names (``tables["W"][q]``) is
        ``table``. The name is only what the term, the ledger and the
        generated code call it, so one that is already a parameter, a size,
        a scalar, a loop variable, a reflected parameter or another table of
        the kernel is made unique, ``W_table`` for a table named like the
        parameter ``W``.
        """
        for name, known in self.tables.items():
            if known is values:
                return self._table_proxies[name]
        from loopty.table import table_type

        stem = stem or _table_name(values, frame) or "table"
        taken = set(self.params) | self.integers | set(self.tables)

        def clashes(name: str) -> bool:
            # A reflected parameter already allocated (nl_n_m for a bound n *
            # m) is a name of the term too, and is not in the sets above.
            return name in taken or self.reflections.taken(name)

        name = stem if not clashes(stem) else f"{stem}_table"
        count = 0
        while clashes(name):
            count += 1
            name = f"{stem}_table_{count}"
        arrtype = table_type(values)
        self.tables[name] = values
        self.array_types[name] = arrtype
        self.reflections.reserve([name])
        proxy = SymArr(name, arrtype, self)
        self._table_proxies[name] = proxy
        return proxy

    # }}}

    # {{{ loops

    def fresh_iname(self, hint: str | None) -> str:
        """A loop variable name, from the ``for`` target when one can be read.

        The name avoids every name the term already uses: earlier inames,
        reflected parameters, and the sizes and parameters the signature
        declares. A ``for k in x.dom`` over ``x: Arr[Fin[k], Real]`` would
        otherwise make one isl dimension of the size and the iname, and the
        loop's domain ``0 <= k < k`` would be empty. It avoids isl's keywords
        too (:func:`loopty.flow.is_isl_keyword`): a loop variable ``max`` is
        ``max_0``, since isl's reader took ``max`` as its keyword in the
        loop's domain and failed with a syntax error.
        """
        stem = hint or f"i{len(self._inames)}"
        name = stem
        suffix = 0
        while (
            name in self._inames
            or self.reflections.taken(name)
            or is_isl_keyword(name)
        ):
            name = f"{stem}_{suffix}"
            suffix += 1
        self._inames.add(name)
        self.integers.add(name)
        # An iname and a reflected parameter share one isl space, so neither may
        # take a name the other has.
        self.reflections.reserve((name,))
        return name

    def enter_loop(
        self,
        bound: Any,
        hint: str | None,
        owner: Any = None,
        frame: Any = None,
        constraints: Callable[[Var], Sequence[Any]] | None = None,
        together: tuple[str, ...] = (),
    ) -> Var:
        """Open a loop level over ``0 <= i < bound`` and return its variable.

        The variable is named once for the place in the source the loop is
        at (:meth:`site`), so every run of the body names it alike.
        ``together`` are the names the ``for`` binds when it binds more than
        one, ``for box, a, b in R.dom``.

        ``constraints`` gives, for the loop's variable, whatever else bounds
        the loop: the constraints of the fiber of a polyhedral domain it runs
        over, at the fiber's prefix (:meth:`SymDom.constraints_for`). They are
        part of the loop nest, every statement inside is over them, and each
        has to be a comparison isl states exactly, or the loop is refused
        rather than widened (:func:`_domain_texts`).

        ``hint`` is the ``for`` target, and ``frame`` the frame running the
        ``for``, as it is now, before it binds that target. What it holds is
        copied (see :func:`_snapshot`), because ``frame.f_locals`` is a live,
        write-through view from Python 3.13 on (PEP 667), and before that a
        dictionary the frame refreshes in place on the next access, so either
        way the level would otherwise see the locals at its close twice.

        A frame whose code can ask whether a name is bound is refused here,
        before anything is copied; see :func:`_binding_probes`.
        """
        place = self.site("loop")
        parent = self.loops[-1].key if self.loops else None
        name = self._named.get(place)
        if name is None:
            name = self.fresh_iname(hint)
            self._named[place] = name
        var = Var(name)
        loop = _Loop(
            name, var, bound, owner, target=hint, key=place, parent=parent,
            together=together,
        )
        self._loop_parents[place] = parent
        self._run.children.setdefault(parent, []).append(("loop", place))
        self.binder_records.append(
            Binder(
                name,
                hint or name,
                _location(frame) if frame is not None else "",
                scope=tuple(label for label, _key in self.inlining),
            )
        )
        if constraints is not None:
            loop.constraints = tuple(constraints(var))
            dom = getattr(owner, "dom", None)
            spelled = _domain_text(dom) if isinstance(dom, SymDom) else "the domain"
            loop.texts = _domain_texts(loop.constraints, self, (), spelled)
        if frame is not None:
            loop.where = _location(frame)
            probes = _binding_probes(frame)
            if probes:
                raise TraceError(_probe_message(loop, probes))
            loop.state = _snapshot(frame, self._owned())
        self.loops.append(loop)
        self._path.append(self._position())
        self._counters.append(0)
        return var

    def _owned(self) -> set[int]:
        """The containers the tracer keeps for itself, by identity.

        No body can carry state in them, and a helper frame that reaches one
        would otherwise see it change as statements are recorded. The symbolic
        arrays and domains need no entry: they are not containers.
        """
        run = vars(self._run).values()
        return {id(value) for value in (*vars(self).values(), *run, _TRACERS)}

    def leave_loop(self, owner: Any = None, frame: Any = None) -> None:
        """Close the innermost loop level, refusing to close somebody else's.

        A level is popped when its iterator is asked for a second point and
        raises ``StopIteration``. A ``break`` or a ``return`` inside the loop
        means that never happens, and the level stays open: the next statement
        would then be recorded under a loop variable the body has left, and the
        enclosing loop's own ``StopIteration`` would pop the abandoned level
        instead of its own. That mismatch is what is caught here, at the point
        where it happens, so the message can name the loop.

        ``frame`` is the frame running the ``for``, now that the body has run
        once. A name bound to a different value than it had when the loop
        opened, or a container whose contents changed, is state the second
        iteration would start from, which the trace never runs; see
        :meth:`_carried`.
        """
        if owner is not None and self.loops and self.loops[-1].owner is not owner:
            raise TraceError(_abandoned_message([self.loops[-1].iname]))
        loop = self.loops.pop()
        self._closed[loop.iname] = loop
        for scoped in self.scoped_temporaries.values():
            if loop.iname in scoped.scope and scoped.name not in self._closed_scoped:
                self._closed_scoped[scoped.name] = loop
        self._path.pop()
        self._counters.pop()
        if loop.state is None or frame is None:
            return
        carried = self._carried(loop, frame.f_locals, frame=frame)
        if carried:
            raise TraceError(_carried_message(loop, carried))

    def _carried(
        self, loop: _Loop, after: Mapping[str, Any], frame: Any = None
    ) -> list[_Carried]:
        """The state ``loop`` carries into its next iteration, with both values.

        A name counts when it was bound before the loop opened and is bound to
        a different value after one iteration, whatever the value is: a term,
        or a plain Python number such as a counter ``k = k + 1`` that ends up
        in an index. A name the iteration deleted counts too, since the next
        iteration starts without it. So does a global the code of the frame
        rebinds with ``global G``. Rebinding to the identical object or to an
        equal value carries nothing (see :func:`_same_value`), and a name
        first bound inside the loop is a per-iteration temporary.

        A list, dict or set counts when it was reachable before the loop opened
        and its contents are different after one iteration (see
        :func:`_changed`), which is how ``acc[0] = acc[0] + x[i]`` and
        ``seen.add(i)`` show up; a container first created inside the loop is
        per-iteration scratch, like a temporary name. A change nested deeper
        than the container's own elements, such as ``acc[0][0] += 1``, is not
        seen, and neither is an attribute an object holds.

        Two things are left alone on purpose:

        * the loop's own target, which the ``for`` rebinds before every
          iteration, so no iteration can read the value the previous one left,
          and the other names of the same ``for``, ``a`` and ``b`` of ``for
          box, a, b in R.dom``;
        * a name whose value before the loop already mentions the variable of
          a loop that has closed, such as a ``for`` target reused by a later
          loop, and likewise a global, or an element of a container, whose
          value does. Anything that reads such a value is refused as an escaped
          loop variable by :meth:`record`, wherever the read ends up, so there
          is nothing the comparison here could add.
        """
        state = loop.state
        if state is None:
            return []
        closed = self._inames.difference(self.inames)
        out: list[_Carried] = []
        # A global is a name like a local, down to the loop's own target:
        # ``global i`` before ``for i in x.dom`` stores the target there. The
        # ``for`` stores it in one scope only, so a global that a helper
        # defined in the body rebinds under the name of a local target is
        # still state.
        stored = "name" if loop.target in state.local else "global"
        scopes = (
            (state.names, after, "name"),
            (state.globals, state.namespace, "global"),
        )
        for values, now, kind in scopes:
            for name, before in values.items():
                if name == loop.target and kind == stored:
                    continue
                if name in loop.together and kind == stored:
                    # Another name of the same for, bound before each pass.
                    continue
                value = now[name] if name in now else _UNBOUND
                if loop.target is None and value is loop.var:
                    # The target could not be read off the bytecode; the name
                    # still holding the loop's own variable is that target.
                    continue
                if _same_value(before, value):
                    continue
                if _loop_variables(before, closed):
                    continue
                if (
                    kind == "name"
                    and value is not _UNBOUND
                    and frame is not None
                    and overwritten_before_read(
                        frame.f_code,
                        normalize_offset(frame.f_code, frame.f_lasti),
                        name,
                    )
                ):
                    continue
                holder = repr(name) if kind == "name" else f"the global {name!r}"
                out.append(_Carried(holder, name, name, before, value, kind))
        # A container whose name was rebound is reported as that rebinding.
        reported = {entry.name for entry in out}
        for held in state.held:
            change = None if held.root in reported else _changed(held, closed)
            if change is None:
                continue
            cell, before, value = change
            scope = "global " if held.scope == "global" else ""
            kind = type(held.container).__name__
            out.append(
                _Carried(
                    f"the {scope}{kind} {held.label!r}",
                    held.root,
                    cell,
                    before,
                    value,
                    "container",
                )
            )
        return out

    def _position(self) -> int:
        """The position of the next child of the innermost open block."""
        position = self._counters[-1]
        self._counters[-1] = position + 1
        return position

    @property
    def inames(self) -> tuple[str, ...]:
        """The enclosing inames, outermost first."""
        return tuple(loop.iname for loop in self.loops)

    @property
    def bounds(self) -> tuple[Any, ...]:
        """The exclusive bounds of the enclosing loops, outermost first."""
        return tuple(loop.bound for loop in self.loops)

    def loop_constraints(self) -> tuple[str, ...]:
        """The isl text of what else bounds the enclosing loops.

        The constraints of the polyhedral fibers they run over (see
        :meth:`enter_loop`), which belong to the loop nest as its bounds do.
        """
        return tuple(text for loop in self.loops for text in loop.texts)

    # }}}

    # {{{ branches: the path one run takes

    def begin_run(self, forced: Sequence[bool]) -> None:
        """Start a run of the body that answers its first conditions ``forced``.

        Everything a run opens starts empty: its loops, its answers, the
        statements and calls it records. The names given to places in the
        source are kept (:meth:`site`).
        """
        self.runs += 1
        self._forced = list(forced)
        self.answers = []
        self._literals = []
        self._asks = 0
        self._asked_at = set()
        self._asked_values = {}
        self._reads: dict[int, _HeldRead] = {}
        self._closed_scoped = {}
        self.loops = []
        self.open_binders = []
        self.inlining = []
        self._path = []
        self._counters = [0]
        self.stmts = []
        self.calls = []
        self.binder_records = []
        self._reached = {}
        self._run = _Run()

    def row_length(self, bound: Any) -> Any:
        """``val.dom[r].size`` of a ragged row: the parameter its loop runs to.

        The bound of a ragged axis is ``cnt[r]``, a row of its counts family,
        which is no array of the body's when the family is count-free
        (``Ragged("fam")``), and which pymbolic gives no order to: ``if
        val.dom[r].size > 0:`` raised a ``TypeError``, and ``== 0`` was
        Python's ``False``. So it is the parameter a loop over the row is
        bounded by (:class:`loopty.idx.Reflections`), one name for one row,
        which compares and computes as a size does. Where the row is a loop
        variable the parameter is an integer a guard states to isl, as the
        loop's bound is: ``if val.dom[r].size > 0:`` narrows the statement to
        the rows with an entry, which is what a ``reduce_max`` over the row
        needs. The lowering computes it as it computes the loop's bound, from
        the counts or the offsets (:meth:`loopty.lower._Builder.row_length`),
        and natively it is the row's ``int``. Any other bound is returned as
        it is.
        """
        if not (
            isinstance(bound, prim.Subscript)
            and isinstance(bound.aggregate, prim.Variable)
        ):
            return bound
        families = {
            axis.name
            for typ in self.array_types.values()
            if typ.domain is None
            for axis, ragged in zip(typ.axes, typ.ragged, strict=True)
            if ragged and isinstance(axis, prim.Variable)
        }
        if bound.aggregate.name not in families:
            return bound
        name = self.reflections.symbol(bound)
        self.lengths.add(name)
        row = bound.index[0] if isinstance(bound.index, tuple) else bound.index
        if isinstance(row, prim.Variable) and row.name in self.inames:
            self.integers.add(name)
        return Var(name)

    def refuse_length_index(
        self, array: str, indices: Sequence[Any], where: str
    ) -> None:
        """Refuse a cell of ``array`` chosen by a ragged row's length.

        A row's length is one parameter for every row to the rules that
        compare two instances (:func:`loopty.flow.fiber_parameters`), which
        they let differ between instances in a domain, and not in a cell an
        index computes from it; so ``val[r, val.dom[r].size - 1]`` is refused
        rather than ordered wrongly against another row's write.
        """
        if not self.lengths:
            return
        named = sorted(_variable_names(tuple(indices)) & self.lengths)
        if not named:
            return
        spelled = " and ".join(_shown(self.reflections.get(name)) for name in named)
        raise TraceError(
            f"{array}[{_key_text(_key_of(indices))}] at {where} picks its cell by "
            f"the length of a ragged row ({spelled}), which loopty reads as a "
            "value and as a bound, and not yet as an index. Loop over the row "
            "and test the position instead: 'for j in val.dom[r]:' and "
            "'if j + 1 == val.dom[r].size:'"
        )

    def refuse_length_row(
        self, spelled: Callable[[], str], index: Any, where: str
    ) -> None:
        """Refuse a row picked by a ragged row's length, at any depth of its index.

        ``b.dom[a.dom[r + 1].size]``, or the row view ``b[k]`` with ``k`` that
        length: the length of the row of ``b`` would be a parameter whose row
        is the parameter of ``a``'s length, behind which row ``r + 1`` of
        ``a`` is hidden. That row's counts or offsets reads and its in-bounds
        fact would go unstated, and the interpreter would have no value for
        it. So it is refused, as a cell picked by a length is
        (:meth:`refuse_length_index`), whatever name the body gave the
        length.
        """
        if not self.lengths:
            return
        named = sorted(_variable_names(index) & self.lengths)
        if not named:
            return
        lengths = " and ".join(_shown(self.reflections.get(name)) for name in named)
        raise TraceError(
            f"{spelled()} at {where} picks its row by the length of a ragged row "
            f"({lengths}), which loopty reads as a value and as a bound, and not "
            "yet as the index of a row. Write the lengths to an array in a "
            "kernel of its own, before this one, and pick the row by that "
            "array: 'size[r] = a.dom[r].size' there, 'b.dom[size[r]]' here"
        )

    def read_cell(self, cell: Subscript, where: str) -> Subscript:
        """Keep the identity of this evaluation, distinct from a fresh reread."""
        self._reads[id(cell)] = _HeldRead(cell, where, len(self.stmts), self.inames)
        return cell

    def _note_held_reads(self, value: Any, where: str) -> None:
        """Keep delayed uses for the write check after impossible paths are gone."""
        for node in _nodes(value):
            read = self._reads.get(id(node))
            if read is None:
                continue
            if read.position == len(self.stmts) and read.inames == self.inames:
                continue
            self._run.held_uses.append(
                _ReadUse(read, where, len(self.stmts), self.inames, self.domain())
            )

    def end_run(self, finished: bool) -> None:
        """Keep what the run recorded, unless it stopped at a path isl shows empty."""
        if finished:
            self._run.binders = list(self.binder_records)
            self._run.answers = dict(self.answers)
            self._done.append(self._run)

    def site(self, kind: str) -> Any:
        """Which place in the source the body is at, the same in every run.

        The frames from the body's own down to the caller of this, each by its
        code and the instruction it is at, inside the innermost open loop,
        and counted: the second ``for`` a helper opens, called twice in a row,
        is another place than the first. A loop, a statement, a sum's binder
        or a call at one place is the same one in every run of the body,
        whichever path led there, and is named alike (:meth:`enter_loop`,
        :meth:`bind`, :meth:`call_label`) and joined (:meth:`joined`).
        """
        frames: list[tuple[Any, int]] = []
        frame = sys._getframe(1)
        while frame is not None and frame is not self.root:
            frames.append(
                (frame.f_code, normalize_offset(frame.f_code, frame.f_lasti))
            )
            frame = frame.f_back
        parent = self.loops[-1].key if self.loops else None
        place = (kind, parent, tuple(frames))
        count = self._reached.get(place, 0)
        self._reached[place] = count + 1
        return (*place, count)

    def condition_index(self, condition: Any, where: str, epoch: Any = None) -> int:
        """The index of ``condition`` among every condition any run asked.

        One condition is one index wherever it is asked, as long as no
        statement between the asks writes an array it reads: ``epoch`` is the
        place of the last such write before this ask (:meth:`_epoch`), and a
        condition asked after another write is another index, which a run
        answers apart from the first.
        """
        for index, (known, _where) in enumerate(self.conditions):
            if self._epochs[index] == epoch and _same(known, condition):
                return index
        self.conditions.append((condition, where))
        self._epochs.append(epoch)
        return len(self.conditions) - 1

    def _epoch(self, condition: Any) -> Any:
        """Where this run last wrote an array ``condition`` reads, or ``None``.

        The place (:meth:`site`) of the statement, which every run that
        recorded it names alike.
        """
        reads = _arrays_read(condition)
        if not reads:
            return None
        for record in reversed(self._run.records):
            if record.stmt.assignee.array in reads:
                return record.key
        return None

    def decide(self, condition: Any, frame: Any) -> bool:
        """Answer the truth value a branch of the body asks ``condition`` for.

        ``frame`` is the frame that asks, the body's or a helper's. The first
        conditions a run asks are answered as :meth:`begin_run` was told, and
        every one after them ``True``; :func:`trace` runs the body again with
        each of those answered ``False``. A condition this run has answered
        already gets the same answer, since one run is one path: ``x and y``
        asks ``x`` twice when it is false, and ``if a < 2:`` twice in a row
        branches alike. Computed again after the run wrote an array it
        reads, it is another condition (:meth:`condition_index`): ``if x[i] >
        0:`` after ``x[i] = -x[i]`` is answered apart. The value a name holds,
        ``flag = x[i] > 0`` asked as ``if flag:``, is the condition it was.

        The condition is checked as any value the body computes is: ``~`` of
        a Python bool is refused (:func:`_refuse_bitwise`), since natively it
        is the integer ``-2`` or ``-1``, which Python's ``if`` takes as true,
        and so is a variable of a loop that has closed, which a Python name
        carried past it (:func:`_escaped_message`). A ``while`` on it is
        refused: its paths have no bound. So is a run that has asked more
        than :data:`MAX_ASKS` times, which a loop around a branch that never
        leaves it does. Where the answer leaves a path isl shows to be empty
        (``a < 2`` and then ``a == 3``), the run stops (:class:`_EmptyPath`):
        no point takes it, natively or compiled.
        """
        where = _location(frame)
        if any(isinstance(node, Sum | Reduction) for node in _nodes(condition)):
            raise TraceError(
                f"the condition {_shown(condition)!r} at {where} contains a reduction. "
                "A reduction in a branch predicate has no separate compiled "
                "instruction to compute its sum. Store the sum in an array in "
                "a preceding statement and test that cell in the condition"
            )
        sorts = {**self.params, **self.array_types}
        held = condition
        self._note_held_reads(held, where)
        condition = _exact_guard(condition, self)
        # Python's own if: nothing refuses the integer ~ makes of a Python
        # bool natively, so the trace refuses it wherever it is.
        _refuse_bitwise(condition, sorts, where)
        _refuse_arithmetic(condition, sorts, where)
        escaped = _loop_variables(
            condition, self._inames, bound=self.inames, reflections=self.reflections
        )
        if escaped:
            loops = [self._closed[name] for name in sorted(escaped)]
            raise TraceError(
                _escaped_message(loops, f"the condition {_shown(condition)!r}", where)
            )
        binders = self.open_sum_binders()
        # A sum's generator is a loop of Python's that lanky runs once per
        # sum, at its generic point: asked again in one run, it is another
        # sum's (a helper's called twice), not another pass of a while.
        summing = self._driven_sum() if binders else None
        lasti = normalize_offset(frame.f_code, frame.f_lasti)
        asking = (
            frame.f_code,
            lasti,
            tuple(id(loop) for loop in self.loops),
            summing,
        )
        if asking in self._asked_at and loops_back(frame.f_code, lasti):
            # The second pass of a while on it: the first may be an if
            # ending a while True, which asks once per pass as well.
            raise TraceError(_while_message(condition, where))
        self._asked_at.add(asking)
        self._asks += 1
        if self._asks > MAX_ASKS:
            refusal = TraceError(_unending_message(condition, where))
            # The message already gives the count and the last condition.
            refusal.branch = ""
            raise refusal
        known = self._asked_values.get(id(held))
        if known is not None and known[0] is held:
            # The value Python holds, flag = x[i] > 0.0, asked again: what it
            # was when it was computed, whatever the run wrote since.
            index = known[1]
        else:
            index = self.condition_index(condition, where, self._epoch(condition))
            self._asked_values[id(held)] = (held, index)
        if binders:
            line = self._binder_lines.get(binders[-1]) or where
            self.in_sums.setdefault(index, (binders, line))
        for asked, value in self.answers:
            if asked == index:
                self._literal(index, value, where)
                return value
        position = len(self.answers)
        value = self._forced[position] if position < len(self._forced) else True
        self.answers.append((index, value))
        self._literal(index, value, where)
        return value

    def open_sum_binders(self) -> tuple[str, ...]:
        """The binders of the sums whose terms are being traced now, outermost first.

        A binder loopty bound over a domain (:meth:`bind`), and one lanky
        bound itself, over a ``Fin`` of a size, in the innermost generator.
        Empty outside every sum's generator.
        """
        from lanky.terms import current_trace

        names = [var.name for _iterator, var, _domain, _trace in self.open_binders]
        trace = current_trace()
        if trace is not None:
            names.extend(var.name for var, _domain in trace.binders)
        return tuple(dict.fromkeys(names))

    def _driven_sum(self) -> int:
        """Which generator of this run lanky is driving now, by its trace."""
        from lanky.terms import current_trace

        trace = current_trace()
        for number, known in enumerate(self._run.sums):
            if known is trace:
                return number
        self._run.sums.append(trace)
        return len(self._run.sums) - 1

    def _literal(self, index: int, value: bool, where: str) -> None:
        """Put the answer on the path of what follows, unless it is on it already.

        Where isl shows the path with this answer to be empty, the run stops
        (:class:`_EmptyPath`); where it shows the path with the other answer
        to be, this one holds wherever the path does, ``assert i < n`` in a
        loop over ``Fin[n]``, and says nothing a guard needs.
        """
        if any(known == index for known, _value, _term in self.path()):
            return
        term = self._said(index, value)
        if self._empty_with(term):
            raise _EmptyPath
        if self._empty_with(self._said(index, not value)):
            return
        if index not in self.in_sums and _arrays_read(self.conditions[index][0]):
            # Where it went on the path among the statements, for what a
            # write after it does to those under it (_refuse_stale_conditions).
            # A condition in a sum's term reads at the sum's points, which
            # its reduction lists, and is no evaluation of the statement's.
            parent = self.loops[-1].key if self.loops else None
            self._run.children.setdefault(parent, []).append(("cond", index))
            before = self.path()
            place = self.site("evaluation")
            key = (place, index, tuple(answer[:2] for answer in before))
            self._run.evaluations[key] = _Evaluated(
                index, before, tuple(self.loops), where
            )
            self._run.children[parent].append(("evaluation", key))
        self._literals.append(
            (index, value, tuple(id(loop) for loop in self.loops), where, term)
        )

    def _said(self, index: int, value: bool) -> Any:
        """Condition ``index``, or its negation, as a guard says it here.

        The negation of an equality of integers is the one side of it the
        loops and the path leave: the ``else`` of ``if i == 0:`` in a loop
        over ``Fin[n]`` is ``i > 0``, which isl states, where ``i != 0`` is
        no constraint it can. Any other negation is :meth:`literal`'s.
        """
        from lanky.terms import Comparison

        condition = self.conditions[index][0]
        if value:
            return condition
        if (
            isinstance(condition, prim.Comparison)
            and condition.operator == "=="
            and _integral(condition, self)
        ):
            for below, above in (("<", ">"), (">", "<")):
                if self._empty_with(Comparison(condition.left, below, condition.right)):
                    return Comparison(condition.left, above, condition.right)
        return _negation(condition, self)

    def path(self) -> tuple[tuple[int, bool, Any], ...]:
        """The answers what the body records now is under, in the order given.

        Each is ``(condition, answer, as a guard says it)``, the condition by
        its index. An answer given inside a loop that has closed since is
        left out: the loop's body ran at a generic point of it, and what
        follows the loop runs whichever way the branch inside went.
        """
        open_loops = tuple(id(loop) for loop in self.loops)
        return tuple(
            (index, value, term)
            for index, value, loops, _where, term in self._literals
            if open_loops[: len(loops)] == loops
        )

    def literal(self, index: int, value: bool) -> Any:
        """Condition ``index`` as a guard says it, or its negation.

        The negation of an affine comparison of integers is its complement,
        ``a >= 2`` for ``not (a < 2)``, which isl states and a reader knows;
        that of anything else is ``not (...)``, which says what the body
        tested, a comparison of numbers that may be NaN included.
        """
        condition = self.conditions[index][0]
        return condition if value else _negation(condition, self)

    def guard_of(self, path: Sequence[tuple[Any, Any, Any]]) -> Any:
        """The conjunction of the answers ``path``, or ``None``."""
        terms = [term for _index, _value, term in path]
        if not terms:
            return None
        if len(terms) == 1:
            return terms[0]
        return prim.LogicalAnd(tuple(terms))

    def path_guard(self) -> Any:
        """The path condition of what the body records now, or ``None``."""
        return self.guard_of(self.path())

    def path_text(self, path: Sequence[tuple[Any, Any, Any]] | None = None) -> str:
        """A path condition as the source says it: ``a >= 2 and x[i] > 0``."""
        if path is None:
            path = self.path()
        return " and ".join(_shown(term) for _index, _value, term in path)

    def _empty_with(self, term: Any) -> bool:
        """Whether isl shows that no point of the loops takes the path and ``term``.

        Only a condition isl states can empty a path; one it cannot is never
        shown empty, whatever it says.
        """
        if not constraints_of(term, self):
            return False
        guard = self.guard_of((*self.path(), (None, None, term)))
        try:
            points = domain_set(
                self.inames,
                self.bounds,
                constraints=(*self.loop_constraints(), *constraints_of(guard, self)),
                reflections=self.reflections,
            )
            return bool(points.is_empty())
        except Exception:  # noqa: BLE001 - a set isl cannot read is no answer
            return False

    def guard(self) -> Any:
        """The guard the statement being built is under, or ``None``.

        ``None`` while a run records: its statements are joined across runs
        before any is built under its path (:meth:`joined`).
        """
        return self.building

    # }}}

    def domain(self) -> Any:
        """The isl set of the enclosing loop nest, narrowed by the guard.

        Only a comparison isl can state narrows it: an affine one, over loop
        variables, sizes and scalars of an integral sort (see
        :func:`constraints_of`). Every other conjunct of the guard is left to
        the statement's guard predicate, evaluated at run time, and the domain
        is wider than the instances that write; :meth:`unnarrowed` says which
        conjuncts, and why.
        """
        return domain_set(
            self.inames,
            self.bounds,
            constraints=(
                *self.loop_constraints(),
                *constraints_of(self.guard(), self),
            ),
            reflections=self.reflections,
        )

    def unnarrowed(self) -> tuple[tuple[str, str], ...]:
        """The conjuncts of the guard that do not narrow :meth:`domain`.

        Each is ``(conjunct, why)``, the conjunct as the body spells it. A
        statement records them (:attr:`loopty.term.Stmt.unnarrowed`), so that
        the facts stated over its domain can say that the domain is an
        over-approximation, and of what.
        """
        return tuple(
            (_shown(part), why) for part, why in _unstated(self.guard(), self)
        )

    def loop_domain(self) -> Any:
        """The isl set of the enclosing loop nest with no guard applied.

        Where a statement's loops read their bounds, which a guard does not
        change: isl simplifies a narrowed set, and ``k == j`` leaves no
        constraint of the bound of ``k`` in it (#111).
        """
        return domain_set(
            self.inames,
            self.bounds,
            constraints=self.loop_constraints(),
            reflections=self.reflections,
        )

    def path_sets(
        self, path: Sequence[tuple[int, bool, Any]]
    ) -> tuple[tuple[Any, Any], ...]:
        """Each answer of ``path`` with the points its condition is asked at.

        Python asks the conditions of a path in turn, each where the ones
        before it held: ``if i > 0 and x[i - 1] > 0:`` reads ``x[i - 1]``
        only where ``i > 0``. So the reads of each condition happen over the
        loop nest narrowed by the answers before it, where isl states them
        (:attr:`loopty.term.Stmt.path`).
        """
        out: list[tuple[Any, Any]] = []
        for position, (_index, _value, term) in enumerate(path):
            before = self.guard_of(path[:position])
            points = domain_set(
                self.inames,
                self.bounds,
                constraints=(
                    *self.loop_constraints(),
                    *constraints_of(before, self),
                ),
                reflections=self.reflections,
            )
            out.append((term, points))
        return tuple(out)

    def record(
        self,
        assignee: Access,
        expr: Any,
        kind: str,
        where: str,
        source: Any = None,
        exactness: str | None = None,
        text: str = "",
    ) -> Stmt:
        """Append one statement instance family to the run being recorded.

        A statement that mentions the variable of a loop it is not inside is
        refused. Every statement is a family over its own inames, so such a
        variable would be free in the term, and the only way one gets there is
        a Python name carrying the loop's generic point past the loop: out of
        it, as in ``for i in x.dom: s = s + x[i]`` followed by ``y[0] = s``, or
        into a later loop through a bound or a guard.

        ``source`` is the right-hand side as the body built it, before
        :func:`lower_reductions` gave its reductions an isl domain. It is
        looked at too, because each reduction binder's bound is still its own
        there: ``reduce_sum(... for r in val.dom[r])`` after a loop over ``r``
        reads that loop's ``r`` in its bound, which the lowered domain can no
        longer tell from the binder. It is what the statement is built from
        again once the runs are joined, under its joined path
        (:meth:`joined`); the statement recorded here has no guard.

        ``exactness`` is the class of an update, ``y[cell[c, j]] += v``
        (:func:`update_exactness`), which :attr:`loopty.term.Stmt.exactness`
        keeps.

        ``text`` is the statement as the source writes it, which the
        statement keeps with the names the source gives its loops
        (:attr:`loopty.term.Stmt.text`, :attr:`~loopty.term.Stmt.spelled`),
        and the sums over a ``Fin`` of a number it adds up term by term are
        read off ``source`` (:meth:`unrolled_in`).
        """
        self._note_held_reads(
            (assignee.indices, expr if source is None else source), where
        )
        if self._closed_scoped:
            self._check_scoped_live(assignee.array, where)
            for node in (assignee.indices, expr, self.guard()):
                if node is None:
                    continue
                for acc in accesses_in(node):
                    self._check_scoped_live(acc.array, where)
        escaped = self._escaped(assignee, expr, source)
        if escaped:
            cell = (
                _shown(_subscript(assignee.array, assignee.indices))
                if assignee.indices
                else assignee.array
            )
            loops = [self._closed[name] for name in sorted(escaped)]
            raise TraceError(_escaped_message(loops, f"the write to {cell}", where))
        guard = self.guard()
        stmt = Stmt(
            id=f"S{len(self.stmts)}",
            inames=self.inames,
            domain=self.domain(),
            assignee=assignee,
            expr=expr,
            kind=kind,
            guard=guard,
            where=where,
            order=(*self._path, self._position()),
            loop_domain=self.loop_domain() if guard is not None else None,
            unnarrowed=self.unnarrowed(),
            exactness=exactness if kind == "accumulate" else None,
            text=text,
            spelled=self.spelled(),
            unrolled=self.unrolled_in(expr if source is None else source),
        )
        self.stmts.append(stmt)
        parent = self.loops[-1].key if self.loops else None
        self._run.children.setdefault(parent, []).append(
            ("stmt", len(self._run.records))
        )
        self._run.records.append(
            _Record(
                key=self.site("stmt"),
                stmt=stmt,
                source=expr if source is None else source,
                path=self.path(),
                loops=tuple(self.loops),
            )
        )
        return stmt

    def note_call(
        self, call: Any, points: Callable[[Any], tuple[Any, Any, Any]]
    ) -> None:
        """Keep the record of a call the body made, for the runs to be joined.

        ``points`` gives the call's points under a guard, as ``(domain,
        loop_domain, unnarrowed)``: the call is made where its path holds,
        which is known once the runs are joined.
        """
        self.calls.append(call)
        self._run.calls.append(_CallRecord(call, self.path(), points))

    def spelled(self) -> tuple[str, ...]:
        """The names the source gives the enclosing loops, outermost first.

        The ``for`` target of each, where :attr:`inames` may have renamed it
        (a second ``for r`` is ``r_0``). Where two loops have one target, a
        loop inside a loop of the same name, the inames are kept, so that
        an instance's coordinates still tell its loops apart.
        """
        names = tuple(loop.target or loop.iname for loop in self.loops)
        return names if len(set(names)) == len(names) else self.inames

    def unrolled_sum(self, value: Any, binder: str, count: int) -> None:
        """Note that ``value`` is a sum over a ``Fin`` of ``count``, term by term.

        lanky walks ``Fin[3]`` as ``range(3)``, so ``reduce_sum(... for d in
        Fin[3])`` hands :func:`loopty.reduction.reduce_sum` the three terms'
        sum, with ``d`` gone. The statement the value ends up in records
        ``(d, 3)`` (:meth:`unrolled_in`), which the ledger states the
        accesses of the terms over, once (:attr:`loopty.term.Stmt.unrolled`).
        The value itself is kept, so that its identity is not reused.
        """
        self.unrolled[id(value)] = (value, (binder, count))

    def note_let(self, value: Any) -> None:
        """Record ``value`` as explicitly bound by :func:`loopty.let`."""
        self.lets[id(value)] = value

    def unrolled_in(self, value: Any) -> tuple[tuple[str, int], ...]:
        """The ``(binder, count)`` of each unrolled sum ``value`` holds, in order."""
        if not self.unrolled:
            return ()
        found: list[tuple[str, int]] = []
        stack = [value]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            entry = self.unrolled.get(id(node))
            if entry is not None and entry[0] is node:
                found.append(entry[1])
            if isinstance(node, tuple | list):
                stack.extend(reversed(node))
            elif isinstance(node, prim.ExpressionNode):
                stack.extend(reversed(init_args(node)))
        return tuple(dict.fromkeys(found))

    def _escaped(self, assignee: Access, expr: Any, source: Any = None) -> set[str]:
        """Loop variables a statement mentions that no loop around it binds.

        Everything the statement's instances depend on is looked at: the
        assignee's indices, the right-hand side with its reductions (lowered,
        and as the body built it), the guard, and the bounds of the enclosing
        loops, since ``for j in val.dom[r]`` after the loop over ``r`` has
        closed puts ``r`` in the domain alone.
        """
        return _loop_variables(
            (
                assignee,
                expr,
                source,
                self.guard(),
                self.bounds,
                tuple(loop.constraints for loop in self.loops),
            ),
            self._inames,
            bound=self.inames,
            reflections=self.reflections,
        )

    # {{{ joining the runs

    def joined(self) -> tuple[list[Stmt], list[Any]]:
        """The statements and the calls of every run, joined into one term.

        A statement is one place in the source writing one cell
        (:meth:`site`), recorded by every run whose path reaches it. Its
        records are joined two at a time where their paths differ in one
        answer only (:meth:`_join_two`): with the same value, the statement
        does not depend on that answer, as a statement after an ``if``/``else``
        does not, and is one statement under the rest of the path; with
        values that differ, where the condition is one on data that isl does
        not state, it is one statement whose value is a select. Records that
        cannot be joined stay statements of their own, each under its path:
        the ``else`` of ``if a < 2 and b < 1:`` is the two paths ``a < 2 and
        b >= 1`` and ``a >= 2``.

        Each statement is built again from its records' value under its
        joined path (:meth:`_built`), the statements are put in the source's
        order, every run's loops and statements interleaved as each run met
        them (:meth:`_orders`), and named ``S0``, ``S1``, ... in that order.
        A call is joined by its label, which is its place in the source, and
        is made where its joined path holds.
        """
        runs = self._done
        groups: list[_Group] = []
        by_place: dict[Any, list[_Group]] = {}
        for number, run in enumerate(runs):
            for index, record in enumerate(run.records):
                candidates = by_place.setdefault(record.key, [])
                group = next(
                    (
                        known
                        for known in candidates
                        if _same(known.assignee, record.stmt.assignee)
                    ),
                    None,
                )
                if group is None:
                    group = _Group(record.stmt.assignee)
                    candidates.append(group)
                    groups.append(group)
                group.entries.append(
                    _Entry(
                        record.path,
                        record.source,
                        record.stmt.expr,
                        [(number, index)],
                    )
                )
        finals: list[tuple[_Record, _Entry]] = []
        final_of: dict[tuple[int, int], int] = {}
        for group in groups:
            for entry in self._merged(group.entries):
                for key in entry.records:
                    final_of[key] = len(finals)
                number, index = entry.records[0]
                finals.append((runs[number].records[index], entry))
        self._refuse_unjoined_sum_branches(finals)
        self._refuse_closed_choices(finals)
        self._refuse_stale_conditions(final_of, finals)
        self._refuse_held_reads()
        erased = self._erased_evaluations(finals)
        orders, eval_orders = self._orders(final_of, finals, erased)
        self.evaluations = self._evaluation_stmts(erased, eval_orders)
        ranked = sorted(range(len(finals)), key=lambda final: orders[final])
        ids = {final: f"S{rank}" for rank, final in enumerate(ranked)}
        # A temporary's first writer is its generated initialization. Use
        # the same convention as a program so storage transforms recognize it.
        pending = set(self.temporaries)
        for final in ranked:
            name = finals[final][0].stmt.assignee.array
            if name in pending:
                ids[final] = f"{name}.zeros"
                pending.remove(name)
        stmts: list[Stmt] = []
        for final in ranked:
            record, entry = finals[final]
            built = self._built(record, entry.path, entry.source)
            unrolled = tuple(
                dict.fromkeys(
                    item
                    for number, index in entry.records
                    for item in runs[number].records[index].stmt.unrolled
                )
            )
            self._refuse_selects_outside_sums(built)
            stmts.append(
                dataclasses.replace(
                    built, id=ids[final], order=orders[final], unrolled=unrolled
                )
            )
        calls = self._joined_calls(final_of, ids, ranked)
        return stmts, calls

    def _refuse_unjoined_sum_branches(
        self, finals: Sequence[tuple[_Record, _Entry]]
    ) -> None:
        """Refuse a statement left under a condition on a sum's binder.

        A condition asked in a sum's term that mentions its binders chooses
        between two terms of that sum, and the runs that answer it apart are
        joined into one sum whose term is a select (:func:`_select`). A
        statement still under such a condition is one whose two runs differ
        in more than the sum's term: the condition decided which points the
        sum adds, ``if a or b`` in the generator's clause, or how it is
        bounded.
        """
        for record, entry in finals:
            for index, _value, _term in entry.path:
                if self.binders_mentioned(index):
                    raise TraceError(self._unjoined_message(index, record.stmt))

    def _refuse_selects_outside_sums(self, stmt: Stmt) -> None:
        """Refuse a select whose condition mentions a binder of no sum around it."""
        index_of = {
            id(condition): index
            for index, (condition, _where) in enumerate(self.conditions)
        }

        def visit(node: Any, bound: frozenset[str]) -> None:
            if isinstance(node, Reduction):
                visit(node.body, bound | set(node.inames))
                return
            if isinstance(node, Select) and not isinstance(node, Masked):
                loose = (
                    _variable_names(node.condition) & self.binders
                ) - bound - set(stmt.inames)
                if loose:
                    index = index_of.get(id(node.condition))
                    if index is None:
                        index = next(
                            (
                                known
                                for known, (condition, _where) in enumerate(
                                    self.conditions
                                )
                                if _same(condition, node.condition)
                            ),
                            None,
                        )
                    if index is not None and index in self.in_sums:
                        raise TraceError(self._unjoined_message(index, stmt))
            if isinstance(node, prim.ExpressionNode):
                for arg in init_args(node):
                    visit(arg, bound)
            elif isinstance(node, tuple | list):
                for item in node:
                    visit(item, bound)

        visit(stmt.expr, frozenset())

    def _unjoined_message(self, index: int, stmt: Stmt) -> str:
        """Why a branch in a sum's term that the runs could not join is refused."""
        condition, where = self.conditions[index]
        binders, line = self.in_sums[index]
        return (
            f"{_shown_stmt(stmt)} rests on the condition {_shown(condition)!r} at "
            f"{where}, asked inside the sum over {', '.join(binders)} at "
            f"{line}, and the two "
            "ways it goes differ in more than the value of its term: in which "
            "points the sum adds, or how it is bounded. Put a condition on "
            "which points count in the generator's if clause, written with "
            "'&', '|' and '~' rather than 'and', 'or' and 'not': "
            "reduce_sum(t for k in D if (a) | (b)); and choose a value in the "
            f"term with {_choice_hint()}"
        )

    def _refuse_held_reads(self) -> None:
        """Find a write between the source read and its reevaluation in the term."""
        if not any(run.held_uses for run in self._done):
            return
        writers: dict[str, list[tuple[_Run, int, Stmt]]] = {}
        for run in self._done:
            for index, record in enumerate(run.records):
                writers.setdefault(record.stmt.assignee.array, []).append(
                    (run, index, record.stmt)
                )
        for run in self._done:
            for use in run.held_uses:
                cell = use.read.cell
                for other, index, writer in writers.get(cell.aggregate.name, ()):
                    between = other is run and use.read.position <= index < use.position
                    if _overwrites_held(use, writer, between):
                        raise TraceError(
                            f"{render(cell)} was read at {use.read.where} and its "
                            f"value is used at {use.where}. {_shown_stmt(writer)} "
                            "can overwrite that cell before the term reads it "
                            "again. Copy the value into a separate array before "
                            "the write and use that saved cell"
                        )

    def _erased_evaluations(self, finals: Sequence[Any]) -> dict[Any, _Evaluated]:
        """Conditions whose reads disappeared when the branches were joined."""
        retained: set[tuple] = set()
        for record, entry in finals:
            loops = tuple(loop.iname for loop in record.loops)
            path = tuple(answer[:2] for answer in entry.path)
            for position, (index, _answer) in enumerate(path):
                retained.add((index, loops, path[:position]))
            for index in entry.chosen:
                retained.add((index, loops, path))
        erased: dict[Any, _Evaluated] = {}
        for run in self._done:
            for key, event in run.evaluations.items():
                loops = tuple(loop.iname for loop in event.loops)
                path = tuple(answer[:2] for answer in event.path)
                if (event.index, loops, path) not in retained:
                    erased.setdefault(key, event)
        return erased

    def _evaluation_stmts(
        self, events: Mapping[Any, _Evaluated], orders: Mapping[Any, tuple[int, ...]]
    ) -> tuple[Stmt, ...]:
        """Rebuild each discarded test over the path *before* Python asked it."""
        stmts: list[Stmt] = []
        saved = self.loops, self.building, self.finishing
        self.finishing = True
        try:
            for key in sorted(events, key=orders.__getitem__):
                event = events[key]
                condition = self.conditions[event.index][0]
                self.loops = list(event.loops)
                self.building = self.guard_of(event.path)
                stmts.append(Stmt(
                    id=f"G{len(stmts)}",
                    inames=self.inames,
                    domain=self.domain(),
                    assignee=Access("", ()),
                    expr=lower_reductions(condition, self, where=event.where),
                    kind="evaluate",
                    guard=self.building,
                    where=event.where,
                    order=orders[key],
                    loop_domain=(
                        self.loop_domain() if self.building is not None else None
                    ),
                    path=self.path_sets(event.path),
                    unnarrowed=self.unnarrowed(),
                    text=f"if {_shown(condition)}",
                ))
        finally:
            self.loops, self.building, self.finishing = saved
        return tuple(stmts)

    def _merged(self, entries: Sequence[_Entry], select: bool = True) -> list[_Entry]:
        """``entries`` joined two at a time until no two join.

        Records under one path, of runs that parted after the statement, are
        joined before any two that answer a condition apart. In ``if a: ...``,
        ``z[i] += 1.0``, ``if b: ...`` the update is recorded twice under
        ``a`` and twice under ``not a``; joining one of each first would leave
        the fourth record a statement of its own, and the update would run
        twice where ``a`` is false.
        """
        out = list(entries)
        while True:
            found = next(
                (
                    (first, second, both)
                    for alike in (True, False)
                    for first in range(len(out))
                    for second in range(first + 1, len(out))
                    if alike == _alike(out[first], out[second])
                    for both in (self._join_two(out[first], out[second], select),)
                    if both is not None
                ),
                None,
            )
            if found is None:
                return out
            first, second, both = found
            out[first] = both
            del out[second]

    def _join_two(self, one: _Entry, other: _Entry, select: bool) -> _Entry | None:
        """The one statement two records of a place are, or ``None``.

        Their paths have to ask the same conditions. Where they answer them
        alike, they are records of one statement by two runs that parted
        after it; where they answer one of them apart, the statement before
        the branch joins again after it, or, of values that differ under a
        condition on data, is a select between them (:func:`_select`).
        """
        mine = {index: value for index, value, _term in one.path}
        theirs = {index: value for index, value, _term in other.path}
        if mine.keys() != theirs.keys():
            return None
        apart = [index for index in mine if mine[index] != theirs[index]]
        records = [*one.records, *other.records]
        chosen = one.chosen | other.chosen
        if not apart:
            if _same(one.lowered, other.lowered):
                return _Entry(one.path, one.source, one.lowered, records, chosen)
            return None
        if len(apart) > 1:
            return None
        (index,) = apart
        path = tuple(answer for answer in one.path if answer[0] != index)
        if _same(one.lowered, other.lowered):
            return _Entry(path, one.source, one.lowered, records, chosen)
        if not select or not self._chooses(index):
            return None
        then, otherwise = (one, other) if mine[index] else (other, one)
        condition = self.conditions[index][0]
        inside = self.binders_mentioned(index)
        within = frozenset(self.in_sums.get(index, ((), ""))[0])
        source = _select(
            condition,
            then.source,
            then.lowered,
            otherwise.source,
            otherwise.lowered,
            inside,
            within,
        )
        lowered = _select(
            condition,
            then.lowered,
            then.lowered,
            otherwise.lowered,
            otherwise.lowered,
            inside,
            within,
        )
        return _Entry(path, source, lowered, records, chosen | {index})

    def binders_mentioned(self, index: int) -> frozenset[str]:
        """The binders of the sums condition ``index`` was asked in that it mentions."""
        binders, _line = self.in_sums.get(index, ((), ""))
        if not binders:
            return frozenset()
        return frozenset(binders) & _variable_names(self.conditions[index][0])

    def _chooses(self, index: int) -> bool:
        """Whether condition ``index`` can choose a value: isl states neither answer.

        A condition isl states narrows a statement's domain, which a select
        cannot: ``x[i - 1] if i > 0 else 0.0`` is two statements, one over
        ``i > 0``, where the read is in bounds.
        """
        return not constraints_of(self.literal(index, True), self) and not (
            constraints_of(self.literal(index, False), self)
        )

    def _built(
        self, record: _Record, path: Sequence[tuple[int, bool, Any]], source: Any
    ) -> Stmt:
        """``record``'s statement with the value ``source``, under ``path``.

        Built as :meth:`record` builds one, in the loops around ``record``,
        with ``path`` as its guard: its reductions' domains, its own domain,
        whether it is an update and of what class, and where each condition
        of its path is asked (:meth:`path_sets`).
        """
        saved = self.loops, self.building, self.finishing
        self.loops = list(record.loops)
        self.building = self.guard_of(path)
        self.finishing = True
        try:
            stmt = record.stmt
            captured_lets: list[Any] = []
            seen_lets: set[int] = set()
            expr = lower_reductions(
                source,
                self,
                where=stmt.where,
                captured_lets=captured_lets,
                seen_lets=seen_lets,
            )
            assignee = stmt.assignee
            kind = "accumulate" if _reads_assignee(expr, assignee) else "assign"
            guard = self.building
            exactness = (
                update_exactness(expr, assignee, guard, self)
                if kind == "accumulate"
                else None
            )
            return dataclasses.replace(
                stmt,
                expr=expr,
                kind=kind,
                guard=guard,
                domain=self.domain(),
                loop_domain=self.loop_domain() if guard is not None else None,
                unnarrowed=self.unnarrowed(),
                exactness=exactness,
                path=self.path_sets(path),
                lets=tuple(captured_lets),
            )
        finally:
            self.loops, self.building, self.finishing = saved

    def _refuse_closed_choices(self, finals: Sequence[tuple[_Record, _Entry]]) -> None:
        """Refuse a statement that a branch inside a closed loop decides.

        An answer given inside a loop is off the path once the loop closes
        (:meth:`path`), since what follows the loop runs whichever way the
        branch went. So every run whose answers agree with a statement's
        joined path records it, with its value, unless what it writes, or
        whether, rests on such an answer: ``a = 1 if i == 0 else 2`` in a
        loop over ``i``, and ``y[0] = a`` after it. Natively that is what the
        loop's last iteration chose, which a generic point of the loop
        cannot tell.
        """
        runs = self._done
        for record, entry in finals:
            path = {index: value for index, value, _term in entry.path}
            recorded = {number for number, _index in entry.records}
            for number, run in enumerate(runs):
                if number in recorded:
                    continue
                answers = run.answers
                if any(answers.get(index) != value for index, value in path.items()):
                    continue
                other = runs[entry.records[0][0]].answers
                apart = [
                    index
                    for index in sorted({*other, *answers})
                    if other.get(index) != answers.get(index)
                ]
                if not apart:
                    continue
                condition, where = self.conditions[apart[0]]
                raise TraceError(
                    _closed_choice_message(record.stmt, condition, where)
                )

    def _refuse_stale_conditions(
        self,
        final_of: Mapping[tuple[int, int], int],
        finals: Sequence[tuple[_Record, _Entry]],
    ) -> None:
        """Refuse a condition on an array that a write under it changes.

        Python asks a condition once, at its ``if``. The term keeps it as the
        guard of every statement under it, and as the choice of a select,
        which the interpreter and the compiled kernel evaluate as each
        statement runs. The two agree unless a statement between the ``if``
        and one under it writes an array the condition reads: ``if x[i] >
        0: x[i] = -1.0`` and then ``else: x[i] = 1.0``, where the ``else``
        asks again after the write and runs too. Such a write, after the
        ``if`` in its block and before the statement, or in a loop opened
        after the ``if`` that holds both (whose next pass runs the statement
        after the write), is refused, by the array it writes.
        """
        reads = {
            index: _arrays_read(condition)
            for index, (condition, _where) in enumerate(self.conditions)
        }
        if not any(reads.values()):
            return
        sequences: dict[Any, list[list[Any]]] = {}
        for number, run in enumerate(self._done):
            for parent, children in run.children.items():
                seen: list[Any] = []
                for kind, ident in children:
                    child = (
                        ("stmt", final_of[(number, ident)])
                        if kind == "stmt"
                        else (kind, ident)
                    )
                    if child not in seen:
                        seen.append(child)
                sequences.setdefault(parent, []).append(seen)
        position: dict[tuple[Any, Any], int] = {}
        for parent, runs in sequences.items():
            for place, child in enumerate(_interleaved(runs)):
                position[(parent, child)] = place

        def chain(parent: Any, child: Any) -> tuple[int, ...]:
            out = [position[(parent, child)]]
            while parent is not None:
                above = self._loop_parents[parent]
                out.append(position[(above, ("loop", parent))])
                parent = above
            return tuple(reversed(out))

        asks: dict[int, list[tuple[int, ...]]] = {}
        for parent, child in position:
            if child[0] == "cond":
                asks.setdefault(child[1], []).append(chain(parent, child))
        placed = []
        for final, (record, entry) in enumerate(finals):
            parent = record.loops[-1].key if record.loops else None
            placed.append((chain(parent, ("stmt", final)), record, entry))
        for at, record, entry in placed:
            used = {index for index, _value, _term in entry.path} | entry.chosen
            for index in sorted(used):
                if not reads[index]:
                    continue
                before = [
                    ask
                    for ask in asks.get(index, ())
                    if ask[:-1] == at[: len(ask) - 1] and ask < at
                ]
                if not before:
                    continue
                ask = max(before)
                depth = len(ask) - 1
                for written, writer, _entry in placed:
                    if writer.stmt.assignee.array not in reads[index]:
                        continue
                    if written[:depth] != ask[:depth] or written < ask:
                        continue
                    shared = (
                        written[depth] == at[depth]
                        and len(written) > depth + 1
                        and len(at) > depth + 1
                    )
                    if written < at or shared:
                        condition, where = self.conditions[index]
                        raise TraceError(
                            _stale_condition_message(
                                condition,
                                where,
                                writer.stmt,
                                record.stmt,
                                looped=shared and not written < at,
                            )
                        )

    def _orders(
        self, final_of: Mapping[tuple[int, int], int], finals: Sequence[Any],
        evaluations: Mapping[Any, _Evaluated],
    ) -> tuple[dict[int, tuple[int, ...]], dict[Any, tuple[int, ...]]]:
        """The position of each joined statement in the loop tree of the source.

        Each run met its loops and statements in source order, and each loop
        or statement is one of the source's whichever run met it: the
        children of a loop, as every run met them, are interleaved into one
        order (:func:`_interleaved`), the then-branch's before the else's.
        """
        sequences: dict[Any, list[list[Any]]] = {}
        for number, run in enumerate(self._done):
            for parent, children in run.children.items():
                seen: list[Any] = []
                for kind, ident in children:
                    if kind == "cond" or (
                        kind == "evaluation" and ident not in evaluations
                    ):
                        continue
                    joined = final_of[(number, ident)] if kind == "stmt" else ident
                    child = (kind, joined)
                    if child not in seen:
                        seen.append(child)
                sequences.setdefault(parent, []).append(seen)
        position: dict[tuple[Any, Any], int] = {}
        for parent, runs in sequences.items():
            for place, child in enumerate(_interleaved(runs)):
                position[(parent, child)] = place

        def ordered(loops, child) -> tuple[int, ...]:
            parent = loops[-1].key if loops else None
            chain = [position[(parent, child)]]
            while parent is not None:
                above = self._loop_parents[parent]
                chain.append(position[(above, ("loop", parent))])
                parent = above
            return tuple(reversed(chain))

        return (
            {i: ordered(record.loops, ("stmt", i))
             for i, (record, _) in enumerate(finals)},
            {key: ordered(event.loops, ("evaluation", key))
             for key, event in evaluations.items()},
        )

    def _joined_calls(
        self, final_of: Mapping[tuple[int, int], int], ids: Mapping[int, str],
        ranked: Sequence[int],
    ) -> list[Any]:
        """Every run's calls, one per label, made where its joined path holds.

        A call made on paths that do not join into one, the ``else`` of ``if
        a and b:``, is made on their union. Each path's source constraints
        form one disjunct of the independent description for Lean. The points
        of each path are kept besides
        (:attr:`loopty.term.Call.paths`), where isl states them, so that what
        is checked before the run is checked where the call is made
        (:func:`loopty.refusal.refuse_where_native_does`); where it does not,
        the conjuncts it cannot state are the call's ``unnarrowed``.

        A call is one record, whose facts are about the arguments it was
        passed, so every path that makes it has to pass the same ones. One
        that a branch passes two values, ``j = i if flag[i] else i + 1``
        before ``small(j)``, is refused with the fix, a call on each branch.
        """
        rank = {final: place for place, final in enumerate(ranked)}
        labels: dict[str, list[tuple[int, _CallRecord]]] = {}
        for number, run in enumerate(self._done):
            for record in run.calls:
                labels.setdefault(record.call.label, []).append((number, record))
        out: list[Any] = []
        for records in labels.values():
            first = records[0][1]
            entries = self._merged(
                [
                    _Entry(record.path, None, _passed(record.call), [(number, place)])
                    for place, (number, record) in enumerate(records)
                ],
                select=False,
            )
            for entry in entries[1:]:
                if not _same(entry.lowered, entries[0].lowered):
                    raise TraceError(
                        self._calls_apart_message(
                            records[entries[0].records[0][1]],
                            records[entry.records[0][1]],
                        )
                    )
            pieces: tuple[Any, ...] = ()
            if len(entries) == 1:
                path = entries[0].path
            else:
                shared = set.intersection(
                    *(
                        {(index, value) for index, value, _term in entry.path}
                        for entry in entries
                    )
                )
                path = tuple(
                    answer for answer in entries[0].path if answer[:2] in shared
                )
                pieces = tuple(
                    first.points(self.guard_of(entry.path)) for entry in entries
                )
            domain, loop_domain, unnarrowed = first.points(self.guard_of(path))
            unstated = tuple(
                dict.fromkeys(
                    (*unnarrowed, *(part for piece in pieces for part in piece[2]))
                )
            )
            paths = tuple(piece[0] for piece in pieces) if not unstated else ()
            if paths:
                # All pieces came from first.points with the same names, bounds
                # and reflections. Their guards differ. Keep exactly that source
                # disjunction when isl simplifies the union for its decision.
                domain = paths[0]
                for points in paths[1:]:
                    domain = domain.union(points)
                descriptions = [description_of(points) for points in paths]
                if all(part is not None for part in descriptions):
                    domain = describe(
                        domain,
                        dataclasses.replace(
                            descriptions[0],
                            disjuncts=tuple(
                                d for part in descriptions for d in part.disjuncts
                            ),
                        ),
                    )
                loop_domain = pieces[0][1]
            finals = {
                final_of[(number, int(stmt_id[1:]))]
                for number, record in records
                for stmt_id in record.call.statements
            }
            out.append(
                dataclasses.replace(
                    first.call,
                    domain=domain,
                    loop_domain=loop_domain,
                    unnarrowed=unstated,
                    paths=paths,
                    statements=tuple(
                        ids[final] for final in sorted(finals, key=rank.get)
                    ),
                )
            )
        return out

    def _calls_apart_message(
        self, one: tuple[int, _CallRecord], other: tuple[int, _CallRecord]
    ) -> str:
        """Why a call two paths pass different arguments is refused."""
        (number, mine), (theirs_number, theirs) = one, other
        call = mine.call
        param, this, that = next(
            (
                (a.param, a.spelled, b.spelled)
                for a, b in zip(call.arguments, theirs.call.arguments, strict=False)
                if not _same(_passed_one(a), _passed_one(b))
            ),
            ("", "", ""),
        )
        mine_answers = self._done[number].answers
        their_answers = self._done[theirs_number].answers
        apart = [
            index
            for index in sorted({*mine_answers, *their_answers})
            if mine_answers.get(index) != their_answers.get(index)
        ]
        branch = ""
        if apart:
            condition, where = self.conditions[apart[0]]
            branch = f", by the branch on {_shown(condition)!r} at {where}"
        one_call, other_call = (
            f"{call.callee}({', '.join(a.spelled for a in made.arguments)})"
            for made in (call, theirs.call)
        )
        return (
            f"the call of {call.callee} at {call.where} is passed {this} for its "
            f"{param} on one path and {that} on another{branch}. A call's facts, "
            "and what is checked before it runs, are about the one value each "
            "argument has, so each path has to make a call of its own: call "
            f"{call.callee} on each branch, '{one_call}' on one and "
            f"'{other_call}' on the other"
        )

    # }}}


def _passed_one(argument: Any) -> tuple[Any, ...]:
    """What one argument of a call passes, as two records of the call compare it."""
    index = argument.index
    return (
        argument.param,
        argument.kind,
        argument.spelled,
        argument.array,
        argument.prefix,
        None if argument.kind == "function" else argument.value,
        argument.written,
        None if index is None else (index.array, index.prefix),
    )


def _passed(call: Any) -> tuple[Any, ...]:
    """What a call passes, every argument, as two records of the call compare it."""
    return tuple(_passed_one(argument) for argument in call.arguments)


@dataclass
class _Record:
    """One statement one run recorded, before the runs are joined.

    ``key`` is its place in the source (:meth:`Tracer.site`), ``stmt`` the
    statement as the run recorded it, with no guard and the run's own id,
    ``source`` its value as the body built it, ``path`` the answers it is
    under and ``loops`` the loops around it, which it is built in again
    under its joined path (:meth:`Tracer._built`).
    """

    key: Any
    stmt: Stmt
    source: Any
    path: tuple[tuple[int, bool, Any], ...]
    loops: tuple[_Loop, ...]


@dataclass
class _CallRecord:
    """One call one run made: the call, its path, and its points under a guard."""

    call: Any
    path: tuple[tuple[int, bool, Any], ...]
    points: Callable[[Any], tuple[Any, Any, Any]]


@dataclass
class _HeldRead:
    cell: Subscript
    where: str
    position: int
    inames: tuple[str, ...]


@dataclass
class _ReadUse:
    read: _HeldRead
    where: str
    position: int
    inames: tuple[str, ...]
    domain: isl.Set


def _overwrites_held(use: _ReadUse, writer: Stmt, between: bool) -> bool:
    """Whether some writer can reach the held cell during this capture's lifetime."""
    shared = 0
    for left, right in zip(use.inames, writer.inames, strict=False):
        if left != right:
            break
        shared += 1
    if not between and shared <= len(use.read.inames):
        return False
    cell = use.read.cell
    reads = access_relation(use.inames, use.domain, _index_tuple(cell.index))
    writes = access_relation(writer.inames, writer.domain, writer.assignee.indices)
    pairs = reads.apply_range(writes.reverse())
    for axis in range(shared):
        if axis >= len(use.read.inames):
            # Earlier iterations may take another branch or write after the use.
            earlier = pairs.order_gt(isl.dim_type.in_, axis, isl.dim_type.out, axis)
            if not earlier.is_empty():
                return True
        pairs = pairs.equate(isl.dim_type.in_, axis, isl.dim_type.out, axis)
    return between and not pairs.is_empty()


@dataclass
class _Evaluated:
    index: int
    path: tuple[tuple[int, bool, Any], ...]
    loops: tuple[_Loop, ...]
    where: str


@dataclass
class _Run:
    """What one run of the body recorded.

    ``children`` lists, for each loop by its key (``None`` for the body),
    what the run met inside it in order: ``("loop", key)``, ``("stmt",
    index)``, an index into ``records``, and ``("cond", index)``, where a
    condition that reads an array went on the path, by the condition's index.
    """

    records: list[_Record] = dataclasses.field(default_factory=list)
    held_uses: list[_ReadUse] = dataclasses.field(default_factory=list)
    evaluations: dict[Any, _Evaluated] = dataclasses.field(default_factory=dict)
    calls: list[_CallRecord] = dataclasses.field(default_factory=list)
    children: dict[Any, list[tuple[str, Any]]] = dataclasses.field(default_factory=dict)
    binders: list[Binder] = dataclasses.field(default_factory=list)
    #: Every answer the run gave, by the condition's index.
    answers: dict[int, bool] = dataclasses.field(default_factory=dict)
    #: The generators lanky drove for sums in which the run asked a
    #: condition, kept so that each is told from the next by identity.
    sums: list[Any] = dataclasses.field(default_factory=list)


@dataclass
class _Entry:
    """Records of one place that are one statement: its path and its value.

    ``source`` is the value as the body built it and ``lowered`` as it was
    recorded, with no guard on its sums, which is what two are compared by.
    ``records`` are ``(run, index)`` pairs, the first the earliest, and
    ``chosen`` the conditions its value selects by (:func:`_select`), by
    index.
    """

    path: tuple[tuple[int, bool, Any], ...]
    source: Any
    lowered: Any
    records: list[tuple[int, int]]
    chosen: frozenset[int] = frozenset()


@dataclass
class _Group:
    """The records of one place in the source that write one cell."""

    assignee: Access
    entries: list[_Entry] = dataclasses.field(default_factory=list)


class _EmptyPath(BaseException):
    """A run's path is empty: no point of its loops takes it.

    Raised from :meth:`Tracer.decide`, through the body, to :func:`trace`,
    which drops the run. A ``BaseException``, so that a body's own ``except
    Exception`` does not take it for one of its errors.
    """


#: How many runs a trace may take, one per path through the body's branches.
#: ``k`` conditions in sequence make ``2^k`` paths, and each path is one more
#: run of the body; past this the body is refused, with what to write instead.
MAX_RUNS = 256

#: How many truth values one run may ask for. A loop that does not end, a
#: ``while True`` around a branch on a traced condition, asks without end.
MAX_ASKS = 10_000


class Select(prim.If):
    """A value two paths choose between: ``a if c else b``, as the term says it.

    Made where two runs recorded one statement with values that differ under
    a condition on data (:meth:`Tracer._join_two`). It is pymbolic's ``If``,
    which the interpreter evaluates one branch of and C computes with
    ``?:``, and it prints as Python writes it.
    """

    def __str__(self) -> str:
        return (
            f"({_shown(self.then)} if {_shown(self.condition)} else "
            f"{_shown(self.else_)})"
        )


class Masked(Select):
    """A sum's term where a part of its generator's ``if`` clause holds, else zero.

    ``reduce_sum(u[e, n] * w[n] for n in u.dom[e] if active[e, n])``: isl
    states an affine comparison of integers and nothing else, so the part of
    the clause that reads an array, compares with ``!=`` or with a ``Real``
    scalar cannot narrow the sum's domain. It stays in the term instead, as
    ``(t if c else 0)`` with ``0`` of the term's type, and the domain keeps the
    part isl states (:func:`lower_reductions`). C computes it with ``?:``,
    which evaluates ``t`` only where ``c`` holds, and the interpreter adds the
    term only at the points where ``c`` holds, as the native run does; at a
    point where it does not, a read in ``t`` is never made, so an index that
    is valid only under the condition, ``x[nbr[e, n]] ... if nbr[e, n] >= 0``,
    is never read past its array.

    It adds the same value as skipping the point, bit for bit, wherever the
    sum is accumulated in order from zero, as the native run and an
    unreassociated compiled loop are: ``s + 0`` is ``s`` for every ``s`` but
    ``-0.0``, and an accumulator that starts at ``+0.0`` is never ``-0.0``
    (``+0.0 + -0.0`` is ``+0.0``). Integers add a zero exactly. A sum a
    schedule reassociates (``reassoc``) adds the same terms in another order,
    where only the sign of a zero result can differ, which that class allows.
    """


class Chosen(SymbolicMixin, Select):
    """A select a body wrote, :func:`loopty.math.where`, as a term like any other.

    The tracer's own selects are made where runs are joined, once the body has
    run; a body's ``where`` is a value the body goes on computing with, so it
    keeps lanky's arithmetic and comparisons: ``abs(where(c, a, b)) < 1e-14``
    is a proposition, as ``abs(x[i]) < 1e-14`` is.
    """


#: The arithmetic a select goes inside of, so that it chooses between the
#: smallest parts that differ: ``vn * (a if c else b)``. Not a read, whose
#: indices isl has to read, and not a sum, whose domain is its own.
_SELECT_INSIDE = (
    prim.Sum,
    prim.Product,
    prim.Quotient,
    prim.FloorDiv,
    prim.Remainder,
    prim.Power,
    prim.Call,
)


def _select(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str] = frozenset(),
    within: frozenset[str] = frozenset(),
) -> Any:
    """``then if condition else other``, chosen where the two differ.

    ``then`` and ``other`` are values as the body built them, and
    ``then_lowered`` and ``other_lowered`` the same as they were recorded,
    which are what is compared: the parts both have alike are kept, and a
    select is put where they differ.

    ``within`` names the binders of the sums ``condition`` was asked in, and
    ``inside`` those of them it mentions and no sum around this value binds:
    a condition on a sum's term, ``1.0 if abs(x - nodes[j]) < tol else
    0.0``. A select on it goes inside the sum, ``Sum(j, (t1 if c else t2))``,
    and inside each sum it was asked in until it is inside all the binders
    it mentions, where two runs' sums are alike but for their terms
    (:func:`_inside_sums`); a condition that mentions no binder of a sum may
    choose between two sums, as it does outside one.
    """
    if _same(then_lowered, other_lowered):
        return then
    summed = _inside_sums(
        condition, then, then_lowered, other, other_lowered, inside, within
    )
    if summed is not None:
        return summed
    if (
        type(then) is type(other)
        and isinstance(then, _SELECT_INSIDE)
        and not isinstance(then, Sum)
        and type(then_lowered) is type(then)
        and type(other_lowered) is type(other)
    ):
        parts = [
            init_args(then),
            init_args(then_lowered),
            init_args(other),
            init_args(other_lowered),
        ]
        if len({len(part) for part in parts}) == 1:
            chosen = [
                _select_part(condition, *items, inside=inside, within=within)
                for items in zip(*parts, strict=True)
            ]
            if all(part is not _NO_SELECT for part in chosen):
                return type(then)(*chosen)
    return Select(condition, then, other)


def _inside_sums(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str],
    within: frozenset[str],
) -> Any:
    """The select of two sums put inside them, or ``None`` where it cannot go.

    Two sums are alike where they bind the same binders, by name, over the
    same domain, under the same ``if`` clause: the runs name a sum's binder
    by its place in the source (:meth:`Tracer.bind`), so a binder lanky
    would name from a global counter is named alike too. The select goes
    inside a sum ``condition`` was asked in (``within``) while it mentions a
    binder no sum around it binds yet (``inside``), which it cannot be
    outside of: ``b[k] > 0`` asked in a sum over ``k`` nested in one over
    ``j`` goes inside both. ``then`` is a lanky ``Sum`` as the body
    built it beside its :class:`~loopty.term.Reduction` as recorded, or a
    reduction twice (the recorded value joined on its own); a reduction's
    term masked by its clause (:class:`Masked`) is compared without the
    mask, which the two share.
    """
    if not inside:
        return None
    if isinstance(then, Sum) and isinstance(other, Sum):
        names = [var.name for var, _domain in then.binders]
        if (
            names != [var.name for var, _domain in other.binders]
            or not within.issuperset(names)
            or not _same(then.guard, other.guard)
            or not _alike_reductions(then_lowered, other_lowered)
        ):
            return None
        body = _select(
            condition,
            then.body,
            _unmasked(then_lowered.body),
            other.body,
            _unmasked(other_lowered.body),
            inside.difference(names),
            within,
        )
        return type(then)(then.binders, body, then.guard)
    if (
        isinstance(then, Reduction)
        and then is then_lowered
        and other is other_lowered
        and _alike_reductions(then, other)
        and within.issuperset(then.inames)
    ):
        rest = inside.difference(then.inames)
        mine, theirs = then.body, other.body
        if isinstance(mine, Masked) and isinstance(theirs, Masked):
            chosen = _select(
                condition, mine.then, mine.then, theirs.then, theirs.then, rest, within
            )
            body = Masked(mine.condition, chosen, mine.else_)
        else:
            body = _select(condition, mine, mine, theirs, theirs, rest, within)
        return dataclasses.replace(
            then, body=body, exactness=join_exactness(then.exactness, other.exactness)
        )
    return None


def _alike_reductions(one: Any, other: Any) -> bool:
    """Whether two recorded sums are one sum but for their terms."""
    return (
        isinstance(one, Reduction)
        and isinstance(other, Reduction)
        and one.op == other.op
        and one.inames == other.inames
        and one.unnarrowed == other.unnarrowed
        and _same(one.domain, other.domain)
        and _same(one.loop_domain, other.loop_domain)
        and isinstance(one.body, Masked) == isinstance(other.body, Masked)
        and (
            not isinstance(one.body, Masked)
            or _same(one.body.condition, other.body.condition)
        )
    )


def _unmasked(body: Any) -> Any:
    """A recorded sum's term without the mask its clause put on it."""
    return body.then if isinstance(body, Masked) else body


def _variable_names(expr: Any) -> frozenset[str]:
    """The names of the variables ``expr`` mentions, its arrays' included."""
    return frozenset(
        node.name for node in _nodes(expr) if isinstance(node, prim.Variable)
    )


#: A part of a node no select can stand for: an operator, a name.
_NO_SELECT = object()


def _select_part(
    condition: Any,
    then: Any,
    then_lowered: Any,
    other: Any,
    other_lowered: Any,
    inside: frozenset[str] = frozenset(),
    within: frozenset[str] = frozenset(),
) -> Any:
    """One argument of a node, chosen as :func:`_select` chooses a value."""
    if _same(then_lowered, other_lowered):
        return then
    if isinstance(then, tuple) and isinstance(other, tuple):
        if not (len(then) == len(other) == len(then_lowered) == len(other_lowered)):
            return _NO_SELECT
        chosen = [
            _select_part(condition, *items, inside=inside, within=within)
            for items in zip(then, then_lowered, other, other_lowered, strict=True)
        ]
        if any(part is _NO_SELECT for part in chosen):
            return _NO_SELECT
        return tuple(chosen)
    if isinstance(then, tuple | str) or isinstance(other, tuple | str):
        return _NO_SELECT
    return _select(condition, then, then_lowered, other, other_lowered, inside, within)


def _same(one: Any, other: Any) -> bool:
    """Whether two values the trace computed are the same, as syntax.

    Terms compare as trees (``==`` of a term builds a proposition), sums by
    their parts and their domains, isl sets by their points, and anything
    else by its type and ``==``: ``1`` and ``1.0`` are two values, which
    compile to two types.
    """
    if one is other:
        return True
    if isinstance(one, Reduction) or isinstance(other, Reduction):
        return (
            type(one) is type(other)
            and one.op == other.op
            and one.inames == other.inames
            and one.exactness == other.exactness
            and _same(one.domain, other.domain)
            and _same(one.loop_domain, other.loop_domain)
            and _same(one.body, other.body)
        )
    if isinstance(one, prim.ExpressionNode) or isinstance(other, prim.ExpressionNode):
        return type(one) is type(other) and _same(init_args(one), init_args(other))
    if isinstance(one, tuple | list) or isinstance(other, tuple | list):
        return (
            type(one) is type(other)
            and len(one) == len(other)
            and all(_same(a, b) for a, b in zip(one, other, strict=True))
        )
    if dataclasses.is_dataclass(one) and not isinstance(one, type):
        # An Access, say: its generated == would compare the indices with
        # lanky's ==, which builds a proposition.
        return type(one) is type(other) and all(
            _same(getattr(one, field.name), getattr(other, field.name))
            for field in dataclasses.fields(one)
        )
    sets = isl.Set | isl.BasicSet
    if isinstance(one, sets) or isinstance(other, sets):
        return (
            type(one) is type(other)
            and one.get_space() == other.get_space()
            and bool(one.is_equal(other))
        )
    if type(one) is not type(other):
        return False
    try:
        return bool(one == other)
    except Exception:  # noqa: BLE001 - what cannot be compared is not the same
        return False


def _interleaved(runs: Sequence[Sequence[Any]]) -> list[Any]:
    """One order of the children of a loop, from each run's order of them.

    Every run's order is kept where the runs agree: what one run met and the
    order so far has not is put just before the next child the order has,
    so the then-branch's statements, which the first run meets, come before
    the else-branch's, and a statement after the branch comes after both.
    """
    order: list[Any] = []
    for run in runs:
        pending: list[Any] = []
        for child in run:
            if child in order:
                place = order.index(child)
                order[place:place] = pending
                pending = []
            else:
                pending.append(child)
        order.extend(pending)
    return order


_COMPLEMENT = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def _integral(condition: Any, tracer: Tracer) -> bool:
    """Whether a comparison is of integers isl states: of its sides with ``<``."""
    probe = prim.Comparison(condition.left, "<", condition.right)
    return all(text for _part, text, _why in _conjuncts(probe, tracer, ()))


def _negation(condition: Any, tracer: Tracer) -> Any:
    """``not condition``, as a guard says it.

    The complement of an affine comparison of integers, which isl states and
    which means the same; ``not (...)`` of anything else, which is what
    Python tested (``not (x[i] > 0)`` holds where ``x[i]`` is NaN, and ``x[i]
    <= 0`` does not). ``not`` of a negation is what it negates.
    """
    from lanky.terms import Comparison, LogicalNot

    if isinstance(condition, prim.LogicalNot):
        return condition.child
    if isinstance(condition, prim.Comparison):
        if _integral(condition, tracer):
            return Comparison(
                condition.left, _COMPLEMENT[condition.operator], condition.right
            )
    return LogicalNot(condition)


def _while_message(condition: Any, where: str) -> str:
    """Why a ``while`` on a traced condition is refused."""
    at = f" at {where}" if where else ""
    return (
        f"the while loop{at} runs while {_shown(condition)}, a condition the "
        "trace computes: tracing runs the body once per branch, and a loop on "
        "such a condition has a branch at every pass, so its paths have no "
        "bound, and the compiled kernel has no loop of a size isl can state. "
        "Loop over a domain instead, 'for i in x.dom:', and put the condition "
        "on what the loop does: 'if condition:'"
    )


def _unending_message(condition: Any, where: str) -> str:
    """Why a run that asks without end is refused."""
    at = f" at {where}" if where else ""
    return (
        f"the body asked for the truth of traced conditions more than {MAX_ASKS} "
        f"times in one run, the last {_shown(condition)}{at}: a loop that "
        "leaves only on such a condition, 'while True:' around 'if condition: "
        "break', has no bound the trace can see. Loop over a domain instead, "
        "'for i in x.dom:', with the condition on what the loop does"
    )


def _paths_message(name: str, tracer: Tracer) -> str:
    """Why a body with more paths than :data:`MAX_RUNS` is refused.

    A condition asked in a sum's term branches the body as one asked in a
    loop does, and the message says which sums those were.
    """
    asked = []
    for index, (condition, _where) in enumerate(tracer.conditions[:6]):
        summed = tracer.in_sums.get(index)
        if summed:
            binders, line = summed
            asked.append(
                f"{_shown(condition)} (inside the sum over "
                f"{', '.join(binders)} at {line})"
            )
        else:
            asked.append(_shown(condition))
    more = len(tracer.conditions) - len(asked)
    listed = ", ".join(asked) + (f" and {more} more" if more > 0 else "")
    sums = list(
        dict.fromkeys(
            f"the sum over {', '.join(binders)} at {line}"
            for binders, line in tracer.in_sums.values()
        )
    )
    summed = ""
    if sums:
        count = len(tracer.in_sums)
        summed = (
            f" {count} of them {'is' if count == 1 else 'are'} asked inside a "
            f"sum ({'; '.join(sums)}), where each one doubles the paths as "
            f"well; choose a value there with {_choice_hint()}."
        )
    return (
        f"{name} has more than {MAX_RUNS} paths through its branches, on the "
        f"conditions {listed}: tracing runs the body once per path, and every "
        "condition asked in sequence doubles the paths after it (k of them "
        f"make 2^k).{summed} Ask fewer: join conditions that go together into "
        "one ('if (a < 2) & (b < 1):' is one, where 'a < 2 and b < 1' is two), "
        "choose a value with a conditional expression rather than a block, or "
        "split the body into kernels"
    )


def _choice_hint() -> str:
    """How a body chooses a value without a branch: :func:`loopty.math.where`."""
    return (
        "where(c, a, b) from loopty.math (from loopty.math import where), which "
        "chooses without branching"
    )


def _branch_in_sum_message(exc: BaseException) -> str:
    """Why a truth value a sum's generator asked for, other than its clause, is refused.

    lanky answers the generator's ``if`` clause, and says why it refuses
    anything else; where it cannot tell the trace which question is the
    clause (:func:`_if_clause_question`), the trace cannot follow the term
    both ways.
    """
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    if _if_clause_question() is None:
        branch = "A sum's term does not branch on a value yet"
    else:
        branch = "A sum's generator asks for it where the trace cannot follow it"
    return (
        f"{exc}\n{branch}{at}. Write the choice as {_choice_hint()}, or put a "
        "condition on which points count in the generator's if clause: "
        "reduce_sum(t for k in D if c)."
    )


def _branch_message(name: str, exc: BaseException, path: str) -> str:
    """Why a branch of the body that raises is refused."""
    where = _body_location(exc)
    at = f" at {where}" if where else ""
    return (
        f"{name} raises {type(exc).__name__}: {exc}{at}, on the branch where "
        f"{path}. Natively that is an error at every point that takes the "
        "branch, and a compiled kernel cannot raise: check the inputs before "
        "the kernel is called, or make the branch compute a value"
    )


def _alike(one: _Entry, other: _Entry) -> bool:
    """Whether two records of a place are under one path: the same answers."""
    return {index: value for index, value, _term in one.path} == {
        index: value for index, value, _term in other.path
    }


def _shown_stmt(stmt: Stmt) -> str:
    """A statement as a message names it: its text and its line."""
    text = stmt.text or f"the write to {stmt.assignee.array}"
    return f"{text} ({stmt.where})" if stmt.where else text


def _closed_choice_message(stmt: Stmt, condition: Any, where: str) -> str:
    """Why a statement that a branch inside a closed loop decides is refused."""
    at = f" at {where}" if where else ""
    return (
        f"{_shown_stmt(stmt)} rests on which way the branch on "
        f"{_shown(condition)!r}{at} went, inside a loop that has closed before "
        "it: natively it is what the loop's last iteration chose, and tracing "
        "runs the loop's body once, at a generic point, so it cannot tell "
        "which. Write what the branch chooses into an array inside the loop, "
        "and read that cell after it, or make the choice after the loop"
    )


def _stale_condition_message(
    condition: Any, where: str, writer: Stmt, reader: Stmt, looped: bool
) -> str:
    """Why a branch that writes an array its condition reads is refused.

    ``looped`` says that the write comes after the statement in a loop
    opened after the ``if``, whose next pass runs the statement after it.
    """
    at = f" at {where}" if where else ""
    array = writer.assignee.array
    if writer is reader:
        written = f"writes {array} itself, in a loop opened after the if"
    elif looped:
        written = (
            f"{_shown_stmt(writer)} writes {array} in a loop opened after the "
            "if, whose next pass runs it after the write"
        )
    else:
        written = f"{_shown_stmt(writer)} writes {array} after the if and before it"
    return (
        f"{_shown_stmt(reader)} is under the condition {_shown(condition)!r}"
        f"{at}, which reads {array}, and {written}. Python tests the condition "
        "once, at the if, and the compiled kernel tests it again at each "
        "statement under it, so after that write the two can take different "
        f"branches. Choose the value in one statement, '... if "
        f"{_shown(condition)} else ...', or write what the branch computes "
        f"into an array other than {array}"
    )


def _arrays_read(condition: Any) -> frozenset[str]:
    """The arrays ``condition`` reads, by name."""
    return frozenset(access.array for access in accesses_in(condition))


_TRACERS: list[Tracer] = []


def _table_name(values: Any, frame: Any) -> str | None:
    """The name ``frame`` holds ``values`` by: a global, a local, a closure variable."""
    for scope in (frame.f_globals, frame.f_locals):
        for name, value in scope.items():
            if value is values and name.isidentifier():
                return name
    return None


def current_tracer() -> Tracer | None:
    """The tracer of the innermost :func:`trace` call, or ``None``."""
    return _TRACERS[-1] if _TRACERS else None


# }}}


# {{{ loop-carried state


def _loop_variables(
    node: Any,
    names: Collection[str],
    bound: Collection[str] = (),
    reflections: Reflections | None = None,
) -> set[str]:
    """The loop variables among ``names`` that ``node`` mentions free.

    A lanky binder (``Sum``, ``Forall``, ``Exists``) that has not been lowered
    yet, as in a guard or a right-hand side as the body built it, binds each of
    its variables in the binders after it and in its body, but not in its own
    bound: Python evaluates the iterable of a generator's ``for`` before it
    binds that ``for``'s target, so the ``r`` in ``for r in val.dom[r]`` is the
    ``r`` from before, such as a closed loop's variable.

    A lowered reduction binds its own inames in its body, and keeps its bounds
    only in its isl domain, where a loop variable shows up as a parameter: by
    name when the bound is affine, inside the term a reflected parameter stands
    for when it is not, which is what ``reflections`` is asked for. Which
    binder a bound belonged to is gone by then, so a bound that mentions a
    closed loop's variable under the name of its own binder reads as bound
    here; :meth:`Tracer.record` also walks the right-hand side before lowering
    for that reason.
    """
    out: set[str] = set()

    def walk(node: Any, bound: frozenset[str]) -> None:
        if isinstance(node, prim.Variable):
            if reflections is not None and node.name in reflections:
                walk(reflections.get(node.name), bound)
            if node.name in names and node.name not in bound:
                out.add(node.name)
        elif isinstance(node, Reduction):
            inner = bound | frozenset(node.inames)
            walk(node.body, inner)
            for param in node.domain.get_var_names(isl.dim_type.param):
                if param in names and param not in inner:
                    out.add(param)
                if reflections is not None:
                    walk(reflections.get(param), inner)
        elif isinstance(node, Sum | Forall | Exists):
            inner = bound
            for var, domain in node.binders:
                walk(getattr(domain, "bound", None), inner)
                if isinstance(domain, SymDom):
                    walk(domain.prefix, inner)
                inner = inner | {var.name}
            walk(node.body, inner)
            walk(node.guard, inner)
        elif isinstance(node, Access):
            walk(node.indices, bound)
        elif isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                walk(arg, bound)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item, bound)

    walk(node, frozenset(bound))
    return out


def _same_value(before: Any, after: Any) -> bool:
    """Whether rebinding a name from ``before`` to ``after`` changed nothing.

    Identity first. Terms are compared as syntax trees, because ``==`` on a
    lanky term builds a proposition rather than answering; tuples item by item;
    a symbolic domain by its array and the indices of its fiber; numbers and
    strings of one type by value, so ``f = f * 1.0`` is not state. Anything
    else is the same value only when it is the same object.
    """
    if before is after:
        return True
    if isinstance(before, prim.ExpressionNode) or isinstance(
        after, prim.ExpressionNode
    ):
        return structurally_equal(before, after)
    if isinstance(before, tuple) and isinstance(after, tuple):
        return len(before) == len(after) and all(map(_same_value, before, after))
    if isinstance(before, SymDom) and isinstance(after, SymDom):
        return before.array is after.array and _same_value(
            before.prefix, after.prefix
        )
    if type(before) is type(after) and isinstance(
        before, int | float | complex | str | np.generic
    ):
        return bool(before == after)
    return False


def _snapshot(frame: Any, owned: Collection[int]) -> _Snapshot:
    """What ``frame``, which is running a ``for``, holds as the loop opens.

    Its locals are copied, and so are the values of the globals its code
    rebinds. Every list, dict and set that a local holds, or that a global its
    code names holds, is copied shallowly, looking through tuples, which cannot
    change themselves but can hold something that does. A container reached
    twice is copied once, under the first name; one the tracer keeps for
    itself (``owned``, by identity) is not copied at all.
    """
    names = dict(frame.f_locals)
    namespace = frame.f_globals
    rebound, read = _global_names(frame.f_code)
    held: list[_Held] = []
    seen = set(owned)

    def visit(label: str, root: str, scope: str, value: Any) -> None:
        if id(value) in seen:
            return
        if isinstance(value, tuple):
            for position, item in enumerate(value):
                visit(f"{label}[{position}]", root, scope, item)
            return
        for kind in (list, dict, set):
            if isinstance(value, kind):
                seen.add(id(value))
                held.append(_Held(label, root, scope, value, kind(value)))
                return

    for name, value in names.items():
        visit(name, name, "local", value)
    for name in sorted(rebound | read):
        if name in namespace:
            visit(name, name, "global", namespace[name])
    code = frame.f_code
    return _Snapshot(
        names=names,
        local=frozenset((*code.co_varnames, *code.co_cellvars, *code.co_freevars)),
        namespace=namespace,
        globals={name: namespace[name] for name in rebound if name in namespace},
        held=held,
    )


def _global_names(code: CodeType) -> tuple[set[str], set[str]]:
    """The globals ``code`` rebinds and the globals it reads, by name.

    Functions defined inside ``code`` count too: they share its module's
    globals, so a helper written in the body with ``global G`` rebinds the
    same ``G`` when the loop calls it. A builtin read by name is in neither
    set's namespace and is skipped by the caller.
    """
    rebound: set[str] = set()
    read: set[str] = set()
    for current in _codes(code):
        for instruction in dis.get_instructions(current):
            if instruction.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
                rebound.add(instruction.argval)
            elif instruction.opname == "LOAD_GLOBAL":
                read.add(instruction.argval)
    return rebound, read


def _codes(code: CodeType) -> Iterator[CodeType]:
    """``code`` and every code object defined inside it, at any depth."""
    pending = [code]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(c for c in current.co_consts if isinstance(c, CodeType))


#: The builtins a body can ask whether a name is bound with: the namespaces
#: themselves, and the exceptions that reading an unbound name raises.
_BINDING_PROBES = ("locals", "globals", "vars", "NameError", "UnboundLocalError")


def _binding_probes(frame: Any) -> list[str]:
    """The builtins in ``frame``'s code that can ask whether a name is bound.

    The snapshot compares the names bound before a loop, and a name first bound
    inside it is taken for a per-iteration temporary. That holds only while
    each iteration binds the name before reading it, and ``if "s" not in
    locals(): s = 0`` or ``try: s except NameError: s = 0`` binds it in the
    first iteration only: the one the trace runs. A body that can see which
    names are bound can always choose a branch by what an earlier iteration
    left, so it is refused rather than analysed.

    The code object's names are read first, with those of the functions
    defined inside it: a name the code reads as a global or a builtin is in
    ``co_names`` however a CPython version compiles the call or the ``except``
    clause. A local never is, so a local ``locals`` is left alone, and so is a
    name the frame's locals or its module's globals bind, which is somebody
    else's function by the time the call runs. An attribute is in
    ``co_names`` too, and pytest's assertion rewriting puts one there in every
    body with an ``assert`` (``@py_builtins.locals()``), so a name that every
    instruction mentioning it reads as an attribute is left alone as well.
    Any other instruction, one a later CPython may add included, counts as a
    probe, so an instruction this does not know makes it refuse, not miss.
    """
    uses: dict[str, set[str]] = {}
    for code in _codes(frame.f_code):
        named = [name for name in _BINDING_PROBES if name in code.co_names]
        if not named:
            continue
        for name in named:
            uses.setdefault(name, set())
        for instruction in dis.get_instructions(code):
            if isinstance(instruction.argval, str) and instruction.argval in named:
                uses[instruction.argval].add(instruction.opname)
    shadows = (frame.f_locals, frame.f_globals)
    return [
        name
        for name, opnames in uses.items()
        if not (opnames and all(_reads_an_attribute(op) for op in opnames))
        and not any(name in scope for scope in shadows)
        and frame.f_builtins.get(name) is getattr(builtins, name)
    ]


def _reads_an_attribute(opname: str) -> bool:
    """Whether an instruction named ``opname`` looks its name up on an object."""
    return "ATTR" in opname or "METHOD" in opname


def _changed(held: _Held, closed: Collection[str]) -> tuple[str, Any, Any] | None:
    """The first change to a container since it was copied, or ``None``.

    The change is named by the cell the body would read it back from, with that
    cell's two values: ``acc[0]`` for a list of one length, ``d['k']`` for a
    dict of the same keys in the same order. A container whose length, keys or
    elements otherwise changed is named whole, with both of its contents. An
    element is compared the way a name's value is (see :func:`_same_value`),
    and one whose old value mentions the variable of a closed loop is left
    alone, as a name holding such a value is; see :meth:`Tracer._carried`.
    """
    old, new, label = held.copy, held.container, held.label
    if isinstance(old, list):
        if len(old) != len(new):
            return label, old, list(new)
        cells = zip(range(len(old)), old, new)
    elif isinstance(old, dict):
        if len(old) != len(new) or not all(map(_same_value, old, new)):
            return label, old, dict(new)
        cells = zip(old, old.values(), new.values())
    else:
        # A set has no cells to name, and no order to compare in.
        ids = {id(item) for item in new}
        if len(old) == len(new) and all(
            id(item) in ids or any(_same_value(item, other) for other in new)
            for item in old
        ):
            return None
        return label, old, set(new)
    for key, before, after in cells:
        if not _same_value(before, after) and not _loop_variables(before, closed):
            return f"{label}[{_shown(key)}]", before, after
    return None


def _location(frame: Any) -> str:
    """``file:line`` of what ``frame`` is executing, the tracer's source map."""
    return f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}"


def _domain_text(dom: SymDom) -> str:
    """A symbolic domain the way the body spells it: ``x.dom`` or ``val.dom[r]``."""
    return f"{dom.array.name}.dom" + "".join(
        f"[{_shown(index)}]" for index in dom.prefix
    )


# }}}


# {{{ state and effects outside the trace


#: The top-level packages that are the machinery rather than the kernel. Their
#: objects are not snapshotted, their functions are not followed, and a call
#: made from their code is not the body's effect.
_LIBRARIES = ("loopty", "lanky", "numpy", "pymbolic", "islpy", "loopy", "pytools")

#: How many levels of helper call the snapshot follows, as guard detection does
#: (:data:`loopty.kernel._GUARD_SEARCH_DEPTH`).
_HELPER_DEPTH = 8


@functools.cache
def _library_roots() -> tuple[str, ...]:
    """The directories whose code belongs to a library and not to a kernel.

    The packages of :data:`_LIBRARIES`, found without importing them, and the
    standard library and site-packages directories. A kernel in a source tree,
    and a helper next to it, are in none of them; a kernel installed into
    site-packages is in one, and :func:`_library` exempts it by its module.
    """
    roots: list[str] = []
    for name in _LIBRARIES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):  # pragma: no cover - a broken install
            spec = None
        for location in getattr(spec, "submodule_search_locations", None) or ():
            roots.append(os.path.realpath(location))
    paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        if key in paths:
            roots.append(os.path.realpath(paths[key]))
    return tuple(dict.fromkeys(roots))


@functools.lru_cache(maxsize=4096)
def _library_file(filename: str) -> bool:
    """Whether code from ``filename`` is in a library's directory.

    That is a question about the path alone. A kernel installed into
    site-packages is in one, and is still the kernel's code; :func:`_library`
    is the question every check asks, and it asks this one last.
    """
    if filename.startswith("<frozen"):
        return True
    if filename.startswith("<"):
        return False
    path = os.path.realpath(filename)
    return any(
        path == root or path.startswith(root + os.sep) for root in _library_roots()
    )


def _machinery_module(module: str | None, filename: str | None = None) -> bool:
    """Whether ``module``, with its code in ``filename``, is loopty's machinery.

    A module of :data:`_LIBRARIES` is, by the name of its top-level package,
    whatever directory it was imported from: an editable install of one is in
    a source tree. A module with a standard library name is when its code is
    where the standard library is (:func:`_library_file`), or has no file: a
    module of the author's that takes such a name, ``wave.py`` next to the
    script that imports it, is the author's code and not the standard
    library's. No kernel is written in the machinery, so its code is machinery
    for every trace.
    """
    if not module:
        return False
    top = module.partition(".")[0]
    if top in _LIBRARIES:
        return True
    if top not in sys.stdlib_module_names:
        return False
    return filename is None or _library_file(filename)


@dataclass(frozen=True)
class _Own:
    """The kernel's own code, which is never a library's, wherever it is installed.

    ``module`` is the name of the module the body is defined in, and
    ``package`` the top-level package holding it, or ``None`` when that package
    is machinery (:func:`_machinery_module`), whose other modules stay
    machinery. A kernel installed into site-packages by a non-editable install
    lives in a library's directory, and it is still the kernel's code: its
    calls are watched, the helpers of its package followed and the objects of
    its classes copied, as they are for a kernel in a source tree.
    """

    module: str
    package: str | None

    def holds(self, module: str | None) -> bool:
        """Whether code of ``module`` is the kernel's own."""
        if not module:
            return False
        if module == self.module:
            return True
        package = self.package
        return package is not None and (
            module == package or module.startswith(package + ".")
        )


def _own_of(function: Any) -> _Own | None:
    """The kernel code of ``function``: its module, and the package holding it.

    The package is the top-level one, or, when that is a namespace package
    (a directory several distributions install into, with no ``__init__``),
    the first regular package below it, which is the kernel author's alone.
    It is read off the module's ``__package__`` as well as its name, because
    a module can sit in a package without being named after it: ``lanky
    check`` imports a file under a name of its own (``lanky_checked_kernels``)
    and gives it the package the file is in, and ``python -m`` runs a module
    of a package as ``__main__``.
    """
    if isinstance(function, MethodType):
        function = function.__func__
    module = _module_of_function(function)
    if not module:
        return None
    code = getattr(function, "__code__", None)
    filename = getattr(code, "co_filename", None)
    if _machinery_module(module, filename):
        return _Own(module, None)
    dotted = module
    parent = function.__globals__.get("__package__")
    if (
        isinstance(parent, str)
        and parent
        and module != parent
        and not module.startswith(parent + ".")
    ):
        dotted = f"{parent}.{module.rpartition('.')[2]}"
    parts = dotted.split(".")
    if _machinery_module(parts[0], filename):
        # A file checked from inside one of loopty's dependencies is its
        # own module there, and the rest of the package stays machinery.
        return _Own(module, None)
    package = parts[0]
    for depth in range(1, len(parts) + 1):
        package = ".".join(parts[:depth])
        found = sys.modules.get(package)
        namespace = (
            found is not None
            and getattr(found, "__file__", None) is None
            and hasattr(found, "__path__")
        )
        if not namespace:
            break
    return _Own(module, package)


def _library(module: str | None, filename: str | None, own: _Own | None) -> bool:
    """Whether code of ``module``, in ``filename``, is a library's for this trace.

    Decided by module. The kernel's own module and the package holding it
    (``own``) are never a library's; :data:`_LIBRARIES` and the standard
    library always are (:func:`_machinery_module`); anything else is a
    library's when its file is in a library's directory (:func:`_library_file`),
    which is where a third-party package installed next to the kernel lives.
    Code whose module is not known is judged by its file alone.
    """
    if own is not None and own.holds(module):
        return False
    if _machinery_module(module, filename):
        return True
    return filename is not None and _library_file(filename)


def _module_of_function(function: Any) -> str | None:
    """The module a function's code runs in, by its globals."""
    namespace = getattr(function, "__globals__", None)
    module = namespace.get("__name__") if isinstance(namespace, dict) else None
    return module if isinstance(module, str) else None


def _user_object(value: Any, own: _Own | None = None) -> bool:
    """Whether ``value`` is an object of the kernel author's, with attributes.

    Modules, classes, functions and code are not, and neither is an object of
    a library's type (a lanky sort, a numpy array, a ``logging.Logger``, an
    object from a third-party package): its attributes are the library's
    business, and may change while a body is traced without the body having
    done anything, as a logger's level cache does on its first ``debug`` call.
    A type is a library's when the module defining it is (:func:`_library`),
    so a class of the kernel's own package (``own``) is the author's wherever
    the package is installed. A :class:`types.SimpleNamespace` is the
    exception: a bag of attributes with no machinery of its own, so what it
    holds is exactly what the kernel author put there.

    Attributes are what :func:`_attributes` reads, the ``__dict__`` and the
    slots, so an object of a class with ``__slots__`` counts.
    """
    if isinstance(
        value, ModuleType | type | FunctionType | MethodType | BuiltinFunctionType
    ):
        return False
    if type(value) is SimpleNamespace:
        return True
    module = getattr(type(value), "__module__", None) or ""
    if module == "builtins":
        return False
    defined_in = getattr(sys.modules.get(module), "__file__", None)
    if _library(module, defined_in if isinstance(defined_in, str) else None, own):
        return False
    return _attributes(value) is not None


def _attributes(value: Any) -> dict[str, Any] | None:
    """The attributes ``value`` keeps, in its slots and in its ``__dict__``.

    Every slot named along the class's MRO is read through the member
    descriptor its class defines, under its mangled name when it is private
    (``__slots__ = ("__n",)`` in ``class Box`` keeps ``_Box__n``), and one that
    is not set is left out. Each descriptor is a cell of its own, so a slot a
    subclass declares again does not hide its base's: the base's is kept as
    ``Base.x``, and an entry of the ``__dict__`` that a slot's name hides as
    ``__dict__['x']``. Which name a cell gets depends on the classes alone, not
    on which cells are set, so two snapshots name the same cells alike.
    ``None`` when the object keeps attributes in neither place, as an
    ``object()`` or a number does.
    """
    out: dict[str, Any] = {}
    found = False
    declared: set[str] = set()
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__")
        if slots is None:
            continue
        found = True
        for slot in (slots,) if isinstance(slots, str) else slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            name = _mangled(cls, slot)
            descriptor = cls.__dict__.get(name)
            if not isinstance(descriptor, MemberDescriptorType):
                continue
            key = name if name not in declared else f"{cls.__qualname__}.{name}"
            declared.add(name)
            try:
                out.setdefault(key, descriptor.__get__(value, cls))
            except AttributeError:
                continue
    try:
        entries = vars(value)
    except TypeError:
        pass
    else:
        found = True
        for name, item in entries.items():
            key = name if name not in declared else f"__dict__[{name!r}]"
            out.setdefault(key, item)
    return out if found else None


def _mangled(cls: type, name: str) -> str:
    """``name`` as Python stores it in ``cls``: ``__n`` in ``Box`` is ``_Box__n``."""
    stem = cls.__name__.lstrip("_")
    if name.startswith("__") and not name.endswith("__") and stem:
        return f"_{stem}{name}"
    return name


@dataclass
class _Name:
    """A name the traced code reaches outside itself, and its value then.

    ``holder`` is how a message names it (``the global 'G'``), ``scope`` is
    ``"global"``, ``"closure"`` or ``"default"``, and ``read`` gives its value
    now.
    """

    holder: str
    name: str
    scope: str
    read: Callable[[], Any]
    before: Any


@dataclass
class _Attributes:
    """An object a name holds, with a copy of its attributes then."""

    label: str
    root: str
    scope: str
    obj: Any
    copy: dict[str, Any]


@dataclass
class _Outside:
    """What the body's code reached outside the trace when it started.

    ``names`` are the globals and closure cells it names, ``held`` the lists,
    dicts and sets those hold (directly, through tuples, or as an attribute of
    an object they hold), ``buffers`` the numpy arrays they hold in the same
    places, each with a copy of its cells, and ``objects`` the kernel author's
    objects they hold, each with its attributes. See :func:`_outside`.
    """

    names: list[_Name]
    held: list[_Held]
    buffers: list[_Held]
    objects: list[_Attributes]


@dataclass(frozen=True)
class _Change:
    """One piece of outside state the trace changed, with both values."""

    holder: str
    cell: str
    before: Any
    after: Any


def _read_global(namespace: Mapping[str, Any], name: str) -> Any:
    """A module global's value now, or :data:`_UNBOUND`."""
    return namespace[name] if name in namespace else _UNBOUND


def _read_cell(cell: Any) -> Any:
    """A closure cell's value now, or :data:`_UNBOUND`."""
    try:
        return cell.cell_contents
    except ValueError:
        return _UNBOUND


def _outside(
    function: Any, owned: Collection[int], own: _Own | None = None
) -> _Outside:
    """Copy the state the body's code reaches by name outside the trace.

    The roots are the globals the code of ``function`` names (with the code of
    the functions defined inside it, and whether the module binds them yet or
    not), its closure cells and its default values, and the same for every
    function of the kernel author's that those hold, :data:`_HELPER_DEPTH`
    levels deep: a helper keeping a counter in its module is state too. A
    function is the author's when its module is not a library's for this trace
    (:func:`_library`, with ``own`` the kernel's own code). Each value is
    copied one level deep, as the loop snapshot is: a list, dict or set
    shallowly, looking through tuples, a numpy array cell by cell (an
    :class:`~loopty.arr.Arr` by its buffer, and a ragged one by its offsets as
    well), and an object of the kernel author's (:func:`_user_object`) by its
    attributes, slots included, with a list, dict, set or array an attribute
    holds copied as well. A container or object reached twice is copied once,
    and one the tracer keeps for itself (``owned``) not at all.

    A numpy array is copied whole, because a write into it is an effect the
    compiled kernel never makes even when no output reads it back, which the
    faithfulness fact, comparing outputs, cannot see. A body that only reads
    a global array pays for one copy per trace.
    """
    names: list[_Name] = []
    held: list[_Held] = []
    buffers: list[_Held] = []
    objects: list[_Attributes] = []
    seen: set[int] = set(owned)
    recorded: set[Any] = set()
    walked: set[int] = set()
    if isinstance(function, MethodType):
        function = function.__func__
    pending: list[tuple[Any, int]] = (
        [(function, 0)] if isinstance(function, FunctionType) else []
    )

    def visit(
        value: Any, label: str, root: str, scope: str, level: int, depth: int
    ) -> None:
        if id(value) in seen:
            return
        if isinstance(value, tuple):
            for position, item in enumerate(value):
                visit(item, f"{label}[{position}]", root, scope, level, depth)
            return
        for kind in (list, dict, set):
            if isinstance(value, kind):
                seen.add(id(value))
                held.append(_Held(label, root, scope, value, kind(value)))
                return
        if isinstance(value, Arr):
            # A ragged array keeps two buffers, and a write into its offsets
            # moves where every row starts.
            parts = [(label, value.numpy())]
            if value.is_ragged:
                parts.append((f"{label}.offsets", value.offsets))
        elif isinstance(value, np.ndarray):
            parts = [(label, value)]
        else:
            parts = []
        if parts:
            for part_label, buffer in parts:
                if id(buffer) not in seen:
                    seen.add(id(buffer))
                    buffers.append(
                        _Held(part_label, root, scope, buffer, buffer.copy())
                    )
            return
        if isinstance(value, MethodType):
            value = value.__func__
        if isinstance(value, FunctionType):
            if depth < _HELPER_DEPTH and not _library(
                _module_of_function(value), value.__code__.co_filename, own
            ):
                pending.append((value, depth + 1))
            return
        if level == 0 and _user_object(value, own):
            seen.add(id(value))
            attributes = _attributes(value) or {}
            objects.append(_Attributes(label, root, scope, value, attributes))
            for attribute, item in attributes.items():
                visit(item, f"{label}.{attribute}", root, scope, 1, depth)

    while pending:
        current, depth = pending.pop()
        if id(current) in walked:
            continue
        walked.add(id(current))
        code = current.__code__
        namespace = current.__globals__
        used: set[str] = set()
        for nested in _codes(code):
            used.update(nested.co_names)
        for name in sorted(used):
            # A name the module does not bind yet is recorded as unbound: a
            # body that creates a global with ``global G`` changes it too.
            if (id(namespace), name) in recorded:
                continue
            recorded.add((id(namespace), name))
            value = _read_global(namespace, name)
            names.append(
                _Name(
                    f"the global {name!r}",
                    name,
                    "global",
                    functools.partial(_read_global, namespace, name),
                    value,
                )
            )
            if value is not _UNBOUND:
                visit(value, name, name, "global", 0, depth)
        cells = current.__closure__ or ()
        for name, cell in zip(code.co_freevars, cells, strict=False):
            if id(cell) in recorded:
                continue
            recorded.add(id(cell))
            value = _read_cell(cell)
            names.append(
                _Name(
                    f"the closure variable {name!r}",
                    name,
                    "closure",
                    functools.partial(_read_cell, cell),
                    value,
                )
            )
            if value is not _UNBOUND:
                visit(value, name, name, "closure", 0, depth)
        positional = code.co_varnames[: code.co_argcount]
        defaults = current.__defaults__ or ()
        pairs = [
            *zip(positional[len(positional) - len(defaults) :], defaults, strict=True),
            *(current.__kwdefaults__ or {}).items(),
        ]
        for name, value in pairs:
            visit(value, name, name, "default", 0, depth)
    return _Outside(names, held, buffers, objects)


def _outside_changes(outside: _Outside, tracer: Tracer) -> list[_Change]:
    """What the trace changed of the state :func:`_outside` copied.

    Values are compared as the loop snapshot compares them
    (:func:`_same_value`, never ``==``). One thing is left alone, as it is
    across a loop iteration: a name now bound to a loop's own variable, which
    is what a ``for`` whose target is a global stores there; anything that
    reads it is refused as an escaped loop variable. So is an attribute a
    :class:`functools.cached_property` stored the first time the body read
    it: the property computes it from the object, once, whoever asks first,
    and a native call reads the same value. A container whose name was
    rebound is reported as that rebinding.
    """
    loops = tracer._inames

    def exempt(after: Any) -> bool:
        return isinstance(after, prim.Variable) and after.name in loops

    out: list[_Change] = []
    rebound: set[tuple[str, str]] = set()
    for entry in outside.names:
        after = entry.read()
        if _same_value(entry.before, after) or exempt(after):
            continue
        rebound.add((entry.scope, entry.name))
        out.append(_Change(entry.holder, entry.name, entry.before, after))
    for held in outside.held:
        if (held.scope, held.root) in rebound:
            continue
        change = _changed(held, ())
        if change is None:
            continue
        cell, before, after = change
        kind = type(held.container).__name__
        if held.label == held.root:
            where = "closure " if held.scope == "closure" else f"{held.scope} "
            holder = f"the {where}{kind} {held.label!r}"
        else:
            holder = f"the {kind} {held.label!r}"
        out.append(_Change(holder, cell, before, after))
    for buffer in outside.buffers:
        if (buffer.scope, buffer.root) in rebound:
            continue
        change = _buffer_change(buffer)
        if change is not None:
            where = f"{buffer.scope} " if buffer.label == buffer.root else ""
            out.append(_Change(f"the {where}array {buffer.label!r}", *change))
    for entry in outside.objects:
        if (entry.scope, entry.root) in rebound:
            continue
        now = _attributes(entry.obj) or {}
        for attribute in dict.fromkeys([*entry.copy, *now]):
            before = entry.copy.get(attribute, _UNBOUND)
            after = now.get(attribute, _UNBOUND)
            if _same_value(before, after) or exempt(after):
                continue
            if before is _UNBOUND and _cached_property(entry.obj, attribute):
                continue
            out.append(
                _Change(
                    f"the attribute {attribute!r} of {entry.label!r}",
                    f"{entry.label}.{attribute}",
                    before,
                    after,
                )
            )
            break
    return out


def _buffer_change(buffer: _Held) -> tuple[str, Any, Any] | None:
    """The first cell of a numpy array that changed since it was copied, if any.

    Cells are compared by their bits, so ``-0.0`` over ``0.0`` is a change,
    and the cells of an object array as the loop snapshot compares values
    (:func:`_same_value`). An array resized in place is named whole.
    """
    old, new, label = buffer.copy, buffer.container, buffer.label
    if old.shape != new.shape or old.dtype != new.dtype:
        return label, old.tolist(), new.tolist()
    flat_old = np.ascontiguousarray(old).reshape(-1)
    flat_new = np.ascontiguousarray(new).reshape(-1)
    if old.dtype.hasobject:
        differ = np.array(
            [not _same_value(a, b) for a, b in zip(flat_old, flat_new, strict=True)],
            dtype=bool,
        )
    elif flat_old.tobytes() == flat_new.tobytes():
        return None
    else:
        width = old.dtype.itemsize
        differ = np.any(
            flat_old.view(np.uint8).reshape(-1, width)
            != flat_new.view(np.uint8).reshape(-1, width),
            axis=-1,
        )
    if not differ.any():
        return None
    position = int(np.flatnonzero(differ)[0])
    index = np.unravel_index(position, old.shape)
    cell = f"{label}[{', '.join(str(int(k)) for k in index)}]"
    return cell, _python_cell(flat_old[position]), _python_cell(flat_new[position])


def _python_cell(value: Any) -> Any:
    """One cell of a numpy array as the Python value a message shows."""
    return value.item() if isinstance(value, np.generic) else value


def _cached_property(obj: Any, attribute: str) -> bool:
    """Whether ``attribute`` of ``obj`` holds the value of a ``cached_property``."""
    try:
        descriptor = inspect.getattr_static(type(obj), attribute)
    except AttributeError:
        return False
    return isinstance(descriptor, functools.cached_property)


def _outside_message(name: str, changes: Sequence[_Change]) -> str:
    """What to say about Python state outside the arrays that a trace changed."""
    holders = ", ".join(change.holder for change in changes)
    values = "; ".join(
        f"{change.cell!r} is {_shown(change.before)} before the trace and "
        f"{_shown(change.after)} after it"
        for change in changes
    )
    return (
        f"tracing {name} changed {holders} ({values}), Python state outside the "
        "kernel's array parameters. Tracing runs the body once, at one generic "
        "point, so such a change happens once in the trace and once per call "
        "natively, and the compiled kernel never makes it. Keep the state in an "
        "array parameter and write it at an index, or change it outside the "
        "kernel."
    )


def _effect_of(function: Any, first: Any) -> str | None:
    """The effect outside the arrays that calling ``function`` has, if known.

    Printing, reading input and opening a file, and drawing a random number
    from :mod:`random` or from numpy's generators, which changes a generator's
    hidden state and bakes one draw into the term as a constant. ``first`` is
    the call's first argument, which is the object an unbound method is
    called on.
    """
    if function is builtins.print or function is builtins.input:
        return f"{function.__name__}()"
    if function is builtins.open:
        return "open()"
    name = getattr(function, "__name__", None)
    if not isinstance(name, str):
        return None
    owner = getattr(function, "__self__", None)
    if (owner is None or isinstance(owner, ModuleType)) and not isinstance(
        function, FunctionType
    ):
        # ``rng.normal()`` calls the unbound method with the generator first.
        prefix = type(first).__qualname__ + "."
        if getattr(function, "__qualname__", "").startswith(prefix):
            owner = first
    if isinstance(owner, random.Random):
        return f"random.{name}()"
    generators = sys.modules.get("numpy.random")
    kinds = tuple(
        getattr(generators, kind, None)
        for kind in ("RandomState", "Generator", "BitGenerator")
    )
    kinds = tuple(kind for kind in kinds if isinstance(kind, type))
    if kinds and isinstance(owner, kinds):
        return f"numpy.random.{type(owner).__name__}.{name}()"
    return None


def _call_location(code: CodeType, offset: int) -> str:
    """``file:line`` of the instruction at ``offset``, from ``co_positions``."""
    line = None
    for index, position in enumerate(code.co_positions()):
        if index == offset // 2:
            line = position[0]
            break
    return f"{os.path.basename(code.co_filename)}:{line or code.co_firstlineno}"


class _CallWatch:
    """The body's calls, seen through ``sys.monitoring`` while it is traced.

    One tool id is taken, the first of :data:`IDS` that nothing holds, the
    first time a body is traced, and kept. Its ``CALL`` events are on only
    while a trace runs. A call made from a library's code is never the body's.
    Which code is a library's is decided by the module the calling frame runs
    in (:func:`_library`), so the kernel's own module and package are watched
    even when they are installed into site-packages. A call location in
    :data:`_LIBRARIES` or the standard library is disabled for good, so that
    the tracer's own calls cost nothing after the first trace; one in another
    installed package is only passed over, because that package may hold the
    kernel of a later trace, and a disabled location stays disabled. A call
    from the kernel author's code that has an effect (:func:`_effect_of`) is
    recorded on the tracer, and :func:`trace` refuses it once the body has run.

    Without a free tool id nothing is watched, and the faithfulness fact is
    what remains.
    """

    NAME = "loopty-trace"
    IDS = (4, 3)
    tool: int | None = None
    tried = False
    depth = 0

    @classmethod
    def start(cls) -> bool:
        """Turn the events on; whether they are on."""
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None:  # pragma: no cover - Python 3.11 and older
            return False
        if not cls.tried:
            cls.tried = True
            for tool in cls.IDS:
                if monitoring.get_tool(tool) is None:
                    monitoring.use_tool_id(tool, cls.NAME)
                    monitoring.register_callback(
                        tool, monitoring.events.CALL, cls.on_call
                    )
                    cls.tool = tool
                    break
        if cls.tool is None:
            return False
        if cls.depth == 0:
            monitoring.set_events(cls.tool, monitoring.events.CALL)
        cls.depth += 1
        return True

    @classmethod
    def stop(cls) -> None:
        """Turn the events off again when the outermost trace ends."""
        cls.depth -= 1
        if cls.depth == 0 and cls.tool is not None:
            sys.monitoring.set_events(cls.tool, sys.monitoring.events.NO_EVENTS)

    @staticmethod
    def on_call(code: CodeType, offset: int, function: Any, first: Any) -> Any:
        """The ``CALL`` callback: record an effect of the body's own code."""
        try:
            tracer = current_tracer()
            if tracer is None or tracer.thread != threading.get_ident():
                return None
            # The frame one below this callback is the one making the call.
            frame = sys._getframe(1)
            module = (
                frame.f_globals.get("__name__") if frame.f_code is code else None
            )
            if not isinstance(module, str):
                module = None
            if _library(module, code.co_filename, tracer.own):
                if _machinery_module(
                    module, code.co_filename
                ) or code.co_filename.startswith("<frozen"):
                    return sys.monitoring.DISABLE
                return None
            effect = _effect_of(function, first)
            if effect is not None:
                tracer.effects.append((effect, _call_location(code, offset)))
        except Exception:  # noqa: BLE001 - a watcher never breaks the body
            return None
        return None


def _effects_message(name: str, effects: Sequence[tuple[str, str]]) -> str:
    """What to say about calls with an effect outside the arrays."""
    listed = ", ".join(f"{call} at {where}" for call, where in dict.fromkeys(effects))
    return (
        f"tracing {name} calls {listed}, an effect outside the kernel's array "
        "parameters. Tracing runs the body once, at one generic point, so the "
        "call happens once in the trace and once per iteration natively, and "
        "the compiled kernel never makes it: a print shows one symbolic value, "
        "and a random draw becomes a constant of the term. Print from the code "
        "that calls the kernel, read and write files there, and draw random "
        "numbers there and pass them in an array parameter."
    )


# }}}


# {{{ guards as isl constraints


#: Why a conjunct that reads an array, or is not an affine comparison, is not
#: a constraint.
_NOT_AFFINE = "reads an array or is not affine"

#: Why a conjunct comparing with ``!=`` is not a constraint.
_UNEQUAL = "compares with '!=', which is not a convex set of points"

#: Why a guard that is already false is not a constraint.
_FALSE = "is the constant False, which is not stated to isl"

#: Why a conjunct with an integer past 64 bits is not a constraint (#140).
_PAST_64_BITS = (
    "compares with an integer outside 64 bits, which isl would hand loopy for "
    "a loop bound and loopy has no integer type for"
)


def constraints_of(
    condition: Any, tracer: Tracer | None = None, bound: Collection[str] = ()
) -> tuple[str, ...]:
    """Render a guard as isl constraints, dropping what isl cannot express.

    A guard narrows the statement's domain, which is what makes
    ``if i + 1 < n: u[i + 1] = ...`` provably in bounds. A guard that is
    not quasi-affine (a data-dependent test) is dropped, which widens the domain
    and can only make an obligation harder, never falsely discharge one.

    isl holds every name of a constraint as an integer. With a ``tracer``, a
    comparison is kept only when every name in it is one the tracer knows to
    be an integer (:attr:`Tracer.integers`: a loop variable, a size, a scalar
    of sort ``Nat``, ``Int`` or ``Fin[...]``) or one of the reduction binders
    in ``bound``. ``i < a`` with ``a : Real`` is dropped: stated to isl it
    reads ``a`` as an integer parameter, and at ``a = 2.5`` the domain, and
    the compiled kernel built from it, would disagree with the native run.
    Without a tracer every name is taken for an integer, which is right for a
    hand-built guard over sizes and loop variables only.
    """
    return tuple(
        text for _part, text, _why in _conjuncts(condition, tracer, bound) if text
    )


def _unstated(
    condition: Any, tracer: Tracer | None = None, bound: Collection[str] = ()
) -> list[tuple[Any, str]]:
    """The conjuncts :func:`constraints_of` drops, each with the reason."""
    return [
        (part, why)
        for part, text, why in _conjuncts(condition, tracer, bound)
        if text is None
    ]


def _conjuncts(
    condition: Any, tracer: Tracer | None, bound: Collection[str]
) -> list[tuple[Any, str | None, str]]:
    """``(conjunct, constraint, why)`` for each conjunct of a guard.

    ``constraint`` is the conjunct's isl text, or ``None`` when it cannot be
    one, and then ``why`` says why.
    """
    if condition is None:
        return []
    if isinstance(condition, bool | np.bool_):
        # A guard the trace computed, from values it knows: true leaves every
        # instance of the loop nest writing, which is what the domain says.
        return [] if condition else [(condition, None, _FALSE)]
    if isinstance(condition, prim.LogicalAnd):
        return [
            piece
            for child in condition.children
            for piece in _conjuncts(child, tracer, bound)
        ]
    if not isinstance(condition, prim.Comparison):
        return [(condition, None, _NOT_AFFINE)]
    try:
        left = expr_text(condition.left, None, None)
        right = expr_text(condition.right, None, None)
    except ValueError:
        return [(condition, None, _NOT_AFFINE)]
    operator = condition.operator
    if operator == "!=":
        return [(condition, None, _UNEQUAL)]
    if _past_64_bits((condition.left, condition.right)):
        # isl states i < 2**70 exactly, but generates code from it whose
        # bound loopy fails to type ("integer constant too large"). The
        # predicate compares it as numpy does (loopty.promotion._compared).
        return [(condition, None, _PAST_64_BITS)]
    lengths: list[str] = []
    if tracer is not None:
        named = free_names(left) | free_names(right)
        known = tracer.integers.union(bound)
        others = sorted(named - known)
        if others:
            return [(condition, None, _not_integers_text(others, tracer))]
        # A row's length is no negative number, which a loop over the row
        # says of its bound and a guard on it alone does not: the else of
        # ``if val.dom[r].size > 0:`` is the empty row.
        lengths = sorted(named & tracer.lengths)
    # isl spells equality with one '='; its parser refuses Python's '=='.
    if operator == "==":
        operator = "="
    return [
        (condition, f"{left} {operator} {right}", ""),
        *((condition, f"{name} >= 0", "") for name in lengths),
    ]


def _past_64_bits(expr: Any) -> bool:
    """Whether ``expr`` holds an integer literal loopy cannot type, past ``int64``."""
    if isinstance(expr, int) and not isinstance(expr, bool):
        return not -(2**63) <= expr < 2**63
    if isinstance(expr, prim.ExpressionNode):
        return any(_past_64_bits(arg) for arg in init_args(expr))
    if isinstance(expr, tuple | list):
        return any(_past_64_bits(item) for item in expr)
    return False


def _not_integers_text(names: Sequence[str], tracer: Tracer) -> str:
    """Why a comparison naming ``names`` is not a constraint: isl's are integers."""
    described = []
    for name in names:
        sort = tracer.params.get(name)
        if name in tracer.params and not isinstance(sort, ArrSpec):
            described.append(f"the scalar {name} of sort {_sort_text(sort)}")
        else:
            described.append(name)
    listed = " and ".join(described)
    which = "which is" if len(names) == 1 else "which are"
    return (
        f"compares with {listed}, {which} not a loop variable, a size or a "
        "scalar of an integral sort (Nat, Int, Fin[...]), and isl would read "
        "every name of a constraint as an integer"
    )


def _sort_text(sort: Any) -> str:
    """A sort the way a message names it: ``Real``, ``float64``."""
    if isinstance(sort, type):
        return sort.__name__
    return str(sort)


def _integer_names(params: Sequence[tuple[str, Any]]) -> set[str]:
    """The names of a signature that are integers, other than loop variables.

    The sizes an array's axes name, the sizes a ``Fin`` sort names (an element
    sort ``Fin[m]``, or a scalar's ``i : Fin[n]``), and the scalar parameters
    of an integral sort (:func:`loopty.contract.integral_sort`). An array
    parameter is none of them, even where a ragged axis names it as its counts.
    """
    from loopty.contract import integral_sort

    arrays = {name for name, typ in params if isinstance(typ, ArrType)}
    out: set[str] = set()
    for name, typ in params:
        if isinstance(typ, ArrType):
            out |= _free_size_names(typ.shape_terms)
            sort = typ.dtype
        else:
            sort = typ
            if integral_sort(sort):
                out.add(name)
        base = sort.base if isinstance(sort, Refined) else sort
        if isinstance(base, FinType):
            out |= _free_size_names([base.bound])
    return out - arrays


# }}}


def _domain_texts(
    props: Sequence[Any], tracer: Tracer, bound: Collection[str], spelled: str
) -> tuple[str, ...]:
    """The isl text of the constraints of a polyhedral fiber, or a refusal.

    A domain's constraints are exact where it is written (see
    :mod:`loopty.domain`); at the prefix a fiber is taken at they need not be,
    since the prefix is substituted for the binders. A typed array selector
    has already been reflected at this loop's entry. A remaining non-affine
    or nonintegral conjunct would widen the loop past its native points if
    dropped, so it is refused. ``bound``
    names the reduction binders that count as integers, as in
    :func:`constraints_of`, and ``spelled`` is how a message names the fiber.
    """
    texts: list[str] = []
    bound = set(bound).union(tracer.reflections.names)
    for prop in props:
        for part, text, why in _conjuncts(prop, tracer, bound):
            if text is None:
                raise TraceError(
                    f"{spelled} is bounded by {_shown(part)} at the point it is "
                    f"taken at, and that constraint {why}, so the loop over it "
                    "would not be the domain's fiber. Take a fiber of a domain at "
                    "loop variables, or at affine expressions of loop variables "
                    "and sizes"
                )
            texts.append(text)
    return tuple(texts)


# {{{ symbolic arrays


def _index_tuple(key: Any) -> tuple[Any, ...]:
    """Normalize a subscript key to a tuple of index expressions."""
    return tuple(key) if isinstance(key, tuple) else (key,)


def _key_of(indices: Sequence[Any]) -> Any:
    """A subscript key as the body writes it: one index, or a tuple of them."""
    return indices[0] if len(indices) == 1 else tuple(indices)


def _exact_key(key: Any, tracer: Any) -> Any:
    """``key`` without the conversions of a called kernel's scalars it does not need.

    See :func:`loopty.calls.exact`: ``A[i, np.int64(j)]`` is ``A[i, j]``.
    """
    if tracer is None:
        return key
    from loopty.calls import exact_key

    return exact_key(key, tracer)


def _exact_guard(condition: Any, tracer: Any) -> Any:
    """A guard without the conversions of a called kernel's scalars it does not need."""
    from loopty.calls import exact

    return exact(condition, tracer, truth=True)


def _subscript(name: str, indices: Sequence[Any]) -> Subscript:
    """Build ``name[i]`` or ``name[i, j]`` as a pymbolic subscript."""
    index = indices[0] if len(indices) == 1 else tuple(indices)
    return Subscript(Var(name), index)


class SymDom:
    """The symbolic iteration domain of one axis of a symbolic array.

    ``arr.dom`` is the outer axis and ``arr.dom[r]`` the fiber over ``r``, whose
    extent for a ragged array is ``cnt[r]``: the bound of the fiber is the bound
    of that row, which is where the dependent sum enters the type.
    ``arr.dom[r, i]`` is ``arr.dom[r][i]``. Iterating in a ``for`` loop opens a
    loop level; inside a ``loopty.reduce_sum`` generator, iteration binds a
    reduction variable instead, because Lanky is driving it and asks for the
    point itself.

    Over a polyhedral domain (:mod:`loopty.domain`) a fiber's loop is also
    bounded by the domain's constraints at its prefix
    (:meth:`constraints_for`), and the pieces of a union are iterated as the
    Python ``range`` they are: a piece is a Python integer in a trace too.
    """

    __slots__ = ("array", "prefix")

    def __init__(self, array: SymArr, prefix: tuple[Any, ...] = ()) -> None:
        self.array = array
        self.prefix = prefix

    @property
    def pieces(self) -> int | None:
        """The number of pieces, when this is the first axis of a union."""
        domain = self.array.type.domain
        if isinstance(domain, Union) and not self.prefix:
            return len(domain.pieces)
        return None

    def constraints_for(self, var: Any) -> tuple[Any, ...]:
        """What else bounds a loop over this fiber with variable ``var``.

        Nothing for a dense or a ragged axis. For a polyhedral domain's axis,
        the bounds of the axes before it at the prefix and every constraint on
        the axes up to it (:meth:`loopty.domain.Polyhedron.prefix_constraints`),
        so that the loop is the domain's fiber and a fiber at a point outside
        the domain is empty, as it is natively.
        """
        domain = self.array.type.domain
        if domain is None:
            return ()
        prefix = self._selected_prefix(var)
        if isinstance(domain, Union):
            return domain.pieces[prefix[0]].prefix_constraints(prefix[1:], var)
        return domain.prefix_constraints(prefix, var)

    def _selected_prefix(self, binder: Any = None) -> tuple[Any, ...]:
        """The same fiber, with every outside row represented by -1."""
        prefix = []
        for axis, index in enumerate(self.prefix):
            if isinstance(index, prim.Subscript):
                table = self.array.tracer.reflections
                extent = self.array.axis_bound(axis, self.prefix)
                name = table.symbol(FiberSelector.at(index, extent))
                if binder is not None:
                    table.fibers.add((name, binder.name))
                index = Var(name)
            prefix.append(index)
        return tuple(prefix)

    @property
    def axis(self) -> int:
        """Which axis of the array this domain runs over."""
        return len(self.prefix)

    @property
    def bound(self) -> Any:
        """The exclusive upper bound of this axis, as a term."""
        prefix = self.prefix
        if self.array.type.domain is not None:
            prefix = self._selected_prefix()
        return self.array.axis_bound(self.axis, prefix)

    @property
    def size(self) -> Any:
        """The extent of this axis: a term here, an ``int`` on real data.

        Sizes come from the data, so a body that needs one (the interior guard
        of a stencil, say) asks the domain rather than naming a type parameter,
        and the same source works in both modes. The size of a ragged row is
        the parameter its loop runs to (:meth:`Tracer.row_length`).
        """
        bound = self.array.axis_bound(self.axis, self.prefix)
        tracer = self.array.tracer
        return bound if tracer is None else tracer.row_length(bound)

    def __getitem__(self, index: Any) -> SymDom:
        """The fiber over ``index``: the domain of the next axis.

        A tuple fixes one axis per entry, so ``a.dom[r, i]`` is
        ``a.dom[r][i]``, as it is on a runtime array. It used to be taken for
        one index, the tuple, and gave the domain of axis 1 whatever the length
        of the tuple.
        """
        tracer = self.array.tracer
        where = _location(sys._getframe(1))
        tracer._check_scoped_live(self.array.name, where)
        index = _exact_key(index, tracer)
        tracer.refuse_length_row(
            lambda: f"{_domain_text(self)}[{_key_text(index)}]", index, where
        )
        if _whole_key(index):
            raise TraceError(
                f"{_domain_text(self)}[{_key_text(index)}] at "
                f"{where} takes a fiber over more than "
                "one point. A fiber is taken at one index, "
                f"{_domain_text(self)}[i]; to leave points of a domain out, "
                "iterate all of it and put the statements under "
                "'if condition:'"
            )
        if isinstance(index, tuple):
            if not index:
                raise TraceError(
                    f"{self.array.name}.dom[()] fixes no axis; a domain index "
                    "needs at least one entry"
                )
            fiber = self
            for part in index:
                fiber = fiber[part]
            return fiber
        rank = self.array.point_rank(self.prefix)
        if self.axis + 1 >= rank:
            raise TraceError(
                f"{self.array.name} has {rank} axes; there is no "
                f"axis {self.axis + 1} to take a fiber of"
            )
        if self.array.type.domain is not None:
            self.array.check_domain_index(
                self.axis, index, f"{_domain_text(self)}[{_key_text(index)}]"
            )
        return SymDom(self.array, (*self.prefix, index))

    def __iter__(self) -> Any:
        """One generic point, bound on the first ``next`` and not before.

        The pieces of a union are the exception: they are walked, as a Python
        ``range``, so that each piece traces as statements of its own.
        """
        self.array.tracer._check_scoped_live(
            self.array.name, _location(sys._getframe(1))
        )
        pieces = self.pieces
        if pieces is None:
            return _DomIterator(self)
        return _PieceIterator(self, pieces)

    def __len__(self) -> int:
        """Refuse: the extent is symbolic, unless these are a union's pieces."""
        self.array.tracer._check_scoped_live(
            self.array.name, _location(sys._getframe(1))
        )
        pieces = self.pieces
        if pieces is not None:
            return pieces
        raise TraceError(
            f"the size of {self.array.name}.dom is symbolic while tracing; "
            "iterate it instead of asking for its length"
        )

    def __bool__(self) -> bool:
        """Refuse: emptiness of a symbolic domain is not a Python truth value."""
        raise TraceError(
            f"the truth value of {self.array.name}.dom is symbolic: a domain "
            "is not empty or full until the kernel runs. Iterate it, and put "
            "a condition on the points as 'if condition:' inside the loop"
        )

    def __repr__(self) -> str:
        return f"SymDom({self.array.name}, axis={self.axis})"


def _loop_targets(frame: Any) -> tuple[str, ...] | None:
    """The names the ``for`` running in ``frame`` binds, read off its bytecode.

    A generic point is handed out from inside ``FOR_ITER``, so the calling
    frame's next instructions store the loop variables: one name, or the
    names ``for box, a, b in R.dom`` unpacks the point into
    (:func:`loopty.bytecode.for_targets`). Reading them keeps the inames of
    the term equal to the names in the source, which is what makes a witness
    or a generated loop nest recognizable. Any surprise (a future bytecode
    layout) gives ``None`` and the tracer invents a name.
    """
    try:
        return for_targets(frame.f_code, frame.f_lasti)
    except Exception:  # pragma: no cover - bytecode reading is best effort
        return None


def _tuple_loop_message(dom: SymDom, names: Sequence[str], where: str) -> str | None:
    """Why ``for box, a, b in R.dom`` cannot be the loops it names, or ``None``."""
    spelled = ", ".join(name or "(...)" for name in names)
    domain = _domain_text(dom)
    at = f" at {where}" if where else ""
    if not all(names):
        return (
            f"'for {spelled} in {domain}'{at} unpacks a point into something that "
            "is not a name; a loop nest in one line binds one name per loop, "
            f"'for box, a, b in {dom.array.name}.dom:'"
        )
    left = dom.array.point_rank(dom.prefix) - dom.axis
    if len(names) > left:
        return (
            f"'for {spelled} in {domain}'{at} binds {len(names)} names, and "
            f"{domain} runs over {left} axis{'' if left == 1 else 'es'} of "
            f"{dom.array.name}: one name per axis, outermost first"
        )
    return None


def _open_levels(
    tracer: Tracer, dom: SymDom, names: Sequence[str], owner: Any, frame: Any
) -> list[Var]:
    """Open the loops ``for box, a, b in R.dom`` binds, outermost first.

    The loop over ``box`` runs over ``R.dom``, the one over ``a`` over
    ``R.dom[box]`` and the one over ``b`` over ``R.dom[box, a]``: each is the
    fiber of the one before, as the nested ``for`` statements are.
    """
    variables: list[Var] = []
    fiber = dom
    together = tuple(names)
    for name in names:
        if variables:
            fiber = fiber[variables[-1]]
        variables.append(
            tracer.enter_loop(
                fiber.bound,
                name,
                owner,
                frame,
                constraints=fiber.constraints_for,
                together=together,
            )
        )
    return variables


class _DomIterator:
    """The iterator of a symbolic domain: exactly one generic point.

    Binding happens on the first ``__next__`` and not in ``__iter__``, because
    Python evaluates and calls ``iter`` on a generator expression's outermost
    iterable before ``reduce_sum`` enters binder tracing; binding early would
    put the binder outside the trace that wants it.

    The frame that calls ``__next__`` is the one running the ``for``, whether
    that is the kernel body or a helper it calls, and both calls come from it:
    the first before the target is bound, the second once the body has run.
    What it holds at those two moments is what the tracer compares to find
    state carried across iterations; see :meth:`Tracer.leave_loop`.

    A ``for`` that unpacks the point into several names, ``for box, a, b in
    R.dom:``, opens a loop level for each (:func:`_open_levels`), and the
    second ``__next__`` closes them all, innermost first.
    """

    __slots__ = ("dom", "done", "levels", "loop")

    def __init__(self, dom: SymDom) -> None:
        self.dom = dom
        self.done = False
        self.loop = False
        self.levels = 1

    def __iter__(self) -> _DomIterator:
        return self

    def __next__(self) -> Any:
        from lanky.terms import current_trace

        if self.done:
            tracer = current_tracer()
            if self.loop:
                if tracer is not None:
                    frame = sys._getframe(1)
                    for _level in range(self.levels):
                        tracer.leave_loop(self, frame)
            elif tracer is not None:
                tracer.release(self)
            raise StopIteration
        self.done = True
        frame = sys._getframe(1)
        binder_trace = current_trace()
        if binder_trace is not None:
            # lanky is driving a generator expression: this is a reduction
            # binder, and lanky names it after the source's loop target.
            names = _loop_targets(frame)
            if names is not None and len(names) > 1:
                spelled = ", ".join(names)
                raise TraceError(
                    f"a sum at {_location(frame)} binds {spelled} in one for "
                    "clause, and a sum binds one name per clause: write "
                    f"reduce_sum(... for {names[0]} in {_domain_text(self.dom)} "
                    f"for {names[1]} in ...), one clause per axis"
                )
            tracer = current_tracer()
            if tracer is None:
                return binder_trace.bind(self.dom)
            return tracer.bind(self, binder_trace, self.dom, _location(frame))
        tracer = current_tracer()
        if tracer is None:
            raise TraceError(
                f"cannot iterate {self.dom!r} outside a trace; under plain "
                "python a kernel iterates a real array's .dom"
            )
        caller = frame.f_code.co_name
        if caller in ("<genexpr>", "<listcomp>", "<setcomp>", "<dictcomp>"):
            raise TraceError(
                f"a comprehension over {self.dom!r} is being driven by Python "
                "itself, which cannot see the reduced domain; write "
                "loopty.reduce_sum(... for j in arr.dom[r]) so that the "
                "reduction and its domain are recorded"
            )
        self.loop = True
        names = _loop_targets(frame)
        if names is not None and len(names) > 1:
            refused = _tuple_loop_message(self.dom, names, _location(frame))
            if refused is not None:
                raise TraceError(refused)
            self.levels = len(names)
            return tuple(_open_levels(tracer, self.dom, names, self, frame))
        hint = names[0] if names else None
        return tracer.enter_loop(
            self.dom.bound,
            hint or None,
            self,
            frame,
            constraints=self.dom.constraints_for,
        )


class _PieceIterator:
    """The pieces of a union, walked: ``0``, ``1``, ... as a ``range`` walks them.

    A reduction over them is refused, on the first ``next`` rather than in
    ``__iter__``, for the reason :class:`_DomIterator` binds late: Python calls
    ``iter`` on a generator's outermost iterable before ``reduce_sum`` has
    started tracing its binders.

    ``for p, i, j in U.dom:`` walks the pieces and opens the loops of each
    piece's fiber under the names after the first (:func:`_open_levels`),
    closing them before the next piece.
    """

    __slots__ = ("dom", "left", "names", "open")

    def __init__(self, dom: SymDom, pieces: int) -> None:
        self.dom = dom
        self.left = iter(range(pieces))
        self.names: tuple[str, ...] | None = None
        self.open = 0

    def __iter__(self) -> _PieceIterator:
        return self

    def __next__(self) -> Any:
        from lanky.terms import current_trace

        if current_trace() is not None:
            name = self.dom.array.name
            raise TraceError(
                f"a reduction over the pieces of {name}, {_domain_text(self.dom)}, "
                "adds pieces whose points are different domains, and one "
                "reduction has one domain. Reduce over each piece and add the "
                f"results: reduce_sum(... for i in {name}.dom[0]) + "
                f"reduce_sum(... for i in {name}.dom[1])"
            )
        frame = sys._getframe(1)
        tracer = current_tracer()
        if self.names is None:
            names = _loop_targets(frame) or ("",)
            self.names = names if len(names) > 1 else ()
            if self.names:
                refused = _tuple_loop_message(self.dom, self.names, _location(frame))
                if refused is not None:
                    raise TraceError(refused)
        if tracer is not None:
            for _level in range(self.open):
                tracer.leave_loop(self, frame)
        self.open = 0
        piece = next(self.left)
        if not self.names or tracer is None:
            return piece
        inner = _open_levels(tracer, self.dom[piece], self.names[1:], self, frame)
        self.open = len(inner)
        return (piece, *inner)


class SymArr:
    """A symbolic array: the proxy a kernel body sees while it is traced.

    It has the surface of :class:`loopty.arr.Arr` that a kernel is allowed to
    use: ``.dom`` and ``.dom[i]`` for iteration, subscripting for reads, item
    assignment for writes. Everything else is refused, because the body must be
    the same source that runs on real data and anything a symbolic array cannot
    answer is a question the kernel should not be asking.
    """

    def __init__(self, name: str, arrtype: ArrType, tracer: Tracer) -> None:
        self.name = name
        self.type = arrtype
        self.tracer = tracer

    @property
    def ndim(self) -> int:
        """Number of index axes."""
        return self.type.ndim

    def _loopty_zeros_like(self, frame: Any, dtype: Any = None) -> SymArr:
        if self.type.domain is not None or any(self.type.ragged):
            raise TraceError("kernel-local Arr.zeros_like needs a dense array")
        return self.tracer.temporary(self.type.axes, dtype, frame, like=self)

    def point_rank(self, prefix: Sequence[Any]) -> int:
        """The axes available after choosing a union piece."""
        domain = self.type.domain
        return domain.axes_at(prefix) if isinstance(domain, Union) else self.ndim

    def axis_bound(self, axis: int, prefix: Sequence[Any] = ()) -> Any:
        """The exclusive bound of ``axis``, given the indices of the axes before it.

        A ragged axis names a counts array, and its bound at row ``r`` is
        ``cnt[r]``: the type says where the size comes from, and the index
        expression of the enclosing axis says which row. An axis of a
        polyhedral domain is bounded by its binder's bound at the prefix, and
        the first axis of a union by the number of its pieces.
        """
        domain = self.type.domain
        if isinstance(domain, Union):
            if axis == 0:
                return len(domain.pieces)
            return domain.pieces[prefix[0]].axis_bound(tuple(prefix[1:axis]))
        if domain is not None:
            return domain.axis_bound(tuple(prefix[:axis]))
        size = self.type.axes[axis]
        if not self.type.ragged[axis]:
            return size
        counts = size.name if isinstance(size, prim.Variable) else str(size)
        row = prefix[axis - 1] if axis >= 1 and len(prefix) >= axis else 0
        return prim.Subscript(Var(counts), row)

    @property
    def dom(self) -> SymDom:
        """The iteration domain of the outer axis."""
        self.tracer._check_scoped_live(self.name, _location(sys._getframe(1)))
        return SymDom(self, ())

    def check_domain_index(self, axis: int, index: Any, spelled: str) -> None:
        """Refuse an index of a polyhedral domain's axis that tracing cannot keep.

        The piece of a union is chosen by a Python integer, one of its pieces,
        since each piece is a domain of its own and a statement is over one.
        Other axes take quasi-affine coordinates or a typed integer cell.
        A selected fiber records the cell it reads at entry, and its exact
        constraints are expressed at that value.
        """
        domain = self.type.domain
        if isinstance(domain, Union) and axis == 0:
            if not isinstance(index, int | np.integer) or isinstance(
                index, bool | np.bool_
            ):
                raise TraceError(
                    f"{spelled} chooses a piece of {self.name} by {_shown(index)}, "
                    f"and a piece of the union {domain} is chosen by a Python "
                    f"integer: iterate them with 'for p in {self.name}.dom', or "
                    "write the piece's number"
                )
            if not 0 <= int(index) < len(domain.pieces):
                raise TraceError(
                    f"{spelled} chooses piece {int(index)} of {self.name}, and "
                    f"the union {domain} has {len(domain.pieces)} pieces"
                )
            return
        if isinstance(index, prim.Subscript) and isinstance(
            index.aggregate, prim.Variable
        ):
            from loopty.contract import compiled_storage, truth_sort

            source = self.tracer.array_types.get(index.aggregate.name)
            if source is not None and not truth_sort(source.dtype):
                dtype = compiled_storage(source.dtype)
                if dtype is not None and dtype.kind in "iu":
                    return
        try:
            expr_text(index, None, None)
        except (NonAffine, TypeError):
            raise TraceError(
                f"{spelled} indexes the domain of {self.name} by {_shown(index)}, "
                "which is not quasi-affine, so the point it names is not one isl "
                f"can compare with {domain}. Index an array over a domain by "
                "loop variables, affine expressions of them and the sizes, or "
                "a cell of an integer array"
            ) from None

    def _check_domain_key(self, key: Any, where: str, write: bool) -> None:
        """Refuse a subscript of an array over a domain that names no point."""
        indices = _index_tuple(key)
        spelled = f"{self.name}[{_key_text(key)}]" + (" = ..." if write else "")
        if not indices:
            rank = self.ndim
        else:
            if isinstance(self.type.domain, Union):
                self.check_domain_index(0, indices[0], f"{spelled} at {where}")
            rank = self.point_rank(indices)
        if len(indices) != rank:
            raise TraceError(
                f"{spelled} at {where} gives {len(indices)} indices, and a point "
                f"of {self.type.domain}, the domain of {self.name}, has {rank}"
            )
        for axis, index in enumerate(indices):
            self.check_domain_index(axis, index, f"{spelled} at {where}")

    def __getitem__(self, key: Any) -> Any:
        """Read: build the index expression ``name[...]``, or a view.

        Fewer indices than the array has axes, ``A[i]``, name a row of it, and
        an array of indices, ``u[cell[c]]``, the cells it picks: each is a
        view (:class:`_RowView`, :class:`_GatherView`), an array a kernel
        called from this body takes as a whole one, as numpy's ``A[i]`` and
        ``u[cell[c]]`` are natively. Used as a value, a view is refused as any
        whole array is, with the loop nest to write.
        """
        where = _location(sys._getframe(1))
        self.tracer._check_scoped_live(self.name, where)
        key = _exact_key(key, self.tracer)
        view = self._view_of(key, where)
        if view is not None:
            return view
        self._refuse_whole(key, where, write=False)
        return self._read(_index_tuple(key), where)

    def _view_of(self, key: Any, where: str) -> SymArr | None:
        """The view ``key`` names, or ``None`` when it names one cell or is refused."""
        parts = _index_tuple(key)
        if len(parts) == 1 and isinstance(parts[0], SymArr):
            if self.type.domain is not None:
                return None
            return _GatherView(self, parts[0], where)
        if _whole_key(key) or not 0 < len(parts) < self.point_rank(parts):
            return None
        return _RowView(self, parts, where)

    def _read(self, indices: tuple[Any, ...], where: str) -> Any:
        """The read of the cell at ``indices``, every axis given."""
        self.tracer.refuse_length_index(self.name, indices, where)
        if self.type.domain is not None:
            self._check_domain_key(_key_of(indices), where, write=False)
            if isinstance(self.type.domain, Union):
                indices = self.type.domain.padded(indices)
        return self.tracer.read_cell(_subscript(self.name, indices), where)

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write: record a statement at the caller's file and line."""
        frame = sys._getframe(1)
        where = _location(frame)
        self.tracer._check_scoped_live(self.name, where)
        key = _exact_key(key, self.tracer)
        self._refuse_whole(key, where, write=True)
        self._store(_index_tuple(key), value, where, frame_statement_text(frame))

    def _atomic_update(self, key: Any, op: str, value: Any, frame: Any) -> None:
        """Record an ``atomic_min`` / ``atomic_max`` / ``atomic_or`` update."""
        from lanky.terms import Extremum

        from loopty.contract import native_storage

        where = _location(frame)
        self.tracer._check_scoped_live(self.name, where)
        storage = native_storage(self.type.dtype)
        allowed = (
            ("int32", "int64")
            if op == "or"
            else ("int32", "int64", "float32", "float64")
        )
        if storage is None or storage.name not in allowed:
            raise TraceError(
                f"atomic_{op} at {where} does not support {self.name} of dtype "
                f"{storage or self.type.dtype}; supported dtypes: "
                f"{', '.join(allowed)}"
            )
        if isinstance(value, bool | np.bool_ | complex | np.complexfloating):
            raise TraceError(
                f"atomic_{op} at {where} does not support {type(value).__name__} values"
            )
        if op == "or" and isinstance(value, float | np.floating):
            raise TraceError(
                f"atomic_or at {where} requires an integer value, got "
                f"{type(value).__name__}"
            )
        if op in ("min", "max"):
            val_kind = _extreme_kind(value, self.tracer)
            if val_kind in ("b", "c"):
                given = "truth values" if val_kind == "b" else "complex numbers"
                raise TraceError(
                    f"atomic_{op} at {where} does not support {given}"
                )
        key = _exact_key(key, self.tracer)
        self._refuse_whole(key, where, write=True)
        indices = _index_tuple(key)
        cell_indices = indices
        if self.type.domain is not None:
            self._check_domain_key(_key_of(indices), where, write=False)
            if isinstance(self.type.domain, Union):
                cell_indices = self.type.domain.padded(indices)
        cell = self.tracer.read_cell(_subscript(self.name, cell_indices), where)
        if op in ("min", "max"):
            expr: Any = Extremum(op, (cell, value))
        elif op == "or":
            expr = prim.BitwiseOr((cell, value))
        else:
            raise TraceError(f"unknown atomic operation {op!r}")
        self._store(indices, expr, where, frame_statement_text(frame))

    def _store(
        self, indices: tuple[Any, ...], value: Any, where: str, text: str = ""
    ) -> None:
        """Record the statement that writes ``value`` into the cell at ``indices``.

        ``text`` is the statement as the source writes it, for the messages
        that name it (:attr:`loopty.term.Stmt.text`).
        """
        self.tracer.refuse_length_index(self.name, indices, where)
        key = _key_of(indices)
        if self.type.domain is not None:
            self._check_domain_key(key, where, write=True)
            if isinstance(self.type.domain, Union):
                indices = self.type.domain.padded(indices)
        self._refuse_many_values(key, value, where)
        tracer = self.tracer
        if tracer.inlining and tracer.open_binders:
            label = tracer.inlining[-1][0]
            raise TraceError(
                f"{self.name}[{_key_text(key)}] = ... at {where}, in the kernel "
                f"called as {label}, writes an array inside a sum of the kernel "
                "that called it, and a sum adds values: it has no statements of "
                "its own to run. Call a kernel that writes its arguments as a "
                "statement, outside reduce_sum(...), or have it return the value "
                "it computes"
            )
        expr = lower_reductions(value, tracer, where=where)
        self._refuse_untruthful(key, value, where)
        sorts = {**tracer.params, **tracer.array_types}
        _refuse_bitwise(indices, sorts, where)
        _refuse_bitwise(expr, sorts, where, truth=_holds_truth(self.type.dtype))
        _refuse_arithmetic((indices, expr), sorts, where)
        _refuse_unheld_store(self, expr, where)
        assignee = Access(self.name, indices)
        kind = "accumulate" if _reads_assignee(expr, assignee) else "assign"
        exactness = (
            update_exactness(expr, assignee, tracer.guard(), tracer)
            if kind == "accumulate"
            else None
        )
        tracer.record(
            assignee,
            expr,
            kind,
            where,
            source=value,
            exactness=exactness,
            text=text,
        )

    def _refuse_many_values(self, key: Any, value: Any, where: str) -> None:
        """Refuse a store of many values into one cell.

        A whole array, symbolic or one the body holds, a domain, a list,
        tuple, set or dict, a numpy array with an axis, and a generator each
        hold values where a statement stores one. The trace recorded such a
        value as the statement's right-hand side, a symbolic array where a
        term has a value (#85). Natively numpy refuses it, except into an
        array of ``Bool``, where it stores the truth value Python makes of the
        whole (``[False]`` is ``True``); see :meth:`_many_values_natively`. An
        array is refused as it is when it is used whole on the right of an
        operator, with the loop nest to write.
        """
        cell = f"{self.name}[{_key_text(key)}]"
        if isinstance(value, SymArr):
            raise TraceError(
                _whole_array_message(
                    value,
                    f"{cell} = {value.name}",
                    where,
                    write=False,
                    why=f"stores every cell of it into one cell of {self.name}",
                )
            )
        natively = self._many_values_natively(value)
        if isinstance(value, SymDom):
            text = _domain_text(value)
            raise TraceError(
                f"{cell} = {text} at {where} stores the domain {text}, every "
                f"index of it, into one cell of {self.name}, and {natively}. "
                f"Iterate the domain and store one index in each cell: for j "
                f"in {text}: ... j ..."
            )
        if isinstance(value, Iterator):
            raise TraceError(
                f"{cell} = {_shown(value)} at {where} stores a generator into "
                f"one cell of {self.name}, and {natively}. A generator of terms "
                "is a sum when reduce_sum(...) is around it; otherwise store "
                "one value in each cell"
            )
        if isinstance(value, Arr | list | tuple | set | frozenset | dict) or (
            isinstance(value, np.ndarray) and value.ndim > 0
        ):
            if isinstance(value, Arr):
                what = "an array, every cell of it,"
            elif isinstance(value, set | frozenset | dict):
                what = "a collection of values"
            else:
                what = "a sequence of values"
            raise TraceError(
                f"{cell} = {_shown(value)} at {where} stores {what} into one "
                f"cell of {self.name}, and {natively}. A statement stores one "
                "value in each cell: store each value in a cell of its own, or "
                "index the one you meant"
            )

    def _many_values_natively(self, value: Any) -> str:
        """What the native run does with ``value`` stored into one cell.

        numpy refuses many values for a number: a float cell says "setting an
        array element with a sequence", an integer or complex one cannot
        convert them. A bool cell takes the truth value Python makes of the
        container, so ``[False]`` is stored as ``True`` and ``[]`` as
        ``False``; only a numpy array of more than one value is refused there.
        """
        from loopty.contract import truth_sort

        many = isinstance(value, np.ndarray) and value.size > 1
        if truth_sort(self.type.dtype) and not many:
            return (
                f"natively numpy stores into {self.name}, an array of "
                f"{self.type.dtype}, the truth value of the whole ([False] is "
                "True), which is no value of one cell"
            )
        return "natively numpy refuses it"

    def _refuse_untruthful(self, key: Any, value: Any, where: str) -> None:
        """Refuse a store into an array of ``Bool`` of what is not a truth value.

        Natively such an array is a numpy bool, which stores any value that is
        not zero as ``True``, and compiled it is a byte, into which C converts
        a real by truncating it: ``b[i] = u[i]`` stores ``True`` for ``0.5``
        natively and ``0`` compiled, and ``2`` for ``2.0``, which is no truth
        value at all and reads as one in a guard and not in a comparison. So
        the value has to be one already, in both runs; what counts is
        :func:`_truth_valued`, and the fix named is a comparison.
        """
        from loopty.contract import truth_sort

        if not truth_sort(self.type.dtype):
            return
        judged = prim.ExpressionNode | int | float | complex | np.generic
        if not isinstance(value, judged):
            # A whole array, a container: refused for what it is elsewhere.
            return
        sorts = {**self.tracer.params, **self.tracer.array_types}
        if _truth_valued(value, sorts):
            return
        cell = f"{self.name}[{_key_text(key)}]"
        shown = _shown(value)
        operand = _untruthful_operand(value, sorts)
        if isinstance(value, int | float | complex | np.number):
            fix = f"Store {bool(value)}, the truth value numpy makes of {shown}"
        elif operand is not None:
            fix = (
                f"It is a connective, and its operand {_shown(operand)} is not a "
                "truth value: the trace reads '&', '|' and '~' as 'and', 'or' "
                "and 'not', and natively they are bitwise on an integer. Make "
                f"every operand a truth value ({_compared(_shown(operand))}), "
                "or write a bitwise operation as arithmetic (k % 2 != 0 for the "
                "low bit of an integer k)"
            )
        else:
            fix = (
                f"Store a truth value: a comparison such as {cell} = "
                f"{_compared(shown)}, a connective of truth values (&, |, ~), "
                f"a read of an array of {self.type.dtype}, or True or False"
            )
        raise TraceError(
            f"{cell} = {shown} at {where} stores a value that is not a truth "
            f"value into {self.name}, whose elements are {self.type.dtype}. "
            f"Natively {self.name} is a numpy bool array, which stores any value "
            "that is not zero as True, and compiled it is an array of bytes, "
            "into which C converts a number as it is: 0.5 becomes 0 and 2.0 "
            f"becomes 2. So the two runs would store different things. {fix}"
        )

    def _refuse_whole(self, key: Any, where: str, write: bool) -> None:
        """Refuse a subscript that names more than one cell.

        A slice, an ``...``, a list or an array of indices, or fewer indices
        than the array has axes (``u[t]`` of a two-axis ``u`` is a row) name
        many cells at once, and a statement is one cell per instance. Natively
        numpy would do the operation on all of them; the trace would record one
        statement with a slice for an index, which nothing downstream reads as
        a loop.
        """
        spelled = f"{self.name}[{_key_text(key)}]" + (" = ..." if write else "")
        if _whole_key(key):
            raise TraceError(_whole_array_message(self, spelled, where, write))
        parts = _index_tuple(key)
        given, rank = len(parts), self.point_rank(parts)
        if given < rank:
            raise TraceError(
                _whole_array_message(
                    self,
                    spelled,
                    where,
                    write,
                    why=(
                        f"gives {given} of the {rank} indices of "
                        f"{self.name}, so it names every cell that has them"
                    ),
                )
            )

    def __iter__(self) -> Any:
        """Refuse: iterating an array walks its cells, a whole-array operation."""
        raise TraceError(
            _whole_array_message(
                self,
                f"iterating {self.name} itself",
                _location(sys._getframe(1)),
                write=False,
            )
        )

    def numpy(self) -> Any:
        """Refuse: a symbolic array has no storage to hand over."""
        raise TraceError(
            _whole_array_message(
                self,
                f"{self.name}.numpy()",
                _location(sys._getframe(1)),
                write=False,
                why="asks for the storage of the array, and a traced array has none",
            )
        )

    def __array__(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse: numpy cannot hold a symbolic array."""
        raise TraceError(
            _whole_array_message(self, f"converting {self.name} to numpy", "", False)
        )

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any):
        """Refuse: a numpy ufunc of an array is an operation on all its cells."""
        name = getattr(ufunc, "__name__", "a ufunc")
        raise TraceError(
            _whole_array_message(self, f"numpy.{name} of {self.name}", "", False)
        )

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any):
        """Refuse: a numpy function of an array is an operation on all its cells."""
        name = getattr(func, "__name__", "a function")
        raise TraceError(
            _whole_array_message(self, f"numpy.{name} of {self.name}", "", False)
        )

    def __len__(self) -> int:
        """Refuse: the size is symbolic; iterate ``.dom``."""
        raise TraceError(
            f"len({self.name}) is symbolic while tracing; iterate {self.name}.dom"
        )

    def __bool__(self) -> bool:
        """Refuse: an array is not a truth value."""
        raise TraceError(
            f"the truth value of the symbolic array {self.name} is undefined"
        )

    def __repr__(self) -> str:
        return f"SymArr({self.name}: {self.type})"


class _RowView(SymArr):
    """``A[i]``: the cells of an array of the trace with its leading axes fixed.

    A kernel called from the body (:mod:`loopty.calls`) takes it as a whole
    array of the remaining axes, as numpy's ``A[i]`` is a view of the row
    natively: ``a[k]`` in the callee reads ``A[i, k]``, ``a.dom`` runs over
    the row, and ``a[k] = v`` writes ``A[i, k]``. The row of a ragged array,
    ``val[r]``, has ``cnt[r]`` cells. A row of a constant table is read only,
    as the table is.

    ``base`` is the array of the trace the cells are in, ``prefix`` the
    indices fixed, as the body wrote them, and ``name`` how a message spells
    the view, ``A[i]``.
    """

    def __init__(self, base: SymArr, prefix: tuple[Any, ...], where: str) -> None:
        if isinstance(base, _RowView):
            # a row of a row is a row of the array: T[e][a] is T[e, a]
            prefix = (*base.prefix, *prefix)
            base = base.base
        name = f"{base.name}[{_key_text(_key_of(prefix))}]"
        if base.tracer is not None:
            base.tracer.refuse_length_row(lambda: name, prefix, where)
        domain = base.type.domain
        if domain is None:
            rest = base.ndim - len(prefix)
            axes = tuple(base.axis_bound(len(prefix) + k, prefix) for k in range(rest))
            typ = ArrType(axes=axes, dtype=base.type.dtype, ragged=(False,) * rest)
        else:
            for axis, index in enumerate(prefix):
                base.check_domain_index(axis, index, f"{name} at {where}")
            if isinstance(domain, Union):
                fiber = domain.pieces[prefix[0]].fiber_domain(prefix[1:])
            else:
                fiber = domain.fiber_domain(prefix)
            typ = ArrType(axes=(), dtype=base.type.dtype, ragged=(), domain=fiber)
        super().__init__(name, typ, base.tracer)
        self.base = base
        self.prefix = tuple(prefix)
        self.where = where

    def _read(self, indices: tuple[Any, ...], where: str) -> Any:
        return self.base._read((*self.prefix, *indices), where)

    def _store(
        self, indices: tuple[Any, ...], value: Any, where: str, text: str = ""
    ) -> None:
        if self.base.name in self.tracer.tables:
            raise TraceError(
                f"{self.name}[{_key_text(_key_of(indices))}] = ... at {where} "
                f"writes a row of {self.base.name}, a constant table: its values "
                "are part of the kernel's code, and nothing writes them. Pass an "
                "array the called kernel may write instead"
            )
        self.base._store((*self.prefix, *indices), value, where, text)


class _GatherView(SymArr):
    """``u[cell[c]]``: the cells of an array an array of indices picks.

    As numpy's ``u[cell[c]]`` is natively: an array of the index array's
    axes, followed by the source's own after the first, whose cell ``k`` is
    ``u[cell[c, k]]``. Natively it is a copy, so a kernel called with it
    reads it and does not write it; a write is refused, naming the view.
    """

    def __init__(self, source: SymArr, index: SymArr, where: str) -> None:
        from loopty.contract import integral_sort

        if any(source.type.ragged):
            raise TraceError(
                f"{source.name}[{index.name}] at {where} gathers rows of the ragged "
                f"array {source.name}, which have lengths of their own; gather "
                "from a dense array, or pass the array and the indices"
            )
        if not integral_sort(index.type.dtype):
            raise TraceError(
                f"{source.name}[{index.name}] at {where} indexes {source.name} by "
                f"the elements of {index.name}, which are {index.type.dtype} and "
                "not integers; an index array holds Fin[n], Nat or Int elements"
            )
        tail = tuple(source.type.axes[1:])
        super().__init__(
            f"{source.name}[{index.name}]",
            ArrType(
                axes=(*index.type.axes, *tail),
                dtype=source.type.dtype,
                ragged=(*index.type.ragged, *(False,) * len(tail)),
            ),
            source.tracer,
        )
        self.source = source
        self.index = index
        self.where = where

    def axis_bound(self, axis: int, prefix: Sequence[Any] = ()) -> Any:
        if axis < self.index.ndim:
            return self.index.axis_bound(axis, prefix)
        return self.type.axes[axis]

    def _view_of(self, key: Any, where: str) -> SymArr | None:
        """A part of the gathered cells: ``u[cell][c]`` is ``u[cell[c]]``.

        A row that fixes leading axes of the indices only is the gather by
        that row of the indices, as numpy reads it, and as read only. A part
        that fixes every axis of the indices, ``xy[cell][c, 0]``, is a row of
        this view, which a called kernel is not given (:mod:`loopty.calls`
        names the row of the source to pass instead).
        """
        parts = _index_tuple(key)
        if (
            not _whole_key(key)
            and 0 < len(parts) < self.index.ndim
            and not any(isinstance(part, SymArr) for part in parts)
        ):
            return _GatherView(self.source, _RowView(self.index, parts, where), where)
        return super()._view_of(key, where)

    def _read(self, indices: tuple[Any, ...], where: str) -> Any:
        depth = self.index.ndim
        picked = self.index._read(tuple(indices[:depth]), where)
        return self.source._read((picked, *indices[depth:]), where)

    def _store(
        self, indices: tuple[Any, ...], value: Any, where: str, text: str = ""
    ) -> None:
        raise TraceError(
            f"{self.name}[{_key_text(_key_of(indices))}] = ... at {where} writes "
            f"the cells {self.name} gathers, and natively {self.name} is a copy "
            f"of them, so the write would be lost there and kept compiled. Pass "
            f"{self.source.name} and the indices, and write "
            f"{self.source.name}[...] where the indices say"
        )


#: The index names a message spells a loop nest with, one per axis.
_INDEX_NAMES = ("i", "j", "k", "l")


def _whole_key(key: Any) -> bool:
    """Whether a subscript key names more than one cell per index."""
    parts = key if isinstance(key, tuple) else (key,)
    many = slice | list | np.ndarray | SymArr | SymDom
    return any(part is Ellipsis or isinstance(part, many) for part in parts)


def _holds_truth(sort: Any) -> bool:
    """Whether the native run holds a value of ``sort`` as a numpy bool."""
    from loopty.contract import native_storage

    return native_storage(sort) == np.dtype(np.bool_)


def _truth_valued(value: Any, params: Mapping[str, Any]) -> bool:
    """Whether a value stored into an array of truth values is one in both runs.

    A comparison is, and so is a quantifier. A read of an array whose elements
    are truth values is (:func:`loopty.contract.native_storage` says ``bool``),
    and so is a scalar parameter of such a sort, and ``True`` and ``False``.
    A connective is one when its operands are: ``&``, ``|`` and ``~`` build
    ``and``, ``or`` and ``not`` in the trace, and natively they are logical
    on a bool and bitwise on an integer, so ``k[i] & 1`` of an integer ``k``
    is not a truth value in the native run, whatever the trace records. An
    integer is not one either, ``0`` and ``1`` included; the native run
    refuses to store one into an array of truth values (:class:`_MaskedArr`).
    """
    from lanky.terms import PropositionMixin

    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, prim.LogicalAnd | prim.LogicalOr):
        return all(_truth_valued(child, params) for child in value.children)
    if isinstance(value, prim.LogicalNot):
        return _truth_valued(value.child, params)
    if isinstance(value, prim.Comparison | PropositionMixin):
        return True
    if (
        isinstance(value, prim.Call)
        and isinstance(value.function, prim.Variable)
        and value.function.name == "isfinite"
    ):
        return True
    if isinstance(value, prim.Subscript) and isinstance(value.aggregate, prim.Variable):
        typ = params.get(value.aggregate.name)
        return isinstance(typ, ArrType) and _holds_truth(typ.dtype)
    if isinstance(value, prim.Variable):
        sort = params.get(value.name)
        return sort is not None and not isinstance(sort, ArrType) and _holds_truth(sort)
    return False


def _untruthful_operand(value: Any, params: Mapping[str, Any]) -> Any:
    """The first operand of a connective that is not a truth value, or ``None``.

    ``None`` too when ``value`` is no connective: what is wrong is then the
    value itself.
    """
    if isinstance(value, prim.LogicalAnd | prim.LogicalOr):
        children: tuple[Any, ...] = tuple(value.children)
    elif isinstance(value, prim.LogicalNot):
        children = (value.child,)
    else:
        return None
    for child in children:
        if _truth_valued(child, params):
            continue
        inner = _untruthful_operand(child, params)
        return child if inner is None else inner
    return None


def _connectives(expr: Any) -> Iterator[Any]:
    """Every ``and``, ``or`` and ``not`` in an expression, outermost first.

    Into the bodies of reductions and the indices of subscripts, since a
    connective there is computed natively as anywhere else.
    """
    if isinstance(expr, prim.LogicalAnd | prim.LogicalOr | prim.LogicalNot):
        yield expr
    if isinstance(expr, Reduction):
        yield from _connectives(expr.body)
    elif isinstance(expr, Access):
        yield from _connectives(expr.indices)
    elif isinstance(expr, prim.ExpressionNode):
        for arg in init_args(expr):
            yield from _connectives(arg)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _connectives(item)


def _numpy_valued(expr: Any, params: Mapping[str, Any]) -> bool:
    """Whether the native run computes ``expr`` as a numpy scalar, whatever the call.

    An array's element is one, and so is a scalar of a sort with a native
    storage, which :func:`loopty.contract.native_scalar` makes a numpy scalar
    however the caller passed it (#102); and so is arithmetic, ``^``, ``<<``
    and ``>>`` included, a comparison or a connective with an operand that is
    one. A loop variable, a size and
    a Python literal are Python numbers. Anything else (a sum, which Python's
    ``sum`` makes ``0`` over no terms, a call, a quantifier) is not asked,
    and counts as possibly a Python number.
    """
    from loopty.contract import native_storage

    if isinstance(expr, np.generic):
        return True
    if isinstance(expr, Access):
        return isinstance(params.get(expr.array), ArrType)
    if isinstance(expr, prim.Subscript):
        aggregate = expr.aggregate
        return isinstance(aggregate, prim.Variable) and isinstance(
            params.get(aggregate.name), ArrType
        )
    if isinstance(expr, prim.Variable):
        sort = params.get(expr.name)
        return (
            sort is not None
            and not isinstance(sort, ArrType)
            and native_storage(sort) is not None
        )
    if isinstance(
        expr,
        prim.Sum | prim.Product | prim.BitwiseXor | prim.LogicalAnd | prim.LogicalOr,
    ):
        operands: tuple[Any, ...] = tuple(expr.children)
    elif isinstance(expr, prim.Quotient | prim.FloorDiv | prim.Remainder):
        operands = (expr.numerator, expr.denominator)
    elif isinstance(expr, prim.Power):
        operands = (expr.base, expr.exponent)
    elif isinstance(expr, prim.LeftShift | prim.RightShift):
        operands = (expr.shiftee, expr.shift)
    elif isinstance(expr, prim.Comparison):
        operands = (expr.left, expr.right)
    elif isinstance(expr, prim.LogicalNot):
        operands = (expr.child,)
    else:
        return False
    return any(_numpy_valued(operand, params) for operand in operands)


def _python_nots(expr: Any, params: Mapping[str, Any], truth: bool) -> Iterator[Any]:
    """Every ``~`` of a Python bool whose integer the native run computes with.

    ``~(i > 0)`` of a loop variable is ``~`` of a Python bool natively, which is
    bitwise: ``-2`` or ``-1``. Stored into a cell of an array of truth values,
    the native run refuses that integer (:func:`_refuse_integer_truth`).
    Anywhere else it computes with it: ``x[i] * ~(i > 0)`` is ``-2 * x[i]``
    natively and ``0`` compiled, and ``if ~(i > 0):`` takes either as true.
    ``truth`` says whether ``expr`` is asked as a truth value; a connective
    passes that on to its operands, and anything else asks its operands for a
    number.
    """
    if isinstance(expr, prim.LogicalNot):
        child = expr.child
        if (
            not truth
            and _truth_valued(child, params)
            and not _numpy_valued(child, params)
        ):
            yield expr
        yield from _python_nots(child, params, truth)
    elif isinstance(expr, prim.LogicalAnd | prim.LogicalOr):
        for child in expr.children:
            yield from _python_nots(child, params, truth)
    elif isinstance(expr, Reduction):
        yield from _python_nots(expr.body, params, False)
    elif isinstance(expr, Access):
        yield from _python_nots(expr.indices, params, False)
    elif isinstance(expr, prim.ExpressionNode):
        for arg in init_args(expr):
            yield from _python_nots(arg, params, False)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _python_nots(item, params, truth)


#: The comparison that is the complement of each, for the fix a message names.
_COMPLEMENT = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "==": "!=", "!=": "=="}


def _refuse_bitwise(
    expr: Any, params: Mapping[str, Any], where: str, truth: bool = False
) -> None:
    """Refuse a connective with an operand that is not a truth value, wherever it is.

    lanky builds ``and``, ``or`` and ``not`` for ``&``, ``|`` and ``~``,
    whatever the operands are, so the trace records a connective and the
    compiled kernel computes it logically. Natively Python and numpy compute
    ``&`` and ``|`` bitwise on an integer, and ``~`` too: ``(k[i] & 1) *
    x[i]`` is ``0`` at ``k[i] = 2`` natively, and ``2 and 1``, true, compiled.
    So every operand of a connective has to be a truth value
    (:func:`_truth_valued`), in a stored value, a guard, a sum's body, an
    index (of a read or of the cell written) or a comparison alike, and the
    fix named is a comparison or the arithmetic the bitwise operation stands
    for.

    ``~`` of a comparison passes, since a comparison is a truth value. On a
    comparison of Python ints, such as ``~(i > 0)`` of a loop variable, it is
    bitwise natively all the same. Stored into an array of truth values,
    which ``truth`` says of ``expr``, the native run refuses the integer it
    makes (:func:`_refuse_integer_truth`). Anywhere else, an ``if`` on it
    included, the native run would compute with that integer, so the trace
    refuses it (:func:`_python_nots`), naming the complement as a comparison.
    """
    for node in _connectives(expr):
        operand = _untruthful_operand(node, params)
        if operand is None:
            continue
        shown = _shown(operand)
        raise TraceError(
            f"{_shown(node)} at {where} is a connective, and its operand {shown} "
            "is not a truth value. The trace reads '&', '|' and '~' as 'and', "
            "'or' and 'not', and the compiled kernel computes them so, while "
            "natively they are bitwise on an integer: 2 & 1 is 0 natively and "
            "true compiled, so the two runs would compute different things. Make "
            f"every operand a truth value ({_compared(shown)}), or write a "
            "bitwise operation as the arithmetic it is (k % 2 for k & 1, the "
            "low bit of an integer k)"
        )
    for node in _python_nots(expr, params, truth):
        child = node.child
        complement = "'i <= 0' for '~(i > 0)'"
        if isinstance(child, prim.Comparison) and child.operator in _COMPLEMENT:
            spelled = (
                f"{_shown(child.left)} {_COMPLEMENT[child.operator]} "
                f"{_shown(child.right)}"
            )
            complement = f"'{spelled}' for '~({_shown(child)})'"
        raise TraceError(
            f"{_shown(node)} at {where} is '~' of a truth value the native run "
            "computes as a Python bool, on which '~' is bitwise: ~True is -2 and "
            "~False is -1, while the trace reads it as 'not' and the compiled "
            "kernel computes 0 or 1, so the two runs would compute different "
            f"things with it. Write the complement as a comparison ({complement}, "
            "and '(i <= 0) | (i >= n)' for '~((i > 0) & (i < n))'), or, in an "
            "if, Python's 'not' for '~'"
        )


def _nodes(expr: Any) -> Iterator[Any]:
    """Every node of an expression, outermost first, into sums and subscripts."""
    if isinstance(expr, prim.ExpressionNode | Reduction | Access):
        yield expr
    if isinstance(expr, Reduction):
        yield from _nodes(expr.body)
    elif isinstance(expr, Access):
        yield from _nodes(expr.indices)
    elif isinstance(expr, prim.ExpressionNode):
        for arg in init_args(expr):
            yield from _nodes(arg)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _nodes(item)


#: The bitwise operations, as written. A node is pymbolic's, or lanky's
#: subclass of it, which lanky builds so that a comparison of one is a
#: proposition.
_BITWISE = {prim.BitwiseXor: "^", prim.LeftShift: "<<", prim.RightShift: ">>"}


def _bitwise_symbol(node: Any) -> str:
    """How a bitwise node of :data:`_BITWISE`, or a subclass of one, is written."""
    return next(symbol for kind, symbol in _BITWISE.items() if isinstance(node, kind))


#: The width the compiled run shifts a Python int in: a loop variable, a size
#: or a literal is computed in 64 bits there (:mod:`loopty.promotion`).
_SHIFT_WIDTH = 64


def _all_kinds(native: Any, kinds: str) -> bool:
    """Whether every sample of a native type is a numpy or Python value of ``kinds``."""
    if not native:
        return False
    return all(np.asarray(sample).dtype.kind in kinds for sample in native)


def _numpy_integer(native: Any) -> bool:
    """Whether some sample of a native type is a numpy integer or bool."""
    return bool(native) and any(
        isinstance(sample, np.integer | np.bool_) for sample in native
    )


def _refuse_arithmetic(expr: Any, params: Mapping[str, Any], where: str) -> None:
    """Refuse arithmetic the two runs compute differently, naming what to write.

    The native type of each operation is numpy's, found by doing it on a
    sample of each operand's type (:class:`loopty.promotion.Promotion`).
    These operations are refused, wherever they are (a stored value, a guard,
    a sum's body, a subscript):

    * a sum numpy computes in ``bool``, ``b[i] + c[i]`` of two truth values:
      numpy's ``+`` of two bools is ``or``, and C adds the bytes, so
      ``True + True`` is ``True`` natively and ``2`` compiled (#106);
    * a difference of two truth values, ``b[i] - c[i]``, which numpy refuses
      at every point and C computes (#106); ``1 * b[i] - c[i]`` is not. The
      trace builds a ``-`` the body writes as a
      :class:`~loopty.term.Difference` (#151), and only its last term is
      read as subtracted;
    * a negated truth value, ``-b[i]``, which numpy refuses at every point
      (``The numpy boolean negative ... is not supported``) and C computes
      (#130), alone or added, ``c[i] + -b[i]``. pymbolic builds it as ``-1 *
      b[i]``, so that product is refused too, though numpy computes it, but
      not where it is subtracted, ``1 - b[i]``, which numpy computes;
    * a truth value subtracted, ``k[i] - True``, which numpy computes as the
      integer it is, and pymbolic, whose nodes the terms are, takes no truth
      value as an operand of. The trace keeps it as written
      (:func:`_difference_operator`), so that ``b[i] - True`` of a truth
      value is refused as a difference of two, and this names the integer;
    * a numpy integer to a negative integer power, ``k[i] ** -1``: numpy
      refuses it at every point, and loopy's integer power inverts the base
      into an integer, ``0`` for every base but ``1`` and ``-1`` (#109). A
      Python int to one, a loop variable's, is a float in both runs;
    * ``^``, ``<<`` or ``>>`` with a real or complex operand, which numpy
      refuses and C has no operation for (#107), and a shift of a Python
      int, a loop variable's, by a negative literal, which Python refuses and
      C computes as numpy shifts a numpy integer, or to the left by a literal
      of 64 or more, which Python computes exactly and C in 64 bits, to ``0``;
    * ``//`` or ``%`` with a complex operand, which numpy refuses and C has
      no operation for;
    * ``/``, ``//`` or ``%`` of a Python number, a loop variable's, by a
      literal zero, ``0``, ``0.0`` or ``0j``, which Python refuses and C
      computes as numpy divides a numpy number by zero, to ``0``, ``inf`` or
      ``nan`` (#105). A divisor
      that is zero only at run time is left to the native refusal, as an
      exponent whose sign the trace does not know is;
    * ``^``, ``<<`` or ``>>`` of a ``uint64`` and a signed integer, which
      numpy refuses, since only a real holds both, and C computes in
      ``uint64``;
    * an integer literal beside a numpy integer whose type does not hold
      it: numpy refuses it at every point (``Python integer -1 out of bounds
      for uint64``, NEP 50), and C computes ``u[i] // -1`` (#141) and ``(b[i]
      // c[i]) * 200`` of two truth values, an ``int8`` natively (#122). A
      literal a difference subtracts is refused where its negation is not
      held, and one a sum adds where it is not, as the body wrote it (#151):
      ``u[i] - 1`` is computed and ``u[i] + -1`` refused, and ``k[i] - 2**31``
      of an ``int32`` ``k`` is refused and ``k[i] + -(2**31)`` computed. A
      negation ``-1 * u[i]`` is not refused at all, which numpy computes as
      ``-u[i]``. A
      comparison is not refused: numpy compares such a literal exactly, and
      so does the compiled run (:func:`loopty.promotion._compared`);
    * an integer literal past 64 bits, which the compiled kernel has no
      integer type for, where the operation it stands in is not computed by
      numpy in a real or a ``uint64`` that holds it (#140): ``x[i] * 2**70``
      is written as a double, and ``i + 2**64``, which Python computes
      exactly, is refused, naming ``2.0 ** 64``.

    Arithmetic of loop variables and sizes beside a numpy integer that does
    not hold its value at some point of the loops is refused natively there,
    and by the compiled run where the call's sizes reach such a point
    (:func:`loopty.refusal.refuse_where_native_does`, #153): the trace knows
    no sizes.
    """
    from loopty.promotion import Promotion

    promotion = Promotion.of_sorts(params)
    differences: set[int] = set()
    for node in _nodes(expr):
        if isinstance(node, prim.Sum):
            _refuse_truth_sum(node, promotion, where)
            _refuse_subtracted_truth(node, where)
            differences.update(
                id(child)
                for position, child in enumerate(node.children)
                if subtracted(node, position)
            )
        elif isinstance(node, prim.Product):
            if id(node) not in differences:
                _refuse_truth_negation(node, promotion, where)
        elif isinstance(node, prim.Power):
            _refuse_negative_power(node, promotion, where)
        elif isinstance(node, tuple(_BITWISE)):
            _refuse_bitwise_of_reals(node, promotion, where)
            _refuse_bitwise_of_mixed_signs(node, promotion, where)
            _refuse_python_shift(node, promotion, where)
        elif isinstance(node, prim.FloorDiv | prim.Remainder):
            _refuse_complex_division(node, promotion, where)
            _refuse_division_by_zero(node, promotion, where)
        elif isinstance(node, prim.Quotient):
            _refuse_division_by_zero(node, promotion, where)
        elif isinstance(node, prim.Call):
            _refuse_math_domain(node, promotion, where)
            _refuse_cast_sorts(node, promotion, where)
            _refuse_integer_power_sorts(node, promotion, where)
            refuse_library_operands(node, promotion, where)
        _refuse_unheld_literal(node, promotion, where)
    _refuse_untyped_literals(expr, promotion, where)


def _refuse_math_domain(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse a function of :mod:`loopty.math` numpy computes in half precision.

    numpy computes ``sqrt``, ``log`` and the rest of an integer narrower than
    32 bits in the narrowest floating type that holds it, a ``float16`` for an
    ``int8`` or a truth value, which neither C nor OpenCL C has; a double is
    what ``1.0 *`` the operand asks for.
    """
    from loopty.math import _PUBLIC_NAME
    from loopty.promotion import MATH_FUNCTIONS, _one_dtype

    function = node.function
    if not isinstance(function, prim.Variable) or function.name not in MATH_FUNCTIONS:
        return
    if len(node.parameters) not in (1, 2):
        return
    name = _PUBLIC_NAME.get(function.name, function.name)
    operand_types = [_one_dtype(promotion.types(p)[0]) for p in node.parameters]
    operands = [_written(p) for p in node.parameters]
    shown = f"{name}({', '.join(operands)})"
    if function.name in (
        "bit_and",
        "bit_or",
        "bit_xor",
        "lshift",
        "rshift",
        "popcount",
        "clz",
    ):
        for operand, param, dtype in zip(
            operands, node.parameters, operand_types, strict=True
        ):
            _, compiled = promotion.types(param)
            effective = dtype if dtype is not None else compiled
            if effective is not None and effective.kind not in "iu":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} requires integer "
                    f"operands, not {effective} ({operand})"
                )
        if function.name in ("bit_and", "bit_or", "bit_xor", "lshift", "rshift"):
            samples = [
                sample
                for param in node.parameters
                for sample in promotion.types(param)[0] or ()
                if isinstance(sample, np.integer)
            ]
            unsigned64 = [
                sample
                for sample in samples
                if isinstance(sample, np.unsignedinteger)
                and sample.dtype.itemsize == 8
            ]
            signed = [
                sample for sample in samples if isinstance(sample, np.signedinteger)
            ]
            if unsigned64 and signed:
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} mixes uint64 and "
                    f"signed integer ({signed[0].dtype}); give both operands one sign"
                )
        if function.name in ("lshift", "rshift") and len(node.parameters) == 2:
            shiftee, shift = node.parameters
            if isinstance(shift, int) and not isinstance(shift, bool):
                past = function.name == "lshift" and shift >= _SHIFT_WIDTH
                if shift < 0 or past:
                    native_shiftee = promotion.types(shiftee)[0]
                    if native_shiftee and not _numpy_integer(native_shiftee):
                        raise TraceError(
                            f"{shown} at {where}: shift of a Python int by {shift} "
                            "differs between Python and fixed-width 64-bit compiled "
                            "integers"
                        )
        return
    if function.name in ("floor", "ceil", "rint", "atan2"):
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: numpy.{name} requires real operands; "
                    f"write real({operand}) to use its real part"
                )
    if function.name in ("erf", "erfc", "exp1"):
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} takes a real operand, "
                    f"as the C library's does; write {name}(real({operand})) to "
                    "use its real part"
                )
    if function.name == "exp2":
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.exp2 takes a real operand, "
                    "since neither C nor OpenCL has a complex exp2; write "
                    f"exp({operand} * log(2.0)) for two to a complex power, or "
                    f"exp2(real({operand})) for its real part"
                )
    if function.name == "pow" and len(node.parameters) == 2:
        _refuse_negative_power(prim.Power(*node.parameters), promotion, where)
    result = _one_dtype(promotion.types(node)[0])
    if result is None or result.kind != "f" or result.itemsize > 2:
        return
    scaled = [
        f"1.0 * ({s})" if isinstance(p, prim.Sum) else f"1.0 * {s}"
        for s, p in zip(operands, node.parameters, strict=True)
    ]
    types = " and ".join(_a(dtype) for dtype in operand_types)
    raise TraceError(
        f"{shown} at {where} is a {result} natively, the type numpy computes it "
        f"in for {types}, and the compiled kernel has no {result}; "
        f"write {name}({', '.join(scaled)}) for a double"
    )


def _refuse_cast_sorts(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse casting complex operands to non-complex dtypes in :func:`cast`."""
    from loopty.promotion import _one_dtype

    target = _conversion_dtype(node)
    if target is None or target.kind == "c":
        return
    operand = node.parameters[0]
    operand_dtype = _one_dtype(promotion.types(operand)[0])
    if operand_dtype is not None and operand_dtype.kind == "c":
        written = _written(operand)
        raise TraceError(
            f"cast({written}, {target}) at {where}: cannot cast complex operand "
            f"to {target}; write cast(real({written}), np.{target.name})"
        )


def _refuse_integer_power_sorts(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse ``ipow(x, n)`` of a base that is not real or a power not an integer.

    :func:`loopty.math.ipow` refuses both natively, where it sees the
    values. Traced it sees terms, so the same refusal is made here from the
    operands' types, before a kernel is built whose compiled run would
    compute a power its native run refuses: of an integer base, loopy's
    integer power in the integer's type; of a real exponent, the C library's
    ``pow``.
    """
    from loopty.promotion import _one_dtype

    function = node.function
    if not isinstance(function, prim.Variable) or function.name != "ipow":
        return
    if len(node.parameters) != 2:
        return
    base, power = node.parameters
    shown = f"ipow({_written(base)}, {_written(power)})"
    base_type = _one_dtype(promotion.types(base)[0])
    if base_type is not None and base_type.kind != "f":
        raise TraceError(
            f"{shown} at {where}: loopty.math.ipow takes a real base of a "
            f"floating type, and {_written(base)} is {_a(base_type)}; for an "
            "integer or a complex number, write x ** n"
        )
    power_type = _one_dtype(promotion.types(power)[0])
    if power_type is not None and power_type.kind not in "iu":
        raise TraceError(
            f"{shown} at {where}: loopty.math.ipow takes an integer power, and "
            f"{_written(power)} is {_a(power_type)}; x ** n is the power of a "
            "real exponent"
        )


def _a(dtype: Any) -> str:
    """``an int8``, ``a truth value``: a dtype as a sentence names one."""
    if dtype is None:
        return "its operand"
    if dtype.kind == "b":
        return "a truth value"
    name = str(dtype)
    return f"an {name}" if name[0] in "aeiou" else f"a {name}"


def _negated(expr: Any) -> Any:
    """``t`` of ``-1 * t``, which pymbolic builds ``-t`` as; ``None`` otherwise."""
    if (
        isinstance(expr, prim.Product)
        and not isinstance(expr, ExplicitProduct)
        and len(expr.children) == 2
    ):
        sign, operand = expr.children
        if isinstance(sign, int) and not isinstance(sign, bool) and sign == -1:
            return operand
    return None


def _refuse_truth_sum(node: prim.Sum, promotion: Any, where: str) -> None:
    """Refuse a sum numpy computes as ``or``, or a difference numpy refuses.

    See :func:`_refuse_arithmetic`. Two Python bools, comparisons of loop
    variables, add and subtract as the integers they are in both runs. Only
    the last term of a :class:`~loopty.term.Difference` is subtracted; a
    negated truth value a sum adds is refused as a negation
    (:func:`_refuse_truth_negation`).
    """
    accumulated = promotion.types(node.children[0])[0]
    for position, step in enumerate(promotion.steps(node)):
        left, right = node.children[position], node.children[position + 1]
        subtrahend = _negated(right) if subtracted(node, position + 1) else None
        if subtrahend is not None:
            other = promotion.types(subtrahend)[0]
            if (
                _all_kinds(accumulated, "b")
                and _all_kinds(other, "b")
                and (_numpy_integer(accumulated) or _numpy_integer(other))
            ):
                a, b = _shown(left), _shown(subtrahend)
                raise TraceError(
                    f"{_written(node)} at {where} subtracts truth values: natively "
                    f"{a} and {b} are bools, and numpy refuses '-' of two bools "
                    "('numpy boolean subtract, the `-` operator, is not "
                    "supported'), while the compiled kernel subtracts them as the "
                    "integers 0 and 1, so the compiled run would compute a value "
                    f"where the native one has none. Write '{a} ^ {b}' for "
                    f"'xor', or '1 * {a} - {b}' for a difference"
                )
        accumulated = step.native
        if not _all_kinds(step.native, "b"):
            continue
        a, b = _shown(left), _shown(right)
        raise TraceError(
            f"{_written(node)} at {where} adds truth values: natively {a} and {b} "
            "are bools, and numpy's '+' of two bools is 'or', so True + True is "
            "True, while the compiled kernel adds them as the integers 0 and 1 "
            "and makes 2, so the two runs would compute different things. Write "
            f"'{a} | {b}' for 'or', or '1 * {a} + {b}' for a count"
        )


def _refuse_subtracted_truth(node: prim.Sum, where: str) -> None:
    """Refuse a truth value a difference subtracts, ``k[i] - True``.

    See :func:`_refuse_arithmetic`. pymbolic takes no truth value as an
    operand, and refuses ``k[i] + True`` as the body runs; the trace keeps
    the one a ``-`` subtracts as written, ``-1 * True``, so that
    :func:`_refuse_truth_sum` can refuse ``b[i] - True`` of a truth value
    ``b``, which numpy refuses. Of anything else, numpy subtracts the integer
    the truth value is, and loopy, given ``-1 * True``, failed with a bare
    ``AssertionError``.
    """
    last = len(node.children) - 1
    if not subtracted(node, last):
        return
    value = _negated(node.children[last])
    if not isinstance(value, bool | np.bool_):
        return
    left = _written(node.children[0])
    raise TraceError(
        f"{_written(node)} at {where} subtracts the truth value {value}, which "
        "numpy subtracts as the integer it is, and which pymbolic, whose nodes "
        "a kernel's terms are, takes as no operand of arithmetic, so the "
        f"compiled kernel cannot be built. Write the integer, '{left} - "
        f"{int(value)}', which both runs compute as numpy does"
    )


def _refuse_truth_negation(node: prim.Product, promotion: Any, where: str) -> None:
    """Refuse ``-b[i]`` of a numpy truth value; see :func:`_refuse_arithmetic`.

    A Python bool, a comparison of loop variables, negates as the integer it
    is in both runs.
    """
    negated = _negated(node)
    if negated is None:
        return
    native = promotion.types(negated)[0]
    if not (_all_kinds(native, "b") and _numpy_integer(native)):
        return
    shown = _shown(negated)
    raise TraceError(
        f"{_shown(node)} at {where} negates a truth value: natively {shown} is "
        "a bool, and numpy refuses '-' of a bool ('The numpy boolean negative, "
        "the `-` operator, is not supported'), while the compiled kernel "
        "negates it as the integer 0 or 1, so the compiled run would compute a "
        f"value where the native one has none. Write '~{shown}' for 'not', "
        f"or '-(1 * {shown})' for the integer"
    )


def _refuse_bitwise_of_mixed_signs(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``^``, ``<<`` or ``>>`` of a ``uint64`` and a signed integer.

    See :func:`_refuse_arithmetic`. numpy computes such a pair in double,
    and has no bitwise operation there, while C computes in ``uint64``.
    """
    if isinstance(node, prim.BitwiseXor):
        operands: tuple[Any, ...] = tuple(node.children)
    else:
        operands = (node.shiftee, node.shift)
    samples = [
        sample
        for operand in operands
        for sample in promotion.types(operand)[0] or ()
        if isinstance(sample, np.integer)
    ]
    unsigned = [
        sample
        for sample in samples
        if isinstance(sample, np.unsignedinteger) and sample.dtype.itemsize == 8
    ]
    signed = [sample for sample in samples if isinstance(sample, np.signedinteger)]
    if not unsigned or not signed:
        return
    symbol = _bitwise_symbol(node)
    raise TraceError(
        f"{_shown(node)} at {where} is '{symbol}' of a uint64 and a signed "
        f"integer ({signed[0].dtype}). numpy computes such a pair in double, "
        f"the one type that holds both, and has no bitwise '{symbol}' there, so "
        "it refuses it at every point, while the compiled kernel computes it "
        "in uint64. Give both operands one sign: an array of np.uint64, or of "
        "Int, Nat or np.int64"
    )


def _refuse_unheld_literal(node: Any, promotion: Any, where: str) -> None:
    """Refuse an integer literal beside a numpy integer that does not hold it.

    See :func:`_refuse_arithmetic`. A literal past 64 bits is left to
    :func:`_refuse_untyped_literals`, which names a real.
    """
    from loopty.promotion import _literal_of, _untyped

    if isinstance(node, prim.Sum | prim.Product | prim.BitwiseXor):
        operands: tuple[Any, ...] = tuple(node.children)
    elif isinstance(node, prim.Power):
        operands = (node.base, node.exponent)
    elif isinstance(node, prim.LeftShift | prim.RightShift):
        operands = (node.shiftee, node.shift)
    elif isinstance(node, prim.FloorDiv | prim.Remainder):
        operands = (node.numerator, node.denominator)
    else:
        return
    if _negated(node) is not None:
        return
    accumulated = promotion.types(operands[0])[0]
    steps = promotion.steps(node)
    for position, operand in enumerate(operands[1:], start=1):
        checks = [(_literal_of(operand), accumulated, False)]
        if position == 1:
            checks.append(
                (_literal_of(operands[0]), promotion.types(operand)[0], True)
            )
        for literal, beside, first in checks:
            if literal is None or isinstance(literal, np.generic) or _untyped(literal):
                continue
            # pymbolic builds u - 1 as u + -1: a difference subtracts the
            # negation of the literal it holds, and any other sum adds the
            # literal as the body wrote it (#151).
            minus = not first and subtracted(node, position)
            value = -int(literal) if minus else int(literal)
            unheld = _unheld(value, beside)
            if unheld is None:
                continue
            other = ""
            if (
                isinstance(node, prim.Sum)
                and not first
                and not minus
                and value < 0
                and _unheld(-value, beside) is None
            ):
                # u[i] + -1, whose difference numpy computes in u's type.
                left = _written(node.children[0])
                if isinstance(node.children[0], prim.Sum):
                    left = f"({left})"
                other = (
                    f", or subtract it, '{left} - {-value}', which numpy "
                    f"computes in {unheld}"
                )
            article = "an" if unheld.name.startswith("int") else "a"
            double = " (in double beside a uint64)" if unheld == np.uint64 else ""
            words = f"Python integer {value} out of bounds for {unheld}"
            fix = (
                f"Write the literal as a numpy integer, np.int64({value}), with "
                f"which numpy computes in a type that holds both{double}, as "
                "the compiled run does too"
            )
            if not -(2**63) <= value < 2**63:
                # Past int64, which no np.int64 holds either: numpy's own
                # words are C's, and a real holds it.
                words = "Python int too large to convert to C long"
                fix = (
                    f"Write the literal as a real, {_real_spelling(value)}, "
                    "with which both runs compute alike"
                )
            raise TraceError(
                f"{_written(node)} at {where} computes the integer {value} with "
                f"{article} {unheld} value, whose type does not hold it: numpy "
                f"refuses it at every point ('{words}', NEP 50), while the "
                "compiled kernel computes it in C's type, so the compiled run "
                f"would compute a value where the native one has none. {fix}"
                f"{other}"
            )
        if position - 1 < len(steps):
            accumulated = steps[position - 1].native


def _unheld(value: int, native: Any) -> np.dtype | None:
    """The dtype of a numpy integer sample of ``native`` not holding ``value``.

    numpy computes a truth value beside a Python int in ``int64``, so one
    beside ``b[i] - 2**63`` is refused as an ``int64`` is.
    """
    for sample in native or ():
        dtype = None
        if isinstance(sample, np.integer):
            dtype = sample.dtype
        elif isinstance(sample, np.bool_):
            dtype = np.dtype(np.int64)
        if dtype is not None:
            info = np.iinfo(dtype)
            if not int(info.min) <= value <= int(info.max):
                return dtype
    return None


def _real_spelling(value: int) -> str:
    """An integer as the real a body writes it, ``2.0 ** 63`` or ``1e+19``."""
    exponent = abs(value).bit_length() - 1
    if abs(value) == 2**exponent:
        return f"{'-' if value < 0 else ''}2.0 ** {exponent}"
    return repr(float(value))


def _refuse_unheld_store(array: SymArr, value: Any, where: str) -> None:
    """Refuse a literal stored into an integer array whose type does not hold it.

    numpy converts a Python int stored into an integer array into its dtype,
    and refuses one it does not hold, at every point, an unsigned array's
    included: ``y[i] = 300`` of a ``uint8`` ``y``. The compiled kernel
    converts it as C does, and wraps round. A store of loop arithmetic the
    array's type does not hold at some point is refused when the compiled
    run is asked for, where the sizes are known
    (:func:`loopty.refusal.refuse_where_native_does`, #153), and so is a
    literal on a branch: numpy converts nothing where the branch is not
    taken, and ``if i < 0: y[i] = 300`` stores nothing in either run.
    """
    from loopty.contract import native_storage

    if not isinstance(value, int) or isinstance(value, bool):
        return
    if array.tracer.path_guard() is not None:
        return
    stored = native_storage(array.type.dtype)
    if stored is None or stored.kind not in "iu":
        return
    info = np.iinfo(stored)
    if info.min <= value <= info.max:
        return
    raise TraceError(
        f"the store of {value} into {array.name} at {where} stores a Python int "
        f"into an array of {stored}, whose type does not hold it: numpy "
        f"refuses it at every point ('Python integer {value} out of bounds for "
        f"{stored}'), while the compiled kernel converts it as C does and "
        "wraps round, so the compiled run would store a value where the native "
        f"one has none. Give {array.name} a type that holds it, as an array of "
        f"Int, or store a value inside {stored}"
    )


def _refuse_untyped_literals(expr: Any, promotion: Any, where: str) -> None:
    """Refuse an integer literal past 64 bits that no step writes in a type (#140).

    See :func:`_refuse_arithmetic`. An operand of an operation or comparison
    is written in the type its step gives it
    (:func:`loopty.promotion._beyond`, :func:`loopty.promotion._compared`);
    a literal anywhere else, or one no step converts, has no type the
    compiled kernel can give it.
    """
    from loopty.lower import _untyped_message
    from loopty.promotion import _untyped

    def operands(node: Any) -> tuple[Any, ...] | None:
        if isinstance(node, prim.Sum | prim.Product | prim.BitwiseXor):
            return tuple(node.children)
        if isinstance(node, prim.Power):
            return (node.base, node.exponent)
        if isinstance(node, prim.LeftShift | prim.RightShift):
            return (node.shiftee, node.shift)
        if isinstance(node, prim.Quotient | prim.FloorDiv | prim.Remainder):
            return (node.numerator, node.denominator)
        if isinstance(node, prim.Comparison):
            return (node.left, node.right)
        if (
            isinstance(node, prim.Call)
            and isinstance(node.function, prim.Variable)
            and node.function.name
            in ("bit_and", "bit_or", "bit_xor", "lshift", "rshift")
            and len(node.parameters) == 2
        ):
            return tuple(node.parameters)
        return None

    def converted(node: Any, position: int) -> bool:
        if promotion.subtracts_minimum_int64(node, position):
            return True
        steps = promotion.steps(node)
        if not steps:
            return False
        if position == 0:
            return steps[0].left is not None
        return steps[position - 1].right is not None

    def refuse(value: int) -> None:
        raise TraceError(_untyped_message(value, where))

    def visit(node: Any) -> None:
        if _untyped(node):
            refuse(node)
        children = operands(node)
        if children is not None:
            for position, child in enumerate(children):
                if _untyped(child):
                    if not converted(node, position):
                        refuse(child)
                else:
                    visit(child)
            return
        if isinstance(node, Reduction):
            visit(node.body)
        elif isinstance(node, Access):
            visit(tuple(node.indices))
        elif isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)


def _refuse_negative_power(node: prim.Power, promotion: Any, where: str) -> None:
    """Refuse an integer to a negative power; see :func:`_refuse_arithmetic`."""
    exponent = node.exponent
    if not isinstance(exponent, int | np.integer) or isinstance(exponent, bool):
        return
    if exponent >= 0 or not _numpy_integer(promotion.types(node.base)[0]):
        return
    base = _shown(node.base)
    if not isinstance(node.base, prim.Variable | prim.Subscript | Access):
        base = f"({base})"
    power = base if exponent == -1 else f"{base} ** {-exponent}"
    raise TraceError(
        f"{_shown(node)} at {where} raises an integer to a negative power. "
        "Natively numpy refuses it at every point ('Integers to negative "
        "integer powers are not allowed'), and compiled loopy's integer power "
        "inverts the base into an integer, which is 0 for every base but 1 and "
        f"-1, so the compiled run would compute a value where the native one "
        f"has none. Write '1 / {power}', a real, which both runs compute alike"
    )


def _refuse_bitwise_of_reals(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``^``, ``<<`` or ``>>`` of a real; see :func:`_refuse_arithmetic`."""
    if isinstance(node, prim.BitwiseXor):
        operands: tuple[Any, ...] = tuple(node.children)
    else:
        operands = (node.shiftee, node.shift)
    symbol = _bitwise_symbol(node)
    for operand in operands:
        native, compiled = promotion.types(operand)
        real = _all_kinds(native, "fc") if native else None
        if real is None:
            real = compiled is not None and compiled.kind in "fc"
        if not real:
            continue
        raise TraceError(
            f"{_shown(node)} at {where} is '{symbol}' of {_shown(operand)}, which "
            f"is not an integer. '^', '<<' and '>>' are defined on integers and "
            "truth values only: numpy refuses them on a real natively, and C "
            "has no such operation on one. Compute them on integers, an "
            "array of Nat, Int or Fin[m], or write the arithmetic a shift "
            "stands for (k * 4 for k << 2, k // 2 for k >> 1)"
        )


def _refuse_python_shift(node: Any, promotion: Any, where: str) -> None:
    """Refuse a shift of a Python int that Python computes and C cannot.

    See :func:`_refuse_arithmetic`: a shift by a negative literal, and a left
    shift by a literal of 64 or more. numpy shifts a numpy integer by a
    negative amount as by a huge one, to ``0`` or ``-1``, and past its width
    to ``0``, which the compiled run computes too (:mod:`loopty.operations`);
    Python refuses the first and shifts a Python int exactly.
    """
    if isinstance(node, prim.BitwiseXor):
        return
    shift = node.shift
    if not isinstance(shift, int) or isinstance(shift, bool):
        return
    past = isinstance(node, prim.LeftShift) and shift >= _SHIFT_WIDTH
    if shift >= 0 and not past:
        return
    native = promotion.types(node.shiftee)[0]
    if not native or _numpy_integer(native):
        return
    symbol = _bitwise_symbol(node)
    opposite = ">>" if symbol == "<<" else "<<"
    shiftee = _shown(node.shiftee)
    if not isinstance(node.shiftee, prim.Variable):
        shiftee = f"({shiftee})"
    if past:
        raise TraceError(
            f"{_shown(node)} at {where} shifts past 64 bits. Natively "
            f"{_shown(node.shiftee)} is a Python int, which Python shifts "
            f"exactly, to {shiftee} * 2**{shift}, while the compiled kernel "
            "computes it in 64 bits, where every bit is shifted out, to 0 as "
            "numpy shifts an integer past its width, so the two runs would "
            f"compute different things. Write '{shiftee} * 2.0 ** {shift}' for "
            "the real it stands for"
        )
    raise TraceError(
        f"{_shown(node)} at {where} shifts by a negative amount. Natively "
        f"{_shown(node.shiftee)} is a Python int, and Python refuses a negative "
        "shift count ('negative shift count'), while the compiled kernel "
        "shifts it as numpy shifts an integer by a negative amount, to 0 or -1, "
        "so the compiled run would compute a value where the native one has "
        f"none. Write '{shiftee} {opposite} {-shift}' to shift the other way"
    )


def _refuse_division_by_zero(node: Any, promotion: Any, where: str) -> None:
    """Refuse a Python number divided by a literal zero.

    See :func:`_refuse_arithmetic`. numpy divides a numpy number by zero, to
    ``0`` for integers and to ``inf`` or ``nan`` for reals, with a warning,
    which the compiled run computes too (:mod:`loopty.operations`).
    """
    divisor = node.denominator
    if not isinstance(divisor, int | float | complex):
        return
    if isinstance(divisor, np.generic):
        return
    if divisor != 0:
        return
    native = promotion.types(node.numerator)[0]
    if not native or any(isinstance(sample, np.generic) for sample in native):
        return
    if isinstance(node, prim.FloorDiv):
        symbol = "//"
    elif isinstance(node, prim.Remainder):
        symbol = "%"
    else:
        symbol = "/"
    raise TraceError(
        f"{_shown(node)} at {where} divides by zero. Natively "
        f"{_shown(node.numerator)} is a Python number, and Python refuses "
        f"'{symbol}' by zero (ZeroDivisionError), while the compiled kernel "
        "computes what numpy computes for a numpy number divided by zero, 0, "
        "inf or nan, so the compiled run would compute a value where the "
        "native one has none. Divide by a value that is not zero"
    )


def _refuse_complex_division(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``//`` or ``%`` of a complex value; see :func:`_refuse_arithmetic`."""
    symbol = "//" if isinstance(node, prim.FloorDiv) else "%"
    for operand in (node.numerator, node.denominator):
        native, compiled = promotion.types(operand)
        if native:
            complex_ = any(np.asarray(sample).dtype.kind == "c" for sample in native)
        else:
            complex_ = compiled is not None and compiled.kind == "c"
        if not complex_:
            continue
        raise TraceError(
            f"{_shown(node)} at {where} is '{symbol}' of {_shown(operand)}, which "
            "is complex. numpy refuses '//' and '%' of a complex number natively, "
            "and C has no such operation on one. Compute them on the real and "
            "imaginary parts, which are reals"
        )


def _compared(shown: str) -> str:
    """``u[i] != 0``: the comparison that makes a number a truth value, as written."""
    simple = not any(mark in shown for mark in " +-*/%<>=&|~^(")
    return f"{shown} != 0" if simple else f"({shown}) != 0"


def _key_text(key: Any) -> str:
    """A subscript key the way the body spells it: ``:``, ``1:``, ``i, ...``."""

    def text(part: Any) -> str:
        if part is Ellipsis:
            return "..."
        if isinstance(part, slice):
            ends = [
                "" if end is None else _shown(end) for end in (part.start, part.stop)
            ]
            step = "" if part.step is None else f":{_shown(part.step)}"
            return f"{ends[0]}:{ends[1]}{step}"
        if isinstance(part, np.ndarray):
            return "<array>"
        return _shown(part)

    parts = key if isinstance(key, tuple) else (key,)
    return ", ".join(text(part) for part in parts)


def _whole_array_message(
    array: SymArr, spelled: str, where: str, write: bool, why: str = ""
) -> str:
    """What to say about an operation on a whole array, with the loop nest."""
    indices: list[str] = []
    loops: list[str] = []
    for axis in range(array.ndim):
        index = _INDEX_NAMES[axis] if axis < len(_INDEX_NAMES) else f"i{axis}"
        domain = f"{array.name}.dom" + "".join(f"[{name}]" for name in indices)
        loops.append(f"for {index} in {domain}:")
        indices.append(index)
    cell = f"{array.name}[{', '.join(indices)}]"
    use = f"{cell} = ..." if write else f"... {cell} ..."
    at = f" at {where}" if where else ""
    because = f", and {why}" if why else ""
    return (
        f"{spelled}{at} is an operation on the whole array {array.name}{because}. "
        "A traced kernel records one statement per family of cells, each cell "
        "named by its indices, so an operation on many cells at once has no "
        "statement to be. Write the loop nest and index the array: "
        f"{' '.join(loops)} {use}"
    )


def _refused_operator(symbol: str, side: str) -> Any:
    """A dunder of :class:`SymArr` that refuses the operator ``symbol``."""

    def operation(self: SymArr, *_other: Any) -> Any:
        spelled = {
            "left": f"{self.name} {symbol} ...",
            "right": f"... {symbol} {self.name}",
            "unary": f"{symbol}{self.name}",
            "call": f"{symbol}({self.name})",
        }[side]
        raise TraceError(
            _whole_array_message(
                self, spelled, _location(sys._getframe(1)), write=False
            )
        )

    return operation


for _name, _symbol in (
    ("add", "+"), ("sub", "-"), ("mul", "*"), ("truediv", "/"),
    ("floordiv", "//"), ("mod", "%"), ("pow", "**"), ("matmul", "@"),
    ("and", "&"), ("or", "|"), ("xor", "^"), ("lshift", "<<"), ("rshift", ">>"),
):  # fmt: skip
    setattr(SymArr, f"__{_name}__", _refused_operator(_symbol, "left"))
    setattr(SymArr, f"__r{_name}__", _refused_operator(_symbol, "right"))
for _name, _symbol in (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
    setattr(SymArr, f"__{_name}__", _refused_operator(_symbol, "left"))
for _name, _symbol in (("neg", "-"), ("pos", "+"), ("invert", "~")):
    setattr(SymArr, f"__{_name}__", _refused_operator(_symbol, "unary"))
SymArr.__abs__ = _refused_operator("abs", "call")  # type: ignore[method-assign]
del _name, _symbol


def _reads_assignee(expr: Any, assignee: Access) -> bool:
    """Does the right-hand side read the very cell it writes?

    ``y[r] = y[r] + t`` and ``y[r] += t`` (which Python compiles to the same
    subscript assignment) are read-modify-writes, and the dependence analysis
    wants them recorded as accumulations rather than as an unrelated read and
    write of the same cell.
    """
    for access in accesses_in(expr):
        if access.array == assignee.array and structurally_equal(
            access.indices, assignee.indices
        ):
            return True
    return False


# }}}


# {{{ reductions


def _binder_bound(domain: Any) -> Any:
    """The exclusive bound of one reduction binder's domain."""
    if isinstance(domain, SymDom):
        return domain.bound
    if isinstance(domain, FinType):
        return domain.bound
    raise TraceError(
        f"cannot reduce over {domain!r}: iterate an array's .dom, or Fin[n]"
    )


#: The exactness classes, weakest last. Joining two classes keeps the weaker
#: one, which is what an accumulation of mixed operands is entitled to.
EXACTNESS_ORDER = ("exact", "reassoc", "approx")


def join_exactness(*classes: str) -> str:
    """The weakest of the exactness classes given; ``exact`` if there are none."""
    return max(
        (c for c in classes if c in EXACTNESS_ORDER),
        key=EXACTNESS_ORDER.index,
        default="exact",
    )


def update_operands(expr: Any, assignee: Access, guard: Any) -> tuple[Any, ...] | None:
    """What an update (``+=``, ``-=``, ``|=``, ``atomic_min``/``max``) combines.

    An update is a commutative combination (addition/subtraction, bitwise OR,
    or ``min``/``max``) one operand of which is the cell the statement writes,
    read once (``y[c] - v`` is one, ``v - y[c]`` is not), and none of whose
    other operands reads the array, any cell of it, as neither do the
    statement's guard and the cell's own subscripts. Those other operands are
    returned. ``None`` for any other statement, an assignment or a
    read-modify-write that is no such update (``y[i] = 2 * y[i]``). Whether
    the update commutes is :func:`update_exactness`'s question.
    """
    from lanky.terms import Extremum

    if isinstance(expr, prim.Sum):
        operands = expr.children
        check_subtracted = True
    elif isinstance(expr, prim.BitwiseOr):
        operands = expr.children
        check_subtracted = False
    elif isinstance(expr, Extremum) and expr.function in ("min", "max"):
        operands = expr.arguments
        check_subtracted = False
    else:
        return None
    array = assignee.array

    def is_cell(node: Any) -> bool:
        if not isinstance(node, prim.Subscript | Access):
            return False
        found = accesses_in(node)
        return bool(found) and (
            found[0].array == array
            and structurally_equal(found[0].indices, assignee.indices)
        )

    def reads_array(node: Any) -> bool:
        return any(access.array == array for access in accesses_in(node))

    own = [k for k, operand in enumerate(operands) if is_cell(operand)]
    if len(own) != 1 or (check_subtracted and subtracted(expr, own[0])):
        return None
    added = tuple(operand for k, operand in enumerate(operands) if k != own[0])
    cell = operands[own[0]]
    inside = cell.indices if isinstance(cell, Access) else cell.index
    if (
        any(reads_array(operand) for operand in added)
        or reads_array(inside)
        or (guard is not None and reads_array(guard))
    ):
        return None
    return added


def update_exactness(
    expr: Any, assignee: Access, guard: Any, tracer: Tracer
) -> str | None:
    """The exactness class of an update, ``y[cell[c, j]] += v``, or ``None``.

    An update is what :func:`update_operands` reads: the cell plus values
    that read nothing else of the array. Two instances' updates of one cell
    then commute: each adds its own value, whatever the other has left in
    the cell. The class is the weaker of the array's element sort and the
    value added (:func:`_value_exactness`), as a reduction's is read off
    what it sums: ``approx`` for ``Real``, ``exact`` for an integer added to
    an integral array. An integral array updated by a value that is not
    integral is no update: each partial sum is truncated when it is stored,
    so the order of the updates changes the result by more than any class
    allows, and ``None`` is returned, as it is for any other
    read-modify-write (``y[i] = 2 * y[i]``).
    """
    added = update_operands(expr, assignee, guard)
    if added is None:
        return None
    arrtype = tracer.array_types.get(assignee.array)
    stored = "approx" if arrtype is None else _sort_exactness(arrtype.dtype)
    value = join_exactness(*(_value_exactness(operand, tracer) for operand in added))
    if stored == "exact" and value != "exact":
        return None
    return join_exactness(stored, value)


def reduction_exactness(body: Any, tracer: Tracer) -> str:
    """The exactness class of a reduction, read off what it sums.

    The class is that of the *value* the body computes, joined so that the
    weakest wins: a sum of ``Nat`` is ``exact``, because adding integers in any
    order gives the same integer and a caller asking for ``exact`` is asking
    for exactly those bits; a sum of ``Real`` is ``approx``, because
    floating-point addition is not associative and the result is only ever
    right to a tolerance. ``reassoc`` sits between them and is what a schedule
    *lowers* an accumulation to when it reorders one (see
    :meth:`loopty.schedule.Schedule.realize`), which is why it is not a class a
    trace can invent: the source did not ask for it.

    Arrays are not the only thing a body reads. ``a * x[j]`` with ``a: Real``
    sums floats over an integer ``x``, and so does ``0.1 * j``, which reads no
    array at all; both used to be called ``exact`` because only the element
    sorts of the arrays were joined, and a schedule then refused to reassociate
    a sum that was never exact. :func:`_value_exactness` walks the whole
    expression instead. A body built from integer literals, loop variables and
    integral arrays with ``+``, ``*``, ``//`` and ``%`` is ``exact``.
    """
    return _value_exactness(body, tracer)


def _value_exactness(node: Any, tracer: Tracer) -> str:
    """The exactness class of the value of one expression.

    Integers stay integers under ``+``, ``*``, ``//``, ``%`` and a power with a
    non-negative literal exponent; anything else that can produce a float does
    produce one. So a float or complex literal is ``approx``, and so is true
    division, a power whose exponent could be negative, and a call, whose
    result nothing here knows the sort of, but a conversion into a numpy type,
    ``np.int64(c)``, which is of that type. A comparison or a logical connective
    is a boolean and ``exact``. A name is a scalar parameter, which has its
    sort, or a loop variable or a size, which is an integer. An array read is
    its element sort; its index is an integer by construction and is not a
    contribution. An expression this walk does not know is ``approx``, which
    is the class that claims nothing.
    """
    if isinstance(node, bool | np.bool_ | int | np.integer):
        return "exact"
    if isinstance(node, float | complex | np.floating | np.complexfloating):
        return "approx"
    if isinstance(node, Reduction):
        return node.exactness
    if isinstance(node, Access):
        arrtype = tracer.array_types.get(node.array)
        return "approx" if arrtype is None else _sort_exactness(arrtype.dtype)
    if isinstance(node, prim.Subscript):
        name = getattr(node.aggregate, "name", None)
        arrtype = tracer.array_types.get(name) if name is not None else None
        return "approx" if arrtype is None else _sort_exactness(arrtype.dtype)
    if isinstance(node, prim.Variable):
        if node.name in tracer.array_types:
            return _sort_exactness(tracer.array_types[node.name].dtype)
        if node.name in tracer.params:
            return _sort_exactness(tracer.params[node.name])
        return "exact"
    conversion = _conversion_dtype(node)
    if conversion is not None:
        # A scalar a called kernel is given, converted into its sort's
        # storage, np.int64(c) (loopty.calls): a value of that type.
        return _sort_exactness(conversion)
    if isinstance(node, prim.Quotient | prim.Call):
        return "approx"
    if isinstance(node, prim.Power):
        exponent = node.exponent
        if not (isinstance(exponent, int | np.integer) and exponent >= 0):
            return "approx"
        return _value_exactness(node.base, tracer)
    if isinstance(
        node, prim.Comparison | prim.LogicalAnd | prim.LogicalOr | prim.LogicalNot
    ):
        return "exact"
    if isinstance(node, Masked):
        # The zero of a masked term adds nothing, exactly, in every type.
        return _value_exactness(node.then, tracer)
    if isinstance(node, prim.If):
        return join_exactness(
            _value_exactness(node.then, tracer), _value_exactness(node.else_, tracer)
        )
    if isinstance(
        node,
        prim.Sum
        | prim.Product
        | prim.Min
        | prim.Max
        | prim.BitwiseOr
        | prim.BitwiseAnd
        | prim.BitwiseXor,
    ):
        return join_exactness(
            *(_value_exactness(child, tracer) for child in node.children)
        )
    if isinstance(node, prim.LeftShift | prim.RightShift):
        return join_exactness(
            _value_exactness(node.shiftee, tracer),
            _value_exactness(node.shift, tracer),
        )
    if isinstance(node, prim.BitwiseNot):
        return _value_exactness(node.child, tracer)
    if isinstance(node, prim.FloorDiv | prim.Remainder):
        return join_exactness(
            _value_exactness(node.numerator, tracer),
            _value_exactness(node.denominator, tracer),
        )
    return "approx"


def _conversion_dtype(node: Any) -> np.dtype | None:
    """The dtype ``node`` converts its one operand into, ``np.int64(c)``, or ``None``.

    A called kernel's scalar parameter is given its argument converted into
    the storage of the sort it declares, as its contract converts it natively
    (:meth:`loopty.calls._Inlining.converted`), and the converted value is of
    that type whatever the operand was.
    """
    from loopty.contract import CONVERSIONS

    function = getattr(node, "function", None)
    if isinstance(node, prim.Call) and isinstance(function, prim.Variable):
        if function.name in CONVERSIONS and len(node.parameters) == 1:
            return CONVERSIONS[function.name]
        if (
            function.name == "cast"
            and len(node.parameters) == 2
            and isinstance(node.parameters[1], np.generic)
        ):
            return node.parameters[1].dtype
    return None


def _sort_exactness(dtype: Any) -> str:
    """The exactness class of one element sort, defaulting to ``approx``.

    A Python or numpy scalar type is read by its kind, before lanky is asked:
    lanky calls anything that is not one of its sorts an index type and so
    ``exact``, which is the wrong answer for ``float``. A builtin type arrives
    here from a hand-built term; a kernel annotated ``a: float`` does not pass
    one, because lanky evaluates a postponed annotation's builtin names as free
    names, and such a kernel is refused before it is traced
    (:func:`loopty.term.free_name_sorts`).
    """
    from lanky.prelude import exactness_of

    if isinstance(dtype, np.dtype):
        return "exact" if dtype.kind in "biu" else "approx"
    # By identity: a lanky sort may answer ``==`` with a proposition.
    if dtype is bool or dtype is int:
        return "exact"
    if dtype is float or dtype is complex:
        return "approx"
    if isinstance(dtype, type) and issubclass(dtype, np.generic):
        return "exact" if np.dtype(dtype).kind in "biu" else "approx"
    try:
        return exactness_of(dtype)
    except Exception:  # pragma: no cover - an exotic element type
        return "approx"


def lower_reductions(
    expr: Any,
    tracer: Tracer,
    enclosing: Sequence[tuple[str, Any]] = (),
    outer_guards: Sequence[Any] = (),
    where: str = "",
    captured_lets: list[Any] | None = None,
    seen_lets: set[int] | None = None,
) -> Any:
    """Replace every lanky ``Sum`` in ``expr`` by a :class:`~loopty.term.Reduction`.

    Lanky builds the temporary binder node used by ``reduce_sum``; Loopty gives
    it a domain. The domain's dimensions are the enclosing inames followed by the
    reduction's own, so a ragged reduction bound may mention the row it belongs
    to, and the set is directly comparable with the statement's domain.

    A reduction nested inside another one also runs inside the outer one's
    binders, and the tracer's loop stack does not hold those: they are not
    loops of the statement. ``enclosing`` carries each outer binder with its
    bound, outermost first, and ``outer_guards`` the outer generators' ``if``
    clauses, and both are stated as constraints of the inner domain. The outer
    binders are parameters of that domain rather than dimensions, which keeps
    its dimensions the statement's inames followed by the reduction's own, the
    shape every collector expects. Without them ``i`` in
    ``reduce_sum(reduce_sum(a[i, j] for j in a.dom[i]) for i in a.dom)`` was an
    unconstrained parameter, and ``a[i, j]`` was refuted at ``i = -1``.

    The accumulation's exactness class is derived from what it sums rather than
    fixed; see :func:`reduction_exactness`. It is the tolerance a later
    differential test judges the compiled run by, and the permission a schedule
    needs before it may build a reduction tree.

    A generator's ``if`` clause is a constraint of the domain where isl
    states it, an affine comparison of loop variables, sizes, binders and
    integral scalars. A part it cannot state (one that reads an array,
    compares with ``!=`` or with a ``Real`` scalar) stays in the term, which
    is then :class:`Masked`, ``t if c else 0`` with ``0`` of the term's type,
    and the reduction lists that part as ``unnarrowed``: its domain holds the
    points the part excludes, where the term adds nothing. It used to be
    refused, since dropping it would sum every point the body skips.
    """
    if isinstance(expr, Sum):
        binders = [var.name for var, _domain in expr.binders]
        bound = {*(name for name, _bound in enclosing), *binders}
        unstated = _unstated(expr.guard, tracer, bound)
        inames: list[str] = []
        bounds: list[Any] = []
        # A binder over the fiber of a polyhedral domain is bounded by the
        # domain's constraints at the fiber's prefix, as a loop over it is.
        fibers: list[Any] = []
        for var, domain in expr.binders:
            if isinstance(domain, SymDom):
                fibers.extend(domain.constraints_for(var))
            if is_isl_keyword(var.name):
                at = f" at {where}" if where else ""
                raise TraceError(
                    f"the reduction binder {var.name!r}{at} is named like one of "
                    "isl's keywords, which its reader takes as its own whatever "
                    f"their case ({', '.join(sorted(ISL_KEYWORDS))}): the "
                    "reduction's domain is stated to isl as text, and failed "
                    "with a syntax error. Rename the binder"
                )
            if var.name in tracer.inames:
                raise TraceError(
                    f"the reduction binder {var.name!r} shadows the enclosing "
                    f"loop variable {var.name!r}; rename one of them"
                )
            if any(var.name == name for name, _bound in enclosing):
                raise TraceError(
                    f"the reduction binder {var.name!r} shadows the binder of "
                    "the reduction it is nested in; rename one of them"
                )
            # tracer.integers holds every loop variable so far too, and a
            # binder may reuse the name of a loop that has ended.
            sized = tracer.integers - tracer._inames
            if var.name in sized or var.name in tracer.reflections:
                at = f" at {where}" if where else ""
                raise TraceError(
                    f"the reduction binder {var.name!r}{at} is named like a size "
                    f"or an integer parameter of {tracer.name}, which the "
                    "reduction's domain is stated to isl with as well, and isl "
                    "takes the two for one dimension: a sum by j over Fin[j] "
                    "ranged over 0 <= j < j, no points, and an in-bounds fact "
                    "about it was decided over that empty domain "
                    "(loopty.names). Rename the binder"
                )
            inames.append(var.name)
            bounds.append(_binder_bound(domain))
        inner = (*enclosing, *zip(inames, bounds, strict=True))
        spelled = f"the domain of the reduction over {', '.join(binders)}"
        texts = _domain_texts(fibers, tracer, bound, spelled)
        guards = (*outer_guards, expr.guard, *fibers)
        body = lower_reductions(
            expr.body,
            tracer,
            inner,
            guards,
            where,
            captured_lets=captured_lets,
            seen_lets=seen_lets,
        )
        if unstated:
            body = _masked(body, [part for part, _why in unstated], tracer)
        domain = domain_set(
            (*tracer.inames, *inames),
            (*tracer.bounds, *bounds),
            constraints=(
                *tracer.loop_constraints(),
                *texts,
                *constraints_of(tracer.guard(), tracer),
                *_binder_constraints(enclosing, tracer),
                *(
                    piece
                    for guard in outer_guards
                    for piece in constraints_of(guard, tracer, bound)
                ),
                *constraints_of(expr.guard, tracer, bound),
            ),
            reflections=tracer.reflections,
        )
        loop_domain = None
        if tracer.guard() is not None or expr.guard is not None:
            # Where the sum starts and reads its bounds: the clause is tested
            # after the range is read, so it does not narrow it, and the
            # statement's path is left out too, which only widens where an
            # if lets the sum start (Reduction.loop_domain). An outer
            # generator's clause does narrow it: the inner sum is in its
            # body, which runs only where it holds.
            loop_domain = domain_set(
                (*tracer.inames, *inames),
                (*tracer.bounds, *bounds),
                constraints=(
                    *tracer.loop_constraints(),
                    *texts,
                    *_binder_constraints(enclosing, tracer),
                    *(
                        piece
                        for guard in outer_guards
                        for piece in constraints_of(guard, tracer, bound)
                    ),
                ),
                reflections=tracer.reflections,
            )
        _refuse_clause_lengths(
            expr.guard, domain if loop_domain is None else loop_domain, tracer, where
        )
        op = _reduction_op(expr)
        if op != "sum":
            outer = _extreme_checked(
                expr,
                op,
                body,
                unstated,
                domain,
                bounds,
                tracer,
                constraints=(
                    *tracer.loop_constraints(),
                    *constraints_of(tracer.guard(), tracer),
                    *_binder_constraints(enclosing, tracer),
                    *(
                        piece
                        for guard in outer_guards
                        for piece in constraints_of(guard, tracer, bound)
                    ),
                ),
                where=where,
            )
            result: Any = Reduction(
                op,
                tuple(inames),
                domain,
                body,
                "exact",
                loop_domain=loop_domain,
                outer=outer,
                clause=expr.guard,
            )
        else:
            acc_dtype = getattr(expr, "acc_dtype", None)
            exactness = reduction_exactness(body, tracer)
            if acc_dtype is not None:
                from loopty.contract import compiled_storage

                target_dt = compiled_storage(acc_dtype)
                if target_dt is not None and target_dt.kind in "fc":
                    exactness = "approx"
            result = Reduction(
                "sum",
                tuple(inames),
                domain,
                body,
                exactness,
                loop_domain=loop_domain,
                unnarrowed=tuple((_shown(part), why) for part, why in unstated),
                clause=expr.guard,
                dtype=acc_dtype,
            )
        if (
            captured_lets is not None
            and tracer.lets
            and tracer.lets.get(id(expr)) is expr
            and (seen_lets is None or id(expr) not in seen_lets)
        ):
            if seen_lets is not None:
                seen_lets.add(id(expr))
            captured_lets.append(result)
        return result
    if isinstance(expr, prim.ExpressionNode):
        result = type(expr)(
            *(
                lower_reductions(
                    arg,
                    tracer,
                    enclosing,
                    outer_guards,
                    where,
                    captured_lets,
                    seen_lets,
                )
                for arg in init_args(expr)
            )
        )
        if (
            captured_lets is not None
            and tracer.lets
            and tracer.lets.get(id(expr)) is expr
            and (seen_lets is None or id(expr) not in seen_lets)
        ):
            if seen_lets is not None:
                seen_lets.add(id(expr))
            captured_lets.append(result)
        return result
    if isinstance(expr, tuple):
        return tuple(
            lower_reductions(
                item,
                tracer,
                enclosing,
                outer_guards,
                where,
                captured_lets,
                seen_lets,
            )
            for item in expr
        )
    return expr


def _reduction_op(expr: Any) -> str:
    """The operation of a lanky ``Sum`` being lowered: ``"sum"``, or an extreme's."""
    from loopty.reduction import Extreme

    return expr.op if isinstance(expr, Extreme) else "sum"


def _extreme_checked(
    expr: Any,
    op: str,
    body: Any,
    unstated: Sequence[tuple[Any, str]],
    domain: isl.Set,
    bounds: Sequence[Any],
    tracer: Tracer,
    constraints: Sequence[str],
    where: str,
) -> isl.Set:
    """The instances a ``reduce_max`` or ``reduce_min`` is taken at, or a refusal.

    Three things a sum has and a maximum has not are refused here, each with
    the fix. Terms that are truth values or complex numbers: a maximum needs
    an order. A generator clause isl cannot state, one that reads an array:
    a sum keeps it in its term as ``t if c else 0``, and a maximum has no such
    zero. And an instance of the statement at which the domain has no point,
    which isl finds as the instances of the enclosing loops (``outer``, the
    set returned) less the projection of the reduction's domain onto them;
    the sizes are not negative there, as a call checks. A maximum of nothing
    has no value, and loopy's would be the ``-inf`` it starts from.
    """
    word = {
        "max": "maximum",
        "min": "minimum",
        "argmin": "argmin",
        "argmax": "argmax",
    }[op]
    name = op if op in ("argmin", "argmax") else f"reduce_{op}"
    binders = [var.name for var, _ in expr.binders]
    spelled = ", ".join(
        f"{var.name} in {_extreme_domain(domain_of)}" for var, domain_of in expr.binders
    )
    if expr.guard is not None:
        spelled += f" if {_shown(expr.guard)}"
    at = f" at {where}" if where else ""
    called = f"{name}({_shown(expr.body)} for {spelled}){at}"
    kind = _extreme_kind(body, tracer)
    if kind in ("b", "c"):
        given = "truth values" if kind == "b" else "complex numbers"
        raise TraceError(
            f"{called} takes the {word} of {given}: complex numbers have no "
            "order, and the largest of truth values is any(...). Take it of "
            "integers or real numbers"
        )
    if unstated:
        parts = " and ".join(_shown(part) for part, _why in unstated)
        why = unstated[0][1]
        raise TraceError(
            f"{called} keeps only the terms where {parts}, which {why}, so its "
            f"domain cannot say which terms it has; a sum adds 0 for the others, "
            f"and a {word} has no such term. State the condition with loop "
            "variables and sizes, or give the terms it leaves out a value no "
            "other term passes, with where(...) from loopty.math"
        )
    outer = domain_set(
        tuple(tracer.inames),
        tuple(tracer.bounds),
        constraints=tuple(constraints),
        reflections=tracer.reflections,
    )
    if not tracer.finishing:
        # A run records the statement before its path is known; it is asked
        # when the term is built, under the path (Tracer.joined).
        return outer
    count = len(tracer.inames)
    reached = domain.project_out(isl.dim_type.set, count, len(binders))
    reached = reached.align_params(outer.get_space())
    outer = outer.align_params(reached.get_space())
    empty = _sizes_not_negative(outer.subtract(reached), tracer)
    if not empty.is_empty():
        point = _point_text(empty)
        keep = "if ...:"
        if len(expr.binders) == 1:
            (_var, over), = expr.binders
            if isinstance(over, SymDom):
                keep = f"if {_domain_text(over)}.size > 0:"
            elif isinstance(over, FinType):
                keep = f"if {_shown(over.bound)} > 0:"
        raise TraceError(
            f"{called} has no term at {point}: the domain of the {word} is empty "
            f"there, and a {word} of nothing has no value. Keep the statement "
            f"where the domain has a point, under an if that says so ({keep}), "
            f"or take the {word} over a domain that has a point at every instance"
        )
    return outer


def _extreme_domain(domain: Any) -> str:
    """A reduction binder's domain as a message writes it: ``Fin[n]``, ``x.dom``."""
    if isinstance(domain, SymDom):
        return _domain_text(domain)
    if isinstance(domain, FinType):
        return f"Fin[{_shown(domain.bound)}]"
    return _shown(domain)


def _extreme_kind(body: Any, tracer: Tracer) -> str | None:
    """``"b"``, ``"c"``, or another dtype kind of what a maximum takes, if known."""
    from loopty.promotion import Promotion

    promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
    try:
        native = promotion.types(body)[0]
    except Exception:  # noqa: BLE001 - a term promotion cannot type is not refused
        return None
    if not native:
        return None
    kinds = {np.asarray(sample).dtype.kind for sample in native}
    for kind in ("c", "b"):
        if kind in kinds:
            return kind
    return kinds.pop() if len(kinds) == 1 else None


def _sizes_not_negative(found: isl.Set, tracer: Tracer) -> isl.Set:
    """``found`` where every size of the kernel's arrays is at least zero."""
    sizes: set[str] = set()
    for typ in tracer.array_types.values():
        for term in getattr(typ, "shape_terms", ()):
            sizes |= {
                node.name
                for node in _nodes(term)
                if isinstance(node, prim.Variable)
            }
    for position in range(found.dim(isl.dim_type.param)):
        if found.get_dim_name(isl.dim_type.param, position) in sizes:
            found = found.lower_bound_val(isl.dim_type.param, position, 0)
    return found


def _point_text(found: isl.Set) -> str:
    """A point of ``found`` as a message gives it: ``i = 0, n = 0``.

    The point is sampled where every parameter is at least zero if there is
    one, so that a message names a count of zero rather than of minus one.
    """
    nonnegative = found
    for position in range(found.dim(isl.dim_type.param)):
        nonnegative = nonnegative.lower_bound_val(isl.dim_type.param, position, 0)
    point = (nonnegative if not nonnegative.is_empty() else found).sample_point()
    parts = []
    for kind in (isl.dim_type.set, isl.dim_type.param):
        for position in range(found.dim(kind)):
            name = found.get_dim_name(kind, position)
            value = point.get_coordinate_val(kind, position).to_python()
            parts.append(f"{name} = {value}")
    return ", ".join(parts) if parts else "every instance"


def _masked(body: Any, parts: Sequence[Any], tracer: Tracer) -> Any:
    """``body`` where every one of ``parts`` holds, and zero elsewhere.

    ``parts`` are the conjuncts of a generator's ``if`` clause its sum's
    domain cannot state, in the order the clause asks them. The zero is of
    the term's type (:func:`_zero_of`), so the select has the type the term
    has and the sum accumulates in it, as natively. A clause that is the
    constant ``False`` keeps no point, and the term is that zero.
    """
    zero = _zero_of(body, tracer)
    if any(part is False or isinstance(part, np.bool_) and not part for part in parts):
        return zero
    condition = parts[0] if len(parts) == 1 else prim.LogicalAnd(tuple(parts))
    return Masked(condition, body, zero)


def _zero_of(body: Any, tracer: Tracer) -> Any:
    """A zero of the type numpy computes ``body`` in, for a masked term.

    A numpy scalar of the term's dtype, ``np.float32(0)`` of a ``float32``
    term, or a Python number of a Python number's kind (a binder's ``int``,
    a literal's ``float``), which numpy and loopy give the type of what it
    meets, as they give the term's. ``0`` where the type is not one.
    """
    from loopty.promotion import Promotion

    promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
    try:
        native = promotion.types(body)[0]
    except Exception:  # noqa: BLE001 - a term promotion cannot type adds int 0
        native = None
    if not native or len(native) != 1:
        return 0
    (sample,) = native
    return type(sample)(0)


def _binder_constraints(
    enclosing: Sequence[tuple[str, Any]], tracer: Tracer
) -> tuple[str, ...]:
    """``0 <= i < bound`` for each enclosing reduction binder, as isl text.

    Rendered through the tracer's reflection table, so that a ragged outer bound
    such as ``cnt[r]`` is the same parameter here as in every other set about
    the term.
    """
    reflected: dict[str, Any] = {}
    return tuple(
        f"0 <= {name} < {expr_text(bound, None, reflected, tracer.reflections)}"
        for name, bound in enclosing
    )


def accesses_in(expr: Any, into_reductions: bool = True) -> tuple[Access, ...]:
    """Every array reference in an expression, as :class:`~loopty.term.Access`.

    Reads are ordinary pymbolic subscripts while the body runs, so that the
    arithmetic around them is pymbolic's and needs no translation; this is the
    reading of them as footprints. An indirection contributes twice, once for
    the outer array and once for the index array, because both cells are read.

    ``into_reductions`` says whether to descend into a reduction's body. A
    footprint or an in-bounds obligation about an access inside a reduction is
    stated over the *reduction's* domain, so the caller that needs that domain
    walks the reduction itself; see :func:`loopty.flow.statement_accesses`.

    An explicit :class:`~loopty.term.Access` inside an expression is recognized
    too. The tracer never builds one there, but a term written by hand may, and
    this is the collector every rule now goes through.
    """
    out: list[Access] = []

    def walk(node: Any) -> None:
        if isinstance(node, prim.Subscript):
            if isinstance(node.aggregate, prim.Variable):
                out.append(Access(node.aggregate.name, _index_tuple(node.index)))
            walk(node.index)
            return
        if isinstance(node, Access):
            out.append(node)
            walk(node.indices)
            return
        if isinstance(node, Reduction):
            if into_reductions:
                walk(node.body)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                walk(arg)
            return
        if isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return tuple(out)


def reductions_in(expr: Any) -> tuple[Reduction, ...]:
    """Every reduction in an expression, outermost first.

    A reduction carries its own domain, so the rules that need one (in-bounds
    inside the reduction, the exactness class of the accumulation) find it here
    rather than re-deriving the reduced iteration space.
    """
    out: list[Reduction] = []

    def walk(node: Any) -> None:
        if isinstance(node, Reduction):
            out.append(node)
            walk(node.body)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                walk(arg)
            return
        if isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return tuple(out)


# }}}


# {{{ the native run's views, and when


def _refuse_integer_truth(dtype: np.dtype, value: Any, frame: Any) -> None:
    """Refuse to store an integer into a bool array.

    The trace reads ``~``, ``&`` and ``|`` as ``not``, ``and`` and ``or``, and
    natively they are bitwise on an integer and on a Python bool: ``~(i > 0)``
    of a loop variable is ``-2`` or ``-1``, which a bool array stores as
    ``True`` at every point, while the compiled kernel stores ``False`` where
    ``i > 0``. A bool array is what holds an array of ``Bool`` natively
    (:func:`loopty.contract.native_storage`), so an integer arriving at one
    is a value the two runs disagree about, or a constant ``0`` or ``1`` that
    is spelled ``False`` or ``True`` everywhere else.

    The native view knows the array's dtype and not its declared sort, so
    this holds of every bool array, one of a numpy ``np.bool_`` sort too. That
    is wider than the trace's rule (:meth:`SymArr._refuse_untruthful`), which
    leaves such a sort alone because C's conversion into its ``bool`` is
    numpy's: ``b[i] = k[i]`` of an integer ``k`` would agree, and is refused
    here, naming ``k != 0``, while ``~(i > 0)`` would not.
    """
    if dtype == np.bool_ and _integer(value):
        raise TraceError(_integer_store_message(value, _location(frame)))


def _integer_store_message(value: Any, where: str) -> str:
    """What to say about an integer stored into an array of truth values."""
    at = f" at {where}" if where else ""
    return (
        f"the value stored{at} into an array of truth values is the integer "
        f"{int(value)}, not a truth value. Python's '~' is bitwise on an int "
        "and on a bool: ~True is -2 and ~False is -1, and a bool array stores "
        "both as True, so '~(i > 0)' on a loop variable is True at every point "
        "when the body runs natively, while the traced term reads it as 'not' "
        "and the compiled kernel stores False where i > 0. '&' and '|' with an "
        "integer operand are bitwise in the same way. Store a comparison "
        "('i <= 0' for '~(i > 0)', and 'k != 0' for an integer k), or True or "
        "False."
    )


#: An observer for the writes of one native ledger sample, including nested calls.
_native_write: ContextVar[Callable[[np.ndarray], None] | None] = ContextVar(
    "loopty_native_write", default=None
)


class _MaskedArr(Arr):
    """An :class:`~loopty.arr.Arr` sharing its buffers: the native run's view.

    The name is from when it masked the writes of a ``when`` block; what is
    left is the rest of the native run's contract with the compiled one.
    """

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write; an integer written into a bool array is refused.

        See :func:`_refuse_integer_truth`.
        """
        _refuse_integer_truth(self.numpy().dtype, value, sys._getframe(1))
        super().__setitem__(key, value)
        if (observe := _native_write.get()) is not None:
            observe(self.numpy())

    def __getitem__(self, key: Any) -> Any:
        """Read, in the dtype :func:`read_elements_as` gave the view, if any.

        Fewer indices than the array has axes, ``A[i]``, read a row, and an
        array of indices, ``u[cell[c]]``, the cells it picks; each is what
        the trace reads as a view (:class:`_RowView`, :class:`_GatherView`),
        an :class:`~loopty.arr.Arr` with a ``.dom``, so that a kernel the body
        calls takes it as an array: the row shares the buffer, and its writes
        land in it; the gathered cells are a copy, which nothing can write.
        """
        if isinstance(key, Arr):
            key = key.numpy()
        value = super().__getitem__(key)
        parts = key if isinstance(key, tuple) else (key,)
        sliced = any(part is Ellipsis or isinstance(part, slice) for part in parts)
        if isinstance(value, np.ndarray) and not sliced:
            gathered = isinstance(key, np.ndarray) or (
                isinstance(key, tuple)
                and any(isinstance(part, np.ndarray) for part in key)
            )
            if gathered:
                value = value.copy()
                value.flags.writeable = False
            return _MaskedArr(value)
        read_in = self.__dict__.get("_read_in")
        if isinstance(value, Arr):
            view = mask_writes(value)
            if read_in is not None:
                read_elements_as(view, read_in)
            return view
        if read_in is not None and isinstance(value, np.generic):
            return read_in.type(value)
        return value


def read_elements_as(view: Any, dtype: np.dtype) -> None:
    """Have the native view ``view`` read each element as a ``dtype`` scalar.

    The native run writes into a written array as the caller gave it, and
    reads each element in the dtype the compiled run computes with: an
    ``int32`` array of ``Fin[m]`` is read as ``int64``
    (:meth:`loopty.kernel.Kernel._storage_copies`, #121). A read of more
    than one element, a row, is left as it is.
    """
    if isinstance(view, _MaskedArr):
        view._read_in = np.dtype(dtype)


class _MaskedArray(np.ndarray):
    """A numpy view whose writes are those of :class:`_MaskedArr`."""

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write; an integer written into a bool array is refused."""
        _refuse_integer_truth(self.dtype, value, sys._getframe(1))
        super().__setitem__(key, value)
        if (observe := _native_write.get()) is not None:
            observe(self)


def mask_writes(value: Any) -> Any:
    """Wrap an argument in the native run's view of it.

    The wrapper shares the buffers of what it wraps, so the native run writes
    through to the caller's array. A bare ``ndarray`` gets a ``.dom`` by it,
    and an integer stored into a bool array is refused
    (:func:`_refuse_integer_truth`).
    """
    if isinstance(value, Arr):
        # Every field is shared: the buffers, a declared layout a ragged view
        # reads through, and the domain and storage of an array over one.
        return value._shared(_MaskedArr)
    if isinstance(value, np.ndarray):
        return value.view(_MaskedArray)
    return value


def _integer(value: Any) -> bool:
    """Whether ``value`` is a Python or numpy integer that is not a bool."""
    return isinstance(value, int | np.integer) and not isinstance(
        value, bool | np.bool_
    )


#: ``with when(a < 2):``, or ``with loopty.when(a < 2) as guard:`` or ``when``
#: imported under another name, read off a source line for the ``if`` to
#: write in its place.
_WHEN_LINE = re.compile(r"^(\s*)with\s+([\w.]+)\((.*)\)(?:\s+as\s+\w+)?\s*:")


def _when_message(frame: Any) -> str:
    """What to write in place of ``with when(...)``, read off the source.

    The ``if`` with the condition the line guards by, and an ``else`` for the
    ``with when(...)`` block right after it, if there is one.
    """
    import linecache

    filename = frame.f_code.co_filename
    line = frame.f_lineno
    where = _location(frame)
    lines = linecache.getlines(filename)
    found = _WHEN_LINE.match(lines[line - 1]) if 0 < line <= len(lines) else None
    if found is None:
        condition, other = "condition", None
    else:
        indent, called = len(found.group(1)), found.group(2)
        condition = found.group(3).strip()
        other = None
        for later in lines[line:]:
            if not later.strip():
                continue
            depth = len(later) - len(later.lstrip())
            if depth > indent:
                continue
            following = _WHEN_LINE.match(later)
            if (
                depth == indent
                and following is not None
                and following.group(2) == called
            ):
                other = following.group(3).strip()
            break
    if other is None:
        shape = f"    if {condition}:\n        ..."
        after = ""
    else:
        shape = f"    if {condition}:\n        ...\n    else:\n        ..."
        after = (
            f" The else is the block under 'with when({other}):', where it holds "
            f"wherever {condition} does not; write 'elif {other}:' where it does "
            "not."
        )
    return (
        f"'with when({condition}):' at {where} is loopty 0.3's guard, which "
        "loopty 0.4 removed: a kernel body branches with Python's own if, elif "
        "and else (and, or, not and 'a if c else b' too), which the trace runs "
        "once per branch, recording each statement under its branch's "
        f"condition. Write\n\n{shape}\n\n" + after.lstrip()
    ).rstrip()


class when:  # noqa: N801 - the name loopty 0.3 gave its guard
    """Removed in loopty 0.4: a kernel body branches with a plain ``if``.

    ``with when(a < 2):`` guarded the writes of a block: it ran the block
    whatever the condition said and masked its writes natively. A body
    branches with Python's own ``if``, ``elif`` and ``else`` now, which the
    trace runs once per branch (:mod:`loopty.trace`), so using ``when``
    raises a :class:`TraceError` that shows the ``if`` to write in its place,
    natively and traced alike.
    """

    def __init__(self, *_condition: Any, **_given: Any) -> None:
        raise TraceError(_when_message(sys._getframe(1)))


# }}}


# {{{ building the term


def _isl_keyword_message(kernel: str, names: Sequence[str]) -> str:
    """Why sizes or integral scalars named like isl's keywords are refused."""
    listed = ", ".join(names)
    return (
        f"{kernel} names sizes or integral scalars as isl's keywords: {listed}. "
        "loopty states every loop's domain, and every guard on the loops, to "
        "isl as text, whose reader takes exists, and, or, implies, not, infty, "
        "infinity, nan, min, max, rat, true, false, ceild, floord, mod, ceil "
        "and floor as its own whatever their case, and fails on such a name "
        "with a syntax error. Rename them in the kernel (a size in its "
        "annotations, a scalar in its signature); a loop variable of such a "
        "name is renamed in the term"
    )


def _axis_size(axis: Any) -> Any:
    """The size term of one written axis (``Fin[n]``, an int, or a term)."""
    if isinstance(axis, FinType):
        return axis.bound
    if isinstance(axis, int | prim.ExpressionNode):
        return axis
    bound = getattr(axis, "bound", None)
    if bound is not None:
        return bound
    raise TraceError(f"not an index type: {axis!r}")


def _builtin_name(value: Any) -> str | None:
    """The name of Python's builtin that an annotation read as ``value``, if any.

    lanky reads ``abs``, ``all``, ``any``, ``max``, ``min`` and ``sum`` in an
    annotation as its own terms (``lanky.terms.BUILTIN_OVERRIDES``), so a
    size spelled ``max`` arrives as lanky's ``max`` and not as a name.
    """
    try:
        from lanky.terms import BUILTIN_OVERRIDES
    except ImportError:  # a lanky without them
        return None
    for builtin, meant in BUILTIN_OVERRIDES.items():
        if value is meant:
            return builtin
    return None


def _is_dim(value: Any) -> bool:
    """Whether ``value`` is a ``lanky.Dim`` symbolic dimension token."""
    return _DIM_TYPE is not None and isinstance(value, _DIM_TYPE)


def _normalize_dim(expr: Any) -> Any:
    """Lower ``Dim(name)`` tokens to plain ``Var(name)`` inside traced types."""
    if _DIM_TYPE is None:
        return expr
    if isinstance(expr, _DIM_TYPE):
        return Var(expr.name)
    if isinstance(expr, FinType):
        new_bound = _normalize_dim(expr.bound)
        if new_bound is not expr.bound:
            return type(expr)(new_bound)
        return expr
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        new_args = tuple(
            tuple(_normalize_dim(item) for item in arg)
            if isinstance(arg, tuple)
            else _normalize_dim(arg)
            for arg in args
        )
        changed = any(
            (
                len(na) != len(a)
                or any(x is not y for x, y in zip(na, a, strict=True))
                if isinstance(a, tuple) and isinstance(na, tuple)
                else na is not a
            )
            for na, a in zip(new_args, args, strict=True)
        )
        if changed:
            return type(expr)(*new_args)
    return expr


def _ragged_spec(axis: Any) -> RaggedSpec | None:
    """Return a :class:`~loopty.arr.RaggedSpec` when ``axis`` writes ``Ragged[...]``."""
    if axis is Ragged:
        return RaggedSpec(family=None, explicit=False)
    if isinstance(axis, RaggedSpec):
        return axis
    return None


def _ragged_family_name(
    spec: RaggedSpec,
    parameters: Mapping[str, Any],
    param_name: str,
) -> tuple[str, str | None]:
    """Resolve ``spec`` to ``(family_name, explicit_offsets_param_or_None)``.

    For ``Ragged`` (anonymous), creates a synthetic non-parameter family name
    unique to ``param_name``. For ``Ragged("csr")`` and ``Ragged["csr"]``
    (``explicit=False``), always uses a count-free
    synthetic family (never binding to an explicit offsets parameter, avoiding
    any parameter-name or isl-keyword collision deterministically). For
    ``Ragged[starts]`` (``explicit=True``) where ``starts`` IS an array
    parameter, uses a deterministic synthetic family name paired with explicit
    offsets ``starts``; when ``starts`` is not an array parameter, uses it as a
    count-free family.
    """
    if spec.family is None:
        base = f"ragged_{param_name or 'rows'}"
        while base in parameters or is_isl_keyword(base):
            base = f"{base}_"
        return base, None
    if spec.explicit and isinstance(parameters.get(spec.family), ArrSpec):
        base = f"ragged_{spec.family}"
        while base in parameters or is_isl_keyword(base):
            base = f"{base}_"
        return base, spec.family
    family = spec.family
    if family in parameters or is_isl_keyword(family):
        family = f"ragged_{family}"
        while family in parameters or is_isl_keyword(family):
            family = f"{family}_"
    return family, None


def explicit_ragged_offsets(
    parameters: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    """Explicit ``(family, offsets_param)`` pairs declared via ``Ragged[starts]``."""
    out: dict[str, str] = {}
    for pname, ann in parameters.items():
        if not isinstance(ann, ArrSpec):
            continue
        for axis in ann.axes:
            spec = _ragged_spec(axis)
            if spec is None:
                continue
            family, explicit = _ragged_family_name(spec, parameters, pname)
            if explicit is not None:
                out.setdefault(family, explicit)
    return tuple(out.items())


def array_type(
    spec: ArrSpec, parameters: Mapping[str, Any], name: str = ""
) -> ArrType:
    """Read an ``Arr[...]`` annotation as an :class:`~loopty.term.ArrType`.

    An axis after the first whose size is a bare name that is *also* an array
    parameter of this kernel is ragged: writing ``val: Arr[Fin[n], Fin[cnt],
    Real]`` next to ``cnt: Arr[Fin[n], Nat]`` says that row ``r`` of ``val`` has
    ``cnt[r]`` entries, which is the dependent sum spelled point-free. Writing
    ``val: Arr[Fin[n], Ragged, Real]``, ``Ragged("family")``,
    ``Ragged["family"]``, or ``Ragged[starts]``
    declares a count-free CSR ragged axis whose row lengths come from the
    offsets directly. Any other symbolic size is an ordinary size parameter,
    uniform across rows.

    A polyhedral domain, ``Where[...]``, ``Sigma[...]`` or a sum of pieces
    (:mod:`loopty.domain`), may be a factor beside dense axes. The type keeps the
    combined index set in ``domain``.
    """
    if _is_dim(spec.dtype):
        at = f" of {name}" if name else ""
        raise TypeError(
            f"the type{at}, {spec!r}, uses Dim({spec.dtype.name!r}) as an element "
            f"sort; write Fin[{spec.dtype.name}] for an index element type or Real"
        )
    if spec.dtype is Ragged or isinstance(spec.dtype, RaggedSpec):
        at = f" of {name}" if name else ""
        raise TraceError(
            f"the type{at}, {spec!r}, uses {spec.dtype!r} as an element sort; "
            "write Arr[Fin[n], Ragged, Real] with an element sort last"
        )
    dtype = _normalize_dim(spec.dtype)
    if any(isinstance(axis, Polyhedron | Union | SumType) for axis in spec.axes):
        at = f" of {name}" if name else ""
        try:
            domain = index_domain(spec.axes)
        except TypeError as exc:
            raise TraceError(f"the type{at}, {spec!r}: {exc}") from exc
        return ArrType((), dtype, (), domain, spec.layout)
    axes_list: list[Any] = []
    ragged: list[bool] = []
    for position, axis in enumerate(spec.axes):
        rspec = _ragged_spec(axis)
        if rspec is not None:
            family, explicit = _ragged_family_name(rspec, parameters, name)
            if explicit is not None:
                off_spec = parameters[explicit]
                if len(off_spec.axes) != 1:
                    at = f" of {name}" if name else ""
                    raise TraceError(
                        f"the type{at}, {spec!r}, uses {explicit} as row offsets, "
                        f"which has {len(off_spec.axes)} axes: CSR offsets are "
                        "one-dimensional"
                    )
            axes_list.append(Var(family))
            ragged.append(True)
            continue
        size = _normalize_dim(_axis_size(axis))
        if not isinstance(size, int | np.integer | prim.ExpressionNode):
            at = f" of {name}" if name else ""
            builtin = _builtin_name(size)
            if builtin is not None:
                raise TraceError(
                    f"the type{at} has the size {builtin}, which is neither a "
                    f"name nor a number: an annotation reads {builtin} as "
                    "Python's own, as it reads abs, all, any, max, min and sum. "
                    "Rename the size"
                )
            raise TraceError(
                f"the type{at}, {spec!r}, has the size {size!r}, which is "
                "neither a name nor a number: the annotation reads a name that "
                "the kernel's module or Python already gives a meaning (abs, "
                "all, any, max, min, sum, or a function, a class or a module "
                "the file defines or imports) as that meaning. Rename the size"
            )
        axes_list.append(size)
        named = isinstance(size, prim.Variable) and size.name in parameters
        counts = parameters.get(size.name) if named else None
        ragged.append(
            bool(position >= 1 and named and isinstance(counts, ArrSpec))
        )
    axes = tuple(axes_list)
    _refuse_unbuilt_ragged(spec, axes, ragged, parameters, name)
    return ArrType(axes=axes, dtype=dtype, ragged=tuple(ragged))


def _refuse_unbuilt_ragged(
    spec: ArrSpec,
    axes: Sequence[Any],
    ragged: Sequence[bool],
    parameters: Mapping[str, Any],
    name: str,
) -> None:
    """Refuse a ragged type that no array is built as and nothing lowers.

    A ragged array is a row axis and a fiber, ``val: Arr[Fin[n], Fin[cnt],
    Real]`` beside ``cnt: Arr[Fin[n], Nat]``, or ``val: Arr[Fin[n], Ragged,
    Real]``: :meth:`loopty.arr.Arr.ragged` builds one, and lowering indexes it
    as ``val[off[r] + j]``. Any other shape, a fiber after two dense axes, a
    dense axis after the fiber, or counts of two axes, has no layout either
    of them knows, and the typing rules stated facts about one anyway: the
    start of a row read through the inner index alone (#112). So it is
    refused here, with the limit lowering states, before any fact is.
    """
    if not any(ragged):
        return
    at = f" of {name}" if name else ""
    axis = list(ragged).index(True)
    if len(axes) != 2 or axis != 1 or sum(ragged) != 1:
        raise TraceError(
            f"the type{at}, {spec!r}, is ragged in axis {axis} of {len(axes)}: "
            "only a two-axis ragged array (row, fiber) is built and lowered "
            "today, as Arr.ragged builds it, so write the array as one, such "
            "as Arr[Fin[n], Fin[cnt], Real] beside cnt: Arr[Fin[n], Nat] or "
            "Arr[Fin[n], Ragged, Real], and index the rows of any other axis by hand"
        )
    counts_name = axes[axis].name
    counts = parameters.get(counts_name)
    if isinstance(counts, ArrSpec) and len(counts.axes) != 1:
        raise TraceError(
            f"the type{at}, {spec!r}, has the rows counted by {counts_name}, "
            f"which has {len(counts.axes)} axes: a ragged array's counts are "
            "one count per row, an array of one axis, as Arr.ragged takes them"
        )


def _free_size_names(axes: Sequence[Any]) -> set[str]:
    """Names occurring in axis sizes."""
    out: set[str] = set()
    for axis in axes:
        if isinstance(axis, prim.Variable):
            out.add(axis.name)
        elif isinstance(axis, prim.ExpressionNode):
            for arg in init_args(axis):
                out |= _free_size_names([arg])
        elif isinstance(axis, tuple | list):
            out |= _free_size_names(axis)
    return out


# {{{ differences as the body writes them


#: Guards :data:`_SUBTRACTING_BODIES` and the wrapping of lanky's ``-``.
_SUBTRACTION_LOCK = threading.Lock()

#: How many bodies are being traced, in every thread. lanky's ``-`` is wrapped
#: while it is not zero (:func:`_writing_differences`).
_SUBTRACTING_BODIES = 0

#: What ``SymbolicMixin`` held under each name the wrapping replaces, in its
#: own namespace, to put back.
_SUBTRACTION_SAVED: dict[str, Any] = {}

#: lanky's own ``__sub__`` and ``__rsub__``, as the wrapping found them: what
#: a thread outside every traced body is answered by. Kept once the wrapping
#: is undone, since a thread may be inside a call of it as it is.
_SUBTRACTION_OWN: dict[str, Any] = {}

#: How many traced bodies deep the current thread is.
_SUBTRACTING = threading.local()

#: The operators the wrapping replaces: ``a - b`` and ``a - term`` of a number.
_SUBTRACTIONS = ("__sub__", "__rsub__")


def _difference_operator(name: str) -> Callable[[Any, Any], Any]:
    """lanky's ``name``, answering a :class:`~loopty.term.Difference` in a body.

    lanky builds ``a - b`` as pymbolic does, ``a + -1 * b``, which is the sum
    ``a + -b`` builds (#151). Inside a body being traced in this thread the
    sum is marked as the difference it was written as; anywhere else lanky's
    own answer is returned as it is.

    A numpy scalar or a truth value subtracted is kept as written, behind a
    product with ``-1``, where pymbolic negates it: ``-np.uint8(3)`` is
    ``np.uint8(253)``, which C would add, and ``-True`` is ``-1``, of which
    numpy's ``b[i] - True`` of a truth value ``b`` is no difference.
    """

    def operation(self: Any, other: Any) -> Any:
        inside = getattr(_SUBTRACTING, "depth", 0)
        if inside and name == "__sub__" and isinstance(other, bool | np.generic):
            from lanky.terms import Product

            return Difference((self, Product((-1, other))))
        if inside and isinstance(other, bool | np.bool_):
            _refuse_bool_operand(name, self, other, sys._getframe(1))
        result = _SUBTRACTION_OWN[name](self, other)
        if (
            inside
            and isinstance(result, prim.Sum)
            and not isinstance(result, Difference)
        ):
            return Difference(tuple(result.children))
        return result

    operation.__name__ = name
    operation.__qualname__ = f"_difference_operator.{name}"
    return operation


def _refuse_bool_operand(name: str, term: Any, truth: Any, frame: Any) -> None:
    """Name the integer spelling when pymbolic refuses a literal bool."""
    symbol = "+" if "add" in name else "-" if "sub" in name else "*"
    first = name.startswith("__r")
    value = str(bool(truth))
    operand = _shown(term)
    source = f"{value} {symbol} {operand}" if first else f"{operand} {symbol} {value}"
    fixed = (
        f"{int(truth)} {symbol} {operand}"
        if first else f"{operand} {symbol} {int(truth)}"
    )
    raise TraceError(
        f"{source} at {_location(frame)} uses the truth value {value} in arithmetic. "
        f"Write '{fixed}' to use the integer {int(truth)}"
    )


def _written_operator(name: str) -> Callable[..., Any]:
    """Retain a written product by -1 and diagnose literal bool operands."""
    from lanky.terms import Product

    def operation(self: Any, *operands: Any) -> Any:
        if getattr(_SUBTRACTING, "depth", 0):
            if name == "__neg__":
                # Pymbolic implements unary minus by calling __rmul__(-1).
                return Product((-1, self))
            (other,) = operands
            if isinstance(other, bool | np.bool_):
                _refuse_bool_operand(name, self, other, sys._getframe(1))
            if "mul" in name and isinstance(other, int | np.integer) and other == -1:
                children = (other, self) if name == "__rmul__" else (self, other)
                return ExplicitProduct(children)
        return _SUBTRACTION_OWN[name](self, *operands)

    return operation


_DIFFERENCE_OPERATORS = {
    **{name: _difference_operator(name) for name in _SUBTRACTIONS},
    **{
        name: _written_operator(name)
        for name in ("__add__", "__radd__", "__mul__", "__rmul__", "__neg__")
    },
}


@property
def _array_priority(self: Any) -> float:
    """Let numpy scalars defer to a traced term's reflected operator (#167)."""
    if getattr(_SUBTRACTING, "depth", 0):
        # An ndarray has priority 0 and a numpy scalar has a lower priority.
        # Its object loop would unbox the scalar before calling our operator.
        return 0.0
    raise AttributeError("__array_priority__")


def _numpy_member(name: str, function: str) -> property:
    """A scalar NumPy object-loop method or complex part of a traced value."""
    def member(value: Any) -> Any:
        if not getattr(_SUBTRACTING, "depth", 0):
            raise AttributeError(name)
        from loopty.math import _applied

        if name in ("real", "imag"):
            return _applied(function, value)
        return functools.partial(_applied, function, value)

    return property(member)


_NUMPY_MEMBERS = {
    name: _numpy_member(name, function) for name, function in _NUMPY_NAMES.items()
}


@contextlib.contextmanager
def _writing_differences() -> Iterator[None]:
    """Build every ``-`` a body writes as a :class:`~loopty.term.Difference`.

    lanky's terms do not tell ``a - b`` from ``a + -b``, nor ``u - 1`` from
    ``u + -1``, and numpy computes them otherwise (#151), so :func:`trace`
    runs the body inside this: ``SymbolicMixin.__sub__`` and ``__rsub__``
    are wrapped while the first body in the process is traced and put back
    when the last one is done, an exception included, under a lock, and the
    wrapping marks a difference only in a thread inside a traced body, as
    :func:`loopty.isl_reading.declining` installs loopty's readings in loopy.
    A ``-`` lanky evaluates anywhere else, an annotation or a theorem
    included, is lanky's own.

    Inside the body a term also takes precedence over a numpy scalar on its
    left, so its reflected operator receives the scalar with its dtype.
    """
    global _SUBTRACTING_BODIES
    from lanky.terms import SymbolicMixin

    with _SUBTRACTION_LOCK:
        if _SUBTRACTING_BODIES == 0:
            if not hasattr(SymbolicMixin, "__array_priority__"):
                SymbolicMixin.__array_priority__ = _array_priority
            for name, member in _NUMPY_MEMBERS.items():
                if not hasattr(SymbolicMixin, name):
                    setattr(SymbolicMixin, name, member)
            for name, wrapped in _DIFFERENCE_OPERATORS.items():
                _SUBTRACTION_SAVED[name] = vars(SymbolicMixin).get(name)
                own = getattr(SymbolicMixin, name)
                if own is not wrapped:
                    _SUBTRACTION_OWN[name] = own
                setattr(SymbolicMixin, name, wrapped)
        _SUBTRACTING_BODIES += 1
    _SUBTRACTING.depth = getattr(_SUBTRACTING, "depth", 0) + 1
    try:
        yield
    finally:
        _SUBTRACTING.depth -= 1
        with _SUBTRACTION_LOCK:
            _SUBTRACTING_BODIES -= 1
            if _SUBTRACTING_BODIES == 0:
                if vars(SymbolicMixin).get("__array_priority__") is _array_priority:
                    del SymbolicMixin.__array_priority__
                for name, member in _NUMPY_MEMBERS.items():
                    if vars(SymbolicMixin).get(name) is member:
                        delattr(SymbolicMixin, name)
                for name, wrapped in _DIFFERENCE_OPERATORS.items():
                    saved = _SUBTRACTION_SAVED.pop(name, None)
                    if vars(SymbolicMixin).get(name) is not wrapped:
                        # Something else replaced it meanwhile; leave it so.
                        continue
                    if saved is None:
                        delattr(SymbolicMixin, name)
                    else:
                        setattr(SymbolicMixin, name, saved)


# }}}


# {{{ branches as the body writes them


#: Guards :data:`_BRANCHING_BODIES` and the wrapping of lanky's truth values.
_BRANCHING_LOCK = threading.Lock()

#: How many bodies are being traced, in every thread; the truth values are
#: wrapped while it is not zero (:func:`_answering_branches`).
_BRANCHING_BODIES = 0

#: What each class held under ``__bool__`` before the wrapping, to put back,
#: and lanky's own ``__bool__`` of each, which anything outside a body asks.
_TRUTH_SAVED: dict[str, Any] = {}
_TRUTH_OWN: dict[str, Any] = {}

#: How many traced bodies deep the current thread is.
_BRANCHING = threading.local()


class _FrameOut:
    """``sys`` as lanky's own ``__bool__`` sees it when a wrapper calls it.

    lanky tells who asked for a truth value by ``sys._getframe(1)``, the frame
    that called ``__bool__``: the ``if`` clause of the generator it traces
    for a sum is answered by recording a guard, and anything else is refused
    (``SymbolicBoolError``). Called from :func:`_proposition_truth`, that
    frame is the wrapper's, and the clause of every sum in a traced body was
    refused. This ``sys`` answers a frame past the wrapper, the one that
    asked it, and is ``sys`` in every other respect.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(sys, name)

    @staticmethod
    def _getframe(depth: int = 0) -> Any:
        # 0 is this function's frame and 1 lanky's __bool__; past that, the
        # wrapper's frame is skipped.
        return sys._getframe(depth + 2 if depth >= 1 else 1)


def _as_asked(own: Any) -> Any:
    """lanky's ``__bool__`` ``own``, seeing the frame that asked the wrapper.

    A copy of the function whose module ``sys`` is :class:`_FrameOut`, with
    the same code, closure (``super()`` reads its class there) and defaults.
    Anything but a Python function is returned as it is.
    """
    if not isinstance(own, FunctionType):
        return own
    names = dict(own.__globals__)
    names["sys"] = _FrameOut()
    copy = FunctionType(
        own.__code__, names, own.__name__, own.__defaults__, own.__closure__
    )
    copy.__kwdefaults__ = own.__kwdefaults__
    copy.__qualname__ = own.__qualname__
    return copy


def _deciding() -> Tracer | None:
    """The tracer that answers a truth value asked now, or ``None``.

    The innermost trace's, in the thread running its body. Inside a
    generator lanky drives for a sum, the question may be the generator's
    ``if`` clause, which is lanky's to record as the sum's condition, or
    anything else, which is the tracer's to follow both ways: the caller
    tells them apart (:func:`_decides_in_sum`).
    """
    if not getattr(_BRANCHING, "depth", 0):
        return None
    tracer = current_tracer()
    if tracer is None or tracer.thread != threading.get_ident():
        return None
    return tracer


def _if_clause_question() -> Callable[[Any, Any], bool] | None:
    """lanky's ``asked_by_if_clause``, where the lanky installed has it.

    It tells the generator's ``if`` clause from every other truth value its
    code asks for. A lanky without it answers only the clause, and refuses
    the rest; so does the trace then (:func:`_branch_in_sum_message`).
    """
    import lanky.terms

    return getattr(lanky.terms, "asked_by_if_clause", None)


def _decides_in_sum(frame: Any, prop: Any) -> bool:
    """Whether the tracer answers ``prop``, asked by ``frame``, as a branch.

    Outside a generator lanky traces for a sum, every truth value the body
    asks is a branch. Inside one, the generator's ``if`` clause is lanky's
    (the sum's condition), and any other question, a conditional expression
    in the term, ``not``, ``min`` of two terms, an ``if`` in a helper the term
    calls, is a branch where lanky can tell the two apart; where it cannot,
    it is lanky's, which refuses it.
    """
    from lanky.terms import current_trace

    if current_trace() is None:
        return True
    asked = _if_clause_question()
    return asked is not None and not asked(frame, prop)


def _asked_by_body(frame: Any, tracer: Tracer) -> bool:
    """Whether ``frame`` runs the kernel's code, the body's or a helper's.

    A library's code (pymbolic's, lanky's, loopty's own) asking a term for
    its truth is answered as lanky answers it; only the body branches. A
    builtin the body calls, ``min`` or ``any``, has no frame of its own and
    asks in the body's.
    """
    module = frame.f_globals.get("__name__")
    return not _library(
        module if isinstance(module, str) else None,
        frame.f_code.co_filename,
        tracer.own,
    )


def _proposition_truth(self: Any) -> bool:
    """The truth value of a proposition: a branch, asked by a traced body."""
    tracer = _deciding()
    if tracer is not None:
        frame = sys._getframe(1)
        if _asked_by_body(frame, tracer) and _decides_in_sum(frame, self):
            _refuse_numpy_choice(frame, self, tracer)
            return tracer.decide(self, frame)
    return _TRUTH_OWN["proposition"](self)


#: The numpy functions whose value, of two integers of one dtype, is one of
#: them as it is, so that the branch the trace takes on their comparison
#: computes what numpy does.
_NUMPY_CHOICES = {
    np.maximum: ("max", "fmax"),
    np.minimum: ("min", "fmin"),
    np.fmax: ("max", "fmax"),
    np.fmin: ("min", "fmin"),
}


def _refuse_numpy_choice(frame: Any, prop: Any, tracer: Tracer) -> None:
    """Refuse a truth value numpy's code asks of a traced comparison, where it differs.

    ``numpy.maximum(s, t)`` of two terms runs numpy's loop over objects,
    which compares them and returns one, and the trace follows the
    comparison both ways, taking ``s`` on one path and ``t`` on the other,
    each in its own type. numpy's value is in the dtype of the two, int16
    for an ``np.int8`` ``s`` and an ``np.int16`` ``t``, so ``maximum(s, t) +
    1`` added in int16 natively and in int8 traced, where ``s + 1`` wraps
    at ``s = 127`` (and a float NaN is numpy's answer, where the comparison
    takes the other operand). The function the body calls is read off its
    bytecode (:func:`loopty.bytecode.called_function`). The comparison is
    followed only where numpy's value is one operand unchanged: maximum,
    minimum, fmax or fmin of two numpy integers of one dtype. Any other
    numpy function, and a call the bytecode does not show, is refused here,
    with the spelling that keeps numpy's type (:func:`loopty.math.fmax`) or
    each operand's own (Python's ``max``). A builtin such as ``max`` or
    ``min`` returns an operand as it is natively too, and is followed.
    """
    called = called_function(frame)
    if called is None:
        return
    where = _location(frame)
    if called is UNKNOWN_CALL:
        raise TraceError(
            f"the comparison {_shown(prop)!r} at {where} is asked for its truth "
            "value by a function the body calls, and the trace cannot read "
            "which function that is from the call. Call the function by its "
            "name (max(a, b), loopty.math.fmax(a, b)), or write the "
            "comparison as an if"
        )
    if not _numpy_callable(called):
        return
    from loopty.promotion import Promotion

    name = getattr(called, "__name__", repr(called))
    choice = _NUMPY_CHOICES.get(called)
    operands = (
        (prop.left, prop.right) if isinstance(prop, prim.Comparison) else ()
    )
    if choice is not None and len(operands) == 2:
        promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
        samples = [promotion.types(operand)[0] or () for operand in operands]
        dtypes = {
            sample.dtype if isinstance(sample, np.integer) else None
            for found in samples
            for sample in found
        }
        if len(dtypes) == 1 and None not in dtypes and all(samples):
            return  # numpy's value is one operand, in the dtype it has
    if choice is None:
        raise TraceError(
            f"numpy.{name} at {where} compares the traced value "
            f"{_shown(prop)!r} in numpy's own code, and the trace cannot "
            f"follow it: numpy.{name} computes its value in numpy's type of "
            "its operands, which a branch of the trace does not keep. Write "
            "the choice as an if, or with loopty.math.where"
        )
    python, library = choice
    a, b = [_written(operand) for operand in operands] if operands else ["a", "b"]
    raise TraceError(
        f"numpy.{name}({a}, {b}) at {where} is computed by numpy in the type "
        f"of the two, and the trace would take {a} or {b} each in its own "
        f"type: numpy.{name}(s, t) + 1 of an int8 s and an int16 t adds in "
        "int16 natively, and would add in int8 traced, which wraps at s = 127 "
        f"(and for floats numpy.{name} keeps a NaN). Write "
        f"loopty.math.{library}({a}, {b}), numpy's {library} natively and "
        f"traced, in numpy's type of the two (for integers numpy.{name} "
        f"itself), or {python}({a}, {b}), which takes one of them in its own "
        "type natively and traced"
    )


def _numpy_callable(called: Any) -> bool:
    """Whether ``called`` is numpy's: a ufunc, or a function of numpy's modules."""
    if isinstance(called, np.ufunc):
        return True
    module = getattr(called, "__module__", None)
    return isinstance(module, str) and (
        module == "numpy" or module.startswith("numpy.")
    )


def _number_truth(self: Any) -> bool:
    """The truth value of a number, ``x != 0``: a branch, asked by a traced body.

    ``if k:`` of a term ``k`` is Python's ``if k != 0:``, which is what it
    tests natively; pymbolic's own answer is the term's shape, ``True`` for
    ``i`` and ``False`` for ``i*0``, which is what pymbolic asks it for.

    A generator's ``if`` clause on a number, ``reduce_sum(... for n in
    u.dom[e] if active[e, n])``, is lanky's question about ``active[e, n] !=
    0``, which records it as the sum's condition. It used to be answered by
    the shape, ``True``, and the sum added every point.
    """
    tracer = _deciding()
    if tracer is not None:
        frame = sys._getframe(1)
        if _asked_by_body(frame, tracer):
            from lanky.terms import Comparison

            condition = Comparison(self, "!=", 0)
            if _decides_in_sum(frame, condition):
                _refuse_numpy_choice(frame, condition, tracer)
                return tracer.decide(condition, frame)
            # lanky's own truth sees the frame past this one (_as_asked).
            return _TRUTH_OWN["proposition"](condition)
    return _TRUTH_OWN["number"](self)


@contextlib.contextmanager
def _answering_branches() -> Iterator[None]:
    """Have a traced body's ``if`` on a term ask the tracer which way to go.

    lanky refuses the truth value of a proposition outside a generator it
    traces (``SymbolicBoolError``), and answers that of a number by its
    shape. While a body is traced in this thread, a truth value its own code
    asks for is a branch (:meth:`Tracer.decide`); anything else is answered
    as before. The wrapping is installed while the first body in the
    process is traced and put back when the last one is done, under a lock,
    as :func:`_writing_differences` installs its own.
    """
    global _BRANCHING_BODIES
    from lanky.terms import PropositionMixin, SymbolicMixin

    classes = {"proposition": PropositionMixin, "number": SymbolicMixin}
    wrappers = {"proposition": _proposition_truth, "number": _number_truth}
    with _BRANCHING_LOCK:
        if _BRANCHING_BODIES == 0:
            for role, cls in classes.items():
                _TRUTH_SAVED[role] = vars(cls).get("__bool__")
                own = cls.__bool__
                if own is not wrappers[role]:
                    _TRUTH_OWN[role] = _as_asked(own)
                cls.__bool__ = wrappers[role]
        _BRANCHING_BODIES += 1
    _BRANCHING.depth = getattr(_BRANCHING, "depth", 0) + 1
    try:
        yield
    finally:
        _BRANCHING.depth -= 1
        with _BRANCHING_LOCK:
            _BRANCHING_BODIES -= 1
            if _BRANCHING_BODIES == 0:
                for role, cls in classes.items():
                    saved = _TRUTH_SAVED.pop(role, None)
                    if vars(cls).get("__bool__") is not wrappers[role]:
                        continue
                    if saved is None:
                        delattr(cls, "__bool__")
                    else:
                        cls.__bool__ = saved


# }}}


def returned_sort(annotation: Any) -> Any:
    """The sort a rule returns, from its return annotation, or ``None``.

    ``-> Real``, ``-> Nat``, ``-> Fin[n]`` or a numpy scalar type such as
    ``-> np.complex128`` declares a rule: a kernel whose body returns a value
    and writes none of its parameters (:mod:`loopty.calls`). Anything else
    after the ``->`` is a postcondition, a claim about the parameters, or
    nothing.
    """
    from lanky.prelude import Sort

    if isinstance(annotation, Refined) and _is_sort(annotation.base):
        return annotation.base
    if isinstance(annotation, Sort | FinType):
        return annotation
    if isinstance(annotation, type) and issubclass(annotation, np.generic):
        return annotation
    return None


def _is_sort(value: Any) -> bool:
    """Whether ``value`` is a sort a rule may return."""
    from lanky.prelude import Sort

    return isinstance(value, Sort | FinType) or (
        isinstance(value, type) and issubclass(value, np.generic)
    )


def result_name(parameters: Mapping[str, Any]) -> str:
    """The name of the one-cell array a rule's value is written into: ``result``.

    ``result_0``, ``result_1``, ... when an input or one of its sizes has the name.
    """
    names = set(parameters)
    for typ in parameters.values():
        if isinstance(typ, ArrType):
            names.update(_free_size_names((*typ.shape_terms, _fin_bound_of(typ.dtype))))
        else:
            names.update(_free_size_names([_fin_bound_of(typ)]))
    name = "result"
    suffix = 0
    while name in names:
        name = f"result_{suffix}"
        suffix += 1
    return name


def _returning(
    function: Any,
    arguments: Sequence[Any],
    kwarguments: Mapping[str, Any] = (),
) -> tuple[Any, int | None]:
    """Call ``function`` and return its value with the line it returned it at.

    The line is that of the ``return`` statement, read off the function's
    frame as it returns, through ``sys.setprofile``; the profile function in
    place before is called as well, and put back afterwards.
    """
    code = getattr(function, "__code__", None)
    line: list[int | None] = [None]
    previous = sys.getprofile()

    def profile(frame: Any, event: str, arg: Any) -> Any:
        if event == "return" and frame.f_code is code:
            line[0] = frame.f_lineno
        if previous is not None:
            return previous(frame, event, arg)
        return None

    sys.setprofile(profile)
    try:
        value = function(*arguments, **dict(kwarguments))
    finally:
        sys.setprofile(previous)
    return value, line[0]


def _proposition_of(annotation: Any) -> Any:
    """The postcondition carried by a return annotation, or ``None``.

    Outputs are parameters, so the return annotation of a kernel is not a result
    type but a claim about the parameters. A bare proposition is that claim; a
    refined type ``T & p & q`` contributes its propositions.
    """
    if annotation is None:
        return None
    if isinstance(annotation, Refined):
        props = tuple(annotation.props)
        if not props:
            return None
        return props[0] if len(props) == 1 else prim.LogicalAnd(props)
    if isinstance(annotation, prim.ExpressionNode):
        return annotation
    return None


def trace(
    kernel: Any,
    arg_types: Any,
    *,
    const_values: Mapping[str, Any] | None = None,
) -> Term:
    """Run ``kernel``'s body against symbolic arguments and return its term.

    ``arg_types`` gives one type per parameter, in signature order: an
    ``Arr[...]`` specification for an array, a lanky sort for a scalar, and
    optionally ``"return"`` for the postcondition. It is what the proxies are
    built from, and it is the only thing tracing needs to know that the body
    does not already say, because sizes come from ``.dom``.

    The body's effects outside its array parameters are refused once it has
    run: a call :class:`_CallWatch` recognizes, and a change to the state
    :func:`_outside` copied before it started.

    A rule, a kernel whose return annotation is a sort (``-> Real``), returns
    a value and writes none of its parameters: its term is the kernel that
    writes that value into a one-cell array of the sort, the term's
    :attr:`~loopty.term.Term.result`, at the line of the ``return``. A rule
    whose body returns nothing, and a kernel that returns a value without
    declaring its sort, are refused.
    """
    from loopty.specialize import ConstSpec

    function = getattr(kernel, "fn", kernel)
    exec_fn = kernel._exec_function() if hasattr(kernel, "_exec_function") else function
    name = getattr(kernel, "__name__", getattr(function, "__name__", "kernel"))
    types = dict(arg_types)
    post_annotation = types.pop("return", None)
    returns = returned_sort(post_annotation)
    consts = dict(const_values or {})
    # Strip any ConstSpec annotations if trace() received raw annotations
    sig = inspect.signature(function)
    for pname, sparam in sig.parameters.items():
        if isinstance(types.get(pname), ConstSpec):
            spec = types.pop(pname)
            if pname not in consts:
                if sparam.default is inspect.Parameter.empty:
                    raise TraceError(
                        f"{name}: Const parameter {pname} has no default; "
                        f"specialize it with .specialize({pname}=...)"
                    )
                consts[pname] = spec.check(sparam.default, pname)
    body_specs = dict(getattr(kernel, "body_annotations", None) or {})
    all_specs = {**types, **body_specs}
    explicit_offsets = explicit_ragged_offsets(all_specs)
    tracer = Tracer(name, all_specs)
    tracer.own = _own_of(exec_fn)
    outside = _outside(exec_fn, tracer._owned(), tracer.own)
    arguments: list[Any] = []
    kwarguments: dict[str, Any] = {}
    params: list[tuple[str, Any]] = []
    sym_by_name: dict[str, Any] = {}
    for parameter, annotation in types.items():
        if isinstance(annotation, ArrSpec):
            arrtype = array_type(annotation, all_specs, parameter)
            params.append((parameter, arrtype))
            tracer.array_types[parameter] = arrtype
            # A size a shape mentions is a name the isl spaces already use, so
            # no reflected parameter may be called that; see Reflections.
            tracer.reflections.reserve(_free_size_names(arrtype.shape_terms))
            sym_by_name[parameter] = SymArr(parameter, arrtype, tracer)
        else:
            params.append((parameter, annotation))
            sym_by_name[parameter] = Var(parameter)
    body_local_types: list[tuple[str, ArrType]] = []
    body_sym: dict[str, SymArr] = {}
    if body_specs:
        param_scratch_names = set(getattr(kernel, "_param_scratch", ()) or ())
        public_sizes: set[str] = set()
        for pname, ptyp in params:
            if pname in param_scratch_names:
                continue
            if isinstance(ptyp, ArrType):
                public_sizes |= _free_size_names(ptyp.shape_terms)
            else:
                public_sizes.add(pname)
        for local_name, annotation in body_specs.items():
            arrtype = array_type(annotation, all_specs, local_name)
            needed_sizes = _free_size_names(arrtype.shape_terms)
            missing = sorted(needed_sizes - public_sizes)
            if missing:
                missing_str = ", ".join(missing)
                raise TraceError(
                    f"local array {local_name!r} in {name} uses unresolved size "
                    f"symbol{'s' if len(missing) > 1 else ''} {missing_str}; "
                    "every dimension must come from a constant or a kernel parameter"
                )
            body_local_types.append((local_name, arrtype))
            tracer.array_types[local_name] = arrtype
            tracer.reflections.reserve(needed_sizes)
            body_sym[local_name] = SymArr(local_name, arrtype, tracer)
    if consts or any(
        p.kind is inspect.Parameter.KEYWORD_ONLY for p in sig.parameters.values()
    ):
        for pname, sparam in sig.parameters.items():
            if pname in consts:
                val = consts[pname]
            elif pname in sym_by_name:
                val = sym_by_name[pname]
            else:
                continue
            if sparam.kind is inspect.Parameter.KEYWORD_ONLY:
                kwarguments[pname] = val
            else:
                arguments.append(val)
    else:
        arguments = [sym_by_name[p] for p in types]
    tracer.integers |= _integer_names([*params, *body_local_types])
    keywords = sorted(n for n in tracer.integers if is_isl_keyword(n))
    if keywords:
        raise TraceError(_isl_keyword_message(name, keywords))
    result: SymArr | None = None
    post = _proposition_of(post_annotation)
    if returns is not None:
        written = result_name({**dict(params), **dict(body_local_types)})
        if post is not None:
            from loopty.hypotheses import substitute
            from loopty.math import as_traced

            post = substitute(as_traced(post), {written: Var(written)[0]})
        rtype = ArrType(axes=(1,), dtype=returns, ragged=(False,))
        result = SymArr(written, rtype, tracer)
        tracer.array_types[written] = rtype
        tracer.reflections.reserve([written])

    annotation_tables = getattr(kernel, "_annotation_tables", {})
    if annotation_tables and post_annotation is not None:
        from loopty.hypotheses import substitute

        renames = {
            name: Var(tracer.table(values, None, stem=name).name)
            for name, values in annotation_tables.items()
        }
        post_annotation = substitute(post_annotation, renames)
    body_ctx: Any = contextlib.nullcontext()
    if body_sym:
        from loopty.kernel import _push_body_locals

        body_ctx = _push_body_locals(body_sym)
    _TRACERS.append(tracer)
    watching = _CallWatch.start()
    try:
        with _writing_differences(), _answering_branches(), body_ctx:
            tracer.root = sys._getframe()
            _run_every_path(
                tracer, name, exec_fn, arguments, result, post_annotation, kwarguments
            )
            stmts, calls = tracer.joined()
    except SymbolicBoolError as exc:
        raise TraceError(_branch_in_sum_message(exc)) from exc
    except Exception as exc:
        message = _numbers_message(exc)
        if message is None:
            raise
        raise TraceError(message) from exc
    finally:
        if watching:
            _CallWatch.stop()
        _TRACERS.pop()
    tracer.stmts = stmts
    tracer.calls = calls
    tracer.binder_records = list(
        dict.fromkeys(binder for run in tracer._done for binder in run.binders)
    )

    if tracer.effects:
        raise TraceError(_effects_message(name, tracer.effects))
    changes = _outside_changes(outside, tracer)
    if changes:
        raise TraceError(_outside_message(name, changes))

    sizes: set[str] = set()
    for _, arrtype in (*params, *body_local_types):
        if isinstance(arrtype, ArrType):
            sizes |= _free_size_names(arrtype.shape_terms)
    if returns is not None:
        sizes |= _free_size_names([_fin_bound_of(returns)])
    if result is not None:
        params.append((result.name, result.type))
    # Parameters written Scratch[...] and body-level `name: Arr[...]` are the
    # kernel's own arrays: no caller passes them, and the term keeps them with
    # the arrays a kernel makes.
    if hasattr(kernel, "_param_scratch"):
        param_scratch = set(kernel._param_scratch)
    else:
        param_scratch = set(getattr(kernel, "scratch", ()) or ())
    made = (
        *((pname, typ) for pname, typ in params if pname in param_scratch),
        *body_local_types,
    )
    params = [(pname, typ) for pname, typ in params if pname not in param_scratch]
    term = Term(
        name=name,
        params=tuple(params),
        # the kernel's scratch/body-locals, then the temporaries its body declares
        temporaries=(*made, *tracer.temporaries.items()),
        scratch=tuple(pname for pname, _ in made),
        scoped_temporaries=tuple(tracer.scoped_temporaries.values()),
        sizes=tuple(sorted(sizes - set(all_specs))),
        stmts=tuple(tracer.stmts),
        post=post,
        reflected=tracer.reflections.items(),
        tables=tuple(tracer.tables.items()),
        temporaries_like=tuple(tracer.inherits.items()),
        calls=tuple(tracer.calls),
        evaluations=tracer.evaluations,
        result=None if result is None else result.name,
        offsets=explicit_offsets,
        binders=_binders_of(tracer),
        callsites=tuple(
            Callsite(
                labels=(*call.within, call.label),
                kernel=call.callee,
                where=call.where,
                arrays=tuple(
                    (argument.param, argument.array)
                    for argument in call.arguments
                    if argument.array is not None
                ),
            )
            for call in tracer.calls
        ),
    )
    if not tracer.called_with_distinct <= term.distinct_inputs:
        changed = ", ".join(sorted(tracer.called_with_distinct - term.distinct_inputs))
        raise TraceError(
            f"{name} calls a kernel requiring distinct indices from {changed}, "
            "whose values or row layout it writes. Pass a read-only index array "
            "or make the calls separately so the contract checks each input"
        )
    _refuse_written_lengths(term)
    return term


def _refuse_written_lengths(term: Term) -> None:
    """Refuse a kernel that writes the layout of a row whose length it reads.

    ``val.dom[r].size`` is one parameter with the bound of the loop over the
    row, which the lowering reads once per row; a write of the counts or of
    the offsets in between would make the two differ, and the guard would no
    longer say what the loop runs to.
    """
    lengths = term.lengths_read
    if not lengths:
        return
    from loopty.flow import _bound_rows

    rows = _bound_rows(term)
    written = {stmt.assignee.array for stmt in term.stmts}
    for name in sorted(lengths):
        counts, row = rows[name]
        layout = {counts, term.offsets_of(counts)} & written
        if layout:
            raise TraceError(
                f"{term.name} reads the length of row {_shown(row)} of the ragged "
                f"family {counts} as a size, and writes "
                f"{' and '.join(sorted(layout))}, which lay that row out: the "
                "length would no longer be the one its loops run to. Write the "
                "layout in a kernel of its own, before this one"
            )
        # The length is computed again where it is read, from the row as the
        # arrays then hold it: `size = val.dom[p[i]].size; p[i] = 0` would
        # read the row p[i] chooses after the write, where Python read it
        # before.
        selectors = {access.array for access in accesses_in(row)} & written
        if selectors:
            raise TraceError(
                f"{term.name} reads the length of row {_shown(row)} of the ragged "
                f"family {counts} as a size, and writes "
                f"{' and '.join(sorted(selectors))}, which chooses that row: the "
                "length is computed where it is used, from what the row's index "
                "reads then. Write the index in a kernel of its own, before this "
                "one, or take the length of a row a loop variable names"
            )


def _refuse_clause_lengths(
    clause: Any, loops: isl.Set, tracer: Tracer, where: str
) -> None:
    """Refuse a sum's ``if`` clause on a row's length that bounds none of its loops.

    The length a clause compares is the parameter the row's loop runs to
    (:meth:`Tracer.row_length`), which the lowering assigns where that loop
    starts: ``for j in val.dom[r] if j + 1 < val.dom[r].size`` names the
    bound of its own loop. A length no loop of the sum or of its statement
    runs to, ``for j in x.dom if val.dom[r].size > 0``, would be a parameter
    of the sum's domain that nothing assigns, and that no fact reads the
    row of. ``loops`` is the sum's domain before its clause.
    """
    if clause is None or not tracer.lengths:
        return
    from loopty.flow import bounds_dimension

    for name in sorted(_variable_names(clause) & tracer.lengths):
        position = loops.find_dim_by_name(isl.dim_type.param, name)
        if position >= 0 and any(
            bounds_dimension(loops, k, position)
            for k in range(loops.dim(isl.dim_type.set))
        ):
            continue
        row = tracer.reflections.get(name)
        at = f" at {where}" if where else ""
        raise TraceError(
            f"the if clause {_shown(clause)} of a sum{at} reads the length of "
            f"a ragged row ({_shown(row)}) that bounds none of the sum's loops, "
            "which loopty reads in a clause only as a loop's bound. Test it on "
            "the statement instead: 'if val.dom[r].size > 0: out[r] = "
            "reduce_sum(...)'"
        )


def _run_every_path(
    tracer: Tracer,
    name: str,
    function: Any,
    arguments: Sequence[Any],
    result: SymArr | None,
    annotation: Any,
    kwarguments: Mapping[str, Any] = (),
) -> None:
    """Run the body once per path through its branches.

    The first run answers every condition ``True``. After each run, every
    condition it asked past the answers it was given is asked again the other
    way, with the answers before it as they were: a run for each branch not
    taken yet, until every path has run once. A run that reaches a path isl
    shows to be empty stops there and records nothing (:class:`_EmptyPath`).
    More runs than :data:`MAX_RUNS` are refused.

    A refusal raised on a branch says which (``on the branch where a >= 2``),
    and an error of the body's own there, an ``assert`` that fails or a
    ``raise``, is refused as one: natively it is raised at every point that
    takes the branch, and a compiled kernel cannot raise.
    """
    pending: list[list[bool]] = [[]]
    while pending:
        forced = pending.pop()
        if tracer.runs >= MAX_RUNS:
            raise TraceError(_paths_message(name, tracer))
        tracer.begin_run(forced)
        finished = False
        try:
            if result is None:
                value = function(*arguments, **dict(kwarguments))
                line = None
            else:
                value, line = _returning(function, arguments, kwarguments)
            _returned(tracer, name, function, value, result, line, annotation)
            if tracer.loops:
                # Every loop level is closed by its own iterator raising
                # StopIteration. A level still open once the body has
                # returned means that iterator was abandoned, which only a
                # 'break' or a 'return' inside the loop does.
                raise TraceError(
                    _abandoned_message([loop.iname for loop in tracer.loops])
                )
            finished = True
        except _EmptyPath:
            pass
        except TraceError as exc:
            if getattr(exc, "branch", None) is not None:
                raise
            path = tracer.path_text()
            if not path:
                raise
            refusal = TraceError(f"{exc} (on the branch where {path})")
            refusal.branch = path
            raise refusal from exc
        except SymbolicBoolError:
            raise
        except ValueError as exc:
            # numpy re-raises what a traced value's __bool__ raised, from its
            # own code (numpy.where(c, s, t)), as a ValueError of its own
            # ("setting an array element with a sequence"); the refusal is
            # the cause, and the message that says what to write.
            inner = exc.__cause__
            if not isinstance(inner, TraceError):
                path = tracer.path_text()
                if not path or _numbers_message(exc) is not None:
                    raise
                raise TraceError(_branch_message(name, exc, path)) from exc
            path = tracer.path_text()
            if not path or getattr(inner, "branch", None) is not None:
                raise inner from None
            refusal = TraceError(f"{inner} (on the branch where {path})")
            refusal.branch = path
            raise refusal from inner
        except Exception as exc:
            path = tracer.path_text()
            if not path or _numbers_message(exc) is not None:
                raise
            raise TraceError(_branch_message(name, exc, path)) from exc
        for position in range(len(forced), len(tracer.answers)):
            pending.append(
                [value for _index, value in tracer.answers[:position]]
                + [not tracer.answers[position][1]]
            )
        tracer.end_run(finished)


def _binders_of(tracer: Tracer) -> tuple[Binder, ...]:
    """The loops of the source the trace entered, as the term names them.

    Each loop the body entered, and each sum's binder it bound, in the order
    it met them; a loop no statement runs in is no loop of the term and is
    left out. A sum lanky drove itself, over a ``Fin`` of a size, has no
    record from the trace, and is added at the line of the statement it is
    in, with its binder's name as the source's.
    """
    used: set[str] = set()
    summed: dict[str, Stmt] = {}
    for stmt in tracer.stmts:
        used.update(stmt.inames)
        for reduction in reductions_in(stmt.expr):
            for name in reduction.inames:
                used.add(name)
                summed.setdefault(name, stmt)
    out = list(
        dict.fromkeys(
            record for record in tracer.binder_records if record.name in used
        )
    )
    seen = {record.name for record in out}
    # a call's record follows those of the calls made inside it, so the
    # first call that lists a statement is the innermost it is in
    scopes: dict[str, tuple[str, ...]] = {}
    for call in tracer.calls:
        for stmt_id in call.statements:
            scopes.setdefault(stmt_id, (*call.within, call.label))
    for name, stmt in summed.items():
        if name not in seen:
            seen.add(name)
            out.append(
                Binder(name, name, stmt.where, sum=True, scope=scopes.get(stmt.id, ()))
            )
    return tuple(out)


def _fin_bound_of(sort: Any) -> Any:
    """The bound of a ``Fin`` sort, or ``0`` for any other, which names no size."""
    return sort.bound if isinstance(sort, FinType) else 0


def _returned(
    tracer: Tracer,
    name: str,
    function: Any,
    value: Any,
    result: SymArr | None,
    line: int | None,
    annotation: Any,
) -> None:
    """Record what a body returned: a rule's value, or nothing at all.

    A rule's value is written into its result array where the body returned
    it. A kernel that is no rule returns nothing, since its results are what
    it writes into its parameters; a value it returns would be dropped by
    the compiled kernel, so it is refused, naming the sort to declare.
    """
    if tracer.loops:
        # A return inside a loop; refused by the caller of this, by the loop.
        return
    code = getattr(function, "__code__", None)
    file = os.path.basename(code.co_filename) if code is not None else "<kernel>"
    if result is None:
        if value is None:
            return
        declared = (
            ""
            if annotation is None
            else f", and what follows its -> is {_shown(annotation)}, a claim about "
            "its parameters"
        )
        raise TraceError(
            f"{name} returns {_shown(value)}{declared}. A kernel's results are "
            "what it writes into its parameters, and one that returns a value "
            "instead is a rule, which declares the sort of the value: "
            f"def {name}(...) -> Real:, and writes none of its parameters"
        )
    where = f"{file}:{line}" if line is not None else f"{file}"
    if value is None:
        raise TraceError(
            f"{name} is declared to return {_shown(result.type.dtype)}, and its "
            "body returns nothing: a rule returns its value, return reduce_sum(...) "
            "say. A kernel that writes its parameters declares no sort after ->"
        )
    if tracer.stmts:
        first = tracer.stmts[0]
        raise TraceError(
            f"{name} returns a value and writes "
            f"{_shown(_subscript(first.assignee.array, first.assignee.indices))} "
            f"at {first.where}. A rule, a kernel that returns its value, writes "
            "none of its parameters, so that a call of it is a value where it is "
            "made; return the value, or write it into a parameter and return "
            "nothing"
        )
    text = (
        statement_text(code.co_filename, line)
        if code is not None and line is not None
        else ""
    )
    result._store((0,), value, where, text)


# }}}
