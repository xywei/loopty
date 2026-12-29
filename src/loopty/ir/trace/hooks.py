"""Thread-safe runtime operator and truth-value hooks for traced bodies."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
from collections.abc import Callable, Iterator
from types import FunctionType
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.ir.bytecode import UNKNOWN_CALL, called_function
from loopty.ir.expr import ADD_TYPES, COMPARISON_TYPES
from loopty.ir.term import Difference, ExplicitProduct
from loopty.ir.trace.messages import (
    _NUMPY_NAMES,
    TraceError,
    _location,
    _shown,
    _written,
    current_tracer,
)
from loopty.ir.trace.state import _library

if TYPE_CHECKING:
    from loopty.ir.trace.tracer import Tracer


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
    """lanky's ``name``, answering a :class:`~loopty.ir.term.Difference` in a body."""

    def operation(self: Any, other: Any) -> Any:
        inside = getattr(_SUBTRACTING, "depth", 0)
        if inside and name == "__sub__" and isinstance(other, bool | np.generic):
            from lanky.ir import Product

            return Difference((self, Product((-1, other))))
        if inside and isinstance(other, bool | np.bool_):
            _refuse_bool_operand(name, self, other, sys._getframe(1))
        if inside:
            from lanky.ir import Product, Term, as_term

            converted = as_term(other)
            if isinstance(converted, Term | int | float | complex | np.generic):
                if name == "__sub__":
                    if isinstance(converted, int | float | complex):
                        return Difference((self, -converted))
                    return Difference((self, Product((-1, converted))))
                return Difference((converted, Product((-1, self))))
        result = _SUBTRACTION_OWN[name](self, other)
        if (
            inside
            and isinstance(result, ADD_TYPES)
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
        if first
        else f"{operand} {symbol} {int(truth)}"
    )
    raise TraceError(
        f"{source} at {_location(frame)} uses the truth value {value} in arithmetic. "
        f"Write '{fixed}' to use the integer {int(truth)}"
    )


def _written_operator(name: str) -> Callable[..., Any]:
    """Retain written binary grouping (+, *), explicit -1 product, and refuse bools."""
    from lanky.ir import Add, Product, Term, as_term

    def operation(self: Any, *operands: Any) -> Any:
        if getattr(_SUBTRACTING, "depth", 0):
            if name == "__neg__":
                return Product((-1, self))
            (other,) = operands
            if isinstance(other, bool | np.bool_):
                _refuse_bool_operand(name, self, other, sys._getframe(1))
            if "mul" in name and isinstance(other, int | np.integer) and other == -1:
                children = (other, self) if name == "__rmul__" else (self, other)
                return ExplicitProduct(children)
            # Preserve exact written binary grouping inside traced bodies:
            # IEEE-754 arithmetic is non-associative, and loop-invariant
            # hoisting as well as nested ``let(...)`` depend on written
            # subexpressions remaining intact instead of flattening into n-ary
            # Add/Product nodes.
            converted = as_term(other)
            if isinstance(converted, Term | int | float | complex | np.generic):
                if name == "__add__":
                    return Add((self, converted))
                if name == "__radd__":
                    return Add((converted, self))
                if name == "__mul__":
                    return Product((self, converted))
                if name == "__rmul__":
                    return Product((converted, self))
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
    """Build every ``-`` a body writes as a :class:`~loopty.ir.term.Difference`."""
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
    """``sys`` as lanky's own ``__bool__`` sees it when a wrapper calls it."""

    def __getattr__(self, name: str) -> Any:
        return getattr(sys, name)

    @staticmethod
    def _getframe(depth: int = 0) -> Any:
        # 0 is this function's frame and 1 lanky's __bool__; past that, the
        # wrapper's frame is skipped.
        return sys._getframe(depth + 2 if depth >= 1 else 1)


def _as_asked(own: Any) -> Any:
    """lanky's ``__bool__`` ``own``, seeing the frame that asked the wrapper."""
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
    """The tracer that answers a truth value asked now, or ``None``."""
    if not getattr(_BRANCHING, "depth", 0):
        return None
    tracer = current_tracer()
    if tracer is None or tracer.thread != threading.get_ident():
        return None
    return tracer


def _if_clause_question() -> Callable[[Any, Any], bool] | None:
    """lanky's ``asked_by_if_clause``, where the lanky installed has it."""
    import lanky.terms

    return getattr(lanky.terms, "asked_by_if_clause", None)


def _decides_in_sum(frame: Any, prop: Any) -> bool:
    """Whether the tracer answers ``prop``, asked by ``frame``, as a branch."""
    from lanky.terms import current_trace

    if current_trace() is None:
        return True
    asked = _if_clause_question()
    return asked is not None and not asked(frame, prop)


def _asked_by_body(frame: Any, tracer: Tracer) -> bool:
    """Whether ``frame`` runs the kernel's code, the body's or a helper's."""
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
    from loopty.ir.promotion import Promotion

    name = getattr(called, "__name__", repr(called))
    choice = _NUMPY_CHOICES.get(called)
    operands = (
        (prop.left, prop.right) if isinstance(prop, COMPARISON_TYPES) else ()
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
    """The truth value of a number, ``x != 0``: a branch, asked by a traced body."""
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
    """Have a traced body's ``if`` on a term ask the tracer which way to go."""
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
