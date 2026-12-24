"""Guard constraint translation and native masking views."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Collection, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.trace import Tracer

import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType, Refined

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.arr import Arr, ArrSpec
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.description import variables_in
from loopty.ir.flow import (
    expr_text,
    free_names,
)
from loopty.ir.term import ArrType, Reduction
from loopty.ir.trace.messages import TraceError, _location, _shown


def _free_size_names(axes: Sequence[Any]) -> set[str]:
    """Names occurring in axis sizes."""
    return variables_in(axes)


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
    """Render a guard as isl constraints, dropping what isl cannot express."""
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
    """``(conjunct, constraint, why)`` for each conjunct of a guard."""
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
        # predicate compares it as numpy does (loopty.ir.promotion._compared).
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


def asked_first(reduction: Reduction) -> list[tuple[Any, str | None]]:
    """The conditions of a sum that Python asks before the last one bounding its loops.

    In ``x[p + 1] > 0.0 and p < n - 1`` Python reads ``x[p + 1]`` at every ``p``, and
    the compiled sum only where ``p < n - 1``. A condition that reads before such a
    bound comes with what to write instead, and a bound comes with ``None``. The list
    is empty where no condition reads too early.
    """
    from loopty.ir.trace import Masked, accesses_in

    body, clause = reduction.body, reduction.clause
    if clause is None or reduction.loop_domain is None or not isinstance(body, Masked):
        return []
    masks = {_shown(part) for part in _conditions(body.condition)}
    parts = _conditions(clause)
    bounds = [_shown(part) not in masks for part in parts]
    if True not in bounds:
        return []
    last = len(bounds) - 1 - bounds[::-1].index(True)
    out: list[tuple[Any, str | None]] = []
    for k, part in enumerate(parts[:last]):
        if bounds[k]:
            out.append((part, None))
            continue
        later = " and ".join(
            _shown(other) for other, bound in list(zip(parts, bounds))[k:] if bound
        )
        out.append((part, (
            f"Python asks the conditions of a sum from the left, and {_shown(part)} "
            f"comes before {later}; write {later} first"
        )))
    if not any(why is not None and accesses_in(part) for part, why in out):
        return []
    return out


def _conditions(condition: Any) -> list[Any]:
    """The conditions that ``and`` joins, from the left."""
    if isinstance(condition, prim.LogicalAnd):
        return [part for child in condition.children for part in _conditions(child)]
    return [condition]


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
    """The names of a signature that are integers, other than loop variables."""
    from loopty.ir.contract import integral_sort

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
    """The isl text of the constraints of a polyhedral fiber, or a refusal."""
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



# {{{ the native run's views, and when


def _refuse_integer_truth(dtype: np.dtype, value: Any, frame: Any) -> None:
    """Refuse to store an integer into a bool array."""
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
    """An :class:`~loopty.ir.arr.Arr` sharing its buffers: the native run's view."""

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write; an integer written into a bool array is refused."""
        _refuse_integer_truth(self.numpy().dtype, value, sys._getframe(1))
        super().__setitem__(key, value)
        if (observe := _native_write.get()) is not None:
            observe(self.numpy())

    def __getitem__(self, key: Any) -> Any:
        """Read, in the dtype :func:`read_elements_as` gave the view, if any."""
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
    """Have the native view ``view`` read each element as a ``dtype`` scalar."""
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
    """Wrap an argument in the native run's view of it."""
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
    """What to write in place of ``with when(...)``, read off the source."""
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
    """Removed in loopty 0.4: a kernel body branches with a plain ``if``."""

    def __init__(self, *_condition: Any, **_given: Any) -> None:
        raise TraceError(_when_message(sys._getframe(1)))


# }}}


