"""What loopy reads into isl, and what it has to decline."""

from __future__ import annotations

import inspect
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty import _lazy_module

if TYPE_CHECKING:
    import islpy as isl
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")

_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")

__all__ = [
    "ReadingsInactive",
    "active",
    "affine_form",
    "declining",
    "declining_methods",
    "read_as_affine",
    "require_active",
]

#: What a name of loopy's had in its class's or module's own namespace when
#: it was absent from it, as ``map_type_cast`` is from the mapper's.
_ABSENT = object()

#: Guards :data:`_OPEN` and the installing and restoring of the readings.
_LOCK = threading.Lock()

#: How many :func:`declining` contexts are open, in every thread. The
#: readings are installed while it is not zero and ``loopy`` is loaded.
_OPEN = 0
_INSTALLED = False

#: Each name the readings replace, as ``(owner, name)``, with what loopy had
#: there in the owner's own namespace (or :data:`_ABSENT`), to put back.
_SAVED: dict[tuple[Any, str], Any] = {}

#: loopy's own reading of each name, as attribute lookup on the owner found
#: it when the readings were installed: what a thread outside
#: :func:`declining` calls. Kept after the readings are restored, since a
#: thread may be inside one of them as they are.
_OWN: dict[str, Any] = {}

#: How deep the current thread is in :func:`declining`.
_DEPTH = threading.local()


class ReadingsInactive(RuntimeError):
    """loopy was asked to check or generate loopty's kernel outside the readings."""


def _integral(value: Any) -> bool:
    """Whether a constant is an integer, the only constant an affine form has."""
    return isinstance(value, bool | np.bool_ | int | np.integer)


def _integral_dtype(dtype: Any) -> bool:
    """Whether a value argument of loopy's dtype ``dtype`` holds an integer."""
    numpy_dtype = getattr(dtype, "numpy_dtype", None)
    return numpy_dtype is not None and numpy_dtype.kind in "biu"


def active() -> bool:
    """Whether loopy reads with loopty's readings in this thread."""
    return getattr(_DEPTH, "value", 0) > 0


def require_active(what: str) -> None:
    """Refuse, unless this thread is inside :func:`declining`."""
    if active():
        return
    raise ReadingsInactive(
        f"loopy was asked to check or generate code for {what}, a kernel on "
        "one of loopty's targets, outside loopty.verify.isl_reading.declining(). "
        "Its subscripts and guards are written for loopty's readings of them "
        "(note 23 in docs/loopy-notes.md), which loopy has only inside it: "
        "use loopty.backends.executor.emit_code or LoopyExecutor, which enter it, or "
        "call loopy inside 'with declining():'"
    )


# {{{ the readings


def _declined(message: str) -> Exception:
    """What a reading raises to decline an expression, which loopy's guard catches."""
    if not _named.NAMEDISL:
        return TypeError(message)
    from loopy.diagnostic import ExpressionToAffineConversionError

    return ExpressionToAffineConversionError(message)


def _map_constant(self: Any, expr: Any) -> Any:
    """loopy's reading of a constant, which declines one not an integer inside."""
    if active() and not _integral(expr):
        raise _declined(
            f"the constant {expr!r} is not an integer, and an affine "
            "expression is made of integers"
        )
    return _OWN["map_constant"](self, expr)


def _map_type_cast(self: Any, expr: Any, *args: Any, **kwargs: Any) -> Any:
    """A conversion is no affine expression inside: declined, as a call is."""
    if active():
        from loopty.ir.operations import ScalarLiteral

        if isinstance(expr, ScalarLiteral):
            return self.map_constant(expr.value)
        raise _declined(
            f"the conversion in '{expr}' is not read as affine: an expression "
            "computed in another type is generated as it is written"
        )
    own = _OWN["map_type_cast"]
    if own is not None:
        return own(self, expr, *args, **kwargs)
    return self.rec_fallback(expr, *args, **kwargs)


def _map_if(self: Any, expr: Any) -> Any:
    """Keep both branches in generated indices until the condition is evaluated."""
    if active():
        raise _declined(f"the conditional '{expr}' is not read as affine")
    return _OWN["map_if"](self, expr)


def _get_insn_domain(insn: Any, kernel: Any) -> Any:
    """loopy's ``get_insn_domain``; inside, :func:`_insn_domain`."""
    if active():
        return _insn_domain(insn, kernel)
    return _OWN["get_insn_domain"](insn, kernel)


def _insn_domain(insn: Any, kernel: Any) -> Any:
    """loopy's ``get_insn_domain``, with only an integer value argument a parameter."""
    from loopy.kernel.data import ValueArg

    from loopty.verify.named import (
        condition_to_set,
        param_names,
        universe_like,
        with_params,
    )

    domain = kernel.get_inames_domain(insn.within_inames)
    present = param_names(domain)
    written = kernel.get_written_variables()
    reads = insn.read_dependency_names()
    added: list[str] = []
    for arg in kernel.args:
        if (
            not isinstance(arg, ValueArg)
            or arg.name in written
            or arg.name in present
            or arg.name not in reads
            or not _integral_dtype(arg.dtype)
        ):
            continue
        added.append(arg.name)
        present.add(arg.name)
    domain = with_params(domain, added)
    guards = universe_like(domain)
    for predicate in insn.predicates:
        read = condition_to_set(domain, predicate)
        if read is not None:
            guards = guards & read
    return domain & guards


def _check_piecewise_shape(self: Any, expr: Any, domain: isl.Set, insn_id: str) -> None:
    """Check the same access range against every affine region of a shape."""
    from loopy.diagnostic import ExpressionNotAffineError, LoopyIndexError
    from loopy.symbolic import guarded_pwaff_from_expr

    try:
        return _OWN["map_subscript"](self, expr, domain, insn_id)
    except ExpressionNotAffineError:
        if not active():
            raise
        name = expr.aggregate.name
        variable = self.kernel.arg_dict.get(name)
        if variable is None:
            variable = self.kernel.temporary_variables.get(name)
        indices = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        reached = self._get_access_range(domain, indices)
        if variable is None or variable.shape is None or reached is None:
            raise
        # loopy already checked the rank and the variables and computed the
        # access range. A single Aff could not express the array shape.
        space = reached.get_space()
        shape = isl.Set.universe(space)
        piecewise = False
        for axis, bound in enumerate(variable.shape):
            if bound is None:
                continue
            upper = guarded_pwaff_from_expr(space, bound, ())
            piecewise |= upper.n_piece() > 1
            index = isl.Aff.zero_on_domain(space).add_coefficient_val(
                isl.dim_type.in_, axis, 1
            )
            value = isl.PwAff.from_aff(index)
            shape &= value.nonneg_set()
            shape &= value.lt_set(upper)
        if not piecewise:
            raise
        if not reached.is_subset(shape):
            raise LoopyIndexError(
                f"{expr} in {insn_id} reaches {reached} outside {shape}"
            ) from None


def _with_aff_conversion_guard(
    f: Callable[..., Any], variables: Any, expr: Any, *args: Any, **kwargs: Any
) -> Any:
    """loopy main's guard around its reader; inside, it declines what isl cannot do."""
    own = _OWN["with_aff_conversion_guard"]
    if not active():
        return own(f, variables, expr, *args, **kwargs)
    try:
        return own(f, variables, expr, *args, **kwargs)
    except TypeError as exc:
        raise _declined(
            f"could not convert expression '{expr}' to affine representation: "
            f"TypeError: {exc}"
        ) from exc


def _call_with_empty_buffers(self: Any, *args: Any) -> Any:
    """Pass an empty shaped buffer to C after loopy has checked its actual shape."""
    if active() and any(isinstance(arg, np.ndarray) and arg.size == 0 for arg in args):
        # loopy 2025.2 builds pointer_type(0.0) for empty arrays. The ctypes
        # null pointer of that exact type is pointer_type().
        values = []
        for arg, ctype in zip(args, self._fn.argtypes, strict=True):
            if hasattr(arg, "ctypes"):
                values.append(ctype() if arg.size == 0 else arg.ctypes.data_as(ctype))
            else:
                values.append(ctype(arg))
        return self._fn(*values)
    return _OWN["__call__"](self, *args)


def _args_to_ctypes(kernel: Any, passed_names: Any) -> Any:
    """The arguments of the C function, with a float16 one as the bits of it.

    ctypes has no half-precision number, and the C declares such an array uint16_t.
    """
    from loopy.types import NumpyType

    halves = {
        arg.name: arg.copy(dtype=NumpyType(np.uint16))
        for arg in kernel.args
        if getattr(arg.dtype, "numpy_dtype", None) == np.float16
    }
    if halves:
        kernel = kernel.copy(args=[halves.get(a.name, a) for a in kernel.args])
    return _OWN["_args_to_ctypes"](kernel, passed_names)


def _readings() -> tuple[tuple[Any, str, Any], ...]:
    """Each place a reading goes, as ``(owner, name, reading)``."""
    import loopy.kernel.instruction as instruction
    import loopy.symbolic as symbolic
    from loopy.check import _AccessCheckMapper
    from loopy.symbolic import PwAffEvaluationMapper
    from loopy.target.c import c_execution
    from loopy.target.c.c_execution import CompiledCKernel

    both = (
        (c_execution, "_args_to_ctypes", _args_to_ctypes),
        (CompiledCKernel, "__call__", _call_with_empty_buffers),
        (PwAffEvaluationMapper, "map_constant", _map_constant),
        (PwAffEvaluationMapper, "map_if", _map_if),
        (PwAffEvaluationMapper, "map_type_cast", _map_type_cast),
        (instruction, "get_insn_domain", _get_insn_domain),
    )
    if _named.NAMEDISL:
        return (
            *both,
            (symbolic, "with_aff_conversion_guard", _with_aff_conversion_guard),
        )
    return ((_AccessCheckMapper, "map_subscript", _check_piecewise_shape), *both)


def _install() -> None:
    """Put the readings in loopy's place, keeping loopy's own. Under :data:`_LOCK`."""
    for owner, name, reading in _readings():
        _SAVED[owner, name] = vars(owner).get(name, _ABSENT)
        own = getattr(owner, name, None)
        if own is not reading:
            _OWN[name] = own
        setattr(owner, name, reading)


def _restore() -> None:
    """Put loopy's own readings back. Under :data:`_LOCK`."""
    for owner, name, reading in _readings():
        saved = _SAVED.pop((owner, name), _ABSENT)
        if vars(owner).get(name) is not reading:
            continue
        if saved is _ABSENT:
            delattr(owner, name)
        else:
            setattr(owner, name, saved)


@contextmanager
def declining() -> Iterator[None]:
    """Have loopy read with loopty's readings in this thread, until it exits."""
    global _OPEN, _INSTALLED
    with _LOCK:
        if not _INSTALLED and sys.modules.get("loopy") is not None:
            _install()
            _INSTALLED = True
        _OPEN += 1
    _DEPTH.value = getattr(_DEPTH, "value", 0) + 1
    try:
        yield
    finally:
        _DEPTH.value -= 1
        with _LOCK:
            _OPEN -= 1
            if _OPEN == 0 and _INSTALLED:
                _restore()
                _INSTALLED = False


def declining_methods[T: type](cls: T) -> T:
    """``cls``, its constructor and every public method run inside :func:`declining`."""
    for name, member in list(vars(cls).items()):
        if inspect.isfunction(member) and (
            name == "__init__" or not name.startswith("_")
        ):
            setattr(cls, name, _inside(member))
    return cls


def _inside(function: Callable[..., Any]) -> Callable[..., Any]:
    """``function``, run inside :func:`declining`."""
    return declining()(function)


# }}}


def affine_form(expr: Any) -> isl.Aff | None:
    """The affine expression loopy reads ``expr`` as, or ``None`` if it reads none."""
    from loopy.diagnostic import ExpressionToAffineConversionError
    from loopy.symbolic import get_dependencies

    from loopty.verify.named import aff_from_expr

    with declining():
        try:
            names = sorted(get_dependencies(expr))
            space = isl.Space.create_from_names(isl.DEFAULT_CONTEXT, set=names)
            return aff_from_expr(space, expr, guarded=True)
        except ExpressionToAffineConversionError:
            return None
        except Exception:  # noqa: BLE001 - what loopy cannot read is not affine
            return None


def read_as_affine(expr: Any) -> bool:
    """Whether loopy reads ``expr`` as one affine expression (:func:`affine_form`)."""
    return affine_form(expr) is not None
