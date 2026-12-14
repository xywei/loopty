"""Functions of a target's library, called from a kernel and written in Python.

A kernel computes with the functions of :mod:`loopty.math`, which numpy has
natively and every target has compiled. Many a kernel needs one numpy has
not: the integer-order Bessel functions of a Helmholtz kernel, which glibc
has as ``jn`` and pyopencl as OpenCL source. ``@library`` names the symbol
each target calls beside a Python body that computes the same function::

    import scipy.special as sc
    from lanky.prelude import Int, Real
    from loopty import library

    @library(c="jn", opencl="bessel_jn", opencl_include="pyopencl-bessel-j.cl",
             within=1e-14)
    def bessel_j(n: Int, x: Real) -> Real:
        \"\"\"Bessel function of the first kind, integer order n.\"\"\"
        return sc.jv(n, x)

A kernel calls it as it calls ``sqrt``, one value per argument,
``bessel_j(k[i], x[i])``:

* **The body is the reference.** The native run calls it on the numbers it
  is given, and so does the interpreter the trace-faithful fact runs; the
  result is a double, or a ``float32`` where every real argument is one.
  The body runs nowhere else: traced, a call is a term, and compiled it is
  the target's symbol.
* **The annotations are sorts**, as a kernel's are: an integer (``Int``,
  ``Nat``, ``Fin[m]`` or ``int``) or a real (``Real`` or ``float``) for each
  parameter, and a real result. A call whose argument has another sort is
  refused, natively and when the body is traced, in those words: ``bessel_j
  takes an integer n; got a Real``. An integer is passed to the symbol as
  C's ``int``, and a real as a ``double``.
* **``c=`` and ``opencl=`` name the symbol** each target calls.
  ``c_float32=`` and ``opencl_float32=`` name the single-precision one,
  where the library has it; without one a call on ``float32`` arguments is
  refused on that target. On C the symbol is declared from the sorts after
  ``math.h``, which ``-std=c99`` keeps POSIX's ``jn`` and ``yn`` out of;
  ``c_include=`` names another header the compiler finds, which declares
  it. On OpenCL ``opencl_include=`` names a file the OpenCL compiler finds,
  such as pyopencl's sources, and ``opencl_source=`` a file of the user's
  own, which is put in the kernel's code. A target with no symbol is
  refused when a kernel is lowered for it: ``bessel_j has no OpenCL
  implementation; give @library(opencl=...)``.
* **``within=`` is the agreement the symbol owes the body**, in loopty's
  relative measure, ``|a - b| <= within * (|b| + 1)`` per value
  (:mod:`loopty.tolerance`). A statement that calls a library function, or
  reads what one wrote, is compared at the ``approx`` class, whatever its
  sort says, since a library and its reference round alike only by chance;
  ``within`` is at most that class's allowance, so the comparison is at
  that tolerance or wider. The tests of a library function compare its
  symbol with the body at ``within`` over the arguments a kernel uses.

A claim cannot name a library function yet: no oracle reads one, so ``all(y[i]
== bessel_j(0, x[i]) ...)`` in a postcondition is refused, and the claim is
stated of the kernel's outputs instead. Nor can an array function
(:mod:`loopty.xp`) call one; a kernel's body does.

The entries loopty ships are :func:`bessel_j` and :func:`bessel_y`, of an
integer order, :func:`expm1`, :func:`log1p`, :func:`hypot` and
:func:`asinh`, which :mod:`loopty.math` exports, and :func:`hankel1`,
written in Python over the two Bessel functions. The Bessel references
call scipy, an optional dependency needed only for their native runs.

A call's term is ``bessel_j(n, x)``, a call of the function's name, which is
what the interpreter, the promotion of types, the trace's refusals, the
exactness of outputs and the lowering look up here (:func:`registered`). Two
functions of one name from two places are refused; defining one again where
it was defined, as a notebook cell run twice does, replaces it. The lowering
registers a loopy callable per function a kernel calls (:class:`LibraryCallable`),
whose fields are the function's name, symbols and headers and the text of its
source, so loopy's caches key on all of them.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import keyword
import math
import numbers
import os
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pymbolic.primitives as prim

__all__ = [
    "LibraryError",
    "LibraryFunction",
    "asinh",
    "bessel_j",
    "bessel_y",
    "expm1",
    "hankel1",
    "hypot",
    "library",
    "log1p",
    "registered",
]

#: The widest ``within=`` a library function may declare: the allowance of the
#: ``approx`` class (:data:`loopty.tolerance.TOLERANCE`), which a statement
#: that calls one is compared at. Kept here so that defining one imports no
#: more than numpy; a test holds the two equal.
WIDEST = 1e-6

#: The targets a symbol is named for, by the keyword that names it.
TARGETS = {"c": "C", "opencl": "OpenCL"}

#: The keywords of :func:`library`, as a message lists them.
_KEYWORDS = (
    "c=", "opencl=", "c_float32=", "opencl_float32=", "c_include=",
    "opencl_include=", "opencl_source=", "within=",
)

#: Every library function, by the name a term's call gives it.
_REGISTRY: dict[str, LibraryFunction] = {}

#: The names of the functions the interpreter knows besides :mod:`loopty.math`'s,
#: which a library function may not take.
_INTERPRETED = frozenset({"abs", "fabs", "ipow"})


class LibraryError(TypeError):
    """A library function refused: how it is declared, or how it is called."""


def _identifier(name: str) -> bool:
    """Whether ``name`` is a C identifier a symbol may have."""
    return name.isascii() and name.isidentifier() and not keyword.iskeyword(name)


# {{{ sorts


def _kind_of_sort(sort: Any) -> str | None:
    """``"integer"`` or ``"real"`` for a sort, or ``None`` for any other.

    Read without importing the sorts' modules: lanky's ``Int``, ``Nat`` and
    ``Real`` by their names (a refinement by its base, ``Real.exact`` too),
    an index type ``Fin[m]`` by its bound, Python's ``int`` and ``float``, and
    a numpy type by its kind.
    """
    if sort is int:
        return "integer"
    if sort is float:
        return "real"
    if sort is bool or sort is complex:
        return None
    base = getattr(sort, "base", None)  # a lanky refinement T & prop
    if base is not None and base is not sort:
        return _kind_of_sort(base)
    name = getattr(sort, "name", None)
    if name in ("Int", "Nat"):
        return "integer"
    if name == "Real":
        return "real"
    if isinstance(name, str):
        return None
    if hasattr(sort, "bound") or hasattr(sort, "size"):  # an index type Fin[m]
        return "integer"
    try:
        kind = np.dtype(sort).kind
    except TypeError:
        return None
    return {"i": "integer", "u": "integer", "f": "real"}.get(kind)


def _sort_word(sort: Any) -> str:
    """A sort as a message names it: ``Complex``, ``bool``."""
    name = getattr(sort, "name", None)
    if isinstance(name, str):
        return name
    return getattr(sort, "__name__", None) or repr(sort)


def _sort_of_value(value: Any) -> str | None:
    """The sort a number has, as a refusal names it, or ``None`` if not a number."""
    if isinstance(value, bool | np.bool_):
        return "Bool"
    if isinstance(value, int | np.integer):
        return "Int"
    if isinstance(value, float | np.floating):
        return "Real"
    if isinstance(value, complex | np.complexfloating):
        return "Complex"
    return None


def _sort_of_dtype(dtype: np.dtype | None) -> str | None:
    """The sort of a value of ``dtype``, as a refusal names it."""
    if dtype is None:
        return None
    return {"b": "Bool", "i": "Int", "u": "Int", "f": "Real", "c": "Complex"}.get(
        dtype.kind
    )


#: What each kind of parameter takes, by the sort of the value it is given.
_TAKES = {"integer": frozenset({"Int"}), "real": frozenset({"Int", "Real"})}

#: How a refusal names each kind of parameter.
_KIND_WORDS = {"integer": "an integer", "real": "a real"}


# }}}


class LibraryFunction:
    """A function of a target's library, with its Python reference: see the module.

    Made by :func:`library`. Calling it calls the reference on numbers and
    makes a call term on traced values.

    Attributes:
        name: The name a term's call gives it, the function's own.
        reference: The Python function, which computes it natively.
        within: The relative agreement its symbol owes the reference.
    """

    def __init__(
        self,
        function: Callable[..., Any],
        *,
        symbols: Mapping[str, tuple[str | None, str | None]],
        includes: Mapping[str, str | None],
        source: Path | None,
        within: float,
    ) -> None:
        self.reference = function
        self.name: str = function.__name__
        functools.update_wrapper(self, function)
        self.within = float(within)
        self.signature = inspect.signature(function)
        self.parameters: tuple[str, ...] = tuple(self.signature.parameters)
        self._symbols = dict(symbols)
        self._includes = dict(includes)
        self._source = source
        self._source_text = None if source is None else source.read_text()
        code = getattr(function, "__code__", None)
        self.where = (
            f"{os.path.basename(code.co_filename)}:{code.co_firstlineno}"
            if code is not None
            else self.name
        )
        self.origin = (getattr(function, "__module__", None), function.__qualname__)
        self.kinds, self.result = self._sorts()

    # {{{ declaration

    def _sorts(self) -> tuple[tuple[str, ...], str]:
        """The kind of each parameter and of the result, refused where not a sort."""
        for parameter in self.signature.parameters.values():
            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                raise LibraryError(
                    f"@library {self.name} at {self.where}: a library function "
                    f"takes plain parameters, one value each, and {parameter} is "
                    "not one; the symbol it calls takes its arguments in order"
                )
        try:
            annotations = inspect.get_annotations(self.reference, eval_str=True)
        except Exception as exc:  # noqa: BLE001 - said in the refusal
            raise LibraryError(
                f"@library {self.name} at {self.where}: its sorts could not be "
                f"read ({type(exc).__name__}: {exc}); import them where the "
                "function is defined, from lanky.prelude import Int, Real"
            ) from exc
        kinds = []
        for name in self.parameters:
            if name not in annotations:
                raise LibraryError(
                    f"@library {self.name} at {self.where}: {name} has no sort; "
                    f"annotate every parameter, as a kernel's are: def "
                    f"{self.name}(n: Int, x: Real) -> Real"
                )
            kind = _kind_of_sort(annotations[name])
            if kind is None:
                raise LibraryError(
                    f"@library {self.name} at {self.where}: {name} is a "
                    f"{_sort_word(annotations[name])}; a library function takes "
                    "integers (Int) and reals (Real) for now"
                )
            kinds.append(kind)
        if "return" not in annotations:
            raise LibraryError(
                f"@library {self.name} at {self.where}: its result has no sort; "
                f"annotate it, def {self.name}(...) -> Real"
            )
        result = _kind_of_sort(annotations["return"])
        if result != "real":
            raise LibraryError(
                f"@library {self.name} at {self.where}: it returns a "
                f"{_sort_word(annotations['return'])}, and a library function "
                "returns a Real for now; a complex result is two real calls, as "
                "loopty.library.hankel1 is written"
            )
        return tuple(kinds), result

    def symbol(self, target: str | None, single: bool = False) -> str | None:
        """The symbol ``target`` calls, ``None`` where the function has none.

        ``target`` is a target's name, ``"c"``, ``"c-source"`` or
        ``"opencl"``; ``single`` asks for the single-precision symbol.
        """
        return self._symbols[_family(target)][1 if single else 0]

    @property
    def identity(self) -> str:
        """A digest of what compiled code depends on: name, symbols, headers, source."""
        digest = hashlib.sha256()
        for part in (
            self.name,
            repr(sorted(self._symbols.items())),
            repr(sorted(self._includes.items())),
            repr(self.kinds),
            self._source_text or "",
        ):
            digest.update(part.encode())
            digest.update(b"\0")
        return digest.hexdigest()

    @property
    def loopy_name(self) -> str:
        """The name loopy resolves the call by: no name a target knows already."""
        return f"loopty_library_{self.name}"

    def __repr__(self) -> str:
        named = [
            f"{TARGETS[family]} {symbols[0]}"
            for family, symbols in self._symbols.items()
            if symbols[0] is not None
        ]
        return (
            f"<library function {self.name} at {self.where}: "
            f"{', '.join(named)}, within {self.within:g}>"
        )

    # }}}

    # {{{ calls

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """The reference's value on numbers; a call term on traced values."""
        try:
            bound = self.signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise LibraryError(
                f"{self.name}({', '.join(self.parameters)}) was called with "
                f"other arguments: {exc}"
            ) from None
        bound.apply_defaults()
        values = tuple(bound.arguments[name] for name in self.parameters)
        self._refuse_arrays(values)
        if any(isinstance(value, prim.ExpressionNode) for value in values):
            return self._traced(values)
        return self._number(*values)

    def _refuse_arrays(self, values: Sequence[Any]) -> None:
        """Refuse a whole array, and an array function's (:mod:`loopty.xp`)."""
        for value in values:
            if type(value).__module__.split(".", 1)[0] == "pytato":
                raise LibraryError(refused_in_array_function(self.name))
            whole = isinstance(value, np.ndarray) and value.ndim
            if not whole and not isinstance(value, prim.ExpressionNode):
                from loopty.arr import Arr

                whole = isinstance(value, Arr)
            if whole:
                cells = ", ".join(
                    "k[i]" if kind == "integer" else "x[i]" for kind in self.kinds
                )
                raise LibraryError(
                    f"{self.name} takes one value per argument, such as "
                    f"{self.name}({cells}), and not an array: a kernel computes "
                    "cell by cell"
                )

    def _traced(self, values: Sequence[Any]) -> Any:
        """The call a traced body makes, or the refusal of a claim naming it."""
        from lanky import terms

        asked = getattr(terms, "reading_annotation", None)
        if asked is not None and asked():
            raise LibraryError(
                f"a claim cannot state {self.name} yet; state it of the "
                "kernel's outputs"
            )
        for name, kind, value in zip(self.parameters, self.kinds, values, strict=True):
            if not isinstance(value, prim.ExpressionNode):
                self._check(name, kind, _sort_of_value(value), repr(value))
        return terms.Call(terms.Var(self.name), tuple(values))

    def _check(self, name: str, kind: str, sort: str | None, shown: str) -> None:
        """Refuse an argument of a sort the parameter does not take."""
        if sort is None or sort in _TAKES[kind]:
            return
        hint = (
            f"; pass real({shown}) for its real part"
            if sort == "Complex" and kind == "real"
            else ""
        )
        raise LibraryError(
            f"{self.name} takes {_KIND_WORDS[kind]} {name}; got a {sort}, "
            f"{shown}{hint}"
        )

    def _number(self, *values: Any) -> Any:
        """The reference's value, of the type the compiled run computes it in."""
        for name, kind, value in zip(self.parameters, self.kinds, values, strict=True):
            self._check(name, kind, _sort_of_value(value), repr(value))
        try:
            result = self.reference(*values)
        except ModuleNotFoundError as exc:
            missing = (exc.name or "a module").split(".", 1)[0]
            raise ModuleNotFoundError(
                f"the reference run of {self.name} needs {missing}, which is not "
                f"installed here: pip install {missing}",
                name=missing,
            ) from exc
        value = np.asarray(result)
        if value.ndim or value.dtype.kind not in "biuf":
            raise LibraryError(
                f"the reference of {self.name} returned {result!r}, and it is "
                "declared to return one Real per call"
            )
        single = self._single(
            np.asarray(v).dtype if isinstance(v, np.generic) else None for v in values
        )
        return (np.float32 if single else np.float64)(value[()])

    def native(self, *values: Any) -> Any:
        """The reference cell by cell: the interpreter's function for this one."""
        arrays = [np.asarray(value) for value in values]
        if not any(array.ndim for array in arrays):
            return self._number(*values)
        shaped = np.broadcast_arrays(*arrays)
        cells = [
            self._number(*(array[index] for array in shaped))
            for index in np.ndindex(shaped[0].shape)
        ]
        return np.array(cells).reshape(shaped[0].shape)

    def _single(self, dtypes: Any) -> bool:
        """Whether the call is in single precision: every real argument a ``float32``.

        ``dtypes`` gives each argument's type, ``None`` for a Python number or
        an unknown one, which is a double.
        """
        reals = [
            dtype
            for dtype, kind in zip(dtypes, self.kinds, strict=True)
            if kind == "real"
        ]
        return bool(reals) and all(
            dtype is not None and dtype == np.float32 for dtype in reals
        )

    # }}}


def _family(target: str | None) -> str:
    """The family of symbols a target calls: ``"opencl"``, or ``"c"`` for C's."""
    return "opencl" if target == "opencl" else "c"


# {{{ the decorator


def library(
    function: Callable[..., Any] | None = None,
    /,
    *,
    c: str | None = None,
    opencl: str | None = None,
    c_float32: str | None = None,
    opencl_float32: str | None = None,
    c_include: str | None = None,
    opencl_include: str | None = None,
    opencl_source: str | os.PathLike[str] | None = None,
    within: float | None = None,
    **unknown: Any,
) -> Callable[[Callable[..., Any]], LibraryFunction]:
    """Declare a function of a target's library, with its Python reference.

    See the module for what each keyword means::

        @library(c="jn", opencl="bessel_jn",
                 opencl_include="pyopencl-bessel-j.cl", within=1e-14)
        def bessel_j(n: Int, x: Real) -> Real:
            return scipy.special.jv(n, x)

    Raises:
        LibraryError: If a keyword is not one of these, no target has a
            symbol, ``within`` is missing or wider than the ``approx``
            class, or, once the function is given, its parameters have no
            sorts or its name is another function's.
    """
    if function is not None:
        raise LibraryError(
            "@library takes the symbol each target calls and the agreement it "
            "keeps: write @library(c='jn', within=1e-14) above the function"
        )
    if unknown:
        raise LibraryError(
            f"@library has no keyword {', '.join(sorted(unknown))}: it takes "
            f"{', '.join(_KEYWORDS)}"
        )
    named = {"c": c, "opencl": opencl, "c_float32": c_float32,
             "opencl_float32": opencl_float32}
    for keyword_, symbol in named.items():
        if symbol is not None and not (
            isinstance(symbol, str) and _identifier(symbol)
        ):
            raise LibraryError(
                f"@library({keyword_}={symbol!r}): a symbol is a C identifier, "
                "such as 'jn'"
            )
    for single, double in (("c_float32", "c"), ("opencl_float32", "opencl")):
        if named[single] is not None and named[double] is None:
            raise LibraryError(
                f"@library({single}=...) names the single-precision symbol beside "
                f"{double}=; give {double}= too"
            )
    if c is None and opencl is None:
        raise LibraryError(
            "@library names no symbol: give the one it calls on at least one "
            "target, c='jn' or opencl='bessel_jn'"
        )
    if within is None:
        raise LibraryError(
            "@library needs within=, the relative agreement its symbol owes the "
            "Python reference, such as within=1e-14"
        )
    if (
        isinstance(within, bool)
        or not isinstance(within, numbers.Real)
        or not math.isfinite(within)
        or within <= 0
    ):
        raise LibraryError(
            f"@library(within={within!r}): within is a positive number, the "
            "relative agreement, such as within=1e-14"
        )
    if within > WIDEST:
        raise LibraryError(
            f"@library(within={within:g}) is looser than loopty compares any "
            f"output ({WIDEST:g}, the approx class), so no run that calls it could "
            f"be judged; give the agreement the library keeps, at most {WIDEST:g}"
        )
    if opencl_include is not None and opencl_source is not None:
        raise LibraryError(
            "@library takes opencl_include= or opencl_source=, not both: a file "
            "the OpenCL compiler finds, or one whose text goes into the kernel"
        )
    source = None
    if opencl_source is not None:
        source = Path(opencl_source)
        if not source.is_file():
            raise LibraryError(f"@library(opencl_source={str(source)!r}) names no file")
    headers = (("c_include", c_include), ("opencl_include", opencl_include))
    for keyword_, header in headers:
        if header is not None and (not isinstance(header, str) or not header.strip()):
            raise LibraryError(
                f"@library({keyword_}={header!r}) names a header by its file name, "
                "such as 'mylib.h'"
            )

    def decorate(fn: Callable[..., Any]) -> LibraryFunction:
        if not inspect.isfunction(fn):
            raise LibraryError(f"@library decorates a function, and was given {fn!r}")
        if fn.__name__ == "<lambda>":
            raise LibraryError(
                "@library needs a function with a name (def ...): a kernel's "
                "term calls it by its name"
            )
        entry = LibraryFunction(
            fn,
            symbols={"c": (c, c_float32), "opencl": (opencl, opencl_float32)},
            includes={"c": c_include, "opencl": opencl_include},
            source=source,
            within=float(within),
        )
        _register(entry)
        return entry

    return decorate


def _register(entry: LibraryFunction) -> None:
    """Keep ``entry`` under its name, refusing a name another function has."""
    name = entry.name
    if entry.origin[0] != __name__:
        # loopty's own entries are defined while loopty.math is imported, and
        # take none of its names; a user's is checked against them.
        from loopty.math import FUNCTIONS

        if name in FUNCTIONS or name in _INTERPRETED:
            raise LibraryError(
                f"@library {name} at {entry.where}: loopty.math has a function of "
                "that name; name this one otherwise"
            )
    known = _REGISTRY.get(name)
    if known is not None and known.origin != entry.origin:
        raise LibraryError(
            f"@library {name} at {entry.where}: {name} is a library function "
            f"already, at {known.where}; name this one otherwise"
        )
    _REGISTRY[name] = entry
    _VERSION[0] += 1


def registered(name: Any) -> LibraryFunction | None:
    """The library function a term's call of ``name`` is, or ``None``."""
    return _REGISTRY.get(name) if isinstance(name, str) else None


def _called(node: Any) -> LibraryFunction | None:
    """The library function ``node`` calls, if it is a call of one."""
    if isinstance(node, prim.Call) and isinstance(node.function, prim.Variable):
        return registered(node.function.name)
    return None


def refused_in_array_function(name: str) -> str:
    """What an array function (:mod:`loopty.xp`) is told when it calls one."""
    return (
        f"an array function cannot call {name} yet, a function of a target's "
        "library (@library): call it from a kernel's body, cell by cell"
    )


def refuse_in_array_function(name: Any) -> None:
    """Refuse ``xp.name`` in an array function where ``name`` is a library function.

    Not where numpy has a function of the name, ``expm1`` say, which is the
    array namespace's own.
    """
    if registered(name) is not None and not hasattr(np, name):
        raise LibraryError(refused_in_array_function(name))


# }}}


# {{{ the lookups: interpreter, promotion, trace, exactness, xp


def native_function(name: Any) -> Callable[..., Any] | None:
    """The function the interpreter calls for a term's call of ``name``, if one."""
    entry = registered(name)
    return None if entry is None else entry.native


def library_types(
    name: Any, operands: Sequence[tuple[Any, np.dtype | None]]
) -> tuple[Any, np.dtype] | None:
    """The native type and compiled dtype of a call of ``name``, if a library one.

    ``operands`` is each argument's, as :class:`loopty.promotion.Promotion`
    has them. A double, or a ``float32`` where every real argument is one
    (:meth:`LibraryFunction._single`), in both runs. The reference is not
    run: the type is the declaration's, which the native run converts to.
    """
    entry = registered(name)
    if entry is None or len(operands) != len(entry.kinds):
        return None
    dtypes = [
        compiled if compiled is not None else _native_dtype(native)
        for native, compiled in operands
    ]
    dtype = np.dtype(np.float32 if entry._single(dtypes) else np.float64)
    return (dtype.type(1),), dtype


def _native_dtype(native: Any) -> np.dtype | None:
    """The one dtype a native type's samples share, ``None`` for a weak or mixed one."""
    if not native:
        return None
    dtypes = {
        sample.dtype if isinstance(sample, np.generic) else None for sample in native
    }
    return dtypes.pop() if len(dtypes) == 1 else None


def refuse_library_operands(node: Any, promotion: Any, where: str) -> None:
    """Refuse a traced call of a library function on an argument of another sort.

    The trace's counterpart of the native refusal, read off the types
    :class:`loopty.promotion.Promotion` gives the arguments: ``bessel_j(x[i],
    x[i]) at f.py:9: bessel_j takes an integer n; got a Real, x[i]``.
    """
    entry = _called(node)
    if entry is None or len(node.parameters) != len(entry.kinds):
        return
    from loopty.promotion import _one_dtype
    from loopty.trace import TraceError, _written

    shown = f"{entry.name}({', '.join(_written(p) for p in node.parameters)})"
    for name, kind, operand in zip(
        entry.parameters, entry.kinds, node.parameters, strict=True
    ):
        native, compiled = promotion.types(operand)
        dtype = _one_dtype(native)
        sort = _sort_of_dtype(dtype if dtype is not None else compiled)
        try:
            entry._check(name, kind, sort, _written(operand))
        except LibraryError as exc:
            raise TraceError(f"{shown} at {where}: {exc}") from None


def library_outputs(term: Any) -> frozenset[str]:
    """The arrays of ``term`` a library call's value reaches, which are ``approx``.

    An array a statement writes that calls a library function, or that reads
    an array one of these is, to any depth: a temporary computed with
    ``bessel_j`` and copied out carries the library's rounding with it. Kept
    per term while it lives, until a function is registered, since the
    exactness of every output asks it.
    """
    key = id(term)
    kept = _REACHED.get(key)
    if kept is not None and kept[0]() is term and kept[1] == _VERSION[0]:
        return kept[2]
    reached = _reached(term)
    try:
        ref = weakref.ref(term, lambda _dead, key=key: _REACHED.pop(key, None))
    except TypeError:  # a term that takes no weak reference is not kept
        return reached
    _REACHED[key] = (ref, _VERSION[0], reached)
    return reached


#: :func:`library_outputs` of each living term, by its id, with the
#: registration it was computed at.
_REACHED: dict[int, tuple[Any, int, frozenset[str]]] = {}

#: How many registrations there have been, which outdates what was kept.
_VERSION = [0]


def _reached(term: Any) -> frozenset[str]:
    """:func:`library_outputs`, computed."""
    from loopty.term import Access

    reached: set[str] = set()
    changed = True
    while changed:
        changed = False
        for stmt in term.stmts:
            written = stmt.assignee.array
            if written in reached:
                continue
            for node in _nodes((stmt.expr, stmt.guard)):
                read = (
                    node.array
                    if isinstance(node, Access)
                    else getattr(node.aggregate, "name", None)
                    if isinstance(node, prim.Subscript)
                    else None
                )
                if _called(node) is not None or read in reached:
                    reached.add(written)
                    changed = True
                    break
    return frozenset(reached)


def _nodes(expr: Any) -> Iterator[Any]:
    """Every node of an expression, sums and accesses included."""
    from loopty.trace import _nodes as nodes

    return nodes(expr)


def called_names(term: Any, guards: bool = True) -> frozenset[str]:
    """The library functions ``term``'s statements call, by name.

    ``guards`` false leaves out what only a statement's guard calls.
    """
    names: set[str] = set()
    for stmt in term.stmts:
        sources = (stmt.expr, tuple(stmt.assignee.indices))
        if guards:
            sources = (*sources, stmt.guard)
        for node in _nodes(sources):
            entry = _called(node)
            if entry is not None:
                names.add(entry.name)
    return frozenset(names)


def called_symbols(name: Any) -> frozenset[str]:
    """The symbols a call of ``name`` may write, on any target, if a library one."""
    entry = registered(name)
    if entry is None:
        return frozenset()
    return frozenset(
        symbol
        for symbols in entry._symbols.values()
        for symbol in symbols
        if symbol is not None
    )


# }}}


# {{{ lowering


def lowered_call(lowerer: Any, expr: Any) -> Any:
    """``expr`` lowered, if it calls a library function; ``None`` otherwise.

    A call of the loopy name the function is registered under
    (:func:`register_callables`), with its arguments lowered as they are; the
    callable gives loopy the types they are passed in, which C converts them
    to. Refused where the target has no symbol, for the precision the
    arguments ask for.
    """
    entry = _called(expr)
    if entry is None:
        return None
    builder = lowerer.lowering
    target = getattr(builder, "target", None)
    promotion = getattr(builder, "promotion", None)
    single = promotion is not None and entry._single(
        [promotion.types(parameter)[1] for parameter in expr.parameters]
    )
    refuse_missing_symbol(entry, target, single)
    return prim.Call(
        prim.Variable(entry.loopy_name),
        tuple(lowerer.rec(parameter) for parameter in expr.parameters),
    )


def refuse_missing_symbol(
    entry: LibraryFunction, target: str | None, single: bool
) -> None:
    """Refuse lowering a call for a target, or a precision, with no symbol."""
    from loopty.lower import LoweringError

    family = _family(target)
    if entry.symbol(target) is None:
        raise LoweringError(
            f"{entry.name} has no {TARGETS[family]} implementation; give "
            f"@library({family}=...)"
        )
    if single and entry.symbol(target, single=True) is None:
        raise LoweringError(
            f"{entry.name} has no single-precision {TARGETS[family]} implementation; "
            f"give @library({family}_float32=...), or call it on doubles"
        )


def register_callables(kernel: Any, term: Any, target: str | None) -> Any:
    """``kernel`` with a loopy callable for each library function ``term`` calls.

    A function only a guard calls is refused, as loopy's own are: loopy types
    a call by the values that make it and never by a guard (note 20 in
    ``docs/loopy-notes.md``), so the callable would never learn its symbol.
    """
    names = called_names(term)
    if not names:
        return kernel
    guarded = sorted(names - called_names(term, guards=False))
    if guarded:
        from loopty.lower import LoweringError

        raise LoweringError(
            f"a guard in {term.name} calls {guarded[0]}, and no statement's value "
            "does: loopy types a call by the values that make it and never by a "
            "guard (note 20 in docs/loopy-notes.md). Compute the value the guard "
            f"calls {guarded[0]} on in a statement first, into an array the guard "
            "then reads"
        )
    import loopy as lp

    for name in sorted(names):
        entry = _REGISTRY[name]
        kernel = lp.register_callable(
            kernel, entry.loopy_name, _loopy_callable(entry, target)
        )
    return kernel


def _loopy_callable(entry: LibraryFunction, target: str | None) -> Any:
    """The loopy callable of ``entry`` on ``target``, not yet typed."""
    family = _family(target)
    double, single = entry._symbols[family]
    preambles: list[tuple[str, str]] = []
    declare = False
    if family == "c":
        header = entry._includes["c"]
        if header is None:
            preambles.append(("50_cmath", "#include <math.h>"))
            declare = True
        else:
            preambles.append((f"50_include_{header}", _include(header)))
    else:
        header = entry._includes["opencl"]
        if header is not None:
            preambles.append((f"50_include_{header}", _include(header)))
        if entry._source_text is not None:
            preambles.append((f"55_library_{entry.name}", entry._source_text))
    return _callable_class()(
        name=entry.loopy_name,
        function=entry.name,
        kinds=entry.kinds,
        symbols=(double, single),
        preambles=tuple(preambles),
        declare=declare,
        identity=entry.identity,
    )


def _include(header: str) -> str:
    """The line that includes ``header``: ``<name>`` unless it is quoted already."""
    header = header.strip()
    if header[0] in "<\"":
        return f"#include {header}"
    return f"#include <{header}>"


@functools.cache
def _callable_class() -> type:
    """:class:`LibraryCallable`, made the first time loopy is needed.

    loopy is imported when a kernel is lowered and not before, and defining
    a library function does not lower anything. The class is a module
    attribute once made (:func:`__getattr__`), so loopy's caches pickle and
    read back its instances as any other callable's.
    """
    from dataclasses import dataclass

    from constantdict import constantdict
    from loopy.kernel.function_interface import ScalarCallable
    from loopy.types import NumpyType

    @dataclass(frozen=True, init=False)
    class LibraryCallable(ScalarCallable):
        """A library function as loopy calls it: its symbol, typed by its sorts.

        Every field is hashed into loopy's cache keys, the symbols, the lines
        that include a header and the text of a source file among them, so
        changing a registration changes the key (``identity`` is its digest).
        """

        function: str
        kinds: tuple[str, ...]
        symbols: tuple[str | None, str | None]
        preambles: tuple[tuple[str, str], ...]
        declare: bool
        identity: str

        def __init__(
            self,
            name: str,
            function: str,
            kinds: tuple[str, ...],
            symbols: tuple[str | None, str | None],
            preambles: tuple[tuple[str, str], ...],
            declare: bool,
            identity: str,
            arg_id_to_dtype: Any = None,
            arg_id_to_descr: Any = None,
            name_in_target: str | None = None,
        ) -> None:
            super().__init__(
                name,
                arg_id_to_dtype=arg_id_to_dtype,
                arg_id_to_descr=arg_id_to_descr,
                name_in_target=name_in_target,
            )
            object.__setattr__(self, "function", function)
            object.__setattr__(self, "kinds", tuple(kinds))
            object.__setattr__(self, "symbols", tuple(symbols))
            object.__setattr__(self, "preambles", tuple(preambles))
            object.__setattr__(self, "declare", declare)
            object.__setattr__(self, "identity", identity)

        def with_types(self, arg_id_to_dtype: Mapping, clbl_inf_ctx: Any) -> tuple:
            given = {
                key: value for key, value in arg_id_to_dtype.items()
                if isinstance(key, int) and key >= 0
            }
            if len(given) < len(self.kinds) or any(
                value is None for value in given.values()
            ):
                # Not all argument types are known yet; loopy asks again.
                return self.copy(arg_id_to_dtype=constantdict(given)), clbl_inf_ctx
            reals = [
                given[position].numpy_dtype
                for position, kind in enumerate(self.kinds)
                if kind == "real"
            ]
            single = bool(reals) and all(dtype == np.float32 for dtype in reals)
            symbol = self.symbols[1 if single else 0]
            if symbol is None:
                from loopty.lower import LoweringError

                raise LoweringError(
                    f"{self.function} has no {'single-precision ' if single else ''}"
                    "symbol on this target"
                )
            real = NumpyType(np.dtype(np.float32 if single else np.float64))
            typed: dict[int, Any] = {
                position: NumpyType(np.dtype(np.int32)) if kind == "integer" else real
                for position, kind in enumerate(self.kinds)
            }
            typed[-1] = real
            return self.copy(
                name_in_target=symbol, arg_id_to_dtype=constantdict(typed)
            ), clbl_inf_ctx

        def generate_preambles(self, target: Any) -> Iterator[tuple[str, str]]:
            yield from self.preambles
            if not self.declare or self.name_in_target is None:
                return
            # -std=c99 keeps POSIX's functions of math.h, jn and yn, out of
            # it, and C has no implicit declarations: the symbol is declared
            # from the sorts, as C's int and double (float).
            result = self.arg_id_to_dtype[-1].numpy_dtype
            real = "float" if result == np.float32 else "double"
            arguments = ", ".join(
                "int" if kind == "integer" else real for kind in self.kinds
            )
            yield (
                f"51_library_{self.name_in_target}",
                f"{real} {self.name_in_target}({arguments});",
            )

    LibraryCallable.__module__ = __name__
    LibraryCallable.__qualname__ = "LibraryCallable"
    return LibraryCallable


def __getattr__(name: str) -> Any:
    """:class:`LibraryCallable`, made when first asked for (:func:`_callable_class`)."""
    if name == "LibraryCallable":
        made = _callable_class()
        globals()[name] = made
        return made
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# }}}


# {{{ the entries loopty ships


def _scipy_special() -> Any:
    """``scipy.special``, the reference runs' library."""
    import scipy.special

    return scipy.special


@library(
    c="jn",
    c_float32="jnf",
    opencl="bessel_jn",
    opencl_include="pyopencl-bessel-j.cl",
    within=1e-14,
)
def bessel_j(n: int, x: float) -> float:
    """The Bessel function of the first kind of integer order ``n``, ``J_n(x)``.

    glibc's ``jn`` (``jnf`` of a ``float32``) on C, pyopencl's ``bessel_jn``
    on OpenCL, and scipy's ``jv`` natively.
    """
    return _scipy_special().jv(n, x)


@library(
    c="yn",
    c_float32="ynf",
    opencl="bessel_yn",
    opencl_include="pyopencl-bessel-y.cl",
    within=1e-14,
)
def bessel_y(n: int, x: float) -> float:
    """The Bessel function of the second kind of integer order ``n``, ``Y_n(x)``.

    glibc's ``yn`` (``ynf`` of a ``float32``) on C, pyopencl's ``bessel_yn``
    on OpenCL, and scipy's ``yv`` natively. ``-inf`` at ``x = 0`` and ``nan``
    for a negative ``x``.
    """
    return _scipy_special().yv(n, x)


def hankel1(n: Any, x: Any) -> Any:
    """The Hankel function of the first kind of integer order ``n``: ``J_n + i Y_n``.

    Written in Python over :func:`bessel_j` and :func:`bessel_y`, so it is
    two real calls and a complex number made of them, in every run: a
    ``complex128`` natively and on C, pyopencl's ``cdouble_t`` on OpenCL.
    ``hankel1(0, k * r)`` is the outgoing wave of the 2D Helmholtz kernel.
    """
    return bessel_j(n, x) + 1j * bessel_y(n, x)


@library(
    c="expm1",
    c_float32="expm1f",
    opencl="expm1",
    opencl_float32="expm1",
    within=1e-15,
)
def expm1(x: float) -> float:
    """``exp(x) - 1``, accurate where ``x`` is small: numpy's and the C library's."""
    return np.expm1(x)


@library(
    c="log1p",
    c_float32="log1pf",
    opencl="log1p",
    opencl_float32="log1p",
    within=1e-15,
)
def log1p(x: float) -> float:
    """``log(1 + x)``, accurate where ``x`` is small: numpy's and the C library's."""
    return np.log1p(x)


@library(
    c="hypot",
    c_float32="hypotf",
    opencl="hypot",
    opencl_float32="hypot",
    within=1e-6,
)
def hypot(x: float, y: float) -> float:
    """Length of a two-component vector, without explicitly squaring the inputs."""
    # Match the library signature even for small integers, which NumPy
    # may otherwise compute in half precision.
    single = isinstance(x, np.float32) and isinstance(y, np.float32)
    return np.hypot(x, y, dtype=np.float32 if single else np.float64)


@library(
    c="asinh",
    c_float32="asinhf",
    opencl="asinh",
    opencl_float32="asinh",
    within=1e-6,
)
def asinh(x: float) -> float:
    """Inverse hyperbolic sine, including arguments close to zero."""
    return np.arcsinh(x, dtype=np.float32 if isinstance(x, np.float32) else np.float64)


# }}}
