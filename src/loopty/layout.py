"""Checked layout maps: where each cell of an array is stored, and what holds of it.

A layout is a map from an array's cells to the addresses of its buffer, and
one that sends two cells to one address, or one that leaves a cell outside
the buffer, is a bug that no run of a kernel through it need show. loopy's
shaped arrays (loopy #1053) take a layout's injectivity as a trusted
contract. Here it is a checked fact, decided by isl and proved by Lean.

A layout is written as what it is, a Python function from a cell's indices
to its address, whose annotations say which cells and which addresses::

    @layout
    def dof_array(e: Fin[ne], a: Fin[N], b: Fin[N], c: Fin[N]) -> Fin[ne * N**3]:
        return N**3 * e + (a + N * b + N**2 * c)

The parameters are the cell's indices, one ``Fin`` per axis, or one
parameter over a domain whose points are the cells, ``cell: Where[a: Fin[2],
b: Fin[Q], a + b < Q]``, unpacked in the body. The return annotation is the
buffer, ``Fin[k]`` or a tuple such as ``(Fin[ne], Fin[N**3])``. The annotations
are read as a kernel's are, so the sizes need no definition. The body runs once
on symbolic indices. A quasi-affine address is a sum of indices times numbers, with
``//`` and
``%`` by numbers. The numbers it computes with are module constants, as
``N`` is here, and ``ne``, which only the annotations name, is not read there.

The body may compute with a size the annotations name, too, and then the
layout is one for every value of it::

    @layout
    def dof_array(e: Fin[ne], i: Fin[n], j: Fin[n], k: Fin[n]) -> Fin[ne * n**3]:
        return n**3 * e + (i + n * j + n**2 * k)

is grudge's DOFArray at every order. Its address multiplies an index by a
size, which isl cannot state: isl decides each fact at a few sizes, ``n``
from 1 to 6, so the fact is ``tested`` there, and Lean proves it for every
``n``. An address that is a sum of the indices times polynomials in the
sizes is read so; a call gives the sizes it computes with by name,
``dof_array(e, i, j, k, n=4)``.

A layout of several pieces, each over its own cells, is ``layout(centre,
derivatives)``: sumpy keeps the value at the centre at address 0 and the two
derivatives of each order after it, which no one formula gives.

Each layout claims three facts, and ``lanky check`` asks them:

* every cell is stored at an address of the buffer (``layout-in-bounds``);
* no two cells are stored at one address (``layout-one-for-one``);
* every address of the buffer stores a cell (``layout-onto``): together, the
  layout is a bijection onto its buffer.

And two layouts of the same cells may be claimed to be one,
``dof_array.same_as("N3,N0,N1,N2")``: every cell is stored at the same address
by both (``layout-same``). A string is loopy's ``dim_tags``, a nesting
level per axis, ``N0`` the fastest, which is how grudge #418 writes the
layout of its outputs; a wrong nesting is refuted with the cell the two put
apart.

Lean states each fact from the functions' own terms and the cells as the
annotations write them; isl's inverse of a layout, in pieces with ``//`` and
``%``, is the witness that every address has its cell. A layout at every
size is stated the same way, its address as the function writes it, and two
layouts the same is then a polynomial identity, which Lean multiplies out.
Two layouts at a number are stated as written too: Python folds ``N**3 * e``
to ``27*e`` when ``N = 3``, so the body is run once more with each module
constant it reads a symbol, and the number put back unfolded, and loopy's
dim_tags give each stride as the product of the extents nested inside it,
``3 ^ 3 * e + a + 3 * b + 3 ^ 2 * c = 3 * 3 * 3 * e + a + 3 * b + 3 * 3 *
c``, whose arithmetic is Lean's and not Python's.
Where its strides are each the product of the extents nested inside, as
loopy's dim_tags make them (a mixed radix), loopty gives Lean the steps
``omega`` lacks: the products that bound each digit's term, ``0 ≤ n * (n - 1
- j)``, the case split on the first digit two cells differ in, and, for onto,
the digits of an address by division, ``address % n`` and ``address // n %
n``, which is the inverse isl gives at a number.
"""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import FinType

from loopty import flow, idx

__all__ = [
    "Int4",
    "Layout",
    "LayoutError",
    "LayoutTransform",
    "QuantBlockLayout",
    "RowBlockLayout",
    "SameLayout",
    "SubByteDType",
    "TilePackLayout",
    "UInt4",
    "dim_tags",
    "layout",
]


class LayoutError(TypeError):
    """A layout written in a way that cannot be read, with how to write it."""


def components(value: Any) -> tuple[Any, ...]:
    """The coordinates of an address, or the extents of its buffer."""
    return value if isinstance(value, tuple) else (value,)


def _shaped(values: Sequence[Any]) -> Any:
    """Keep the original scalar representation of a one-axis buffer."""
    return values[0] if len(values) == 1 else tuple(values)


def _buffer_text(shape: Any) -> str:
    return " × ".join(f"Fin({extent})" for extent in components(shape))


@dataclass(frozen=True, eq=False)
class Piece:
    """One function of a layout: its cells, its address, its buffer.

    ``names`` name the cell's indices as the function names them, ``cells``
    is the isl set of them, described (:mod:`loopty.description`), and
    ``address`` the term the function returns. ``buffer`` is the bound of the
    return annotation's ``Fin``. ``packed`` says the function takes the cell
    as one tuple, ``cell: Where[...]``. ``sizes`` are the sizes the function
    computes with, which it is run with as themselves (see the module), and
    ``extents`` the bound of each index's ``Fin``, for a box.

    ``written`` is the address as the function writes it, where Python folded
    the module constants it computes with: ``3**3 * e + (a + 3 * b + 3**2 *
    c)`` where ``address`` is ``27*e + a + 3*b + 9*c``. Lean states two
    layouts the same with it, so the arithmetic is Lean's (#275); ``None``
    where it is ``address``.
    """

    fn: Any
    names: tuple[str, ...]
    cells: isl.Set
    address: Any
    buffer: Any
    packed: bool = False
    sizes: tuple[str, ...] = ()
    extents: tuple[Any, ...] = ()
    written: Any = None

    @property
    def polynomial(self) -> bool:
        """Whether the address multiplies an index by a size, which isl cannot state."""
        return any(not _affine(a) for a in components(self.address))

    def run(self, args: Sequence[Any], sizes: dict[str, Any] | None = None) -> Any:
        """The function called with ``args``, ``sizes`` the sizes it computes with.

        A layout loopy's dim_tags make (:func:`dim_tags`) has no function of
        its own: its address is the term built from the strides, evaluated
        at the cell.
        """
        if isinstance(self.fn, _Named):
            from pymbolic import evaluate

            from loopty.hypotheses import substitute
            from loopty.lower import _plain

            values = {**(sizes or {}), **dict(zip(self.names, args, strict=True))}
            at = [substitute(a, values) for a in components(self.address)]
            if all(isinstance(value, int) for value in values.values()):
                return _shaped([evaluate(_plain(a), {}) for a in at])
            return _shaped(at)
        fn = _with_sizes(self.fn, sizes or {}) if self.sizes else self.fn
        return fn(*args)

    def stated(
        self, indices: Sequence[Any], got: Any, sizes: dict[str, Any] | None = None
    ) -> str | None:
        """Why ``got``, the function's address at ``indices``, is not the stated one.

        The facts are about :attr:`address`, the term the function returned
        when the layout was declared, and a call runs the function again, so
        anything it computes with besides the indices (a module constant, a
        helper) may have changed since. At a cell of numbers the address is
        compared with the term's value there; at symbolic indices, in a
        traced kernel, ``got`` is the term the trace records, and it is
        compared with the stated term at those indices and at the ``sizes``
        the call gave (:func:`_same_address`). ``None`` when they agree.
        """
        import numbers

        from lanky.terms import render
        from pymbolic import evaluate

        from loopty.hypotheses import substitute
        from loopty.lower import _plain

        sizes = dict(sizes or {})
        values = tuple(indices[0]) if self.packed else tuple(indices)
        if len(values) == len(self.names) and all(
            isinstance(value, numbers.Integral)
            for value in (*values, *sizes.values())
        ):
            env = {**sizes, **dict(zip(self.names, values, strict=True))}
            stated = _shaped(
                [evaluate(_plain(a), env) for a in components(self.address)]
            )
            if got == stated:
                return None
            cell = ", ".join(f"{n}={v}" for n, v in zip(self.names, values))
            return f"{got} for ({cell}), where its facts say {stated}"
        # the stated term at the call's own indices, not a second call's term:
        # a function that answers differently when called again would pass
        bindings = {**sizes, **dict(zip(self.names, values, strict=True))}
        address = _shaped([substitute(a, bindings) for a in components(self.address)])
        if _same_address(got, address):
            return None
        if isinstance(address, tuple) or isinstance(got, tuple):
            return f"{got}, where its facts say {address}"
        return f"{render(got)}, where its facts say {render(address)}"

    def at(self, values: dict[str, int]) -> Piece:
        """This piece at the sizes ``values``: its address, cells and buffer there."""
        return Piece(
            self.fn,
            self.names,
            _without(self.cells, values),
            _folded(self.address, values),
            _folded(self.buffer, values),
            self.packed,
            tuple(name for name in self.sizes if name not in values),
            tuple(_folded(extent, values) for extent in self.extents),
        )

    @property
    def label(self) -> str:
        return getattr(self.fn, "__name__", "the layout")

    def relation(self) -> isl.Map:
        """``{ [c0, c1] -> [address] }`` over the cells, cells positional."""
        relation = flow.access_relation(
            self.names, self.cells, components(self.address)
        )
        for k in range(len(self.names)):
            relation = relation.set_dim_name(isl.dim_type.in_, k, f"c{k}'")
        return relation


def _sizes(expr: Any, names: Sequence[str]) -> set[str]:
    """The names ``expr`` reads that are not the cell's indices: sizes."""
    from loopty.window import _walk

    return {
        node.name
        for node in _walk(expr)
        if isinstance(node, prim.Variable) and node.name not in names
    }


def _with_sizes(fn: Any, sizes: dict[str, Any]) -> Any:
    """``fn`` with each name of ``sizes`` bound in its globals, a size it computes with.

    A layout's function reads a size as a module would read a constant, so
    it is run in a copy of its module's namespace that has the size: as
    itself, a symbol, when the layout is declared, and as a number when a
    call gives one.
    """
    import types

    bound = types.FunctionType(
        fn.__code__,
        {**fn.__globals__, **sizes},
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def _unit(term: Any) -> bool:
    """Whether ``term`` is the number 1, by type: a term's ``==`` is a claim."""
    return isinstance(term, int) and not isinstance(term, bool) and term == 1


def _affine(expr: Any) -> bool:
    """Whether isl reads ``expr`` as it is: a number, or quasi-affine in its names."""
    from loopty.lower import _plain

    if isinstance(expr, bool):
        return False
    return isinstance(expr, int) or idx.is_affine(_plain(expr))


#: A polynomial: each monomial, its names and their powers in order, to its
#: integer coefficient.
Polynomial = dict[tuple[tuple[str, int], ...], int]


def _times(one: Polynomial, other: Polynomial) -> Polynomial:
    out: Polynomial = {}
    for first, a in one.items():
        for second, b in other.items():
            powers: dict[str, int] = dict(first)
            for name, power in second:
                powers[name] = powers.get(name, 0) + power
            key = tuple(sorted(powers.items()))
            out[key] = out.get(key, 0) + a * b
    return {key: value for key, value in out.items() if value}


def polynomial(expr: Any) -> Polynomial | None:
    """``expr`` multiplied out, a polynomial with integer coefficients, or ``None``.

    Sums, products, natural powers, names and integers; anything else (a
    division, a remainder, a read of an array) is no polynomial.
    """
    from loopty.lower import _plain

    expr = _plain(expr)
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return {(): expr} if expr else {}
    if isinstance(expr, prim.Variable):
        return {((expr.name, 1),): 1}
    if isinstance(expr, prim.Sum):
        out: Polynomial = {}
        for child in expr.children:
            found = polynomial(child)
            if found is None:
                return None
            for key, value in found.items():
                out[key] = out.get(key, 0) + value
        return {key: value for key, value in out.items() if value}
    if isinstance(expr, prim.Product):
        out = {(): 1}
        for child in expr.children:
            found = polynomial(child)
            if found is None:
                return None
            out = _times(out, found)
        return out
    if isinstance(expr, prim.Power):
        exponent = _plain(expr.exponent)
        if not isinstance(exponent, int) or isinstance(exponent, bool) or exponent < 0:
            return None
        base = polynomial(expr.base)
        if base is None:
            return None
        out = {(): 1}
        for _ in range(exponent):
            out = _times(out, base)
        return out
    return None


def _term(found: Polynomial) -> Any:
    """A polynomial as a term: a sum of its monomials, each a number times its names."""
    from lanky.terms import Var

    terms: list[Any] = []
    for key, value in sorted(found.items()):
        factors: list[Any] = [] if value == 1 else [value]
        for name, power in key:
            factors.extend([Var(name)] * power)
        if not factors:
            terms.append(value)
        elif len(factors) == 1:
            terms.append(factors[0])
        else:
            terms.append(prim.Product(tuple(factors)))
    if not terms:
        return 0
    return terms[0] if len(terms) == 1 else prim.Sum(tuple(terms))


def _folded(expr: Any, values: dict[str, int]) -> Any:
    """``expr`` at the sizes ``values``, multiplied out where it is a polynomial."""
    from loopty.hypotheses import substitute

    if isinstance(expr, tuple):
        return tuple(_folded(v, values) for v in expr)
    if not values or isinstance(expr, int):
        return expr
    found = polynomial(substitute(expr, dict(values)))
    if found is None:
        return substitute(expr, dict(values))
    return _term(found)


def _normal(expr: Any) -> Any:
    """``expr`` multiplied out where its products of unknowns cancel, else itself.

    ``n * i - n * i + i`` is ``i``, which isl states; a layout whose address
    or buffer reads so is one isl decides at every size.
    """
    if isinstance(expr, bool) or _affine(expr):
        return expr
    found = polynomial(expr)
    if found is None:
        return expr
    term = _term(found)
    return term if _affine(term) else expr


def _same_address(got: Any, stated: Any) -> bool:
    """Whether two addresses are one term at every value of what they name.

    The same term; the same polynomial multiplied out, ``n * i - n * i + i``
    and ``i``; or, quasi-affine, the same function of its names as isl reads
    it, ``(i + 1) + b`` and ``i + (1 + b)``, with a read of an array or a
    product of unknowns one name wherever it is the same term.
    """
    from lanky.terms import structurally_equal

    from loopty.lower import _plain

    if isinstance(got, tuple) or isinstance(stated, tuple):
        return (
            isinstance(got, tuple) and isinstance(stated, tuple)
            and len(got) == len(stated)
            and all(_same_address(a, b) for a, b in zip(got, stated, strict=True))
        )
    got, stated = _plain(got), _plain(stated)
    if structurally_equal(got, stated):
        return True
    found = polynomial(got)
    if found is not None and found == polynomial(stated):
        return True
    if isinstance(got, bool) or isinstance(stated, bool):
        return False
    table = idx.Reflections()
    reflected: dict[str, Any] = {}
    try:
        first = flow.expr_text(got, reflected=reflected, table=table)
        second = flow.expr_text(stated, reflected=reflected, table=table)
        names = sorted(flow.free_names(first) | flow.free_names(second))
        head = f"[{', '.join(names)}] -> " if names else ""
        apart = isl.Set(f"{head}{{ : {first} < {second} or {first} > {second} }}")
        return bool(apart.is_empty())
    except (isl.Error, flow.NonAffine, TypeError, ValueError):
        return False


def _linear_in(found: Polynomial, names: Sequence[str]) -> bool:
    """Whether each monomial of ``found`` has at most one of ``names``, once."""
    for key in found:
        powers = [power for name, power in key if name in names]
        if len(powers) > 1 or any(power > 1 for power in powers):
            return False
    return True


def _piece(fn: Any) -> Piece:
    """Read one function of a layout: see the module docstring."""
    from lanky.terms import Var, evaluate_annotations

    from loopty.domain import Polyhedron, index_domain

    name = getattr(fn, "__name__", repr(fn))
    if not callable(fn) or not hasattr(fn, "__code__"):
        raise LayoutError(
            f"a layout is a function from a cell's indices to its address, "
            f"def dof_array(e: Fin[ne], a: Fin[N]) -> Fin[N * ne], not {fn!r}"
        )
    annotations = evaluate_annotations(fn)
    params = list(inspect.signature(fn).parameters)
    buffer = annotations.get("return")
    from typing import get_args, get_origin

    if get_origin(buffer) is tuple:
        buffer = get_args(buffer)
    coordinates = components(buffer)
    if isinstance(buffer, tuple) and len(coordinates) == 1:
        raise LayoutError(f"{name}: write a one-axis buffer as Fin[k]")
    if not coordinates or any(not isinstance(axis, FinType) for axis in coordinates):
        raise LayoutError(
            f"{name}: the return annotation says which addresses the layout "
            f"stores its cells at, -> Fin[k], and {name} has "
            f"{'none' if buffer is None else buffer}"
        )
    if len(params) == 1 and index_domain(annotations.get(params[0])) is not None:
        domain = index_domain(annotations[params[0]])
        if not isinstance(domain, Polyhedron):
            raise LayoutError(
                f"{name}: a union of pieces is written as a layout of several "
                "functions, layout(first, second), one over each piece"
            )
        names = tuple(domain.names)
        cells = domain.isl_set(names)
        args: tuple[Any, ...] = (tuple(Var(n) for n in names),)
    else:
        missing = [p for p in params if not isinstance(annotations.get(p), FinType)]
        if missing or not params:
            raise LayoutError(
                f"{name}: each parameter is an index of the cell, annotated with "
                f"its Fin, or the one parameter is over a domain, cell: Where[...]; "
                f"{', '.join(missing) or 'there is none'} is neither"
            )
        names = tuple(params)
        bounds = [annotations[p].bound for p in params]
        cells = flow.domain_set(names, bounds, names=names)
        args = tuple(Var(n) for n in names)
    # the sizes the annotations name, which the body may compute with
    bounds = tuple(_normal(axis.bound) for axis in coordinates)
    known = set(cells.get_var_names(isl.dim_type.param)) | _sizes(bounds, names)
    sizes: dict[str, Any] = {}
    run = fn
    while True:
        try:
            address = run(*args)
            break
        except NameError as exc:
            if exc.name in known and exc.name not in sizes:
                # a size the body computes with: run it again with the size
                # as itself, so the layout is one for every value of it
                sizes[exc.name] = Var(exc.name)
                run = _with_sizes(fn, sizes)
                continue
            raise LayoutError(
                f"{name}: the address could not be computed on symbolic indices: "
                f"NameError: {exc}"
            ) from None
        except Exception as exc:  # noqa: BLE001 - said in the author's words
            raise LayoutError(
                f"{name}: the address could not be computed on symbolic indices: "
                f"{type(exc).__name__}: {exc}; write it with +, -, * by a number "
                "or a size, // and % by a number"
            ) from None
    # products that cancel, n * i - n * i + i, leave what isl reads
    values = components(address)
    if len(values) != len(bounds) or (
        isinstance(address, tuple) != isinstance(buffer, tuple)
    ):
        raise LayoutError(
            f"{name}: the returned address must have the {len(bounds)} "
            "coordinates stated by the buffer annotation"
        )
    normalized = []
    for value in values:
        value = _normal(value)
        found = None if isinstance(value, bool) or _affine(value) else polynomial(value)
        if isinstance(value, bool) or not (
            _affine(value) or (found is not None and _linear_in(found, names))
        ):
            raise LayoutError(
                f"{name}: the address {value} is not a sum of the indices times "
                "numbers or sizes, with // and % by numbers, which isl and Lean can "
                "state"
            )
        normalized.append(value)
    address = _shaped(normalized)
    packed = len(params) == 1 and index_domain(annotations.get(params[0])) is not None
    extents = () if packed else tuple(annotations[p].bound for p in params)
    # every size the body read, which a call has to give it to run
    used = tuple(sorted(sizes))
    bound = _shaped(bounds)
    written = _written(fn, args, names, sizes, address)
    return Piece(fn, names, cells, address, bound, packed, used, extents, written)


def _constants(fn: Any, skip: Collection[str]) -> dict[str, int]:
    """The module constants ``fn`` reads, the numbers by name: ``{"N": 3}``.

    The names its code reads from its module, which hold an integer there,
    and none of ``skip``, the cell's indices and the sizes.
    """
    out: dict[str, int] = {}
    for name in fn.__code__.co_names:
        value = fn.__globals__.get(name)
        if name in skip or isinstance(value, bool) or not isinstance(value, int):
            continue
        out[name] = value
    return out


def _written(
    fn: Any, args: Any, names: Sequence[str], sizes: dict[str, Any], address: Any
) -> Any:
    """The address as ``fn`` writes it, its module constants not folded, or ``None``.

    Run on the cell with ``N = 3`` a number, ``N**3 * e + (a + N * b + N**2
    * c)`` is ``27*e + a + 3*b + 9*c`` before anyone reads it. Run once
    more, with each module constant the body reads a symbol, the address is
    the term the function writes, and each symbol put back as its number,
    unfolded, ``3**3 * e + (a + 3 * b + 3**2 * c)``, is the address as
    written. It is kept only where it is the same function of the cell as
    ``address`` (:func:`_same_address`): a body that branches on a constant,
    or gives another address for a symbol, keeps the folded one alone.
    """
    from lanky.terms import Var, structurally_equal

    from loopty.hypotheses import substitute
    from loopty.lower import _plain

    constants = _constants(fn, {*names, *sizes})
    if not constants:
        return None
    symbols = {**sizes, **{name: Var(name) for name in constants}}
    try:
        symbolic = _with_sizes(fn, symbols)(*args)
        if isinstance(symbolic, bool):
            return None
        written = _shaped([
            substitute(_plain(coord), constants) for coord in components(symbolic)
        ])
    except Exception:  # noqa: BLE001 - then the folded address is the one stated
        return None
    folded = tuple(_plain(a) for a in components(address))
    if structurally_equal(components(written), folded) or not _same_address(
        written, address
    ):
        return None
    return written


def _owner(obj: Any, fn: Any) -> str:
    """The name ``obj`` has in the module ``fn`` was written in, or ``fn``'s."""
    for key, value in getattr(fn, "__globals__", {}).items():
        if value is obj:
            return key
    return getattr(fn, "__name__", "layout")


def _register(obj: Any) -> None:
    """Put ``obj`` among the claims ``lanky check`` collects from its file."""
    from lanky.plugins import registry

    from loopty.kernel import ensure_registered

    ensure_registered()
    registry.register_object(obj)


@dataclass(frozen=True)
class Level:
    """One digit of a mixed-radix layout (:meth:`Layout.radix`).

    ``name`` is the index, ``extent`` the bound of its ``Fin`` and ``stride``
    the product of the extents nested inside it, as a term: ``1`` for the
    innermost, then ``n``, then ``n * n``.
    """

    name: str
    extent: Any
    stride: Any


class Layout:
    """A layout: functions from cells to addresses, the pieces of one map.

    Made by :func:`layout`. Its facts are in :meth:`facts`; see the module.
    """

    def __init__(self, pieces: Sequence[Piece]) -> None:
        self.pieces = tuple(pieces)
        first = self.pieces[0]
        ranks = {len(piece.names) for piece in self.pieces}
        if len(ranks) != 1:
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} have cells "
                "of different ranks"
            )
        buffers = {str(piece.buffer) for piece in self.pieces}
        if len(buffers) != 1:
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} store into "
                f"different buffers, {', '.join(sorted(buffers))}"
            )
        self.rank = len(first.names)
        self.buffer = first.buffer
        self.__wrapped__ = first.fn
        code = first.fn.__code__
        self.line = code.co_firstlineno
        self.where = f"{os.path.basename(code.co_filename)}:{self.line}"
        from lanky.check import module_name

        self.module = (
            module_name(code.co_filename) or getattr(first.fn, "__module__", "") or ""
        )
        if len(self.pieces) > 1 and self.polynomial:
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} compute "
                "with a size that multiplies an index, which a layout of pieces "
                "cannot; write each address with numbers"
            )
        if not self.polynomial and not self.relation().is_single_valued():
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} store one "
                "cell at two addresses; pieces that share a cell agree on it"
            )
        self._facts: tuple[Fact, ...] | None = None
        _register(self)

    #: How a layout made of loopy's dim_tags is named (see :func:`dim_tags`).
    _shown: str | None = None

    @property
    def name(self) -> str:
        """The name the layout has in its module, or the dim_tags it is."""
        if self._shown is not None:
            return self._shown
        return _owner(self, self.pieces[0].fn)

    @property
    def polynomial(self) -> bool:
        """Whether a size multiplies an index, in an address or the buffer's bound.

        isl cannot state such a layout at every size, and asks its facts at a
        few (see the module).
        """
        return any(piece.polynomial for piece in self.pieces) or any(
            not _affine(extent) for extent in components(self.buffer)
        )

    @property
    def sizes(self) -> tuple[str, ...]:
        """The sizes the layout's functions compute with, which a call gives by name."""
        return tuple(sorted({name for piece in self.pieces for name in piece.sizes}))

    def __call__(self, *indices: Any, **sizes: Any) -> Any:
        """The address of a cell, as the layout's one function computes it.

        So a kernel reads through the layout it declares, ``flat[dof_array(e,
        a, b, c)]``, natively and traced. A layout of pieces has a function
        per piece, and each is called as itself. A layout that computes with a
        size is given it by name, ``dof_array(e, i, j, k, n=4)``.
        """
        if len(self.pieces) != 1:
            raise LayoutError(
                f"{self.name} has pieces, "
                f"{', '.join(piece.label for piece in self.pieces)}; call the "
                "one whose cells you are at"
            )
        (piece,) = self.pieces
        if set(sizes) != set(piece.sizes):
            wanted = ", ".join(f"{name}=..." for name in piece.sizes)
            if piece.sizes:
                said = (
                    f"{self.name} computes with the size "
                    f"{', '.join(piece.sizes)}, which a call gives by name: "
                    f"{self.name}({', '.join(piece.names)}, {wanted})"
                )
            else:
                said = (
                    f"{self.name} computes with no size, and is called with the "
                    f"cell alone: {self.name}({', '.join(piece.names)})"
                )
            raise LayoutError(said)
        got = piece.run(indices, sizes)
        differs = piece.stated(indices, got, sizes)
        if differs is not None:
            # the facts are about the address as it was computed when the
            # layout was declared, and something it computes with changed
            raise LayoutError(
                f"{self.name} now computes the address {differs}: something it "
                "computes with besides the indices changed after it was "
                "declared; declare the layout after the numbers it reads are set, "
                "and do not change them"
            )
        return got

    def relation(self) -> isl.Map:
        """The layout as one isl map, ``{ [c0, ...] -> [address] }``.

        Raises:
            LayoutError: For a layout whose address multiplies an index by a
                size, which isl cannot state; it has a map at each size,
                :meth:`at`.
        """
        if self.polynomial:
            sizes = ", ".join(f"{name}=4" for name in self.sampled())
            raise LayoutError(
                f"{self.name} multiplies an index by a size, which isl cannot "
                f"state; it has an isl map at each size, {self.name}.at({sizes})"
            )
        out: isl.Map | None = None
        for piece in self.pieces:
            relation = piece.relation()
            if out is None:
                out = relation
                continue
            out = out.align_params(relation.get_space())
            relation = relation.align_params(out.get_space())
            out = out.union(relation)
        assert out is not None
        return out.coalesce()

    def check_domain(self, domain: Any) -> None:
        """Require a total in-bounds injection from the argument's actual cells."""
        if self.polynomial:
            raise LayoutError(
                f"{self.name} needs a size fixed before its typed storage map "
                "can be checked at every cell"
            )
        if self.size_names() - set(domain.size_names()):
            raise LayoutError(
                f"the sizes of the buffer of {self.name} must be supplied "
                f"by the array domain {domain}"
            )
        relation = self.relation()
        actual = domain.isl_set()
        cells = relation.domain()
        if actual.dim(isl.dim_type.set) != self.rank or not actual.is_equal(cells):
            raise LayoutError(
                f"{self.name} and the array domain {domain} have "
                "different logical cells"
            )
        if not relation.range().is_subset(self.addresses()):
            raise LayoutError(f"{self.name} places a logical cell outside its buffer")
        if not relation.is_injective():
            raise LayoutError(
                f"{self.name} stores distinct logical cells at one address"
            )

    def physical_indices(self, indices: Sequence[Any]) -> tuple[Any, ...]:
        """The coordinates used by generated code, selected by the source pieces."""
        from loopty.description import description_of
        from loopty.hypotheses import substitute
        from loopty.lower import _plain

        result: tuple[Any, ...] = ()
        for piece in reversed(self.pieces):
            at = dict(zip(piece.names, indices, strict=True))
            values = tuple(
                substitute(_plain(value), at) for value in components(piece.address)
            )
            if not result:
                result = values
                continue
            source = description_of(piece.cells)
            if source is None:
                raise LayoutError(f"{piece.label} has no source guard for its cells")
            condition = _plain(source.predicate(indices))
            result = tuple(
                prim.If(condition, value, fallback)
                for value, fallback in zip(values, result, strict=True)
            )
        return result

    def addresses(self) -> isl.Set:
        """The buffer's addresses, ``{ [a] : 0 <= a < k }``, described."""
        return flow.domain_set(
            self.address_names, components(self.buffer), names=self.address_names
        )

    @property
    def address_names(self) -> tuple[str, ...]:
        shape = components(self.buffer)
        return ("address",) if len(shape) == 1 else tuple(
            f"address{k}" for k in range(len(shape))
        )

    def size_names(self) -> frozenset[str]:
        """Every size the layout's cells, addresses and buffer name."""
        names: set[str] = set(_sizes(self.buffer, ()))
        for piece in self.pieces:
            names |= set(piece.cells.get_var_names(isl.dim_type.param))
            names |= _sizes(piece.address, piece.names)
        return frozenset(names)

    def sampled(self) -> tuple[str, ...]:
        """The sizes isl asks a layout at every size at, a few values each.

        Every size a monomial multiplies an index by, and of a monomial of
        sizes alone, every one but its last: fixed, they leave every address
        and the buffer's bound a sum of the indices and one size times
        numbers, which isl states. ``ne * n**3`` with ``n`` fixed is ``64 *
        ne`` at ``n = 4``. Empty for a layout isl states as it is.
        """
        if not self.polynomial:
            return ()
        indices = set(self.pieces[0].names)
        monomials: list[tuple[str, ...]] = []
        coordinates = (a for piece in self.pieces for a in components(piece.address))
        for expr in (*components(self.buffer), *coordinates):
            found = polynomial(expr)
            if found is None:
                continue
            for key in found:
                names = tuple(name for name, power in key for _ in range(power))
                if len(names) > 1:
                    monomials.append(names)
        fixed: set[str] = set()
        for names in monomials:
            if indices & set(names):
                fixed |= set(names) - indices
        for names in monomials:
            free = sorted(set(names) - fixed - indices)
            if len(free) > 1 or (free and names.count(free[0]) > 1):
                fixed |= set(free[:-1]) if len(free) > 1 else set(free)
        return tuple(sorted(fixed))

    def radix(self) -> tuple[Level, ...] | None:
        """The layout's digits, innermost first, where it is a mixed radix.

        A box whose address is each index times the product of the extents
        nested inside it, and whose buffer is the product of every extent:
        ``n**3 * e + (i + n * j + n**2 * k)`` over ``ne x n x n x n``, whose
        digits are ``i``, ``j``, ``k`` and ``e``, of strides ``1``, ``n``,
        ``n * n`` and ``n * n * n``. Each is in bounds, one for one and onto
        by the same few steps, which Lean is given (see the module). ``None``
        for any other layout, and for one of pieces.
        """
        if len(self.pieces) != 1 or len(components(self.buffer)) != 1:
            return None
        (piece,) = self.pieces
        if piece.packed or len(piece.extents) != len(piece.names):
            return None
        found = polynomial(piece.address)
        if found is None or not _linear_in(found, piece.names):
            return None
        names = piece.names
        coefficients: dict[str, Polynomial] = {name: {} for name in names}
        for key, value in found.items():
            mine = [name for name, _ in key if name in names]
            if len(mine) != 1:
                # a term with no index is an offset, and no mixed radix has one
                return None
            rest = tuple((name, power) for name, power in key if name not in names)
            coefficients[mine[0]][rest] = value
        extents = {
            name: (extent, polynomial(extent))
            for name, extent in zip(names, piece.extents, strict=True)
        }
        if any(found is None for _, found in extents.values()):
            return None
        levels: list[Level] = []
        stride: Polynomial = {(): 1}
        term: Any = 1
        remaining = list(names)
        while remaining:
            matched = [name for name in remaining if coefficients[name] == stride]
            if len(matched) != 1:
                return None
            (name,) = matched
            extent, size = extents[name]
            levels.append(Level(name, extent, term))
            stride = _times(stride, size)
            term = extent if _unit(term) else prim.Product((term, extent))
            remaining.remove(name)
        if polynomial(self.buffer) != stride:
            return None
        return tuple(levels)

    def at(self, **values: int) -> Layout:
        """The layout at the sizes ``values``, which isl states: ``dof_array.at(n=4)``.

        A layout of its own, which ``lanky check`` does not collect: it is how
        isl asks the facts of a layout at every size, at each of a few.
        """
        out = object.__new__(Layout)
        out.pieces = tuple(piece.at(values) for piece in self.pieces)
        out.rank = self.rank
        out.buffer = _folded(self.buffer, values)
        out.__wrapped__ = self.__wrapped__
        out.line = self.line
        out.where = self.where
        out.module = self.module
        out._facts = None
        out._shown = self.name
        out._written = self.buffer
        return out

    def same_as(self, other: Any) -> SameLayout:
        """The claim that ``other`` stores every cell where this layout does.

        ``other`` is a layout of the same cells, or a string of loopy's
        ``dim_tags``, ``"N3,N0,N1,N2"``: a nesting level per axis, ``N0`` the
        fastest (see :func:`dim_tags`).
        """
        import sys

        if isinstance(other, str):
            other = dim_tags(other, self)
        if not isinstance(other, Layout):
            raise LayoutError(
                f"same_as takes a layout or loopy's dim_tags as a string, "
                f"'N1,N0', not {other!r}"
            )
        # the claim is written where same_as is called, and named by that line
        caller = sys._getframe(1)
        return SameLayout(self, other, line=caller.f_lineno)

    def facts(self) -> tuple[Fact, ...]:
        """The layout's three facts: in bounds, one for one, onto its buffer."""
        if self._facts is None:
            self._facts = tuple(self._make_facts())
        return self._facts

    def _statements(self) -> list[tuple[str, str]]:
        """Each fact's kind and statement, in the order :meth:`facts` has them."""
        owner = self.name
        buffer = _buffer_text(self.buffer)
        return [
            (
                "layout-in-bounds",
                f"{owner} stores every cell at an address of {buffer}",
            ),
            ("layout-one-for-one", f"{owner} stores no two cells at one address"),
            ("layout-onto", f"{owner} stores a cell at every address of {buffer}"),
        ]

    def _questions(self, lean: bool = True) -> list[Any]:
        """isl's question of each fact, in the order :meth:`facts` has them.

        ``lean`` gives each the statement Lean is asked; a layout at a size
        (:meth:`at`) has none of its own, since Lean is asked about the layout
        at every size.
        """
        from loopty.obligations import (
            Stated,
            layout_bounds_obligation,
            layout_injective_obligation,
            layout_onto_obligation,
        )
        from loopty.oracle import Empty, Subset

        owner = self.name
        relation = self.relation()
        addresses = self.addresses()
        image = relation.range()
        image, addresses = (
            image.align_params(addresses.get_space()),
            addresses.align_params(image.get_space()),
        )
        identity = isl.Map.identity(relation.get_space().domain().map_from_set())
        collisions = relation.apply_range(relation.reverse())
        identity = identity.align_params(collisions.get_space())
        collisions = collisions.subtract(identity)
        sizes = set()
        for piece in self.pieces:
            sizes |= set(piece.cells.get_var_names(isl.dim_type.param))
        sizes |= set(addresses.get_var_names(isl.dim_type.param))
        buffer = _buffer_text(self.buffer)
        labels = _labels(self)
        cells = (
            f"the cells of {self.pieces[0].label}"
            if len(self.pieces) == 1
            else "the cells of "
            + " and ".join(piece.label for piece in self.pieces)
        )
        explain = partial(_explained, self)

        def stated(obligation: Any) -> Any:
            return Stated(partial(obligation, self)) if lean else None

        return [
            Subset(
                flow.assume_sizes(image, sizes),
                addresses,
                description=f"the addresses {owner} stores {cells} at are "
                f"addresses of {buffer}",
                lean=stated(layout_bounds_obligation),
                explain=partial(explain, "in-bounds"),
            ),
            Empty(
                flow.assume_sizes(collisions.wrap(), sizes),
                description=f"pairs of {cells} that {owner} stores at one address",
                labels=(*labels, *(f"{label}'" for label in labels)),
                lean=stated(layout_injective_obligation),
                explain=partial(explain, "one-for-one"),
            ),
            Subset(
                flow.assume_sizes(addresses, sizes),
                image,
                description=f"every address of {buffer} stores one of {cells}",
                lean=stated(layout_onto_obligation),
                explain=partial(explain, "onto"),
            ),
        ]

    def _sampled_questions(self) -> list[Any]:
        """Each fact's question for a layout isl cannot state at every size.

        isl asks it at each of a few sizes (:meth:`sampled`), of the layout
        there (:meth:`at`), and Lean about the layout at every size.
        """
        from loopty.obligations import (
            Stated,
            layout_bounds_obligation,
            layout_injective_obligation,
            layout_onto_obligation,
        )
        from loopty.oracle import AtSizes

        sampled = self.sampled()
        obligations = (
            layout_bounds_obligation,
            layout_injective_obligation,
            layout_onto_obligation,
        )
        return [
            AtSizes(
                sizes=sampled,
                samples=_samples(sampled),
                ask=partial(_sampled_question, self, position),
                why=_why_sampled(self, sampled),
                lean=Stated(partial(obligation, self)),
            )
            for position, obligation in enumerate(obligations)
        ]

    def _make_facts(self) -> list[Fact]:
        owner = self.name
        key = {"module": self.module, "line": self.line}
        questions = self._sampled_questions() if self.polynomial else self._questions()
        return [
            Fact(
                id=fact_id(kind, owner, **key),
                kind=kind,
                statement=statement,
                term=question,
                status=Status.ASSUMED,
                provenance={"layout": owner, "pieces": [p.label for p in self.pieces]},
                where=self.where,
                owner=owner,
            )
            for (kind, statement), question in zip(
                self._statements(), questions, strict=True
            )
        ]

    def __repr__(self) -> str:
        return f"layout({', '.join(piece.label for piece in self.pieces)})"


class SameLayout:
    """The claim that two layouts store every cell at the same address."""

    def __init__(
        self, first: Layout, second: Layout, line: int | None = None
    ) -> None:
        if first.rank != second.rank:
            raise LayoutError(
                f"{first.name} has cells of rank {first.rank} and {second.name} of "
                f"rank {second.rank}, so they are no layouts of the same cells"
            )
        if len(components(first.buffer)) != len(components(second.buffer)):
            raise LayoutError(
                f"{first.name} and {second.name} have different physical address ranks"
            )
        self.first = first
        self.second = second
        self.__wrapped__ = first.pieces[0].fn
        self.module = first.module
        self.line = first.line if line is None else line
        self.where = f"{first.where.rsplit(':', 1)[0]}:{self.line}"
        self._facts: tuple[Fact, ...] | None = None
        _register(self)

    def facts(self) -> tuple[Fact, ...]:
        if self._facts is not None:
            return self._facts
        from loopty.obligations import Stated, layout_same_obligation
        from loopty.oracle import AtSizes

        owner = _owner(self, self.first.pieces[0].fn)
        second = self.second.name
        lean = Stated(partial(layout_same_obligation, self.first, self.second))
        if self.first.polynomial or self.second.polynomial:
            sampled = tuple(
                sorted(set(self.first.sampled()) | set(self.second.sampled()))
            )
            question: Any = AtSizes(
                sizes=sampled,
                samples=_samples(sampled),
                ask=partial(_apart_at, self.first, self.second),
                why=_why_sampled(
                    self.first if self.first.polynomial else self.second, sampled
                ),
                lean=lean,
            )
        else:
            question = _apart(self.first, self.second, lean)
        fact = Fact(
            id=fact_id(
                "layout-same", owner, module=self.module, line=self.line, detail=second
            ),
            kind="layout-same",
            statement=(
                f"{self.first.name} stores every cell where {second} does"
            ),
            term=question,
            status=Status.ASSUMED,
            provenance={"layouts": [self.first.name, second]},
            where=self.where,
            owner=owner,
        )
        self._facts = (fact,)
        return self._facts


def _apart(first: Layout, second: Layout, lean: Any = None) -> Any:
    """isl's question whether two layouts store a cell at different addresses."""
    from loopty.oracle import Empty

    one = first.relation()
    other = second.relation()
    one, other = one.align_params(other.get_space()), other.align_params(
        one.get_space()
    )
    apart = one.subtract(other).union(other.subtract(one))
    return Empty(
        apart.wrap(),
        description=(
            f"cells {first.name} and {second.name} store at different "
            "addresses, given with the address one of the two has for it"
        ),
        labels=(*_labels(first), *first.address_names),
        lean=lean,
        explain=partial(_explained_apart, first, second),
    )


def _apart_at(first: Layout, second: Layout, values: dict[str, int]) -> Any:
    """:func:`_apart` of two layouts at the sizes ``values``."""
    return _apart(first.at(**values), second.at(**values))


def _sampled_question(layout: Layout, position: int, values: dict[str, int]) -> Any:
    """isl's question of the layout's fact at ``position``, at the sizes ``values``."""
    return layout.at(**values)._questions(lean=False)[position]


#: The values isl asks a layout at every size at, by how many sizes it fixes:
#: one size from 1 to 6, two from 1 to 3 each, more from 1 to 2.
_SAMPLED = {1: 6, 2: 3}


def _samples(names: Sequence[str]) -> tuple[dict[str, int], ...]:
    """Every point of the sizes ``names`` isl asks a layout at (:data:`_SAMPLED`)."""
    import itertools

    top = _SAMPLED.get(len(names), 2)
    return tuple(
        dict(zip(names, values, strict=True))
        for values in itertools.product(range(1, top + 1), repeat=len(names))
    )


def _why_sampled(layout: Layout, sampled: Sequence[str]) -> str:
    """Why isl asks ``layout`` at a few sizes: what multiplies an index, in words.

    ``n multiplies an index in the address of dof_array, which isl cannot
    state for every n; Lean proves it for every n``.
    """
    said = " and ".join(sampled)
    verb = "multiplies" if len(sampled) == 1 else "multiply"
    return (
        f"{said} {verb} an index in the address of {layout.name}, which isl "
        f"cannot state for every {said}; Lean proves it for every {said}"
    )


def _cell_words(layout: Layout, values: Sequence[int]) -> str:
    """``(a=1, b=3)``: a cell, by the names its first piece gives its indices."""
    names = _labels(layout)
    return "(" + ", ".join(f"{n}={v}" for n, v in zip(names, values, strict=True)) + ")"


def _sizes_words(params: Any) -> str:
    """`` (at n=1)``, the sizes a witness was read off at, or nothing."""
    if not params:
        return ""
    return " (at " + ", ".join(f"{k}={v}" for k, v in sorted(params.items())) + ")"


def _fixed(obj: Any, params: Any) -> Any:
    """``obj`` at the sizes ``params``: its parameters fixed to them."""
    for name, value in (params or {}).items():
        at = obj.find_dim_by_name(isl.dim_type.param, name)
        if at >= 0:
            obj = obj.fix_val(isl.dim_type.param, at, int(value))
    return obj


def _without(obj: Any, values: Any) -> Any:
    """``obj`` at the sizes ``values``, which are then no parameters of it.

    A size left a parameter, fixed, would leave the buffer's addresses at
    every other value of it uncovered by the cells.
    """
    for name, value in values.items():
        at = obj.find_dim_by_name(isl.dim_type.param, name)
        if at >= 0:
            obj = obj.fix_val(isl.dim_type.param, at, int(value))
            obj = obj.project_out(isl.dim_type.param, at, 1)
    return obj


def _address_of(layout: Layout, cell: Sequence[int], params: Any) -> Any:
    """The address ``layout`` stores ``cell`` at, at the sizes, or ``None``."""
    from loopty.oracle import sample_point

    relation = _fixed(layout.relation(), params)
    for k, value in enumerate(cell):
        relation = relation.fix_val(isl.dim_type.in_, k, int(value))
    point = sample_point(relation.range())
    return None if point is None else _shaped([int(v) for v in point])


def _cell_at(layout: Layout, address: Any, params: Any) -> tuple[int, ...] | None:
    """A cell ``layout`` stores at ``address``, at the sizes, or ``None``."""
    from loopty.oracle import sample_point

    relation = _fixed(layout.relation(), params)
    for axis, value in enumerate(components(address)):
        relation = relation.fix_val(isl.dim_type.out, axis, int(value))
    point = sample_point(relation.domain())
    return None if point is None else tuple(int(v) for v in point)


def _explained(layout: Layout, kind: str, verdict: Any) -> str | None:
    """A refuted fact of ``layout``, in words: the cells and the address.

    ``fold stores (a=1, b=3) and (a=3, b=2) both at 7``; ``wide stores
    (a=3, b=4) at 16, outside Fin(16)``; ``fold stores no cell at 15 of
    Fin(16)``. ``None`` where the witness cannot be read so.
    """
    witness = verdict.witness
    params = dict(verdict.parameters or {})
    at = _sizes_words(params)
    # a layout at a size (Layout.at) says the buffer as it was written
    buffer = _buffer_text(getattr(layout, "_written", layout.buffer))
    name = layout.name
    try:
        if kind == "one-for-one":
            rank = layout.rank
            one, other = witness[:rank], witness[rank : 2 * rank]
            address = _address_of(layout, one, params)
            where = "one address" if address is None else address
            return (
                f"{name} stores {_cell_words(layout, one)} and "
                f"{_cell_words(layout, other)} both at {where}{at}"
            )
        address = _shaped(witness)
        if kind == "onto":
            return f"{name} stores no cell at {address} of {buffer}{at}"
        cell = _cell_at(layout, address, params)
        which = "a cell" if cell is None else _cell_words(layout, cell)
        return f"{name} stores {which} at {address}, outside {buffer}{at}"
    except (TypeError, ValueError, isl.Error):
        return None


def _explained_apart(first: Layout, second: Layout, verdict: Any) -> str | None:
    """A refuted ``same_as``, in words: the cell, and the address each gives it.

    ``dof_array stores (e=0, a=1, b=0, c=2) at 19, and dim_tags N3,N2,N1,N0
    at 11``.
    """
    params = dict(verdict.parameters or {})
    try:
        cell = tuple(verdict.witness[: first.rank])
        mine = _address_of(first, cell, params)
        theirs = _address_of(second, cell, params)
    except (TypeError, ValueError, isl.Error):
        return None
    if mine is None and theirs is None:
        return None
    cell_text = _cell_words(first, cell)
    if mine is None:
        said = f"{second.name} stores {cell_text} at {theirs}, and {first.name} none"
    elif theirs is None:
        said = f"{first.name} stores {cell_text} at {mine}, and {second.name} none"
    else:
        said = (
            f"{first.name} stores {cell_text} at {mine}, and {second.name} at "
            f"{theirs}"
        )
    return said + _sizes_words(params)


def _labels(layout: Layout) -> tuple[str, ...]:
    """The names a witness's cell is read with: the first piece's indices."""
    return tuple(layout.pieces[0].names)


def layout(*fns: Any) -> Layout:
    """A layout of one function, or of several, each over its own cells.

    As a decorator, ``@layout`` over one function; as a call,
    ``layout(centre, derivatives)``, a layout of pieces. See the module.
    """
    if not fns:
        raise LayoutError("layout() takes the functions of the layout")
    return Layout([_piece(fn) for fn in fns])


_TAG = re.compile(r"^N(\d+)$")


def dim_tags(tags: str, of: Layout) -> Layout:
    """The layout loopy's ``dim_tags`` give the cells of ``of``.

    ``tags`` has one nesting level per axis, ``"N3,N0,N1,N2"``: the axis of
    ``N0`` is contiguous, and each next level's stride is the product of the
    extents of the levels below it. So ``(e, a, b, c)`` with ``N3,N0,N1,N2``
    over ``ne x N x N x N`` is stored at ``N**3 e + N**2 c + N b + a``. An
    extent that is a size gives the strides as loopy's rule writes them, the
    product of the extents nested inside: ``n * n * n * e + i + n * j + n * n
    * k`` over ``ne x n x n x n``, the layout at every ``n``. The layout is of
    the cells of ``of``'s one piece, a box of one ``Fin`` per axis.
    """

    parts = [part.strip() for part in tags.split(",")]
    levels = []
    for part in parts:
        found = _TAG.match(part)
        if found is None:
            raise LayoutError(
                f"dim_tags {tags!r}: {part!r} is no nesting level; loopy writes "
                "one per axis, N0 the fastest, as 'N3,N0,N1,N2'"
            )
        levels.append(int(found.group(1)))
    if len(of.pieces) != 1:
        raise LayoutError(
            f"dim_tags {tags!r} lay out a box, and {of.name} has pieces"
        )
    (piece,) = of.pieces
    if len(levels) != len(piece.names) or sorted(levels) != list(range(len(levels))):
        raise LayoutError(
            f"dim_tags {tags!r} give {len(levels)} levels for the {len(piece.names)} "
            f"axes of {of.name}, and loopy wants one per axis, N0 to "
            f"N{len(piece.names) - 1}, each once"
        )
    from lanky.terms import evaluate_annotations

    evaluated = evaluate_annotations(piece.fn)
    if set(evaluated) - {"return"} != set(piece.names):
        raise LayoutError(
            f"dim_tags {tags!r} lay out a box, one Fin per axis, and the cells "
            f"of {of.name} are a domain"
        )
    extents = [evaluated[name].bound for name in piece.names]
    stride: Any = 1
    # the stride as loopy's rule writes it, where Python folds 3 * 3 to 9
    product: Any = 1
    strides: dict[int, Any] = {}
    products: dict[int, Any] = {}
    for level in range(len(levels)):
        axis = levels.index(level)
        strides[axis] = stride
        products[axis] = product
        extent = extents[axis]
        if level < len(levels) - 1:
            # the next stride is the product of the extents nested inside it
            stride = extent if _unit(stride) else stride * extent
            product = extent if _unit(product) else prim.Product((product, extent))
    address = _sum_of_strides(piece.names, strides)
    written = _sum_of_strides(piece.names, products)
    from lanky.terms import structurally_equal

    from loopty.lower import _plain

    if structurally_equal(_plain(written), _plain(address)) or not _same_address(
        written, address
    ):
        written = None
    shown = f"dim_tags {tags}"
    if isinstance(of.buffer, tuple):
        shape = components(of.buffer)
        if any(type(extent) is not int or extent <= 0 for extent in shape[1:]):
            raise LayoutError(
                f"dim_tags for {of.name} need fixed positive inner buffer extents"
            )
        offset = address
        inner = []
        for extent in reversed(shape[1:]):
            inner.append(prim.Remainder(offset, extent))
            offset = prim.FloorDiv(offset, extent)
        address = (offset, *reversed(inner))
        written = None
    tagged = Piece(
        _Named(piece.fn, shown),
        piece.names,
        piece.cells,
        address,
        piece.buffer,
        sizes=tuple(sorted(_sizes(address, piece.names))),
        extents=tuple(extents),
        written=written,
    )
    out = object.__new__(Layout)
    out.pieces = (tagged,)
    out.rank = len(piece.names)
    out.buffer = piece.buffer
    out.__wrapped__ = piece.fn
    out.line = of.line
    out.where = of.where
    out.module = of.module
    out._facts = ()
    out._shown = shown
    return out


def _sum_of_strides(names: Sequence[str], strides: dict[int, Any]) -> Any:
    """``strides[0] * names[0] + ...``, a stride of one left out."""
    from lanky.terms import Var

    terms = [
        Var(name) if _unit(strides[axis]) else strides[axis] * Var(name)
        for axis, name in enumerate(names)
    ]
    address: Any = terms[0]
    for term in terms[1:]:
        address = address + term
    return address


class _Named:
    """A layout's function under another name: ``dim_tags N3,N0,N1,N2``."""

    def __init__(self, fn: Any, name: str) -> None:
        self.fn = fn
        self.__name__ = name
        self.__code__ = fn.__code__
        self.__globals__ = {}


# ---------------------------------------------------------------------------
# Proposal #6: Bounded sub-byte types (UInt4 / Int4) & checked LayoutTransform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubByteDType:
    """Bounded sub-byte integer element type backed by ``Fin[2**bits]``.

    Two canonical instances are exported:

    * :data:`UInt4` — unsigned values in ``[0, 15]``, backed by ``Fin[16]``,
      stored 2 values per ``uint8`` byte.
    * :data:`Int4` — signed values in ``[-8, 7]``, stored as biased
      ``u4 = v + 8`` in ``[0, 15]`` (backed by ``Fin[16]``) with exact
      ``bias = 8`` metadata.

    Both support two packing modes along the last axis:

    * ``mode="nibble"``: adjacent pairs ``(x[2*j], x[2*j + 1])`` packed as
      ``lo | (hi << 4)``.
    * ``mode="split_half"``: GGUF Q4_0 / Q4_K block packing where each
      ``block_size`` (default 32) block packs ``b[j]`` in the low nibble and
      ``b[j + block_size // 2]`` in the high nibble of byte ``j``.
    """

    name: str
    bits: int
    signed: bool
    min_val: int
    max_val: int
    bias: int = 0

    @property
    def bound(self) -> int:
        """Cardinality of the backing ``Fin`` domain (``16`` for 4-bit types)."""
        return 1 << self.bits

    @property
    def fin_type(self) -> Any:
        """Backing bounded index sort (``Fin[16]`` for 4-bit types)."""
        return idx.Fin[self.bound]

    @property
    def values_per_byte(self) -> int:
        return 8 // self.bits

    @property
    def storage_dtype(self) -> Any:
        import numpy as np

        return np.dtype(np.uint8)

    @property
    def unpacked_dtype(self) -> Any:
        import numpy as np

        return np.dtype(np.int8 if self.signed else np.uint8)

    def _validate_range(self, arr: Any) -> Any:
        import numpy as np

        a = np.asarray(arr)
        if not np.issubdtype(a.dtype, np.integer):
            raise ValueError(
                f"{self.name}.pack requires an integer array, got dtype {a.dtype}"
            )
        if a.size > 0:
            lo = int(a.min())
            hi = int(a.max())
            if lo < self.min_val or hi > self.max_val:
                raise ValueError(
                    f"{self.name} values must lie in [{self.min_val}, {self.max_val}], "
                    f"got range [{lo}, {hi}]"
                )
        return a

    def pack(
        self,
        arr: Any,
        *,
        mode: str = "nibble",
        block_size: int = 32,
    ) -> Any:
        """Pack an integer array of ``[min_val, max_val]`` into ``uint8`` bytes."""
        import numpy as np

        a = self._validate_range(arr)
        if a.ndim == 0:
            raise ValueError(f"{self.name}.pack requires at least a 1D array")
        last = a.shape[-1]
        mask = (1 << self.bits) - 1
        u = (a.astype(np.int32) + self.bias).astype(np.uint8) & np.uint8(mask)

        if mode == "nibble":
            if last % 2 != 0:
                raise ValueError(
                    f"{self.name}.pack(mode='nibble') requires an even last-axis "
                    f"length, got {last}"
                )
            pairs = u.reshape(*a.shape[:-1], last // 2, 2)
            packed = (pairs[..., 0] | (pairs[..., 1] << np.uint8(self.bits))).astype(
                np.uint8
            )
            return np.ascontiguousarray(packed)

        if mode == "split_half":
            if block_size <= 0 or block_size % 2 != 0:
                raise ValueError(
                    f"block_size must be a positive even integer, got {block_size}"
                )
            if last % block_size != 0:
                raise ValueError(
                    f"{self.name}.pack(mode='split_half', block_size={block_size}) "
                    f"requires last-axis length divisible by {block_size}, got {last}"
                )
            half = block_size // 2
            n_blocks = last // block_size
            blocks = u.reshape(*a.shape[:-1], n_blocks, block_size)
            lo = blocks[..., :half]
            hi = blocks[..., half:]
            packed = (lo | (hi << np.uint8(self.bits))).astype(np.uint8)
            return np.ascontiguousarray(
                packed.reshape(*a.shape[:-1], n_blocks * half)
            )

        raise ValueError(
            f"unknown packing mode {mode!r}; expected 'nibble' or 'split_half'"
        )

    def unpack(
        self,
        packed: Any,
        *,
        mode: str = "nibble",
        block_size: int = 32,
    ) -> Any:
        """Unpack ``uint8`` bytes back to exact ``[min_val, max_val]`` values."""
        import numpy as np

        p = np.asarray(packed)
        if p.dtype != np.uint8:
            raise ValueError(
                f"{self.name}.unpack requires uint8 input, got dtype {p.dtype}"
            )
        if p.ndim == 0:
            raise ValueError(f"{self.name}.unpack requires at least a 1D array")
        mask = np.uint8((1 << self.bits) - 1)
        shift = np.uint8(self.bits)
        lo = p & mask
        hi = (p >> shift) & mask

        if mode == "nibble":
            out = np.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=np.uint8)
            out[..., 0::2] = lo
            out[..., 1::2] = hi
        elif mode == "split_half":
            if block_size <= 0 or block_size % 2 != 0:
                raise ValueError(
                    f"block_size must be a positive even integer, got {block_size}"
                )
            half = block_size // 2
            if p.shape[-1] % half != 0:
                raise ValueError(
                    f"{self.name}.unpack(mode='split_half', block_size={block_size}) "
                    f"requires packed last-axis length divisible by {half}, got "
                    f"{p.shape[-1]}"
                )
            n_blocks = p.shape[-1] // half
            lo_b = lo.reshape(*p.shape[:-1], n_blocks, half)
            hi_b = hi.reshape(*p.shape[:-1], n_blocks, half)
            out = np.concatenate([lo_b, hi_b], axis=-1).reshape(
                *p.shape[:-1], n_blocks * block_size
            )
        else:
            raise ValueError(
                f"unknown packing mode {mode!r}; expected 'nibble' or 'split_half'"
            )

        if self.signed:
            return (out.astype(np.int16) - self.bias).astype(np.int8)
        return out.astype(np.uint8)


#: Unsigned 4-bit integer in ``[0, 15]``, backed by ``Fin[16]``.
UInt4 = SubByteDType(
    name="UInt4",
    bits=4,
    signed=False,
    min_val=0,
    max_val=15,
    bias=0,
)

#: Signed 4-bit integer in ``[-8, 7]``, stored as biased ``u4 = v + 8`` in ``Fin[16]``.
Int4 = SubByteDType(
    name="Int4",
    bits=4,
    signed=True,
    min_val=-8,
    max_val=7,
    bias=8,
)


def _prove_isl_bijection(
    name: str,
    isl_map: isl.Map,
    packed_domain: isl.Set,
) -> Fact:
    """Formally prove in ISL that ``isl_map`` is a bijection onto ``packed_domain``.

    Checks in-bounds, single-valuedness, injectivity (one-for-one), and
    surjectivity (onto). Raises :class:`~loopty.schedule.IllegalCast` with an
    explicit ISL counterexample witness if any condition fails.
    """
    from loopty.schedule import IllegalCast

    m = isl_map.align_params(packed_domain.get_space())
    target = packed_domain.align_params(m.get_space())

    # 1. Single-valuedness (well-defined function)
    if not m.is_single_valued():
        raise IllegalCast(
            f"layout {name!r} is not single-valued: {m}",
        )

    # 2. In-bounds: range(m) ⊆ target
    oob = m.range().subtract(target)
    if not oob.is_empty():
        pt = oob.lexmin().sample_point()
        raise IllegalCast(
            f"layout {name!r} maps a logical cell outside its packed buffer "
            f"(ISL counterexample: {pt})",
        )

    # 3. Injectivity: no two distinct logical cells map to the same packed cell
    if not m.is_injective():
        same_addr = m.apply_range(m.reverse())
        ident = isl.Map.identity(same_addr.get_space())
        collision = same_addr.subtract(ident)
        witness = (
            str(collision.wrap().lexmin().sample_point())
            if not collision.is_empty()
            else str(m)
        )
        raise IllegalCast(
            f"layout {name!r} is not injective: two logical cells collide at the "
            f"same packed address (ISL counterexample: {witness})",
        )

    # 4. Surjectivity: target ⊆ range(m)
    uncovered = target.subtract(m.range())
    if not uncovered.is_empty():
        pt = uncovered.lexmin().sample_point()
        raise IllegalCast(
            f"layout {name!r} is not surjective onto its packed domain "
            f"(ISL counterexample uncovered address: {pt})",
        )

    # Final sanity confirmation via isl.Map.is_bijective()
    if not m.is_bijective():
        raise IllegalCast(f"layout {name!r} failed ISL bijectivity check: {m}")

    return Fact(
        id=fact_id("layout-bijective", name, detail="isl"),
        kind="layout-bijective",
        statement=(
            f"layout transform {name} is a bijection over its declared symbolic domain"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=name,
    )


class LayoutTransform:
    """Checked affine layout bijection with ISL proof, host packer, and kernel remapper.

    Can be instantiated directly with an explicit ISL affine map string and
    packed domain string (for custom checked layouts), or used through its
    structured subclasses :class:`RowBlockLayout`, :class:`TilePackLayout`, and
    :class:`QuantBlockLayout`.
    """

    def __init__(
        self,
        name: str,
        isl_map: isl.Map | str,
        packed_domain: isl.Set | str,
    ) -> None:
        self.name = name
        self.isl_map: isl.Map = (
            isl.Map(isl_map) if isinstance(isl_map, str) else isl_map
        )
        self.packed_domain: isl.Set = (
            isl.Set(packed_domain)
            if isinstance(packed_domain, str)
            else packed_domain
        )
        self.fact: Fact = _prove_isl_bijection(
            self.name, self.isl_map, self.packed_domain
        )
        self.isl_proved: bool = True

    @property
    def facts(self) -> tuple[Fact, ...]:
        return (self.fact,)

    def pack(self, host_array: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.pack must be implemented by a concrete layout"
        )

    def unpack(self, packed_array: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.unpack must be implemented by a concrete layout"
        )

    def remap_kernel(
        self,
        kernel: Any,
        arg_name: str,
        *,
        name: str | None = None,
    ) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.remap_kernel must be implemented by a subclass"
        )


def _rewrite_subscript_for_layout(
    expr: Any,
    arg_name: str,
    index_fn: Any,
) -> Any:
    """Recursively rewrite ``arg_name[r, k]`` reads in ``expr`` via ``index_fn``."""
    import numbers

    from pymbolic.mapper import IdentityMapper

    from loopty.term import Reduction

    class _Mapper(IdentityMapper):
        def rec_arith(self, node: Any, *args: Any, **kwargs: Any) -> Any:
            return self.rec(node)

        def map_subscript(self, node: prim.Subscript) -> Any:
            if (
                isinstance(node.aggregate, prim.Variable)
                and node.aggregate.name == arg_name
            ):
                raw_idx = (
                    node.index if isinstance(node.index, tuple) else (node.index,)
                )
                rewritten_idx = tuple(self.rec(i) for i in raw_idx)
                return index_fn(rewritten_idx)
            return type(node)(self.rec(node.aggregate), self.rec(node.index))

        def map_call(self, node: prim.Call) -> Any:
            return type(node)(
                node.function, tuple(self.rec(p) for p in node.parameters)
            )

        def map_if(self, node: prim.If) -> Any:
            return type(node)(
                self.rec(node.condition),
                self.rec(node.then),
                self.rec(node.else_),
            )

        def rec(self, node: Any) -> Any:
            if isinstance(node, Reduction):
                return Reduction(
                    op=node.op,
                    inames=node.inames,
                    domain=node.domain,
                    body=self.rec(node.body),
                    exactness=node.exactness,
                    loop_domain=node.loop_domain,
                    unnarrowed=node.unnarrowed,
                    clause=(
                        self.rec(node.clause) if node.clause is not None else None
                    ),
                    outer=node.outer,
                    dtype=node.dtype,
                )
            if isinstance(node, tuple):
                return tuple(self.rec(x) for x in node)
            if isinstance(node, numbers.Number | str | bool | type(None)):
                return node
            return super().rec(node)

    return _Mapper().rec(expr)


class RowBlockLayout(LayoutTransform):
    """Checked 2D row-block / tile-interleaved layout transform.

    Maps logical 2D ``(r, k)`` in ``[0, tile_r * m_t) × [0, block_k * k_b)``
    bijectively to 4D packed coordinates:

    * ``order="rt_kb_ri_ki"`` (default):
      ``(r // tile_r, k // block_k, r % tile_r, k % block_k)``
    * ``order="rt_kb_ki_ri"`` (row-interleaved inside each K-block):
      ``(r // tile_r, k // block_k, k % block_k, r % tile_r)``

    Bijectivity over the symbolic domain ``m_t >= 0, k_b >= 0`` is formally
    proved in ISL on construction.
    """

    def __init__(
        self,
        tile_r: int = 4,
        block_k: int = 32,
        *,
        order: str = "rt_kb_ri_ki",
        name: str | None = None,
    ) -> None:
        if not isinstance(tile_r, int) or tile_r <= 0:
            raise ValueError(f"tile_r must be a positive integer, got {tile_r!r}")
        if not isinstance(block_k, int) or block_k <= 0:
            raise ValueError(f"block_k must be a positive integer, got {block_k!r}")
        if order not in ("rt_kb_ri_ki", "rt_kb_ki_ri"):
            raise ValueError(
                f"order must be 'rt_kb_ri_ki' or 'rt_kb_ki_ri', got {order!r}"
            )
        self.tile_r = tile_r
        self.block_k = block_k
        self.order = order

        if order == "rt_kb_ri_ki":
            map_str = (
                f"[m_t, k_b] -> {{ [r, k] -> "
                f"[floor(r / {tile_r}), floor(k / {block_k}), "
                f"r mod {tile_r}, k mod {block_k}] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= r < {tile_r} * m_t and 0 <= k < {block_k} * k_b }}"
            )
            dom_str = (
                f"[m_t, k_b] -> {{ [rt, kb, ri, ki] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= rt < m_t and 0 <= kb < k_b and "
                f"0 <= ri < {tile_r} and 0 <= ki < {block_k} }}"
            )
        else:
            map_str = (
                f"[m_t, k_b] -> {{ [r, k] -> "
                f"[floor(r / {tile_r}), floor(k / {block_k}), "
                f"k mod {block_k}, r mod {tile_r}] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= r < {tile_r} * m_t and 0 <= k < {block_k} * k_b }}"
            )
            dom_str = (
                f"[m_t, k_b] -> {{ [rt, kb, ki, ri] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= rt < m_t and 0 <= kb < k_b and "
                f"0 <= ki < {block_k} and 0 <= ri < {tile_r} }}"
            )

        super().__init__(
            name or f"RowBlockLayout({tile_r}x{block_k},{order})",
            map_str,
            dom_str,
        )

    def packed_shape(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        m, k = shape
        if m % self.tile_r != 0 or k % self.block_k != 0:
            raise ValueError(
                f"shape {shape} is not divisible by "
                f"(tile_r={self.tile_r}, block_k={self.block_k})"
            )
        if self.order == "rt_kb_ri_ki":
            return (m // self.tile_r, k // self.block_k, self.tile_r, self.block_k)
        return (m // self.tile_r, k // self.block_k, self.block_k, self.tile_r)

    def pack(self, host_array: Any) -> Any:
        """Repack a 2D logical array ``(M, K)`` into the 4D tiled buffer."""
        import numpy as np

        arr = np.asarray(host_array)
        if arr.ndim != 2:
            raise ValueError(
                f"{self.name}.pack expects a 2D array, got shape {arr.shape}"
            )
        m, k = arr.shape
        if m % self.tile_r != 0 or k % self.block_k != 0:
            raise ValueError(
                f"array shape {arr.shape} is not divisible by "
                f"(tile_r={self.tile_r}, block_k={self.block_k})"
            )
        m_t = m // self.tile_r
        k_b = k // self.block_k
        tiled = arr.reshape(m_t, self.tile_r, k_b, self.block_k)
        if self.order == "rt_kb_ri_ki":
            out = tiled.transpose(0, 2, 1, 3)
        else:
            out = tiled.transpose(0, 2, 3, 1)
        return np.ascontiguousarray(out)

    def unpack(self, packed_array: Any) -> Any:
        """Inverse of :meth:`pack`: restore the original 2D ``(M, K)`` array."""
        import numpy as np

        arr = np.asarray(packed_array)
        if arr.ndim != 4:
            raise ValueError(
                f"{self.name}.unpack expects a 4D packed array, got shape {arr.shape}"
            )
        if self.order == "rt_kb_ri_ki":
            m_t, k_b, tr, bk = arr.shape
            if tr != self.tile_r or bk != self.block_k:
                raise ValueError(
                    f"packed inner tile {(tr, bk)} does not match "
                    f"({self.tile_r}, {self.block_k})"
                )
            restored = arr.transpose(0, 2, 1, 3).reshape(m_t * tr, k_b * bk)
        else:
            m_t, k_b, bk, tr = arr.shape
            if tr != self.tile_r or bk != self.block_k:
                raise ValueError(
                    f"packed inner tile {(bk, tr)} does not match "
                    f"({self.block_k}, {self.tile_r})"
                )
            restored = arr.transpose(0, 3, 1, 2).reshape(m_t * tr, k_b * bk)
        return np.ascontiguousarray(restored)

    def _packed_subscript_expr(
        self, arg_name: str, r_expr: Any, k_expr: Any
    ) -> Any:
        rt = prim.FloorDiv(r_expr, self.tile_r)
        kb = prim.FloorDiv(k_expr, self.block_k)
        ri = prim.Remainder(r_expr, self.tile_r)
        ki = prim.Remainder(k_expr, self.block_k)
        if self.order == "rt_kb_ri_ki":
            return prim.Subscript(prim.Variable(arg_name), (rt, kb, ri, ki))
        return prim.Subscript(prim.Variable(arg_name), (rt, kb, ki, ri))

    def _packed_axes(self, m_t_expr: Any, k_b_expr: Any) -> tuple[Any, ...]:
        if self.order == "rt_kb_ri_ki":
            return (m_t_expr, k_b_expr, self.tile_r, self.block_k)
        return (m_t_expr, k_b_expr, self.block_k, self.tile_r)

    def _packed_dtype(self, orig_dtype: Any) -> Any:
        return orig_dtype

    def remap_kernel(
        self,
        kernel: Any,
        arg_name: str,
        *,
        name: str | None = None,
    ) -> Any:
        """Rewrite ``kernel`` so ``arg_name`` is accessed through this packed layout.

        Users write pure mathematical ``W[r, k]``; this produces a first-class
        Loopty ``@kernel`` whose ``arg_name`` parameter has the packed 4D
        shape, whose accesses are rewritten via the ISL-proved bijection, and
        whose obligations are all re-checked via :class:`~loopty.oracle.IslOracle`
        (asserting ``0 REFUTED``).
        """
        import numbers

        from loopty.fusion import (
            _build_size_to_dom_expr,
            _compile_kernel_from_source,
            _discharge_obligations,
            _ExprSubstitutor,
            _format_param_sig,
            _isl_dim_bounds,
            _render_expr,
            _resolve_loop_iterable,
        )
        from loopty.schedule import IllegalCast
        from loopty.term import ArrType

        term = kernel.term
        param_map = dict(term.params)
        if arg_name not in param_map or not isinstance(param_map[arg_name], ArrType):
            raise LayoutError(
                f"{arg_name!r} is not an array parameter of kernel {term.name!r}"
            )
        target_type = param_map[arg_name]
        if target_type.ndim != 2:
            raise LayoutError(
                f"{self.name}.remap_kernel requires a 2D array parameter, "
                f"but {arg_name!r} is {target_type.ndim}D"
            )

        ax0, ax1 = target_type.axes
        existing_names = (
            set(term.sizes)
            | {p for p, _ in term.params}
            | set(getattr(term, "scratch", ()))
        )

        def _fresh(base: str) -> str:
            cand = base
            n = 0
            while cand in existing_names:
                cand = f"{base}_{n}"
                n += 1
            existing_names.add(cand)
            return cand

        # Build size substitution: m -> tile_r * m_t, k -> block_k * k_b
        size_sub: dict[str, Any] = {}
        size_str_sub: dict[str, str] = {}

        if isinstance(ax0, prim.Variable):
            m_t_name = _fresh(f"{ax0.name}_t")
            m_t_expr: Any = prim.Variable(m_t_name)
            size_sub[ax0.name] = prim.Product((self.tile_r, m_t_expr))
            size_str_sub[ax0.name] = f"({self.tile_r} * {m_t_name})"
        elif isinstance(ax0, numbers.Integral):
            if int(ax0) % self.tile_r != 0:
                raise IllegalCast(
                    f"static axis 0 extent {int(ax0)} of {arg_name!r} is not "
                    f"divisible by tile_r={self.tile_r}"
                )
            m_t_expr = int(ax0) // self.tile_r
        else:
            raise LayoutError(
                f"unsupported symbolic axis 0 expression {ax0!r} on {arg_name!r}"
            )

        if isinstance(ax1, prim.Variable):
            k_b_name = _fresh(f"{ax1.name}_b")
            k_b_expr: Any = prim.Variable(k_b_name)
            size_sub[ax1.name] = prim.Product((self.block_k, k_b_expr))
            size_str_sub[ax1.name] = f"({self.block_k} * {k_b_name})"
        elif isinstance(ax1, numbers.Integral):
            if int(ax1) % self.block_k != 0:
                raise IllegalCast(
                    f"static axis 1 extent {int(ax1)} of {arg_name!r} is not "
                    f"divisible by block_k={self.block_k}"
                )
            k_b_expr = int(ax1) // self.block_k
        else:
            raise LayoutError(
                f"unsupported symbolic axis 1 expression {ax1!r} on {arg_name!r}"
            )

        sub_mapper = _ExprSubstitutor(size_sub)

        # Build remapped parameters and scratch
        new_params: list[tuple[str, Any]] = []
        for pname, ptype in term.params:
            if pname == arg_name:
                new_params.append(
                    (
                        pname,
                        ArrType(
                            axes=self._packed_axes(m_t_expr, k_b_expr),
                            dtype=self._packed_dtype(target_type.dtype),
                            ragged=(False, False, False, False),
                        ),
                    )
                )
            elif isinstance(ptype, ArrType):
                new_params.append(
                    (
                        pname,
                        ArrType(
                            axes=tuple(sub_mapper.rec(ax) for ax in ptype.axes),
                            dtype=ptype.dtype,
                            ragged=ptype.ragged,
                            domain=ptype.domain,
                            layout=ptype.layout,
                        ),
                    )
                )
            else:
                new_params.append((pname, ptype))

        new_scratch: list[tuple[str, Any]] = []
        sc_names = set(getattr(term, "scratch", ()))
        for tname, ttype in getattr(term, "temporaries", ()):
            if tname in sc_names:
                new_scratch.append(
                    (
                        tname,
                        ArrType(
                            axes=tuple(sub_mapper.rec(ax) for ax in ttype.axes),
                            dtype=ttype.dtype,
                            ragged=ttype.ragged,
                            domain=ttype.domain,
                            layout=ttype.layout,
                        ),
                    )
                )

        dom_lookup, size_lookup = _build_size_to_dom_expr(new_params, new_scratch)
        # Register original size expressions -> Fin.loop(tile * tiled_dim)
        if isinstance(ax0, prim.Variable):
            m_t_size_ref = size_lookup.get(
                _render_expr(m_t_expr), f"{arg_name}.dom.size"
            )
            size_lookup[ax0.name] = f"({self.tile_r} * {m_t_size_ref})"
        if isinstance(ax1, prim.Variable):
            k_b_size_ref = size_lookup.get(
                _render_expr(k_b_expr), f"{arg_name}.dom[0].size"
            )
            size_lookup[ax1.name] = f"({self.block_k} * {k_b_size_ref})"

        def _remap_access(indices: tuple[Any, ...]) -> Any:
            if len(indices) != 2:
                raise LayoutError(
                    f"expected 2D access to {arg_name!r}, got {len(indices)}D"
                )
            return self._packed_subscript_expr(arg_name, indices[0], indices[1])

        def _subst_bound_str(bstr: str) -> str:
            def repl(match: re.Match[str]) -> str:
                tok = match.group(0)
                return size_str_sub.get(tok, tok)

            return re.sub(r"\b[A-Za-z_]\w*\b", repl, bstr)

        body_lines: list[str] = []
        for stmt in term.stmts:
            indent = "    "
            for k_idx, vname in enumerate(stmt.inames):
                _lo, hi_excl = _isl_dim_bounds(stmt.domain, k_idx)
                if hi_excl is None:
                    raise LayoutError(
                        f"cannot reconstruct loop bound for {vname!r} in {term.name!r}"
                    )
                hi_sub = _subst_bound_str(hi_excl)
                it = _resolve_loop_iterable(hi_sub, dom_lookup, size_lookup)
                body_lines.append(f"{indent}for {vname} in {it}:")
                indent += "    "

            if stmt.guard is not None:
                g_sub = _rewrite_subscript_for_layout(
                    sub_mapper.rec(stmt.guard), arg_name, _remap_access
                )
                g_s = _render_expr(
                    g_sub, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}if {g_s}:")
                indent += "    "

            rhs_sub = _rewrite_subscript_for_layout(
                sub_mapper.rec(stmt.expr), arg_name, _remap_access
            )
            rhs_s = _render_expr(
                rhs_sub, dom_lookup=dom_lookup, size_lookup=size_lookup
            )

            if stmt.assignee.array == arg_name:
                remapped_lhs = _remap_access(
                    tuple(sub_mapper.rec(i) for i in stmt.assignee.indices)
                )
                lhs_s = _render_expr(
                    remapped_lhs, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
            else:
                lhs_idx = ", ".join(
                    _render_expr(
                        sub_mapper.rec(i),
                        dom_lookup=dom_lookup,
                        size_lookup=size_lookup,
                    )
                    for i in stmt.assignee.indices
                )
                lhs_s = f"{stmt.assignee.array}[{lhs_idx}]"
            body_lines.append(f"{indent}{lhs_s} = {rhs_s}")

        remapped_name = name or f"{term.name}_{arg_name}_packed"
        sig_str = _format_param_sig(new_params, new_scratch)
        source = (
            f"@kernel\n"
            f"def {remapped_name}(\n"
            f"{sig_str}\n"
            f"):\n" + "\n".join(body_lines)
        )

        extra_ns: dict[str, Any] = {}
        fn = getattr(kernel, "fn", None)
        if fn is not None and hasattr(fn, "__globals__"):
            for k, v in fn.__globals__.items():
                if not k.startswith("__") and k not in extra_ns:
                    extra_ns[k] = v

        remapped = _compile_kernel_from_source(source, remapped_name, extra_ns)
        obligations = _discharge_obligations(remapped.term)
        refuted = [f for f in obligations if f.status == Status.REFUTED]
        if refuted:
            details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
            raise IllegalCast(
                f"remapped kernel {remapped_name!r} failed obligation check: {details}"
            )
        remapped.layout_transform = self
        remapped.layout_source = source
        remapped.layout_obligations = obligations
        remapped.isl_proved = True
        return remapped


class TilePackLayout(RowBlockLayout):
    """Checked 2D tile-packing layout ``(r, c) -> (r // tr, c // tc, r % tr, ...)``."""

    def __init__(
        self,
        tile_r: int = 4,
        tile_c: int = 4,
        *,
        name: str | None = None,
    ) -> None:
        self.tile_c = tile_c
        super().__init__(
            tile_r=tile_r,
            block_k=tile_c,
            order="rt_kb_ri_ki",
            name=name or f"TilePackLayout({tile_r}x{tile_c})",
        )


class QuantBlockLayout(RowBlockLayout):
    """Checked 2D row-block layout with sub-byte ``UInt4`` / ``Int4`` packing.

    Tiles ``(M, K) -> (M // tile_r, K // block_k, tile_r, block_k)`` (ISL
    bijectivity proved on construction) and packs the inner ``block_k`` axis
    into ``block_k // 2`` ``uint8`` bytes using ``element_type`` (:data:`UInt4`
    or :data:`Int4`) in either ``"split_half"`` (GGUF Q4_0 style) or
    ``"nibble"`` mode.
    """

    def __init__(
        self,
        tile_r: int = 4,
        block_k: int = 32,
        *,
        element_type: SubByteDType = UInt4,
        pack_mode: str = "split_half",
        name: str | None = None,
    ) -> None:
        if not isinstance(element_type, SubByteDType):
            raise TypeError(
                f"element_type must be a SubByteDType (UInt4 or Int4), "
                f"got {element_type!r}"
            )
        if block_k % 2 != 0:
            raise ValueError(
                f"QuantBlockLayout requires even block_k for 4-bit packing, "
                f"got {block_k}"
            )
        if pack_mode not in ("nibble", "split_half"):
            raise ValueError(
                f"pack_mode must be 'nibble' or 'split_half', got {pack_mode!r}"
            )
        self.element_type = element_type
        self.pack_mode = pack_mode
        super().__init__(
            tile_r=tile_r,
            block_k=block_k,
            order="rt_kb_ri_ki",
            name=name
            or f"QuantBlockLayout({tile_r}x{block_k},{element_type.name},{pack_mode})",
        )

    def pack(self, host_array: Any) -> Any:
        tiled = super().pack(host_array)
        return self.element_type.pack(
            tiled, mode=self.pack_mode, block_size=self.block_k
        )

    def unpack(self, packed_array: Any) -> Any:
        unpacked_tiled = self.element_type.unpack(
            packed_array, mode=self.pack_mode, block_size=self.block_k
        )
        return super().unpack(unpacked_tiled)

    def _packed_axes(self, m_t_expr: Any, k_b_expr: Any) -> tuple[Any, ...]:
        return (m_t_expr, k_b_expr, self.tile_r, self.block_k // 2)

    def _packed_dtype(self, orig_dtype: Any) -> Any:
        import numpy as np

        return np.uint8

    def _packed_subscript_expr(
        self, arg_name: str, r_expr: Any, k_expr: Any
    ) -> Any:
        rt = prim.FloorDiv(r_expr, self.tile_r)
        kb = prim.FloorDiv(k_expr, self.block_k)
        ri = prim.Remainder(r_expr, self.tile_r)
        ki = prim.Remainder(k_expr, self.block_k)
        if self.pack_mode == "nibble":
            byte_idx = prim.FloorDiv(ki, 2)
            sel = prim.Remainder(ki, 2)
        else:
            half = self.block_k // 2
            byte_idx = prim.Remainder(ki, half)
            sel = prim.FloorDiv(ki, half)
        raw_byte = prim.Subscript(
            prim.Variable(arg_name), (rt, kb, ri, byte_idx)
        )
        # Pure integer arithmetic avoids Loopty's `&` logical-connective rule
        # and lowers to single-cycle shift/mask on uint8_t in C/Wasm.
        nibble = prim.If(
            prim.Comparison(sel, "==", 1),
            prim.FloorDiv(raw_byte, 16),
            prim.Remainder(raw_byte, 16),
        )
        if self.element_type.bias:
            from loopty.term import Difference

            return Difference((nibble, float(self.element_type.bias)))
        return nibble

