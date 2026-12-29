"""Layout pieces, polynomial/affine address analysis, and dim-tag inference."""

from __future__ import annotations

import inspect
from collections.abc import (
    Collection,
    Sequence,
)
from dataclasses import dataclass
from typing import Any

import islpy as isl
from lanky.ir import Add as _lanky_Add
from lanky.ir import Product as _lanky_Product
from lanky.prelude import FinType

from loopty.ir import (
    flow,
    idx,
)
from loopty.ir.expr import (
    ADD_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    VAR_TYPES,
)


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


def _without(obj: Any, values: Any) -> Any:
    """``obj`` at the sizes ``values``, which are then no parameters of it."""
    for name, value in values.items():
        at = obj.find_dim_by_name(isl.dim_type.param, name)
        if at >= 0:
            obj = obj.fix_val(isl.dim_type.param, at, int(value))
            obj = obj.project_out(isl.dim_type.param, at, 1)
    return obj


class _Named:
    """A layout's function under another name: ``dim_tags N3,N0,N1,N2``."""

    def __init__(self, fn: Any, name: str) -> None:
        self.fn = fn
        self.__name__ = name
        self.__code__ = fn.__code__
        self.__globals__ = {}


@dataclass(frozen=True, eq=False)
class Piece:
    """One function of a layout: its cells, its address, its buffer."""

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
        """The function called with ``args``, ``sizes`` the sizes it computes with."""
        if isinstance(self.fn, _Named):
            from loopty.backends.lower import _plain
            from loopty.ir.expr import eval_expr
            from loopty.verify.hypotheses import substitute

            values = {**(sizes or {}), **dict(zip(self.names, args, strict=True))}
            at = [substitute(a, values) for a in components(self.address)]
            if all(isinstance(value, int) for value in values.values()):
                return _shaped([eval_expr(_plain(a), {}) for a in at])
            return _shaped(at)
        fn = _with_sizes(self.fn, sizes or {}) if self.sizes else self.fn
        return fn(*args)

    def stated(
        self, indices: Sequence[Any], got: Any, sizes: dict[str, Any] | None = None
    ) -> str | None:
        """Why ``got``, the function's address at ``indices``, is not the stated one."""
        import numbers

        from lanky.terms import render

        from loopty.backends.lower import _plain
        from loopty.ir.expr import eval_expr
        from loopty.verify.hypotheses import substitute

        sizes = dict(sizes or {})
        values = tuple(indices[0]) if self.packed else tuple(indices)
        if len(values) == len(self.names) and all(
            isinstance(value, numbers.Integral)
            for value in (*values, *sizes.values())
        ):
            env = {**sizes, **dict(zip(self.names, values, strict=True))}
            stated = _shaped(
                [eval_expr(_plain(a), env) for a in components(self.address)]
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
    from loopty.verify.window import _walk

    return {
        node.name
        for node in _walk(expr)
        if isinstance(node, VAR_TYPES) and node.name not in names
    }


def _with_sizes(fn: Any, sizes: dict[str, Any]) -> Any:
    """``fn`` with each name of ``sizes`` bound in its globals, a size it computes..."""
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
    from loopty.backends.lower import _plain

    if isinstance(expr, bool):
        return False
    return isinstance(expr, int) or idx.is_affine(_plain(expr))


#: A polynomial: each monomial, its names and their powers in order, to its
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
    """``expr`` multiplied out, a polynomial with integer coefficients, or ``None``."""
    from loopty.backends.lower import _plain

    expr = _plain(expr)
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return {(): expr} if expr else {}
    if isinstance(expr, VAR_TYPES):
        return {((expr.name, 1),): 1}
    if isinstance(expr, ADD_TYPES):
        out: Polynomial = {}
        for child in expr.children:
            found = polynomial(child)
            if found is None:
                return None
            for key, value in found.items():
                out[key] = out.get(key, 0) + value
        return {key: value for key, value in out.items() if value}
    if isinstance(expr, PRODUCT_TYPES):
        out = {(): 1}
        for child in expr.children:
            found = polynomial(child)
            if found is None:
                return None
            out = _times(out, found)
        return out
    if isinstance(expr, POWER_TYPES):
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
            terms.append(_lanky_Product(tuple(factors)))
    if not terms:
        return 0
    return terms[0] if len(terms) == 1 else _lanky_Add(tuple(terms))


def _folded(expr: Any, values: dict[str, int]) -> Any:
    """``expr`` at the sizes ``values``, multiplied out where it is a polynomial."""
    from loopty.verify.hypotheses import substitute

    if isinstance(expr, tuple):
        return tuple(_folded(v, values) for v in expr)
    if not values or isinstance(expr, int):
        return expr
    found = polynomial(substitute(expr, dict(values)))
    if found is None:
        return substitute(expr, dict(values))
    return _term(found)


def _normal(expr: Any) -> Any:
    """``expr`` multiplied out where its products of unknowns cancel, else itself."""
    if isinstance(expr, bool) or _affine(expr):
        return expr
    found = polynomial(expr)
    if found is None:
        return expr
    term = _term(found)
    return term if _affine(term) else expr


def _same_address(got: Any, stated: Any) -> bool:
    """Whether two addresses are one term at every value of what they name."""
    from lanky.terms import structurally_equal

    from loopty.backends.lower import _plain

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

    from loopty.ir.domain import Polyhedron, index_domain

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
    """The module constants ``fn`` reads, the numbers by name: ``{"N": 3}``."""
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
    """The address as ``fn`` writes it, its module constants not folded, or ``None``."""
    from lanky.terms import Var, structurally_equal

    from loopty.backends.lower import _plain
    from loopty.verify.hypotheses import substitute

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

    from loopty.ir.kernel import ensure_registered

    ensure_registered()
    registry.register_object(obj)


def _lower_plain(expr: Any) -> Any:
    from loopty.backends.lower import _plain

    return _plain(expr)


def _verify_substitute(expr: Any, mapping: Any) -> Any:
    from loopty.verify.hypotheses import substitute

    return substitute(expr, mapping)


def _verify_obligations() -> Any:
    from loopty.verify import obligations

    return obligations


def _verify_oracle() -> Any:
    from loopty.verify import oracle

    return oracle
