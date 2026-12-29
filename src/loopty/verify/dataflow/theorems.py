"""Real-sort predicates, exactness checks, and cited-theorem instantiation."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from lanky.prelude import FinType, Refined, Sort
from lanky.terms import Forall

from loopty.ir import flow
from loopty.ir.expr import (
    CALL_TYPES,
    COMPARISON_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import ArrType, Hypothesis, Term


def _real(sort: Any) -> bool:
    """Whether the points of ``sort`` are reals: ``Real``, or a numpy float type."""
    import numpy as np

    base = sort.base if isinstance(sort, Refined) else sort
    if isinstance(base, Sort):
        return base.name == "Real"
    try:
        return bool(np.issubdtype(np.dtype(base), np.floating))
    except TypeError:
        return False


def _integral(sort: Any) -> bool:
    """Whether the points of ``sort`` are integers, which isl can compare."""
    from loopty.ir.contract import integral_sort

    return integral_sort(sort)


def _codomain(sort: Any) -> Any:
    """The values of a family of families, ``Real`` for ``Fn[Nat, Fn[Nat, Real]]``."""
    from lanky.prelude import FnType

    while isinstance(sort, FnType):
        sort = sort.codomain
    return sort


def real_names(term: Term) -> set[str]:
    """The kernel's arrays of reals and its scalars that are reals."""
    return {
        name
        for name, typ in term.params
        if _real(typ.dtype if isinstance(typ, ArrType) else typ)
    }


def exact(prop: Any, reals: set[str], families: Collection[str] = ()) -> bool:
    """Whether ``prop`` says the same of floats read as reals as it says of floats."""
    from loopty.verify.hypotheses import _call_spine, _names

    def value(expr: Any) -> bool:
        if isinstance(expr, bool):
            return False
        if isinstance(expr, int | float):
            return True
        if isinstance(expr, VAR_TYPES):
            return True
        if isinstance(expr, SUBSCRIPT_TYPES):
            return isinstance(expr.aggregate, VAR_TYPES)
        if isinstance(expr, CALL_TYPES):
            spine = _call_spine(expr)
            return spine is not None and spine[0] in families
        if isinstance(expr, PRODUCT_TYPES):
            # -x, which pymbolic writes as a product with -1
            rest = [child for child in expr.children if not isinstance(child, int)]
            signs = [child for child in expr.children if isinstance(child, int)]
            return (
                len(rest) == 1 and all(s in (1, -1) for s in signs) and value(rest[0])
            )
        return False

    def visit(node: Any) -> bool:
        if isinstance(node, Forall):
            return visit(node.body) and (node.guard is None or visit(node.guard))
        if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            return all(visit(child) for child in node.children)
        if isinstance(node, LOGICAL_NOT_TYPES):
            return visit(node.child)
        if isinstance(node, COMPARISON_TYPES):
            if not (_names(node.left) | _names(node.right)) & reals:
                return True
            return value(node.left) and value(node.right)
        return not (_names(node) & reals)

    return visit(prop)


# }}}


# {{{ a cited theorem


def theorem_instances(
    term: Term,
    theorems: Sequence[Any],
    available: Sequence[Hypothesis],
    equations: Sequence[Hypothesis],
) -> list[Hypothesis]:
    """The instances of the cited theorems whose hypotheses ``available`` give."""
    from loopty.verify.claim_bounds import checked_reads
    from loopty.verify.hypotheses import linear
    from loopty.verify.hypotheses import theorem_instances as instances_of

    sizes = set(flow.size_names(term))
    written = {stmt.assignee.array for stmt in term.stmts}

    def nonnegative(expr: Any) -> bool:
        form = linear(expr)
        if form is None:
            return False
        names, constant = form
        return constant >= 0 and all(
            coefficient >= 0 and name in sizes for name, coefficient in names.items()
        )

    integral = sizes | {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and _integral(typ)
    }

    def integer(expr: Any) -> bool:
        form = linear(expr)
        return form is not None and all(name in integral for name in form[0])

    types = dict(term.params)

    def fits(array: str, domains: tuple[Any, ...], codomain: Any) -> str | None:
        typ = types.get(array)
        if not isinstance(typ, ArrType) or typ.ndim != len(domains):
            return f"{array} does not have the family's {len(domains)} axes"
        return applicable(term, written, array, codomain)

    scalars = real_scalars(term)

    def real(expr: Any) -> bool:
        return _real_value(expr, scalars)

    out: list[Hypothesis] = []
    for theorem in theorems:
        found, _reasons = instances_of(
            theorem, available, fits, nonnegative, integer, real
        )
        out.extend(
            h for h in found if not isinstance(checked_reads(term, h.claim), str)
        )
    return out


def real_scalars(term: Term) -> set[str]:
    """The kernel's scalars that are reals: ``s`` of ``s: Real``."""
    return {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and _real(typ)
    }


def _real_value(expr: Any, scalars: Collection[str]) -> bool:
    """Whether a theorem's ``Real`` may stand for ``expr``: a real scalar, or a number.
    """
    if isinstance(expr, bool):
        return False
    if isinstance(expr, int | float):
        return True
    return isinstance(expr, VAR_TYPES) and expr.name in scalars


def applicable(term: Term, written: set[str], array: str, codomain: Any) -> str | None:
    """Why the kernel's ``array`` cannot stand for a family into ``codomain``."""
    types = dict(term.params)
    typ = types.get(array)
    if not isinstance(typ, ArrType):
        return f"{array} is no array of {term.name}'s"
    element = typ.dtype.base if isinstance(typ.dtype, Refined) else typ.dtype
    wanted = codomain.base if isinstance(codomain, Refined) else codomain
    name = getattr(wanted, "name", None)
    if name == "Real":
        if _real(element):
            return None
        return f"the elements of {array} are not reals"
    if not _integral(element):
        return f"the elements of {array} are not integers"
    if name == "Int":
        return None
    if array in written:
        return (
            f"{term.name} writes {array}, and nothing says its cells are points of "
            f"{codomain}: a claim about them is over Int"
        )
    if name == "Nat" and (
        isinstance(element, FinType) or getattr(element, "name", None) == "Nat"
    ):
        return None
    if isinstance(wanted, FinType) and isinstance(element, FinType):
        from loopty.verify.hypotheses import structural_key

        if structural_key(wanted.bound) == structural_key(element.bound):
            return None
    return f"the elements of {array} are points of {typ.dtype}, not of {codomain}"


# }}}

