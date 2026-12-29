"""Shared expression-tree walkers, structural keys, and type helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.ir import (
    Term as LankyTerm,
)
from loopy.symbolic import TypeCast

from loopty.backends.targets import (
    LoweringError,
)
from loopty.ir.description import fast_init_args
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.operations import ScalarLiteral
from loopty.ir.promotion import Promotion
from loopty.ir.term import (
    Access,
    Reduction,
    subtracted,
)

if TYPE_CHECKING:
    pass


#: The functions of :mod:`loopty.math` that loopty defines in the generated code.
_INTRINSICS = (
    "popcount",
    "popcount32",
    "popcount64",
    "clz",
    "clz32",
    "clz64",
    "from_bf16",
    "isfinite",
    "rint",
    "exp1",
)

_BITWISE_LOWER: dict[str, Any] = {
    "bit_and": lambda ops: prim.BitwiseAnd(tuple(ops)),
    "bit_or": lambda ops: prim.BitwiseOr(tuple(ops)),
    "bit_xor": lambda ops: prim.BitwiseXor(tuple(ops)),
    "lshift": lambda ops: prim.LeftShift(*ops),
    "rshift": lambda ops: prim.RightShift(*ops),
}


def _names_in(expr: Any) -> set[str]:
    """Free variable names of a size expression."""
    return {node.name for node in walk(expr) if isinstance(node, VAR_TYPES)}


def _same_set(left: isl.Set, right: isl.Set) -> bool:
    """Are two domains the same set, once their parameters are aligned?"""
    try:
        first = left.align_params(right.get_space())
        second = right.align_params(first.get_space())
    except Exception:  # pragma: no cover - isl declines to align
        return False
    return bool(first.is_equal(second))


def expr_children(expr: Any) -> tuple[Any, ...]:
    """The subexpressions of a node, for the generic walks below."""
    if isinstance(expr, Access):
        return tuple(expr.indices)
    if isinstance(expr, Reduction):
        return (expr.body,)
    if isinstance(expr, SUBSCRIPT_TYPES):
        index = expr.index
        return (expr.aggregate, *(index if isinstance(index, tuple) else (index,)))
    if isinstance(expr, LankyTerm):
        return fast_init_args(expr)
    if isinstance(expr, EXPR_NODE_TYPES):
        if dataclasses.is_dataclass(expr):
            return tuple(getattr(expr, f.name) for f in dataclasses.fields(expr))
        return tuple(expr.__getinitargs__())
    if isinstance(expr, tuple | list):
        return tuple(expr)
    return ()


_children = expr_children


def walk(expr: Any) -> Iterator[Any]:
    """Every node of an expression tree, parents before children."""
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        children = _children(node)
        if children:
            stack.extend(reversed(children))


class _Keys:
    """Exact keys for the nodes of one expression, as small integers."""

    def __init__(self) -> None:
        self._of: dict[int, tuple[Any, int]] = {}
        self._table: dict[Any, int] = {}

    def __call__(self, expr: Any) -> int:
        known = self._of.get(id(expr))
        if known is not None:
            return known[1]
        stack: list[tuple[Any, bool]] = [(expr, False)]
        while stack:
            node, ready = stack.pop()
            if id(node) in self._of:
                continue
            children = () if _is_literal(node) else _children(node)
            if children and not ready:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(children))
                continue
            if _is_literal(node):
                shape: Any = (
                    ("number", type(node), node.dtype.str, node.tobytes())
                    if isinstance(node, np.generic)
                    else ("number", type(node), repr(node))
                )
            elif isinstance(node, Access):
                shape = (
                    Access,
                    node.array,
                    tuple(self._of[id(child)][1] for child in children),
                )
            elif isinstance(node, Reduction):
                shape = (
                    Reduction,
                    node.op,
                    node.inames,
                    node.exactness,
                    node.unnarrowed,
                    str(node.domain),
                    repr(node.dtype),
                    repr(node.clause),
                    self._of[id(node.body)][1],
                )
            elif children or isinstance(node, EXPR_NODE_TYPES | tuple | list):
                shape = (
                    type(node),
                    tuple(self._of[id(child)][1] for child in children),
                )
            else:
                try:
                    hash(node)
                    shape = ("leaf", type(node), node)
                except TypeError:
                    shape = ("leaf", type(node), repr(node))
            # Retain a strong reference to ``node`` alongside its key so CPython
            self._of[id(node)] = (node, self._table.setdefault(shape, len(self._table)))
        return self._of[id(expr)][1]


def reductions_of(expr: Any) -> tuple[Reduction, ...]:
    """Every :class:`~loopty.ir.term.Reduction` in ``expr``, outermost first."""
    return tuple(node for node in walk(expr) if isinstance(node, Reduction))


def _reduction_nesting(expr: Any) -> list[tuple[Reduction, tuple[int, ...]]]:
    """Every reduction in ``expr``, with the reductions it is nested in."""
    out: list[tuple[Reduction, tuple[int, ...]]] = []

    def visit(node: Any, enclosing: tuple[int, ...]) -> None:
        if isinstance(node, Reduction):
            position = len(out)
            out.append((node, enclosing))
            visit(node.body, (*enclosing, position))
            return
        for child in _children(node):
            visit(child, enclosing)

    visit(expr, ())
    return out


def _real_isfinite(operand: Any, dtype: np.dtype) -> prim.Expression:
    """``isfinite`` of a real ``operand`` of ``dtype``, written without a call."""
    limit = dtype.type(np.finfo(dtype).max)
    return prim.LogicalAnd((
        prim.Comparison(ScalarLiteral.of(-limit), "<=", operand),
        prim.Comparison(operand, "<=", ScalarLiteral.of(limit)),
    ))


def _real_absolute(operand: Any, dtype: np.dtype) -> prim.Expression:
    """``abs`` of a real ``operand`` of ``dtype``, written without a call (#154)."""
    zero = dtype.type(0)
    return prim.If(
        prim.Comparison(operand, "<", zero),
        prim.Product((dtype.type(-1), operand)),
        prim.If(prim.Comparison(operand, "==", zero), zero, operand),
    )


def _subtracted_zero(expr: Any, promotion: Promotion | None) -> tuple[Any, ...]:
    """The operands of a sum, the integer ``0`` a real difference subtracts as ``-..."""
    children = tuple(expr.children)
    last = len(children) - 1
    zero = children[last]
    if (
        promotion is None
        or not subtracted(expr, last)
        or isinstance(zero, bool)
        or not isinstance(zero, int)
        or zero != 0
    ):
        return children
    steps = promotion.steps(expr)
    dtype = steps[-1].compiled if len(steps) == last else None
    if dtype is None or dtype.kind not in "fc":
        return children
    return (*children[:last], np.finfo(dtype).dtype.type(-0.0))


def _without_widening(step: Any) -> Any:
    """``step`` without converting an operand to an integer dtype."""

    def kept(dtype: np.dtype | None) -> np.dtype | None:
        return dtype if dtype is None or dtype.kind not in "biu" else None

    left, right = kept(step.left), kept(step.right)
    if left is step.left and right is step.right:
        return step
    return dataclasses.replace(step, left=left, right=right)


def _untyped(expr: Any) -> bool:
    """Whether ``expr`` is a Python int loopy cannot type, past 64 bits (#140)."""
    return (
        isinstance(expr, int)
        and not isinstance(expr, bool)
        and not -(2**63) <= expr < 2**63
    )


def _beyond_integers(operand: Any, other: np.dtype | None) -> Any:
    """``operand`` as :meth:`ExpressionLowerer.map_comparison` compares it."""
    if (
        not _untyped(operand)
        or other is None
        or other.kind not in "biu"
        or 0 <= operand < 2**64
    ):
        return operand
    return np.float64(2.0**65 if operand > 0 else -(2.0**65))


def _untyped_message(value: int, where: str = "") -> str:
    """Why an integer literal past 64 bits is refused, and what to write."""
    at = f" at {where}" if where else ""
    exponent = abs(value).bit_length() - 1
    try:
        real = float(value)
    except OverflowError:
        # Past the largest double: numpy refuses it beside a real too.
        fix = (
            "no real holds it either (numpy raises 'int too large to convert "
            "to float'), so compute without it"
        )
    else:
        if abs(value) == 2**exponent:
            spelled = f"{'-' if value < 0 else ''}2.0 ** {exponent}"
        else:
            spelled = repr(real)
        fix = f"write it as a real, {spelled}, which both runs compute with alike"
    return (
        f"the integer {value}{at} is past 64 bits, and the compiled kernel has "
        "no integer type that holds it: loopy types an integer literal as "
        "int32 or int64. Such a literal is written in numpy's type where numpy "
        "computes the operation it stands in in a real or a uint64 that holds "
        f"it, x[i] * 2**70, and nowhere else; {fix}"
    )


def _refuse_untyped(operands: Sequence[Any]) -> None:
    """Refuse an integer literal past 64 bits that no step wrote in a type."""
    for operand in operands:
        if _untyped(operand):
            raise LoweringError(_untyped_message(operand))


def _is_literal(expr: Any) -> bool:
    """Whether ``expr`` is a number, which :func:`_converted` writes in a dtype."""
    return isinstance(expr, bool | int | float | complex | np.number | np.bool_)


def _converted(expr: Any, dtype: np.dtype) -> Any:
    """``expr`` computed in ``dtype``: a literal written in it, anything else cast."""
    if _is_literal(expr):
        return dtype.type(expr)
    return TypeCast(dtype, expr)
