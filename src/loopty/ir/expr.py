"""Native ``lanky.ir`` plugin expression nodes and ``pymbolic`` boundary bridge.

Registers Loopty's domain-specific expression nodes (:class:`Select`,
:class:`Masked`, :class:`Chosen`, :class:`Cast`, :class:`BitwiseAnd`,
:class:`BitwiseOr`, :class:`BitwiseNot`) directly on ``lanky.ir``'s native
zero-``pymbolic`` :class:`~lanky.ir.ExprTerm` / :class:`~lanky.traits.OpTrait`
plugin contract so :mod:`lanky.visitor`, :class:`~lanky.ir.TermKey`,
:func:`~lanky.ir.structurally_equal`, :func:`~lanky.ir.render`, and
:mod:`lanky.egraph` handle them natively.

Translation to/from ``pymbolic.primitives`` is confined to the Loopy lowering
boundary via :func:`loopty_to_pymbolic` and :func:`loopty_from_pymbolic`,
delegating to :mod:`lanky.interop.pymbolic` with Loopty's ``on_unknown=``
handlers.

This module performs **zero** eager imports of ``loopy`` or ``islpy``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, ClassVar, Self

import pymbolic.primitives as prim
from lanky.ir import (
    Abs,
    Add,
    BitwiseXor,
    Call,
    Comparison,
    Elementary,
    Exists,
    ExprTerm,
    Extremum,
    FloorDiv,
    Forall,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    OpKind,
    Power,
    Product,
    PropTerm,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Term,
    TermKey,
    Var,
    render,
    structurally_equal,
)
from lanky.ir.nodes import _structural_value_key
from lanky.traits import OpTrait as LankyOpTrait
from lanky.traits import register_op_traits as register_lanky_op_traits

__all__ = [
    "ADD_TYPES",
    "BITWISE_AND_TYPES",
    "BITWISE_NOT_TYPES",
    "BITWISE_OR_TYPES",
    "BITWISE_XOR_TYPES",
    "CALL_TYPES",
    "COMPARISON_TYPES",
    "EXPR_NODE_TYPES",
    "FLOORDIV_TYPES",
    "IF_TYPES",
    "LEFT_SHIFT_TYPES",
    "LOGICAL_AND_TYPES",
    "LOGICAL_NOT_TYPES",
    "LOGICAL_OR_TYPES",
    "MAX_TYPES",
    "MIN_TYPES",
    "POWER_TYPES",
    "PRODUCT_TYPES",
    "QUOTIENT_BASE_TYPES",
    "QUOTIENT_TYPES",
    "REMAINDER_TYPES",
    "RIGHT_SHIFT_TYPES",
    "SUBSCRIPT_TYPES",
    "VAR_TYPES",
    "BitwiseAnd",
    "BitwiseNot",
    "BitwiseOr",
    "Cast",
    "Chosen",
    "Masked",
    "Select",
    "TermKey",
    "eval_expr",
    "is_expr_node",
    "loopty_from_pymbolic",
    "loopty_to_pymbolic",
    "node_kind",
    "render_expr",
    "simplify_bool_guard",
    "structural_value_key",
]


def structural_value_key(value: Any) -> Any:
    """Return a hashable, ``==``-safe structural key for ``value``."""
    if isinstance(value, prim.ExpressionNode):
        if dataclasses.is_dataclass(value):
            args = tuple(
                getattr(value, f.name) for f in dataclasses.fields(value)
            )
        else:
            args = value.__getinitargs__()
        return (
            "pymbolic",
            type(value).__qualname__,
            tuple(structural_value_key(a) for a in args),
        )
    if isinstance(value, tuple):
        return tuple(structural_value_key(item) for item in value)
    if isinstance(value, list):
        return ("list", tuple(structural_value_key(item) for item in value))
    return _structural_value_key(value)


class _ChildTuple(tuple[Any, ...]):
    """A ``tuple`` of child terms that is also callable as ``node.children()``."""

    __slots__ = ()

    def __call__(self) -> tuple[Any, ...]:
        return tuple(self)

    def __reduce__(self) -> tuple[type, tuple[tuple[Any, ...]]]:
        return (tuple, (tuple(self),))


def _check_arity(node: Any, new_children: Sequence[Any], expected: int) -> None:
    if len(new_children) != expected:
        raise ValueError(
            f"{type(node).__name__} expects {expected} child(ren), "
            f"got {len(new_children)}"
        )


# {{{ Native lanky.ir plugin expression nodes


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Select(ExprTerm):
    """A value two paths choose between: ``then if condition else else_``."""

    op: ClassVar[OpKind] = OpKind.CUSTOM
    op_trait: ClassVar[LankyOpTrait] = LankyOpTrait.PURE

    condition: Any
    then: Any
    else_: Any

    def children(self) -> tuple[Any, ...]:
        return (self.condition, self.then, self.else_)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 3)
        c0, c1, c2 = new_children[0], new_children[1], new_children[2]
        if c0 is self.condition and c1 is self.then and c2 is self.else_:
            return self
        return type(self)(c0, c1, c2)

    def render_term(self, outer: int = 0) -> str:
        return (
            f"({render_expr(self.then)} if {render_expr(self.condition)} "
            f"else {render_expr(self.else_)})"
        )


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Masked(Select):
    """A sum's term where a part of its generator's ``if`` clause holds, else zero."""


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Chosen(Select):
    """A select a body wrote, :func:`loopty.math.where`, as a term like any other."""


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Cast(ExprTerm):
    """Explicit scalar dtype conversion ``cast(operand, dtype)``."""

    op: ClassVar[OpKind] = OpKind.CUSTOM
    op_trait: ClassVar[LankyOpTrait] = LankyOpTrait.PURE

    dtype: Any
    operand: Any

    def children(self) -> tuple[Any, ...]:
        return (self.operand,)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 1)
        operand = new_children[0]
        if operand is self.operand:
            return self
        return type(self)(self.dtype, operand)

    def structural_key(self) -> tuple[Any, ...]:
        dtype_key = getattr(self.dtype, "str", repr(self.dtype))
        return (
            OpKind.CUSTOM,
            type(self),
            dtype_key,
            structural_value_key(self.operand),
        )

    def render_term(self, outer: int = 0) -> str:
        dtype_name = getattr(self.dtype, "name", str(self.dtype))
        return f"cast({render_expr(self.operand)}, {dtype_name})"


_BITWISE_LATTICE_TRAITS = (
    LankyOpTrait.PURE
    | LankyOpTrait.COMMUTATIVE
    | LankyOpTrait.ASSOCIATIVE
    | LankyOpTrait.IDEMPOTENT
    | LankyOpTrait.DISTRIBUTIVE
    | LankyOpTrait.EXACT_INT
)


class _ChildrenDescriptor:
    """Expose ``node.children`` as a callable tuple while keeping class attr callable.

    ``lanky.visitor._spec_for`` checks ``callable(getattr(cls, "children", None))``
    to detect plugin ``Term`` nodes. Making the descriptor callable on the class
    satisfies that protocol while ``node.children`` returns a ``_ChildTuple``
    that works as both an iterable ``tuple`` and a zero-arg ``children()`` method.
    """

    def __get__(self, inst: Any, owner: type[Any] | None = None) -> Any:
        if inst is None:
            return self
        return inst._children

    def __call__(self, inst: Any) -> tuple[Any, ...]:
        return inst._children


class _NaryPluginExpr(ExprTerm):
    """Shared n-ary ``children``/``with_children``/``structural_key`` base."""

    __slots__ = ("_children",)
    children: Any = _ChildrenDescriptor()

    def __init__(self, children: Iterable[Any]) -> None:
        object.__setattr__(self, "_children", _ChildTuple(children))

    def __getinitargs__(self) -> tuple[tuple[Any, ...]]:
        return (tuple(self._children),)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({tuple(self._children)!r})"

    def structural_key(self) -> tuple[Any, ...]:
        return (
            type(self).__qualname__,
            tuple(structural_value_key(c) for c in self._children),
        )

    def with_children(self, new_children: Sequence[Any]) -> Self:
        old = self._children
        if len(old) == len(new_children) and all(
            a is b for a, b in zip(old, new_children, strict=True)
        ):
            return self
        return type(self)(tuple(new_children))  # type: ignore[call-arg]


class BitwiseAnd(_NaryPluginExpr):
    """Bitwise conjunction of integer terms, as in ``a & b``."""

    __slots__ = ()
    op: ClassVar[OpKind] = OpKind.CUSTOM
    op_trait: ClassVar[LankyOpTrait] = _BITWISE_LATTICE_TRAITS

    def render_term(self, outer: int = 0) -> str:
        text = " & ".join(render_expr(c) for c in self._children)
        return f"({text})" if outer > 0 else text


class BitwiseOr(_NaryPluginExpr):
    """Bitwise disjunction of integer terms, as in ``a | b``."""

    __slots__ = ()
    op: ClassVar[OpKind] = OpKind.CUSTOM
    op_trait: ClassVar[LankyOpTrait] = _BITWISE_LATTICE_TRAITS

    def render_term(self, outer: int = 0) -> str:
        text = " | ".join(render_expr(c) for c in self._children)
        return f"({text})" if outer > 0 else text


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class BitwiseNot(ExprTerm):
    """Bitwise complement of an integer term, as in ``~a``."""

    op: ClassVar[OpKind] = OpKind.CUSTOM
    op_trait: ClassVar[LankyOpTrait] = LankyOpTrait.PURE | LankyOpTrait.EXACT_INT

    child: Any

    def children(self) -> tuple[Any, ...]:
        return (self.child,)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 1)
        child = new_children[0]
        return self if child is self.child else type(self)(child)

    def render_term(self, outer: int = 0) -> str:
        return f"~{render_expr(self.child)}"


for _plugin_cls in (Select, Masked, Chosen, Cast, BitwiseAnd, BitwiseOr, BitwiseNot):
    register_lanky_op_traits(_plugin_cls, _plugin_cls.op_trait)
del _plugin_cls


# }}}


# {{{ Canonical dual-dialect type unions (native lanky.ir + pymbolic boundary)

VAR_TYPES = Var | prim.Variable
ADD_TYPES = Add | prim.Sum
PRODUCT_TYPES = Product | prim.Product
QUOTIENT_TYPES = Quotient | prim.Quotient
FLOORDIV_TYPES = FloorDiv | prim.FloorDiv
REMAINDER_TYPES = Remainder | prim.Remainder
QUOTIENT_BASE_TYPES = Quotient | FloorDiv | Remainder | prim.QuotientBase
POWER_TYPES = Power | prim.Power
SUBSCRIPT_TYPES = Subscript | prim.Subscript
CALL_TYPES = Call | prim.Call
COMPARISON_TYPES = Comparison | prim.Comparison
LOGICAL_AND_TYPES = LogicalAnd | prim.LogicalAnd
LOGICAL_OR_TYPES = LogicalOr | prim.LogicalOr
LOGICAL_NOT_TYPES = LogicalNot | prim.LogicalNot
IF_TYPES = Select | prim.If
BITWISE_AND_TYPES = BitwiseAnd | prim.BitwiseAnd
BITWISE_OR_TYPES = BitwiseOr | prim.BitwiseOr
BITWISE_XOR_TYPES = BitwiseXor | prim.BitwiseXor
BITWISE_NOT_TYPES = BitwiseNot | prim.BitwiseNot
LEFT_SHIFT_TYPES = LeftShift | prim.LeftShift
RIGHT_SHIFT_TYPES = RightShift | prim.RightShift
MIN_TYPES = prim.Min
MAX_TYPES = prim.Max
EXPR_NODE_TYPES = Term | prim.ExpressionNode


def is_expr_node(value: Any) -> bool:
    """Return whether ``value`` is a symbolic ``lanky.ir.Term`` or ``pymbolic`` node."""
    return isinstance(value, EXPR_NODE_TYPES)


def _as_const_bool(value: Any) -> bool | None:
    """Return ``bool(value)`` if ``value`` is a Python/NumPy bool, else ``None``."""
    if isinstance(value, bool):
        return value
    if type(value).__module__ == "numpy" and type(value).__name__ == "bool_":
        return bool(value)
    return None


def _as_const_number(value: Any) -> int | float | bool | None:
    """Return a concrete Python scalar if ``value`` is a concrete int/float/bool."""
    if isinstance(value, bool | int | float):
        return value
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        item = value.item()
        if isinstance(item, bool | int | float):
            return item
    return None


def _const_cmp(left: Any, op: str, right: Any) -> bool | None:
    """Evaluate a concrete numeric/boolean comparison, or ``None`` if symbolic."""
    lv = _as_const_number(left)
    rv = _as_const_number(right)
    if lv is None or rv is None:
        return None
    if op == "==":
        return bool(lv == rv)
    if op == "!=":
        return bool(lv != rv)
    if op == "<":
        return bool(lv < rv)
    if op == "<=":
        return bool(lv <= rv)
    if op == ">":
        return bool(lv > rv)
    if op == ">=":
        return bool(lv >= rv)
    return None


def simplify_bool_guard(expr: Any) -> Any:
    """Constant-fold boolean identities in guards before ISL narrowing.

    Eliminates dead disjuncts/conjuncts produced by ``Const`` specialization
    (e.g. ``False | affine_guard -> affine_guard``, ``True | x -> True``,
    ``True & affine_guard -> affine_guard``, ``False & x -> False``,
    ``not True -> False``, and constant numeric comparisons).
    """
    if expr is None:
        return None
    bval = _as_const_bool(expr)
    if bval is not None:
        return bval
    if isinstance(expr, COMPARISON_TYPES):
        folded = _const_cmp(expr.left, expr.operator, expr.right)
        return folded if folded is not None else expr
    if isinstance(expr, LOGICAL_NOT_TYPES):
        child = simplify_bool_guard(expr.child)
        if isinstance(child, bool):
            return not child
        if isinstance(child, LOGICAL_NOT_TYPES):
            return child.child
        return expr if child is expr.child else type(expr)(child)
    if isinstance(expr, LOGICAL_OR_TYPES):
        kept: list[Any] = []
        changed = False
        for raw in expr.children:
            sub = simplify_bool_guard(raw)
            if sub is True:
                return True
            if sub is False:
                changed = True
                continue
            if isinstance(sub, LOGICAL_OR_TYPES):
                kept.extend(sub.children)
                changed = True
                continue
            if sub is not raw:
                changed = True
            kept.append(sub)
        if not kept:
            return False
        if len(kept) == 1:
            return kept[0]
        return type(expr)(tuple(kept)) if changed else expr
    if isinstance(expr, LOGICAL_AND_TYPES):
        kept = []
        changed = False
        for raw in expr.children:
            sub = simplify_bool_guard(raw)
            if sub is False:
                return False
            if sub is True:
                changed = True
                continue
            if isinstance(sub, LOGICAL_AND_TYPES):
                kept.extend(sub.children)
                changed = True
                continue
            if sub is not raw:
                changed = True
            kept.append(sub)
        if not kept:
            return True
        if len(kept) == 1:
            return kept[0]
        return type(expr)(tuple(kept)) if changed else expr
    return expr


# }}}


# {{{ Safe rendering and evaluation over native lanky.ir + plugin nodes


def node_kind(expr: Any) -> Any:
    """Canonical operator tag shared across native ``lanky.ir`` and ``pymbolic``."""
    if isinstance(expr, VAR_TYPES):
        return "var"
    if isinstance(expr, ADD_TYPES):
        return "add"
    if isinstance(expr, PRODUCT_TYPES):
        return "product"
    if isinstance(expr, QUOTIENT_TYPES):
        return "quotient"
    if isinstance(expr, FLOORDIV_TYPES):
        return "floor_div"
    if isinstance(expr, REMAINDER_TYPES):
        return "remainder"
    if isinstance(expr, POWER_TYPES):
        return "power"
    if isinstance(expr, SUBSCRIPT_TYPES):
        return "subscript"
    if isinstance(expr, CALL_TYPES):
        return "call"
    if isinstance(expr, COMPARISON_TYPES):
        return "comparison"
    if isinstance(expr, LOGICAL_AND_TYPES):
        return "logical_and"
    if isinstance(expr, LOGICAL_OR_TYPES):
        return "logical_or"
    if isinstance(expr, LOGICAL_NOT_TYPES):
        return "logical_not"
    if isinstance(expr, IF_TYPES):
        return "if"
    if isinstance(expr, BITWISE_AND_TYPES):
        return "bitwise_and"
    if isinstance(expr, BITWISE_OR_TYPES):
        return "bitwise_or"
    if isinstance(expr, BITWISE_XOR_TYPES):
        return "bitwise_xor"
    if isinstance(expr, BITWISE_NOT_TYPES):
        return "bitwise_not"
    if isinstance(expr, LEFT_SHIFT_TYPES):
        return "left_shift"
    if isinstance(expr, RIGHT_SHIFT_TYPES):
        return "right_shift"
    if isinstance(expr, Term):
        return (expr.op, type(expr)) if expr.op is OpKind.CUSTOM else str(expr.op)
    mm = getattr(expr, "mapper_method", None)
    return mm if mm is not None else type(expr).__name__


def render_expr(expr: Any) -> str:
    """Render a native ``lanky.ir.Term``, Loopty plugin node, or ``pymbolic`` expr."""
    if isinstance(expr, Term):
        return render(expr)
    if isinstance(expr, prim.ExpressionNode):
        from pymbolic.mapper.stringifier import StringifyMapper

        try:
            return str(StringifyMapper()(expr))
        except ValueError:
            return render(loopty_from_pymbolic(expr))
    return str(expr)


def eval_expr(expr: Any, env: Mapping[str, Any] | None = None) -> Any:
    """Evaluate a native ``lanky.ir.Term``, Loopty plugin node, or ``pymbolic`` expr."""
    context: Mapping[str, Any] = {} if env is None else env
    if isinstance(expr, bool | int | float | complex):
        return expr
    if isinstance(expr, Term):
        return _eval_term(expr, context)
    if isinstance(expr, prim.ExpressionNode):
        from pymbolic import evaluate as _pymbolic_eval

        return _pymbolic_eval(expr, dict(context))
    return expr


def _eval_term(node: Any, env: Mapping[str, Any]) -> Any:
    if isinstance(node, Select):
        cond = _eval_term(node.condition, env)
        return _eval_term(node.then if cond else node.else_, env)
    if isinstance(node, BitwiseAnd):
        vals = [_eval_term(c, env) for c in node.children]
        acc = vals[0]
        for v in vals[1:]:
            acc = acc & v
        return acc
    if isinstance(node, BitwiseOr):
        vals = [_eval_term(c, env) for c in node.children]
        acc = vals[0]
        for v in vals[1:]:
            acc = acc | v
        return acc
    if isinstance(node, BitwiseNot):
        return ~_eval_term(node.child, env)
    if isinstance(node, Cast):
        import numpy as np

        val = _eval_term(node.operand, env)
        return np.dtype(node.dtype).type(val)
    if isinstance(node, prim.ExpressionNode):
        from pymbolic import evaluate as _pymbolic_eval

        return _pymbolic_eval(node, dict(env))
    if isinstance(node, Term):
        from lanky.ir import evaluate as _lanky_eval

        return _lanky_eval(node, env)
    return node


# }}}


# {{{ Bidirectional pymbolic interop at the Loopy boundary


def loopty_to_pymbolic(
    expr: Any,
    *,
    on_unknown: Callable[[Any], Any] | None = None,
) -> Any:
    """Translate a native ``lanky.ir`` / Loopty plugin term to ``pymbolic.primitives``.

    Delegates standard nodes to :func:`lanky.interop.pymbolic.to_pymbolic` and
    handles Loopty's plugin nodes (:class:`Select`, :class:`Cast`,
    :class:`BitwiseAnd`, :class:`BitwiseOr`, :class:`BitwiseNot`,
    :class:`~loopty.ir.term.Access`, etc.) via ``on_unknown=``.
    """
    from lanky.interop.pymbolic import Untranslatable, to_pymbolic

    def _rec(node: Any) -> Any:
        if isinstance(node, prim.ExpressionNode):
            return node
        return to_pymbolic(node, on_unknown=_handle_unknown)

    def _handle_unknown(node: Any) -> Any:
        if isinstance(node, prim.ExpressionNode):
            return node
        if isinstance(node, Select):
            return prim.If(_rec(node.condition), _rec(node.then), _rec(node.else_))
        if isinstance(node, BitwiseAnd):
            return prim.BitwiseAnd(tuple(_rec(c) for c in node.children))
        if isinstance(node, BitwiseOr):
            return prim.BitwiseOr(tuple(_rec(c) for c in node.children))
        if isinstance(node, BitwiseNot):
            return prim.BitwiseNot(_rec(node.child))
        if isinstance(node, Cast):
            import numpy as np

            dtype = np.dtype(node.dtype)
            return prim.Call(prim.Variable(dtype.name), (_rec(node.operand),))
        cls = type(node)
        if cls.__name__ == "Access" and cls.__module__ == "loopty.ir.term":
            indices = tuple(_rec(i) for i in node.indices)
            idx = indices[0] if len(indices) == 1 else indices
            return prim.Subscript(prim.Variable(node.array), idx)
        if on_unknown is not None:
            return on_unknown(node)
        raise Untranslatable(
            f"cannot translate Loopty node {type(node).__name__} ({node!r}) "
            "to pymbolic; pass on_unknown= to handle it"
        )

    return _rec(expr)


def loopty_from_pymbolic(
    expr: Any,
    *,
    on_unknown: Callable[[Any], Any] | None = None,
    recognize_builtins: bool = True,
) -> Any:
    """Translate a ``pymbolic.primitives`` expression into native ``lanky.ir`` / Loopty.

    Delegates standard nodes to :func:`lanky.interop.pymbolic.from_pymbolic` and
    handles ``prim.If`` (:class:`Select`), ``prim.BitwiseAnd``, ``prim.BitwiseOr``,
    ``prim.BitwiseNot``, and ``loopy.symbolic.TypeCast`` (:class:`Cast`) via
    ``on_unknown=``.
    """
    from lanky.interop.pymbolic import Untranslatable, from_pymbolic

    def _rec(node: Any) -> Any:
        if isinstance(node, Term):
            return node
        return from_pymbolic(
            node,
            on_unknown=_handle_unknown,
            recognize_builtins=recognize_builtins,
        )

    def _handle_unknown(node: Any) -> Any:
        if isinstance(node, Term):
            return node
        if isinstance(node, prim.If):
            return Select(_rec(node.condition), _rec(node.then), _rec(node.else_))
        if isinstance(node, prim.BitwiseAnd):
            return BitwiseAnd(tuple(_rec(c) for c in node.children))
        if isinstance(node, prim.BitwiseOr):
            return BitwiseOr(tuple(_rec(c) for c in node.children))
        if isinstance(node, prim.BitwiseNot):
            return BitwiseNot(_rec(node.child))
        cls = type(node)
        if (
            cls.__name__ == "TypeCast"
            and hasattr(node, "type")
            and hasattr(node, "child")
        ):
            dtype = getattr(node.type, "numpy_dtype", node.type)
            return Cast(dtype, _rec(node.child))
        if on_unknown is not None:
            return on_unknown(node)
        raise Untranslatable(
            f"cannot translate pymbolic node {type(node).__name__} ({node!r}) "
            "to Loopty TermIR; pass on_unknown= to handle it"
        )

    return _rec(expr)


# }}}


# Keep unused re-exports referenced cleanly for static checkers.
_REFS = (
    Abs,
    Elementary,
    Exists,
    Extremum,
    Forall,
    PropTerm,
    Sum,
    structurally_equal,
)
