"""Canonical single-dispatch visitors, folders, and rewriters for Loopty IR.

Provides five composable base classes covering ``pymbolic.primitives``,
``lanky.terms``, and :mod:`loopty.ir.term` nodes (``Term``, ``Stmt``,
``Access``, ``Reduction``, ``Call``, ``Argument``, ``ScopedTemp``) with
MRO-cached single dispatch (``visit_<ClassName>`` falling back to
``generic_visit``):

- :class:`ExprVisitor`: read-only traversal over expressions, ``Access``, and
  ``Reduction``.
- :class:`ExprRewriter`: bottom-up expression rewriter with **structural
  sharing** (returns the exact original node unchanged when no child changed).
- :class:`ExprFolder`: bottom-up structural fold/reduction over expressions.
- :class:`TermVisitor`: full-IR traversal extending :class:`ExprVisitor` to
  ``Term``, ``Stmt``, ``Call`` (via ``visit_KernelCall``), ``Argument``,
  ``ScopedTemp``, and ``ArrType``.
- :class:`TermRewriter`: full-IR rewriter extending :class:`ExprRewriter` with
  end-to-end structural sharing from leaf expressions up to ``Term``.

This module performs **zero** eager imports of ``loopy``, ``islpy``, or higher
Loopty subpackages.
"""

from __future__ import annotations

import dataclasses
import numbers
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import pymbolic.primitives as prim
from lanky.ir import Term as LankyTerm
from lanky.ir import Var as LankyVar
from lanky.visitor import children as lanky_children
from lanky.visitor import rebuild as lanky_rebuild

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_BASE_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

__all__ = [
    "ExprFolder",
    "ExprRewriter",
    "ExprVisitor",
    "TermRewriter",
    "TermVisitor",
    "expr_vars",
    "iter_expr_children",
    "substitute_expr",
    "walk_expr",
]


def _is_leaf_scalar(node: Any) -> bool:
    return node is None or isinstance(node, bool | str | bytes | numbers.Number)


def _is_term_module(module: str) -> bool:
    return module == "loopty.ir.term" or module.startswith("loopty.ir.term.")


def _is_term_node(node: Any, name: str) -> bool:
    cls = type(node)
    return cls.__name__ == name and _is_term_module(cls.__module__)


_DISPATCH_ALIASES: dict[tuple[str, str], str] = {
    ("lanky.terms", "Add"): "visit_Sum",
    ("lanky.terms", "Var"): "visit_Variable",
    ("loopty.ir.expr", "Select"): "visit_If",
    ("pymbolic.primitives", "Variable"): "visit_Var",
    ("pymbolic.primitives", "Sum"): "visit_Add",
    ("pymbolic.primitives", "If"): "visit_Select",
}


def _dispatch_names(node_cls: type[Any]) -> tuple[str, ...]:
    """Candidate ``visit_*`` method names along ``node_cls.__mro__``."""
    names: list[str] = []
    aliases: list[str] = []
    for base in node_cls.__mro__:
        if base is object:
            continue
        # Disambiguate loopty.ir.term.Call from pymbolic/lanky Call, and
        # lanky.terms.Term from loopty.ir.term.Term.
        if base.__name__ == "Call" and _is_term_module(base.__module__):
            method = "visit_KernelCall"
        elif base.__name__ == "Term" and base.__module__ == "lanky.terms":
            method = "visit_LankyTerm"
        else:
            method = f"visit_{base.__name__}"
        if method not in names:
            names.append(method)
        alias = _DISPATCH_ALIASES.get((base.__module__, base.__name__))
        if alias is not None and alias not in aliases:
            aliases.append(alias)
    for alias in aliases:
        if alias not in names:
            names.append(alias)
    return tuple(names)


class _DispatchMixin:
    """MRO-cached ``visit_<ClassName>`` single-dispatch mixin."""

    _dispatch_cache: dict[type[Any], str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._dispatch_cache = {}

    def _resolve_method_name(self, node_cls: type[Any]) -> str:
        cache = type(self)._dispatch_cache
        name = cache.get(node_cls)
        if name is not None:
            return name
        for candidate in _dispatch_names(node_cls):
            if hasattr(self, candidate):
                cache[node_cls] = candidate
                return candidate
        cache[node_cls] = "generic_visit"
        return "generic_visit"

    def visit(self, node: Any) -> Any:
        """Dispatch ``node`` to ``visit_<ClassName>`` or :meth:`generic_visit`."""
        method_name = self._resolve_method_name(type(node))
        return getattr(self, method_name)(node)

    def __call__(self, node: Any) -> Any:
        return self.visit(node)


# {{{ Child iteration helper


def iter_expr_children(node: Any) -> tuple[Any, ...]:
    """Return the direct child subexpressions of an expression / IR node."""
    if _is_leaf_scalar(node) or isinstance(node, VAR_TYPES):
        return ()

    if isinstance(node, tuple | list):
        return tuple(node)

    if _is_term_node(node, "Access"):
        return tuple(node.indices)

    if _is_term_node(node, "Reduction"):
        if node.clause is not None:
            return (node.body, node.clause)
        return (node.body,)

    if isinstance(node, LankyTerm):
        return lanky_children(node)

    if isinstance(node, SUBSCRIPT_TYPES):
        idx = node.index
        if isinstance(idx, tuple):
            return (node.aggregate, *idx)
        return (node.aggregate, idx)

    if isinstance(node, prim.CallWithKwargs):
        return (
            node.function,
            *node.parameters,
            *node.kw_parameters.values(),
        )

    if isinstance(node, CALL_TYPES):
        return (node.function, *node.parameters)

    if isinstance(node, IF_TYPES):
        return (node.condition, node.then, node.else_)

    if isinstance(node, COMPARISON_TYPES):
        return (node.left, node.right)

    if isinstance(
        node,
        ADD_TYPES
        | PRODUCT_TYPES
        | prim.Min
        | prim.Max
        | LOGICAL_AND_TYPES
        | LOGICAL_OR_TYPES
        | BITWISE_AND_TYPES
        | BITWISE_OR_TYPES
        | BITWISE_XOR_TYPES
        | prim.Slice,
    ):
        return tuple(node.children)

    if isinstance(node, QUOTIENT_BASE_TYPES):
        return (node.numerator, node.denominator)

    if isinstance(node, POWER_TYPES):
        return (node.base, node.exponent)

    if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        return (node.shiftee, node.shift)

    if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
        return (node.child,)

    if isinstance(node, prim.CommonSubexpression):
        return (node.child,)

    if isinstance(node, prim.Lookup):
        return (node.aggregate,)

    if isinstance(node, prim.Substitution):
        return (node.child, *node.values)

    if isinstance(node, prim.Derivative):
        return (node.child,)

    if isinstance(node, EXPR_NODE_TYPES):
        # Handles lanky.terms.Abs, Elementary, Extremum, Sum, Forall, Exists,
        # TypedSum, Extreme, and any custom/Loopy ExpressionNode subclasses.
        cls = type(node)
        if cls.__name__ == "Abs" and hasattr(node, "operand"):
            return (node.operand,)
        if cls.__name__ == "Elementary" and hasattr(node, "argument"):
            return (node.argument,)
        if cls.__name__ == "Extremum" and hasattr(node, "arguments"):
            return tuple(node.arguments)
        if hasattr(node, "binders") and hasattr(node, "body"):
            guard = getattr(node, "guard", None)
            return (node.body, guard) if guard is not None else (node.body,)
        if dataclasses.is_dataclass(node):
            return tuple(getattr(node, f.name) for f in dataclasses.fields(node))
        return tuple(node.__getinitargs__())

    return ()


# }}}


# {{{ ExprVisitor


class ExprVisitor(_DispatchMixin):
    """Single-dispatch read-only visitor over Loopty, Lanky, and Pymbolic exprs."""

    def generic_visit(self, node: Any) -> Any:
        """Visit every direct child subexpression of ``node`` in order."""
        for child in iter_expr_children(node):
            self.visit(child)
        return None


# }}}


# {{{ ExprRewriter (with structural sharing)


class ExprRewriter(_DispatchMixin):
    """Single-dispatch expression rewriter with structural sharing.

    When every rewritten child is identical (``is``) to the original child,
    :meth:`generic_visit` returns the exact original ``node`` object without
    allocating a copy.
    """

    def _rewrite_tuple(self, items: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] | None = None
        for idx, item in enumerate(items):
            new_item = self.visit(item)
            if out is not None:
                out.append(new_item)
            elif new_item is not item:
                out = list(items[:idx])
                out.append(new_item)
        return items if out is None else tuple(out)

    def _rewrite_list(self, items: list[Any]) -> list[Any]:
        out: list[Any] | None = None
        for idx, item in enumerate(items):
            new_item = self.visit(item)
            if out is not None:
                out.append(new_item)
            elif new_item is not item:
                out = list(items[:idx])
                out.append(new_item)
        return items if out is None else out

    def generic_visit(self, node: Any) -> Any:  # noqa: C901 - central node dispatcher
        """Rewrite children of ``node``, sharing ``node`` unchanged if none changed."""
        if _is_leaf_scalar(node) or isinstance(node, VAR_TYPES):
            return node

        if isinstance(node, tuple):
            return self._rewrite_tuple(node)

        if isinstance(node, list):
            return self._rewrite_list(node)

        if _is_term_node(node, "Access"):
            new_indices = self._rewrite_tuple(node.indices)
            if new_indices is node.indices:
                return node
            return dataclasses.replace(node, indices=new_indices)

        if _is_term_node(node, "Reduction"):
            new_body = self.visit(node.body)
            new_clause = (
                self.visit(node.clause) if node.clause is not None else None
            )
            if new_body is node.body and new_clause is node.clause:
                return node
            return dataclasses.replace(node, body=new_body, clause=new_clause)

        if isinstance(node, LankyTerm):
            kids = lanky_children(node)
            if not kids:
                return node
            new_kids = self._rewrite_tuple(kids)
            if new_kids is kids:
                return node
            return lanky_rebuild(node, new_kids)

        if isinstance(node, SUBSCRIPT_TYPES):
            new_agg = self.visit(node.aggregate)
            idx = node.index
            new_idx = (
                self._rewrite_tuple(idx)
                if isinstance(idx, tuple)
                else self.visit(idx)
            )
            if new_agg is node.aggregate and new_idx is idx:
                return node
            return type(node)(new_agg, new_idx)

        if isinstance(node, prim.CallWithKwargs):
            new_fn = self.visit(node.function)
            new_params = self._rewrite_tuple(node.parameters)
            kw_changed = False
            new_kw: dict[str, Any] = {}
            for key, val in node.kw_parameters.items():
                new_val = self.visit(val)
                if new_val is not val:
                    kw_changed = True
                new_kw[key] = new_val
            if (
                new_fn is node.function
                and new_params is node.parameters
                and not kw_changed
            ):
                return node
            kw_container = type(node.kw_parameters)(new_kw)
            return type(node)(new_fn, new_params, kw_container)

        if isinstance(node, CALL_TYPES):
            new_fn = self.visit(node.function)
            new_params = self._rewrite_tuple(node.parameters)
            if new_fn is node.function and new_params is node.parameters:
                return node
            return type(node)(new_fn, new_params)

        if isinstance(node, IF_TYPES):
            new_cond = self.visit(node.condition)
            new_then = self.visit(node.then)
            new_else = self.visit(node.else_)
            if (
                new_cond is node.condition
                and new_then is node.then
                and new_else is node.else_
            ):
                return node
            return type(node)(new_cond, new_then, new_else)

        if isinstance(node, COMPARISON_TYPES):
            new_left = self.visit(node.left)
            new_right = self.visit(node.right)
            if new_left is node.left and new_right is node.right:
                return node
            return type(node)(new_left, node.operator, new_right)

        if isinstance(
            node,
            ADD_TYPES
            | PRODUCT_TYPES
            | prim.Min
            | prim.Max
            | LOGICAL_AND_TYPES
            | LOGICAL_OR_TYPES
            | BITWISE_AND_TYPES
            | BITWISE_OR_TYPES
            | BITWISE_XOR_TYPES
            | prim.Slice,
        ):
            new_children = self._rewrite_tuple(node.children)
            if new_children is node.children:
                return node
            return type(node)(new_children)

        if isinstance(node, QUOTIENT_BASE_TYPES):
            new_num = self.visit(node.numerator)
            new_den = self.visit(node.denominator)
            if new_num is node.numerator and new_den is node.denominator:
                return node
            return type(node)(new_num, new_den)

        if isinstance(node, POWER_TYPES):
            new_base = self.visit(node.base)
            new_exp = self.visit(node.exponent)
            if new_base is node.base and new_exp is node.exponent:
                return node
            return type(node)(new_base, new_exp)

        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            new_shiftee = self.visit(node.shiftee)
            new_shift = self.visit(node.shift)
            if new_shiftee is node.shiftee and new_shift is node.shift:
                return node
            return type(node)(new_shiftee, new_shift)

        if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
            new_child = self.visit(node.child)
            if new_child is node.child:
                return node
            return type(node)(new_child)

        if isinstance(node, prim.CommonSubexpression):
            new_child = self.visit(node.child)
            if new_child is node.child:
                return node
            return dataclasses.replace(node, child=new_child)

        if isinstance(node, prim.Lookup):
            new_agg = self.visit(node.aggregate)
            if new_agg is node.aggregate:
                return node
            return type(node)(new_agg, node.name)

        if isinstance(node, prim.Substitution):
            new_child = self.visit(node.child)
            new_values = self._rewrite_tuple(node.values)
            if new_child is node.child and new_values is node.values:
                return node
            return type(node)(new_child, node.variables, new_values)

        if isinstance(node, prim.Derivative):
            new_child = self.visit(node.child)
            if new_child is node.child:
                return node
            return type(node)(new_child, node.variables)

        if isinstance(node, EXPR_NODE_TYPES):
            return self._rewrite_generic_expr_node(node)

        return node

    def _rewrite_generic_expr_node(self, node: prim.ExpressionNode) -> Any:
        cls = type(node)
        if cls.__name__ == "Abs" and hasattr(node, "operand"):
            new_op = self.visit(node.operand)
            if new_op is node.operand:
                return node
            return dataclasses.replace(node, operand=new_op)
        if cls.__name__ == "Elementary" and hasattr(node, "argument"):
            new_arg = self.visit(node.argument)
            if new_arg is node.argument:
                return node
            return dataclasses.replace(node, argument=new_arg)
        if cls.__name__ == "Extremum" and hasattr(node, "arguments"):
            new_args = self._rewrite_tuple(node.arguments)
            if new_args is node.arguments:
                return node
            return dataclasses.replace(node, arguments=new_args)
        if hasattr(node, "binders") and hasattr(node, "body"):
            new_body = self.visit(node.body)
            old_guard = getattr(node, "guard", None)
            new_guard = self.visit(old_guard) if old_guard is not None else None
            if new_body is node.body and new_guard is old_guard:
                return node
            return dataclasses.replace(node, body=new_body, guard=new_guard)
        if dataclasses.is_dataclass(node):
            updates: dict[str, Any] = {}
            for fld in dataclasses.fields(node):
                old_val = getattr(node, fld.name)
                new_val = self.visit(old_val)
                if new_val is not old_val:
                    updates[fld.name] = new_val
            if not updates:
                return node
            return dataclasses.replace(node, **updates)
        old_args = tuple(node.__getinitargs__())
        new_args = self._rewrite_tuple(old_args)
        if new_args is old_args:
            return node
        return cls(*new_args)


# }}}


# {{{ ExprFolder


class ExprFolder(_DispatchMixin):
    """Bottom-up structural fold over expressions.

    Subclasses may override :meth:`leaf`, :meth:`combine`, or individual
    ``visit_<ClassName>`` methods. Alternatively, pass ``combine`` and/or
    ``leaf`` callables directly to the constructor for lightweight folds.
    """

    def __init__(
        self,
        *,
        combine: Callable[[Any, tuple[Any, ...]], Any] | None = None,
        leaf: Callable[[Any], Any] | None = None,
    ) -> None:
        self._combine_fn = combine
        self._leaf_fn = leaf

    def leaf(self, node: Any) -> Any:
        """Compute the fold value for a node with no child expressions."""
        if self._leaf_fn is not None:
            return self._leaf_fn(node)
        return node

    def combine(self, node: Any, child_results: tuple[Any, ...]) -> Any:
        """Combine folded ``child_results`` for interior node ``node``."""
        if self._combine_fn is not None:
            return self._combine_fn(node, child_results)
        return child_results

    def fold(self, node: Any) -> Any:
        """Fold ``node`` bottom-up."""
        return self.visit(node)

    def generic_visit(self, node: Any) -> Any:
        children = iter_expr_children(node)
        if not children:
            return self.leaf(node)
        folded = tuple(self.visit(child) for child in children)
        return self.combine(node, folded)


# }}}


# {{{ TermVisitor & TermRewriter


class TermVisitor(ExprVisitor):
    """Full-IR visitor covering ``Term``, ``Stmt``, ``Access``, ``Reduction``,
    ``Call`` (via ``visit_KernelCall``), ``Argument``, ``ScopedTemp``, and
    ``ArrType``.
    """

    def visit_Access(self, node: Any) -> Any:
        return self.generic_visit(node)

    def visit_Reduction(self, node: Any) -> Any:
        return self.generic_visit(node)

    def visit_ArrType(self, node: Any) -> Any:
        for axis in node.axes:
            self.visit(axis)
        return None

    def visit_ScopedTemp(self, node: Any) -> Any:
        self.visit(node.typ)
        return None

    def visit_Argument(self, node: Any) -> Any:
        for expr in node.prefix:
            self.visit(expr)
        if node.index is not None:
            self.visit(node.index)
        if node.value is not None:
            self.visit(node.value)
        return None

    def visit_KernelCall(self, node: Any) -> Any:
        for arg in node.arguments:
            self.visit(arg)
        if node.post is not None:
            self.visit(node.post)
        return None

    def visit_Stmt(self, node: Any) -> Any:
        self.visit(node.assignee)
        self.visit(node.expr)
        if node.guard is not None:
            self.visit(node.guard)
        for let_expr in node.lets:
            self.visit(let_expr)
        for cond, _dom in node.path:
            self.visit(cond)
        return None

    def visit_Term(self, node: Any) -> Any:
        for stmt in node.stmts:
            self.visit(stmt)
        for ev in node.evaluations:
            self.visit(ev)
        if node.post is not None:
            self.visit(node.post)
        for _name, expr in node.reflected:
            self.visit(expr)
        for call in node.calls:
            self.visit(call)
        for temp in node.scoped_temporaries:
            self.visit(temp)
        return None


class TermRewriter(ExprRewriter):
    """Full-IR rewriter extending :class:`ExprRewriter` to ``Term`` trees
    with end-to-end structural sharing.
    """

    def visit_Access(self, node: Any) -> Any:
        return self.generic_visit(node)

    def visit_Reduction(self, node: Any) -> Any:
        return self.generic_visit(node)

    def visit_ArrType(self, node: Any) -> Any:
        new_axes = self._rewrite_tuple(node.axes)
        if new_axes is node.axes:
            return node
        return dataclasses.replace(node, axes=new_axes)

    def visit_ScopedTemp(self, node: Any) -> Any:
        new_typ = self.visit(node.typ)
        if new_typ is node.typ:
            return node
        return dataclasses.replace(node, typ=new_typ)

    def visit_Argument(self, node: Any) -> Any:
        new_prefix = self._rewrite_tuple(node.prefix)
        new_index = self.visit(node.index) if node.index is not None else None
        new_value = self.visit(node.value) if node.value is not None else None
        if (
            new_prefix is node.prefix
            and new_index is node.index
            and new_value is node.value
        ):
            return node
        return dataclasses.replace(
            node, prefix=new_prefix, index=new_index, value=new_value
        )

    def visit_KernelCall(self, node: Any) -> Any:
        new_args = self._rewrite_tuple(node.arguments)
        new_post = self.visit(node.post) if node.post is not None else None
        if new_args is node.arguments and new_post is node.post:
            return node
        return dataclasses.replace(node, arguments=new_args, post=new_post)

    def visit_Stmt(self, node: Any) -> Any:
        new_assignee = self.visit(node.assignee)
        new_expr = self.visit(node.expr)
        new_guard = self.visit(node.guard) if node.guard is not None else None
        new_lets = self._rewrite_tuple(node.lets)
        path_changed = False
        new_path_list: list[tuple[Any, Any]] = []
        for cond, dom in node.path:
            new_cond = self.visit(cond)
            if new_cond is not cond:
                path_changed = True
            new_path_list.append((new_cond, dom))
        new_path = tuple(new_path_list) if path_changed else node.path
        if (
            new_assignee is node.assignee
            and new_expr is node.expr
            and new_guard is node.guard
            and new_lets is node.lets
            and new_path is node.path
        ):
            return node
        return dataclasses.replace(
            node,
            assignee=new_assignee,
            expr=new_expr,
            guard=new_guard,
            lets=new_lets,
            path=new_path,
        )

    def visit_Term(self, node: Any) -> Any:
        new_stmts = self._rewrite_tuple(node.stmts)
        new_evals = self._rewrite_tuple(node.evaluations)
        new_post = self.visit(node.post) if node.post is not None else None
        reflected_changed = False
        new_reflected_list: list[tuple[str, Any]] = []
        for name, expr in node.reflected:
            new_expr = self.visit(expr)
            if new_expr is not expr:
                reflected_changed = True
            new_reflected_list.append((name, new_expr))
        new_reflected = (
            tuple(new_reflected_list) if reflected_changed else node.reflected
        )
        new_calls = self._rewrite_tuple(node.calls)
        new_scoped = self._rewrite_tuple(node.scoped_temporaries)
        if (
            new_stmts is node.stmts
            and new_evals is node.evaluations
            and new_post is node.post
            and new_reflected is node.reflected
            and new_calls is node.calls
            and new_scoped is node.scoped_temporaries
        ):
            return node
        return dataclasses.replace(
            node,
            stmts=new_stmts,
            evaluations=new_evals,
            post=new_post,
            reflected=new_reflected,
            calls=new_calls,
            scoped_temporaries=new_scoped,
        )


# }}}


# {{{ Convenience helpers


def walk_expr(expr: Any) -> Iterator[Any]:
    """Yield every node in ``expr`` in pre-order (parents before children)."""
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        yield node
        children = iter_expr_children(node)
        if children:
            stack.extend(reversed(children))


class _VarCollector(ExprVisitor):
    def __init__(self, *, include_call_targets: bool = True) -> None:
        self.names: set[str] = set()
        self._include_call_targets = include_call_targets

    def visit_Var(self, node: LankyVar | prim.Variable) -> None:
        self.names.add(node.name)

    visit_Variable = visit_Var

    def visit_Access(self, node: Any) -> None:
        self.names.add(node.array)
        for idx in node.indices:
            self.visit(idx)

    def visit_Call(self, node: Any) -> None:
        if isinstance(node, CALL_TYPES):
            if self._include_call_targets:
                self.visit(node.function)
            for param in node.parameters:
                self.visit(param)
            return
        self.generic_visit(node)


def expr_vars(expr: Any, *, include_call_targets: bool = True) -> frozenset[str]:
    """Collect variable/array names referenced in ``expr``."""
    collector = _VarCollector(include_call_targets=include_call_targets)
    collector.visit(expr)
    return frozenset(collector.names)


class _Substituter(ExprRewriter):
    def __init__(self, mapping: Mapping[str, Any]) -> None:
        self._mapping = mapping

    def visit_Var(self, node: LankyVar | prim.Variable) -> Any:
        return self._mapping.get(node.name, node)

    visit_Variable = visit_Var


def substitute_expr(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """Substitute variable names in ``expr`` via ``mapping`` with sharing."""
    if not mapping:
        return expr
    return _Substituter(mapping).visit(expr)


# }}}
