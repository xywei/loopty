"""Core launch metadata, target wrappers, and expression-name helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import islpy as isl
from loopy.target import DummyHostASTBuilder

from loopty.backends.lower import (
    CheckedOpenCLTarget,
    InKernelOpenCLTarget,
    LaunchWithoutConditionals,
)
from loopty.ir.expr import EXPR_NODE_TYPES, VAR_TYPES
from loopty.ir.term import Reduction


# Loopy's no-conditionals host path visits just the first sibling. Traverse
# all siblings instead and refuse any conditional launch (the event may be
# unbound when the guard is false). Leave ordinary single launches alone.
class _Unconditional:
    can_implement_conditionals = True

    def emit_if(self, *args, **kwargs):
        raise ValueError("a conditional host launch needs an explicit event policy")


class _SourceHost(_Unconditional, DummyHostASTBuilder):
    pass


class _DeviceHost(_Unconditional, LaunchWithoutConditionals):
    pass


class _SourceTarget(CheckedOpenCLTarget):
    def get_host_ast_builder(self):
        return _SourceHost(self)


class _DeviceTarget(InKernelOpenCLTarget):
    def get_host_ast_builder(self):
        return _DeviceHost(self)


@dataclass(frozen=True)
class LaunchEvent:
    kind: str
    name: str
    memory: str | None = None


@dataclass(frozen=True)
class Launch:
    name: str
    events: tuple[LaunchEvent, ...]

    @property
    def instructions(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.events if e.kind == "instruction")

    @property
    def barriers(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.events if e.kind == "barrier")



def _names_in_expr(expr: Any, out: set[str]) -> None:
    """Collect every variable / array name occurring anywhere in ``expr``."""
    from lanky.terms import init_args

    if isinstance(expr, VAR_TYPES):
        out.add(expr.name)
        return
    if isinstance(expr, Reduction):
        for name in expr.domain.get_var_names(isl.dim_type.param):
            out.add(name)
        _names_in_expr(expr.body, out)
        return
    if isinstance(expr, EXPR_NODE_TYPES):
        for child in init_args(expr):
            _names_in_expr(child, out)
    elif isinstance(expr, tuple | list):
        for item in expr:
            _names_in_expr(item, out)


def _stmt_names(stmt: Any) -> set[str]:
    """Every parameter, array, size, and table name referenced by ``stmt``."""
    out: set[str] = {stmt.assignee.array}
    for idx in stmt.assignee.indices:
        _names_in_expr(idx, out)
    _names_in_expr(stmt.expr, out)
    _names_in_expr(stmt.guard, out)
    for name in stmt.domain.get_var_names(isl.dim_type.param):
        out.add(name)
    return out


def _stmt_inames(stmt: Any) -> set[str]:
    """Every loop and reduction binder name occurring in ``stmt``."""
    from loopty.ir.trace import _nodes

    out = set(stmt.inames)
    for node in (*_nodes(stmt.expr), *_nodes(stmt.guard)):
        if isinstance(node, Reduction):
            out.update(node.inames)
    return out

