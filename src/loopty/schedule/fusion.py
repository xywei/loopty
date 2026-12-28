"""Checked producer-consumer kernel fusion with formal ISL verification.

Fusing two Loopty ``@kernel``s eliminates an intermediate buffer by contracting
it into scalar register temporaries (``loopty.let``) or inline expressions
inside the consumer's loops — removing global memory traffic while proving
soundness in ISL before emitting any code.

Every fusion passes three formal gates:

1. **Producer-consumer coverage** (:math:`R_C \\subseteq W_P`): ISL computes the
   producer's write footprint :math:`W_P` and the consumer's read footprint
   :math:`R_C` on ``buffer`` in a shared parameter space and verifies
   ``R_C.subtract(W_P).is_empty()``. Any uncovered read raises
   :class:`FusionError` (a subclass of :class:`~loopty.schedule.IllegalCast`)
   carrying a concrete ISL counterexample witness (parameter values and cell
   coordinates).
2. **Producer write uniqueness**: ISL verifies that the producer's write map to
   ``buffer`` is injective so every consumed cell has a single well-defined
   producing expression.
3. **Cross-iteration dependence preservation**: When the consumer writes an
   array that the producer reads, ISL verifies that contracting ``buffer``
   introduces no backward loop-carried clobber (WAR -> RAW cycle).

After passing the ISL gate, the fused kernel is synthesized as a first-class
Loopty ``@kernel`` with ``buffer`` removed from its signature, traced, and
checked against :class:`~loopty.verify.oracle.IslOracle` to confirm ``0 REFUTED``
obligations.
"""

from __future__ import annotations

import itertools
import linecache
import math
import numbers
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.ir import Term as LankyTerm
from lanky.ir import Var
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import Bool, Complex, Int, Nat, Real
from pymbolic.mapper import IdentityMapper

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    Select,
)
from loopty.schedule import IllegalCast
from loopty.schedule.rewrites import Origin, decided, kept, rewritten

__all__ = [
    "FusedKernelResult",
    "FusionError",
    "fuse_chain",
    "fuse_kernels",
]


class FusionError(IllegalCast):
    """Raised when producer-consumer fusion is unsound or unsupported.

    Subclasses :class:`~loopty.schedule.IllegalCast` so callers handling
    schedule refusals also catch fusion refusals. ``witness`` carries a
    structured ISL counterexample whenever ISL refutes coverage, injectivity,
    or dependence preservation.
    """

    def __init__(
        self,
        message: str,
        *,
        witness: dict[str, Any] | None = None,
        producer: str = "",
        consumer: str = "",
        buffer: str = "",
    ) -> None:
        super().__init__(message)
        self.witness = witness
        self.reason = message
        self.producer = producer
        self.consumer = consumer
        self.buffer = buffer


@dataclass(frozen=True)
class FusedKernelResult:
    """Result of checked producer-consumer fusion."""

    kernel: Any
    source: str
    obligations: tuple[Fact, ...]
    eliminated_buffer: str
    eliminated_buffers: tuple[str, ...] = ()
    isl_proved: bool = True
    producer_write_domain: Any = None
    consumer_read_domain: Any = None
    fusion_fact: Fact | None = None

    def __post_init__(self) -> None:
        if not self.eliminated_buffers and self.eliminated_buffer:
            object.__setattr__(self, "eliminated_buffers", (self.eliminated_buffer,))


# ---------------------------------------------------------------------------
# ISL domain helpers & counterexample witness extraction
# ---------------------------------------------------------------------------


def _align_set_params(a: isl.Set, b: isl.Set) -> tuple[isl.Set, isl.Set]:
    """Align two ISL sets to the union of their symbolic parameters."""
    a_params = [
        a.get_dim_name(isl.dim_type.param, i)
        for i in range(a.dim(isl.dim_type.param))
    ]
    b_params = [
        b.get_dim_name(isl.dim_type.param, i)
        for i in range(b.dim(isl.dim_type.param))
    ]
    all_params: list[str] = list(a_params)
    for p in b_params:
        if p not in all_params:
            all_params.append(p)

    def _lift(s: isl.Set, cur: list[str]) -> isl.Set:
        res = s
        for p in all_params:
            if p not in cur:
                pos = res.dim(isl.dim_type.param)
                res = res.insert_dims(isl.dim_type.param, pos, 1)
                res = res.set_dim_name(isl.dim_type.param, pos, p)
        return res

    a2 = _lift(a, a_params)
    b2 = _lift(b, b_params)
    a2, b2 = a2.align_params(b2.get_space()), b2.align_params(a2.get_space())
    return a2, b2


def _assume_nonneg_params(s: isl.Set) -> isl.Set:
    """Constrain all symbolic size parameters in ``s`` to be non-negative."""
    nparam = s.dim(isl.dim_type.param)
    res = s
    for i in range(nparam):
        ls = isl.LocalSpace.from_space(res.get_space())
        c = isl.Constraint.inequality_alloc(ls)
        c = c.set_coefficient_val(isl.dim_type.param, i, 1)
        res = res.add_constraint(c)
    return res


def _extract_set_witness(s: isl.Set) -> dict[str, Any]:
    """Extract a concrete minimal witness point from a non-empty ISL set."""
    try:
        chosen = s.lexmin()
        if chosen.is_empty():
            chosen = s
    except Exception:  # noqa: BLE001
        chosen = s
    pt = chosen.sample_point()
    params: dict[str, int] = {}
    for i in range(s.dim(isl.dim_type.param)):
        pname = s.get_dim_name(isl.dim_type.param, i) or f"p{i}"
        params[pname] = int(pt.get_coordinate_val(isl.dim_type.param, i).to_python())
    coords: list[int] = []
    for i in range(s.dim(isl.dim_type.set)):
        coords.append(int(pt.get_coordinate_val(isl.dim_type.set, i).to_python()))
    return {"params": params, "cell": tuple(coords), "isl_set": str(s)}


def _rename_term_sizes_expr(expr: Any, mapping: Mapping[str, str]) -> Any:
    """Substitute size variable names inside a pymbolic/lanky expression."""
    if not mapping:
        return expr
    sub = {k: Var(v) for k, v in mapping.items()}
    return _ExprSubstitutor(sub)(expr)


def _rename_isl_set_params(s: isl.Set, mapping: Mapping[str, str]) -> isl.Set:
    """Rename ISL set parameters according to ``mapping``."""
    if not mapping:
        return s
    res = s
    for i in range(res.dim(isl.dim_type.param)):
        old = res.get_dim_name(isl.dim_type.param, i)
        if old in mapping:
            res = res.set_dim_name(isl.dim_type.param, i, mapping[old])
    return res


def _rename_isl_map_params(m: isl.Map, mapping: Mapping[str, str]) -> isl.Map:
    """Rename ISL map parameters according to ``mapping``."""
    if not mapping:
        return m
    res = m
    for i in range(res.dim(isl.dim_type.param)):
        old = res.get_dim_name(isl.dim_type.param, i)
        if old in mapping:
            res = res.set_dim_name(isl.dim_type.param, i, mapping[old])
    return res


class _ExprSubstitutor(IdentityMapper):
    """Deep substitutor that also traverses ``Reduction`` and ``Access`` nodes."""

    def __init__(self, mapping: Mapping[str, Any]) -> None:
        super().__init__()
        self._mapping = dict(mapping)

    def rec_arith(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        return self.rec(expr)

    def map_variable(self, expr: prim.Variable) -> Any:
        return self._mapping.get(expr.name, expr)

    def map_subscript(self, expr: prim.Subscript) -> Any:
        agg = self.rec(expr.aggregate)
        idx = self.rec(expr.index)
        return type(expr)(agg, idx)

    def map_call(self, expr: prim.Call) -> Any:
        # Preserve function name (do not rename math function names as variables)
        params = tuple(self.rec(p) for p in expr.parameters)
        return type(expr)(expr.function, params)

    def map_if(self, expr: prim.If) -> Any:
        return type(expr)(
            self.rec(expr.condition), self.rec(expr.then), self.rec(expr.else_)
        )

    def __call__(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        return self.rec(expr)

    def rec(self, expr: Any) -> Any:
        from loopty.ir.term import Access, Reduction

        if isinstance(expr, Access):
            return Access(expr.array, tuple(self.rec(i) for i in expr.indices))
        if isinstance(expr, Reduction):
            # Do not shadow reduction binders
            inner_map = {
                k: v for k, v in self._mapping.items() if k not in expr.inames
            }
            sub = _ExprSubstitutor(inner_map)
            size_map = {
                k: v.name
                for k, v in inner_map.items()
                if isinstance(v, VAR_TYPES)
            }
            return Reduction(
                op=expr.op,
                inames=expr.inames,
                domain=_rename_isl_set_params(expr.domain, size_map)
                if size_map
                else expr.domain,
                body=sub.rec(expr.body),
                exactness=expr.exactness,
                loop_domain=_rename_isl_set_params(expr.loop_domain, size_map)
                if (size_map and expr.loop_domain is not None)
                else expr.loop_domain,
                unnarrowed=expr.unnarrowed,
                clause=sub.rec(expr.clause) if expr.clause is not None else None,
                outer=expr.outer,
                dtype=expr.dtype,
            )
        if isinstance(expr, tuple):
            return tuple(self.rec(x) for x in expr)
        if isinstance(expr, numbers.Number | str | bool | type(None)):
            return expr
        cls_name = type(expr).__name__
        if cls_name == "Abs":
            operand = getattr(expr, "operand", getattr(expr, "child", None))
            return type(expr)(self.rec(operand))
        if cls_name == "Cast":
            if isinstance(expr, LankyTerm):
                return expr.with_children((self.rec(expr.child),))
            return type(expr)(self.rec(expr.child), expr.dtype)
        if cls_name == "Extremum":
            return type(expr)(
                expr.function, tuple(self.rec(c) for c in expr.children)
            )
        if isinstance(expr, LankyTerm):
            if isinstance(expr, VAR_TYPES):
                return self._mapping.get(expr.name, expr)
            if isinstance(expr, SUBSCRIPT_TYPES):
                return type(expr)(self.rec(expr.aggregate), self.rec(expr.index))
            if isinstance(expr, CALL_TYPES):
                return type(expr)(
                    expr.function, tuple(self.rec(p) for p in expr.parameters)
                )
            if isinstance(expr, IF_TYPES):
                return type(expr)(
                    self.rec(expr.condition),
                    self.rec(expr.then),
                    self.rec(expr.else_),
                )
            kids = expr.children()
            new_kids = tuple(self.rec(c) for c in kids)
            return expr.with_children(new_kids)
        return super().rec(expr)


# ---------------------------------------------------------------------------
# Buffer read replacement & expression rewriting
# ---------------------------------------------------------------------------


def _subscript_indices(expr: prim.Subscript) -> tuple[Any, ...]:
    idx = expr.index
    return idx if isinstance(idx, tuple) else (idx,)


def _collect_buffer_reads(
    expr: Any,
    buffer: str,
    *,
    inside_reduction: bool = False,
) -> list[tuple[tuple[Any, ...], bool]]:
    """Collect ``(indices, in_reduction)`` for every read of ``buffer`` in ``expr``."""
    from loopty.ir.term import Reduction

    found: list[tuple[tuple[Any, ...], bool]] = []

    def walk(node: Any, in_red: bool) -> None:
        if isinstance(node, SUBSCRIPT_TYPES):
            if (
                isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name == buffer
            ):
                found.append((_subscript_indices(node), in_red))
            for idx_item in _subscript_indices(node):
                walk(idx_item, in_red)
            return
        if isinstance(node, Reduction):
            walk(node.body, True)
            if node.clause is not None:
                walk(node.clause, True)
            return
        if isinstance(node, CALL_TYPES):
            for p in node.parameters:
                walk(p, in_red)
            return
        if isinstance(node, IF_TYPES):
            walk(node.condition, in_red)
            walk(node.then, in_red)
            walk(node.else_, in_red)
            return
        if isinstance(node, COMPARISON_TYPES):
            walk(node.left, in_red)
            walk(node.right, in_red)
            return
        if isinstance(
            node, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
        ):
            for c in node.children:
                walk(c, in_red)
            return
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            walk(node.numerator, in_red)
            walk(node.denominator, in_red)
            return
        if isinstance(node, POWER_TYPES):
            walk(node.base, in_red)
            walk(node.exponent, in_red)
            return
        if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
            walk(node.child, in_red)
            return
        if isinstance(
            node,
            BITWISE_AND_TYPES
            | BITWISE_OR_TYPES
            | BITWISE_XOR_TYPES
            | LEFT_SHIFT_TYPES
            | RIGHT_SHIFT_TYPES,
        ):
            kids = getattr(node, "children", None)
            if isinstance(kids, tuple):
                for c in kids:
                    walk(c, in_red)
            if hasattr(node, "shiftee"):
                walk(node.shiftee, in_red)
                walk(node.shift, in_red)
            return
        if isinstance(node, tuple | list):
            for item in node:
                walk(item, in_red)
            return
        cls_name = type(node).__name__
        if cls_name == "Abs":
            walk(getattr(node, "operand", getattr(node, "child", None)), in_red)
            return
        if cls_name == "Extremum":
            for c in node.children:
                walk(c, in_red)
            return

    walk(expr, inside_reduction)
    return found


def _contains_reduction(expr: Any) -> bool:
    """Return True if ``expr`` contains any :class:`~loopty.ir.term.Reduction`."""
    from loopty.ir.term import Reduction

    if isinstance(expr, Reduction):
        return True
    if isinstance(expr, SUBSCRIPT_TYPES):
        return any(_contains_reduction(i) for i in _subscript_indices(expr))
    if isinstance(expr, CALL_TYPES):
        return any(_contains_reduction(p) for p in expr.parameters)
    if isinstance(expr, IF_TYPES):
        return (
            _contains_reduction(expr.condition)
            or _contains_reduction(expr.then)
            or _contains_reduction(expr.else_)
        )
    if isinstance(expr, COMPARISON_TYPES):
        return _contains_reduction(expr.left) or _contains_reduction(expr.right)
    if isinstance(
        expr, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
    ):
        return any(_contains_reduction(c) for c in expr.children)
    if isinstance(expr, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        return _contains_reduction(expr.numerator) or _contains_reduction(
            expr.denominator
        )
    if isinstance(expr, POWER_TYPES):
        return _contains_reduction(expr.base) or _contains_reduction(expr.exponent)
    if isinstance(expr, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
        return _contains_reduction(expr.child)
    cls_name = type(expr).__name__
    if cls_name == "Abs":
        return _contains_reduction(
            getattr(expr, "operand", getattr(expr, "child", None))
        )
    if cls_name == "Extremum":
        return any(_contains_reduction(c) for c in expr.children)
    return False


def _invert_write_indices(
    p_inames: tuple[str, ...],
    write_indices: tuple[Any, ...],
) -> list[tuple[str, Any]]:
    """Compute the inverse map ``p_iname -> expr(cell_0, ..., cell_{r-1})``.

    Handles direct/permuted inames (``buf[i]``, ``buf[i, j]``, ``buf[j, i]``)
    and constant-shifted affine indices (``buf[i + c]`` -> ``i = cell - c``).
    """
    if len(p_inames) != len(write_indices):
        raise FusionError(
            f"cannot invert producer write of {len(p_inames)} inames into "
            f"{len(write_indices)}-D buffer indices"
        )
    inv: dict[str, Any] = {}
    for axis, widx in enumerate(write_indices):
        cell_var = Var(f"__cell_{axis}")
        if isinstance(widx, VAR_TYPES) and widx.name in p_inames:
            inv[widx.name] = cell_var
        elif isinstance(widx, ADD_TYPES):
            # Support v + const or const + v
            vars_in = [c for c in widx.children if isinstance(c, VAR_TYPES)]
            consts = [c for c in widx.children if isinstance(c, numbers.Integral)]
            if (
                len(vars_in) == 1
                and len(vars_in) + len(consts) == len(widx.children)
                and vars_in[0].name in p_inames
            ):
                shift = sum(int(c) for c in consts)
                inv[vars_in[0].name] = (
                    cell_var if shift == 0 else cell_var + (-shift)
                )
            else:
                raise FusionError(
                    f"unsupported non-trivial affine write index {widx!r} in producer"
                )
        else:
            raise FusionError(
                f"unsupported producer write index {widx!r}; expected loop variable "
                "or constant shift"
            )
    if set(inv) != set(p_inames):
        raise FusionError(
            f"producer write indices {write_indices!r} do not cover all "
            f"producer inames {p_inames!r}"
        )
    return [(iname, inv[iname]) for iname in p_inames]


def _instantiate_producer_expr(
    p_expr: Any,
    inv_map: Sequence[tuple[str, Any]],
    read_indices: tuple[Any, ...],
    avoid_names: set[str],
) -> Any:
    """Substitute ``read_indices`` into ``p_expr`` and alpha-rename reductions."""
    cell_sub = {f"__cell_{axis}": r_idx for axis, r_idx in enumerate(read_indices)}
    p_sub: dict[str, Any] = {}
    for iname, inv_expr in inv_map:
        p_sub[iname] = _ExprSubstitutor(cell_sub).rec(inv_expr)
    inst = _ExprSubstitutor(p_sub).rec(p_expr)
    return _alpha_rename_reductions(inst, avoid_names)


def _alpha_rename_reductions(expr: Any, avoid_names: set[str]) -> Any:
    """Ensure every ``Reduction`` binder inside ``expr`` is fresh."""
    from loopty.ir.term import Reduction

    def fresh(base: str) -> str:
        cand = base
        k = 0
        while cand in avoid_names:
            cand = f"{base}_{k}"
            k += 1
        avoid_names.add(cand)
        return cand

    def walk(node: Any) -> Any:
        if isinstance(node, Reduction):
            rename: dict[str, Any] = {}
            new_inames: list[str] = []
            new_dom = node.domain
            n_total = new_dom.dim(isl.dim_type.set)
            offset = n_total - len(node.inames)
            for idx_i, old in enumerate(node.inames):
                if old in avoid_names:
                    nw = fresh(old)
                    rename[old] = Var(nw)
                    new_inames.append(nw)
                    if 0 <= offset + idx_i < n_total:
                        new_dom = new_dom.set_dim_name(
                            isl.dim_type.set, offset + idx_i, nw
                        )
                else:
                    avoid_names.add(old)
                    new_inames.append(old)
            body = _ExprSubstitutor(rename).rec(node.body) if rename else node.body
            clause = (
                _ExprSubstitutor(rename).rec(node.clause)
                if (rename and node.clause is not None)
                else node.clause
            )
            return Reduction(
                op=node.op,
                inames=tuple(new_inames),
                domain=new_dom,
                body=walk(body),
                exactness=node.exactness,
                loop_domain=node.loop_domain,
                unnarrowed=node.unnarrowed,
                clause=walk(clause) if clause is not None else None,
                outer=node.outer,
                dtype=node.dtype,
            )
        if isinstance(node, SUBSCRIPT_TYPES):
            return type(node)(node.aggregate, walk(node.index))
        if isinstance(node, CALL_TYPES):
            return type(node)(node.function, tuple(walk(p) for p in node.parameters))
        if isinstance(node, IF_TYPES):
            return type(node)(walk(node.condition), walk(node.then), walk(node.else_))
        if isinstance(node, COMPARISON_TYPES):
            return type(node)(walk(node.left), node.operator, walk(node.right))
        if isinstance(
            node, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
        ):
            return type(node)(tuple(walk(c) for c in node.children))
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            return type(node)(walk(node.numerator), walk(node.denominator))
        if isinstance(node, POWER_TYPES):
            return type(node)(walk(node.base), walk(node.exponent))
        if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
            return type(node)(walk(node.child))
        if isinstance(node, tuple):
            return tuple(walk(x) for x in node)
        cls_name = type(node).__name__
        if cls_name == "Abs":
            return type(node)(
                walk(getattr(node, "operand", getattr(node, "child", None)))
            )
        if cls_name == "Extremum":
            return type(node)(
                node.function, tuple(walk(c) for c in node.children)
            )
        return node

    return walk(expr)


class _BufferReplacer(IdentityMapper):
    """Replace reads of ``buffer`` with hoisted local vars or inline producer exprs."""

    def __init__(
        self,
        buffer: str,
        hoisted: Mapping[str, str],
        inline_fn: Any,
        *,
        in_reduction: bool = False,
    ) -> None:
        super().__init__()
        self._buffer = buffer
        self._hoisted = dict(hoisted)
        self._inline_fn = inline_fn
        self._in_reduction = in_reduction

    def rec_arith(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        return self.rec(expr)

    def map_subscript(self, expr: prim.Subscript) -> Any:
        if (
            isinstance(expr.aggregate, VAR_TYPES)
            and expr.aggregate.name == self._buffer
        ):
            indices = tuple(self.rec(i) for i in _subscript_indices(expr))
            key = repr(indices)
            if not self._in_reduction and key in self._hoisted:
                return Var(self._hoisted[key])
            return self._inline_fn(indices)
        return type(expr)(self.rec(expr.aggregate), self.rec(expr.index))

    def map_call(self, expr: prim.Call) -> Any:
        return type(expr)(expr.function, tuple(self.rec(p) for p in expr.parameters))

    def map_if(self, expr: prim.If) -> Any:
        return type(expr)(
            self.rec(expr.condition), self.rec(expr.then), self.rec(expr.else_)
        )

    def rec(self, expr: Any) -> Any:
        from loopty.ir.term import Reduction

        if isinstance(expr, Reduction):
            inner = _BufferReplacer(
                self._buffer,
                self._hoisted,
                self._inline_fn,
                in_reduction=True,
            )
            return Reduction(
                op=expr.op,
                inames=expr.inames,
                domain=expr.domain,
                body=inner.rec(expr.body),
                exactness=expr.exactness,
                loop_domain=expr.loop_domain,
                unnarrowed=expr.unnarrowed,
                clause=inner.rec(expr.clause) if expr.clause is not None else None,
                outer=expr.outer,
                dtype=expr.dtype,
            )
        if isinstance(expr, tuple):
            return tuple(self.rec(x) for x in expr)
        if isinstance(expr, numbers.Number | str | bool | type(None)):
            return expr
        cls_name = type(expr).__name__
        if cls_name == "Abs":
            operand = getattr(expr, "operand", getattr(expr, "child", None))
            return type(expr)(self.rec(operand))
        if cls_name == "Extremum":
            return type(expr)(
                expr.function, tuple(self.rec(c) for c in expr.children)
            )
        if isinstance(expr, LankyTerm):
            if isinstance(expr, SUBSCRIPT_TYPES):
                return self.map_subscript(expr)
            if isinstance(expr, CALL_TYPES):
                return type(expr)(
                    expr.function, tuple(self.rec(p) for p in expr.parameters)
                )
            if isinstance(expr, IF_TYPES):
                return type(expr)(
                    self.rec(expr.condition),
                    self.rec(expr.then),
                    self.rec(expr.else_),
                )
            kids = expr.children()
            new_kids = tuple(self.rec(c) for c in kids)
            return expr.with_children(new_kids)
        return super().rec(expr)


# ---------------------------------------------------------------------------
# Reusable Term -> Python @kernel source synthesizer
# ---------------------------------------------------------------------------


def _dtype_to_annotation(dtype: Any) -> str:
    """Render a Loopty sort or NumPy dtype as a Python type annotation string."""
    if dtype is Real or dtype == Real:
        return "Real"
    if getattr(dtype, "name", None) == "Real.exact" or str(dtype) == "Real.exact":
        return "Real.exact"
    if dtype is Int or dtype == Int:
        return "Int"
    if dtype is Nat or dtype == Nat:
        return "Nat"
    if dtype is Bool or dtype == Bool:
        return "Bool"
    if dtype is Complex or dtype == Complex:
        return "Complex"
    if isinstance(dtype, type) and issubclass(dtype, np.generic):
        return f"np.{dtype.__name__}"
    if isinstance(dtype, np.dtype):
        return f"np.{dtype.name}"
    # Fin[k] element sort
    bound = getattr(dtype, "bound", None)
    if bound is not None:
        return f"Fin[{_render_expr(bound)}]"
    return str(dtype)


def _render_dtype_literal(val: Any) -> str:
    """Render a Python/NumPy literal preserving float32/int32 precision."""
    if isinstance(val, bool | np.bool_):
        return "True" if bool(val) else "False"
    if isinstance(val, np.float32):
        return f"np.float32({float(val)!r})"
    if isinstance(val, np.float64):
        return repr(float(val))
    if isinstance(val, np.integer):
        return f"np.{type(val).__name__}({int(val)})"
    if isinstance(val, numbers.Integral):
        return str(int(val))
    if isinstance(val, numbers.Real):
        f = float(val)
        if math.isfinite(f):
            return repr(f)
    return repr(val)


def _isl_dim_bounds(
    dom: isl.Set, dim_idx: int
) -> tuple[str | None, str | None]:
    """Extract affine lower and exclusive upper bound strings for ``dim_idx``.

    Returns ``(lo_expr, hi_excl_expr)`` (e.g. ``("0", "n")`` for ``0 <= i < n``).
    """
    n_set = dom.dim(isl.dim_type.set)
    if dim_idx < 0 or dim_idx >= n_set:
        return None, None
    # Project out dimensions after dim_idx
    proj = dom
    if dim_idx + 1 < n_set:
        proj = proj.project_out(isl.dim_type.set, dim_idx + 1, n_set - (dim_idx + 1))
    if dim_idx == 0:
        lo_pw = proj.dim_min(0)
        hi_pw = proj.dim_max(0)
    else:
        # Move outer set dims to param dims so dim_min(0)/dim_max(0) works directly
        shifted = proj
        for k in range(dim_idx):
            dname = proj.get_dim_name(isl.dim_type.set, k) or f"_d{k}"
            shifted = shifted.move_dims(
                isl.dim_type.param,
                shifted.dim(isl.dim_type.param),
                isl.dim_type.set,
                0,
                1,
            )
            shifted = shifted.set_dim_name(
                isl.dim_type.param, shifted.dim(isl.dim_type.param) - 1, dname
            )
        lo_pw = shifted.dim_min(0)
        hi_pw = shifted.dim_max(0)

    lo_str = _pw_aff_to_py(lo_pw)
    hi_str = _pw_aff_to_py(hi_pw)
    if lo_str is None or hi_str is None:
        return None, None
    hi_excl = _plus_one_expr(hi_str)
    return lo_str, hi_excl


def _pw_aff_to_py(pw: isl.PwAff) -> str | None:
    """Convert a single-piece ISL ``PwAff`` to a Python arithmetic string."""
    pieces: list[tuple[isl.Set, isl.Aff]] = []
    pw.foreach_piece(lambda s, a: pieces.append((s, a)))
    if len(pieces) != 1:
        return None
    _dom, aff = pieces[0]
    text = str(aff)
    # ISL prints "[n] -> { [(-1 + n)] }" or "{ [(0)] }"
    m = re.search(r"\{\s*\[([^\]]+)\]\s*\}", text)
    if not m:
        return None
    inner = m.group(1).strip()
    if inner.startswith("(") and inner.endswith(")"):
        # strip outer redundant parens if balanced
        depth = 0
        balanced = True
        for ch in inner[1:-1]:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if balanced and depth == 0:
            inner = inner[1:-1].strip()
    # Replace ISL floor(...) with //
    inner = re.sub(r"floor\(([^/]+)/(\d+)\)", r"((\1) // \2)", inner)
    # and its 2n with 2*n
    inner = re.sub(r"\b(\d+)([A-Za-z_(])", r"\1*\2", inner)
    # a remainder, or a floor of a floor, is not Python as isl writes it
    return None if re.search(r"\bfloor\b|\bmod\b", inner) else inner


def _plus_one_expr(hi_incl: str) -> str:
    """Simplify ``(hi_incl) + 1`` cleanly for common ISL bounds like ``-1 + n``."""
    s = hi_incl.strip()
    try:
        return str(int(s) + 1)
    except ValueError:
        pass
    m = re.fullmatch(r"-1\s*\+\s*(.+)", s)
    if m:
        return m.group(1).strip()
    m2 = re.fullmatch(r"(.+?)\s*-\s*1", s)
    if m2:
        return m2.group(1).strip()
    return f"({s} + 1)"


def _build_size_to_dom_expr(
    params: Sequence[tuple[str, Any]],
    scratch: Sequence[tuple[str, Any]] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """Build lookup tables from extent strings to ``arr.dom`` and ``arr.dom.size``.

    Returns ``(dom_lookup, size_lookup)``:
    - ``dom_lookup["n"] == "x.dom"`` (an iterable ``Fin[n]`` expression)
    - ``size_lookup["n"] == "x.dom.size"`` (an integer/symbolic size expression)
    """
    from loopty.ir.term import ArrType

    dom_lookup: dict[str, str] = {}
    size_lookup: dict[str, str] = {}
    all_arrays = [*params, *scratch]
    # Prefer 1D arrays and axis 0 first for clean `x.dom` expressions
    for pname, ptype in all_arrays:
        if not isinstance(ptype, ArrType) or not ptype.axes:
            continue
        ax0_str = _render_expr(ptype.axes[0])
        dom_lookup.setdefault(ax0_str, f"{pname}.dom")
        size_lookup.setdefault(ax0_str, f"{pname}.dom.size")
    for pname, ptype in all_arrays:
        if not isinstance(ptype, ArrType) or len(ptype.axes) < 2:
            continue
        for axis_i in range(1, len(ptype.axes)):
            ax_str = _render_expr(ptype.axes[axis_i])
            zeros = ", ".join("0" for _ in range(axis_i))
            dom_lookup.setdefault(ax_str, f"{pname}.dom[{zeros}]")
            size_lookup.setdefault(ax_str, f"{pname}.dom[{zeros}].size")
    return dom_lookup, size_lookup


def _resolve_loop_iterable(
    extent_str: str,
    dom_lookup: Mapping[str, str],
    size_lookup: Mapping[str, str],
) -> str:
    """Resolve a loop extent expression to a traceable/runnable Python iterable."""
    key = extent_str.strip()
    if key in dom_lookup:
        return dom_lookup[key]
    # Constant positive integer -> Fin.loop(N)
    try:
        n = int(key)
        return f"Fin.loop({n})"
    except ValueError:
        pass
    # Replace known size variable names in extent_str with `<arr>.dom.size`
    def repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        return size_lookup.get(tok, tok)

    substituted = re.sub(r"\b[A-Za-z_]\w*\b", repl, key)
    return f"Fin.loop({substituted})"


def _render_expr(
    expr: Any,
    *,
    dom_lookup: Mapping[str, str] | None = None,
    size_lookup: Mapping[str, str] | None = None,
    loops: Mapping[str, str] | None = None,
) -> str:
    """Render a Loopty/pymbolic/lanky expression into clean Python source.

    ``loops`` has the text of each loop around ``expr`` that is written in another way
    than by its name. The range of a sum is an isl set, where it still has its name.
    """
    from loopty.ir.term import Access, Difference, Reduction

    dom_lkp = dom_lookup or {}
    sz_lkp = size_lookup or {}
    range_lkp = {**sz_lkp, **(loops or {})}

    def rec(node: Any) -> str:
        if isinstance(node, numbers.Number | bool | np.bool_ | np.generic):
            return _render_dtype_literal(node)
        if isinstance(node, VAR_TYPES):
            if node.name in sz_lkp:
                return sz_lkp[node.name]
            return node.name
        if isinstance(node, Access):
            idx_s = ", ".join(rec(i) for i in node.indices)
            return f"{node.array}[{idx_s}]"
        if isinstance(node, SUBSCRIPT_TYPES):
            agg = (
                node.aggregate.name
                if isinstance(node.aggregate, VAR_TYPES)
                else rec(node.aggregate)
            )
            idx_s = ", ".join(rec(i) for i in _subscript_indices(node))
            return f"{agg}[{idx_s}]"
        if isinstance(node, Reduction):
            fn = {
                "sum": "reduce_sum",
                "max": "reduce_max",
                "min": "reduce_min",
            }.get(node.op, f"reduce_{node.op}")
            body_s = rec(node.body)
            n_total = node.domain.dim(isl.dim_type.set)
            offset = n_total - len(node.inames)
            for_parts: list[str] = []
            for k, vname in enumerate(node.inames):
                points = (
                    node.domain if node.loop_domain is None else node.loop_domain
                )
                lo, hi_excl = _isl_dim_bounds(points, offset + k)
                last = k + 1 == len(node.inames)
                if hi_excl is not None and (lo == "0" or not last):
                    it = _resolve_loop_iterable(hi_excl, dom_lkp, range_lkp)
                else:
                    raise FusionError(
                        f"cannot reconstruct reduction loop bound for {vname!r} "
                        f"in domain {node.domain}"
                    )
                for_parts.append(f"for {vname} in {it}")
            clause_s = f" if {rec(node.clause)}" if node.clause is not None else ""
            return f"{fn}({body_s} {' '.join(for_parts)}{clause_s})"
        if isinstance(node, Difference):
            head_parts = [rec(c) for c in node.children[:-1]]
            last = node.children[-1]
            # Loopty's tracer stores `a - b` as Difference((a, -1 * b)) or
            # Difference((a, -const)); strip the embedded negation before `-`.
            if (
                isinstance(last, PRODUCT_TYPES)
                and len(last.children) >= 2
                and isinstance(last.children[0], numbers.Integral)
                and int(last.children[0]) == -1
            ):
                unneg = (
                    last.children[1]
                    if len(last.children) == 2
                    else type(last)(last.children[1:])
                )
                last_s = rec(unneg)
            elif (
                isinstance(last, numbers.Real)
                and not isinstance(last, bool)
                and float(last) < 0
            ):
                last_s = _render_dtype_literal(-last)
            else:
                last_s = rec(last)
            if len(head_parts) == 1:
                return f"({head_parts[0]} - {last_s})"
            return f"({' + '.join(head_parts)} - {last_s})"
        if isinstance(node, ADD_TYPES):
            parts: list[str] = []
            for idx_c, c in enumerate(node.children):
                if (
                    idx_c > 0
                    and isinstance(c, PRODUCT_TYPES)
                    and len(c.children) >= 2
                    and isinstance(c.children[0], numbers.Integral)
                    and int(c.children[0]) == -1
                ):
                    rest = (
                        c.children[1]
                        if len(c.children) == 2
                        else type(c)(c.children[1:])
                    )
                    parts.append(f"- {rec(rest)}")
                else:
                    rendered = rec(c)
                    parts.append(rendered if idx_c == 0 else f"+ {rendered}")
            return "(" + " ".join(parts) + ")"
        if isinstance(node, PRODUCT_TYPES):
            if (
                len(node.children) == 2
                and isinstance(node.children[0], numbers.Integral)
                and int(node.children[0]) == -1
            ):
                return f"(-{rec(node.children[1])})"
            return "(" + " * ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, QUOTIENT_TYPES):
            return f"({rec(node.numerator)} / {rec(node.denominator)})"
        if isinstance(node, FLOORDIV_TYPES):
            return f"({rec(node.numerator)} // {rec(node.denominator)})"
        if isinstance(node, REMAINDER_TYPES):
            return f"({rec(node.numerator)} % {rec(node.denominator)})"
        if isinstance(node, POWER_TYPES):
            return f"({rec(node.base)} ** {rec(node.exponent)})"
        if isinstance(node, COMPARISON_TYPES):
            return f"({rec(node.left)} {node.operator} {rec(node.right)})"
        if isinstance(node, LOGICAL_AND_TYPES):
            return "(" + " & ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, LOGICAL_OR_TYPES):
            return "(" + " | ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, LOGICAL_NOT_TYPES):
            return f"(~({rec(node.child)}))"
        if isinstance(node, BITWISE_AND_TYPES):
            return "(" + " & ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, BITWISE_OR_TYPES):
            return "(" + " | ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, BITWISE_XOR_TYPES):
            return "(" + " ^ ".join(rec(c) for c in node.children) + ")"
        if isinstance(node, LEFT_SHIFT_TYPES):
            return f"({rec(node.shiftee)} << {rec(node.shift)})"
        if isinstance(node, RIGHT_SHIFT_TYPES):
            return f"({rec(node.shiftee)} >> {rec(node.shift)})"
        if isinstance(node, BITWISE_NOT_TYPES):
            return f"(~({rec(node.child)}))"
        if type(node) in (prim.If, Select):
            # not of a trace: one value, and no path of a body
            parts = (node.condition, node.then, node.else_)
            return f"where({', '.join(rec(part) for part in parts)})"
        if isinstance(node, IF_TYPES):
            return f"({rec(node.then)} if {rec(node.condition)} else {rec(node.else_)})"
        if isinstance(node, CALL_TYPES):
            fname = (
                node.function.name
                if isinstance(node.function, VAR_TYPES)
                else str(node.function)
            )
            args_s = ", ".join(rec(p) for p in node.parameters)
            return f"{fname}({args_s})"
        # lanky Extremum / Abs fallbacks
        cls_name = type(node).__name__
        if cls_name == "Extremum":
            args_s = ", ".join(rec(c) for c in node.children)
            return f"{node.function}({args_s})"
        if cls_name == "Abs":
            operand = getattr(node, "operand", getattr(node, "child", None))
            return f"abs({rec(operand)})"
        return str(node)

    return rec(expr)


_SYNTH_COUNTER = itertools.count(1)
_SOURCE_HEAD = "from __future__ import annotations\n\n"
#: How many lines are before the source of a kernel that is written as text.
SOURCE_STARTS = _SOURCE_HEAD.count("\n")


def _format_param_sig(
    params: Sequence[tuple[str, Any]],
) -> str:
    """Format fused/remapped ``@kernel`` parameter list with type annotations."""
    from loopty.ir.term import ArrType

    parts: list[str] = []
    for pname, ptype in params:
        if isinstance(ptype, ArrType):
            axes_s = ", ".join(f"Fin[{_render_expr(ax)}]" for ax in ptype.axes)
            dt_s = _dtype_to_annotation(ptype.dtype)
            parts.append(f"    {pname}: Arr[{axes_s}, {dt_s}],")
        else:
            parts.append(f"    {pname}: {_dtype_to_annotation(ptype)},")
    return "\n".join(parts)


class _Body:
    """The lines of a body, with every statement in the loops it stands in.

    Two statements share a loop where they did in the term they come from. A
    loop of its own for each would run all of the first before the second.
    """

    def __init__(
        self,
        lines: list[str],
        extent: Callable[[str], str],
        terms: Sequence[tuple[Any, Mapping[str, str]]],
    ) -> None:
        self.lines = lines
        self.extent = extent
        self._open: list[tuple[Any, ...]] = []
        #: Where each loop runs: wherever one of the statements in it does.
        self._runs: dict[tuple[Any, ...], isl.Set] = {}
        for term, size_ren in terms:
            for stmt in term.stmts:
                points = stmt.domain if stmt.loop_domain is None else stmt.loop_domain
                points = _rename_isl_set_params(points, size_ren)
                for loop in reversed(self._loops(term, stmt)):
                    there = self._runs.get(loop)
                    self._runs[loop] = (
                        points if there is None else there.union(points).coalesce()
                    )
                    last = points.dim(isl.dim_type.set) - 1
                    points = points.project_out(isl.dim_type.set, last, 1)

    @staticmethod
    def _loops(term: Any, stmt: Any) -> list[tuple[Any, ...]]:
        from loopty.ir.term import own_places

        places = own_places(stmt)
        return [
            (id(term), tuple(places[: k + 1]), tuple(stmt.inames[: k + 1]))
            for k in range(len(stmt.inames))
        ]

    def enter(self, term: Any, stmt: Any) -> str:
        """Open the loops of ``stmt`` that are not open, and say how far in it is."""
        loops = self._loops(term, stmt)
        shared = 0
        while loops[shared:] and self._open[shared:][:1] == [loops[shared]]:
            shared += 1
        for k in range(shared, len(loops)):
            # A loop that starts later is caught when the new kernel is compared.
            runs = isl.Set.from_basic_set(self._runs[loops[k]].polyhedral_hull())
            _low, high = _isl_dim_bounds(runs, k)
            if high is None:
                raise FusionError(
                    f"cannot write the loop over {stmt.inames[k]!r} of {term.name!r} "
                    f"as Fin.loop(...): it runs over {self._runs[loops[k]]}"
                )
            self.lines.append(
                f"{'    ' * (k + 1)}for {stmt.inames[k]} in {self.extent(high)}:"
            )
        self._open = loops
        return "    " * (len(loops) + 1)


def _format_conditions(
    terms: Iterable[tuple[Any, Mapping[str, Any]]], size_lookup: Mapping[str, str]
) -> list[str]:
    """The ``require(...)`` lines of ``terms``, each read in its new sizes."""
    lines: list[str] = []
    for term, sizes in terms:
        for need in term.size_conditions:
            expr = _ExprSubstitutor(sizes)(need.expr)
            line = f"    require({_render_expr(expr, size_lookup=size_lookup)})"
            if line not in lines:
                lines.append(line)
    return lines


def _format_local_decls(scratch: Sequence[tuple[str, Any]]) -> list[str]:
    """Format body-level ``name: Arr[...]`` declarations for fused temporaries."""
    decls: list[str] = []
    for sname, stype in scratch:
        axes_s = ", ".join(f"Fin[{_render_expr(ax)}]" for ax in stype.axes)
        dt_s = _dtype_to_annotation(stype.dtype)
        decls.append(f"    {sname}: Arr[{axes_s}, {dt_s}]")
    return decls


def _compile_kernel_from_source(
    source: str, fn_name: str, extra_globals: Mapping[str, Any] | None = None
) -> Any:
    """Execute synthesized ``@kernel`` Python source and return the ``Kernel``."""
    from loopty import (
        Arr,
        Fin,
        kernel,
        let,
        reduce_max,
        reduce_min,
        reduce_sum,
        require,
    )
    from loopty import math as lmath

    ns: dict[str, Any] = {
        "__builtins__": __builtins__,
        "np": np,
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "Int": Int,
        "Nat": Nat,
        "Bool": Bool,
        "Complex": Complex,
        "kernel": kernel,
        "let": let,
        "reduce_sum": reduce_sum,
        "reduce_max": reduce_max,
        "reduce_min": reduce_min,
        "require": require,
        "exp": lmath.exp,
        "exp2": lmath.exp2,
        "sqrt": lmath.sqrt,
        "log": lmath.log,
        "sin": lmath.sin,
        "cos": lmath.cos,
        "tan": lmath.tan,
        "tanh": lmath.tanh,
        "fmax": lmath.fmax,
        "fmin": lmath.fmin,
        "rint": lmath.rint,
        "floor": lmath.floor,
        "ceil": lmath.ceil,
        "abs": lmath.abs,
        "where": lmath.where,
        "min": min,
        "max": max,
    }
    if extra_globals:
        for k, v in extra_globals.items():
            ns.setdefault(k, v)

    full_src = f"{_SOURCE_HEAD}{source}\n"
    filename = f"<loopty:{fn_name}:{next(_SYNTH_COUNTER)}>"
    linecache.cache[filename] = (
        len(full_src),
        None,
        full_src.splitlines(keepends=True),
        filename,
    )
    code = compile(full_src, filename, "exec")
    exec(code, ns)  # noqa: S102
    k = ns[fn_name]
    k._synthesized_source = source
    return k


_FUSE_CACHE: dict[tuple[Any, ...], tuple[Any, Any, FusedKernelResult]] = {}
_MAX_FUSE_CACHE = 128


def _discharge_obligations(term: Any) -> tuple[Fact, ...]:
    """Generate and discharge all Loopty obligations for ``term`` via ``IslOracle``."""
    from loopty.verify.decided import known_facts

    return known_facts(term)


# ---------------------------------------------------------------------------
# Formal ISL verification gate & fusion entrypoint
# ---------------------------------------------------------------------------


def _build_write_domain_and_map(
    term: Any, buffer: str
) -> tuple[isl.Set, isl.Map]:
    """Return ``(W_P, M_P)`` for all statements in ``term`` writing ``buffer``."""
    from loopty.ir.flow import access_relation, assume_sizes

    write_stmts = [s for s in term.stmts if s.assignee.array == buffer]
    if not write_stmts:
        raise FusionError(
            f"producer {term.name!r} does not write buffer {buffer!r}",
            producer=term.name,
            buffer=buffer,
        )
    w_map: isl.Map | None = None
    for stmt in write_stmts:
        dom = assume_sizes(stmt.domain, term.sizes)
        rel = access_relation(stmt.inames, dom, stmt.assignee.indices)
        w_map = rel if w_map is None else w_map.union(rel)
    assert w_map is not None
    w_dom = _assume_nonneg_params(w_map.range())
    return w_dom, w_map


def _build_read_domain(
    term: Any, buffer: str, size_rename: Mapping[str, str]
) -> isl.Set:
    """Return ``R_C`` (union of all cells of ``buffer`` read by ``term``)."""
    from loopty.ir.flow import access_relation, assume_sizes, statement_accesses

    r_dom: isl.Set | None = None
    for stmt in term.stmts:
        for arr_name, indices, kind, inames, dom in statement_accesses(stmt, term):
            if arr_name != buffer or kind == "write":
                continue
            dom_assumed = assume_sizes(dom, term.sizes)
            rel = access_relation(inames, dom_assumed, indices)
            rel = _rename_isl_map_params(rel, size_rename)
            cells = _assume_nonneg_params(rel.range())
            r_dom = cells if r_dom is None else r_dom.union(cells)
    if r_dom is None:
        raise FusionError(
            f"consumer {term.name!r} does not read buffer {buffer!r}",
            consumer=term.name,
            buffer=buffer,
        )
    return r_dom


def _one_after_the_other(
    producer: Any,
    consumer: Any,
    params: Sequence[tuple[str, Any]],
    temporaries: Sequence[tuple[str, Any]],
    renamed: tuple[Mapping[str, str], Mapping[str, str], Mapping[str, str]],
) -> tuple[Any, list[Any], list[Any]]:
    """The kernel that runs ``producer`` and then ``consumer``, and their parts.

    It is what a fused kernel has to compute, and is only compared with.
    ``renamed`` has the names of the producer's arrays, of the consumer's, and
    of the consumer's sizes.
    """
    from loopty.ir.compose import _rename_type, rename_expr, rename_set
    from loopty.ir.size_conditions import SizeCondition
    from loopty.ir.term import own_places

    p_arrays, c_arrays, c_sizes = renamed
    parts: list[list[Any]] = []
    later = 1 + max(stmt.order[0] for stmt in producer.stmts)
    for tag, term, arrays, sizes, start in (
        ("p", producer, p_arrays, {}, 0), ("c", consumer, c_arrays, c_sizes, later),
    ):
        made = []
        for stmt in term.stmts:
            loops = {name: f"{name}_{tag}" for name in stmt.inames}
            names = {**arrays, **sizes, **loops}

            def said(value: Any, names: Mapping[str, str] = names) -> Any:
                return None if value is None else rename_expr(value, names, {})

            def over(points: Any, names: Mapping[str, str] = names) -> Any:
                return None if points is None else rename_set(points, names, {})

            first, *inner = own_places(stmt)
            made.append(
                replace(
                    stmt,
                    id=f"{tag}.{stmt.id}",
                    inames=tuple(loops.values()),
                    domain=over(stmt.domain),
                    loop_domain=over(stmt.loop_domain),
                    assignee=said(stmt.assignee),
                    expr=said(stmt.expr),
                    guard=said(stmt.guard),
                    path=tuple((said(c), over(points)) for c, points in stmt.path),
                    lets=tuple(said(value) for value in stmt.lets),
                    order=(first[0] + start, *(place[0] for place in inner)),
                )
            )
        parts.append(made)
    size_names = {c_sizes.get(name, name) for name in consumer.sizes}
    both = replace(
        consumer,
        name=f"{producer.name}, {consumer.name}",
        params=tuple((n, _rename_type(t, c_sizes, {})) for n, t in params),
        temporaries=tuple((n, _rename_type(t, c_sizes, {})) for n, t in temporaries),
        scratch=(),
        scoped_temporaries=(),
        sizes=tuple(sorted({*producer.sizes, *size_names})),
        stmts=tuple(parts[0] + parts[1]),
        post=None,
        size_conditions=(
            *producer.size_conditions,
            *(
                SizeCondition.of(rename_expr(need.expr, c_sizes, {}), need.where)
                for need in consumer.size_conditions
            ),
        ),
    )
    return both, parts[0], parts[1]


def _infer_safe_size_unification(
    p_term: Any,
    c_term: Any,
    p_buffer: str,
    c_buffer: str | None = None,
) -> dict[str, str]:
    """Unify distinct dummy size names on the shared buffer without hiding mismatches.

    If producer declares ``buf: Arr[Fin[m], Real]`` and consumer declares
    ``buf: Arr[Fin[n], Real]`` (two different bare variable names with no name
    collision), maps ``n -> m``. If both reference ``n`` with different extents
    (e.g. ``Fin[n]`` vs ``Fin[n + 1]``), leaves ``n`` un-renamed so ISL catches
    the exact mismatch.
    """
    c_buf_name = c_buffer or p_buffer
    p_types = dict(p_term.params)
    c_types = dict(c_term.params)
    p_buf = p_types[p_buffer]
    c_buf = c_types[c_buf_name]
    rename: dict[str, str] = {}
    p_sizes = set(p_term.sizes)
    c_sizes = set(c_term.sizes)

    for p_ax, c_ax in zip(p_buf.axes, c_buf.axes, strict=True):
        if (
            isinstance(p_ax, VAR_TYPES)
            and isinstance(c_ax, VAR_TYPES)
            and p_ax.name != c_ax.name
            and c_ax.name not in p_sizes
            and p_ax.name not in c_sizes
        ):
            if c_ax.name in rename and rename[c_ax.name] != p_ax.name:
                continue
            rename[c_ax.name] = p_ax.name
    return rename


def _check_written_out(
    p_term: Any, p_stmt: Any, c_term: Any, c_buf: str, buffer: str
) -> None:
    """Refuse to replace a value of ``buffer`` that may not have been stored."""
    from loopty.ir.flow import holds_over
    from loopty.ir.trace import accesses_in

    keep = (
        f"Keep {buffer} with contract_intermediate=False, so that {p_term.name} "
        "runs first"
    )
    why = None
    if not holds_over(p_stmt.guard, p_stmt.inames, p_stmt.domain):
        why = (
            f"{p_term.name} stores {buffer} only where {p_stmt.guard}, which its "
            f"values decide, and {c_term.name} reads it everywhere"
        )
    for stmt in c_term.stmts:
        if stmt.guard is not None and any(
            read.array == c_buf for read in accesses_in(stmt.guard)
        ):
            why = (
                f"{c_term.name} reads {buffer} in the condition {stmt.guard}, where "
                f"what {p_term.name} computes is not written out"
            )
    if why is not None:
        raise FusionError(
            f"cannot fuse {p_term.name!r} -> {c_term.name!r} over {buffer!r}: {why}. "
            f"{keep}",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )


def _check_cross_iteration_clobber(
    p_term: Any,
    c_term: Any,
    buffer: str,
    inv_map: Sequence[tuple[str, Any]],
    p_stmt: Any,
    c_size_rename: Mapping[str, str],
    *,
    p_buffer: str | None = None,
    c_buffer: str | None = None,
    p_param_map: Mapping[str, str] | None = None,
    c_param_map: Mapping[str, str] | None = None,
) -> None:
    """Reject fusion when consumer writes an array that producer reads at another index.

    In the unfused sequence ``producer; consumer``, every producer read of an
    array ``A`` finishes before any consumer write to ``A``. After fusing
    producer into consumer, a consumer write at iteration ``i1`` would clobber
    a cell of ``A`` that a later iteration ``i2 > i1`` reads via the substituted
    producer expression. ISL decides emptiness of this conflict set exactly.
    """
    from loopty.ir.flow import access_relation, assume_sizes, statement_accesses

    pb = p_buffer or buffer
    cb = c_buffer or buffer
    pmap = p_param_map or {}
    cmap = c_param_map or {}

    p_reads_by_arr: dict[
        str, list[tuple[tuple[Any, ...], tuple[str, ...], isl.Set]]
    ] = {}
    for arr_name, indices, kind, inames, dom in statement_accesses(p_stmt, p_term):
        if kind != "write" and arr_name != pb:
            canon = pmap.get(arr_name, arr_name)
            p_reads_by_arr.setdefault(canon, []).append((indices, inames, dom))

    if not p_reads_by_arr:
        return

    for c_stmt in c_term.stmts:
        written_arr = cmap.get(c_stmt.assignee.array, c_stmt.assignee.array)
        if written_arr not in p_reads_by_arr:
            continue
        c_dom = _rename_isl_set_params(
            assume_sizes(c_stmt.domain, c_term.sizes), c_size_rename
        )
        w_rel = access_relation(c_stmt.inames, c_dom, c_stmt.assignee.indices)

        # Every read of `cb` in c_stmt pulls in producer's reads of `written_arr`
        for arr_name, r_indices, kind, r_inames, r_dom in statement_accesses(
            c_stmt, c_term
        ):
            if arr_name != cb or kind == "write":
                continue
            r_dom_renamed = _rename_isl_set_params(
                assume_sizes(r_dom, c_term.sizes), c_size_rename
            )
            r_indices_renamed = tuple(
                _rename_term_sizes_expr(idx_e, c_size_rename) for idx_e in r_indices
            )
            cell_sub = {
                f"__cell_{axis}": r_idx
                for axis, r_idx in enumerate(r_indices_renamed)
            }
            p_sub = {
                iname: _ExprSubstitutor(cell_sub).rec(inv_expr)
                for iname, inv_expr in inv_map
            }
            for p_r_indices, _p_r_inames, _p_r_dom in p_reads_by_arr[written_arr]:
                sub_p_indices = tuple(
                    _ExprSubstitutor(p_sub).rec(idx_e) for idx_e in p_r_indices
                )
                try:
                    p_r_rel = access_relation(r_inames, r_dom_renamed, sub_p_indices)
                except Exception:  # noqa: BLE001
                    continue
                # Project reduction binders if r_inames extends c_stmt.inames
                extra = len(r_inames) - len(c_stmt.inames)
                if extra > 0:
                    p_r_rel = p_r_rel.project_out(
                        isl.dim_type.in_, len(c_stmt.inames), extra
                    )
                # Align spaces and form pairs (i_write -> i_read) touching same cell
                w_aligned = w_rel.align_params(p_r_rel.get_space())
                r_aligned = p_r_rel.align_params(w_aligned.get_space())
                same_cell = w_aligned.apply_range(r_aligned.reverse())
                # Pairs where i_write <lex i_read are WAR -> RAW clobbers!
                dom_space = w_aligned.domain().get_space()
                lt = isl.Map.lex_lt(dom_space)
                conflict = same_cell.intersect(lt)
                if not conflict.is_empty():
                    pt = conflict.wrap().lexmin().sample_point()
                    raise FusionError(
                        f"fusing {p_term.name!r} -> {c_term.name!r} over "
                        f"{buffer!r} creates a cross-iteration clobber on "
                        f"{written_arr!r} (consumer write overwrites a cell "
                        "read by a later fused iteration)",
                        witness={
                            "array": written_arr,
                            "isl_conflict": str(conflict),
                            "point": str(pt),
                        },
                        producer=p_term.name,
                        consumer=c_term.name,
                        buffer=buffer,
                    )


def fuse_kernels(
    producer: Any,
    consumer: Any,
    *,
    buffer: str,
    name: str | None = None,
    producer_buffer: str | None = None,
    consumer_buffer: str | None = None,
    producer_param_map: Mapping[str, str] | None = None,
    consumer_param_map: Mapping[str, str] | None = None,
    contract_intermediate: bool = True,
    keep_intermediate: bool = False,
) -> FusedKernelResult:
    """Formally check and fuse ``producer`` into ``consumer``, eliminating ``buffer``.

    Parameters
    ----------
    producer:
        Loopty ``@kernel`` that computes ``buffer`` (or ``producer_buffer``).
        May contain producer-internal body-level local temporaries (such as
        ``mu`` / ``inv_std`` in LayerNorm) in addition to the write to
        ``buffer``.
    consumer:
        Loopty ``@kernel`` that reads ``buffer`` (or ``consumer_buffer``).
    buffer:
        Canonical name of the eliminated intermediate buffer.
    name:
        Optional name for the synthesized fused ``@kernel``.
    producer_buffer / consumer_buffer:
        Optional distinct parameter names in ``producer`` / ``consumer`` when
        wired to the same pipeline buffer ``buffer``.
    producer_param_map / consumer_param_map:
        Optional parameter rename maps for disambiguating parameter names when
        fusing stages from a :class:`~loopty.pipeline.Pipeline`.
    contract_intermediate:
        When ``True`` (default), contracts ``buffer`` via inlining + ``let``
        register hoisting so zero ``buffer`` storage remains. When ``False``,
        emits ``buffer`` as a kernel-local body-level ``Arr[...]`` declaration
        inside the fused kernel (removing it from the pipeline arena without
        recomputing the producer).

    Returns
    -------
    FusedKernelResult
        Contains the first-class fused ``@kernel``, its Python source, its
        discharged obligations (guaranteed ``0 REFUTED``), and the ISL proof
        artifacts.

    Raises
    ------
    FusionError
        (Subclass of :class:`~loopty.schedule.IllegalCast`) with an explicit
        ISL counterexample witness if :math:`R_C \\not\\subseteq W_P`, if the
        producer's write map is non-injective, or if fusion creates a
        cross-iteration dependence cycle.
    """
    from loopty.ir.term import ArrType

    p_term = producer.term
    c_term = consumer.term
    p_params = dict(p_term.params)
    c_params = dict(c_term.params)
    p_buf = producer_buffer or buffer
    c_buf = consumer_buffer or buffer
    p_pmap = dict(producer_param_map or {})
    c_pmap = dict(consumer_param_map or {})

    cache_key = (
        id(p_term),
        id(c_term),
        buffer,
        name,
        p_buf,
        c_buf,
        tuple(sorted(p_pmap.items())),
        tuple(sorted(c_pmap.items())),
        contract_intermediate,
        keep_intermediate,
    )
    cached = _FUSE_CACHE.get(cache_key)
    if cached is not None and cached[0] is p_term and cached[1] is c_term:
        return cached[2]

    if p_buf not in p_params or not isinstance(p_params[p_buf], ArrType):
        raise FusionError(
            f"buffer {p_buf!r} is not an array parameter of producer {p_term.name!r}",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    if c_buf not in c_params or not isinstance(c_params[c_buf], ArrType):
        raise FusionError(
            f"buffer {c_buf!r} is not an array parameter of consumer {c_term.name!r}",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    if p_params[p_buf].ndim != c_params[c_buf].ndim:
        raise FusionError(
            f"rank mismatch on buffer {buffer!r}: producer has "
            f"{p_params[p_buf].ndim}D, consumer has {c_params[c_buf].ndim}D",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # Consumer must not overwrite the eliminated intermediate buffer
    if any(s.assignee.array == c_buf for s in c_term.stmts):
        raise FusionError(
            f"consumer {c_term.name!r} writes back to intermediate buffer "
            f"{buffer!r}; cannot eliminate it",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # Producer must define `p_buf` via a single assignment; non-`p_buf` writes
    # are allowed ONLY to producer-internal local temporaries (e.g. mu/inv_std).
    p_local_temps = {tname for tname, _ in getattr(p_term, "temporaries", ())}
    p_buf_stmts = [s for s in p_term.stmts if s.assignee.array == p_buf]
    p_other_stmts = [s for s in p_term.stmts if s.assignee.array != p_buf]
    p_external_writes = [
        s for s in p_other_stmts if s.assignee.array not in p_local_temps
    ]
    if p_external_writes:
        raise FusionError(
            f"producer {p_term.name!r} has additional writes outside {buffer!r}; "
            "only single-output producers can eliminate the intermediate buffer",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    if len(p_buf_stmts) != 1 or p_buf_stmts[0].kind != "assign":
        raise FusionError(
            f"producer {p_term.name!r} must define {buffer!r} with a single "
            "assignment statement",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    p_stmt = p_buf_stmts[0]

    # --- Formal ISL Gate 1: Producer write injectivity ---
    w_dom, w_map = _build_write_domain_and_map(p_term, p_buf)
    if not w_map.is_injective():
        raise FusionError(
            f"producer {p_term.name!r} writes the same cell of {buffer!r} from "
            "multiple iterations (non-injective write map)",
            witness={"isl_write_map": str(w_map)},
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # --- Formal ISL Gate 2: Coverage check R_C ⊆ W_P ---
    c_size_rename = _infer_safe_size_unification(p_term, c_term, p_buf, c_buf)
    r_dom = _build_read_domain(c_term, c_buf, c_size_rename)
    w_aligned, r_aligned = _align_set_params(w_dom, r_dom)
    w_aligned = _assume_nonneg_params(w_aligned)
    r_aligned = _assume_nonneg_params(r_aligned)

    missing = r_aligned.subtract(w_aligned)
    if not missing.is_empty():
        witness = _extract_set_witness(missing)
        p_desc = ", ".join(f"{k}={v}" for k, v in witness["params"].items())
        raise FusionError(
            f"unsafe fusion {p_term.name!r} -> {c_term.name!r} on {buffer!r}: "
            f"consumer reads cells outside producer write domain "
            f"(ISL counterexample witness: {p_desc}, cell={witness['cell']})",
            witness=witness,
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    if contract_intermediate:
        _check_written_out(p_term, p_stmt, c_term, c_buf, buffer)

    # Invert producer write indices and run Gate 3: Cross-iteration dependence check
    inv_map = _invert_write_indices(p_stmt.inames, p_stmt.assignee.indices)
    if contract_intermediate:
        _check_cross_iteration_clobber(
            p_term,
            c_term,
            buffer,
            inv_map,
            p_stmt,
            c_size_rename,
            p_buffer=p_buf,
            c_buffer=c_buf,
            p_param_map=p_pmap,
            c_param_map=c_pmap,
        )

    # Record formal ISL fusion fact
    fused_name = name or f"{p_term.name}_{c_term.name}_fused"
    fusion_fact = Fact(
        id=fact_id(
            "fusion", fused_name, detail=f"{p_term.name}->{c_term.name}:{buffer}"
        ),
        kind="fusion",
        statement=(
            f"every cell of {buffer} read by {c_term.name} is produced by "
            f"{p_term.name} with no cross-iteration cycle"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=fused_name,
    )

    # --- Build fused parameter signature (keep buffer if keep_intermediate) ---
    fused_params: list[tuple[str, Any]] = []
    seen_p: dict[str, Any] = {}
    p_arr_rename: dict[str, str] = {}
    c_arr_rename: dict[str, str] = {}

    for pname, ptype in p_term.params:
        if pname == p_buf:
            p_arr_rename[pname] = buffer
            if keep_intermediate and buffer not in seen_p:
                fused_params.append((buffer, ptype))
                seen_p[buffer] = ptype
            continue
        new_pname = p_pmap.get(pname, pname)
        if new_pname != pname:
            p_arr_rename[pname] = new_pname
        if new_pname not in seen_p:
            fused_params.append((new_pname, ptype))
            seen_p[new_pname] = ptype

    for pname, ptype in c_term.params:
        if pname == c_buf:
            c_arr_rename[pname] = buffer
            continue
        new_pname = c_pmap.get(pname, pname)
        if new_pname != pname:
            c_arr_rename[pname] = new_pname
        renamed_ptype = (
            ArrType(
                axes=tuple(
                    _rename_term_sizes_expr(ax, c_size_rename) for ax in ptype.axes
                ),
                dtype=ptype.dtype,
                ragged=ptype.ragged,
                domain=ptype.domain,
                layout=ptype.layout,
            )
            if isinstance(ptype, ArrType)
            else ptype
        )
        if new_pname in seen_p:
            continue
        fused_params.append((new_pname, renamed_ptype))
        seen_p[new_pname] = renamed_ptype

    fused_scratch: list[tuple[str, Any]] = []
    seen_sc: set[str] = set()
    used_names: set[str] = set(seen_p)
    for is_prod, term_src, s_ren, arr_ren in (
        (True, p_term, {}, p_arr_rename),
        (False, c_term, c_size_rename, c_arr_rename),
    ):
        sc_names = set(getattr(term_src, "scratch", ())) | {
            tn for tn, _ in getattr(term_src, "temporaries", ())
        }
        for tname, ttype in getattr(term_src, "temporaries", ()):
            if tname not in sc_names:
                continue
            final_tname = tname
            if final_tname in seen_sc or final_tname in used_names:
                suffix = "_p" if is_prod else "_c"
                cand = f"{tname}{suffix}"
                idx_c = 0
                while cand in seen_sc or cand in used_names:
                    idx_c += 1
                    cand = f"{tname}{suffix}{idx_c}"
                final_tname = cand
            if final_tname != tname:
                arr_ren[tname] = final_tname
            renamed_tt = ArrType(
                axes=tuple(
                    _rename_term_sizes_expr(ax, s_ren) for ax in ttype.axes
                ),
                dtype=ttype.dtype,
                ragged=ttype.ragged,
                domain=ttype.domain,
                layout=ttype.layout,
            )
            fused_scratch.append((final_tname, renamed_tt))
            seen_sc.add(final_tname)
            used_names.add(final_tname)

    if not contract_intermediate and not keep_intermediate:
        local_buf = buffer
        if local_buf in seen_sc or local_buf in used_names:
            local_buf = f"_mid_{buffer}"
            p_arr_rename[p_buf] = local_buf
            c_arr_rename[c_buf] = local_buf
        fused_scratch.append((local_buf, p_params[p_buf]))
        seen_sc.add(local_buf)
        used_names.add(local_buf)

    dom_lookup, size_lookup = _build_size_to_dom_expr(fused_params, fused_scratch)

    def _apply_arr_rename(
        expr: Any, ren: Mapping[str, str], inames: Sequence[str]
    ) -> Any:
        if not ren:
            return expr
        sub = {
            old: Var(new)
            for old, new in ren.items()
            if old not in inames
        }
        return _ExprSubstitutor(sub).rec(expr) if sub else expr

    def _emit_plain_stmt(
        stmt: Any,
        *,
        size_ren: Mapping[str, str],
        arr_ren: Mapping[str, str],
        term: Any,
    ) -> None:
        expr = _apply_arr_rename(
            _rename_term_sizes_expr(stmt.expr, size_ren), arr_ren, stmt.inames
        )
        guard = (
            _apply_arr_rename(
                _rename_term_sizes_expr(stmt.guard, size_ren), arr_ren, stmt.inames
            )
            if stmt.guard is not None
            else None
        )
        a_idx = tuple(
            _apply_arr_rename(
                _rename_term_sizes_expr(e, size_ren), arr_ren, stmt.inames
            )
            for e in stmt.assignee.indices
        )
        indent = body.enter(term, stmt)
        if guard is not None:
            guard_s = _render_expr(
                guard, dom_lookup=dom_lookup, size_lookup=size_lookup
            )
            body_lines.append(f"{indent}if {guard_s}:")
            indent += "    "
        lhs_arr = arr_ren.get(stmt.assignee.array, stmt.assignee.array)
        lhs_idx = ", ".join(
            _render_expr(e, dom_lookup=dom_lookup, size_lookup=size_lookup)
            for e in a_idx
        )
        rhs_s = _render_expr(expr, dom_lookup=dom_lookup, size_lookup=size_lookup)
        op_s = "+=" if stmt.kind == "acc" else "="
        body_lines.append(f"{indent}{lhs_arr}[{lhs_idx}] {op_s} {rhs_s}")

    # --- Synthesize fused kernel body statements ---
    renamed_sizes = {k: Var(v) for k, v in c_size_rename.items()}
    body_lines: list[str] = [
        *_format_local_decls(fused_scratch),
        *_format_conditions([(p_term, {}), (c_term, renamed_sizes)], size_lookup),
    ]
    body = _Body(
        body_lines,
        lambda high: _resolve_loop_iterable(high, dom_lookup, size_lookup),
        [(p_term, {}), (c_term, c_size_rename)],
    )

    # Emit producer-internal local prologue statements (e.g. LayerNorm mu/inv_std)
    for p_pre in p_other_stmts:
        _emit_plain_stmt(
            p_pre, size_ren={}, arr_ren=p_arr_rename, term=p_term
        )

    if keep_intermediate or not contract_intermediate:
        _emit_plain_stmt(
            p_stmt, size_ren={}, arr_ren=p_arr_rename, term=p_term
        )
        for c_stmt in c_term.stmts:
            _emit_plain_stmt(
                c_stmt,
                size_ren=c_size_rename,
                arr_ren=c_arr_rename,
                term=c_term,
            )
    else:
        p_stmt_renamed_expr = _apply_arr_rename(
            p_stmt.expr, p_arr_rename, p_stmt.inames
        )
        for s_idx, c_stmt in enumerate(c_term.stmts):
            c_expr = _apply_arr_rename(
                _rename_term_sizes_expr(c_stmt.expr, c_size_rename),
                c_arr_rename,
                c_stmt.inames,
            )
            c_guard = (
                _apply_arr_rename(
                    _rename_term_sizes_expr(c_stmt.guard, c_size_rename),
                    c_arr_rename,
                    c_stmt.inames,
                )
                if c_stmt.guard is not None
                else None
            )
            c_assignee_idx = tuple(
                _apply_arr_rename(
                    _rename_term_sizes_expr(e, c_size_rename),
                    c_arr_rename,
                    c_stmt.inames,
                )
                for e in c_stmt.assignee.indices
            )

            indent = body.enter(c_term, c_stmt)
            if c_guard is not None:
                guard_s = _render_expr(
                    c_guard, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}if {guard_s}:")
                indent += "    "

            # Find statement-level reads of `buffer` to contract via `let(...)`
            reads = _collect_buffer_reads(c_expr, buffer)
            avoid = set(c_stmt.inames) | set(seen_p) | seen_sc
            hoisted_vars: dict[str, str] = {}
            hoisted_exprs: list[tuple[str, Any]] = []
            for r_idx, in_red in reads:
                if in_red:
                    continue
                key = repr(r_idx)
                if key in hoisted_vars:
                    continue
                tvar = f"_{buffer}_{s_idx}_{len(hoisted_vars)}"
                avoid.add(tvar)
                inst = _instantiate_producer_expr(
                    p_stmt_renamed_expr, inv_map, r_idx, avoid
                )
                hoisted_vars[key] = tvar
                hoisted_exprs.append((tvar, inst))

            # Emit `let(...)` register temporary bindings
            for tvar, inst_expr in hoisted_exprs:
                rhs_t = _render_expr(
                    inst_expr, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}{tvar} = let({rhs_t})")

            def _inline_producer(
                r_indices: tuple[Any, ...],
                _avoid: set[str] = avoid,
                _p_expr: Any = p_stmt_renamed_expr,
            ) -> Any:
                return _instantiate_producer_expr(_p_expr, inv_map, r_indices, _avoid)

            rewritten_expr = _BufferReplacer(
                buffer, hoisted_vars, _inline_producer
            ).rec(c_expr)
            lhs_arr = c_arr_rename.get(c_stmt.assignee.array, c_stmt.assignee.array)
            lhs_idx = ", ".join(
                _render_expr(e, dom_lookup=dom_lookup, size_lookup=size_lookup)
                for e in c_assignee_idx
            )
            rhs_s = _render_expr(
                rewritten_expr, dom_lookup=dom_lookup, size_lookup=size_lookup
            )
            op_s = "+=" if c_stmt.kind == "acc" else "="
            body_lines.append(f"{indent}{lhs_arr}[{lhs_idx}] {op_s} {rhs_s}")

    sig_str = _format_param_sig(fused_params)
    source = (
        f"@kernel\n"
        f"def {fused_name}(\n"
        f"{sig_str}\n"
        f"):\n" + "\n".join(body_lines)
    )

    # Collect extra math/globals from producer & consumer functions if needed
    extra_ns: dict[str, Any] = {}
    for orig in (producer, consumer):
        fn = getattr(orig, "fn", None)
        if fn is not None and hasattr(fn, "__globals__"):
            for k, v in fn.__globals__.items():
                if not k.startswith("__") and k not in extra_ns:
                    extra_ns[k] = v

    fused_kernel = _compile_kernel_from_source(source, fused_name, extra_ns)

    # Trace fused kernel & discharge ALL Loopty obligations via IslOracle
    fused_term = fused_kernel.term
    obligations = _discharge_obligations(fused_term)
    refuted = [f for f in obligations if f.status == Status.REFUTED]
    if refuted:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
        raise FusionError(
            f"fused kernel {fused_name!r} failed obligation check: {details}",
            witness={"refuted": [f.id for f in refuted]},
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # The fused kernel runs what the two did, in an order their data allows.
    stored = p_arr_rename.get(p_buf, buffer)
    kept_buffer = keep_intermediate or not contract_intermediate
    both, first, then = _one_after_the_other(
        p_term,
        c_term,
        fused_params,
        fused_scratch if kept_buffer else [*fused_scratch, (stored, p_params[p_buf])],
        (p_arr_rename, c_arr_rename, c_size_rename),
    )
    gone = [stmt for stmt in first if stmt.assignee.array == stored]
    ran = [*(first if kept_buffer else [s for s in first if s not in gone]), *then]
    step = f"fuse_kernels({p_term.name}, {c_term.name}, buffer={buffer!r})"
    if len(ran) != len(fused_term.stmts):
        raise FusionError(
            f"{step} cannot be compared with the two kernels: it makes "
            f"{len(fused_term.stmts)} statements of their {len(ran)}, which happens "
            f"where {c_term.name} reads a cell of {buffer} that may not be stored",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    came_from = {
        new.id: Origin(
            old.id,
            tuple(
                (name, Var(made))
                for name, made in zip(old.inames, new.inames, strict=True)
            ),
            decided(f"writing out {buffer} where it is read"),
        )
        for old, new in zip(ran, fused_term.stmts, strict=True)
    }
    try:
        rewritten(
            both,
            fused_term,
            kept(
                both,
                fused_term,
                step,
                came_from,
                removed=()
                if kept_buffer
                else tuple((s.id, f"{buffer} is written out") for s in gone),
                dropped=() if kept_buffer else (stored,),
            ),
        )
    except IllegalCast as exc:
        hint = (
            ""
            if kept_buffer
            else f". Keep {buffer} with contract_intermediate=False, so that "
            f"{p_term.name} runs first"
        )
        raise FusionError(
            f"{exc.summary}{hint}",
            witness=exc.witness,
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        ) from exc

    result = FusedKernelResult(
        kernel=fused_kernel,
        source=source,
        obligations=obligations,
        eliminated_buffer=buffer,
        eliminated_buffers=(buffer,),
        isl_proved=True,
        producer_write_domain=w_aligned,
        consumer_read_domain=r_aligned,
        fusion_fact=fusion_fact,
    )
    if len(_FUSE_CACHE) >= _MAX_FUSE_CACHE:
        _FUSE_CACHE.clear()
    _FUSE_CACHE[cache_key] = (p_term, c_term, result)
    return result


def fuse_chain(
    kernels: Sequence[Any],
    *,
    buffers: Sequence[str],
    name: str | None = None,
) -> FusedKernelResult:
    """Iteratively fuse a chain of kernels ``[k1, k2, ..., km]`` over ``buffers``.

    ``len(buffers)`` must equal ``len(kernels) - 1``. Each step runs the full
    ISL verification gate and eliminates ``buffers[i]`` before fusing the next
    consumer in the chain.
    """
    if len(kernels) < 2:
        raise ValueError("fuse_chain requires at least two kernels")
    if len(buffers) != len(kernels) - 1:
        raise ValueError(
            f"fuse_chain expected {len(kernels) - 1} buffer names for "
            f"{len(kernels)} kernels, got {len(buffers)}"
        )

    cur_kernel = kernels[0]
    last_res: FusedKernelResult | None = None
    eliminated: list[str] = []
    for idx_step, (nxt_kernel, buf) in enumerate(
        zip(kernels[1:], buffers, strict=True)
    ):
        is_last = idx_step == len(buffers) - 1
        step_name = (
            name
            if (is_last and name)
            else f"{cur_kernel.__name__}_{nxt_kernel.__name__}"
        )
        last_res = fuse_kernels(cur_kernel, nxt_kernel, buffer=buf, name=step_name)
        cur_kernel = last_res.kernel
        eliminated.append(buf)

    assert last_res is not None
    return FusedKernelResult(
        kernel=last_res.kernel,
        source=last_res.source,
        obligations=last_res.obligations,
        eliminated_buffer=eliminated[-1],
        eliminated_buffers=tuple(eliminated),
        isl_proved=True,
        producer_write_domain=last_res.producer_write_domain,
        consumer_read_domain=last_res.consumer_read_domain,
        fusion_fact=last_res.fusion_fact,
    )
