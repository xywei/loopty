"""Whether a kernel computes what a hand-written CUDA template computes.

A template replaces the statements of a kernel. The domain gate of
:mod:`loopty.verify.tcb_gate` looks at loops and masks only, so each template
also compares the statements here, up to the names of loops and arrays and the
order of factors. What does not match is refused.

Zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from loopty.verify.tcb_gate import UnsupportedTemplateLowering

__all__ = ["AttentionArguments", "match_attention", "match_gemm", "refuse"]


@dataclass(frozen=True)
class AttentionArguments:
    """The names the kernel gives to the arguments of an attention template."""

    q: str
    k: str
    v: str
    sink: str | None
    scale: str
    o: str
    group: int


def refuse(template_name: str, why: str) -> UnsupportedTemplateLowering:
    """The refusal of a kernel the template does not compute."""
    return UnsupportedTemplateLowering(
        f"template {template_name!r} computes another kernel: {why}",
        template_name=template_name,
        constraint=why,
    )


class _Matcher:
    """One kernel against one template: every method refuses or answers."""

    def __init__(self, term_or_sched: Any, template_name: str) -> None:
        self.term = getattr(term_or_sched, "term", term_or_sched)
        self.template_name = template_name
        if not hasattr(self.term, "stmts"):
            raise self.no("its statements are not known")
        self.types = dict(self.term.array_types)

    def no(self, why: str) -> UnsupportedTemplateLowering:
        return refuse(self.template_name, why)

    def plain(self, stmt: Any) -> None:
        """An assignment of every instance."""
        if stmt.kind != "assign" or stmt.guard is not None:
            raise self.no(f"{stmt.id} is not a plain assignment")

    def loops(self, indices: Sequence[Any], what: str) -> tuple[str, ...]:
        """The names of ``indices``, which are loops of their own."""
        from loopty.ir.expr import VAR_TYPES

        names = [ix.name for ix in indices if isinstance(ix, VAR_TYPES)]
        if len(names) != len(indices) or len(set(names)) != len(names):
            raise self.no(f"{what} is not indexed by loops alone")
        return tuple(names)

    def access(self, expr: Any, what: str) -> tuple[str, tuple[Any, ...]]:
        """The array and the indices of ``expr``, stored in the plain order."""
        from loopty.ir.expr import (
            SUBSCRIPT_TYPES,
            VAR_TYPES,
        )

        if not (
            isinstance(expr, SUBSCRIPT_TYPES)
            and isinstance(expr.aggregate, VAR_TYPES)
            and expr.aggregate.name in self.types
        ):
            raise self.no(f"{what} is {self.text(expr)}, not a cell of an array")
        name = expr.aggregate.name
        if self.types[name].layout is not None:
            raise self.no(f"{name} has a layout of its own")
        return name, expr.index_tuple

    def total(self, expr: Any, what: str) -> Any:
        """``expr`` as a sum over one loop, without a filter."""
        from loopty.ir.term import Reduction

        if (
            not isinstance(expr, Reduction)
            or expr.op != "sum"
            or len(expr.inames) != 1
            or expr.clause is not None
            or expr.unnarrowed
        ):
            raise self.no(f"{what} is {self.text(expr)}, not a sum over one loop")
        return expr

    def exponent(self, expr: Any, what: str) -> tuple[str, tuple[Any, ...]]:
        """The cell ``x`` of ``exp(x)``."""
        from loopty.ir.expr import (
            CALL_TYPES,
            VAR_TYPES,
        )

        if not (
            isinstance(expr, CALL_TYPES)
            and isinstance(expr.function, VAR_TYPES)
            and expr.function.name == "exp"
            and len(expr.parameters) == 1
        ):
            raise self.no(f"{what} is {self.text(expr)}, not an exponential")
        return self.access(expr.parameters[0], what)

    def text(self, expr: Any) -> str:
        try:
            shown = str(expr)
        except ValueError:  # pymbolic does not print a sum
            return "an expression with sums"
        return shown if len(shown) <= 80 else shown[:77] + "..."

    def axes(self, name: str, rank: int) -> tuple[Any, ...]:
        axes = self.types[name].axes
        if len(axes) != rank or any(self.types[name].ragged):
            raise self.no(f"{name} has {len(axes)} axes, not {rank}")
        return tuple(axes)

    def same(self, one: Any, other: Any, what: str) -> None:
        """Refuse unless two sizes are equal for every call."""
        import islpy as isl

        from loopty.ir.flow import NonAffine, expr_text
        from loopty.schedule.helpers import domain_is

        try:
            rule = f"{expr_text(one)} = {expr_text(other)}"
        except NonAffine:
            rule = "false"
        prefix = f"[{', '.join(self.term.sizes)}] -> " if self.term.sizes else ""
        if not domain_is(self.term, isl.Set(f"{prefix}{{ [] }}"), (), [rule]):
            raise self.no(f"{what}: {self.text(one)} and {self.text(other)}")

    def within(self, loop: str, extent: Any) -> str:
        """The rule of a loop over a whole axis."""
        from loopty.ir.flow import NonAffine, expr_text

        try:
            return f"0 <= {loop} < {expr_text(extent)}"
        except NonAffine:
            raise self.no(f"{loop} runs to {self.text(extent)}") from None

    def runs(
        self, domain: Any, loops: Sequence[str], rules: Sequence[str], what: str
    ) -> None:
        from loopty.schedule.helpers import domain_is

        if not domain_is(self.term, domain, loops, rules):
            raise self.no(f"the loops ({', '.join(loops)}) of {what} differ")


def match_attention(
    term_or_sched: Any,
    *,
    template_name: str,
    mask: str,
    window: int | None,
    head_dim: int,
    group: int | None = None,
) -> AttentionArguments:
    """Refuse a kernel that is not the masked, normalized attention below.

    ::

        s[b, h, i, j] = scale * sum(q[b, h, i, e] * k[b, h // group, j, e])
        o[b, h, i, e] = sum(exp(s[b, h, i, j]) * v[b, h // group, j, e])
                        / (exp(sink[h]) + sum(exp(s[b, h, i, j])))

    ``j`` runs over the ``mask`` in all three places. A kernel may have no sink.
    """
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )
    from loopty.schedule.algebraic import _flatten_product

    m = _Matcher(term_or_sched, template_name)
    term = m.term
    if len(term.stmts) != 2:
        raise m.no(f"it has 2 statements, and this one has {len(term.stmts)}")
    score, out = term.stmts
    m.plain(score)
    m.plain(out)
    s, o = score.assignee.array, out.assignee.array
    if s not in dict(term.temporaries) or o in dict(term.temporaries):
        raise m.no("it keeps the scores to itself and stores the second statement")

    # {{{ the scores

    b, h, i, j = _four(m, score.assignee.indices, f"{s}")
    factors = _flatten_product(score.expr)
    scalars = {name for name, kind in term.params if not hasattr(kind, "axes")}
    scales = [
        f.name for f in factors if isinstance(f, VAR_TYPES) and f.name in scalars
    ]
    rest = [f for f in factors if not isinstance(f, VAR_TYPES)]
    if len(factors) != 2 or len(scales) != 1 or len(rest) != 1:
        raise m.no(f"{s} is not one scalar argument times one sum")
    dot = m.total(rest[0], f"{s}")
    (e,) = dot.inames
    pair = [m.access(f, "a factor of the scores") for f in _flatten_product(dot.body)]
    if len(pair) != 2:
        raise m.no("the scores are not a sum over products of two cells")
    rows = (b, h, i, e)
    if not _at(pair[0][1], rows):
        pair.reverse()
    (q, q_index), (k, k_index) = pair
    if not _at(q_index, rows):
        raise m.no(f"no factor of the scores is read at [{b}, {h}, {i}, {e}]")
    found = _group_of(m, k, k_index, (b, h, j, e))
    if group is not None and found != group:
        raise m.no(f"{found} query heads share a key head here, and {group} there")

    # }}}

    # {{{ the output

    b2, h2, i2, e2 = _four(m, out.assignee.indices, f"{o}")
    if not isinstance(out.expr, QUOTIENT_TYPES):
        raise m.no(f"{o} is not divided by the sum of its weights")
    above = m.total(out.expr.numerator, f"the numerator of {o}")
    (j2,) = above.inames
    weighted = _flatten_product(above.body)
    if len(weighted) != 2:
        raise m.no(f"{o} does not sum products of a weight and a value")
    if isinstance(weighted[1], CALL_TYPES):
        weighted.reverse()
    _same_cell(m, m.exponent(weighted[0], "the weight"), s, (b2, h2, i2, j2))
    v, v_index = m.access(weighted[1], "the value")
    if _group_of(m, v, v_index, (b2, h2, j2, e2)) != found:
        raise m.no(f"{k} and {v} are shared by different numbers of heads")

    below = out.expr.denominator
    terms = list(below.children) if isinstance(below, ADD_TYPES) else [below]
    sinks = [x for x in terms if isinstance(x, CALL_TYPES)]
    sums = [x for x in terms if not isinstance(x, CALL_TYPES)]
    if len(sums) != 1 or len(sinks) > 1:
        raise m.no(f"the denominator of {o} is {m.text(below)}")
    norm = m.total(sums[0], f"the denominator of {o}")
    (j3,) = norm.inames
    _same_cell(m, m.exponent(norm.body, "a weight below"), s, (b2, h2, i2, j3))
    sink = None
    if sinks:
        sink, at = m.exponent(sinks[0], "the sink")
        _same_cell(m, (sink, at), sink, (h2,))

    # }}}

    # {{{ sizes and loops

    names = (q, k, v, o) if sink is None else (q, k, v, o, sink)
    if len({*names, s}) != len(names) + 1 or not {*names} <= dict(term.params).keys():
        raise m.no("it has one argument for each of its arrays")
    nb, nh, nq, d = m.axes(q, 4)
    _, nkv, nk, _ = m.axes(k, 4)
    for name, axes in (
        (k, (nb, nkv, nk, d)),
        (v, (nb, nkv, nk, d)),
        (o, (nb, nh, nq, d)),
    ):
        for one, other in zip(m.axes(name, 4), axes, strict=True):
            m.same(one, other, f"{name} does not fit")
    if sink is not None:
        m.same(m.axes(sink, 1)[0], nh, f"{sink} does not fit")
    m.same(prim.Product((found, nkv)), nh, "the heads do not fit")
    if isinstance(d, int) and d != head_dim:
        raise m.no(f"a head has {d} entries here, and {head_dim} there")

    def masked(i: str, j: str) -> list[str]:
        rules = [m.within(i, nq), m.within(j, nk)]
        if mask != "dense":
            rules.append(f"{j} <= {i}")
        if mask == "sliding_window":
            rules.append(f"{i} - {window} < {j}")
        return rules

    seen = [m.within(b, nb), m.within(h, nh), *masked(i, j)]
    m.runs(score.domain, score.inames, seen, s)
    m.runs(dot.domain, (*score.inames, e), [*seen, m.within(e, d)], f"the sum in {s}")
    cell = [m.within(b2, nb), m.within(h2, nh), m.within(i2, nq), m.within(e2, d)]
    m.runs(out.domain, out.inames, cell, o)
    for total, key in ((above, j2), (norm, j3)):
        m.runs(
            total.domain,
            (*out.inames, key),
            [*cell, *masked(i2, key)],
            f"a sum in {o}",
        )

    # }}}

    return AttentionArguments(q, k, v, sink, scales[0], o, found)


def _at(index: Sequence[Any], loops: Sequence[str]) -> bool:
    """Whether ``index`` is these loops, in this order."""
    from loopty.ir.expr import VAR_TYPES

    return len(index) == len(loops) and all(
        isinstance(ix, VAR_TYPES) and ix.name == loop
        for ix, loop in zip(index, loops, strict=True)
    )


def _four(m: _Matcher, indices: Sequence[Any], what: str) -> tuple[str, ...]:
    if len(indices) != 4:
        raise m.no(f"{what} has {len(indices)} axes, not batch, head, row, column")
    return m.loops(indices, what)


def _same_cell(
    m: _Matcher, cell: tuple[str, tuple[Any, ...]], array: str, loops: Sequence[str]
) -> None:
    name, index = cell
    if name != array or not _at(index, loops):
        shown = ", ".join(str(ix) for ix in index)
        raise m.no(f"it reads {array}[{', '.join(loops)}], not {name}[{shown}]")


def _group_of(
    m: _Matcher, name: str, index: Sequence[Any], loops: Sequence[str]
) -> int:
    """``group`` where ``index`` is ``[b, h // group, j, e]``."""
    from loopty.ir.expr import FLOORDIV_TYPES

    b, h, j, e = loops
    if len(index) == 4 and _at((index[0], *index[2:]), (b, j, e)):
        head = index[1]
        if _at((head,), (h,)):
            return 1
        if (
            isinstance(head, FLOORDIV_TYPES)
            and _at((head.numerator,), (h,))
            and isinstance(head.denominator, int)
            and head.denominator > 0
        ):
            return head.denominator
    shown = ", ".join(str(ix) for ix in index)
    raise m.no(f"it reads {name}[{b}, {h} // group, {j}, {e}], not {name}[{shown}]")


def match_gemm(
    term_or_sched: Any, *, template_name: str, trans_b: bool, batched: bool
) -> tuple[str, str, str]:
    """Refuse a kernel that is not ``c[i, j] = sum(a[i, r] * b[r, j])``.

    ``trans_b`` reads ``b[j, r]``, and ``batched`` puts one loop before every
    index. Returns the names of ``(a, b, c)``.
    """
    import numpy as np

    from loopty.schedule.algebraic import _flatten_product

    m = _Matcher(term_or_sched, template_name)
    if len(m.term.stmts) != 1:
        raise m.no(f"it has 1 statement, and this one has {len(m.term.stmts)}")
    (stmt,) = m.term.stmts
    m.plain(stmt)
    c = stmt.assignee.array
    rank = 3 if batched else 2
    if len(stmt.assignee.indices) != rank:
        raise m.no(f"{c} has {len(stmt.assignee.indices)} axes, not {rank}")
    *batch, i, j = m.loops(stmt.assignee.indices, c)
    total = m.total(stmt.expr, c)
    (r,) = total.inames
    pair = [m.access(f, f"a factor of {c}") for f in _flatten_product(total.body)]
    if len(pair) != 2:
        raise m.no(f"{c} is not a sum over products of two cells")
    left = (*batch, i, r)
    right = (*batch, *((j, r) if trans_b else (r, j)))
    if not _at(pair[0][1], left):
        pair.reverse()
    (a, a_index), (b, b_index) = pair
    if not (_at(a_index, left) and _at(b_index, right)):
        raise m.no(
            f"the factors are not read at [{', '.join(left)}] and [{', '.join(right)}]"
        )

    if any(x not in dict(m.term.params) for x in (a, b, c)) or c in (a, b):
        raise m.no("it has one argument for each of its arrays")
    for name in (a, b, c):
        if np.dtype(m.types[name].dtype) != np.float64:
            raise m.no(f"{name} is not float64")
    sizes = m.axes(c, rank)
    *_, depth = m.axes(a, rank)
    *many, height, width = sizes
    inner = (width, depth) if trans_b else (depth, width)
    for name, axes in ((a, (*many, height, depth)), (b, (*many, *inner))):
        for one, other in zip(m.axes(name, rank), axes, strict=True):
            m.same(one, other, f"{name} does not fit")
    cells = [
        m.within(x, extent) for x, extent in zip((*batch, i, j), sizes, strict=True)
    ]
    m.runs(stmt.domain, stmt.inames, cells, c)
    m.runs(
        total.domain, (*stmt.inames, r), [*cells, m.within(r, depth)], f"the sum in {c}"
    )
    return a, b, c
