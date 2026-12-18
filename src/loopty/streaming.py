"""Streaming, derived: a sum split into blocks, kept running, and offset.

A kernel states what it computes, and a long sum is a sum: attention's
normalizer is ``exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in
s.dom[b, h, i])``. FlashAttention walks the keys a block at a time and keeps a
small state per row. Three term steps of a schedule derive that walk from the
sum, and none of them is about attention::

    Schedule(sliding_window)
    .split(sliding_window.o.j, 4)                        # the sums, a block at a time
    .running(sliding_window.o.j.outer, keep=("O", "l"))  # each sum over blocks, running
    .offset(sliding_window.s, by=running_max, keep="m")  # the scores less their max

* :func:`split_sums` splits a sum over ``j`` into a sum over the blocks ``t``
  of a sum over the keys of block ``t``, ``j // 4 == t``. The blocks are
  isl's image of the sum's domain, so a partial first or last block is just
  the domain. Over the reals each key is in one block (lanky's
  ``fiber_exchange``); in floats the block sums add in another order, which
  the output's class allows or the step is refused.
* :func:`running_term` turns a sum over blocks into a running state, one cell
  per block: what is added beside the sum is the start, the cell before a
  row's first block, and the statement reads the cell after its last block.
  isl decides that the blocks of every row are consecutive, so every cell but
  the first is stored by the block before it, and that every row has a block.
  Over the reals the last cell holds the start plus every block (lanky's
  ``running_sum``).
* :func:`offset_term` takes a per-block offset out of every exponential of
  the running states: with ``by=running_max`` it keeps the running maximum
  of the exponent as a state ``m`` and rescales each state by ``exp(m_old -
  m_new)`` when ``m`` moves. ``m`` starts at the exponent of the states'
  start, a sink's, or with no start at the largest exponent of the row's
  first block. The output reads the states as a ratio, where the common
  factor cancels, or through a log, out of which it comes as ``+ m``. Over
  the reals a running sum kept at any scale is the running sum times its
  last scale (lanky's ``rescaled_running_sum``), so every offset gives the
  same output and the running maximum needs no reason of its own: it is a
  schedule's choice, and only the float range depends on it.

Each step builds a new term, which the schedule compiles, and rows, made when
:meth:`loopty.schedule.Schedule.facts` is first asked: the step's equality,
tested on drawn inputs of the terms before and after it on the interpreter;
what isl decides for it; and the compiled schedule against the native kernel
(:class:`Derived`). :func:`listing` prints the term a schedule compiles, so a
reader sees the loop the steps derived.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status
from lanky.rewrites import RewriteTerm
from lanky.terms import Var, init_args, render

from loopty.rewriting import IllegalRewrite, Kept, Rewritten, Rows
from loopty.term import Access, ArrType, Difference, Reduction, Stmt, Term

__all__ = [
    "Derived",
    "IllegalStreaming",
    "RunningMax",
    "Walk",
    "listing",
    "offset_term",
    "running_max",
    "running_term",
    "split_sums",
]


class IllegalStreaming(IllegalRewrite):
    """A split, running or offset step that cannot show what it owes, refused."""


class RunningMax:
    """The offset ``offset(..., by=running_max)`` takes: the running maximum.

    Each block's exponents less the largest seen up to that block, so every
    weight of a block is at most one. Any offset gives the same numbers over the reals,
    so it needs no reason of its own: which one is a schedule's choice.
    """

    def __repr__(self) -> str:
        return "running_max"


#: The running maximum, as :meth:`loopty.schedule.Schedule.offset` takes it.
running_max = RunningMax()


# {{{ isl helpers


def _dims(domain: isl.Set) -> list[str]:
    return list(domain.get_var_names(isl.dim_type.set))


def _params(domain: isl.Set) -> list[str]:
    return list(domain.get_var_names(isl.dim_type.param))


def _over(domain: isl.Set, names: Sequence[str]) -> isl.Set:
    """``domain`` over exactly ``names``, in that order.

    A parameter named there becomes a dimension, a dimension not named is
    projected out, and a name the set does not have is a free dimension.
    """
    names = list(names)
    for name in names:
        position = domain.find_dim_by_name(isl.dim_type.param, name)
        if position >= 0:
            end = domain.dim(isl.dim_type.set)
            domain = domain.move_dims(
                isl.dim_type.set, end, isl.dim_type.param, position, 1
            )
    for name in _dims(domain):
        if name not in names:
            position = domain.find_dim_by_name(isl.dim_type.set, name)
            domain = domain.project_out(isl.dim_type.set, position, 1)
    for name in names:
        if domain.find_dim_by_name(isl.dim_type.set, name) < 0:
            end = domain.dim(isl.dim_type.set)
            domain = domain.add_dims(isl.dim_type.set, 1).set_dim_name(
                isl.dim_type.set, end, name
            )
    have = _dims(domain)
    if have != names:
        space = ", ".join(_params(domain))
        permute = isl.Map(
            f"[{space}] -> {{ [{', '.join(have)}] -> [{', '.join(names)}] }}"
        )
        domain = domain.apply(permute.align_params(domain.get_space()))
        for position, name in enumerate(names):
            domain = domain.set_dim_name(isl.dim_type.set, position, name)
    return domain


def _meet(first: isl.Set, second: isl.Set) -> isl.Set:
    """The intersection of two sets over the same dimensions, parameters aligned."""
    first = first.align_params(second.get_space())
    second = second.align_params(first.get_space())
    return first.intersect(second)


def _constrained(domain: isl.Set, constraint: str) -> isl.Set:
    """``domain`` with ``constraint`` over its dimensions and parameters."""
    params = ", ".join(_params(domain))
    dims = ", ".join(_dims(domain))
    found = isl.Set(f"[{params}] -> {{ [{dims}] : {constraint} }}")
    return _meet(domain, found)


def _to_param(domain: isl.Set, name: str) -> isl.Set:
    """``domain`` with its dimension ``name`` made a parameter."""
    position = domain.find_dim_by_name(isl.dim_type.set, name)
    end = domain.dim(isl.dim_type.param)
    return domain.move_dims(isl.dim_type.param, end, isl.dim_type.set, position, 1)


def _shifted(domain: isl.Set, name: str, by: int) -> isl.Set:
    """``{x : x - by e_name in domain}``: ``domain`` moved by ``by`` along ``name``."""
    params = ", ".join(_params(domain))
    dims = _dims(domain)
    moved = [f"{dim} + {by}" if dim == name else dim for dim in dims]
    shift = isl.Map(f"[{params}] -> {{ [{', '.join(dims)}] -> [{', '.join(moved)}] }}")
    out = domain.apply(shift.align_params(domain.get_space()))
    for position, dim in enumerate(dims):
        out = out.set_dim_name(isl.dim_type.set, position, dim)
    return out


def _pieces(domain: isl.Set) -> list[isl.Set]:
    """``domain`` as disjoint convex pieces, each a statement's domain."""
    domain = domain.coalesce()
    if domain.n_basic_set() <= 1:
        return [domain]
    disjoint = domain.make_disjoint() if hasattr(domain, "make_disjoint") else domain
    return [isl.Set.from_basic_set(piece) for piece in disjoint.get_basic_sets()]


#: A name in isl's text of a set; a coefficient before it, ``3t``, is no part of it.
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _constraints_text(domain: isl.Set, spelled: Mapping[str, str]) -> str:
    """The constraints of a set on its loops, as isl writes them, by the source's names.

    A constraint on the sizes alone (``n >= 0``) is left out, and the pieces
    of a set of several are joined by ``or``.
    """
    dims = _dims(domain)
    pieces: list[str] = []
    for piece in domain.coalesce().get_basic_sets():
        text = str(piece)
        inner = text.split("{", 1)[1].rsplit("}", 1)[0].strip()
        if ":" in inner:
            head, body = inner.split(":", 1)
        else:
            head, body = inner, ""
        conjuncts: list[str] = []
        tuple_text = head.strip().strip("[]")
        for item in tuple_text.split(","):
            if "=" in item:
                conjuncts.append(item.strip().replace(" = ", " == ", 1))
        for part in re.split(r"\band\b", body):
            part = part.strip()
            # names, not their coefficients: "3t < nk" is about t
            if part and set(_NAME.findall(part)) & set(dims):
                conjuncts.append(part)
        words = " and ".join(conjuncts)
        for old, new in sorted(spelled.items(), key=lambda item: -len(item[0])):
            if old != new:
                words = _renamed_words(words, old, new)
        if words:
            pieces.append(words)
    if len(pieces) > 1:
        return " or ".join(f"({piece})" for piece in pieces)
    return pieces[0] if pieces else ""


def _renamed_words(text: str, old: str, new: str) -> str:
    return _NAME.sub(lambda found: new if found.group() == old else found.group(), text)


# }}}


# {{{ terms


def _walked(expr: Any) -> list[Any]:
    """Every node of ``expr``, reductions' bodies included, outermost first."""
    out: list[Any] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, Reduction):
            stack.append(node.body)
        elif isinstance(node, prim.ExpressionNode):
            stack.extend(reversed(init_args(node)))
        elif isinstance(node, tuple):
            stack.extend(reversed(node))
    return out


def _top_reductions(expr: Any) -> list[Reduction]:
    """The reductions of ``expr`` that are in no other reduction, in order."""
    out: list[Reduction] = []

    def visit(node: Any) -> None:
        if isinstance(node, Reduction):
            out.append(node)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple):
            for item in node:
                visit(item)

    visit(expr)
    return out


def _free(expr: Any) -> set[str]:
    """The variables ``expr`` reads, a reduction's own binders not among them."""
    found: set[str] = set()

    def visit(node: Any, bound: frozenset[str]) -> None:
        if isinstance(node, Reduction):
            visit(node.body, bound | frozenset(node.inames))
            return
        if isinstance(node, prim.Variable):
            if node.name not in bound:
                found.add(node.name)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                visit(arg, bound)
        elif isinstance(node, tuple):
            for item in node:
                visit(item, bound)

    visit(expr, frozenset())
    return found


def _reads(expr: Any) -> set[str]:
    """The arrays ``expr`` reads."""
    return {
        node.aggregate.name
        for node in _walked(expr)
        if isinstance(node, prim.Subscript)
        and isinstance(node.aggregate, prim.Variable)
    }


def _replaced(expr: Any, old: Any, new: Any) -> Any:
    """``expr`` with the node ``old`` (by identity) replaced by ``new``."""
    if expr is old:
        return new
    if isinstance(expr, Reduction):
        body = _replaced(expr.body, old, new)
        return expr if body is expr.body else dataclasses.replace(expr, body=body)
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        items = tuple(_replaced(arg, old, new) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        items = tuple(_replaced(item, old, new) for item in expr)
        return expr if all(a is b for a, b in zip(items, expr, strict=True)) else items
    return expr


def _renumber(stmts: Sequence[Stmt]) -> tuple[Stmt, ...]:
    """The statements in sequence at the top of the loop tree, blocks numbered anew."""
    from loopty.rewriting import _renumbered

    return _renumbered(stmts)


def _taken(term: Term) -> set[str]:
    from loopty.rewriting import _taken as taken

    return taken(term)


def _fresh(stem: str, taken: set[str]) -> str:
    from loopty.rewriting import _fresh_name

    return _fresh_name(stem, taken)


def _sum_spelled(term: Term) -> dict[str, str]:
    """A sum's binder in the term, by the name the source gives it."""
    from loopty.handles import binders_of

    out: dict[str, str] = {}
    for binder in binders_of(term):
        if binder.sum:
            out.setdefault(binder.name, binder.binder)
    return out


def _sub(name: str, indices: Sequence[Any]) -> prim.Subscript:
    return prim.Subscript(Var(name), tuple(indices))


def _minus(first: Any, second: Any) -> Any:
    """``first - second`` as a kernel's body writes it (:class:`Difference`)."""
    return Difference((first, prim.Product((-1, second))))


def _exp(arg: Any) -> Any:
    return prim.Call(Var("exp"), (arg,))


def _is_exp(node: Any) -> bool:
    return (
        isinstance(node, prim.Call)
        and isinstance(node.function, prim.Variable)
        and node.function.name == "exp"
        and len(node.parameters) == 1
    )


def _is_number(value: Any, number: float) -> bool:
    """Whether ``value`` is the plain number ``number``, never asking a term."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and value == number
    )


def _factors(expr: Any) -> list[Any]:
    if isinstance(expr, prim.Product):
        out: list[Any] = []
        for child in expr.children:
            out.extend(_factors(child))
        return out
    return [expr]


def _product(factors: Sequence[Any]) -> Any:
    factors = [factor for factor in factors if not _is_number(factor, 1)]
    if not factors:
        return 1
    if len(factors) == 1:
        return factors[0]
    return prim.Product(tuple(factors))


def _joined_spelled(names: Sequence[str], spelled: Mapping[str, str]) -> str:
    return ", ".join(spelled.get(name, name) for name in names)


def _same(first: Any, second: Any) -> bool:
    from loopty.hypotheses import structural_key

    return structural_key(first) == structural_key(second)


def _the_statement(term: Term, array: str, text: str) -> Stmt:
    stmts = [stmt for stmt in term.stmts if stmt.assignee.array == array]
    if len(stmts) != 1:
        raise IllegalStreaming(
            f"{text}: {array} is stored by {len(stmts)} statements, and the step "
            "acts on the sums of the one statement that stores it"
        )
    return stmts[0]


def _spelled_of(stmt: Stmt) -> dict[str, str]:
    return dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))


def _shown(expr: Any, spelled: Mapping[str, str]) -> str:
    from loopty.hypotheses import substitute

    renamed = {old: Var(new) for old, new in spelled.items() if old != new}
    try:
        return render(substitute(expr, renamed) if renamed else expr)
    except Exception:  # noqa: BLE001 - words, never a failure
        return str(expr)


# }}}


# {{{ what a schedule keeps of the steps


#: Where each statement a walk is made of runs, in the words a message names it by.
BEFORE_FIRST = "the cell before the row's first block"
EACH_BLOCK = "each block of the row, after the one before"
AFTER_LAST = "after the row's last block"
#: The first block's copy of the running maximum, by the name offset keeps it under.
FIRST_BLOCK = "the row's first block, whose largest is {keep}'s start"


@dataclass(frozen=True)
class State:
    """A running state: an array, one cell per block, and the statements storing it.

    ``indices`` are the loops of the walk it is stored over, ``t`` among
    them; ``start`` the ids of the statements storing the cell before a
    row's first block, ``step`` the id of the one storing the cell after
    each block; ``start_value`` what the start stores and ``body`` what one
    block adds, as the statement it came from wrote them.
    """

    name: str
    indices: tuple[str, ...]
    start: tuple[str, ...]
    step: str
    start_value: Any
    body: Any
    pinned: tuple[str, ...] = ()
    #: The ids of the statements that copy the start at the row's first block,
    #: where the start is that block's own maximum (:func:`offset_term`).
    copies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Walk:
    """The walk :func:`running_term` made: one loop over the blocks, inside the rows.

    ``array`` is the output, ``stmt`` its statement's id (or ids, after a
    piece of the last block is a statement of its own), ``t`` the walk's
    loop, ``rows`` the loops outside it and ``rest`` those inside it;
    ``blocks`` the set of (rows, t, rest) a row's blocks are, over the
    walk's loops, and ``first`` and ``last`` its first and last block.
    ``made`` says which step made each statement, for :func:`listing`.
    """

    array: str
    stmts: tuple[str, ...]
    t: str
    rows: tuple[str, ...]
    rest: tuple[str, ...]
    blocks: isl.Set
    first: isl.Set
    last: isl.Set
    states: tuple[State, ...]
    offset: State | None = None
    made: tuple[tuple[str, str], ...] = ()
    empty: tuple[str, ...] = ()
    read_as: str = "ratio"
    weights: str | None = None
    weights_stmt: str | None = None
    rescale: str | None = None
    rescale_stmt: str | None = None

    @property
    def loops(self) -> tuple[str, ...]:
        return (*self.rows, self.t, *self.rest)

    @property
    def loops_without_rest(self) -> tuple[str, ...]:
        return (*self.rows, self.t)


@dataclass(frozen=True)
class Blocks:
    """The sums :func:`split_sums` split: ``t`` the blocks' binder, ``j`` the keys'."""

    stmt: str
    array: str
    spelled: str
    t: str
    j: tuple[str, ...]
    factor: int


# }}}


# {{{ split


def split_sums(
    term: Term, array: str, spelled: str, factor: int, text: str
) -> tuple[Term, Blocks]:
    """``term`` with each sum over ``spelled`` in ``array``'s statement in blocks.

    ``sum(g(j) for j in W)`` becomes ``sum(sum(g(j) for j in W if j //
    factor == t) for t in T)``, ``T`` the blocks with a key of ``W`` in
    them, isl's image of ``W`` under ``j // factor``. Every block sum has a
    term, and each key is in one block.

    Raises:
        IllegalStreaming: If the statement has no such sum, or one inside
            another sum, or one isl does not state whole.
    """
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
        raise IllegalStreaming(
            f"{text}: a sum is split into blocks of a whole number of terms, at "
            f"least one, and {factor!r} is not one"
        )
    stmt = _the_statement(term, array, text)
    names = _sum_spelled(term)
    found: list[Reduction] = []
    for node in _walked(stmt.expr):
        if not isinstance(node, Reduction):
            continue
        if not any(names.get(iname, iname) == spelled for iname in node.inames):
            continue
        found.append(node)
    if not found:
        raise IllegalStreaming(f"{text}: {stmt.text or stmt.id} sums over no {spelled}")
    top = _top_reductions(stmt.expr)
    for reduction in found:
        if not any(reduction is other for other in top):
            raise IllegalStreaming(
                f"{text}: the sum over {spelled} in {stmt.text or stmt.id} is inside "
                "another sum, and a split in the math splits a sum the statement "
                "adds itself"
            )
        if reduction.op != "sum" or len(reduction.inames) != 1:
            raise IllegalStreaming(
                f"{text}: a split in the math splits a sum over one binder, and "
                f"{stmt.text or stmt.id} has a {reduction.op} over "
                f"{', '.join(reduction.inames)}"
            )
        if reduction.unnarrowed:
            raise IllegalStreaming(
                f"{text}: the sum over {spelled} is narrowed by "
                f"{reduction.unnarrowed[0][0]}, which isl does not state, so its "
                "blocks are not isl's to compute"
            )
    taken = _taken(term)
    t = _fresh("t", taken)
    expr = stmt.expr
    keys: list[str] = []
    for reduction in found:
        (j,) = reduction.inames
        keys.append(j)
        loops = (*stmt.inames, j)
        domain = _over(reduction.domain, (*loops, t))
        domain = _constrained(
            domain, f"{factor} * {t} <= {j} <= {factor} * {t} + {factor - 1}"
        )
        blocks = _over(domain, (*stmt.inames, t))
        inner = Reduction(
            "sum",
            (j,),
            _to_param(domain, t),
            reduction.body,
            reduction.exactness,
            clause=prim.Comparison(prim.FloorDiv(Var(j), factor), "==", Var(t)),
        )
        outer = Reduction("sum", (t,), blocks, inner, reduction.exactness)
        expr = _replaced(expr, reduction, outer)
    stmts = tuple(
        dataclasses.replace(other, expr=expr) if other.id == stmt.id else other
        for other in term.stmts
    )
    after = dataclasses.replace(term, stmts=stmts)
    return after, Blocks(stmt.id, array, spelled, t, tuple(keys), factor)


# }}}


# {{{ running


def _addends(expr: Any, targets: Sequence[Reduction]) -> tuple[dict[int, Any], Any]:
    """What each target sum has added beside it, and ``expr`` without those terms.

    In ``a + sum(...)`` the sum's addend is ``a``, any terms beside it that are
    no target sum; the first target sum of a sum takes them. Returns the
    addends by the sum's ``id`` (``None`` for none) and the expression with
    each such sum's terms but the targets removed.
    """
    ids = {id(target) for target in targets}
    addends: dict[int, Any] = {id(target): None for target in targets}

    def contains(node: Any) -> bool:
        return any(id(found) in ids for found in _walked(node))

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            return node
        if isinstance(node, prim.Sum) and not isinstance(node, Difference):
            children = list(node.children)
            mine = [child for child in children if id(child) in ids]
            if mine:
                others = [child for child in children if id(child) not in ids]
                if any(contains(other) for other in others):
                    others = [visit(other) for other in others]
                    return type(node)(tuple([*mine, *others]))
                if others:
                    addends[id(mine[0])] = (
                        others[0] if len(others) == 1 else prim.Sum(tuple(others))
                    )
                return mine[0] if len(mine) == 1 else prim.Sum(tuple(mine))
        if isinstance(node, prim.ExpressionNode):
            args = init_args(node)
            items = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        if isinstance(node, tuple):
            # a call's arguments: log(exp(z) + reduce_sum(...)) starts from exp(z)
            items = tuple(visit(item) for item in node)
            if all(a is b for a, b in zip(items, node, strict=True)):
                return node
            return items
        return node

    return addends, visit(expr)


def _depends(blocks: isl.Set, loop: str) -> bool:
    """Whether the blocks of a row depend on ``loop`` beyond its own range."""
    names = _dims(blocks)
    kept = [name for name in names if name != loop]
    widened = _over(_over(blocks, kept), names)
    bounds = _over(_over(blocks, [loop]), names)
    return not _meet(widened, bounds).is_equal(blocks)


def _extent_of(term: Term, stmt: Stmt, loop: str) -> Any:
    from loopty.rewriting import _extent

    return _extent(loop, stmt, term, {})


def _block_extent(blocks: isl.Set, t: str) -> Any:
    """How many cells a state needs along ``t``: past the largest block, plus one."""
    from loopy.symbolic import pw_aff_to_expr

    from loopty.named import to_named

    position = blocks.find_dim_by_name(isl.dim_type.set, t)
    largest = blocks.dim_max(position)
    pieces = largest.get_pieces()
    if len(pieces) == 1:
        # loopy's main branch takes namedisl objects only (loopty.named)
        expr = pw_aff_to_expr(to_named(largest))
        return prim.Sum((expr, 2))
    return None


def _pinned(domain: isl.Set, pins: Sequence[str]) -> isl.Set | None:
    """``domain`` at the first value of each loop of ``pins``, or ``None``.

    A state that does not vary along a loop inside the walk is stored once,
    at that loop's first value, ``e == 0``, and only if every row and block
    that has some value of it has that one.
    """
    if not pins:
        return domain
    pinned = _constrained(domain, " and ".join(f"{pin} = 0" for pin in pins))
    names = [name for name in _dims(domain) if name not in pins]
    if not _over(pinned, names).is_equal(_over(domain, names)):
        return None
    return pinned


def _resolve_dtype(dtype: Any, text: str) -> Any:
    """Validate an explicit accumulator/state dtype."""
    from loopty.contract import compiled_storage

    if compiled_storage(dtype) is None:
        raise IllegalStreaming(
            f"{text}: dtype= must be a scalar numeric type (such as np.float32 "
            f"or Real), not {dtype!r}"
        )
    return dtype


def _block_axis_extent(
    term: Term, array: str, exponent: Any, binder: str, domain: isl.Set
) -> Any:
    """The array extent along a block-reduction binder ``binder``."""
    arrtype = term.array_types.get(array)
    if arrtype is not None:
        for node in _walked(exponent):
            if (
                isinstance(node, prim.Subscript)
                and isinstance(node.aggregate, prim.Variable)
                and node.aggregate.name == array
            ):
                indices = (
                    node.index if isinstance(node.index, tuple) else (node.index,)
                )
                for axis, idx in enumerate(indices):
                    if isinstance(idx, prim.Variable) and idx.name == binder:
                        if arrtype.domain is None and axis < len(arrtype.axes):
                            return arrtype.axes[axis]
                        if arrtype.domain is not None and axis < arrtype.domain.ndim:
                            return arrtype.domain.box()[axis]
    from loopy.symbolic import pw_aff_to_expr

    from loopty.named import to_named

    position = domain.find_dim_by_name(isl.dim_type.set, binder)
    if position >= 0:
        largest = domain.dim_max(position)
        pieces = largest.get_pieces()
        if len(pieces) == 1:
            return prim.Sum((pw_aff_to_expr(to_named(largest)), 1))
    return None


def running_term(
    term: Term,
    array: str,
    targets_of: Any,
    keep: Sequence[str],
    text: str,
    where: str,
    made_by: str,
    *,
    dtype: Any | None = None,
) -> tuple[Term, Walk, tuple[Kept, ...]]:
    """``term`` with the sums ``targets_of`` picks in ``array``'s statement running.

    ``targets_of(stmt)`` gives the sums, in order, each kept in the array of
    the same position in ``keep``. Each sum over ``t`` becomes a state over
    the loops its terms read and ``t``: its start, what was added beside the
    sum, stored in the cell before a row's first block; each block's cell
    the cell before plus the block; and the statement reads the cell after
    its last block. All of them share one walk over ``t``, inside the loops
    every state reads.

    Raises:
        IllegalStreaming: If the names are not new, the blocks of a row are
            not consecutive, a row has no block, or a state that does not
            vary along a loop inside the walk cannot be stored at its first
            value.
    """
    stmt = _the_statement(term, array, text)
    spelled = _spelled_of(stmt)
    targets = list(targets_of(stmt))
    if not targets:
        raise IllegalStreaming(f"{text}: {stmt.text or stmt.id} has no such sum")
    names = (keep,) if isinstance(keep, str) else tuple(keep)
    taken = _taken(term)
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            raise IllegalStreaming(
                f"{text}: keep= names the arrays the running sums are kept in, and "
                f"{name!r} is no name"
            )
        if name in taken or names.count(name) > 1:
            raise IllegalStreaming(
                f"{text}: keep= names new arrays, and {term.name} has a {name} already"
            )
    if len(names) != len(targets):
        raise IllegalStreaming(
            f"{text}: keep= names one array per running sum, and "
            f"{stmt.text or stmt.id} has {len(targets)}; name {len(targets)}"
        )
    t_names = {target.inames[0] for target in targets}
    if any(len(target.inames) != 1 or target.op != "sum" for target in targets) or (
        len(t_names) != 1
    ):
        raise IllegalStreaming(
            f"{text}: running keeps sums over one loop, and the sums named are over "
            + ", ".join(", ".join(target.inames) for target in targets)
        )
    (t,) = t_names
    if t in stmt.inames:
        t = _fresh(t, taken)
    addends, reduced = _addends(stmt.expr, targets)
    # the loops each state is stored over: those its terms and its start read
    loops = list(stmt.inames)
    reads: list[list[str]] = []
    for target in targets:
        domain = _over(target.domain, (*loops, target.inames[0]))
        free = _free(target.body) | _free(addends[id(target)])
        mine = [loop for loop in loops if loop in free]
        for loop in loops:
            if loop not in mine and _depends(domain, loop):
                mine.append(loop)
        reads.append([loop for loop in loops if loop in mine])
    rows = tuple(loop for loop in loops if all(loop in mine for mine in reads))
    rest = tuple(loop for loop in loops if loop not in rows)
    walk = (*rows, t, *rest)
    blocks = _over(
        _meet(
            _over(targets[0].domain, (*loops, targets[0].inames[0])),
            _over(stmt.domain, (*loops, targets[0].inames[0])),
        ),
        (*loops, targets[0].inames[0]),
    )
    if targets[0].inames[0] != t:
        blocks = blocks.set_dim_name(
            isl.dim_type.set,
            blocks.find_dim_by_name(isl.dim_type.set, targets[0].inames[0]),
            t,
        )
    blocks = _over(blocks, walk)
    for target in targets[1:]:
        other = _over(target.domain, (*loops, target.inames[0]))
        other = other.set_dim_name(isl.dim_type.set, len(loops), t)
        if not _over(other, walk).is_equal(blocks):
            raise IllegalStreaming(
                f"{text}: the sums kept running run over different blocks, and one "
                "walk keeps them all"
            )
    first = blocks.subtract(_shifted(blocks, t, 1).intersect(blocks))
    last = blocks.subtract(_shifted(blocks, t, -1).intersect(blocks))
    _refuse_gaps(first, walk, t, spelled, text, stmt)
    covered = _over(blocks, loops)
    domain = _over(stmt.domain, loops)
    # where a row has no block the sums are over nothing, 0, and the statement
    # stores what is added beside them, in a statement of its own
    missing = domain.subtract(_meet(covered, domain)).coalesce()
    element = (
        term.array_types[stmt.assignee.array].dtype
        if dtype is None
        else _resolve_dtype(dtype, text)
    )
    extent = _block_extent(blocks, t)
    if extent is None:
        raise IllegalStreaming(
            f"{text}: the largest block isl finds has several pieces, so the "
            "states have no one size loopy can be given"
        )
    spelled_walk = {**spelled, t: _sum_spelled(term).get(t, "t")}
    states: list[State] = []
    temporaries: list[tuple[str, ArrType]] = []
    kept: list[Kept] = []
    starts: list[Stmt] = []
    steps: list[Stmt] = []
    made: list[tuple[str, str]] = []
    for name, target, mine in zip(names, targets, reads, strict=True):
        pins = tuple(loop for loop in rest if loop not in mine)
        index = tuple(loop for loop in walk if loop == t or loop in mine)
        shape: list[Any] = []
        for loop in index:
            if loop == t:
                shape.append(extent)
                continue
            size = _extent_of(term, stmt, loop)
            if size is None:
                raise IllegalStreaming(
                    f"{text}: the loop {spelled.get(loop, loop)} of {name} has no "
                    "extent loopty can read off the statement"
                )
            shape.append(size)
        at_blocks = _pinned(blocks, pins)
        at_first = _pinned(first, pins)
        if at_blocks is None or at_first is None:
            shown = ", ".join(spelled.get(pin, pin) for pin in pins)
            raise IllegalStreaming(
                f"{text}: {name} does not vary along {shown}, and is stored once, "
                f"at {shown} = 0, which some row does not have"
            )
        cell = [Var(loop) for loop in index]
        after_cell = [
            prim.Sum((Var(t), 1)) if loop == t else Var(loop) for loop in index
        ]
        shown_index = ", ".join(spelled_walk.get(loop, loop) for loop in index)
        shown_after = ", ".join(
            f"{spelled_walk[t]} + 1" if loop == t else spelled_walk.get(loop, loop)
            for loop in index
        )
        start_value = addends[id(target)]
        start_ids: list[str] = []
        for piece in _pieces(at_first):
            identifier = _fresh(f"{name}_start", taken)
            start_ids.append(identifier)
            value = 0.0 if start_value is None else start_value
            starts.append(
                Stmt(
                    id=identifier,
                    inames=walk,
                    domain=piece,
                    assignee=Access(name, tuple(cell)),
                    expr=value,
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{name}[{shown_index}] = {_shown(value, spelled_walk)}",
                    spelled=tuple(spelled_walk.get(loop, loop) for loop in walk),
                    role=BEFORE_FIRST,
                )
            )
            made.append((identifier, made_by))
        body = _in_walk(target.body, target.inames[0], t, walk, at_blocks)
        step_id = _fresh(f"{name}_step", taken)
        steps.append(
            Stmt(
                id=step_id,
                inames=walk,
                domain=at_blocks,
                assignee=Access(name, tuple(after_cell)),
                expr=prim.Sum((_sub(name, cell), body)),
                kind="assign",
                guard=None,
                where=where,
                text=f"{name}[{shown_after}] = {name}[{shown_index}] + reduce_sum(...)",
                spelled=tuple(spelled_walk.get(loop, loop) for loop in walk),
                role=EACH_BLOCK,
            )
        )
        made.append((step_id, made_by))
        states.append(
            State(
                name,
                index,
                tuple(start_ids),
                step_id,
                start_value,
                target.body,
                pins,
            )
        )
        temporaries.append(
            (
                name,
                ArrType(axes=tuple(shape), dtype=element, ragged=(False,) * len(shape)),
            )
        )
        for identifier in (*start_ids, step_id):
            kept.append(
                Kept(
                    name,
                    identifier,
                    index,
                    tuple(spelled_walk.get(loop, loop) for loop in index),
                    tuple(shape),
                )
            )
    # the statement reads each state after its row's last block
    expr = reduced
    for name, target, state in zip(names, targets, states, strict=True):
        read = _sub(
            name,
            [
                prim.Sum((Var(t), 1)) if loop == t else Var(loop)
                for loop in state.indices
            ],
        )
        expr = _replaced(expr, target, read)
    outputs: list[Stmt] = []
    pieces = _pieces(_meet(last, _over(stmt.domain, walk)))
    for position, piece in enumerate(pieces):
        identifier = stmt.id if position == 0 else _fresh(stmt.id, taken)
        outputs.append(
            dataclasses.replace(
                stmt,
                id=identifier,
                inames=walk,
                domain=piece,
                expr=expr,
                loop_domain=None,
                spelled=tuple(spelled_walk.get(loop, loop) for loop in walk),
                role=AFTER_LAST,
            )
        )
    empty: list[Stmt] = []
    if not missing.is_empty():
        nothing = stmt.expr
        for target in targets:
            nothing = _replaced(nothing, target, 0.0)
        from loopty.hypotheses import substitute

        for piece in _pieces(missing):
            identifier = _fresh(f"{stmt.id}_no_block", taken)
            # loops of their own: loopy defines each loop variable once
            fresh = {loop: _fresh(loop, taken) for loop in loops}
            for position, loop in enumerate(loops):
                piece = piece.set_dim_name(isl.dim_type.set, position, fresh[loop])
            renamed = {old: Var(new) for old, new in fresh.items()}
            empty.append(
                dataclasses.replace(
                    stmt,
                    id=identifier,
                    inames=tuple(fresh[loop] for loop in loops),
                    domain=piece,
                    assignee=Access(
                        stmt.assignee.array,
                        tuple(substitute(i, renamed) for i in stmt.assignee.indices),
                    ),
                    expr=substitute(nothing, renamed),
                    loop_domain=None,
                    order=(stmt.order[0] if stmt.order else 0, *([0] * len(loops))),
                    spelled=tuple(spelled.get(loop, loop) for loop in loops),
                )
            )
            made.append((identifier, made_by))
    block = stmt.order[0] if stmt.order else 0
    new = [*starts, *steps, *outputs]
    placed = [
        dataclasses.replace(other, order=(block, *([0] * len(walk)), position))
        for position, other in enumerate(new)
    ]
    ordered: list[Stmt] = []
    for other in term.stmts:
        if other.id == stmt.id:
            ordered.extend(placed)
            ordered.extend(
                dataclasses.replace(other_, order=(block + 0.5, *other_.order[1:]))
                for other_ in empty
            )
        else:
            ordered.append(other)
    ordered = list(_renumber(ordered))
    after = dataclasses.replace(
        term,
        stmts=tuple(ordered),
        temporaries=(*term.temporaries, *temporaries),
    )
    info = Walk(
        array=array,
        empty=tuple(other.id for other in empty),
        stmts=tuple(output.id for output in outputs),
        t=t,
        rows=rows,
        rest=rest,
        blocks=blocks,
        first=first,
        last=last,
        states=tuple(states),
        made=tuple(made),
    )
    return after, info, tuple(kept)


def first_cells_refuting(first: isl.Set, instances: isl.Set, t: str) -> isl.Set:
    """The instances with no cell before their row's first block, or more than one.

    ``first`` is the set of cells before a row's first block, over the walk's
    loops; ``instances`` the instances of the output's statement, over the
    walk's loops but ``t``. The running and offset rows state each instance
    for Lean with that cell as a coordinate, so the statement says something
    of every instance only if the cell exists, and of one cell only if it is
    one: the set returned is empty exactly when each instance has one.
    """
    position = first.find_dim_by_name(isl.dim_type.set, t)
    others = [name for name in _dims(first) if name != t]
    later = _fresh(f"{t}_later", set(_dims(first)))
    walk = _dims(first)
    one = _over(first, (*walk, later))
    two = _over(first.set_dim_name(isl.dim_type.set, position, later), (*walk, later))
    several = _over(_constrained(_meet(one, two), f"{t} < {later}"), others)
    instances = _over(instances, others)
    has = _over(first, others)
    missing = instances.subtract(_meet(has, instances))
    return missing.union(_meet(several, instances)).coalesce()


def output_instances(term: Term, walk: Walk) -> isl.Set:
    """The instances of the statements a walk's output is, over its loops but ``t``."""
    others = [loop for loop in walk.loops if loop != walk.t]
    found: isl.Set | None = None
    for identifier in walk.stmts:
        piece = _over(term.stmt(identifier).domain, others)
        if found is None:
            found = piece
        else:
            found = found.align_params(piece.get_space()).union(
                piece.align_params(found.get_space())
            )
    assert found is not None
    return found


def _refuse_gaps(
    first: isl.Set,
    walk: Sequence[str],
    t: str,
    spelled: Mapping[str, str],
    text: str,
    stmt: Stmt,
) -> None:
    """Refuse a row whose blocks have a gap: two first blocks, isl's witness."""
    later = _fresh(f"{t}_later", set(walk))
    one = _over(first, (*walk, later))
    renamed = first.set_dim_name(
        isl.dim_type.set, first.find_dim_by_name(isl.dim_type.set, t), later
    )
    two = _over(renamed, (*walk, later))
    both = _constrained(_meet(one, two), f"{t} < {later}")
    if both.is_empty():
        return
    point = both.sample_point()
    names = [*walk, later]
    values = {
        name: point.get_coordinate_val(isl.dim_type.set, position).to_python()
        for position, name in enumerate(names)
    }
    rows = ", ".join(
        f"{spelled.get(name, name)}={values[name]}" for name in walk if name != t
    )
    raise IllegalStreaming(
        f"{text}: at {rows} the blocks of {stmt.assignee.array}'s sums start twice, "
        f"at t = {values[t]} and at t = {values[later]} (isl's witness), so the "
        f"cell before t = {values[later]} is stored by no block; a running state "
        "needs the blocks of a row one after another: split by a block that "
        "leaves no gap"
    )


def _in_walk(body: Any, binder: str, t: str, walk: Sequence[str], at: isl.Set) -> Any:
    """``body``, a block's term, at the walk's instances: its sums over the walk."""
    if binder != t:
        from loopty.hypotheses import substitute

        body = substitute(body, {binder: Var(t)})

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            names = (*walk, *node.inames)
            domain = node.domain
            if binder != t and domain.find_dim_by_name(isl.dim_type.param, binder) >= 0:
                position = domain.find_dim_by_name(isl.dim_type.param, binder)
                domain = domain.set_dim_name(isl.dim_type.param, position, t)
            domain = _meet(_over(domain, names), _over(at, names))
            return dataclasses.replace(node, domain=domain, loop_domain=None)
        if isinstance(node, prim.ExpressionNode):
            args = init_args(node)
            items = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        return node

    return visit(body)


# }}}


# {{{ offset


def _exponent(body: Any, array: str, text: str, what: str) -> tuple[Any, Any]:
    """``(x, f)`` with ``body == exp(x) * f``, ``x`` reading ``array`` and ``f`` not."""
    factors = _factors(body)
    found = [
        factor for factor in factors if _is_exp(factor) and array in _reads(factor)
    ]
    others = [factor for factor in factors if not any(factor is f for f in found)]
    if len(found) != 1 or any(array in _reads(other) for other in others):
        outside = [other for other in others if array in _reads(other)]
        shown = render(outside[0]) if outside else render(body)
        raise IllegalStreaming(
            f"{text}: {what} reads {array} outside one exponential, {shown}; only "
            f"exp({array}) has an offset to take out"
        )
    return found[0].parameters[0], _product(others)


def _degree(expr: Any, states: set[str]) -> int | None:
    """How many state reads each term of ``expr`` multiplies; ``None`` if not one."""
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        if expr.aggregate.name in states:
            return 1
        return 0 if not (_reads(expr) & states) else None
    if not (_reads(expr) & states):
        return 0
    if isinstance(expr, prim.Product):
        degrees = [_degree(child, states) for child in expr.children]
        return None if None in degrees else sum(degrees)  # type: ignore[arg-type]
    if isinstance(expr, prim.Quotient):
        top, bottom = _degree(expr.numerator, states), _degree(expr.denominator, states)
        return None if top is None or bottom is None else top - bottom
    if isinstance(expr, prim.Sum):
        degrees = {_degree(child, states) for child in expr.children}
        return degrees.pop() if len(degrees) == 1 else None
    return None


def _is_log(node: Any) -> bool:
    return (
        isinstance(node, prim.Call)
        and isinstance(node.function, prim.Variable)
        and node.function.name == "log"
        and len(node.parameters) == 1
    )


def _logged(expr: Any, states: set[str], offset: Any) -> tuple[Any, bool] | None:
    """``expr`` with each ``log(S)``, ``S`` of degree one in the states, as
    ``offset + log(S)``, and whether there was one; ``None`` if the states are
    read otherwise than through such logs and as ratios.

    With every state kept scaled by ``exp(-offset)``, a ratio of them is
    unchanged and ``log(S)`` is ``offset + log`` of the scaled ``S``.
    """
    found = False

    def visit(node: Any, hole: bool) -> Any:
        nonlocal found
        if _is_log(node) and _degree(node.parameters[0], states) == 1:
            found = True
            return Var("_log_") if hole else prim.Sum((offset, node))
        if isinstance(node, Reduction):
            return node
        if isinstance(node, prim.ExpressionNode):
            args = init_args(node)
            items = tuple(visit(arg, hole) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        return node

    if _degree(visit(expr, True), states) != 0:
        return None
    return visit(expr, False), found


def offset_term(
    term: Term,
    walk: Walk,
    array: str,
    keep: str,
    text: str,
    where: str,
    made_by: str,
    *,
    weights: str | None = None,
    rescale: str | None = None,
    dtype: Any | None = None,
) -> tuple[Term, Walk, tuple[Kept, ...]]:
    """``term`` with the running maximum of ``exp``'s argument taken out of the states.

    Each state's block adds ``exp(x) * f``, ``x`` reading ``array``. The
    running maximum ``m`` starts at the exponent of the states' starts, where
    each state that has a start starts from ``exp(x0) * c`` with ``x0`` the
    same for every row of the walk (a sink's ``sink[h]``; the larger of them,
    if they differ), and otherwise at the largest ``x`` of the row's first
    block. It then moves to ``fmax(m, max of x over the block)``. Each state
    is kept scaled by ``exp(-m)``: its start becomes ``exp(x0 - m) * c`` (just
    ``c`` when ``m`` starts at ``x0``), ``v * exp(-m)`` for any other start
    ``v``, or stays 0, and each block ``exp(m_old - m_new) * state + sum(exp(x
    - m_new) * f)``. Any start is exact over the reals; the choice only keeps
    the weights in range. The output reads the states as a ratio, which is
    unchanged, or through ``log(S)``, which becomes ``m + log(S)``.

    Raises:
        IllegalStreaming: If a block is not of that shape, the states do not
            share ``x``, or the output reads the states otherwise than as a
            ratio or through a log.
    """
    if walk.offset is not None:
        raise IllegalStreaming(
            f"{text}: the running states are offset already, by {walk.offset.name}"
        )
    if not isinstance(keep, str) or not keep.isidentifier():
        raise IllegalStreaming(
            f"{text}: keep= names the array the running maximum is kept in, and "
            f"{keep!r} is no name"
        )
    taken = _taken(term)
    if keep in taken:
        raise IllegalStreaming(
            f"{text}: keep= names a new array, and {term.name} has a {keep} already"
        )
    taken.add(keep)
    if weights is not None:
        if not isinstance(weights, str) or not weights.isidentifier():
            raise IllegalStreaming(
                f"{text}: weights= names the array the weights are kept in, and "
                f"{weights!r} is no name"
            )
        if weights in taken:
            raise IllegalStreaming(
                f"{text}: weights= names a new array, and {term.name} has a "
                f"{weights} already"
            )
        taken.add(weights)
    if rescale is not None:
        if not isinstance(rescale, str) or not rescale.isidentifier():
            raise IllegalStreaming(
                f"{text}: rescale= names the array the rescale factor is kept in, "
                f"and {rescale!r} is no name"
            )
        if rescale in taken:
            raise IllegalStreaming(
                f"{text}: rescale= names a new array, and {term.name} has a "
                f"{rescale} already"
            )
        taken.add(rescale)
    state_dtype = term.array_types[walk.states[0].name].dtype
    element = state_dtype if dtype is None else _resolve_dtype(dtype, text)
    stmts = {stmt.id: stmt for stmt in term.stmts}
    t = walk.t
    exponent = None
    block_domain = None
    reduced: list[tuple[State, Any, Any, Any]] = []
    # what each state starts from: ("zero", None, 0), ("exp", x0, c) for
    # exp(x0) * c, or ("plain", None, v)
    found_starts: list[tuple[str, Any, Any]] = []
    for state in walk.states:
        step = stmts[state.step]
        increment = step.expr.children[1]
        if isinstance(increment, Reduction) and increment.op == "sum":
            x, f = _exponent(increment.body, array, text, f"{state.name}'s block")
            if block_domain is None:
                block_domain = (increment.inames, increment.domain)
        else:
            x, f = _exponent(increment, array, text, f"{state.name}'s block")
        if exponent is None:
            exponent = x
        elif not _same(exponent, x):
            raise IllegalStreaming(
                f"{text}: the running states take exp of different terms, "
                f"{render(exponent)} and {render(x)}, and one offset is taken out of "
                "one"
            )
        reduced.append((state, increment, x, f))
        value = state.start_value
        if value is None or _is_number(value, 0):
            found_starts.append(("zero", None, 0.0))
            continue
        exps = [factor for factor in _factors(value) if _is_exp(factor)]
        if len(exps) != 1:
            found_starts.append(("plain", None, value))
            continue
        rest = [factor for factor in _factors(value) if factor is not exps[0]]
        found_starts.append(("exp", exps[0].parameters[0], _product(rest)))
    rows = walk.rows
    pins = walk.rest
    index = (*rows, t)
    at_blocks = _pinned(walk.blocks, pins)
    at_first = _pinned(walk.first, pins)
    if at_blocks is None or at_first is None:
        raise IllegalStreaming(
            f"{text}: the running maximum does not vary along "
            f"{', '.join(pins)}, and is stored once, at 0, which some row does not "
            "have"
        )
    first_any = stmts[walk.states[0].start[0]]
    spelled = dict(zip(first_any.inames, first_any.spelled, strict=False))
    cell = [Var(loop) for loop in index]
    after_cell = [prim.Sum((Var(t), 1)) if loop == t else Var(loop) for loop in index]
    shown_index = ", ".join(spelled.get(loop, loop) for loop in index)
    shown_after = ", ".join(
        "t + 1" if loop == t else spelled.get(loop, loop) for loop in index
    )
    m_old = _sub(keep, cell)
    m_new = _sub(keep, after_cell)
    names = {state.name for state in walk.states}
    outputs_now: dict[str, Any] = {}
    read_as = "ratio"
    for output in walk.stmts:
        read = _logged(stmts[output].expr, names, m_new)
        if read is None:
            raise IllegalStreaming(
                f"{text}: {stmts[output].text or output} reads the running states "
                "otherwise than as a ratio of them or through their log, so the "
                "factor the offset puts in them neither cancels nor comes out of a "
                "log; offset a ratio, as a softmax's output is, or a log, as a "
                "log-sum-exp is"
            )
        if read[1]:
            outputs_now[output] = read[0]
            read_as = "log"
    # where m starts: at the states' own start exponent when every start is
    # exp(x0) * c with x0 the same along the loops inside the walk, else at the
    # largest exponent of the row's first block; over the reals any start is
    # exact, and either keeps every weight of a block at most one
    exponents = [x0 for kind, x0, _value in found_starts if kind == "exp"]
    pinned_loops = set(pins)
    own_start = (
        bool(exponents)
        and all(kind != "plain" for kind, _x0, _value in found_starts)
        and not any(_free(x0) & pinned_loops for x0 in exponents)
    )
    distinct: list[Any] = []
    for x0 in exponents:
        if not any(_same(x0, other) for other in distinct):
            distinct.append(x0)
    unpin_rest = weights is not None and block_domain is not None and bool(pins)
    row_loops = walk.loops_without_rest if unpin_rest else walk.loops
    row_spelled = (
        tuple(spelled.get(loop, loop) for loop in walk.loops_without_rest)
        if unpin_rest
        else first_any.spelled
    )
    row_pins: tuple[str, ...] = () if unpin_rest else pins
    at_blocks_row = _over(at_blocks, row_loops) if unpin_rest else at_blocks
    at_first_row = _over(at_first, row_loops) if unpin_rest else at_first

    if own_start:
        start_exponent: Any = distinct[0]
        for other in distinct[1:]:
            start_exponent = prim.Call(Var("fmax"), (start_exponent, other))
    elif block_domain is not None:
        inames, domain = block_domain
        names_m = (*row_loops, *inames)
        domain = _meet(_over(domain, names_m), _over(at_first_row, names_m))
        start_exponent = Reduction(
            "max", tuple(inames), domain, exponent, "exact", outer=at_first_row
        )
    else:
        start_exponent = exponent
    starts: list[tuple[State, Any]] = []
    for state, (kind, x0, value) in zip(walk.states, found_starts, strict=True):
        if kind == "zero":
            starts.append((state, 0.0))
        elif kind == "exp" and own_start and len(distinct) == 1:
            starts.append((state, 1.0 if _is_number(value, 1) else value))
        elif kind == "exp":
            starts.append((state, _product([_exp(_minus(x0, m_old)), value])))
        else:
            starts.append((state, _product([value, _exp(prim.Product((-1, m_old)))])))
    new_starts: list[Stmt] = []
    made: list[tuple[str, str]] = list(walk.made)
    m_start_ids: list[str] = []
    for piece in _pieces(at_first_row):
        identifier = _fresh(f"{keep}_start", taken)
        m_start_ids.append(identifier)
        new_starts.append(
            Stmt(
                id=identifier,
                inames=row_loops,
                domain=piece,
                assignee=Access(keep, tuple(cell)),
                expr=start_exponent,
                kind="assign",
                guard=None,
                where=where,
                text=(
                    f"{keep}[{shown_index}] = {_shown(start_exponent, spelled)}"
                    if own_start
                    else f"{keep}[{shown_index}] = reduce_max(...)"
                ),
                spelled=row_spelled,
                role=BEFORE_FIRST,
            )
        )
        made.append((identifier, made_by))
    if block_domain is not None:
        inames, domain = block_domain
        names_m = (*row_loops, *inames)
        domain = _meet(_over(domain, names_m), _over(at_blocks_row, names_m))
        largest: Any = Reduction(
            "max", tuple(inames), domain, exponent, "exact", outer=at_blocks_row
        )
    else:
        largest = exponent
    step_id = _fresh(f"{keep}_step", taken)
    copies: list[Stmt] = []
    step_domain = at_blocks_row
    if not own_start and block_domain is not None:
        # m starts at the largest exponent of the row's first block, so that
        # block's step only copies it: the maximum is not computed twice. Over
        # the reals any offset is exact, so the row's reason is unchanged.
        for piece in _pieces(_meet(at_first_row, at_blocks_row)):
            identifier = _fresh(f"{keep}_first", taken)
            copies.append(
                Stmt(
                    id=identifier,
                    inames=row_loops,
                    domain=piece,
                    assignee=Access(keep, tuple(after_cell)),
                    expr=m_old,
                    kind="assign",
                    guard=None,
                    where=where,
                    text=f"{keep}[{shown_after}] = {keep}[{shown_index}]",
                    spelled=row_spelled,
                    role=FIRST_BLOCK.format(keep=keep),
                )
            )
            made.append((identifier, made_by))
        step_domain = _meet(at_blocks_row, _shifted(at_blocks_row, t, 1))
        largest = dataclasses.replace(
            largest,
            domain=_meet(
                _over(largest.domain, _dims(largest.domain)),
                _over(step_domain, _dims(largest.domain)),
            ),
            outer=step_domain,
        )
    m_step = Stmt(
        id=step_id,
        inames=row_loops,
        domain=step_domain,
        assignee=Access(keep, tuple(after_cell)),
        expr=prim.Call(Var("fmax"), (m_old, largest)),
        kind="assign",
        guard=None,
        where=where,
        text=f"{keep}[{shown_after}] = fmax({keep}[{shown_index}], reduce_max(...))",
        spelled=row_spelled,
        role=EACH_BLOCK,
    )
    made.append((step_id, made_by))
    state_type = term.array_types[walk.states[0].name]
    shape = tuple(
        axis
        for loop, axis in zip(walk.states[0].indices, state_type.axes, strict=True)
        if loop in index
    )
    extra_temps: list[tuple[str, ArrType]] = []
    extra_kept: list[Kept] = []
    extra_binders: list[Any] = []
    middle_stmts: list[Stmt] = []
    weights_stmt_id: str | None = None
    rescale_stmt_id: str | None = None
    if weights is not None:
        from loopty.hypotheses import substitute
        from loopty.term import Binder

        weights_stmt_id = _fresh(f"{weights}_step", taken)
        if block_domain is not None:
            orig_inames, orig_dom = block_domain
            sum_names = _sum_spelled(term)
            p_inames = tuple(_fresh(orig, taken) for orig in orig_inames)
            p_block_spelled = tuple(sum_names.get(orig, orig) for orig in orig_inames)
            p_loop_inames = (*walk.loops_without_rest, *p_inames)
            p_loop_spelled = (
                *(spelled.get(loop, loop) for loop in walk.loops_without_rest),
                *p_block_spelled,
            )
            p_raw_dom = _meet(
                _over(orig_dom, (*walk.loops_without_rest, *orig_inames)),
                _over(at_blocks, (*walk.loops_without_rest, *orig_inames)),
            )
            p_dom = p_raw_dom
            for orig, new_name in zip(orig_inames, p_inames, strict=True):
                pos = p_dom.find_dim_by_name(isl.dim_type.set, orig)
                if pos >= 0:
                    p_dom = p_dom.set_dim_name(isl.dim_type.set, pos, new_name)
            p_rename = {
                orig: Var(new_name)
                for orig, new_name in zip(orig_inames, p_inames, strict=True)
            }
            p_exponent = substitute(exponent, p_rename)
            p_index = (*rows, *p_inames)
            p_index_spelled = (
                *(spelled.get(loop, loop) for loop in rows),
                *p_block_spelled,
            )
            p_cell = tuple(Var(loop) for loop in p_index)
            p_shape_list: list[Any] = [
                axis
                for loop, axis in zip(
                    walk.states[0].indices, state_type.axes, strict=True
                )
                if loop in rows
            ]
            for orig in orig_inames:
                ext = _block_axis_extent(term, array, exponent, orig, p_raw_dom)
                if ext is None:
                    raise IllegalStreaming(
                        f"{text}: the block axis {sum_names.get(orig, orig)} of "
                        f"{weights} has no single extent loopty can read off the domain"
                    )
                p_shape_list.append(ext)
            p_shape = tuple(p_shape_list)
        else:
            p_loop_inames = walk.loops
            p_loop_spelled = first_any.spelled
            p_dom = at_blocks
            p_exponent = exponent
            p_index = index
            p_index_spelled = tuple(spelled.get(loop, loop) for loop in index)
            p_cell = tuple(cell)
            p_shape = shape
        p_spelled_map = dict(zip(p_loop_inames, p_loop_spelled, strict=False))
        p_expr = _exp(_minus(p_exponent, m_new))
        p_stmt = Stmt(
            id=weights_stmt_id,
            inames=p_loop_inames,
            domain=p_dom,
            assignee=Access(weights, p_cell),
            expr=p_expr,
            kind="assign",
            guard=None,
            where=where,
            text=(
                f"{weights}[{', '.join(p_index_spelled)}] = "
                f"{_shown(p_expr, p_spelled_map)}"
            ),
            spelled=p_loop_spelled,
            role=EACH_BLOCK,
        )
        middle_stmts.append(p_stmt)
        made.append((weights_stmt_id, made_by))
        extra_temps.append(
            (
                weights,
                ArrType(axes=p_shape, dtype=element, ragged=(False,) * len(p_shape)),
            )
        )
        extra_kept.append(
            Kept(weights, weights_stmt_id, p_index, p_index_spelled, p_shape)
        )
        for loop, sp in zip(p_loop_inames, p_loop_spelled, strict=True):
            extra_binders.append(Binder(loop, sp, where, scope=(weights,)))

    if rescale is not None:
        from loopty.term import Binder

        rescale_stmt_id = _fresh(f"{rescale}_step", taken)
        a_expr = _exp(_minus(m_old, m_new))
        a_stmt = Stmt(
            id=rescale_stmt_id,
            inames=row_loops,
            domain=at_blocks_row,
            assignee=Access(rescale, tuple(cell)),
            expr=a_expr,
            kind="assign",
            guard=None,
            where=where,
            text=f"{rescale}[{shown_index}] = {_shown(a_expr, spelled)}",
            spelled=row_spelled,
            role=EACH_BLOCK,
        )
        middle_stmts.append(a_stmt)
        made.append((rescale_stmt_id, made_by))
        extra_temps.append(
            (
                rescale,
                ArrType(axes=shape, dtype=element, ragged=(False,) * len(shape)),
            )
        )
        extra_kept.append(
            Kept(
                rescale,
                rescale_stmt_id,
                index,
                tuple(spelled.get(n, n) for n in index),
                shape,
            )
        )
        for loop, sp in zip(row_loops, row_spelled, strict=True):
            extra_binders.append(Binder(loop, sp, where, scope=(rescale,)))

    replaced: dict[str, Stmt] = {}
    updated_states: list[State] = []
    for (state, value), (_state, increment, x, f) in zip(starts, reduced, strict=True):
        drop_rest = unpin_rest and state.pinned == pins
        for identifier in state.start:
            stmt = stmts[identifier]
            if drop_rest:
                replaced[identifier] = dataclasses.replace(
                    stmt,
                    inames=row_loops,
                    domain=_over(stmt.domain, row_loops),
                    spelled=row_spelled,
                    expr=value,
                    text=f"{state.name}[{_joined_spelled(state.indices, spelled)}]"
                    f" = {_shown(value, spelled)}",
                )
            else:
                replaced[identifier] = dataclasses.replace(
                    stmt,
                    expr=value,
                    text=f"{state.name}[{_joined_spelled(state.indices, spelled)}]"
                    f" = {_shown(value, spelled)}",
                )
        step = stmts[state.step]
        if weights is not None:
            if isinstance(increment, Reduction):
                weight = _sub(
                    weights,
                    (
                        *(Var(loop) for loop in rows),
                        *(Var(b) for b in increment.inames),
                    ),
                )
            else:
                weight = _sub(weights, cell)
        else:
            weight = _exp(_minus(x, m_new))
        if isinstance(increment, Reduction):
            inc_dom = (
                _over(increment.domain, (*row_loops, *increment.inames))
                if drop_rest
                else increment.domain
            )
            added = dataclasses.replace(
                increment, domain=inc_dom, body=_product([weight, f])
            )
        else:
            added = _product([weight, f])
        rescale_factor = (
            _sub(rescale, cell) if rescale is not None else _exp(_minus(m_old, m_new))
        )
        expr = prim.Sum((prim.Product((rescale_factor, step.expr.children[0])), added))
        scale_text = f"{rescale}[{shown_index}]" if rescale is not None else "exp(...)"
        if drop_rest:
            replaced[state.step] = dataclasses.replace(
                step,
                inames=row_loops,
                domain=_over(step.domain, row_loops),
                spelled=row_spelled,
                expr=expr,
                text=step.text.replace(" = ", f" = {scale_text} * ", 1),
            )
            updated_states.append(dataclasses.replace(state, pinned=()))
        else:
            replaced[state.step] = dataclasses.replace(
                step,
                expr=expr,
                text=step.text.replace(" = ", f" = {scale_text} * ", 1),
            )
            updated_states.append(state)
    walk_ids = set(walk.stmts) | {
        identifier for state in walk.states for identifier in (*state.start, state.step)
    }
    old = [stmt for stmt in term.stmts if stmt.id in walk_ids]
    starts_now = [
        replaced[identifier] for state in walk.states for identifier in state.start
    ]
    steps_now = [replaced[state.step] for state in walk.states]
    outputs = [
        dataclasses.replace(stmts[identifier], expr=outputs_now[identifier])
        if identifier in outputs_now
        else stmts[identifier]
        for identifier in walk.stmts
    ]
    if unpin_rest:
        row_starts = [s for s in starts_now if s.inames == row_loops]
        rest_starts = [s for s in starts_now if s.inames != row_loops]
        row_steps = [s for s in steps_now if s.inames == row_loops]
        rest_steps = [s for s in steps_now if s.inames != row_loops]
        new = [
            *new_starts,
            *row_starts,
            *copies,
            m_step,
            *middle_stmts,
            *row_steps,
            *rest_starts,
            *rest_steps,
            *outputs,
        ]
    else:
        new = [
            *new_starts,
            *starts_now,
            *copies,
            m_step,
            *middle_stmts,
            *steps_now,
            *outputs,
        ]
    block = old[0].order[0] if old and old[0].order else 0
    if weights is not None and block_domain is not None:
        d_t = len(walk.rows) + 1
        placed = [
            dataclasses.replace(
                stmt,
                order=(
                    block,
                    *([0] * len(walk.rows)),
                    position,
                    *([0] * max(0, len(stmt.inames) - d_t)),
                ),
            )
            for position, stmt in enumerate(new)
        ]
    else:
        placed = [
            dataclasses.replace(stmt, order=(block, *([0] * len(walk.loops)), position))
            for position, stmt in enumerate(new)
        ]
    ordered: list[Stmt] = []
    done = False
    for stmt in term.stmts:
        if stmt.id in walk_ids:
            if not done:
                ordered.extend(placed)
                done = True
            continue
        ordered.append(stmt)
    ordered = list(_renumber(ordered))
    binders = (
        (*term.binders, *extra_binders)
        if (term.binders and extra_binders)
        else term.binders
    )
    after = dataclasses.replace(
        term,
        stmts=tuple(ordered),
        temporaries=(
            *term.temporaries,
            (keep, ArrType(axes=shape, dtype=element, ragged=(False,) * len(shape))),
            *extra_temps,
        ),
        binders=binders,
    )
    copy_ids = tuple(copy.id for copy in copies)
    kept = (
        *(
            Kept(
                keep, identifier, index, tuple(spelled.get(n, n) for n in index), shape
            )
            for identifier in (*m_start_ids, *copy_ids, step_id)
        ),
        *extra_kept,
    )
    state = State(
        keep,
        index,
        tuple(m_start_ids),
        step_id,
        start_exponent,
        exponent,
        row_pins,
        copies=copy_ids,
    )
    info = dataclasses.replace(
        walk,
        states=tuple(updated_states),
        offset=state,
        made=tuple(made),
        read_as=read_as,
        weights=weights,
        weights_stmt=weights_stmt_id,
        rescale=rescale,
        rescale_stmt=rescale_stmt_id,
    )
    return after, info, kept


# }}}


# {{{ the listing


def _reduction_text(
    node: Reduction, spelled: Mapping[str, str], around: isl.Set | None
) -> str:
    """``reduce_sum(term for j if ...)``: the sum and where its binder runs.

    The conditions are those on the sum's own binders that the statement's
    instance does not already say (isl's gist of the sum's domain).
    """
    word = {
        "sum": "reduce_sum",
        "max": "reduce_max",
        "min": "reduce_min",
        "argmin": "argmin",
        "argmax": "argmax",
    }[node.op]
    body = _expr_text(node.body, spelled, None)
    binders = ", ".join(spelled.get(name, name) for name in node.inames)
    names = _dims(node.domain)
    domain = _over(node.domain, names)
    if around is not None:
        context = _over(around, names)
        try:
            domain = domain.gist(context.align_params(domain.get_space()))
        except Exception:  # noqa: BLE001 - the whole domain is as true
            pass
    where = _constraints_text(domain, spelled)
    if where:
        return f"{word}({body} for {binders} if {where})"
    return f"{word}({body} for {binders})"


def _expr_text(expr: Any, spelled: Mapping[str, str], around: isl.Set | None) -> str:
    """``expr`` as a kernel's body would write it, sums with their domains."""
    holes: dict[str, str] = {}

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            key = f"_sum{len(holes)}_"
            holes[key] = _reduction_text(node, spelled, around)
            return Var(key)
        if isinstance(node, prim.ExpressionNode):
            args = init_args(node)
            items = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(items, args, strict=True)):
                return node
            return type(node)(*items)
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        return node

    text = _shown(visit(expr), spelled)
    for key, value in holes.items():
        text = text.replace(key, value)
    return text


def _hull(union: isl.Set) -> isl.Set:
    """One set holding ``union``, with every bound the pieces share.

    isl's polyhedral hull keeps each bound that holds for all pieces, as the
    walk's ``t <= ...`` does; the simple hull keeps only the constraints the
    pieces have in common and may drop it.
    """
    if union.n_basic_set() <= 1:
        return union
    try:
        return isl.Set.from_basic_set(union.polyhedral_hull())
    except Exception:  # noqa: BLE001 - the simple hull holds the union too
        return isl.Set.from_basic_set(union.simple_hull())


def listing(
    term: Term,
    made: Mapping[str, str] | None = None,
    title: str = "",
    roles: Mapping[str, str] | None = None,
) -> str:
    """The term a schedule compiles, as loops and statements a reader can follow.

    Each nest is a ``for`` over its loops, as the source names them, with
    the set isl keeps; each statement says where in the nest it runs, when
    that is less than the whole nest (its own conditions, then ``roles`` in
    words), and which step made it (``made``). A statement stored in pieces,
    as a row's first block is, is printed once.
    """
    made = dict(made or {})
    roles = dict(roles or {})
    lines: list[str] = []
    if title:
        lines.extend([title, ""])
    groups: list[list[Stmt]] = []
    for stmt in term.stmts:
        if (
            groups
            and groups[-1][0].inames == stmt.inames
            and groups[-1][0].order[:1] == stmt.order[:1]
        ):
            groups[-1].append(stmt)
        else:
            groups.append([stmt])
    for group in groups:
        head = group[0]
        spelled = _spelled_of(head)
        union = head.domain
        for stmt in group[1:]:
            union = union.union(stmt.domain.align_params(union.get_space()))
        nest = _hull(union.coalesce())
        loops = ", ".join(spelled.get(name, name) for name in head.inames)
        lines.append(f"for {loops} in {{{_constraints_text(nest, spelled)}}}:")
        printed: list[tuple[Stmt, isl.Set]] = []
        for stmt in group:
            if printed and (
                printed[-1][0].assignee.array == stmt.assignee.array
                and _same(printed[-1][0].assignee.indices, stmt.assignee.indices)
                and _same(printed[-1][0].expr, stmt.expr)
            ):
                printed[-1] = (
                    printed[-1][0],
                    printed[-1][1].union(
                        stmt.domain.align_params(printed[-1][1].get_space())
                    ),
                )
                continue
            printed.append((stmt, stmt.domain))
        for stmt, domain in printed:
            mine = _spelled_of(stmt)
            gist = domain.coalesce().gist(nest.align_params(domain.get_space()))
            condition = _constraints_text(gist, mine)
            role = roles.get(stmt.id)
            if condition and role:
                where = f"if {condition}: {role}"
            else:
                where = role or (f"if {condition}" if condition else "")
            cell = _shown(
                prim.Subscript(Var(stmt.assignee.array), stmt.assignee.indices)
                if stmt.assignee.indices
                else Var(stmt.assignee.array),
                mine,
            )
            lines.append(f"    {cell} = {_expr_text(stmt.expr, mine, stmt.domain)}")
            notes = []
            if where:
                notes.append(where)
            notes.append(made.get(stmt.id) or stmt.where)
            lines.append(f"        # {'; '.join(note for note in notes if note)}")
    return "\n".join(lines)


# {{{ the rows


#: The kind of a derivation step's equality row.
KIND = "derivation"

#: The kind of the row isl decides for a derivation step.
DECIDED = "derivation-decided"


@dataclass(eq=False)
class Step:
    """One derivation step, as :class:`Derived` makes its rows.

    ``kind`` is ``split``, ``running`` or ``offset``; ``words`` the
    equality's statement; ``reason`` the library fact it rests on, by name;
    ``decided`` the rows isl decides for it, each ``(statement, set)`` with
    the set of instances that would refute it, empty when it holds.
    """

    kind: str
    words: str
    reason: str
    decided: tuple[tuple[str, Any], ...] = ()
    kept: tuple[Kept, ...] = ()
    stmts: tuple[str, ...] = ()
    made: Mapping[str, str] = field(default_factory=dict)
    #: What the step's row is stated from for Lean: the blocks a split made,
    #: the walk running made (and, for offset, the walk before it).
    blocks: Blocks | None = None
    walk: Walk | None = None
    walk_before: Walk | None = None
    #: The positions in ``decided`` of the rows the step's row stated for Lean
    #: takes as given: it rests on them in the ledger, and names them.
    needs: tuple[int, ...] = ()


class Derived(Rows):
    """The rows of one derivation step: its equality, what isl decides, and the run.

    The equality ("over the reals, ...") is tested on drawn inputs of the
    terms before and after the step on the interpreter, as a math step's
    structural row is, and names the library fact it rests on; isl decides
    the step's conditions; the states the step keeps have their facts, in
    bounds, distinct writes and stored before read, decided by isl; and the
    compiled schedule is compared with the native kernel.
    """

    def __init__(self, rewritten: Rewritten, step: Step, *args: Any) -> None:
        super().__init__(rewritten, *args)
        self.step = step

    def _make(
        self, schedule: Any, arguments: Mapping[str, Any] | None
    ) -> tuple[Fact, ...]:
        from loopty.rewriting import (
            _drawn_terms,
            _schedule_name,
            compared_fact,
        )

        rewritten = self.rewritten
        step = self.step
        owner = rewritten.before.name
        agreed, detail = _drawn_terms(
            rewritten.before, rewritten.after, rewritten.array, rewritten.text
        )
        status = (
            Status.TESTED
            if agreed
            else Status.REFUTED
            if agreed is False
            else Status.ASSUMED
        )
        provenance: dict[str, Any] = {"detail": detail, "rests on": step.reason}
        theorem = cited_fact(step.kind)
        # the library fact the row applies joins the file's ledger as a claim
        # a rewrite cites does (loopty.kernel.cited_claim_facts)
        rests_on = (theorem.fact_id,) if theorem is not None else ()
        # the rows isl decides that the statement for Lean takes as given
        needed = [
            (self.identifier(f"{DECIDED}:{step.kind}:{position}"),
             step.decided[position][0])
            for position in step.needs
        ]
        rests_on = (*rests_on, *(identifier for identifier, _ in needed))
        if needed:
            provenance["needs"] = "; ".join(words for _, words in needed)
        if agreed is False:
            provenance["reason"] = (
                f"{rewritten.text}: the term after the step does not leave what the "
                f"term before it leaves in {rewritten.array}; {detail}"
            )
        elif agreed is None:
            provenance["reason"] = detail
        rows: list[Fact] = [
            Fact(
                id=self.identifier(f"{KIND}:{step.kind}"),
                kind=KIND,
                statement=step.words,
                term=DerivedRewrite(
                    source=(),
                    target=(),
                    rewritten=rewritten,
                    step=step,
                    owner=owner,
                    label=step.words,
                ),
                status=status,
                decided_by=None if status is Status.ASSUMED else "interpreter",
                provenance=provenance,
                where=self.where,
                owner=owner,
                rests_on=rests_on,
            ),
        ]
        for position, decided in enumerate(step.decided):
            words, refuting = decided[0], decided[1]
            decider = decided[2] if len(decided) > 2 else "isl"
            empty = refuting is None or refuting.is_empty()
            rows.append(
                Fact(
                    id=self.identifier(f"{DECIDED}:{step.kind}:{position}"),
                    kind=DECIDED,
                    statement=words,
                    term=None,
                    status=Status.DECIDED if empty else Status.REFUTED,
                    decided_by=decider,
                    provenance=(
                        {
                            "detail": (
                                "read off the term the step left"
                                if decider != "isl"
                                else "checked by isl when the step was taken, which "
                                "refuses the step otherwise"
                                if refuting is None
                                else "isl finds no instance that breaks it"
                            )
                        }
                        if empty
                        else {
                            "reason": f"isl finds {refuting.sample_point()}",
                        }
                    ),
                    where=self.where,
                    owner=owner,
                )
            )
        rows.extend(_state_facts(rewritten, step, owner, self.identifier))
        exactness = Fact(
            id=self.identifier(f"exactness:{rewritten.array}"),
            kind="exactness",
            statement=(
                f"after {rewritten.text}, {rewritten.array} is compared at approx "
                f"(it was {self.was})"
            ),
            term=None,
            status=Status.DECIDED,
            decided_by="type",
            provenance={"detail": f"exactness of {rewritten.array} after a math step"},
            where=self.where,
            owner=owner,
        )
        name = _schedule_name(self, self.kernel) or (
            f"{rewritten.before.name} after {rewritten.text}"
        )
        compared = compared_fact(
            self, arguments, self.compared_id, owner, self.where, name
        )
        return (*rows, exactness, compared)


# {{{ the rows, stated for Lean


#: The library fact each derivation step's row applies, by its name in lanky.known;
#: split's is Mathlib's own, Finset.sum_fiberwise_of_maps_to.
CITED = {
    "running": "running_sum_between",
    "offset": "rescaled_running_sum_between",
}


def cited_fact(kind: str) -> Any:
    """The claim of lanky.known a step's row applies, or ``None`` for this lanky."""
    name = CITED.get(kind)
    if name is None:
        return None
    try:
        import lanky.known as known
    except ImportError:  # pragma: no cover - lanky has had it since 0.4
        return None
    return getattr(known, name, None)


def _described_set(domain: isl.Set, what: str) -> isl.Set:
    """``domain``, or a copy of it with isl's own text as its description.

    The copy leaves the set the term holds as it was: only the row's
    statement reads isl's text (:func:`loopty.description.described_by_isl`).
    """
    from loopty.description import (
        Unstatable,
        describe,
        described_by_isl,
        description_of,
    )

    if description_of(domain) is not None:
        return domain
    try:
        described = described_by_isl(domain)
    except Unstatable as exc:
        raise Unstatable(f"{what}: {exc}") from None
    return describe(domain.copy(), described)


def _described_expr(expr: Any, what: str) -> Any:
    """``expr`` with every sum over a set isl computed described.

    See :func:`_described_set`.
    """
    if isinstance(expr, Reduction):
        return dataclasses.replace(
            expr,
            domain=_described_set(expr.domain, what),
            body=_described_expr(expr.body, what),
        )
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        items = tuple(_described_expr(arg, what) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        return tuple(_described_expr(item, what) for item in expr)
    return expr


def _described_term(term: Term) -> Term:
    """``term`` with every set a step built described, statement by statement."""
    stmts = tuple(
        dataclasses.replace(
            stmt,
            domain=_described_set(stmt.domain, f"where {stmt.text or stmt.id} runs"),
            expr=_described_expr(stmt.expr, f"a sum of {stmt.text or stmt.id}"),
        )
        for stmt in term.stmts
    )
    return dataclasses.replace(term, stmts=stmts)


def _real_sorts(*terms: Term) -> dict[str, Any]:
    from loopty.summands import _number_sort

    sorts: dict[str, Any] = {}
    for term in terms:
        for name, typ in (*term.params, *term.temporaries):
            sort = _number_sort(typ)
            if sort is not None:
                sorts[name] = sort
    return sorts


def _predicate(domain: isl.Set, coords: Mapping[str, Any]) -> Any:
    """That the point ``coords`` (by dimension name) is in ``domain``, described."""
    from loopty.description import description_of

    described = description_of(domain)
    dims = _dims(domain)
    return described.predicate([coords.get(name, Var(name)) for name in dims])


def _store_equation(
    claim: Any, stmt: Stmt, term: Term, renames: Mapping[str, str]
) -> Any:
    """The store equation of ``stmt``.

    ``all(A[cell] == what stmt stores for loops if where stmt runs)``.

    Each statement's cell is stored once and read after it is stored (the
    step's decided rows), so the program's arrays satisfy it.
    """
    from lanky.prelude import Int
    from lanky.terms import Comparison, Forall

    from loopty.hypotheses import substitute
    from loopty.rewriting import _stated_statement

    fresh = {loop: claim.fresh(f"{loop}_") for loop in stmt.inames}
    renamed = {old: Var(new) for old, new in renames.items()}
    guard = _predicate(stmt.domain, fresh)
    cell = prim.Subscript(
        Var(renames.get(stmt.assignee.array, stmt.assignee.array)),
        tuple(substitute(index, fresh) for index in stmt.assignee.indices),
    )
    value = substitute(substitute(_stated_statement(stmt, term), fresh), renamed)
    return Forall(
        tuple((var, Int) for var in fresh.values()),
        Comparison(cell, "==", value),
        guard,
    )


def _merged_starts(
    claim: Any, term: Term, ids: Sequence[str], renames: Mapping[str, str]
) -> Any:
    """The start pieces of a state, which store one value, as one equation.

    The equation is over the pieces' union.

    Two statements storing the same value over two sets say what one says
    over their union, which is the cell before a row's first block.
    """
    from lanky.terms import Forall

    from loopty.description import disjunction

    equations = [_store_equation(claim, term.stmt(i), term, renames) for i in ids]
    first = equations[0]
    if len(equations) == 1:
        return first
    names = [var for var, _sort in first.binders]
    guards = [first.guard]
    from loopty.hypotheses import substitute

    for other in equations[1:]:
        mapping = {
            var.name: mine
            for (var, _sort), mine in zip(other.binders, names, strict=True)
        }
        if render(substitute(other.body, mapping)) != render(first.body):
            raise IllegalRewrite(
                "the start pieces of a state store different values, which one "
                "equation does not state"
            )
        guards.append(substitute(other.guard, mapping))
    return Forall(first.binders, first.body, disjunction(guards))


def _args(walk_loops: Sequence[str], t: str, at: str, pins: Sequence[str]) -> str:
    """The arguments a script instantiates an equation over the walk's loops with."""
    out = []
    for loop in walk_loops:
        if loop == t:
            out.append(at)
        elif loop in pins:
            out.append("0")
        else:
            out.append(f"{{x:{loop}}}")
    return " ".join(out)


def _premises(equation: Any) -> str:
    """``(by omega)`` per premise the printer gives an equation, one per conjunct."""
    return " ".join(["(by omega)"] * len(_conjuncts(equation.guard)))


def _cell_text(name: str, index: Sequence[str], t: str, at: str) -> str:
    """``{x:O} {x:b} u'``: a state's cell in a script, at block ``at``."""
    items = [at if loop == t else f"{{x:{loop}}}" for loop in index]
    return f"{{x:{name}}} {' '.join(items)}".strip()


#: The block a script's lambda binds: a primed name, which no Python name is.
U = "u'"

#: The congruence that matches what the walk left with the sums over blocks:
#: a sum against a sum over the same members, each member's term in turn.
_MATCH_SUMS = (
    "repeat' (first | (with_reducible show Finset.sum _ _ = _; "
    "refine Finset.sum_congr ?_ (fun x' hx' => ?_); "
    "(ext y'; simp only [Finset.mem_filter, Finset.mem_Ico]; omega); "
    "try simp only [Finset.mem_filter, Finset.mem_Ico] at hx') | congr 1)"
)


def _guard_position(closed: Any, hypothesis: Any) -> int:
    from lanky.terms import conjuncts

    guards = [render(part) for part in conjuncts(closed.guard)]
    try:
        return guards.index(render(hypothesis))
    except ValueError:
        raise IllegalRewrite(
            "a hypothesis of the row is not one of its part's"
        ) from None


def _split_parts(rewritten: Rewritten, step: Step, owner: str, lanky: Any) -> list[Any]:
    """split's row: o's statement stores what it stored, its sums in isl's blocks."""
    from lanky.terms import Comparison

    from loopty.obligations import Claim
    from loopty.rewriting import _domain_conditions, _stated_statement

    blocks = step.blocks
    before = _described_term(rewritten.before)
    after = _described_term(rewritten.after)
    old = before.stmt(blocks.stmt)
    new = after.stmt(blocks.stmt)
    claim = Claim(after, sorts=_real_sorts(before, after))
    claim.coordinates(old.inames)
    claim.hypotheses.extend(_domain_conditions(old))
    goal = Comparison(
        _stated_statement(new, after), "==", _stated_statement(old, before)
    )
    closed = claim.close(goal)
    factor = blocks.factor
    pad = " " * len("repeat' (first | (")
    body = [
        "with_reducible show Finset.sum _ _ = _",
        "apply Eq.trans (Finset.sum_fiberwise_of_maps_to "
        f"(g := fun j' => j' / {factor}) ?maps _).symm",
        "· refine Finset.sum_congr rfl (fun y' _ => ?_)",
        "  try rw [Finset.filter_filter]",
        "  refine Finset.sum_congr ?_ (fun _ _ => rfl)",
        "  ext x'",
        "  simp only [Finset.mem_filter, Finset.mem_Ico]",
        "  omega",
        "case maps =>",
        "  intro x' hx'",
        "  simp only [Finset.mem_filter, Finset.mem_Ico] at hx' ⊢",
        "  omega) | congr 1)",
    ]
    script = "\n".join(
        ["symm", "repeat' (first | (" + body[0], *(pad + line for line in body[1:])]
    )
    return [
        lanky.Part(
            f"split_{blocks.stmt}",
            f"{rewritten.text}: {old.text or old.id} stores what it stored, its sums "
            "over the blocks isl gives",
            closed,
            lanky.Hints(script=script),
            mathlib=True,
        )
    ]


def _walk_claim(
    after: Term,
    sorts: Mapping[str, Any],
    out: Stmt,
    walk: Walk,
) -> tuple[Any, Any, Any]:
    """The claim over one instance of the output and its row's first block."""
    from loopty.obligations import Claim
    from loopty.rewriting import _domain_conditions

    claim = Claim(after, sorts=sorts)
    coords = claim.coordinates(out.inames)
    first = claim.fresh(f"{walk.t}_first")
    claim.coords.append(first)
    at_first = {name: var for name, var in zip(out.inames, coords, strict=True)}
    at_first[walk.t] = first
    first_set = _described_set(walk.first, "the cell before a row's first block")
    return claim, first, (_domain_conditions(out), _predicate(first_set, at_first))


def _running_parts(
    rewritten: Rewritten, step: Step, owner: str, lanky: Any
) -> tuple[list[Any], tuple[str, ...]]:
    """running's row: after a row's last block, a state is its start and the blocks."""
    from lanky.terms import Comparison

    from loopty.obligations import cited as citations_of
    from loopty.rewriting import _stated_statement

    walk = step.walk
    theorem = cited_fact("running")
    if theorem is None:
        raise IllegalRewrite(
            "this lanky has no running_sum_between; a newer lanky does"
        )
    if walk.empty:
        raise IllegalRewrite(
            "a row with no block is stored apart, and its statement is not stated "
            "for Lean yet"
        )
    before = _described_term(rewritten.before)
    after = _described_term(rewritten.after)
    sorts = _real_sorts(before, after)
    source = before.stmt(walk.stmts[0])
    parts = []
    for out_id in walk.stmts:
        out = after.stmt(out_id)
        claim, first, (where, first_at) = _walk_claim(after, sorts, out, walk)
        claim.hypotheses.append(theorem.term)
        equations = []
        for state in walk.states:
            start = _merged_starts(claim, after, state.start, {})
            step_eq = _store_equation(claim, after.stmt(state.step), after, {})
            claim.hypotheses.extend([start, step_eq])
            equations.append((state, start, step_eq))
        claim.hypotheses.extend(where)
        claim.hypotheses.append(first_at)
        goal = Comparison(
            _stated_statement(out, after), "==", _stated_statement(source, before)
        )
        closed = claim.close(goal)
        fact = f"{{h{_guard_position(closed, theorem.term)}}}"
        lines = []
        t = walk.t
        for k, (state, start, step_eq) in enumerate(equations):
            pins = state.pinned
            acc = _cell_text(state.name, state.indices, t, "u'")
            lines.append(
                f"have k{k} := {fact} {{x:{first.name}}} {{x:{t}}} _ "
                f"(fun u' => {acc}) _ "
                f"(by omega) (by omega) "
                f"({{h{_guard_position(closed, start)}}} "
                f"{_args(walk.loops, t, '{x:' + first.name + '}', pins)} "
                f"{_premises(start)}) "
                f"(fun u' a' b' c' => {{h{_guard_position(closed, step_eq)}}} "
                f"{_args(walk.loops, t, U, pins)} {_premises(step_eq)})"
            )
        names = " ".join(f"k{k}" for k in range(len(equations)))
        lines.append(f"beta_reduce at {names}")
        lines.append(f"rw [{', '.join(names.split())}]")
        lines.append("try simp only [zero_add]")
        lines.append(_MATCH_SUMS)
        guards = [render(part) for part in _conjuncts(closed.guard)]
        parts.append(
            lanky.Part(
                f"running_{out_id}",
                f"{rewritten.text}: {out.text or out.id} after its row's last block "
                "stores what it stored",
                closed,
                lanky.Hints(script="\n".join(lines)),
                mathlib=True,
                **citations_of(guards, (theorem,)),
            )
        )
    return parts, (theorem.fact_id,)


def _conjuncts(prop: Any) -> tuple[Any, ...]:
    from lanky.terms import conjuncts

    return conjuncts(prop)


def _offset_parts(
    rewritten: Rewritten, step: Step, owner: str, lanky: Any
) -> tuple[list[Any], tuple[str, ...]]:
    """offset's row: o is unchanged, the states kept at exp(-m), whatever m holds."""
    from lanky.terms import Comparison

    from loopty.obligations import cited as citations_of
    from loopty.rewriting import _stated_statement

    walk = step.walk
    old_walk = step.walk_before
    theorem = cited_fact("offset")
    if theorem is None:
        raise IllegalRewrite(
            "this lanky has no rescaled_running_sum_between; a newer lanky does"
        )
    if walk.empty:
        raise IllegalRewrite(
            "a row with no block is stored apart, and its statement is not stated "
            "for Lean yet"
        )
    if walk.read_as != "ratio":
        raise IllegalRewrite(
            "an output read through a log takes the offset out as + m, which is "
            "not stated for Lean yet"
        )
    before = _described_term(rewritten.before)
    after = _described_term(rewritten.after)
    sorts = _real_sorts(before, after)
    offset = walk.offset
    parts = []
    for out_id in walk.stmts:
        out = after.stmt(out_id)
        claim, first, (where, first_at) = _walk_claim(after, sorts, out, walk)
        renames = {
            state.name: claim.fresh(f"{state.name}_before").name
            for state in old_walk.states
        }
        for old_name, new_name in renames.items():
            if old_name in sorts:
                claim.sorts[new_name] = sorts[old_name]
        claim.hypotheses.append(theorem.term)
        olds = []
        for state in old_walk.states:
            start = _merged_starts(claim, before, state.start, renames)
            step_eq = _store_equation(claim, before.stmt(state.step), before, renames)
            claim.hypotheses.extend([start, step_eq])
            olds.append((start, step_eq))
        m_start = None
        if not any(isinstance(node, Reduction) for node in _walked(offset.start_value)):
            m_start = _merged_starts(claim, after, offset.start, {})
            claim.hypotheses.append(m_start)
        weights_eq = None
        weights_stmt = None
        if walk.weights_stmt is not None:
            weights_stmt = after.stmt(walk.weights_stmt)
            weights_eq = _store_equation(claim, weights_stmt, after, {})
            claim.hypotheses.append(weights_eq)
        rescale_eq = None
        if walk.rescale_stmt is not None:
            rescale_eq = _store_equation(
                claim, after.stmt(walk.rescale_stmt), after, {}
            )
            claim.hypotheses.append(rescale_eq)
        news = []
        for state in walk.states:
            start = _merged_starts(claim, after, state.start, {})
            step_eq = _store_equation(claim, after.stmt(state.step), after, {})
            claim.hypotheses.extend([start, step_eq])
            news.append((start, step_eq))
        claim.hypotheses.extend(where)
        claim.hypotheses.append(first_at)
        source = before.stmt(out_id)
        goal = Comparison(
            _stated_statement(out, after),
            "==",
            _renamed_arrays(_stated_statement(source, before), renames),
        )
        closed = claim.close(goal)
        fact = f"{{h{_guard_position(closed, theorem.term)}}}"
        t = walk.t
        f = "{x:" + first.name + "}"
        m = offset.name

        def m_at(at: str) -> str:
            return _cell_text(m, offset.indices, t, at)

        lines = []
        for k, (state, old_state, (a_start, a_step), (b_start, b_step)) in enumerate(
            zip(walk.states, old_walk.states, news, olds, strict=True)
        ):
            pins = state.pinned
            old_pins = old_state.pinned
            a_loops = after.stmt(state.step).inames
            b_loops = before.stmt(old_state.step).inames
            m_loops = after.stmt(offset.step).inames
            kept = _cell_text(state.name, state.indices, t, "u'")
            acc = _cell_text(renames[old_state.name], old_state.indices, t, "u'")
            starts = [
                f"{{h{_guard_position(closed, a_start)}}} "
                f"{_args(a_loops, t, f, pins)} {_premises(a_start)}",
                f"{{h{_guard_position(closed, b_start)}}} "
                f"{_args(b_loops, t, f, old_pins)} {_premises(b_start)}",
            ]
            if m_start is not None:
                starts.append(
                    f"{{h{_guard_position(closed, m_start)}}} "
                    f"{_args(m_loops, t, f, offset.pinned)} {_premises(m_start)}"
                )
            start_proof = (
                f"(by beta_reduce; rw [{', '.join(starts)}]; "
                "first | simp | (rw [← Real.exp_add]; simp) | "
                "(simp only [sub_eq_add_neg, neg_mul, one_mul, Real.exp_add, "
                "Real.exp_neg]; ring) | (simp only [sub_eq_add_neg, neg_mul, one_mul, "
                "Real.exp_add, Real.exp_neg]; field_simp))"
            )
            step_rws = [
                f"{{h{_guard_position(closed, a_step)}}} "
                f"{_args(a_loops, t, U, pins)} {_premises(a_step)}",
            ]
            if rescale_eq is not None:
                a_res_loops = after.stmt(walk.rescale_stmt).inames
                step_rws.append(
                    f"{{h{_guard_position(closed, rescale_eq)}}} "
                    f"{_args(a_res_loops, t, U, offset.pinned)} "
                    f"{_premises(rescale_eq)}"
                )
            step_rws.append("Finset.mul_sum")
            if weights_eq is not None and weights_stmt is not None:
                if len(weights_stmt.inames) > len(walk.loops_without_rest):
                    p_args = _args(walk.loops_without_rest, t, U, ())
                    inner_rw = (
                        "simp only [Finset.mem_filter, Finset.mem_Ico] at hj'; "
                        f"rw [{{h{_guard_position(closed, weights_eq)}}} "
                        f"{p_args} j' {_premises(weights_eq)}]; "
                    )
                    binder_arg = "j' hj'"
                else:
                    step_rws.insert(
                        -1,
                        f"{{h{_guard_position(closed, weights_eq)}}} "
                        f"{_args(weights_stmt.inames, t, U, offset.pinned)} "
                        f"{_premises(weights_eq)}",
                    )
                    inner_rw = ""
                    binder_arg = "j' _"
            else:
                inner_rw = ""
                binder_arg = "j' _"
            lines.append(
                f"have k{k} := {fact} {f} {{x:{t}}} (fun u' => {acc}) "
                f"(fun u' => {kept}) (fun u' => Real.exp (-({m_at(U)}))) "
                f"(fun u' => Real.exp ({m_at(U)} - {m_at(f'({U} + 1)')})) _ "
                f"(by omega) (by omega) {start_proof} "
                f"(fun u' a' b' c' => {{h{_guard_position(closed, b_step)}}} "
                f"{_args(b_loops, t, U, old_pins)} {_premises(b_step)}) "
                "(fun u' a' b' c' => by beta_reduce; rw [← Real.exp_add]; "
                "congr 1; ring) "
                "(fun u' a' b' c' => by beta_reduce; "
                f"rw [{', '.join(step_rws)}]; "
                f"congr 1; refine Finset.sum_congr rfl (fun {binder_arg} => ?_); "
                f"{inner_rw}"
                "simp only [sub_eq_add_neg, neg_mul, one_mul, Real.exp_add, "
                "Real.exp_neg]; "
                "ring)"
            )
        names = " ".join(f"k{k}" for k in range(len(news)))
        lines.append(f"beta_reduce at {names}")
        lines.append(f"rw [{', '.join(names.split())}]")
        lines.append("rw [mul_div_mul_left _ _ (Real.exp_ne_zero _)]")
        guards = [render(part) for part in _conjuncts(closed.guard)]
        parts.append(
            lanky.Part(
                f"offset_{out_id}",
                f"{rewritten.text}: {out.text or out.id} after its row's last block "
                "stores what it stored before the offset",
                closed,
                lanky.Hints(script="\n".join(lines)),
                mathlib=True,
                **citations_of(guards, (theorem,)),
            )
        )
    return parts, (theorem.fact_id,)


def _renamed_arrays(expr: Any, renames: Mapping[str, str]) -> Any:
    from loopty.hypotheses import substitute

    return substitute(expr, {old: Var(new) for old, new in renames.items()})


@dataclass(frozen=True, eq=False)
class DerivedRewrite(RewriteTerm):
    """A derivation step's equality as the claim of its row, for Lean.

    One part per piece of the output's statement the step left: for every
    instance of it (and, after ``running``, its row's first block), what it
    stores after the step equals what it stored before, over the reals. The
    hypotheses are the program's own store equations, each statement's
    ``all(A[cell] == what it stores for its loops if where it runs)``, and,
    for ``running`` and ``offset``, the library fact the row applies,
    restated as proved (``running_sum_between``,
    ``rescaled_running_sum_between``); ``split`` regroups by Mathlib's
    ``Finset.sum_fiberwise_of_maps_to``. The step writes the part's script
    (:attr:`lanky.obligations.Hints.script`): the fact applied once per
    state, its premises the store equations at the row, and the blocks'
    conditions matched by ``omega``. Nothing unfolds a recurrence. Lean
    checks the script, so a wrong set from isl leaves the row unproved and
    never proves it wrongly.
    """

    rewritten: Any = None
    step: Any = None
    owner: str = ""
    label: str = ""

    def lean_obligation(self) -> Any:
        from loopty.description import Unstatable
        from loopty.obligations import _declined, _lanky_obligations, _obligation

        lanky = _lanky_obligations()
        if "script" not in getattr(lanky.Hints, "__dataclass_fields__", {}):
            return _declined("this lanky takes no script on a part; a newer lanky does")
        try:
            if self.step.kind == "split":
                parts = _split_parts(self.rewritten, self.step, self.owner, lanky)
                rests: tuple[str, ...] = ()
            elif self.step.kind == "running":
                parts, rests = _running_parts(
                    self.rewritten, self.step, self.owner, lanky
                )
            elif self.step.kind == "offset":
                parts, rests = _offset_parts(
                    self.rewritten, self.step, self.owner, lanky
                )
            else:
                return _declined(f"a {self.step.kind} step is not stated for Lean")
        except (Unstatable, IllegalRewrite, ValueError) as exc:
            return _declined(str(exc))
        return _obligation(parts, rests_on=rests, decider="")

    def __str__(self) -> str:
        return self.label


# }}}


def _state_facts(
    rewritten: Rewritten, step: Step, owner: str, identifier: Any
) -> list[Fact]:
    """The states' facts: in bounds, distinct writes and stored before read, by isl."""
    if not step.kept:
        return []
    from loopty.oracle import IslOracle
    from loopty.typing import (
        in_bounds_facts,
        kernel_definedness_facts,
        write_disjointness_facts,
    )

    after = rewritten.after
    view = dataclasses.replace(
        after, params=(*after.params, *after.temporaries), temporaries=()
    )
    arrays = {kept.name for kept in step.kept}
    stmts = set(step.stmts)
    found: list[Fact] = []
    for fact in in_bounds_facts(view, owner):
        statement = fact.provenance.get("statement")
        access = str(fact.provenance.get("access", ""))
        if statement in stmts and access.split("[", 1)[0] in arrays:
            found.append(fact)
    for fact in write_disjointness_facts(view, owner):
        if fact.provenance.get("statement") in stmts:
            stored = fact.provenance.get("array")
            if stored is None or stored in arrays:
                found.append(fact)
    for fact in kernel_definedness_facts(view, owner):
        if fact.provenance.get("array") in arrays:
            found.append(fact)
    oracle = IslOracle()
    out = []
    for k, fact in enumerate(found):
        fact = dataclasses.replace(fact, id=identifier(f"state:{fact.kind}:{k}"))
        try:
            if oracle.can_establish(fact):
                fact = oracle.establish(fact) or fact
        except Exception:  # noqa: BLE001 - a fact isl cannot answer stays assumed
            pass
        out.append(fact)
    return out


# }}}
