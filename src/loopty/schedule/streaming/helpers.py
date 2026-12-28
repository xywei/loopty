"""Core streaming data types, ISL/expression helpers, and block-sum splitting."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
from lanky.ir import Add, Call, Comparison, FloorDiv, Product, Subscript, Var
from lanky.terms import init_args, render

from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    EXPR_NODE_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import (
    ArrType,
    Difference,
    Reduction,
    Stmt,
    Term,
    _shared,
    numbered,
    own_places,
    sequenced,
)
from loopty.verify.rewriting import IllegalRewrite


class IllegalStreaming(IllegalRewrite):
    """A split, running or offset step that cannot show what it owes, refused."""


class RunningMax:
    """The offset ``offset(..., by=running_max)`` takes: the running maximum."""

    def __repr__(self) -> str:
        return "running_max"


#: The running maximum, as :meth:`loopty.schedule.Schedule.offset` takes it.
running_max = RunningMax()


def _dims(domain: isl.Set) -> list[str]:
    return list(domain.get_var_names(isl.dim_type.set))


def _params(domain: isl.Set) -> list[str]:
    return list(domain.get_var_names(isl.dim_type.param))


def _over(domain: isl.Set, names: Sequence[str]) -> isl.Set:
    """``domain`` over exactly ``names``, in that order."""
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
    """The constraints of a set on its loops, as isl writes them, by the source's..."""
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


def _walked(expr: Any) -> list[Any]:
    """Every node of ``expr``, reductions' bodies included, outermost first."""
    out: list[Any] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, Reduction):
            stack.append(node.body)
        elif isinstance(node, EXPR_NODE_TYPES):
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
        if isinstance(node, EXPR_NODE_TYPES):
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
        if isinstance(node, VAR_TYPES):
            if node.name not in bound:
                found.add(node.name)
            return
        if isinstance(node, EXPR_NODE_TYPES):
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
        if isinstance(node, SUBSCRIPT_TYPES)
        and isinstance(node.aggregate, VAR_TYPES)
    }


def _replaced(expr: Any, old: Any, new: Any) -> Any:
    """``expr`` with the node ``old`` (by identity) replaced by ``new``."""
    if expr is old:
        return new
    if isinstance(expr, Reduction):
        body = _replaced(expr.body, old, new)
        return expr if body is expr.body else dataclasses.replace(expr, body=body)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        items = tuple(_replaced(arg, old, new) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        items = tuple(_replaced(item, old, new) for item in expr)
        return expr if all(a is b for a, b in zip(items, expr, strict=True)) else items
    return expr


def _replanted(
    term: Term, old: Sequence[str], inside: Sequence[Stmt], apart: Sequence[Stmt] = ()
) -> tuple[Stmt, ...]:
    """The statements of ``term`` with new ones where those named ``old`` ran.

    ``inside`` goes into the loops around the old statements, after what ran before
    them there and before what ran after them. ``apart`` gets a nest of its own after
    those loops, and so does each later statement that uses what ``apart`` computes.
    The orders of ``inside`` and of ``apart`` say what comes first among themselves.
    """
    gone = [stmt for stmt in term.stmts if stmt.id in old]
    others = [stmt for stmt in term.stmts if stmt.id not in old]
    places = {other.id: own_places(other) for other in others}
    first = min(gone, key=_order_of)
    base, last = _order_of(first), max(map(_order_of, gone))
    planted = sequenced(inside)
    shared = min(_shared(first.inames, made.inames) for made in planted)
    here = {made.order[:shared] for made in planted}
    assert len(here) == 1, "the new statements are in one nest"
    # A nest of the whole term: its number, then what runs in the loops shared (0),
    # in the nest apart (1) or after it (2).
    for place in places.values():
        place[0] = (*place[0], 0)
    for other in others:
        at = _order_of(other)
        if at[: shared + 1] == base[: shared + 1] and (
            other.inames[:shared] == first.inames[:shared]
        ):
            places[other.id][shared] += (-1, 0) if at < base else (1, 0)
    for made in planted:
        places[made.id] = [
            *((number,) for number in base[:shared]),
            (base[shared],),
            *((number,) for number in made.order[shared + 1 :]),
        ]
        places[made.id][0] += (0,)
        places[made.id][shared] += (0, made.order[shared])
    if apart:
        for made in sequenced(apart):
            places[made.id] = [
                (base[0], 1, 0, made.order[0]),
                *((number,) for number in made.order[1:]),
            ]
        stored, read = _touched(apart)
        for other in sorted(others, key=_order_of):
            if _order_of(other)[0] != base[0] or _order_of(other) < last:
                continue
            stores, reads = _touched([other])
            if (stores | reads) & stored or stores & read:
                places[other.id][0] = (base[0], 2, *places[other.id][0][2:])
                stored |= stores
                read |= reads
    stmts = [*others, *inside, *apart]
    return tuple(
        sorted(numbered(stmts, [places[s.id] for s in stmts]), key=lambda s: s.order)
    )


def _order_of(stmt: Stmt) -> tuple[Any, ...]:
    return tuple(at for (at,) in own_places(stmt))


def _touched(stmts: Sequence[Stmt]) -> tuple[set[str], set[str]]:
    """The arrays that ``stmts`` store, and those that they read."""
    from loopty.ir.trace import accesses_in

    stored = {stmt.assignee.array for stmt in stmts}
    read = {
        access.array
        for stmt in stmts
        for part in (stmt.expr, stmt.assignee.indices, stmt.guard)
        if part is not None
        for access in accesses_in(part)
    }
    return stored, read


def _taken(term: Term) -> set[str]:
    from loopty.verify.rewriting import _taken as taken

    return taken(term)


def _fresh(stem: str, taken: set[str]) -> str:
    from loopty.verify.rewriting import _fresh_name

    return _fresh_name(stem, taken)


def _sum_spelled(term: Term) -> dict[str, str]:
    """A sum's binder in the term, by the name the source gives it."""
    from loopty.ir.handles import binders_of

    out: dict[str, str] = {}
    for binder in binders_of(term):
        if binder.sum:
            out.setdefault(binder.name, binder.binder)
    return out


def _dense_arr(axes: Sequence[Any], dtype: Any) -> ArrType:
    """Build a non-ragged :class:`ArrType` over ``axes``."""
    shape = tuple(axes)
    return ArrType(axes=shape, dtype=dtype, ragged=(False,) * len(shape))


def _union_hull(first: isl.Set, second: isl.Set) -> isl.Set:
    """Align, union, coalesce, and simplify to simple hull when exact."""
    u = (
        first.align_params(second.get_space())
        .union(second.align_params(first.get_space()))
        .coalesce()
    )
    hull = isl.Set.from_basic_set(u.simple_hull())
    return hull if hull.is_subset(u) else u


def _sub(name: str, indices: Sequence[Any]) -> Subscript:
    return Subscript(Var(name), tuple(indices))


def _minus(first: Any, second: Any) -> Any:
    """``first - second`` as a kernel's body writes it (:class:`Difference`)."""
    return Difference((first, Product((-1, second))))


def _exp(arg: Any) -> Any:
    return Call(Var("exp"), (arg,))


def _is_exp(node: Any) -> bool:
    return (
        isinstance(node, CALL_TYPES)
        and isinstance(node.function, VAR_TYPES)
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
    if isinstance(expr, PRODUCT_TYPES):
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
    return Product(tuple(factors))


def _joined_spelled(names: Sequence[str], spelled: Mapping[str, str]) -> str:
    return ", ".join(spelled.get(name, name) for name in names)


def _same(first: Any, second: Any) -> bool:
    from loopty.verify.hypotheses import structural_key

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
    from loopty.verify.hypotheses import substitute

    renamed = {old: Var(new) for old, new in spelled.items() if old != new}
    try:
        return render(substitute(expr, renamed) if renamed else expr)
    except Exception:  # noqa: BLE001 - words, never a failure
        return str(expr)


#: Where each statement a walk is made of runs, in the words a message names it by.
BEFORE_FIRST = "the cell before the row's first block"


EACH_BLOCK = "each block of the row, after the one before"


AFTER_LAST = "after the row's last block"


#: The first block's copy of the running maximum, by the name offset keeps it under.
FIRST_BLOCK = "the row's first block, whose largest is {keep}'s start"


@dataclass(frozen=True)
class State:
    """A running state: an array, one cell per block, and the statements storing it."""

    name: str
    indices: tuple[str, ...]
    start: tuple[str, ...]
    step: str
    start_value: Any
    body: Any
    pinned: tuple[str, ...] = ()
    #: The ids of the statements that copy the start at the row's first block,
    copies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Walk:
    """The walk :func:`running_term` made: one loop over the blocks, inside the rows."""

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


@dataclass(frozen=True)
class SplitReduce:
    """The two-stage parallel split-reduction :func:`split_reduce_term` produced."""

    array: str
    parts: int
    p: str
    q: str
    rows: tuple[str, ...]
    rest: tuple[str, ...]
    stage2_rows: tuple[str, ...]
    stage2_rest: tuple[str, ...]
    stage2_p: str
    partial_names: tuple[str, ...]
    offset_partial: str | None
    merge_temp: str | None
    stage1_stmts: tuple[str, ...]
    stage2_stmts: tuple[str, ...]
    stage1_cut_array: str
    has_sink: bool
    read_as: str
    slice_blocks: isl.Set
    has_slice: isl.Set
    walk: Walk
    made: tuple[tuple[str, str], ...] = ()


def split_sums(
    term: Term, array: str, spelled: str, factor: int, text: str
) -> tuple[Term, Blocks]:
    """``term`` with each sum over ``spelled`` in ``array``'s statement in blocks."""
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
            clause=Comparison(FloorDiv(Var(j), factor), "==", Var(t)),
            dtype=reduction.dtype,
        )
        outer = Reduction(
            "sum",
            (t,),
            blocks,
            inner,
            reduction.exactness,
            dtype=reduction.dtype,
        )
        expr = _replaced(expr, reduction, outer)
    stmts = tuple(
        dataclasses.replace(other, expr=expr) if other.id == stmt.id else other
        for other in term.stmts
    )
    after = _describe_if_statable_term(dataclasses.replace(term, stmts=stmts))
    return after, Blocks(stmt.id, array, spelled, t, tuple(keys), factor)


def _addends(expr: Any, targets: Sequence[Reduction]) -> tuple[dict[int, Any], Any]:
    """What each target sum has added beside it, and ``expr`` without those terms."""
    ids = {id(target) for target in targets}
    addends: dict[int, Any] = {id(target): None for target in targets}

    def contains(node: Any) -> bool:
        return any(id(found) in ids for found in _walked(node))

    def visit(node: Any) -> Any:
        if isinstance(node, Reduction):
            return node
        if isinstance(node, ADD_TYPES) and not isinstance(node, Difference):
            children = list(node.children)
            mine = [child for child in children if id(child) in ids]
            if mine:
                others = [child for child in children if id(child) not in ids]
                if any(contains(other) for other in others):
                    others = [visit(other) for other in others]
                    return type(node)(tuple([*mine, *others]))
                if others:
                    addends[id(mine[0])] = (
                        others[0] if len(others) == 1 else Add(tuple(others))
                    )
                return mine[0] if len(mine) == 1 else Add(tuple(mine))
        if isinstance(node, EXPR_NODE_TYPES):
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
    from loopty.verify.rewriting import _extent

    return _extent(loop, stmt, term, {})


def _block_extent(blocks: isl.Set, t: str) -> Any:
    """How many cells a state needs along ``t``: past the largest block, plus one."""
    from loopty.verify.isl_bridge import find_dim_by_name, pw_aff_to_expr

    position = find_dim_by_name(blocks, isl.dim_type.set, t)
    largest = blocks.dim_max(position)
    pieces = largest.get_pieces()
    if len(pieces) == 1:
        from loopty.ir.expr import loopty_from_pymbolic

        expr = loopty_from_pymbolic(pw_aff_to_expr(largest))
        return Add((expr, 2))
    return None


def _pinned(domain: isl.Set, pins: Sequence[str]) -> isl.Set | None:
    """``domain`` at the first value of each loop of ``pins``, or ``None``."""
    if not pins:
        return domain
    pinned = _constrained(domain, " and ".join(f"{pin} = 0" for pin in pins))
    names = [name for name in _dims(domain) if name not in pins]
    if not _over(pinned, names).is_equal(_over(domain, names)):
        return None
    return pinned


def _resolve_dtype(dtype: Any, text: str) -> Any:
    """Validate an explicit accumulator/state dtype."""
    from loopty.ir.contract import compiled_storage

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
                isinstance(node, SUBSCRIPT_TYPES)
                and isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name == array
            ):
                indices = (
                    node.index if isinstance(node.index, tuple) else (node.index,)
                )
                for axis, idx in enumerate(indices):
                    if isinstance(idx, VAR_TYPES) and idx.name == binder:
                        if arrtype.domain is None and axis < len(arrtype.axes):
                            return arrtype.axes[axis]
                        if arrtype.domain is not None and axis < arrtype.domain.ndim:
                            return arrtype.domain.box()[axis]
    from loopty.verify.isl_bridge import find_dim_by_name, pw_aff_to_expr

    position = find_dim_by_name(domain, isl.dim_type.set, binder)
    if position >= 0:
        largest = domain.dim_max(position)
        pieces = largest.get_pieces()
        if len(pieces) == 1:
            from loopty.ir.expr import loopty_from_pymbolic

            return Add((loopty_from_pymbolic(pw_aff_to_expr(largest)), 1))
    return None


def _condition_at(
    stmt: Stmt, renamed: Mapping[str, Any], loops: Sequence[str] | None = None
) -> dict[str, Any]:
    """The condition of ``stmt`` for a copy of it in other loops, for ``replace``.

    ``renamed`` has the variable for each loop with a new name, and ``loops`` are
    those of the copy where they are not the renamed ones.
    """
    from loopty.verify.hypotheses import substitute

    names = {old: new.name for old, new in renamed.items()}
    path = []
    for asked, at in stmt.path:
        at = _rename_set_dims(at, names)
        path.append(
            (substitute(asked, renamed), at if loops is None else _over(at, loops))
        )
    return {"guard": substitute(stmt.guard, renamed), "path": tuple(path)}


def _rename_set_dims(domain: isl.Set, mapping: Mapping[str, str]) -> isl.Set:
    """Rename set dimensions of ``domain`` according to ``mapping``."""
    out = domain
    for old, new in mapping.items():
        pos = out.find_dim_by_name(isl.dim_type.set, old)
        if pos >= 0:
            out = out.set_dim_name(isl.dim_type.set, pos, new)
    return out


def _describe_if_statable_set(domain: isl.Set) -> isl.Set:
    """Attach isl's verified description when statable; leave untouched otherwise."""
    from loopty.ir.description import (
        Unstatable,
        describe,
        described_by_isl,
        description_of,
    )

    if description_of(domain) is not None:
        return domain
    try:
        described = described_by_isl(domain)
    except Unstatable:
        return domain
    return describe(domain.copy(), described)


def _describe_if_statable_expr(expr: Any) -> Any:
    """``expr`` with every reduction's computed domain described when statable."""
    if isinstance(expr, Reduction):
        outer = (
            None
            if expr.outer is None
            else _describe_if_statable_set(expr.outer)
        )
        return dataclasses.replace(
            expr,
            domain=_describe_if_statable_set(expr.domain),
            outer=outer,
            body=_describe_if_statable_expr(expr.body),
        )
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        items = tuple(_describe_if_statable_expr(arg) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        return tuple(_describe_if_statable_expr(item) for item in expr)
    return expr


def _describe_if_statable_term(term: Term) -> Term:
    """Attach verified isl descriptions to computed domains in ``term`` (#830)."""
    stmts = tuple(
        dataclasses.replace(
            stmt,
            domain=_describe_if_statable_set(stmt.domain),
            loop_domain=(
                None
                if stmt.loop_domain is None
                else _describe_if_statable_set(stmt.loop_domain)
            ),
            expr=_describe_if_statable_expr(stmt.expr),
        )
        for stmt in term.stmts
    )
    return dataclasses.replace(term, stmts=stmts)
