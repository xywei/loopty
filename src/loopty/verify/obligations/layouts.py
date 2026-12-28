"""Rewritten and declared layout obligations and radix induction hints."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.ir import (
    FloorDiv as _lanky_FloorDiv,
)
from lanky.ir import (
    Product as _lanky_Product,
)
from lanky.ir import (
    Remainder as _lanky_Remainder,
)
from lanky.prelude import Int
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    LogicalOr,
    Var,
    conjuncts,
    render,
)

from loopty.ir.description import Unstatable, conjunction, disjunction
from loopty.ir.term import Stmt, Term

from .casts import plain
from .claim import Claim, _described, _equal, _lanky_obligations, _renamed, _said
from .core import _counterexample, _declined, _obligation, _point
from .hints import _aff_term, _set_term
from .ordering import _both


def _lean_name(text: str) -> str:
    """``scan_flat_2_S0``: an id as a part's name, which Lean reads."""

    return re.sub(r"\W", "_", text)


def row_starts_obligation(
    term: Term,
    offsets: str,
    counts: str,
    rows: Any,
    stmts: Sequence[Stmt],
    verdict: Any,
) -> Any:
    """A layout fact decided by the row starts, stated for Lean: the induction step."""
    from lanky.terms import Subscript

    lanky = _lanky_obligations()
    parts = []
    try:
        for stmt in stmts:
            claim = Claim(term)
            coords = claim.coordinates(stmt.inames)
            domain = _described(stmt.domain, f"the loops of {_said(term, stmt.id)}")
            claim.hypotheses.append(domain.predicate(coords))
            q = claim.fresh("q")
            off, cnt = Var(offsets), Var(counts)
            start = Comparison(Subscript(off, 0), "==", 0)
            step = Forall(
                ((q, Int),),
                Comparison(
                    Subscript(off, q),
                    "==",
                    Subscript(off, q - 1) + Subscript(cnt, q - 1),
                ),
                LogicalAnd((Comparison(1, "<=", q), Comparison(q, "<=", rows))),
            )
            claim.hypotheses += [start, step]
            (cell,) = stmt.assignee.indices
            at = _renamed(plain(cell), stmt.inames, coords)
            value = _renamed(plain(stmt.expr), stmt.inames, coords)
            goal = Comparison(value, "==", Subscript(off, at))
            closed = claim.close(goal)
            guard = [render(part) for part in conjuncts(closed.guard)]
            hints = lanky.Hints(
                instances=(lanky.Instance(guard.index(render(step)), (at,)),)
            )
            label = (
                f"{_said(term, stmt.id)} stores into {offsets}[{render(cell)}] the "
                "value it "
                f"holds, where {offsets} starts at 0 and steps by {counts}"
            )
            parts.append(
                lanky.Part(f"{_lean_name(stmt.id)}_keeps", label, closed, hints)
            )
    except (Unstatable, ValueError) as exc:
        return _declined(str(exc))
    return _obligation(parts, refuted=verdict.ok is False)


def merged_obligation(questions: Sequence[tuple[str, Any]], verdict: Any) -> Any:
    """One obligation of several questions' parts, each named by its statement."""
    lanky = _lanky_obligations()
    parts = []
    for name, question in questions:
        obligation = question.lean_obligation()
        if obligation.declined:
            return _declined(f"{name}: {obligation.declined}")
        for part in obligation.parts:
            parts.append(
                lanky.Part(
                    f"{_lean_name(name)}_{part.name}",
                    f"{name}: {part.label}",
                    part.term,
                    part.hints,
                )
            )
    return _obligation(parts, refuted=verdict.ok is False)


def _layout_claim(layout: Any, *others: Any) -> Claim:
    """A claim over a layout's cells: its sizes are not negative."""
    sizes: set[str] = set()
    for one in (layout, *others):
        sizes |= set(one.size_names())
    return Claim(None, sizes=frozenset(sizes))


def _piece_place(claim: Claim, piece: Any, tag: str = "") -> list[Any]:
    """Coordinates for a cell of ``piece``, in its cells: a hypothesis."""
    coords = claim.coordinates(piece.names, tag)
    cells = _described(piece.cells, f"the cells of {piece.label}")
    claim.hypotheses.append(cells.predicate(coords))
    return coords


def _address(piece: Any, coords: Sequence[Any], written: bool = False) -> Any:
    """The address ``piece`` stores the cell ``coords`` at."""
    from loopty.ir.layout import components

    address = piece.address
    if written and getattr(piece, "written", None) is not None:
        address = piece.written

    return tuple(_renamed(plain(a), piece.names, coords) for a in components(address))


def _in_buffer(layout: Any, address: Any) -> Any:
    """``0 <= address < k``: an address of the layout's buffer, ``Fin[k]``."""
    if not layout.polynomial:
        buffer = _described(layout.addresses(), "the addresses of the buffer")
        return buffer.predicate(address)
    from loopty.ir.layout import components

    return conjunction([
        part for a, extent in zip(address, components(layout.buffer), strict=True)
        for part in (Comparison(0, "<=", a), Comparison(a, "<", plain(extent)))
    ])


def _is_one(term: Any) -> bool:
    return isinstance(term, int) and not isinstance(term, bool) and term == 1


def _multiplies() -> bool:
    """Whether lanky takes the hints of arithmetic where unknowns multiply."""
    lanky = _lanky_obligations()
    fields = getattr(lanky.Hints, "__dataclass_fields__", {})
    return hasattr(lanky, "Product") and "ring" in fields


def _ring() -> Any:
    """The hint that multiplies the arithmetic out, where lanky takes it."""
    lanky = _lanky_obligations()
    return lanky.Hints(ring=True) if _multiplies() else lanky.Hints()


def _product_of(factors: Sequence[Any]) -> Any:
    """``a * b * c``, nested from the left, as a stride is."""
    out = factors[0]
    for factor in factors[1:]:
        out = _lanky_Product((out, factor))
    return out


def _stride_products(levels: Sequence[Any]) -> list[Any]:
    """Every stride that is a product of extents is not negative: ``0 ≤ n * n``."""
    lanky = _lanky_obligations()
    out = []
    for before, level in zip(levels, levels[1:]):
        if not _is_one(before.stride):
            out.append(lanky.Product(before.stride, before.extent))
    return out


def _digit_products(levels: Sequence[Any], cell: Mapping[str, Any]) -> list[Any]:
    """Each digit's term between ``0`` and the next stride less its own."""
    lanky = _lanky_obligations()
    out = []
    for level in levels:
        if _is_one(level.stride):
            continue
        digit = cell[level.name]
        out.append(lanky.Product(level.stride, digit))
        out.append(lanky.Product(level.stride, level.extent - 1 - digit))
    return out


def _radix_bounds_hints(layout: Any, coords: Sequence[Any]) -> Any:
    """The steps of a mixed radix's in-bounds part (see above)."""
    lanky = _lanky_obligations()
    levels = layout.radix()
    if levels is None or not _multiplies():
        return _ring()
    cell = dict(zip(layout.pieces[0].names, coords, strict=True))
    return lanky.Hints(
        products=(*_stride_products(levels), *_digit_products(levels, cell)),
        ring=True,
    )


def _radix_injective_hints(
    layout: Any, one: Sequence[Any], other: Sequence[Any]
) -> Any:
    """The steps of a mixed radix's one-for-one part, split from the outermost digit."""
    lanky = _lanky_obligations()
    levels = layout.radix()
    if levels is None or not _multiplies():
        return _ring()
    names = layout.pieces[0].names
    c = dict(zip(names, one, strict=True))
    d = dict(zip(names, other, strict=True))
    products = [
        *_stride_products(levels),
        *_digit_products(levels, c),
        *_digit_products(levels, d),
    ]
    cases: list[Any] = []
    equal: list[Any] = []
    for level in reversed(levels[1:]):
        x, y = c[level.name], d[level.name]
        cases.append(conjunction([*equal, Comparison(x, "<", y)]))
        cases.append(conjunction([*equal, Comparison(y, "<", x)]))
        equal.append(Comparison(x, "==", y))
        stride = level.stride
        products += [
            lanky.Product(stride, y - x - 1, in_cases=True),
            lanky.Product(stride, x - y - 1, in_cases=True),
            lanky.Product(stride, x - y, in_cases=True),
            lanky.Product(stride, y - x, in_cases=True),
        ]
    splits = ()
    if cases:
        cases.append(conjunction(equal))
        splits = (disjunction(cases),)
    return lanky.Hints(products=tuple(products), splits=splits, ring=True)


def _radix_onto_hints(layout: Any, address: Any) -> Any:
    """The steps of a mixed radix's onto part: the digits by division, the witness."""
    lanky = _lanky_obligations()
    levels = layout.radix()
    if levels is None or not _multiplies():
        return _ring()
    quotients: list[Any] = [address]
    for level in levels[:-1]:
        quotients.append(_lanky_FloorDiv(quotients[-1], level.extent))
    digits = {
        level.name: _lanky_Remainder(quotients[d], level.extent)
        for d, level in enumerate(levels[:-1])
    }
    top = levels[-1]
    digits[top.name] = quotients[-1]
    witness = tuple(digits[name] for name in layout.pieces[0].names)

    def literal(term: Any) -> bool:
        return isinstance(term, int) and not isinstance(term, bool) and term > 0

    divisors: list[Any] = []
    for level in levels[:-1]:
        if not literal(level.extent) and all(
            render(level.extent) != render(other) for other in divisors
        ):
            divisors.append(level.extent)
    extents = [level.extent for level in levels]
    everywhere = list(_stride_products(levels))
    in_cases = []
    splits = [
        LogicalOr((Comparison(divisor, "<=", 0), Comparison(divisor, ">", 0)))
        for divisor in divisors
    ]
    for divisor in divisors:
        # an extent of zero leaves the buffer empty: its product is not positive
        rest = list(extents)
        rest.pop(next(k for k, e in enumerate(rest) if render(e) == render(divisor)))
        if rest:
            for k in range(1, len(rest)):
                everywhere.append(lanky.Product(_product_of(rest[:k]), rest[k]))
            in_cases.append(
                lanky.Product(0 - divisor, _product_of(rest), in_cases=True)
            )
    splits.append(
        LogicalOr(
            (
                Comparison(quotients[-1], "<", top.extent),
                Comparison(top.extent, "<=", quotients[-1]),
            )
        )
    )
    for d, level in enumerate(levels[:-1]):
        if d == 0:
            continue
        stride = level.stride
        q, nxt = quotients[d], quotients[d + 1]
        written = _lanky_Remainder(q, level.extent) + nxt * level.extent
        in_cases += [
            lanky.Product(stride, q - written, in_cases=True),
            lanky.Product(stride, written - q, in_cases=True),
            lanky.Product(stride, digits[level.name], in_cases=True),
        ]
    if not _is_one(top.stride):
        in_cases += [
            lanky.Product(top.stride, quotients[-1], in_cases=True),
            lanky.Product(top.stride, quotients[-1] - top.extent, in_cases=True),
        ]
    return lanky.Hints(
        witness=(lanky.Piece(witness),),
        splits=tuple(splits),
        products=(*everywhere, *in_cases),
        quotients=tuple(
            lanky.Quotient(quotients[d], level.extent)
            for d, level in enumerate(levels[:-1])
        ),
        ring=True,
    )


def layout_bounds_obligation(layout: Any, verdict: Any) -> Any:
    """Every cell of a layout is at an address of its buffer: a part per piece."""
    from loopty.ir.layout import _cell_at, _explained, _fixed

    lanky = _lanky_obligations()
    parts = []
    counterexample = None
    try:
        for k, piece in enumerate(layout.pieces):
            claim = _layout_claim(layout)
            coords = _piece_place(claim, piece)
            goal = _in_buffer(layout, _address(piece, coords))
            hints = (
                _radix_bounds_hints(layout, coords)
                if layout.polynomial
                else lanky.Hints()
            )
            parts.append(
                lanky.Part(
                    f"in_bounds_{k}",
                    f"the address of a cell of {piece.label}",
                    claim.close(goal),
                    hints,
                )
            )
            if (
                not verdict.ok and verdict.witness and counterexample is None
                and not layout.polynomial
            ):
                # The failed subset is of addresses. The part quantifies over
                # one piece's cells; read an actual preimage in that piece.
                params = dict(verdict.parameters or {})
                address = tuple(verdict.witness)
                cell = _cell_at(layout, address, params)
                if cell is not None:
                    relation = _fixed(piece.relation(), params)
                    for axis, value in enumerate(address):
                        relation = relation.fix_val(isl.dim_type.out, axis, value)
                    for i, value in enumerate(cell):
                        relation = relation.fix_val(isl.dim_type.in_, i, value)
                    if not relation.is_empty():
                        values = {**params, **_point([v.name for v in coords], cell)}
                        text = _explained(layout, "in-bounds", verdict)
                        counterexample = _counterexample(
                            parts[-1], values, text or str(cell)
                        )
    except (Unstatable, isl.Error) as exc:
        return _declined(str(exc))
    return _obligation(parts, counterexample, refuted=verdict.ok is False)


def layout_injective_obligation(layout: Any, verdict: Any) -> Any:
    """No two cells of a layout at one address: a part per pair of pieces."""
    lanky = _lanky_obligations()
    parts = []
    try:
        pieces = layout.pieces
        for i, first in enumerate(pieces):
            for j in range(i, len(pieces)):
                second = pieces[j]
                claim = _layout_claim(layout)
                one = _piece_place(claim, first, "c")
                other = _piece_place(claim, second, "d")
                claim.hypotheses.append(
                    _equal(_address(first, one), _address(second, other))
                )
                hints = (
                    _radix_injective_hints(layout, one, other)
                    if layout.polynomial
                    else lanky.Hints()
                )
                parts.append(
                    lanky.Part(
                        f"one_for_one_{i}_{j}",
                        f"a cell of {first.label} and one of {second.label} at one "
                        "address",
                        claim.close(_equal(one, other)),
                        hints,
                    )
                )
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness and len(layout.pieces) == 1:
        rank = layout.rank
        part = parts[0]
        names = [var.name for var, _ in part.term.binders]
        coords = [name for name in names if name.endswith(("_c", "_d"))]
        values = dict(verdict.parameters or {})
        values |= _point(coords, list(verdict.witness[: 2 * rank]))
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation(parts, counterexample, refuted=verdict.ok is False)


def layout_onto_obligation(layout: Any, verdict: Any) -> Any:
    """Every address of a layout's buffer stores a cell: a ∀∃, witnessed."""
    from lanky.terms import Exists

    lanky = _lanky_obligations()
    try:
        from loopty.ir.layout import _buffer_text

        claim = _layout_claim(layout)
        x = claim.coordinates(layout.address_names)
        claim.hypotheses.append(_in_buffer(layout, x))
        options = []
        for piece in layout.pieces:
            ys = claim.fresh_all(piece.names, "cell")
            values = [ys[name] for name in piece.names]
            cells = _described(piece.cells, f"the cells of {piece.label}")
            body = conjunction(
                [
                    cells.predicate(values),
                    _equal(_address(piece, values), x),
                ]
            )
            options.append(
                Exists(tuple((ys[name], Int) for name in piece.names), body)
            )
        goal = disjunction(options) if len(options) > 1 else options[0]
        if layout.polynomial:
            hints = _radix_onto_hints(layout, x[0]) if len(x) == 1 else lanky.Hints()
        else:
            hints = _isl_inverse(layout, x)
        part = lanky.Part(
            "onto",
            f"a cell at every address of {_buffer_text(layout.buffer)}",
            claim.close(goal),
            hints,
        )
    except (Unstatable, isl.Error) as exc:
        return _declined(str(exc))
    counterexample = None
    if not verdict.ok and verdict.witness:
        from loopty.ir.layout import _explained

        address = tuple(verdict.witness)
        params = dict(verdict.parameters or {})
        counterexample = _counterexample(
            part, {**params, **_point([v.name for v in x], address)},
            _explained(layout, "onto", verdict) or f"address {address}",
        )
    return _obligation([part], counterexample, refuted=verdict.ok is False)


def _isl_inverse(layout: Any, x: Any) -> Any:
    """isl's inverse of a layout, piece by piece, as the witness of its onto part."""
    lanky = _lanky_obligations()
    buffer = layout.addresses()
    pieces: list[Any] = []
    taken = None
    multiple = len(layout.pieces) > 1
    for index, piece in enumerate(layout.pieces):
        inverse = piece.relation().reverse()
        inverse, space = inverse.align_params(buffer.get_space()), buffer
        space = space.align_params(inverse.get_space())
        inverse = inverse.intersect_domain(space)
        region = inverse.domain()
        if taken is not None:
            region, earlier = _both(region, taken)
            region = region.subtract(earlier)
        if region.is_empty():
            continue
        params = {
            name: Var(name) for name in inverse.get_var_names(isl.dim_type.param)
        }
        best = isl.PwMultiAff.from_map(inverse.intersect_domain(region).lexmin())
        found: list[tuple[Any, Any]] = []
        best.foreach_piece(lambda where, value: found.append((where, value)))
        for where, value in found:
            pieces.append(
                lanky.Piece(
                    tuple(
                        _aff_term(value.get_at(k), x, params)
                        for k in range(value.dim(isl.dim_type.out))
                    ),
                    _set_term(where, x, params),
                    index if multiple else None,
                )
            )
        taken = region if taken is None else _both(taken, region)[0].union(
            _both(region, taken)[0]
        )
    if pieces:
        last = pieces[-1]
        pieces[-1] = lanky.Piece(last.values, None, last.disjunct)
    return lanky.Hints(witness=tuple(pieces)) if pieces else lanky.Hints()


def layout_same_obligation(first: Any, second: Any, verdict: Any) -> Any:
    """Two layouts store every cell at one address: a part per pair of pieces."""
    lanky = _lanky_obligations()
    parts = []
    ring = _ring() if first.polynomial or second.polynomial else None
    try:
        for i, one in enumerate(first.pieces):
            for j, other in enumerate(second.pieces):
                claim = _layout_claim(first, second)
                coords = _piece_place(claim, one)
                cells = _described(other.cells, f"the cells of {other.label}")
                claim.hypotheses.append(cells.predicate(coords))
                goal = _equal(
                    _address(one, coords, written=True),
                    _address(other, coords, written=True),
                )
                parts.append(
                    lanky.Part(
                        f"same_{i}_{j}",
                        f"a cell of {one.label} and of {other.label}",
                        claim.close(goal),
                        ring or lanky.Hints(),
                    )
                )
        for mine, theirs, which in ((first, second, "a"), (second, first, "b")):
            for k, piece in enumerate(mine.pieces):
                if all(p.cells is piece.cells for p in theirs.pieces):
                    continue
                claim = _layout_claim(first, second)
                coords = _piece_place(claim, piece)
                goal = disjunction(
                    [
                        _described(p.cells, f"the cells of {p.label}").predicate(coords)
                        for p in theirs.pieces
                    ]
                )
                parts.append(
                    lanky.Part(
                        f"cells_{which}_{k}",
                        f"a cell of {piece.label} is a cell of {theirs.name}",
                        claim.close(goal),
                    )
                )
    except Unstatable as exc:
        return _declined(str(exc))
    counterexample = None
    if (
        not verdict.ok
        and verdict.witness
        and len(first.pieces) == 1
        and len(second.pieces) == 1
    ):
        part = parts[0]
        values = dict(verdict.parameters or {})
        values |= _point(first.pieces[0].names, list(verdict.witness[: first.rank]))
        counterexample = _counterexample(
            part, values, ", ".join(f"{k}={v}" for k, v in values.items())
        )
    return _obligation(parts, counterexample, refuted=verdict.ok is False)
