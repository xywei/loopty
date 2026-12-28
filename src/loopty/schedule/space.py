"""Uniform instance space and cached direct ISL C-API schedule maps."""

from __future__ import annotations

import functools
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.schedule.helpers import _HOST_TAGS, parallel_tag

if TYPE_CHECKING:
    import islpy as isl

    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")

_flow: Any = _lazy_module("loopty.ir.flow", globals(), "_flow")


@dataclass(frozen=True)
class _Layout:
    """Per-statement coordinate inames in canonical order (changes only on split)."""

    stmt_ids: tuple[str, ...]
    coords: dict[str, tuple[str, ...]]
    order_ids: tuple[str, ...] | None = None

    @property
    def ordered_stmt_ids(self) -> tuple[str, ...]:
        return self.stmt_ids if self.order_ids is None else self.order_ids

    @property
    def width(self) -> int:
        return max((len(c) for c in self.coords.values()), default=0)

    def dims(self, letter: str, suffix: str = "") -> str:
        names = [f"s{suffix}"] + [f"{letter}{k}" for k in range(self.width)]
        return ", ".join(names)

    def index(self, stmt_id: str) -> int:
        return self.stmt_ids.index(stmt_id)


def _dim_names(m: isl.Map, dt: Any) -> tuple[str, ...]:
    return tuple(m.get_dim_name(dt, i) for i in range(m.dim(dt)))


def _add_eq(
    bmap: isl.BasicMap,
    ls: isl.LocalSpace,
    *,
    in_c: tuple[tuple[int, int], ...] = (),
    out_c: tuple[tuple[int, int], ...] = (),
    const: int = 0,
) -> isl.BasicMap:
    c = isl.Constraint.equality_alloc(ls)
    if const:
        c = c.set_constant_val(const)
    for pos, val in in_c:
        c = c.set_coefficient_val(isl.dim_type.in_, pos, val)
    for pos, val in out_c:
        c = c.set_coefficient_val(isl.dim_type.out, pos, val)
    return bmap.add_constraint(c)


@functools.lru_cache(maxsize=2048)
def _embed_map_cached(k: int, index: int, width: int) -> isl.Map:
    in_names = [f"i{j}" for j in range(k)]
    out_names = ["s", *(f"x{j}" for j in range(width))]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    bmap = _add_eq(bmap, ls, out_c=((0, 1),), const=-index)
    for j in range(k):
        bmap = _add_eq(bmap, ls, out_c=((j + 1, 1),), in_c=((j, -1),))
    for j in range(k, width):
        bmap = _add_eq(bmap, ls, out_c=((j + 1, 1),))
    return isl.Map.from_basic_map(bmap)


def _embed(domain: isl.Set, index: int, layout: _Layout) -> isl.Set:
    """Lift one statement's domain into the uniform instance space."""
    k = domain.dim(isl.dim_type.set)
    return domain.apply(_embed_map_cached(k, index, layout.width))


def _instances(term: Term, layout: _Layout, domains: dict[str, isl.Set]) -> isl.Set:
    """The set of all statement instances of a term, in one space."""
    out: isl.Set | None = None
    for stmt_id, domain in domains.items():
        lifted = _embed(
            _flow.independent_fibers(term, domain), layout.index(stmt_id), layout
        )
        out = lifted if out is None else out.union(lifted)
    if out is None:  # pragma: no cover - a term always has a statement
        raise ValueError("a term with no statements has no instances")
    return out.coalesce()


def _coefficients(
    stmt_ids: Sequence[str], nests: dict[str, tuple[str, ...]]
) -> dict[str, tuple[int, ...]]:
    """Per-level sibling positions, the constants of the time vector."""
    counters: dict[tuple, dict[tuple, int]] = {}
    out: dict[str, tuple[int, ...]] = {}
    for stmt_id in stmt_ids:
        prefix: tuple = ()
        coefficients: list[int] = []
        for iname in nests[stmt_id]:
            key = ("loop", iname)
            table = counters.setdefault(prefix, {})
            coefficients.append(table.setdefault(key, len(table)))
            prefix = (*prefix, key)
        table = counters.setdefault(prefix, {})
        coefficients.append(table.setdefault(("stmt", stmt_id), len(table)))
        out[stmt_id] = tuple(coefficients)
    return out


def _nests(
    layout: _Layout,
    order: Sequence[str],
    tags: dict[str, str],
    unordered: Collection[str] = (),
) -> dict[str, tuple[str, ...]]:
    """Each statement's ordered loops, with parallel and unordered ones omitted."""
    return {
        stmt_id: tuple(
            iname
            for iname in order
            if iname in coords
            and not parallel_tag(tags.get(iname, ""))
            and iname not in unordered
        )
        for stmt_id, coords in layout.coords.items()
    }


def _codegen_nests(layout: _Layout, draft: Any) -> dict[str, tuple[str, ...]]:
    """Keep host OpenMP loops in physical order even when semantics are unordered."""
    tags = {k: v for k, v in draft.tags.items() if v not in _HOST_TAGS}
    return _nests(layout, draft.order, tags)


@functools.lru_cache(maxsize=2048)
def _time_map_cached(
    width: int,
    length: int,
    spec: tuple[tuple[int, tuple[tuple[int, int], ...], int], ...],
) -> isl.Map:
    in_names = ["s", *(f"x{k}" for k in range(width))]
    out_names = [f"t{k}" for k in range(length)]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    univ = isl.BasicMap.universe(space)
    out: isl.Map | None = None
    for stmt_idx, levels, final_coeff in spec:
        bmap = _add_eq(univ, ls, in_c=((0, 1),), const=-stmt_idx)
        used = 0
        for level, (coeff, coord_pos) in enumerate(levels):
            bmap = _add_eq(bmap, ls, out_c=((2 * level, 1),), const=-coeff)
            bmap = _add_eq(
                bmap, ls, out_c=((2 * level + 1, 1),), in_c=((coord_pos + 1, -1),)
            )
            used = 2 * level + 2
        bmap = _add_eq(bmap, ls, out_c=((used, 1),), const=-final_coeff)
        for k in range(used + 1, length):
            bmap = _add_eq(bmap, ls, out_c=((k, 1),))
        piece = isl.Map.from_basic_map(bmap)
        out = piece if out is None else out.union(piece)
    assert out is not None
    return out.coalesce()


def _time_map(
    layout: _Layout,
    order: Sequence[str],
    tags: dict[str, str],
    unordered: Collection[str] = (),
) -> isl.Map:
    """The map from statement instances to logical time."""
    nests = _nests(layout, order, tags, unordered)
    coefficients = _coefficients(layout.ordered_stmt_ids, nests)
    depth = max((len(nest) for nest in nests.values()), default=0)
    length = 2 * depth + 1
    spec = tuple(
        (
            layout.index(stmt_id),
            tuple(
                (coefficients[stmt_id][level], layout.coords[stmt_id].index(iname))
                for level, iname in enumerate(nests[stmt_id])
            ),
            coefficients[stmt_id][len(nests[stmt_id])],
        )
        for stmt_id in layout.stmt_ids
    )
    return _time_map_cached(layout.width, length, spec)


@functools.lru_cache(maxsize=2048)
def _step_piece_cached(
    w_old: int,
    w_new: int,
    stmt_idx: int,
    n_old: int,
    n_new: int,
    pairs: tuple[tuple[int, int], ...],
) -> isl.Map:
    in_names = ["s", *(f"x{k}" for k in range(w_old))]
    out_names = ["s_", *(f"y{k}" for k in range(w_new))]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    bmap = _add_eq(bmap, ls, in_c=((0, 1),), const=-stmt_idx)
    bmap = _add_eq(bmap, ls, out_c=((0, 1),), const=-stmt_idx)
    for old_pos, new_pos in pairs:
        bmap = _add_eq(
            bmap, ls, out_c=((new_pos + 1, 1),), in_c=((old_pos + 1, -1),)
        )
    for k in range(n_new, w_new):
        bmap = _add_eq(bmap, ls, out_c=((k + 1, 1),))
    for k in range(n_old, w_old):
        bmap = _add_eq(bmap, ls, in_c=((k + 1, 1),))
    return isl.Map.from_basic_map(bmap)


@functools.lru_cache(maxsize=2048)
def _select_map_cached(w_old: int, positions: tuple[int, ...]) -> isl.Map:
    in_names = ["s", *(f"x{k}" for k in range(w_old))]
    out_names = [f"x{p}" for p in positions]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    for j, p in enumerate(positions):
        bmap = _add_eq(bmap, ls, out_c=((j, 1),), in_c=((p + 1, -1),))
    return isl.Map.from_basic_map(bmap)


@functools.lru_cache(maxsize=2048)
def _place_map_cached(w_new: int, positions: tuple[int, ...]) -> isl.Map:
    in_names = [f"y{p}" for p in positions]
    out_names = ["s_", *(f"y{k}" for k in range(w_new))]
    space = isl.Space.create_from_names(
        isl.DEFAULT_CONTEXT, in_=in_names, out=out_names
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    for j, p in enumerate(positions):
        bmap = _add_eq(bmap, ls, out_c=((p + 1, 1),), in_c=((j, -1),))
    return isl.Map.from_basic_map(bmap)


def _lift(
    mapping: isl.Map,
    old: Sequence[str],
    new: Sequence[str],
    layout_old: _Layout,
    layout_new: _Layout,
) -> isl.Map:
    """Lift one statement's coordinate map into the uniform instance space."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    in_pos = tuple(old.index(name) for name in inputs)
    out_pos = tuple(new.index(name) for name in outputs)
    select = _select_map_cached(layout_old.width, in_pos)
    place = _place_map_cached(layout_new.width, out_pos)
    return select.apply_range(mapping).apply_range(place)


def _step_map(
    layout_old: _Layout,
    layout_new: _Layout,
    mappings: Mapping[str, isl.Map] | None = None,
) -> isl.Map:
    """The reindexing map of one transformation."""
    mappings = mappings or {}
    w_old = layout_old.width
    w_new = layout_new.width
    out: isl.Map | None = None
    for stmt_id in layout_old.stmt_ids:
        old = layout_old.coords[stmt_id]
        new = layout_new.coords[stmt_id]
        index = layout_old.index(stmt_id)
        mapping = mappings.get(stmt_id)
        inputs = () if mapping is None else _dim_names(mapping, isl.dim_type.in_)
        pairs = tuple(
            (old.index(name), new.index(name))
            for name in old
            if name not in inputs
        )
        piece = _step_piece_cached(w_old, w_new, index, len(old), len(new), pairs)
        if mapping is not None:
            piece = piece.intersect(_lift(mapping, old, new, layout_old, layout_new))
        out = piece if out is None else out.union(piece)
    assert out is not None
    return out.coalesce()
