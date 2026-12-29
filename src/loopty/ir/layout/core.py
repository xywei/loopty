"""Checked ``Layout`` and ``SameLayout`` objects, obligations, and explanations."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ir import FloorDiv as _lanky_FloorDiv
from lanky.ir import Product as _lanky_Product
from lanky.ir import Remainder as _lanky_Remainder
from lanky.ledger import (
    Fact,
    Status,
    fact_id,
)

from loopty.ir import flow
from loopty.ir.expr import Select as _loopty_Select

from .poly import (
    LayoutError,
    Piece,
    Polynomial,
    _affine,
    _buffer_text,
    _folded,
    _linear_in,
    _lower_plain,
    _Named,
    _owner,
    _piece,
    _register,
    _same_address,
    _shaped,
    _sizes,
    _times,
    _unit,
    _verify_obligations,
    _verify_oracle,
    _verify_substitute,
    components,
    polynomial,
)


@dataclass(frozen=True)
class Level:
    """One digit of a mixed-radix layout (:meth:`Layout.radix`)."""

    name: str
    extent: Any
    stride: Any


class Layout:
    """A layout: functions from cells to addresses, the pieces of one map."""

    def __init__(self, pieces: Sequence[Piece]) -> None:
        self.pieces = tuple(pieces)
        first = self.pieces[0]
        ranks = {len(piece.names) for piece in self.pieces}
        if len(ranks) != 1:
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} have cells "
                "of different ranks"
            )
        buffers = {str(piece.buffer) for piece in self.pieces}
        if len(buffers) != 1:
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} store into "
                f"different buffers, {', '.join(sorted(buffers))}"
            )
        self.rank = len(first.names)
        self.buffer = first.buffer
        self.__wrapped__ = first.fn
        code = first.fn.__code__
        self.line = code.co_firstlineno
        self.where = f"{os.path.basename(code.co_filename)}:{self.line}"
        from lanky.check import module_name

        self.module = (
            module_name(code.co_filename) or getattr(first.fn, "__module__", "") or ""
        )
        if len(self.pieces) > 1 and self.polynomial:
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} compute "
                "with a size that multiplies an index, which a layout of pieces "
                "cannot; write each address with numbers"
            )
        if not self.polynomial and not self.relation().is_single_valued():
            raise LayoutError(
                f"the pieces {', '.join(p.label for p in self.pieces)} store one "
                "cell at two addresses; pieces that share a cell agree on it"
            )
        self._facts: tuple[Fact, ...] | None = None
        _register(self)

    #: How a layout made of loopy's dim_tags is named (see :func:`dim_tags`).
    _shown: str | None = None

    @property
    def name(self) -> str:
        """The name the layout has in its module, or the dim_tags it is."""
        if self._shown is not None:
            return self._shown
        return _owner(self, self.pieces[0].fn)

    @property
    def polynomial(self) -> bool:
        """Whether a size multiplies an index, in an address or the buffer's bound."""
        return any(piece.polynomial for piece in self.pieces) or any(
            not _affine(extent) for extent in components(self.buffer)
        )

    @property
    def sizes(self) -> tuple[str, ...]:
        """The sizes the layout's functions compute with, which a call gives by name."""
        return tuple(sorted({name for piece in self.pieces for name in piece.sizes}))

    def __call__(self, *indices: Any, **sizes: Any) -> Any:
        """The address of a cell, as the layout's one function computes it."""
        if len(self.pieces) != 1:
            raise LayoutError(
                f"{self.name} has pieces, "
                f"{', '.join(piece.label for piece in self.pieces)}; call the "
                "one whose cells you are at"
            )
        (piece,) = self.pieces
        if set(sizes) != set(piece.sizes):
            wanted = ", ".join(f"{name}=..." for name in piece.sizes)
            if piece.sizes:
                said = (
                    f"{self.name} computes with the size "
                    f"{', '.join(piece.sizes)}, which a call gives by name: "
                    f"{self.name}({', '.join(piece.names)}, {wanted})"
                )
            else:
                said = (
                    f"{self.name} computes with no size, and is called with the "
                    f"cell alone: {self.name}({', '.join(piece.names)})"
                )
            raise LayoutError(said)
        got = piece.run(indices, sizes)
        differs = piece.stated(indices, got, sizes)
        if differs is not None:
            # the facts are about the address as it was computed when the
            # layout was declared, and something it computes with changed
            raise LayoutError(
                f"{self.name} now computes the address {differs}: something it "
                "computes with besides the indices changed after it was "
                "declared; declare the layout after the numbers it reads are set, "
                "and do not change them"
            )
        return got

    def relation(self) -> isl.Map:
        """The layout as one isl map, ``{ [c0, ...] -> [address] }``."""
        if self.polynomial:
            sizes = ", ".join(f"{name}=4" for name in self.sampled())
            raise LayoutError(
                f"{self.name} multiplies an index by a size, which isl cannot "
                f"state; it has an isl map at each size, {self.name}.at({sizes})"
            )
        out: isl.Map | None = None
        for piece in self.pieces:
            relation = piece.relation()
            if out is None:
                out = relation
                continue
            out = out.align_params(relation.get_space())
            relation = relation.align_params(out.get_space())
            out = out.union(relation)
        assert out is not None
        return out.coalesce()

    def check_domain(self, domain: Any) -> None:
        """Require a total in-bounds injection from the argument's actual cells."""
        if self.polynomial:
            raise LayoutError(
                f"{self.name} needs a size fixed before its typed storage map "
                "can be checked at every cell"
            )
        if self.size_names() - set(domain.size_names()):
            raise LayoutError(
                f"the sizes of the buffer of {self.name} must be supplied "
                f"by the array domain {domain}"
            )
        relation = self.relation()
        actual = domain.isl_set()
        cells = relation.domain()
        if actual.dim(isl.dim_type.set) != self.rank or not actual.is_equal(cells):
            raise LayoutError(
                f"{self.name} and the array domain {domain} have "
                "different logical cells"
            )
        if not relation.range().is_subset(self.addresses()):
            raise LayoutError(f"{self.name} places a logical cell outside its buffer")
        if not relation.is_injective():
            raise LayoutError(
                f"{self.name} stores distinct logical cells at one address"
            )

    def physical_indices(self, indices: Sequence[Any]) -> tuple[Any, ...]:
        """The coordinates used by generated code, selected by the source pieces."""
        from loopty.ir.description import description_of

        _plain = _lower_plain
        substitute = _verify_substitute

        result: tuple[Any, ...] = ()
        use_pymbolic = any(isinstance(i, prim.ExpressionNode) for i in indices)
        for piece in reversed(self.pieces):
            at = dict(zip(piece.names, indices, strict=True))
            values = tuple(
                substitute(_plain(value), at) for value in components(piece.address)
            )
            if not result:
                result = values
                continue
            source = description_of(piece.cells)
            if source is None:
                raise LayoutError(f"{piece.label} has no source guard for its cells")
            condition = _plain(source.predicate(indices))
            if use_pymbolic or isinstance(condition, prim.ExpressionNode):
                result = tuple(
                    prim.If(condition, value, fallback)
                    for value, fallback in zip(values, result, strict=True)
                )
            else:
                result = tuple(
                    _loopty_Select(condition, value, fallback)
                    for value, fallback in zip(values, result, strict=True)
                )
        return result

    def addresses(self) -> isl.Set:
        """The buffer's addresses, ``{ [a] : 0 <= a < k }``, described."""
        return flow.domain_set(
            self.address_names, components(self.buffer), names=self.address_names
        )

    @property
    def address_names(self) -> tuple[str, ...]:
        shape = components(self.buffer)
        return ("address",) if len(shape) == 1 else tuple(
            f"address{k}" for k in range(len(shape))
        )

    def size_names(self) -> frozenset[str]:
        """Every size the layout's cells, addresses and buffer name."""
        names: set[str] = set(_sizes(self.buffer, ()))
        for piece in self.pieces:
            names |= set(piece.cells.get_var_names(isl.dim_type.param))
            names |= _sizes(piece.address, piece.names)
        return frozenset(names)

    def sampled(self) -> tuple[str, ...]:
        """The sizes isl asks a layout at every size at, a few values each."""
        if not self.polynomial:
            return ()
        indices = set(self.pieces[0].names)
        monomials: list[tuple[str, ...]] = []
        coordinates = (a for piece in self.pieces for a in components(piece.address))
        for expr in (*components(self.buffer), *coordinates):
            found = polynomial(expr)
            if found is None:
                continue
            for key in found:
                names = tuple(name for name, power in key for _ in range(power))
                if len(names) > 1:
                    monomials.append(names)
        fixed: set[str] = set()
        for names in monomials:
            if indices & set(names):
                fixed |= set(names) - indices
        for names in monomials:
            free = sorted(set(names) - fixed - indices)
            if len(free) > 1 or (free and names.count(free[0]) > 1):
                fixed |= set(free[:-1]) if len(free) > 1 else set(free)
        return tuple(sorted(fixed))

    def radix(self) -> tuple[Level, ...] | None:
        """The layout's digits, innermost first, where it is a mixed radix."""
        if len(self.pieces) != 1 or len(components(self.buffer)) != 1:
            return None
        (piece,) = self.pieces
        if piece.packed or len(piece.extents) != len(piece.names):
            return None
        found = polynomial(piece.address)
        if found is None or not _linear_in(found, piece.names):
            return None
        names = piece.names
        coefficients: dict[str, Polynomial] = {name: {} for name in names}
        for key, value in found.items():
            mine = [name for name, _ in key if name in names]
            if len(mine) != 1:
                # a term with no index is an offset, and no mixed radix has one
                return None
            rest = tuple((name, power) for name, power in key if name not in names)
            coefficients[mine[0]][rest] = value
        extents = {
            name: (extent, polynomial(extent))
            for name, extent in zip(names, piece.extents, strict=True)
        }
        if any(found is None for _, found in extents.values()):
            return None
        levels: list[Level] = []
        stride: Polynomial = {(): 1}
        term: Any = 1
        remaining = list(names)
        while remaining:
            matched = [name for name in remaining if coefficients[name] == stride]
            if len(matched) != 1:
                return None
            (name,) = matched
            extent, size = extents[name]
            levels.append(Level(name, extent, term))
            stride = _times(stride, size)
            term = extent if _unit(term) else _lanky_Product((term, extent))
            remaining.remove(name)
        if polynomial(self.buffer) != stride:
            return None
        return tuple(levels)

    def at(self, **values: int) -> Layout:
        """The layout at the sizes ``values``, which isl states: ``dof_array.at(n=..."""
        out = object.__new__(Layout)
        out.pieces = tuple(piece.at(values) for piece in self.pieces)
        out.rank = self.rank
        out.buffer = _folded(self.buffer, values)
        out.__wrapped__ = self.__wrapped__
        out.line = self.line
        out.where = self.where
        out.module = self.module
        out._facts = None
        out._shown = self.name
        out._written = self.buffer
        return out

    def same_as(self, other: Any) -> SameLayout:
        """The claim that ``other`` stores every cell where this layout does."""
        import sys

        if isinstance(other, str):
            other = dim_tags(other, self)
        if not isinstance(other, Layout):
            raise LayoutError(
                f"same_as takes a layout or loopy's dim_tags as a string, "
                f"'N1,N0', not {other!r}"
            )
        # the claim is written where same_as is called, and named by that line
        caller = sys._getframe(1)
        return SameLayout(self, other, line=caller.f_lineno)

    def facts(self) -> tuple[Fact, ...]:
        """The layout's three facts: in bounds, one for one, onto its buffer."""
        if self._facts is None:
            self._facts = tuple(self._make_facts())
        return self._facts

    def _statements(self) -> list[tuple[str, str]]:
        """Each fact's kind and statement, in the order :meth:`facts` has them."""
        owner = self.name
        buffer = _buffer_text(self.buffer)
        return [
            (
                "layout-in-bounds",
                f"{owner} stores every cell at an address of {buffer}",
            ),
            ("layout-one-for-one", f"{owner} stores no two cells at one address"),
            ("layout-onto", f"{owner} stores a cell at every address of {buffer}"),
        ]

    def _questions(self, lean: bool = True) -> list[Any]:
        """isl's question of each fact, in the order :meth:`facts` has them."""
        _obligations = _verify_obligations()
        Stated = _obligations.Stated
        layout_bounds_obligation = _obligations.layout_bounds_obligation
        layout_injective_obligation = _obligations.layout_injective_obligation
        layout_onto_obligation = _obligations.layout_onto_obligation
        _oracle = _verify_oracle()
        Empty = _oracle.Empty
        Subset = _oracle.Subset

        owner = self.name
        relation = self.relation()
        addresses = self.addresses()
        image = relation.range()
        image, addresses = (
            image.align_params(addresses.get_space()),
            addresses.align_params(image.get_space()),
        )
        identity = isl.Map.identity(relation.get_space().domain().map_from_set())
        collisions = relation.apply_range(relation.reverse())
        identity = identity.align_params(collisions.get_space())
        collisions = collisions.subtract(identity)
        sizes = set()
        for piece in self.pieces:
            sizes |= set(piece.cells.get_var_names(isl.dim_type.param))
        sizes |= set(addresses.get_var_names(isl.dim_type.param))
        buffer = _buffer_text(self.buffer)
        labels = _labels(self)
        cells = (
            f"the cells of {self.pieces[0].label}"
            if len(self.pieces) == 1
            else "the cells of "
            + " and ".join(piece.label for piece in self.pieces)
        )
        explain = partial(_explained, self)

        def stated(obligation: Any) -> Any:
            return Stated(partial(obligation, self)) if lean else None

        return [
            Subset(
                flow.assume_sizes(image, sizes),
                addresses,
                description=f"the addresses {owner} stores {cells} at are "
                f"addresses of {buffer}",
                lean=stated(layout_bounds_obligation),
                explain=partial(explain, "in-bounds"),
            ),
            Empty(
                flow.assume_sizes(collisions.wrap(), sizes),
                description=f"pairs of {cells} that {owner} stores at one address",
                labels=(*labels, *(f"{label}'" for label in labels)),
                lean=stated(layout_injective_obligation),
                explain=partial(explain, "one-for-one"),
            ),
            Subset(
                flow.assume_sizes(addresses, sizes),
                image,
                description=f"every address of {buffer} stores one of {cells}",
                lean=stated(layout_onto_obligation),
                explain=partial(explain, "onto"),
            ),
        ]

    def _sampled_questions(self) -> list[Any]:
        """Each fact's question for a layout isl cannot state at every size."""
        _obligations = _verify_obligations()
        Stated = _obligations.Stated
        layout_bounds_obligation = _obligations.layout_bounds_obligation
        layout_injective_obligation = _obligations.layout_injective_obligation
        layout_onto_obligation = _obligations.layout_onto_obligation
        AtSizes = _verify_oracle().AtSizes

        sampled = self.sampled()
        obligations = (
            layout_bounds_obligation,
            layout_injective_obligation,
            layout_onto_obligation,
        )
        return [
            AtSizes(
                sizes=sampled,
                samples=_samples(sampled),
                ask=partial(_sampled_question, self, position),
                why=_why_sampled(self, sampled),
                lean=Stated(partial(obligation, self)),
            )
            for position, obligation in enumerate(obligations)
        ]

    def _make_facts(self) -> list[Fact]:
        owner = self.name
        key = {"module": self.module, "line": self.line}
        questions = self._sampled_questions() if self.polynomial else self._questions()
        return [
            Fact(
                id=fact_id(kind, owner, **key),
                kind=kind,
                statement=statement,
                term=question,
                status=Status.ASSUMED,
                provenance={"layout": owner, "pieces": [p.label for p in self.pieces]},
                where=self.where,
                owner=owner,
            )
            for (kind, statement), question in zip(
                self._statements(), questions, strict=True
            )
        ]

    def __repr__(self) -> str:
        return f"layout({', '.join(piece.label for piece in self.pieces)})"


class SameLayout:
    """The claim that two layouts store every cell at the same address."""

    def __init__(
        self, first: Layout, second: Layout, line: int | None = None
    ) -> None:
        if first.rank != second.rank:
            raise LayoutError(
                f"{first.name} has cells of rank {first.rank} and {second.name} of "
                f"rank {second.rank}, so they are no layouts of the same cells"
            )
        if len(components(first.buffer)) != len(components(second.buffer)):
            raise LayoutError(
                f"{first.name} and {second.name} have different physical address ranks"
            )
        self.first = first
        self.second = second
        self.__wrapped__ = first.pieces[0].fn
        self.module = first.module
        self.line = first.line if line is None else line
        self.where = f"{first.where.rsplit(':', 1)[0]}:{self.line}"
        self._facts: tuple[Fact, ...] | None = None
        _register(self)

    def facts(self) -> tuple[Fact, ...]:
        if self._facts is not None:
            return self._facts
        _obligations = _verify_obligations()
        Stated = _obligations.Stated
        layout_same_obligation = _obligations.layout_same_obligation
        AtSizes = _verify_oracle().AtSizes

        owner = _owner(self, self.first.pieces[0].fn)
        second = self.second.name
        lean = Stated(partial(layout_same_obligation, self.first, self.second))
        if self.first.polynomial or self.second.polynomial:
            sampled = tuple(
                sorted(set(self.first.sampled()) | set(self.second.sampled()))
            )
            question: Any = AtSizes(
                sizes=sampled,
                samples=_samples(sampled),
                ask=partial(_apart_at, self.first, self.second),
                why=_why_sampled(
                    self.first if self.first.polynomial else self.second, sampled
                ),
                lean=lean,
            )
        else:
            question = _apart(self.first, self.second, lean)
        fact = Fact(
            id=fact_id(
                "layout-same", owner, module=self.module, line=self.line, detail=second
            ),
            kind="layout-same",
            statement=(
                f"{self.first.name} stores every cell where {second} does"
            ),
            term=question,
            status=Status.ASSUMED,
            provenance={"layouts": [self.first.name, second]},
            where=self.where,
            owner=owner,
        )
        self._facts = (fact,)
        return self._facts


def _apart(first: Layout, second: Layout, lean: Any = None) -> Any:
    """isl's question whether two layouts store a cell at different addresses."""
    Empty = _verify_oracle().Empty

    one = first.relation()
    other = second.relation()
    one, other = one.align_params(other.get_space()), other.align_params(
        one.get_space()
    )
    apart = one.subtract(other).union(other.subtract(one))
    return Empty(
        apart.wrap(),
        description=(
            f"cells {first.name} and {second.name} store at different "
            "addresses, given with the address one of the two has for it"
        ),
        labels=(*_labels(first), *first.address_names),
        lean=lean,
        explain=partial(_explained_apart, first, second),
    )


def _apart_at(first: Layout, second: Layout, values: dict[str, int]) -> Any:
    """:func:`_apart` of two layouts at the sizes ``values``."""
    return _apart(first.at(**values), second.at(**values))


def _sampled_question(layout: Layout, position: int, values: dict[str, int]) -> Any:
    """isl's question of the layout's fact at ``position``, at the sizes ``values``."""
    return layout.at(**values)._questions(lean=False)[position]


#: The values isl asks a layout at every size at, by how many sizes it fixes:
_SAMPLED = {1: 6, 2: 3}


def _samples(names: Sequence[str]) -> tuple[dict[str, int], ...]:
    """Every point of the sizes ``names`` isl asks a layout at (:data:`_SAMPLED`)."""
    import itertools

    top = _SAMPLED.get(len(names), 2)
    return tuple(
        dict(zip(names, values, strict=True))
        for values in itertools.product(range(1, top + 1), repeat=len(names))
    )


def _why_sampled(layout: Layout, sampled: Sequence[str]) -> str:
    """Why isl asks ``layout`` at a few sizes: what multiplies an index, in words."""
    said = " and ".join(sampled)
    verb = "multiplies" if len(sampled) == 1 else "multiply"
    return (
        f"{said} {verb} an index in the address of {layout.name}, which isl "
        f"cannot state for every {said}; Lean proves it for every {said}"
    )


def _cell_words(layout: Layout, values: Sequence[int]) -> str:
    """``(a=1, b=3)``: a cell, by the names its first piece gives its indices."""
    names = _labels(layout)
    return "(" + ", ".join(f"{n}={v}" for n, v in zip(names, values, strict=True)) + ")"


def _sizes_words(params: Any) -> str:
    """`` (at n=1)``, the sizes a witness was read off at, or nothing."""
    if not params:
        return ""
    return " (at " + ", ".join(f"{k}={v}" for k, v in sorted(params.items())) + ")"


def _fixed(obj: Any, params: Any) -> Any:
    """``obj`` at the sizes ``params``: its parameters fixed to them."""
    for name, value in (params or {}).items():
        at = obj.find_dim_by_name(isl.dim_type.param, name)
        if at >= 0:
            obj = obj.fix_val(isl.dim_type.param, at, int(value))
    return obj


def _address_of(layout: Layout, cell: Sequence[int], params: Any) -> Any:
    """The address ``layout`` stores ``cell`` at, at the sizes, or ``None``."""
    sample_point = _verify_oracle().sample_point

    relation = _fixed(layout.relation(), params)
    for k, value in enumerate(cell):
        relation = relation.fix_val(isl.dim_type.in_, k, int(value))
    point = sample_point(relation.range())
    return None if point is None else _shaped([int(v) for v in point])


def _cell_at(layout: Layout, address: Any, params: Any) -> tuple[int, ...] | None:
    """A cell ``layout`` stores at ``address``, at the sizes, or ``None``."""
    sample_point = _verify_oracle().sample_point

    relation = _fixed(layout.relation(), params)
    for axis, value in enumerate(components(address)):
        relation = relation.fix_val(isl.dim_type.out, axis, int(value))
    point = sample_point(relation.domain())
    return None if point is None else tuple(int(v) for v in point)


def _explained(layout: Layout, kind: str, verdict: Any) -> str | None:
    """A refuted fact of ``layout``, in words: the cells and the address."""
    witness = verdict.witness
    params = dict(verdict.parameters or {})
    at = _sizes_words(params)
    # a layout at a size (Layout.at) says the buffer as it was written
    buffer = _buffer_text(getattr(layout, "_written", layout.buffer))
    name = layout.name
    try:
        if kind == "one-for-one":
            rank = layout.rank
            one, other = witness[:rank], witness[rank : 2 * rank]
            address = _address_of(layout, one, params)
            where = "one address" if address is None else address
            return (
                f"{name} stores {_cell_words(layout, one)} and "
                f"{_cell_words(layout, other)} both at {where}{at}"
            )
        address = _shaped(witness)
        if kind == "onto":
            return f"{name} stores no cell at {address} of {buffer}{at}"
        cell = _cell_at(layout, address, params)
        which = "a cell" if cell is None else _cell_words(layout, cell)
        return f"{name} stores {which} at {address}, outside {buffer}{at}"
    except (TypeError, ValueError, isl.Error):
        return None


def _explained_apart(first: Layout, second: Layout, verdict: Any) -> str | None:
    """A refuted ``same_as``, in words: the cell, and the address each gives it."""
    params = dict(verdict.parameters or {})
    try:
        cell = tuple(verdict.witness[: first.rank])
        mine = _address_of(first, cell, params)
        theirs = _address_of(second, cell, params)
    except (TypeError, ValueError, isl.Error):
        return None
    if mine is None and theirs is None:
        return None
    cell_text = _cell_words(first, cell)
    if mine is None:
        said = f"{second.name} stores {cell_text} at {theirs}, and {first.name} none"
    elif theirs is None:
        said = f"{first.name} stores {cell_text} at {mine}, and {second.name} none"
    else:
        said = (
            f"{first.name} stores {cell_text} at {mine}, and {second.name} at "
            f"{theirs}"
        )
    return said + _sizes_words(params)


def _labels(layout: Layout) -> tuple[str, ...]:
    """The names a witness's cell is read with: the first piece's indices."""
    return tuple(layout.pieces[0].names)


def layout(*fns: Any) -> Layout:
    """A layout of one function, or of several, each over its own cells."""
    if not fns:
        raise LayoutError("layout() takes the functions of the layout")
    return Layout([_piece(fn) for fn in fns])


_TAG = re.compile(r"^N(\d+)$")


def dim_tags(tags: str, of: Layout) -> Layout:
    """The layout loopy's ``dim_tags`` give the cells of ``of``."""

    parts = [part.strip() for part in tags.split(",")]
    levels = []
    for part in parts:
        found = _TAG.match(part)
        if found is None:
            raise LayoutError(
                f"dim_tags {tags!r}: {part!r} is no nesting level; loopy writes "
                "one per axis, N0 the fastest, as 'N3,N0,N1,N2'"
            )
        levels.append(int(found.group(1)))
    if len(of.pieces) != 1:
        raise LayoutError(
            f"dim_tags {tags!r} lay out a box, and {of.name} has pieces"
        )
    (piece,) = of.pieces
    if len(levels) != len(piece.names) or sorted(levels) != list(range(len(levels))):
        raise LayoutError(
            f"dim_tags {tags!r} give {len(levels)} levels for the {len(piece.names)} "
            f"axes of {of.name}, and loopy wants one per axis, N0 to "
            f"N{len(piece.names) - 1}, each once"
        )
    from lanky.terms import evaluate_annotations

    evaluated = evaluate_annotations(piece.fn)
    if set(evaluated) - {"return"} != set(piece.names):
        raise LayoutError(
            f"dim_tags {tags!r} lay out a box, one Fin per axis, and the cells "
            f"of {of.name} are a domain"
        )
    extents = [evaluated[name].bound for name in piece.names]
    stride: Any = 1
    # the stride as loopy's rule writes it, where Python folds 3 * 3 to 9
    product: Any = 1
    strides: dict[int, Any] = {}
    products: dict[int, Any] = {}
    for level in range(len(levels)):
        axis = levels.index(level)
        strides[axis] = stride
        products[axis] = product
        extent = extents[axis]
        if level < len(levels) - 1:
            # the next stride is the product of the extents nested inside it
            stride = extent if _unit(stride) else stride * extent
            product = extent if _unit(product) else _lanky_Product((product, extent))
    address = _sum_of_strides(piece.names, strides)
    written = _sum_of_strides(piece.names, products)
    from lanky.terms import structurally_equal

    _plain = _lower_plain

    if structurally_equal(_plain(written), _plain(address)) or not _same_address(
        written, address
    ):
        written = None
    shown = f"dim_tags {tags}"
    if isinstance(of.buffer, tuple):
        shape = components(of.buffer)
        if any(type(extent) is not int or extent <= 0 for extent in shape[1:]):
            raise LayoutError(
                f"dim_tags for {of.name} need fixed positive inner buffer extents"
            )
        offset = address
        inner = []
        for extent in reversed(shape[1:]):
            inner.append(_lanky_Remainder(offset, extent))
            offset = _lanky_FloorDiv(offset, extent)
        address = (offset, *reversed(inner))
        written = None
    tagged = Piece(
        _Named(piece.fn, shown),
        piece.names,
        piece.cells,
        address,
        piece.buffer,
        sizes=tuple(sorted(_sizes(address, piece.names))),
        extents=tuple(extents),
        written=written,
    )
    out = object.__new__(Layout)
    out.pieces = (tagged,)
    out.rank = len(piece.names)
    out.buffer = piece.buffer
    out.__wrapped__ = piece.fn
    out.line = of.line
    out.where = of.where
    out.module = of.module
    out._facts = ()
    out._shown = shown
    return out


def _sum_of_strides(names: Sequence[str], strides: dict[int, Any]) -> Any:
    """``strides[0] * names[0] + ...``, a stride of one left out."""
    from lanky.terms import Var

    terms = [
        Var(name) if _unit(strides[axis]) else strides[axis] * Var(name)
        for axis, name in enumerate(names)
    ]
    address: Any = terms[0]
    for term in terms[1:]:
        address = address + term
    return address
