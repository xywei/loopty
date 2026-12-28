"""Lowering dataclass, validation helpers, and mutable ``_Builder``."""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.backends.exprs import (
    ExpressionLowerer,
    _children,
    _converted,
    _is_literal,
    _Keys,
    _names_in,
    _order_is_prefix,
    _same_set,
    reductions_of,
    walk,
)
from loopty.backends.lower.domains import (
    _count_dtype,
    _domain_over,
    _domain_params,
    _offset_dtype,
    _outermost_reductions,
    _plain,
    _plus,
    _plus_one,
    _rename_params,
    _said,
    _total,
    _volume,
    _without_loops_ignored,
)
from loopty.backends.lower.targets import _TABLE_FLOATS
from loopty.backends.names import (
    C_LIBRARY_FUNCTIONS,
    C_LIBRARY_MACROS,
    HELPER_FUNCTION,
    KERNEL_NAMES_TAKEN,
    OPENCL_FAMILIES,
    OPENCL_FUNCTIONS,
    OPENCL_MACROS,
    OPENCL_TYPES,
    RESERVED_PREFIX,
    STDINT_TYPE,
    is_reserved,
    meaning,
)
from loopty.backends.targets import LoweringError, numpy_dtype
from loopty.ir.domain import STORAGES, Union
from loopty.ir.expr import (
    CALL_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import (
    DirectBound,
    _bound_rows,
    direct_bounds,
    ragged_bound_params,
)
from loopty.ir.idx import linearize
from loopty.ir.library import called_symbols
from loopty.ir.names import rename
from loopty.ir.operations import OPERATIONS
from loopty.ir.packing import packed_place
from loopty.ir.promotion import Promotion
from loopty.ir.term import (
    Access,
    ArrType,
    Reduction,
    Stmt,
    Term,
    count_param_names,
    declared_layout,
    free_name_sorts,
    free_name_sorts_message,
)

if TYPE_CHECKING:
    from loopy.symbolic import Reduction as LoopyReduction

    from loopty.ir.layout import Layout

@dataclass(frozen=True)
class Lowering:
    """A lowered term: the loopy kernel, and how to find one's way back."""

    term: Term
    kernel: Any
    insn_ids: dict[str, str]
    array_args: tuple[str, ...]
    value_args: tuple[str, ...]
    outputs: tuple[str, ...]
    ragged: dict[str, str]
    target: str = "c"
    reduction_inames: dict[str, tuple[str, ...]] = field(default_factory=dict)
    contraction: bool = True
    temporaries: tuple[str, ...] = ()
    storage: dict[str, str | Layout] = field(default_factory=dict)
    tables: dict[str, str] = field(default_factory=dict)
    bases: dict[str, tuple[str, int]] = field(default_factory=dict)
    checks: dict[str, str] = field(default_factory=dict)
    row_length_inits: dict[str, str] = field(default_factory=dict)
    temporary_sizes: dict[str, str] = field(default_factory=dict)
    sum_statements: dict[str, str] = field(default_factory=dict)
    math_policy: Any = None

    @property
    def name(self) -> str:
        """The kernel's name."""
        return self.term.name

    @property
    def results(self) -> tuple[str, ...]:
        """The outputs that are parameters of the term: every one but the flags."""
        return tuple(name for name in self.outputs if name not in self.checks)


def _reads_assignee(stmt: Stmt) -> bool:
    """Does the statement's expression read the very cell the statement writes?"""
    target = _render(stmt.assignee)
    for node in walk(stmt.expr):
        if isinstance(node, Access | SUBSCRIPT_TYPES) and _render(node) == target:
            return True
    return False


def _render(reference: Any) -> str:
    """A plain-pymbolic rendering of an array reference, for comparing two."""
    if isinstance(reference, Access):
        indices = tuple(_plain(index) for index in reference.indices)
        return f"{reference.array}{indices!r}"
    if isinstance(reference, SUBSCRIPT_TYPES) and isinstance(
        reference.aggregate, VAR_TYPES
    ):
        index = reference.index
        indices = tuple(
            _plain(i) for i in (index if isinstance(index, tuple) else (index,))
        )
        return f"{reference.aggregate.name}{indices!r}"
    return repr(reference)


@functools.cache
def _known_functions() -> frozenset[str]:
    """Every function name loopy resolves on a target loopty lowers for."""
    from loopy.library.function import get_loopy_callables
    from loopy.target.pyopencl import get_pyopencl_callables

    names = set(get_loopy_callables())
    for target in (lp.CTarget(), lp.OpenCLTarget()):
        names |= set(target.get_device_ast_builder().known_callables)
    names |= set(get_pyopencl_callables())
    names |= set(OPERATIONS)
    names.update(f"loopty_table_{dtype}" for dtype in _TABLE_FLOATS)
    return frozenset(names)


def is_library_name(name: str) -> bool:
    """Whether a function of this name collides with one the generated code sees."""
    if name in _known_functions() or name in C_LIBRARY_FUNCTIONS:
        return True
    if name in C_LIBRARY_MACROS or name in OPENCL_FUNCTIONS:
        return True
    if name in KERNEL_NAMES_TAKEN:
        return True
    return bool(
        STDINT_TYPE.match(name)
        or HELPER_FUNCTION.match(name)
        or OPENCL_FAMILIES.match(name)
        or OPENCL_MACROS.match(name)
        or OPENCL_TYPES.match(name)
    )



def _sanitize(name: str) -> str:
    """A loopy-safe identifier: every non-word character becomes an underscore."""
    return re.sub(r"\W", "_", name)


def _refuse_colliding_ids(term: Term) -> None:
    """Refuse two statements whose ids spell one instruction id (#88)."""
    seen: dict[str, str] = {}
    for stmt in term.stmts:
        insn_id = _sanitize(stmt.id)
        first = seen.get(insn_id)
        if first is None:
            seen[insn_id] = stmt.id
            continue
        both = (
            f"two statements have the id {stmt.id!r}"
            if first == stmt.id
            else f"statements {first!r} and {stmt.id!r} both spell the "
            f"instruction id {insn_id!r}"
        )
        raise LoweringError(
            f"{both} in {term.name}. A statement is lowered as the instruction "
            "named by its id, with every character other than a letter, a "
            "digit or an underscore written '_', and loopy needs one "
            "instruction per id: give the statements ids that stay apart"
        )


def _kernel_name(name: str, taken: Sequence[str], language: str = "c") -> str:
    """A C-safe function name for a lowered term, renamed where it has to be."""
    base = _sanitize(name)
    if not base or base[0].isdigit():
        base = f"k_{base}"
    elif RESERVED_PREFIX.match(base):
        # ``_Generic`` stays reserved with any suffix, so it gets a prefix.
        base = f"k{base}"
    taken = set(taken)

    def clashes(candidate: str) -> bool:
        return (
            candidate in taken
            or is_reserved(candidate)
            or is_library_name(candidate)
            or meaning(candidate, language) is not None
        )

    if not clashes(base):
        return base
    candidate = f"{base}_knl"
    if clashes(candidate):
        # A family of OpenCL C's built-ins takes in any ending (``atomic_add``
        candidate = f"knl_{base}"
    while clashes(candidate):
        candidate = f"{candidate}_"
    return candidate


def _called_functions(term: Term) -> frozenset[str]:
    """The C library functions the code generated for ``term`` may call."""
    names: set[str] = set()

    def forms(function: str) -> set[str]:
        return {
            spelled
            for base in (function, f"c{function}")
            for spelled in (base, f"{base}f", f"{base}l")
        }

    from lanky.terms import Abs

    for stmt in term.stmts:
        sources = (stmt.expr, stmt.guard, tuple(stmt.assignee.indices))
        for node in walk(sources):
            if isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
                names |= forms(node.function.name)
                names |= called_symbols(node.function.name)
                if node.function.name == "abs":
                    names |= forms("fabs")
            elif isinstance(node, Abs):
                names |= forms("abs") | forms("fabs")
            elif isinstance(node, POWER_TYPES):
                names |= forms("pow")
    return frozenset(names)


def _refuse_free_name_sorts(term: Term) -> None:
    """Refuse a parameter whose sort is a free name, such as ``Var("float")``."""
    found = free_name_sorts(term.params)
    if found:
        raise LoweringError(free_name_sorts_message(term.name, term.params, found))


def _refuse_bounds_over_reduction_binders(term: Term, builder: _Builder) -> None:
    """Refuse a nested reduction whose bound is read off an outer reduction's binder."""
    reflected = dict(term.reflected)
    families = builder.counts_families
    for stmt in term.stmts:
        for outer in reductions_of(stmt.expr):
            binders = set(outer.inames)
            spelled = {
                spelling: (f"{counts}[{binder}]", {binder})
                for counts in families
                for binder in binders
                for spelling in count_param_names(counts, binder)
            }
            for inner in reductions_of(outer.body):
                for param in _domain_params(inner.domain):
                    if param in reflected:
                        depends = _names_in(reflected[param]) & binders
                        if not depends:
                            continue
                        bound = str(_plain(reflected[param]))
                    elif param in spelled:
                        bound, depends = spelled[param]
                    else:
                        continue
                    over = ", ".join(sorted(depends))
                    raise LoweringError(
                        f"the statement {_said(term, stmt.id)} of {term.name} has a "
                        f"reduction over {', '.join(inner.inames)} bounded by "
                        f"{bound}, which depends on {over}, the binder of the "
                        "reduction it is nested in. A bound that is not affine "
                        "is computed inside the loop over the row it depends "
                        "on, and a reduction's binder has no loop another "
                        "instruction can run in, so this nesting cannot be "
                        f"lowered. Write the reduction over {over} as a for "
                        "loop that accumulates into the output "
                        f"('for {over} in ...: out[...] += reduce_sum(...)'), "
                        f"or keep each inner sum in a cell indexed by {over} "
                        f"('rows[{over}] = reduce_sum(...)' in that loop) and "
                        "reduce over those cells."
                    )


def _written_arrays(term: Term) -> tuple[str, ...]:
    """Arrays the term assigns to, in first-seen order."""
    names: list[str] = []
    for stmt in term.stmts:
        if stmt.assignee.array not in names:
            names.append(stmt.assignee.array)
    return tuple(names)


class _Builder:
    """Mutable scratch space for one lowering; see :func:`lower_generic`."""

    def __init__(
        self,
        term: Term,
        target: str,
        layouts: Mapping[str, str | Layout] | None = None,
        *,
        fast_math: bool = False,
    ) -> None:
        self.term = term
        self.target = target
        self.fast_math = fast_math
        self.direct_bounds: dict[str, list[DirectBound]] = {}
        for stmt in term.stmts:
            for site in direct_bounds(stmt, term):
                if any(loop not in stmt.inames for loop in site.inames):
                    raise LoweringError(
                        f"the bound {site.value} at {stmt.where} depends on a "
                        "reduction binder. Write the outer sum as a statement loop "
                        "so its body "
                        "can compute the bound"
                    )
                self.direct_bounds.setdefault(site.name, []).append(site)
        self.bit_tables = {
            name: values.dtype
            for name, values in term.tables if values.words is not None
        }
        #: Parameters and a program's temporaries alike: an access is lowered
        self.arr_types: dict[str, ArrType] = term.array_types
        self.scalar_types: dict[str, Any] = {
            name: typ for name, typ in term.params if not isinstance(typ, ArrType)
        }
        self.written = _written_arrays(term)
        #: The row lengths the body reads as values, ``val.dom[r].size``, each
        rows = _bound_rows(term) if term.lengths_read else {}
        self.row_lengths: dict[str, tuple[str, Any]] = {
            name: rows[name] for name in term.lengths_read
        }
        self.ragged: dict[str, str] = {}
        #: The layout of every array over a domain, and the argument holding
        self.storage = _storage_plan(term, layouts)
        self.tables: dict[str, str] = {}
        self.temporary_sizes: dict[str, str] = {}
        #: The value arguments holding where a piece of a union starts, where
        self.bases: dict[str, tuple[str, int]] = {}
        self.extra_domains: list[isl.Set] = []
        self.extra_args: list[Any] = []
        self.value_args: list[str] = []
        self._ragged_bounds: dict[str, tuple[str, str]] | None = None
        #: Per reduction, the binders it had to rename, its domain over the
        self.reduction_renames: dict[tuple[str, int], dict[str, str]] = {}
        self.reduction_domains: dict[tuple[str, int], isl.Set] = {}
        self.extra_inames: set[str] = set()
        #: The binders of each statement's sums, by statement id.
        self._binders: dict[str, set[str]] = {}
        #: The private temporaries that hold a statement's sums once each
        self.shared_sums: set[str] = set()
        self.shared_scalars: set[str] = set()
        #: Private scalar temporaries and per-statement specs for argmin/argmax.
        self.argext_temps: dict[str, np.dtype] = {}
        self.pending_argexts: list[tuple[Any, ...]] = []
        self.argext_inames: list[str] = []
        #: Cross-statement and explicit-``let`` reduction hoisting plan;
        self.forced_hoisted_reductions: dict[tuple[str, int], str] = {}
        self.reused_reductions: dict[tuple[str, int], tuple[str, Reduction, str]] = {}
        #: Per-statement lowering scratch for shared/forced reductions and lets.
        self.used_shared_reductions: set[str] = set()
        self.forced_loopy_sums: dict[int, str] = {}
        self.statement_lets: dict[str, list[Any]] = {}
        self._renames: list[dict[str, str]] = []
        #: The statement whose expressions are being lowered, which is the
        self.statement: str | None = None
        #: The type numpy computes each operation in, and where the lowered
        self.promotion = Promotion(term)
        self.expr = ExpressionLowerer(self)


    def ragged_axis(self, name: str) -> int | None:
        """Index of the ragged axis of array ``name``, or ``None`` if dense."""
        typ = self.arr_types.get(name)
        if typ is None:
            return None
        for k, flag in enumerate(typ.ragged):
            if flag:
                return k
        return None

    @property
    def counts_families(self) -> tuple[str, ...]:
        """The counts array of every ragged parameter, in signature order."""
        names: list[str] = []
        for name in self.arr_types:
            if self.ragged_axis(name) is None:
                continue
            counts = self.counts_name(name)
            if counts not in names:
                names.append(counts)
        return tuple(names)

    @property
    def ragged_bound_params(self) -> dict[str, tuple[str, str]]:
        """Domain parameters standing for a ragged bound: name -> counts, iname."""
        if self._ragged_bounds is None:
            # The counts families first: a ragged axis that names no counts
            # array is refused here, with the reason, as it always was.
            self.counts_families  # noqa: B018 - raises for an unnamed bound
            self._ragged_bounds = ragged_bound_params(self.term)
        return self._ragged_bounds

    def count_param_spellings(self, counts: str, iname: str) -> tuple[str, ...]:
        """Every name this one ragged bound could go by, most direct first."""
        names = list(count_param_names(counts, iname))
        for symbol, pair in self.ragged_bound_params.items():
            if pair == (counts, iname) and symbol not in names:
                names.append(symbol)
        return tuple(names)

    def counts_name(self, name: str) -> str:
        """The name of the counts family of a ragged array's ragged axis."""
        typ = self.arr_types[name]
        axis = self.ragged_axis(name)
        assert axis is not None
        size = typ.axes[axis]
        if isinstance(size, VAR_TYPES):
            return size.name
        raise LoweringError(
            f"the ragged axis of {name} is bounded by {size!r}; a ragged bound "
            "must name the counts array so that its offsets can be found"
        )

    def row_length(self, counts: str, row: Any) -> Any:
        """The length of row ``row`` of the ragged family ``counts``, computed."""
        if counts in dict(self.term.params):
            value: Any = prim.Subscript(prim.Variable(counts), (row,))
        else:
            array = next(
                name
                for name in self.arr_types
                if self.ragged_axis(name) is not None
                and self.counts_name(name) == counts
            )
            offsets = prim.Variable(self.offsets_for(array))
            value = prim.Subscript(offsets, (row + 1,)) - prim.Subscript(
                offsets, (row,)
            )
        return _converted(value, _count_dtype(self.target))

    def offsets_for(self, name: str) -> str:
        """The offsets argument that flattens array ``name``."""
        if name in self.ragged:
            return self.ragged[name]
        counts = self.counts_name(name)
        declared = self.term.offsets_of(counts)
        if declared is not None:
            self.ragged[name] = declared
            return declared
        candidate = f"off_{counts}"
        used = set(self.term.param_names) | set(self.term.sizes)
        used |= {temporary for temporary, _ in self.term.temporaries}
        used |= {name for name, _ in self.term.stored_counts}
        used |= {name for name, _ in self.term.tables}
        used |= {symbol for symbol, _ in self.term.reflected}
        for stmt in self.term.stmts:
            used |= set(stmt.inames)
            for reduction in reductions_of(stmt.expr):
                used |= set(reduction.inames)
        while candidate in used:
            candidate = f"{candidate}_"
        typ = self.arr_types[name]
        outer = typ.axes[0]
        self.extra_args.append(
            lp.GlobalArg(
                candidate,
                _offset_dtype(self.target),
                shape=(_plus_one(outer),),
                is_input=True,
                is_output=False,
            )
        )
        self.ragged[name] = candidate
        return candidate

    def access(self, name: str, indices: tuple[Any, ...]) -> prim.Expression:
        """The flat-storage reference for an index tuple in index-type axes."""
        variable = prim.Variable(name)
        if name in self.bit_tables:
            dtype = self.bit_tables[name]
            words = (
                tuple(prim.Subscript(variable, (*indices, part)) for part in (0, 1))
                if dtype.kind == "c" else (prim.Subscript(variable, indices),)
            )
            return prim.Variable(f"loopty_table_{dtype.name}")(*words)
        typ = self.arr_types.get(name)
        if typ is not None and typ.domain is not None:
            return self.domain_access(name, typ, indices)
        axis = self.ragged_axis(name)
        if axis is None:
            if not indices:
                return variable
            return prim.Subscript(variable, indices)
        if axis != 1 or len(indices) != 2:
            raise LoweringError(
                f"{name} is ragged in axis {axis} with {len(indices)} indices; "
                "only a two-axis ragged array (row, fiber) is lowered today"
            )
        offsets = self.offsets_for(name)
        flat = prim.Subscript(prim.Variable(offsets), (indices[0],)) + indices[1]
        return prim.Subscript(variable, (flat,))

    def domain_access(
        self, name: str, typ: ArrType, indices: tuple[Any, ...]
    ) -> prim.Expression:
        """The reference into an array over a domain, through its layout."""
        # A logical uint64 cell is converted only after its access was proved
        # or checked. Combining it with signed strides otherwise gives float64.
        indices = tuple(
            _converted(index, np.dtype(np.int64))
            if isinstance(index, SUBSCRIPT_TYPES)
            and isinstance(index.aggregate, VAR_TYPES)
            and (source := self.arr_types.get(index.aggregate.name)) is not None
            and numpy_dtype(source.dtype) == np.dtype(np.uint64) else index
            for index in indices
        )
        domain = typ.domain
        if typ.layout is not None:
            return prim.Subscript(
                prim.Variable(name), typ.layout.physical_indices(indices)
            )
        union = isinstance(domain, Union)
        pieces = domain.pieces if union else (domain,)
        if union:
            position = indices[0]
            if not isinstance(position, int | np.integer):
                raise LoweringError(
                    f"{name} is indexed by {position!r} in its piece, and the "
                    f"piece of the union {domain} is chosen by an integer"
                )
            position = int(position)
            rest = tuple(indices[1 : 1 + pieces[position].ndim])
        else:
            position, rest = 0, tuple(indices)
        variable = prim.Variable(name)
        boxes = [tuple(_plain(extent) for extent in piece.box()) for piece in pieces]
        if self.storage[name] == "box":
            if not union:
                if box_is_shape(domain):
                    return prim.Subscript(variable, rest)
                # A flat buffer, addressed row-major in the box: the address
                # of a point is the same term, and no extent is a shape.
                return prim.Subscript(variable, (linearize(rest, boxes[0]),))
            base = self.piece_base(name, position, boxes, "box")
            flat = _plus(base, linearize(rest, boxes[position]))
            return prim.Subscript(variable, (flat,))
        place = None if union else packed_place(domain)
        if place is not None:
            return prim.Subscript(variable, (_plain(place.at(rest)),))
        rows = [box[:-1] for box in boxes]
        base = self.piece_base(name, position, rows, "packed")
        entry = _plus(base, linearize(rest[:-1], rows[position]) if rest[:-1] else 0)
        start = prim.Subscript(prim.Variable(self.table_for(name)), (entry,))
        return prim.Subscript(variable, (_plus(start, rest[-1]),))

    def piece_base(
        self, name: str, position: int, boxes: Sequence[Sequence[Any]], storage: str
    ) -> Any:
        """Where piece ``position`` of the union ``name`` starts in its buffer."""
        if position == 0:
            return 0
        domain = self.arr_types[name].domain
        known = True
        for piece, box in zip(domain.pieces[:position], boxes, strict=False):
            known = known and all(piece.extents_never_negative()[: len(box)])
        if known:
            return _total(_volume(box) for box in boxes[:position])
        for argument, key in self.bases.items():
            if key == (name, position):
                return prim.Variable(argument)
        argument = self.fresh_argument(f"base_{name}_{position}")
        self.bases[argument] = (name, position)
        return prim.Variable(argument)

    def fresh_argument(self, base: str) -> str:
        """``base``, suffixed while it is a name the kernel already uses."""
        taken = set(dict(self.term.params)) | set(self.term.sizes)
        taken.update(name for name, _ in self.term.stored_counts)
        taken.update(name for name, _ in self.term.tables)
        taken.update(name for name, _ in self.term.temporaries)
        taken |= {iname for stmt in self.term.stmts for iname in stmt.inames}
        taken |= {symbol for symbol, _ in self.term.reflected}
        taken |= {arg.name for arg in self.extra_args}
        taken |= set(self.bases) | set(self.temporary_sizes.values())
        candidate = base
        while candidate in taken:
            candidate = f"{candidate}_"
        return candidate

    def table_for(self, name: str) -> str:
        """The argument holding the table of row starts of a packed array."""
        if name in self.tables:
            return self.tables[name]
        candidate = self.fresh_argument(f"off_{name}")
        self.extra_args.append(
            lp.GlobalArg(
                candidate,
                np.dtype(np.int32),
                shape=None,
                is_input=True,
                is_output=False,
            )
        )
        self.tables[name] = candidate
        return candidate


    def plan_reductions(self) -> None:
        """Give every reduction binders that are its own in the generated kernel."""
        taken = set(self.term.sizes) | set(dict(self.term.params))
        taken |= set(dict(self.term.stored_counts))
        taken |= set(dict(self.term.temporaries))
        taken |= set(dict(self.term.tables))
        taken |= {iname for stmt in self.term.stmts for iname in stmt.inames}
        taken |= {symbol for symbol, _ in self.term.reflected}
        for stmt in self.term.stmts:
            for reduction in reductions_of(stmt.expr):
                taken |= set(reduction.inames)
        self._plan_shared_reductions(taken)
        owner: dict[str, str] = {}
        for stmt in self.term.stmts:
            for iname in stmt.inames:
                owner.setdefault(iname, stmt.id)
        for stmt in self.term.stmts:
            seen: dict[tuple[str, ...], list[tuple[isl.Set, tuple[str, ...]]]] = {}
            self._plan_in(stmt.id, stmt.expr, {}, owner, seen, taken)

    def _plan_shared_reductions(self, taken: set[str]) -> None:
        """Identify reductions shared across statements or bound with ``let``."""
        key = _Keys()
        layout = declared_layout(self.term.params, self.term.offsets)
        reflected = dict(self.term.reflected)
        counts_to_arrays: dict[str, set[str]] = {}
        for arr_name, (counts, offsets) in layout.items():
            if counts is not None:
                bucket = counts_to_arrays.setdefault(counts, set())
                bucket.add(counts)
                if offsets is not None:
                    bucket.add(offsets)
            if offsets is not None:
                counts_to_arrays.setdefault(arr_name, set()).add(offsets)

        def reduction_reads(red: Reduction) -> frozenset[str]:
            reads: set[str] = set()
            for node in walk(red.body):
                if isinstance(node, Access):
                    reads.add(node.array)
                elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                    node.aggregate, VAR_TYPES
                ):
                    reads.add(node.aggregate.name)
            for arr_name in list(reads):
                pair = layout.get(arr_name)
                if pair is not None:
                    counts, offsets = pair
                    if counts is not None:
                        reads.add(counts)
                    if offsets is not None:
                        reads.add(offsets)
            for sub in reductions_of(red):
                for param in _domain_params(sub.domain):
                    if param in reflected:
                        for node in walk(reflected[param]):
                            if isinstance(node, Access):
                                reads.add(node.array)
                            elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                                node.aggregate, VAR_TYPES
                            ):
                                reads.add(node.aggregate.name)
                    for counts, arrs in counts_to_arrays.items():
                        if param.startswith(f"{counts}_") or param.startswith(
                            f"nl_{counts}_"
                        ):
                            reads.update(arrs)
            return frozenset(reads)

        def canonical_key(
            expr: Any,
            mapping: Mapping[str, str],
            domains: list[isl.Set],
            depth: int = 0,
        ) -> Any:
            if isinstance(expr, VAR_TYPES):
                return ("var", mapping.get(expr.name, expr.name))
            if isinstance(expr, Access):
                return (
                    "access",
                    expr.array,
                    tuple(
                        canonical_key(idx, mapping, domains, depth)
                        for idx in expr.indices
                    ),
                )
            if isinstance(expr, Reduction):
                canon_inames = tuple(
                    f"__r_{depth}_{k}" for k in range(len(expr.inames))
                )
                inner_map = {
                    **mapping,
                    **dict(zip(expr.inames, canon_inames, strict=True)),
                }
                dom = _domain_over(expr.domain, expr.inames)
                wanted = {
                    old: new
                    for old, new in inner_map.items()
                    if old != new
                    and (
                        dom.find_dim_by_name(isl.dim_type.set, old) >= 0
                        or dom.find_dim_by_name(isl.dim_type.param, old) >= 0
                    )
                }
                if wanted:
                    dom = rename(
                        dom, wanted, what="a reduction's domain during CSE"
                    )
                domains.append(dom)
                return (
                    "reduction",
                    expr.op,
                    expr.exactness,
                    len(expr.inames),
                    expr.unnarrowed,
                    canonical_key(expr.body, inner_map, domains, depth + 1),
                )
            if _is_literal(expr):
                return ("lit", key(expr))
            if isinstance(expr, EXPR_NODE_TYPES):
                return (
                    type(expr),
                    tuple(
                        canonical_key(child, mapping, domains, depth)
                        for child in _children(expr)
                    ),
                )
            if isinstance(expr, tuple | list):
                return (
                    type(expr),
                    tuple(
                        canonical_key(child, mapping, domains, depth)
                        for child in expr
                    ),
                )
            return ("other", key(expr))

        def has_reduction_in_condition(expr: Any) -> bool:
            for node in walk(expr):
                if isinstance(node, IF_TYPES) and reductions_of(node.condition):
                    return True
                if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
                    if any(reductions_of(child) for child in node.children[:-1]):
                        return True
            return False

        def outermost_in_stmt(expr: Any) -> list[tuple[Reduction, bool]]:
            found: list[tuple[Reduction, bool]] = []
            stack: list[tuple[Any, bool]] = [(expr, True)]
            while stack:
                node, uncond = stack.pop()
                if isinstance(node, Reduction):
                    if node.op not in ("argmin", "argmax"):
                        found.append((node, uncond))
                    continue
                if (
                    isinstance(node, CALL_TYPES)
                    and isinstance(node.function, VAR_TYPES)
                    and node.function.name == "imag"
                    and len(node.parameters) == 1
                ):
                    compiled = self.promotion.types(node.parameters[0])[1]
                    if compiled is not None and compiled.kind != "c":
                        # imag of a real expression lowers to 0 without emitting
                        # the operand, so its reductions are never evaluated.
                        continue
                if isinstance(node, IF_TYPES):
                    stack.append((node.else_, False))
                    stack.append((node.then, False))
                    stack.append((node.condition, uncond))
                    continue
                if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
                    operands = tuple(node.children)
                    for pos in reversed(range(len(operands))):
                        stack.append((operands[pos], uncond and pos == 0))
                    continue
                children = _children(node)
                if children:
                    stack.extend((child, uncond) for child in reversed(children))
            return found

        def guards_compatible(owner_stmt: Stmt, consumer_stmt: Stmt) -> bool:
            if owner_stmt.guard is None and consumer_stmt.guard is None:
                return _same_set(owner_stmt.domain, consumer_stmt.domain)
            if owner_stmt.guard is not None and consumer_stmt.guard is not None:
                if not _same_set(owner_stmt.domain, consumer_stmt.domain):
                    return False
                if key(owner_stmt.guard) != key(consumer_stmt.guard):
                    return False
                if owner_stmt.loop_domain is None and consumer_stmt.loop_domain is None:
                    return True
                return (
                    owner_stmt.loop_domain is not None
                    and consumer_stmt.loop_domain is not None
                    and _same_set(owner_stmt.loop_domain, consumer_stmt.loop_domain)
                )
            if owner_stmt.guard is None and consumer_stmt.guard is not None:
                consumer_loop = consumer_stmt.loop_domain or consumer_stmt.domain
                return _same_set(owner_stmt.domain, consumer_loop) and (
                    consumer_stmt.domain.is_subset(owner_stmt.domain)
                )
            return False

        @dataclass
        class _Cand:
            stmt: Stmt
            red: Reduction
            same_stmt_reds: list[Reduction]
            canon_shape: Any
            canon_domains: tuple[isl.Set, ...]
            dtype: np.dtype | None
            reads: frozenset[str]
            temp_name: str | None = None

        active: list[_Cand] = []
        used_names = set(taken)

        def alloc_temp(stmt_id: str, slot: int) -> str:
            base = f"sum_{_sanitize(stmt_id)}_{slot}"
            candidate = self.fresh_argument(base)
            suffix = 0
            while candidate in used_names:
                candidate = self.fresh_argument(f"{base}_{suffix}")
                suffix += 1
            used_names.add(candidate)
            return candidate

        def match_cand(
            cand: _Cand,
            shape: Any,
            doms: tuple[isl.Set, ...],
            dtype: np.dtype | None,
        ) -> bool:
            return (
                cand.canon_shape == shape
                and cand.dtype == dtype
                and len(cand.canon_domains) == len(doms)
                and all(
                    _same_set(a, b)
                    for a, b in zip(cand.canon_domains, doms, strict=True)
                )
            )

        for stmt in self.term.stmts:
            order_prefix = stmt.order[:-1] if stmt.order else ()
            active = [
                cand
                for cand in active
                if _order_is_prefix(
                    cand.stmt.order[:-1] if cand.stmt.order else (), stmt.order
                )
                and (
                    bool(cand.stmt.order and stmt.order)
                    or cand.stmt.inames == stmt.inames
                )
            ]

            cond_has_red = has_reduction_in_condition(stmt.expr)
            let_red_shapes: list[tuple[Any, tuple[isl.Set, ...], np.dtype | None]] = []
            for item in stmt.lets:
                if isinstance(item, Reduction):
                    doms: list[isl.Set] = []
                    shape = canonical_key(item, {}, doms)
                    let_red_shapes.append(
                        (shape, tuple(doms), self.promotion.types(item)[1])
                    )

            pending: list[_Cand] = []
            slot = 0
            for red, uncond in outermost_in_stmt(stmt.expr):
                doms = []
                shape = canonical_key(red, {}, doms)
                doms_t = tuple(doms)
                dtype = self.promotion.types(red)[1]

                is_let = any(
                    l_shape == shape
                    and l_dtype == dtype
                    and len(l_doms) == len(doms_t)
                    and all(
                        _same_set(a, b)
                        for a, b in zip(l_doms, doms_t, strict=True)
                    )
                    for l_shape, l_doms, l_dtype in let_red_shapes
                )
                if not stmt.inames and not is_let:
                    continue

                matched: _Cand | None = None
                for cand in active:
                    if (
                        cand.stmt.inames == stmt.inames
                        and (
                            not (cand.stmt.order and stmt.order)
                            or cand.stmt.order[:-1] == order_prefix
                        )
                        and guards_compatible(cand.stmt, stmt)
                        and match_cand(cand, shape, doms_t, dtype)
                    ):
                        matched = cand
                        break

                if matched is not None:
                    if matched.temp_name is None:
                        matched.temp_name = alloc_temp(
                            matched.stmt.id, len(self.forced_hoisted_reductions)
                        )
                        for owner_red in matched.same_stmt_reds:
                            self.forced_hoisted_reductions[
                                (matched.stmt.id, id(owner_red))
                            ] = matched.temp_name
                    self.reused_reductions[(stmt.id, id(red))] = (
                        matched.stmt.id,
                        matched.red,
                        matched.temp_name,
                    )
                    continue

                if not uncond or cond_has_red:
                    continue

                existing = next(
                    (
                        cand
                        for cand in pending
                        if match_cand(cand, shape, doms_t, dtype)
                    ),
                    None,
                )
                if existing is not None:
                    existing.same_stmt_reds.append(red)
                    if existing.temp_name is not None:
                        self.forced_hoisted_reductions[(stmt.id, id(red))] = (
                            existing.temp_name
                        )
                    continue

                cand = _Cand(
                    stmt=stmt,
                    red=red,
                    same_stmt_reds=[red],
                    canon_shape=shape,
                    canon_domains=doms_t,
                    dtype=dtype,
                    reads=reduction_reads(red),
                )
                if is_let:
                    cand.temp_name = alloc_temp(stmt.id, slot)
                    slot += 1
                    self.forced_hoisted_reductions[(stmt.id, id(red))] = cand.temp_name
                pending.append(cand)

            written = stmt.assignee.array
            active = [cand for cand in active if written not in cand.reads]
            for cand in pending:
                if written not in cand.reads:
                    active.append(cand)

    def _copy_reused_renames(
        self,
        stmt_id: str,
        consumer_red: Reduction,
        owner_stmt_id: str,
        owner_red: Reduction,
    ) -> None:
        """Record a reused reduction's iname mapping from its owner's plan."""
        for c_red, o_red in zip(
            reductions_of(consumer_red), reductions_of(owner_red), strict=True
        ):
            o_rename = self.reduction_renames.get((owner_stmt_id, id(o_red)), {})
            o_chosen = tuple(o_rename.get(name, name) for name in o_red.inames)
            self.reduction_renames[stmt_id, id(c_red)] = {
                old: new
                for old, new in zip(c_red.inames, o_chosen, strict=True)
                if old != new
            }

    def reused_reduction(self, reduction: Reduction) -> str | None:
        """Temporary name if ``reduction`` reuses an earlier statement's hoisted sum."""
        if self.statement is None:
            return None
        entry = self.reused_reductions.get((self.statement, id(reduction)))
        if entry is None:
            return None
        temp_name = entry[2]
        self.used_shared_reductions.add(temp_name)
        return temp_name

    def note_forced_reduction(
        self, reduction: Reduction, lowered: LoopyReduction
    ) -> None:
        """Record a pre-assigned temporary name when ``reduction`` must be hoisted."""
        if self.statement is None:
            return
        temp_name = self.forced_hoisted_reductions.get(
            (self.statement, id(reduction))
        )
        if temp_name is not None:
            self.forced_loopy_sums[id(lowered)] = temp_name

    def _loops_left_out(self, stmt_id: str, domain: isl.Set) -> isl.Set:
        """A reduction's ``domain`` without the loops of its statement it ignores."""
        stmt = next(s for s in self.term.stmts if s.id == stmt_id)
        binders = self._binders.get(stmt_id)
        if binders is None:
            binders = {
                name
                for reduction in reductions_of(stmt.expr)
                for name in reduction.inames
            }
            self._binders[stmt_id] = binders
        binders = binders | self.extra_inames
        return _without_loops_ignored(
            domain,
            _domain_over(stmt.domain, stmt.inames),
            known={*self.term.sizes, *self.scalar_types, *binders},
        )

    def _plan_in(
        self,
        stmt_id: str,
        expr: Any,
        renaming: Mapping[str, str],
        owner: dict[str, str],
        seen: dict[tuple[str, ...], list[tuple[isl.Set, tuple[str, ...]]]],
        taken: set[str],
    ) -> None:
        """Plan the reductions of ``expr``, outermost first."""
        for reduction in _outermost_reductions(expr):
            reused = self.reused_reductions.get((stmt_id, id(reduction)))
            if reused is not None:
                owner_stmt_id, owner_red, _temp_name = reused
                self._copy_reused_renames(stmt_id, reduction, owner_stmt_id, owner_red)
                continue
            names = tuple(reduction.inames)
            domain = self._loops_left_out(
                stmt_id,
                _rename_params(_domain_over(reduction.domain, names), renaming),
            )
            known = seen.setdefault(names, [])
            chosen: tuple[str, ...] | None = None
            if all(owner.get(name, stmt_id) == stmt_id for name in names):
                for other, allocated in known:
                    if _same_set(domain, other):
                        chosen = allocated
                        break
                if chosen is None and not any(name in owner for name in names):
                    chosen = names
            else:
                # Binders another statement has: fresh ones, and the same fresh
                for other, allocated in known:
                    if allocated != names and _same_set(domain, other):
                        chosen = allocated
                        break
            if chosen is None:
                chosen = self._fresh_inames(names, taken)
            if not any(allocated == chosen for _other, allocated in known):
                known.append((domain, chosen))
            for name in chosen:
                owner.setdefault(name, stmt_id)
            rename = {
                old: new for old, new in zip(names, chosen, strict=True) if old != new
            }
            self.reduction_renames[stmt_id, id(reduction)] = rename
            self.reduction_domains[stmt_id, id(reduction)] = _domain_over(
                domain, chosen
            )
            self.extra_inames.update(chosen)
            self._plan_in(
                stmt_id, reduction.body, {**renaming, **rename}, owner, seen, taken
            )

    @staticmethod
    def _fresh_inames(names: Sequence[str], taken: set[str]) -> tuple[str, ...]:
        """Fresh loopy inames for a reduction whose binders are already spoken for."""
        out: list[str] = []
        for stem in names:
            suffix = 0
            candidate = f"{stem}_{suffix}"
            while candidate in taken:
                suffix += 1
                candidate = f"{stem}_{suffix}"
            taken.add(candidate)
            out.append(candidate)
        return tuple(out)

    def reduction_rename(
        self, reduction: Reduction, statement: str | None = None
    ) -> dict[str, str]:
        """How this reduction's binders were renamed, if they were."""
        key = (self.statement if statement is None else statement, id(reduction))
        return self.reduction_renames.get(key, {})

    def push_renaming(self, renaming: Mapping[str, str]) -> None:
        """Rename these variables while the reduction's body is lowered."""
        self._renames.append(dict(renaming))

    def pop_renaming(self) -> None:
        """Close the innermost renaming."""
        self._renames.pop()

    def rename(self, name: str) -> str:
        """The loopy name of a variable, innermost renaming first."""
        for renaming in reversed(self._renames):
            if name in renaming:
                return renaming[name]
        return name


    def add_reduction_domain(
        self, reduction: Reduction, inames: Sequence[str] | None = None
    ) -> None:
        """Record a reduction's iteration domain as a domain of the kernel."""
        planned = self.reduction_domains.get((self.statement, id(reduction)))
        if planned is not None:
            self.extra_domains.append(planned)
            return
        names = tuple(reduction.inames) if inames is None else tuple(inames)
        self.extra_domains.append(_domain_over(reduction.domain, names))

    def add_binder_domains(self, binders: Sequence[Any]) -> None:
        """Record domains for a lanky ``Sum`` the tracer did not convert."""
        for binder, domain in binders:
            size = getattr(domain, "bound", getattr(domain, "size", None))
            if size is None:
                raise LoweringError(
                    f"the binder {binder} of a lanky sum has no size to build a "
                    "domain from; trace the kernel so the reduction carries one"
                )
            from loopty.ir.idx import to_set

            self.extra_domains.append(to_set((size,), names=(binder.name,)))


def _storage_plan(
    term: Term, layouts: Mapping[str, str | Layout] | None
) -> dict[str, str | Layout]:
    """Each domain array's layout, with scheduled choices overriding declarations."""
    arrays = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    plan = {
        name: typ.layout or "box"
        for name, typ in arrays.items()
        if typ.domain is not None
    }
    made = {name: typ for name, typ in term.temporaries if typ.domain is not None}
    plan.update((name, typ.layout or "box") for name, typ in made.items())
    for name, storage in (*term.temporary_storage, *(layouts or {}).items()):
        if name not in plan:
            raise LoweringError(
                f"{name} is not an array over a Where, Sigma or union domain of "
                f"{term.name}, so it has no layout to choose; a dense or ragged "
                "array is stored one way"
            )
        declared = (made[name] if name in made else arrays[name]).layout
        if declared is not None:
            if storage is not declared:
                raise LoweringError(
                    f"{name} declares storage through "
                    f"{declared.name} in its type"
                )
            continue
        if storage not in STORAGES:
            raise LoweringError(
                f"an array over a domain is stored "
                f"{' or '.join(map(repr, STORAGES))}, not {storage!r}"
            )
        plan[name] = storage
    return plan


def box_is_shape(domain: Any) -> bool:
    """Whether a single domain stored boxed is an array of the box's shape."""
    return not isinstance(domain, Union) and all(domain.extents_never_negative())


def _refuse_packed_without_interval_rows(term: Term, builder: _Builder) -> None:
    """Refuse a packed array whose domain has a row that is not an interval."""
    for name, storage in builder.storage.items():
        if storage != "packed":
            continue
        domain = builder.arr_types[name].domain
        pieces = domain.pieces if isinstance(domain, Union) else (domain,)
        for piece in pieces:
            if piece.rows_are_intervals():
                continue
            raise LoweringError(
                f"{name} of {term.name} is stored packed, a row at a time from "
                f"its first column, and a row of {piece} is not an interval "
                "for every size: a constraint with a remainder or a floor "
                "division skips columns inside a row. Store it boxed."
            )

