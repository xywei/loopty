"""Dependence relations, updates, and work-item placement analysis."""

from __future__ import annotations

import itertools
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from pymbolic.mapper.substitutor import substitute

from loopty import _lazy_module
from loopty.ir import idx
from loopty.schedule.helpers import (
    _HOST_TAGS,
)
from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.records import _Draft, _loopy_tag
from loopty.schedule.space import _Layout
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)

if TYPE_CHECKING:
    import islpy as isl

    from loopty.ir.term import Stmt, Term
    from loopty.verify.reduction_endpoints import ReductionEndpoints
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_named: Any = _lazy_module("loopty.verify.named", globals(), "_named")


def _default_reduction_endpoints() -> Any:
    from loopty.verify.reduction_endpoints import ReductionEndpoints

    return ReductionEndpoints()


@dataclass(frozen=True)
class _CarriedRead:
    """The two original read sites that supply a read moved by substitution."""

    producer: str
    producer_indices: tuple[Any, ...]
    reader_indices: tuple[Any, ...]


@dataclass(frozen=True)
class _Dep:
    """One dependence: which instances, through which cell of which array."""

    kind: str  # "raw", "war", "waw", or "update" (see _updates)
    array: str
    source: str  # statement id
    sink: str
    source_indices: tuple[Any, ...]
    sink_indices: tuple[Any, ...]
    relation: isl.Map
    source_part: str = ""
    sink_part: str = ""
    carried_read: _CarriedRead | None = None
    #: The placement of a window the two accesses share a slot of, for a
    window: Any = None
    #: The array a substitution computes where it is read, for a dependence
    through: str = ""
    # A sum inside the same instance reports the written cell at both ends.
    # Keep the actual read expression to select its independent Lean part.
    within_read: tuple[Any, ...] | None = None
    #: Dependence role: ``"value"`` (true flow), ``"storage"`` (WAR/WAW reuse),
    #: ``"update"`` (commuting update), or ``""`` (inferred from :attr:`kind`).
    role: str = ""

    @property
    def is_value(self) -> bool:
        """Whether this dependence is required by the mathematics (true value flow)."""
        return (self.role or ("value" if self.kind == "raw" else "storage")) == "value"

    @property
    def is_storage(self) -> bool:
        """Whether this dependence arises only from reusing storage (WAR/WAW)."""
        if self.role:
            return self.role == "storage"
        return self.kind in ("war", "waw")

    def verbs(self) -> tuple[str, str]:
        """How to say, in the rejection message, what each end did."""
        return {
            "raw": ("writes", "read"),
            "war": ("reads", "overwritten"),
            "waw": ("writes", "also written"),
            "update": ("updates", "also updated"),
        }[self.kind]


def _accesses(
    stmt: Stmt, term: Term
) -> list[tuple[str, str, tuple[Any, ...], str]]:
    """Every array reference of a statement, as ``(kind, array, indices, part)``."""
    from loopty.ir.flow import statement_accesses

    own = len(stmt.inames)
    out: list[tuple[str, str, tuple[Any, ...], str]] = []
    for array, indices, kind, inames, _domain in statement_accesses(stmt, term):
        part = "" if len(inames) == own else "sum" if len(inames) > own else "row"
        if kind == "acc":
            out.append(("write", array, tuple(indices), part))
            out.append(("read", array, tuple(indices), part))
        else:
            out.append((kind, array, tuple(indices), part))
    return out


def _index_text(expr: Any, renaming: dict[str, Any], allowed: set[str]) -> str | None:
    """An index expression as isl text, or ``None`` when it has to be widened."""
    from loopty.schedule.records import _plain_expr

    try:
        plain_renaming = {k: _plain_expr(v) for k, v in renaming.items()}
        plain = substitute(_plain_expr(expr), plain_renaming)
    except Exception:  # pragma: no cover - defensive against exotic terms
        return None
    if not idx.is_affine(plain):
        return None
    free = set(idx.size_params([plain]))
    if not free <= allowed:
        return None
    try:
        return idx.isl_expr(plain)
    except Exception:  # pragma: no cover - is_affine already ruled this out
        return None


def _scoped_indices(
    term: Term, array: str, indices: Sequence[Any]
) -> tuple[Any, ...]:
    """Prepend enclosing scope loop variables for a ``ScopedTemp`` array."""
    scope = term.scope_of(array)
    if not scope:
        return tuple(indices)
    return (*(prim.Variable(name) for name in scope), *indices)


def _same_cell(
    a: Stmt,
    b: Stmt,
    a_indices: Sequence[Any],
    b_indices: Sequence[Any],
    layout: _Layout,
    params: set[str],
    distinct: frozenset[str] = frozenset(),
) -> isl.Map:
    """The pairs of an instance of ``a`` and one of ``b`` that touch one cell."""
    width = layout.width
    source_dims = ", ".join(["s'", *(f"x{k}'" for k in range(width))])
    target_dims = ", ".join(["s_'", *(f"y{k}'" for k in range(width))])
    renaming_a = {
        iname: prim.Variable(f"x{k}'") for k, iname in enumerate(layout.coords[a.id])
    }
    allowed_a = {f"x{k}'" for k in range(len(layout.coords[a.id]))} | params
    renaming_b = {
        iname: prim.Variable(f"y{k}'") for k, iname in enumerate(layout.coords[b.id])
    }
    allowed_b = {f"y{k}'" for k in range(len(layout.coords[b.id]))} | params
    constraints = [f"s' = {layout.index(a.id)}", f"s_' = {layout.index(b.id)}"]
    if distinct:
        from loopty.ir.flow import index_coordinates

        left_keys, left_at = index_coordinates(a_indices, distinct, a.inames)
        right_keys, right_at = index_coordinates(b_indices, distinct, b.inames)
        if left_keys and left_keys == right_keys:
            a_indices, b_indices = left_at, right_at
    for a_index, b_index in zip(a_indices, b_indices, strict=True):
        left = _index_text(a_index, renaming_a, allowed_a)
        right = _index_text(b_index, renaming_b, allowed_b)
        if left is None or right is None:
            continue
        constraints.append(f"{left} = {right}")
    return isl.Map(
        f"[{', '.join(sorted(params))}] -> "
        f"{{ [{source_dims}] -> [{target_dims}] : {' and '.join(constraints)} }}"
    )


def _direct_axes(
    coordinates: tuple[str, ...], indices: Sequence[Any]
) -> tuple[int, ...] | None:
    """The padded instance axes of a direct subscript, after the statement id."""
    if all(isinstance(i, VAR_TYPES) and i.name in coordinates for i in indices):
        return tuple(1 + coordinates.index(i.name) for i in indices)
    return None


def _dependences(
    term: Term,
    layout: _Layout,
    instances: isl.Set,
    before: isl.Map,
    params: set[str],
) -> tuple[_Dep, ...]:
    """The dependence relation, defined from the term's footprints."""
    out: list[_Dep] = []
    # Each statement's accesses once: listing them walks the whole statement,
    from loopty.ir.flow import statement_accesses
    from loopty.verify import window as win

    listed = []
    for stmt in term.stmts:
        own = len(stmt.inames)
        entries = []
        for name, indices, kind, inames, domain in statement_accesses(stmt, term):
            part = "" if len(inames) == own else "sum" if len(inames) > own else "row"
            idx_tuple = tuple(indices)
            direct = _direct_axes(
                layout.coords[stmt.id], _scoped_indices(term, name, idx_tuple)
            )
            kinds = ("write", "read") if kind == "acc" else (kind,)
            for one in kinds:
                entries.append(
                    (one, name, idx_tuple, part, direct, tuple(inames), domain)
                )
        listed.append(entries)
    # A table written out by its cells has thousands of reads: which references of
    # a statement touch an array, and which of them write it.
    touched: list[dict[str, list[int]]] = []
    written: list[dict[str, list[int]]] = []
    for entries in listed:
        touched.append({})
        written.append({})
        for k, (kind, name, *_rest) in enumerate(entries):
            touched[-1].setdefault(name, []).append(k)
            if kind != "read":
                written[-1].setdefault(name, []).append(k)
    uniform_cache: dict[tuple[int, int], isl.Map | None] = {}

    def _exact_access(stmt_idx: int, acc_idx: int) -> isl.Map | None:
        key = (stmt_idx, acc_idx)
        if key not in uniform_cache:
            stmt = term.stmts[stmt_idx]
            _, name, idx_tuple, part, _, acc_inames, acc_domain = listed[stmt_idx][
                acc_idx
            ]
            if part == "row":
                uniform_cache[key] = None
            else:
                try:
                    scoped = _scoped_indices(term, name, idx_tuple)
                    uniform_cache[key] = win.uniform_access(
                        stmt, stmt_idx, layout.width, acc_inames, acc_domain, scoped
                    )
                except Exception:  # noqa: BLE001 - fall back to conservative _same_cell
                    uniform_cache[key] = None
        return uniform_cache[key]

    families = {}
    for ia, (a, a_accesses) in enumerate(zip(term.stmts, listed, strict=True)):
        for ib, (b, b_accesses) in enumerate(zip(term.stmts, listed, strict=True)):
            selected = {}
            for ja, (a_kind, a_array, a_indices, a_part, left, _, _) in enumerate(
                a_accesses
            ):
                others = written if a_kind == "read" else touched
                for jb in others[ib].get(a_array, ()):
                    b_kind, b_array, b_indices, b_part, right, _, _ = b_accesses[jb]
                    if _updating(a, b, a_array, term):
                        continue
                    if len(a_indices) != len(b_indices):
                        continue
                    if left is not None and right is not None:
                        key = (left, right)
                        if key not in families:
                            family = before
                            for x, y in zip(left, right, strict=True):
                                family = family.equate(
                                    isl.dim_type.in_, x, isl.dim_type.out, y
                                )
                            families[key] = family
                        if key not in selected:
                            selected[key] = (
                                families[key]
                                .fix_val(isl.dim_type.in_, 0, ia)
                                .fix_val(isl.dim_type.out, 0, ib)
                            )
                        relation = selected[key]
                    else:
                        exact = None
                        if (
                            (a_part == "sum" or b_part == "sum")
                            and not term.distinct_inputs
                        ):
                            map_a = _exact_access(ia, ja)
                            map_b = _exact_access(ib, jb)
                            if map_a is not None and map_b is not None:
                                map_a, map_b = win._aligned(map_a, map_b)
                                exact = map_a.apply_range(map_b.reverse())
                        if exact is not None:
                            exact, inst_a, bef_a = win._aligned(
                                exact, instances, before
                            )
                            relation = (
                                exact.intersect_domain(inst_a)
                                .intersect_range(inst_a)
                                .intersect(bef_a)
                                .align_params(before.get_space())
                            )
                        else:
                            relation = (
                                _same_cell(
                                    a,
                                    b,
                                    _scoped_indices(term, a_array, a_indices),
                                    _scoped_indices(term, b_array, b_indices),
                                    layout,
                                    params,
                                    term.distinct_inputs,
                                )
                                .intersect_domain(instances)
                                .intersect_range(instances)
                                .intersect(before)
                            )
                    if relation.is_empty():
                        continue
                    kind = {
                        ("write", "read"): "raw",
                        ("read", "write"): "war",
                        ("write", "write"): "waw",
                    }[a_kind, b_kind]
                    out.append(
                        _Dep(
                            kind=kind,
                            array=a_array,
                            source=a.id,
                            sink=b.id,
                            source_indices=a_indices,
                            sink_indices=b_indices,
                            relation=relation.coalesce(),
                            source_part=a_part,
                            sink_part=b_part,
                        )
                    )
    return tuple(out)


def _updating(a: Stmt, b: Stmt, array: str, term: Term) -> bool:
    """Whether ``a`` and ``b`` both update ``array`` with the same commuting op."""
    from loopty.ir.term import commuting_op

    op_a = commuting_op(a, term)
    return (
        op_a is not None
        and op_a == commuting_op(b, term)
        and a.assignee.array == b.assignee.array == array
    )


def _updates(
    term: Term,
    layout: _Layout,
    instances: isl.Set,
    before: isl.Map,
    params: set[str],
) -> tuple[_Dep, ...]:
    """The pairs of updates of one cell, which commute and so need no order."""
    out: list[_Dep] = []
    for a in term.stmts:
        for b in term.stmts:
            array = a.assignee.array
            if not _updating(a, b, array, term):
                continue
            relation = (
                _same_cell(
                    a,
                    b,
                    _scoped_indices(term, array, a.assignee.indices),
                    _scoped_indices(term, array, b.assignee.indices),
                    layout,
                    params,
                    term.distinct_inputs,
                )
                .intersect_domain(instances)
                .intersect_range(instances)
                .intersect(before)
            )
            if relation.is_empty():
                continue
            out.append(
                _Dep(
                    kind="update",
                    array=array,
                    source=a.id,
                    sink=b.id,
                    source_indices=tuple(a.assignee.indices),
                    sink_indices=tuple(b.assignee.indices),
                    relation=relation.coalesce(),
                )
            )
    return tuple(out)


def _widened(dep: _Dep) -> bool:
    """Whether a subscript of either end is one isl cannot read, ``y[cell[c, j]]``."""
    return _unread(dep.source_indices) or _unread(dep.sink_indices)


def _unread(indices: Sequence[Any]) -> bool:
    """Whether a subscript of ``indices`` is one isl cannot read, ``cell[c, j]``."""
    from loopty.ir.flow import NonAffine, expr_text

    for index in indices:
        try:
            expr_text(_lower._plain(index), None, None)
        except (NonAffine, ValueError):
            return True
    return False


def _within_instances(
    term: Term, layout: _Layout, instances: isl.Set, params: set[str]
) -> tuple[_Dep, ...]:
    """The cells a statement's sums read that its own instruction then writes."""
    identity = isl.Map.identity(instances.get_space().map_from_set())
    identity = identity.intersect_domain(instances)
    out: list[_Dep] = []
    for stmt in term.stmts:
        accesses = _accesses(stmt, term)
        for r_kind, r_array, r_indices, r_part in accesses:
            if r_kind != "read" or r_part != "sum":
                continue
            for w_kind, w_array, w_indices, w_part in accesses:
                if w_kind != "write" or w_part != "" or w_array != r_array:
                    continue
                if len(r_indices) != len(w_indices):
                    continue
                relation = _same_cell(
                    stmt,
                    stmt,
                    _scoped_indices(term, r_array, r_indices),
                    _scoped_indices(term, w_array, w_indices),
                    layout,
                    params,
                ).intersect(identity)
                if relation.is_empty():
                    continue
                out.append(
                    _Dep(
                        kind="war",
                        array=r_array,
                        source=stmt.id,
                        sink=stmt.id,
                        source_indices=w_indices,
                        sink_indices=w_indices,
                        relation=relation.coalesce(),
                        source_part="sum",
                        sink_part="",
                        within_read=r_indices,
                    )
                )
    return tuple(out)


def _union(relations: Iterable[isl.Map]) -> isl.Map | None:
    """Union of dependence relations, or ``None`` when there are none."""
    # Unrolling can produce quadratically many access pairs. Combine
    out: isl.Map | None = None
    for first, *rest in itertools.batched(relations, 64):
        piece = first
        for relation in rest:
            piece = piece.union(relation)
        piece = piece.coalesce()
        out = piece if out is None else out.union(piece)
    return out if out is None else out.coalesce()


def _host_iterations(
    layout: _Layout, order: Sequence[str], tags: Mapping[str, str], reindex: isl.Map
):
    """Yield pairs in different and equal iterations of each OpenMP loop."""
    for name, tag in tags.items():
        if tag not in _HOST_TAGS or name not in order:
            continue
        outer = order[: order.index(name)]
        prefixes: dict[tuple[str, ...], int] = {}
        pieces = []
        for sid, coords in layout.coords.items():
            if name not in coords:
                continue
            prefix = tuple(i for i in outer if i in coords)
            region = prefixes.setdefault(prefix, len(prefixes))
            values = [f"x{coords.index(i)}" if i in coords else "0" for i in outer]
            values.append(f"x{coords.index(name)}")
            pieces.append(
                isl.Map(
                    f"{{ [{layout.dims('x')}] -> [{region}, {', '.join(values)}]"
                    f" : s={layout.index(sid)} }}"
                )
            )
        mapping = _union(pieces)
        if mapping is None:
            continue
        iteration = reindex.apply_range(mapping)
        scope = iteration.project_out(isl.dim_type.out, len(outer) + 1, 1)
        same = iteration.apply_range(iteration.reverse())
        yield name, scope.apply_range(scope.reverse()).subtract(same), same


def _cross_check(term: Term, mine: isl.Map | None) -> tuple[isl.Map | None, str]:
    """Reconcile the dependences computed here with ``loopty.ir.flow``'s."""
    try:
        from loopty.ir.flow import dependences
    except ImportError:  # pragma: no cover - flow.py is always present
        return mine, "loopty.ir.flow is not importable"
    try:
        theirs = dependences(term)
    except NotImplementedError:
        return mine, "loopty.ir.flow.dependences is not implemented yet"
    except Exception as exc:  # pragma: no cover - depends on the other wave
        return mine, f"loopty.ir.flow.dependences raised {type(exc).__name__}: {exc}"
    if theirs is None:  # pragma: no cover - defensive
        return mine, "loopty.ir.flow.dependences returned nothing"
    if mine is None:
        return (
            None if theirs.is_empty() else theirs,
            "no dependences here; loopty.ir.flow found "
            + ("none either" if theirs.is_empty() else "some"),
        )
    if theirs.dim(isl.dim_type.in_) != mine.dim(isl.dim_type.in_):
        return mine, (
            "loopty.ir.flow uses an instance space of "
            f"{theirs.dim(isl.dim_type.in_)} dimensions, this one uses "
            f"{mine.dim(isl.dim_type.in_)}; not compared"
        )
    if mine.is_equal(theirs):
        return mine, "agree with loopty.ir.flow"
    return mine.union(theirs), "differ from loopty.ir.flow; checked against the union"


def _grid_axis(tag: Any, name: str) -> str | None:
    """The group or local axis a tag puts the loop ``name`` on, or ``None``."""
    if isinstance(tag, str):
        if tag in (
            "threads",
            "lanes",
            "unr",
            "unr_hint",
            "vec",
            "c_vec",
            "omp_simd",
            "ilp",
            "ilp.seq",
            "forc",
        ):
            return None
        if tag.startswith(("g.", "l.")) and tag[2:].isdigit():
            return tag
    from loopy.kernel.data import AutoLocalInameTagBase, GroupInameTag, LocalInameTag

    parsed = _loopy_tag(tag)
    if isinstance(parsed, GroupInameTag | LocalInameTag):
        return str(parsed)
    if isinstance(parsed, AutoLocalInameTagBase):
        return f"{parsed} ({name})"
    return None


def _grid_base(
    kernel: Any, name: str
) -> tuple[str, tuple[str, ...], Any] | None:
    """Where loopy starts counting the work items of the loop ``name``."""
    if kernel is None:
        return None
    from loopy.kernel.tools import get_hw_axis_base_for_codegen

    from loopty.verify.isl_bridge import aff_to_expr

    try:
        base = get_hw_axis_base_for_codegen(kernel.default_entrypoint, name)
        expr = aff_to_expr(base)
        text = idx.isl_expr(expr)
    except Exception:  # noqa: BLE001 - a start loopy cannot say is not known
        return None
    space = _named.as_isl(base).get_space()
    params = tuple(
        space.get_dim_name(isl.dim_type.param, k)
        for k in range(space.dim(isl.dim_type.param))
    )
    return text, params, expr


@dataclass(frozen=True)
class _WorkItems:
    """Where on the launch grid each statement instance runs."""

    axes: tuple[str, ...]
    loops: dict[str, dict[str, str | None]]
    summed: dict[str, frozenset[str]]
    coordinates: dict[str, isl.Map]
    spread: dict[str, isl.Map]
    known: frozenset[str]
    hidden: frozenset[str]
    starts: Mapping[str, Any] = field(default_factory=dict)
    start_parameters: Mapping[str, str] = field(default_factory=dict)
    result_parameters: Mapping[str, str] = field(default_factory=dict)
    endpoints: ReductionEndpoints = field(
        default_factory=_default_reduction_endpoints
    )
    result_items: Mapping[tuple[str, str], int] = field(default_factory=dict)

    def placed(self, part: str, axis: str) -> isl.Map:
        """The work items along ``axis`` of an access made in ``part``."""
        return (self.coordinates if part == "" else self.spread)[axis]


    def body_item(
        self, axis: str, array: str, reader: str, read: tuple, writer: str, write: tuple
    ) -> int | None:
        return self.endpoints.body_item(
            axis, array, reader, tuple(_lower._plain(i) for i in read),
            writer, tuple(_lower._plain(i) for i in write),
        )

    def body_items(self, dep: _Dep, axis: str) -> tuple[int | None, int | None]:
        if dep.window is not None or dep.through:
            return None, None
        if dep.kind == "war" and dep.source_part == "sum" and dep.sink_part == "":
            return self.body_item(
                axis, dep.array, dep.source, dep.within_read or dep.source_indices,
                dep.sink, dep.sink_indices,
            ), None
        if dep.kind == "raw" and dep.sink_part == "sum" and dep.source_part == "":
            return None, self.body_item(
                axis, dep.array, dep.sink, dep.sink_indices,
                dep.source, dep.source_indices,
            )
        return None, None

    def placements(self, dep: _Dep, axis: str) -> tuple[isl.Map, isl.Map]:
        """The source and sink owners where this dependence touches one cell."""
        first = self.placed(dep.source_part, axis)
        second = self.placed(dep.sink_part, axis)
        a, b = self.body_items(dep, axis)
        if a is not None:
            first = first.fix_val(isl.dim_type.out, 0, a)
        if b is not None:
            second = second.fix_val(isl.dim_type.out, 0, b)
        return first, second


def _work_items(
    layout: _Layout,
    tags: Mapping[str, str],
    kernel: Any,
    taken: set[str],
    sums: Mapping[str, Sequence[str]] | None = None,
    insn_ids: Mapping[str, str] | None = None,
    parallel_reduce_axes: Mapping[str, Collection[str]] | None = None,
) -> _WorkItems | None:
    """Each instance's work item along every hardware axis, or ``None``."""
    sums = sums or {}
    on: dict[str, dict[str, list[str]]] = {}
    summed: dict[str, frozenset[str]] = {}
    for stmt_id in layout.stmt_ids:
        mine: dict[str, list[str]] = {}
        for name in layout.coords[stmt_id]:
            axis = _grid_axis(tags[name], name) if name in tags else None
            if axis is not None:
                mine.setdefault(axis, []).append(name)
        on[stmt_id] = mine
        summed_on: set[str] = set()
        for name in sums.get(stmt_id, ()):
            axis = _grid_axis(tags[name], name) if name in tags else None
            if axis is not None and axis not in mine:
                summed_on.add(axis)
        if parallel_reduce_axes:
            for axis in parallel_reduce_axes.get(stmt_id, ()):
                if axis not in mine:
                    summed_on.add(axis)
        summed[stmt_id] = frozenset(summed_on)
    axes = tuple(
        sorted(
            {axis for mine in on.values() for axis in mine}
            | {axis for theirs in summed.values() for axis in theirs}
        )
    )
    if not axes:
        return None

    hidden: set[str] = set()

    def fresh(name: str) -> str:
        while name in taken or name in hidden:
            name += "_"
        hidden.add(name)
        return name

    starts: dict[str, tuple[str, tuple[str, ...]]] = {}
    expressions: dict[str, Any] = {}
    known: set[str] = set()
    schedule_mod = sys.modules.get("loopty.schedule")
    grid_base_fn = (
        getattr(schedule_mod, "_grid_base", _grid_base)
        if schedule_mod is not None
        else _grid_base
    )
    for name in sorted({n for mine in on.values() for ns in mine.values() for n in ns}):
        found = grid_base_fn(kernel, name)
        if found is None:
            param = fresh(f"start_{name}")
            starts[name] = (param, (param,))
            expressions[name] = None
        else:
            known.add(name)
            starts[name] = found[:2]
            expressions[name] = found[2]
    from loopty.verify.reduction_endpoints import local_reduction_endpoints

    endpoints = local_reduction_endpoints(
        kernel, insn_ids or {}, summed, parallel_reduce_axes
    )
    # A backend without evidence for one result retains the shared unknown
    result_items = {
        (stmt, axis): item
        for (stmt, axis), item in endpoints.writers.items()
        if all(
            (other, axis) in endpoints.writers
            for other, axes_here in summed.items() if axis in axes_here
        )
    }
    results = {
        axis: fresh("result_" + "".join(c if c.isalnum() else "_" for c in axis))
        for axis in axes
        if any(axis in mine and (stmt, axis) not in result_items
               for stmt, mine in summed.items())
    }

    # Primed names, which no size or loop of a kernel can have, since a
    # Python identifier cannot hold a prime and isl's syntax can.
    source = ", ".join(["s'", *(f"x{k}'" for k in range(layout.width))])

    def coordinate(axis: str, after_sums: bool) -> isl.Map:
        out: isl.Map | None = None
        for stmt_id in layout.stmt_ids:
            loops = on[stmt_id].get(axis, [])
            constraints = [f"s' = {layout.index(stmt_id)}"]
            params: tuple[str, ...] = ()
            if len(loops) == 1:
                base, params = starts[loops[0]]
                position = layout.coords[stmt_id].index(loops[0])
                constraints.append(f"h' = x{position}' - ({base})")
            elif after_sums and not loops and axis in summed[stmt_id]:
                if (stmt_id, axis) in result_items:
                    constraints.append(f"h' = {result_items[stmt_id, axis]}")
                else:
                    params = (results[axis],)
                    constraints.append(f"h' = {results[axis]}")
            prefix = f"[{', '.join(params)}] -> " if params else ""
            piece = isl.Map(
                f"{prefix}{{ [{source}] -> [h'] : {' and '.join(constraints)} }}"
            )
            out = piece if out is None else out.union(piece)
        assert out is not None
        return out.coalesce()

    loops_on: dict[str, dict[str, str | None]] = {}
    for stmt_id in layout.stmt_ids:
        loops_on[stmt_id] = {}
        for axis in axes:
            loops = on[stmt_id].get(axis, [])
            loops_on[stmt_id][axis] = loops[0] if len(loops) == 1 else None
    return _WorkItems(
        axes=axes,
        loops=loops_on,
        summed=summed,
        coordinates={axis: coordinate(axis, after_sums=True) for axis in axes},
        spread={axis: coordinate(axis, after_sums=False) for axis in axes},
        known=frozenset(known),
        hidden=frozenset(hidden),
        starts=expressions,
        start_parameters={name: start[0] for name, start in starts.items()
                          if name not in known},
        result_parameters=results,
        endpoints=endpoints,
        result_items=result_items,
    )


#: Two work items of one axis: two values of its coordinate.
_OTHER_WORK_ITEM = "{ [h] -> [g] : g < h or g > h }"


def _apart(
    reindex: isl.Map,
    source: isl.Map,
    sink: isl.Map | None = None,
    *,
    source_index: int | None = None,
    sink_index: int | None = None,
) -> isl.Map:
    """The pairs of the term's instances a schedule puts on two work items."""
    src_re = (
        reindex
        if source_index is None
        else reindex.fix_val(isl.dim_type.in_, 0, source_index)
    )
    first = src_re.apply_range(source)
    if sink is None and source_index == sink_index:
        second = first
    else:
        sink_re = (
            reindex
            if sink_index is None
            else reindex.fix_val(isl.dim_type.in_, 0, sink_index)
        )
        second = sink_re.apply_range(source if sink is None else sink)
    return first.apply_range(isl.Map(_OTHER_WORK_ITEM)).apply_range(
        second.reverse()
    )


def _zeros_ids(term: Term) -> dict[str, str]:
    """The statements that zero the arrays a program makes, by id: ``{"C.zeros": ..."""
    ids = {stmt.id for stmt in term.stmts}
    return {
        f"{name}.zeros": name
        for name, _typ in term.temporaries
        if f"{name}.zeros" in ids
    }


def _zeros_tags(
    draft: _Draft, term: Term, insn_ids: Mapping[str, str]
) -> dict[str, str]:
    """The axes the loops that zero a program's arrays go on, by loop name."""
    if draft.kernel is None:
        return {}
    zeros = {insn_ids[stmt_id]: array for stmt_id, array in _zeros_ids(term).items()}
    for stmt in term.stmts:
        if stmt.role == "expanded reduction zero" and stmt.id in insn_ids:
            zeros.setdefault(insn_ids[stmt.id], stmt.assignee.array)
    if not zeros:
        return {}
    entry = draft.kernel.default_entrypoint
    zeroing: dict[str, Any] = {}
    storing: dict[str, list[Any]] = {}
    for insn in entry.instructions:
        names = insn.assignee_var_names()
        if len(names) != 1:
            continue
        if zeros.get(insn.id) == names[0]:
            zeroing[names[0]] = insn
        else:
            storing.setdefault(names[0], []).append(insn)

    def axis_of(insn: Any, position: int, rank: int) -> tuple[str, str] | None:
        """The axis of the loop ``insn`` stores along at ``position``, and its tag."""
        if not isinstance(insn.assignee, SUBSCRIPT_TYPES):
            return None
        index = insn.assignee.index_tuple
        if len(index) != rank:
            return None
        expr = index[position]
        if not isinstance(expr, VAR_TYPES) or expr.name not in insn.within_inames:
            return None
        tag = draft.tags.get(expr.name)
        if tag is None:
            return None
        axis = _grid_axis(tag, expr.name)
        # l.auto is an axis loopy has not chosen, which a zero cannot share
        if axis is None or "(" in axis:
            return None
        return axis, str(tag)

    out: dict[str, str] = {}
    for array, zero in zeroing.items():
        writers = storing.get(array, [])
        if not writers or not isinstance(zero.assignee, SUBSCRIPT_TYPES):
            continue
        loops = zero.assignee.index_tuple
        given: dict[str, tuple[str, str]] = {}
        for position, loop in enumerate(loops):
            if not isinstance(loop, VAR_TYPES) or loop.name in draft.tags:
                continue
            found = {axis_of(insn, position, len(loops)) for insn in writers}
            if len(found) != 1 or None in found:
                continue
            given[loop.name] = found.pop()
        axes = [axis for axis, _tag in given.values()]
        out.update(
            {loop: tag for loop, (axis, tag) in given.items() if axes.count(axis) == 1}
        )
    return out
