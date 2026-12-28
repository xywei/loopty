"""ISL-verified ring-buffer storage compaction for Loopty schedules.

Provides :func:`ring_buffer_schedule` (wired onto :meth:`Schedule.ring_buffer`),
which analyzes read-after-write dependence distances along a recurrence or
sliding-window axis using ISL via :mod:`loopty.verify.isl_bridge`, proves no-clobber
safety (``0 REFUTED``), and lowers a temporary buffer into either:

- ``mode="registers"``: explicit shift-register scalar (or tiny fixed-slice)
  temporaries (``buf_r0, buf_r1, ...``) for ``window <= 4`` with zero array
  indexing and zero modulo overhead.
- ``mode="modulo"``: a compacted modulo ring buffer ``buf_ring[k % window, ...]``
  (e.g. reducing ``O(p^3)`` scratch to ``O(p^2)`` or ``O(p)`` to ``O(1)``). ``k``
  counts the steps of the loop, also where the recurrence runs downward, so
  ``unroll(k, window)`` leaves no modulo.

An array of the caller's keeps every value that the loop stores. Its reads in the
loop take the value from the window.

Heavy imports (``islpy``, ``pymbolic``, ``lanky``, ``numpy``) remain strictly
lazy so importing this module preserves Loopty's zero-heavy-import startup
boundary.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term
    from loopty.schedule import Schedule


def _lanky_Var(name: str) -> Any:
    from lanky.ir import Var

    return Var(name)


def _lanky_Subscript(aggregate: Any, index: Any) -> Any:
    from lanky.ir import Subscript

    return Subscript(aggregate, index)


def _lanky_Remainder(numerator: Any, denominator: Any) -> Any:
    from lanky.ir import Remainder

    return Remainder(numerator, denominator)

__all__ = [
    "RingBufferAnalysis",
    "RingBufferMeta",
    "analyze_ring_buffer",
    "ring_buffer_schedule",
]

_MAX_REGISTER_WINDOW = 4
_MAX_REGISTER_SLICE_ELEMS = 16


@dataclass(frozen=True)
class _ReadSite:
    """One syntactic read of ``buf`` with its ISL-proved lookback distance."""

    stmt_id: str
    indices: tuple[Any, ...]
    in_axis_loop: bool
    min_distance: int
    max_distance: int
    after_write_same_iter: bool
    #: It reads a start value in front of the loop, before the window moves.
    before_loop: bool = False


@dataclass(frozen=True)
class RingBufferAnalysis:
    """Result of ISL dependence-distance and liveness analysis for a buffer."""

    buffer: str
    axis: str
    buf_axis: int
    stride: int
    min_distance: int
    max_distance: int
    inferred_window: int
    chosen_window: int
    contracted_outer_axes: tuple[int, ...]
    contracted_outer_inames: tuple[str, ...]
    around: tuple[str, ...]
    remaining_axes: tuple[int, ...]
    writer_ids: tuple[str, ...]
    pre_writer_ids: tuple[str, ...]
    reader_ids: tuple[str, ...]
    read_sites: tuple[_ReadSite, ...]
    no_clobber_verified: bool
    clobber_witness: str | None = None
    #: Step ``k`` of the loop stores cell ``stride * k + offset``.
    offset: Any = 0


@dataclass(frozen=True)
class RingBufferMeta:
    """Metadata recorded on a schedule lowered by :meth:`Schedule.ring_buffer`."""

    buffer: str
    axis: str
    buf_axis: int
    window: int
    min_distance: int
    max_distance: int
    mode: Literal["registers", "modulo"]
    register_names: tuple[str, ...] = ()
    ring_buffer_name: str = ""
    contracted_outer_axes: tuple[int, ...] = ()
    fact: Any = None


def _resolve_buf_name(buf: Any) -> str:
    if isinstance(buf, str):
        return buf
    for attr in ("name", "array"):
        val = getattr(buf, attr, None)
        if isinstance(val, str):
            return val
    return str(buf)


def _resolve_axis_name(axis: Any) -> str:
    if isinstance(axis, str):
        return axis
    made = getattr(axis, "made", None)
    if isinstance(made, str):
        return made
    binder = getattr(axis, "binder", None)
    if binder is not None and isinstance(getattr(binder, "name", None), str):
        return binder.name
    name = getattr(axis, "name", None)
    if isinstance(name, str):
        return name
    return str(axis)


def _collect_reads(expr: Any, target: str) -> list[tuple[Any, ...]]:
    """Collect every subscript index tuple reading ``target`` inside ``expr``."""
    from lanky.terms import init_args

    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    found: list[tuple[Any, ...]] = []

    def _walk(node: Any) -> None:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return
        if isinstance(node, tuple | list):
            for item in node:
                _walk(item)
            return
        if isinstance(node, Reduction):
            _walk(node.body)
            if node.clause is not None:
                _walk(node.clause)
            return
        if isinstance(node, SUBSCRIPT_TYPES):
            if (
                isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name == target
            ):
                idx = node.index if isinstance(node.index, tuple) else (node.index,)
                found.append(idx)
            _walk(node.index)
            if not isinstance(node.aggregate, VAR_TYPES):
                _walk(node.aggregate)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                _walk(arg)

    _walk(expr)
    return found


def _collect_stmt_reads(stmt: Stmt, target: str) -> list[tuple[Any, ...]]:
    """Collect reads of ``target`` in RHS, guard, lets, and assignee subscripts."""
    reads: list[tuple[Any, ...]] = []
    for idx_expr in stmt.assignee.indices:
        reads.extend(_collect_reads(idx_expr, target))
    if stmt.guard is not None:
        reads.extend(_collect_reads(stmt.guard, target))
    for let_expr in stmt.lets:
        reads.extend(_collect_reads(let_expr, target))
    reads.extend(_collect_reads(stmt.expr, target))
    return reads


def _cell_text(array: str, indices: Any) -> str:
    """A cell as the body of a kernel writes it, ``b[i, k + 2]``."""
    from lanky.terms import render

    parts = indices if isinstance(indices, tuple) else (indices,)
    return f"{array}[{', '.join(render(part) for part in parts)}]"


def _stmt_text(stmt: Stmt) -> str:
    return stmt.text or stmt.id


def _stmt_order_key(stmt: Stmt, fallback_idx: int) -> tuple[int, ...]:
    return stmt.order if stmt.order else (fallback_idx,)


def _aff_coeff_on_dim(aff: Any, dim_name: str) -> int:
    """Return the integer coefficient of ``dim_name`` in an ``islpy.Aff``."""
    import islpy as isl

    from loopty.verify.isl_bridge import find_dim_by_name

    pos = find_dim_by_name(aff, isl.dim_type.in_, dim_name)
    if pos >= 0:
        val = aff.get_coefficient_val(isl.dim_type.in_, pos)
        if val.is_int():
            return int(val.to_python())
    return 0


def _isl_pw_aff_bounds(
    domain: Any,
    aff: Any,
) -> tuple[int | None, int | None]:
    """Compute exact integer ``(min_val, max_val)`` of ``aff`` over ``domain``."""
    import islpy as isl

    from loopty.verify.isl_bridge import as_isl_set, static_max_int, static_min_int

    dom = as_isl_set(domain)
    if dom.is_empty():
        return (0, 0)
    if aff.is_cst():
        cval = aff.get_constant_val()
        if cval.is_int():
            v = int(cval.to_python())
            return (v, v)
    pw = isl.PwAff.from_aff(aff).intersect_domain(dom)
    lo = static_min_int(pw, context=dom)
    hi = static_max_int(pw, context=dom)
    if lo is not None and hi is not None:
        return (lo, hi)

    # Exact 1D value image set { [v] : exists x in dom, v = aff(x) }
    m = isl.Map.from_aff(aff)
    m = m.align_params(dom.get_space().params())
    dom_aligned = dom.align_params(m.get_space().params())
    img = dom_aligned.apply(m)
    n_params = img.dim(isl.dim_type.param)
    if n_params > 0:
        img = img.project_out(isl.dim_type.param, 0, n_params)
    if img.is_empty():
        return (0, 0)
    if lo is None:
        min_v = img.dim_min_val(0)
        if min_v.is_int():
            lo = int(min_v.to_python())
    if hi is None:
        max_v = img.dim_max_val(0)
        if max_v.is_int():
            hi = int(max_v.to_python())
    return (lo, hi)


def _over_sizes(domain: Any, term: Term) -> Any:
    """``domain`` as an isl set that knows every size of ``term``, none negative.

    A statement such as ``b[p] = 0.0`` runs whatever ``p`` is, so its domain does
    not mention ``p``, and its index is an expression of ``p``. A whole number that
    the kernel takes, ``start: Nat``, may be in an index too. It is known by name
    only: what is known of its value is in the domain.
    """
    import islpy as isl

    from loopty.ir.contract import integral_sort
    from loopty.ir.term import ArrType
    from loopty.verify.isl_bridge import as_isl_set

    numbers = [
        name
        for name, typ in term.params
        if name not in term.sizes
        and not isinstance(typ, ArrType)
        and integral_sort(typ)
    ]
    names = [*term.sizes, *numbers]
    if not names:
        return as_isl_set(domain)
    said = " and ".join(f"{size} >= 0" for size in term.sizes) or "true"
    known = isl.Set(f"[{', '.join(names)}] -> {{ : {said} }}").params()
    return as_isl_set(domain).intersect_params(known)


def _domain_dim_extreme_aff(
    domain: Any, dim_name: str, *, take_max: bool
) -> Any | None:
    """Return an ``islpy.Aff`` representing the unique min/max of ``dim_name``."""
    import islpy as isl

    from loopty.verify.isl_bridge import as_isl_set, find_dim_by_name

    dom = as_isl_set(domain).coalesce()
    pos = find_dim_by_name(dom, isl.dim_type.set, dim_name)
    if pos < 0:
        return None
    n_set = dom.dim(isl.dim_type.set)
    other_names = [
        dom.get_dim_name(isl.dim_type.set, i) for i in range(n_set) if i != pos
    ]
    work = dom
    for oname in other_names:
        idx_o = find_dim_by_name(work, isl.dim_type.set, oname)
        if idx_o >= 0:
            n_p = work.dim(isl.dim_type.param)
            work = work.move_dims(isl.dim_type.param, n_p, isl.dim_type.set, idx_o, 1)
    work = work.coalesce()
    pw = (work.dim_max(0) if take_max else work.dim_min(0)).coalesce()
    pieces = pw.get_pieces()
    if not pieces:
        return None
    if len(pieces) == 1:
        return pieces[0][1]
    # Check if one piece's affine expression agrees with every other piece on
    # each piece's domain (e.g. { p=1 -> 0; p=2 -> 1; p>=3 -> p-1 } all equal p-1).
    for _, cand_aff in pieces:
        cand_pw = isl.PwAff.from_aff(cand_aff)
        if all(
            isl.PwAff.from_aff(p_aff)
            .intersect_domain(p_dom)
            .is_equal(cand_pw.intersect_domain(p_dom))
            for p_dom, p_aff in pieces
        ):
            return cand_aff
    return None


def _domain_dim_max_aff(domain: Any, dim_name: str) -> Any | None:
    """Return an ``islpy.Aff`` representing the unique maximum of ``dim_name``."""
    return _domain_dim_extreme_aff(domain, dim_name, take_max=True)


def _domain_dim_min_aff(domain: Any, dim_name: str) -> Any | None:
    """Return an ``islpy.Aff`` representing the unique minimum of ``dim_name``."""
    return _domain_dim_extreme_aff(domain, dim_name, take_max=False)


def _embed_aff_into_space(aff: Any, target_space: Any) -> Any:
    """Align an ``islpy.Aff`` into ``target_space`` (matching params & set dims)."""

    from loopty.verify.isl_bridge import aff_from_expr, aff_to_expr

    expr = aff_to_expr(aff)
    return aff_from_expr(target_space, expr)


def _check_isl_no_clobber(
    *,
    min_distance: int,
    max_distance: int,
    window: int,
    any_same_iter_after_write: bool,
) -> tuple[bool, str | None]:
    """Formally check modulo-``window`` no-clobber condition in ISL.

    Verifies that for every write iteration ``k_w`` and read iteration ``k_r``
    with ``min_distance <= k_r - k_w <= max_distance``, no intervening write
    ``k_mid`` in ``(k_w, k_r]`` (strictly after ``k_w`` and at or before ``k_r``
    when the write happens before the read, or strictly before ``k_r`` when the
    read happens before the write) collides modulo ``window``.
    """
    import islpy as isl

    upper_cmp = "<=" if any_same_iter_after_write or max_distance > 0 else "<"
    clobber_spec = (
        f"{{ [k_w, k_mid, k_r] : 0 <= k_w and k_w < k_mid and k_mid {upper_cmp} k_r "
        f"and {min_distance} <= k_r - k_w <= {max_distance} "
        f"and (k_mid - k_w) mod {window} = 0 }}"
    )
    clobber_set = isl.Set(clobber_spec)
    if clobber_set.is_empty():
        return (True, None)
    pt = clobber_set.sample_point()
    kw = pt.get_coordinate_val(isl.dim_type.set, 0).to_python()
    km = pt.get_coordinate_val(isl.dim_type.set, 1).to_python()
    kr = pt.get_coordinate_val(isl.dim_type.set, 2).to_python()
    return (
        False,
        f"slot collision witness: write at {kw} is clobbered by write at {km} "
        f"(same slot mod {window}) before read at {kr} (distance {kr - kw})",
    )


def analyze_ring_buffer(
    term: Term,
    buf: str,
    axis: str,
    *,
    window: int | None = None,
) -> RingBufferAnalysis:
    """Run ISL dependence-distance and liveness analysis for ``buf`` along ``axis``."""
    import islpy as isl

    from loopty.ir.expr import VAR_TYPES
    from loopty.ir.term import ArrType
    from loopty.schedule.helpers import IllegalCast
    from loopty.verify.isl_bridge import (
        aff_from_expr,
        aff_to_expr,
    )

    if window is not None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(
                f"ring_buffer(): window must be a positive integer or None, "
                f"got {window!r}"
            )

    param_names = {n for n, _ in term.params}
    temp_map = dict(term.temporaries)
    if buf in param_names:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}): {buf!r} is a caller-visible kernel "
            "parameter, not a local temporary; the window of an output array is "
            "made by Schedule.ring_buffer, which keeps its stores"
        )
    if buf not in temp_map:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}): unknown temporary buffer {buf!r} "
            f"in kernel {term.name!r} (temporaries: {sorted(temp_map)})"
        )
    arr_type: ArrType = temp_map[buf]
    if arr_type.domain is not None or any(arr_type.ragged):
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}): ragged or non-boxed domain arrays "
            "are not supported for ring-buffer compaction"
        )
    rank = len(arr_type.axes)

    # Locate all writers and readers of buf.
    stmt_idx_map = {s.id: i for i, s in enumerate(term.stmts)}
    all_writers = [s for s in term.stmts if s.assignee.array == buf]
    if not all_writers:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}): buffer {buf!r} is never written "
            f"in {term.name!r}"
        )

    axis_writers = [s for s in all_writers if axis in s.inames]
    pre_writers = [s for s in all_writers if axis not in s.inames]
    if not axis_writers:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}): no write to {buf!r} runs inside "
            f"loop {axis!r}"
        )

    # Ensure every non-axis writer runs strictly BEFORE all axis writers
    # (pre-loop base-case initialization).
    min_axis_writer_ord = min(
        _stmt_order_key(s, stmt_idx_map[s.id]) for s in axis_writers
    )
    max_axis_writer_ord = max(
        _stmt_order_key(s, stmt_idx_map[s.id]) for s in axis_writers
    )
    for pw in pre_writers:
        if _stmt_order_key(pw, stmt_idx_map[pw.id]) >= min_axis_writer_ord:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}): write statement {pw.id!r} "
                f"writes {buf!r} outside loop {axis!r} after the recurrence loop"
            )

    # Determine which buffer axis varies affinely with `axis`, and verify
    # consistent unit stride (+1 forward or -1 backward) and offset c0.
    buf_axis: int | None = None
    stride: int | None = None
    write_c0_expr: Any = None

    for w in axis_writers:
        w_space = _over_sizes(w.domain, term).get_space()
        varying_dims: list[tuple[int, int, Any]] = []
        for d, idx_expr in enumerate(w.assignee.indices):
            try:
                aff = aff_from_expr(w_space, idx_expr)
            except Exception as exc:  # noqa: BLE001
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}): non-affine write index "
                    f"{idx_expr!r} in statement {w.id!r}: {exc}"
                ) from None
            coeff = _aff_coeff_on_dim(aff, axis)
            if coeff != 0:
                varying_dims.append((d, coeff, aff))
        if len(varying_dims) != 1:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}): expected write statement "
                f"{w.id!r} to index exactly one axis of {buf!r} by {axis!r}, "
                f"found {len(varying_dims)}"
            )
        d, coeff, aff = varying_dims[0]
        if coeff not in (1, -1):
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}): write index along axis {d} "
                f"in {w.id!r} has non-unit stride {coeff} along {axis!r}"
            )
        # c0 = w_a - coeff * axis
        axis_aff = aff_from_expr(w_space, _lanky_Var(axis))
        c0_aff = aff.sub(axis_aff.scale_val(coeff))
        c0_expr = aff_to_expr(c0_aff)
        if buf_axis is None:
            buf_axis = d
            stride = coeff
            write_c0_expr = c0_expr
        else:
            if d != buf_axis or coeff != stride or str(c0_expr) != str(write_c0_expr):
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}): inconsistent write pattern "
                    f"across statements for {buf!r} (got axis={d}, stride={coeff}, "
                    f"offset={c0_expr!r} vs axis={buf_axis}, stride={stride}, "
                    f"offset={write_c0_expr!r})"
                )

    assert buf_axis is not None and stride is not None

    # Build union domain of axis_writers over (outer_inames..., axis) to find
    # k_min and k_last along `axis`.
    union_w_dom: Any = None
    for w in axis_writers:
        wd = _over_sizes(w.domain, term)
        if union_w_dom is None:
            union_w_dom = wd
        else:
            u_al, w_al = isl.align_two(union_w_dom, wd)
            union_w_dom = u_al.union(w_al)
    assert union_w_dom is not None
    k_last_aff = _domain_dim_max_aff(union_w_dom, axis)
    k_min_aff = _domain_dim_min_aff(union_w_dom, axis)

    # Collect all reader statements and their syntactic read sites.
    reader_stmts: list[Stmt] = []
    all_touching: list[Stmt] = list(all_writers)
    for s in term.stmts:
        reads = _collect_stmt_reads(s, buf)
        if reads:
            reader_stmts.append(s)
            if s not in all_touching:
                all_touching.append(s)

    # Identify outer axes of `buf` that are strictly private to an enclosing
    # loop (every read and write indexes axis d by the same outer loop variable
    # enclosing `axis`).
    common_outer_prefix: list[str] = []
    for w in axis_writers:
        pos_a = w.inames.index(axis)
        prefix = list(w.inames[:pos_a])
        if not common_outer_prefix:
            common_outer_prefix = prefix
        else:
            common_outer_prefix = [n for n in common_outer_prefix if n in prefix]
    # A base case stored once in front of a loop around the axis loop is lost to
    # the window by the second iteration of that loop.
    for pw in pre_writers:
        missing = [name for name in common_outer_prefix if name not in pw.inames]
        if missing:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}): {pw.id!r} writes {buf!r} once, "
                f"outside loop {missing[0]!r}, which runs loop {axis!r} again; "
                f"write it inside loop {missing[0]!r}"
            )
    # Filter to inames present in EVERY touching statement (writers & readers)
    # before `axis` (or anywhere in non-axis statements).
    shared_outer_set = {
        n for n in common_outer_prefix if all(n in s.inames for s in all_touching)
    }

    contracted_outer_axes: list[int] = []
    contracted_outer_inames: list[str] = []
    for d in range(rank):
        if d == buf_axis:
            continue
        # Check if every write and every read indexes dim d with the exact same
        # Variable(outer_iname) where outer_iname in shared_outer_set.
        candidate: str | None = None
        ok = True
        for w in all_writers:
            idx_d = w.assignee.indices[d]
            if isinstance(idx_d, VAR_TYPES) and idx_d.name in shared_outer_set:
                if candidate is None:
                    candidate = idx_d.name
                elif candidate != idx_d.name:
                    ok = False
                    break
            else:
                ok = False
                break
        if ok and candidate is not None:
            for r in reader_stmts:
                for r_idx in _collect_stmt_reads(r, buf):
                    idx_d = r_idx[d]
                    if not (
                        isinstance(idx_d, VAR_TYPES) and idx_d.name == candidate
                    ):
                        ok = False
                        break
                if not ok:
                    break
        if ok and candidate is not None:
            contracted_outer_axes.append(d)
            if candidate not in contracted_outer_inames:
                contracted_outer_inames.append(candidate)

    remaining_axes = tuple(
        d for d in range(rank) if d != buf_axis and d not in contracted_outer_axes
    )

    # Analyze every read site via ISL for exact lookback distance [min_d, max_d].
    read_sites: list[_ReadSite] = []
    global_min_dist: int | None = None
    global_max_dist: int | None = None
    any_same_iter_after_write = False

    for r in reader_stmts:
        r_reads = _collect_stmt_reads(r, buf)
        r_dom = _over_sizes(r.domain, term)
        r_space = r_dom.get_space()
        in_axis = axis in r.inames
        r_ord = _stmt_order_key(r, stmt_idx_map[r.id])

        in_front = not in_axis and r_ord < min_axis_writer_ord
        if not in_axis and not in_front and r_ord < max_axis_writer_ord:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}): '{_stmt_text(r)}' reads "
                f"{buf!r} outside loop {axis!r} before the loop completes"
            )

        for idx_tuple in r_reads:
            r_expr = idx_tuple[buf_axis]
            try:
                r_aff = aff_from_expr(r_space, r_expr)
            except Exception as exc:  # noqa: BLE001
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}): non-affine read index "
                    f"{r_expr!r} in statement {r.id!r}: {exc}"
                ) from None

            c0_aff_r = aff_from_expr(r_space, write_c0_expr)
            # Writing iteration k_w = stride * (r_a - c0)
            kw_aff = r_aff.sub(c0_aff_r)
            if stride == -1:
                kw_aff = kw_aff.neg()

            if in_axis:
                kr_aff = aff_from_expr(r_space, _lanky_Var(axis))
                delta_aff = kr_aff.sub(kw_aff)
                min_d, max_d = _isl_pw_aff_bounds(r_dom, delta_aff)
            elif in_front:
                # A start value, read before the first step: age at that step.
                if k_min_aff is None:
                    raise IllegalCast(
                        f"ring_buffer({buf!r}, {axis!r}): '{_stmt_text(r)}' reads "
                        f"{buf!r} in front of loop {axis!r}, whose first step has "
                        "no single place"
                    )
                delta_aff = _embed_aff_into_space(k_min_aff, r_space).sub(kw_aff)
                min_d, max_d = _isl_pw_aff_bounds(r_dom, delta_aff)
                if min_d is not None and min_d < 1:
                    raise IllegalCast(
                        f"ring_buffer({buf!r}, {axis!r}): '{_stmt_text(r)}' reads "
                        f"{_cell_text(buf, idx_tuple)} in front of loop {axis!r}, "
                        "which stores it later"
                    )
            else:
                # Post-loop read: age relative to k_last!
                if k_last_aff is None:
                    raise IllegalCast(
                        f"ring_buffer({buf!r}, {axis!r}): cannot determine "
                        f"unique final iteration of loop {axis!r} for post-loop "
                        f"read in {r.id!r}"
                    )
                try:
                    klast_in_r = _embed_aff_into_space(k_last_aff, r_space)
                except Exception as exc:  # noqa: BLE001
                    raise IllegalCast(
                        f"ring_buffer({buf!r}, {axis!r}): cannot relate post-loop "
                        f"read in {r.id!r} to final iteration of {axis!r}: {exc}"
                    ) from None
                delta_aff = klast_in_r.sub(kw_aff)
                min_d, max_d = _isl_pw_aff_bounds(r_dom, delta_aff)

            if min_d is None or max_d is None:
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}): read of "
                    f"{_cell_text(buf, idx_tuple)} in {r.id!r} has "
                    f"non-bounded lookback distance along {axis!r} "
                    f"(min={min_d}, max={max_d}); cannot compact into a finite "
                    "ring buffer"
                )
            if min_d < 0:
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}): read of "
                    f"{_cell_text(buf, idx_tuple)} in {r.id!r} has "
                    f"negative lookback distance ({min_d}) along "
                    f"{axis!r} (reads a future iteration not yet written)"
                )

            # Check distance-0 ordering inside the axis loop:
            # If r reads distance 0 inside the loop, it MUST execute strictly
            # after the writer(s) in statement order (not inside the writer's
            # own RHS and not before the writer!).
            after_write_same = False
            if in_axis and min_d == 0:
                if r.assignee.array == buf:
                    raise IllegalCast(
                        f"ring_buffer({buf!r}, {axis!r}): statement {r.id!r} "
                        f"reads {_cell_text(buf, idx_tuple)} at lookback distance 0 "
                        f"while writing {buf!r} in the same iteration"
                    )
                if r_ord <= max_axis_writer_ord:
                    # Check if r runs before any writer whose domain overlaps r
                    for w in axis_writers:
                        if _stmt_order_key(w, stmt_idx_map[w.id]) >= r_ord:
                            w_dom = _over_sizes(w.domain, term)
                            w_al, r_al = isl.align_two(w_dom, r_dom)
                            if not w_al.intersect(r_al).is_empty():
                                raise IllegalCast(
                                    f"ring_buffer({buf!r}, {axis!r}): statement "
                                    f"{r.id!r} reads {_cell_text(buf, idx_tuple)} at "
                                    f"distance 0 before writer {w.id!r} runs"
                                )
                after_write_same = True
                any_same_iter_after_write = True
            elif in_axis and r_ord > max_axis_writer_ord:
                after_write_same = True
                any_same_iter_after_write = True

            read_sites.append(
                _ReadSite(
                    stmt_id=r.id,
                    indices=idx_tuple,
                    in_axis_loop=in_axis,
                    min_distance=min_d,
                    max_distance=max_d,
                    after_write_same_iter=after_write_same,
                    before_loop=in_front,
                )
            )
            global_min_dist = (
                min_d if global_min_dist is None else min(global_min_dist, min_d)
            )
            global_max_dist = (
                max_d if global_max_dist is None else max(global_max_dist, max_d)
            )

    # Also validate pre-loop base writes if any: check their age at k_min.
    if pre_writers:
        if k_min_aff is None:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}): cannot determine starting "
                f"iteration of loop {axis!r} for pre-loop writers"
            )
        for pw in pre_writers:
            pw_dom = _over_sizes(pw.domain, term)
            pw_space = pw_dom.get_space()
            w_aff = aff_from_expr(pw_space, pw.assignee.indices[buf_axis])
            c0_aff_pw = aff_from_expr(pw_space, write_c0_expr)
            kw_aff = w_aff.sub(c0_aff_pw)
            if stride == -1:
                kw_aff = kw_aff.neg()
            kmin_in_pw = _embed_aff_into_space(k_min_aff, pw_space)
            # Age at first loop iteration k_min is k_min - k_w (>= 1)
            age_aff = kmin_in_pw.sub(kw_aff)
            lo_age, hi_age = _isl_pw_aff_bounds(pw_dom, age_aff)
            if lo_age is None or hi_age is None or lo_age < 1:
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}): pre-loop write {pw.id!r} "
                    f"does not write strictly before loop {axis!r} starts "
                    f"(age range [{lo_age}, {hi_age}])"
                )
            global_max_dist = (
                hi_age if global_max_dist is None else max(global_max_dist, hi_age)
            )
            global_min_dist = 0 if global_min_dist is None else min(global_min_dist, 0)

    if global_max_dist is None:
        global_min_dist = 0
        global_max_dist = 0
    assert global_min_dist is not None

    inferred_window = global_max_dist + 1
    chosen_window = inferred_window if window is None else window

    if chosen_window < inferred_window:
        worst = max(read_sites, key=lambda rs: rs.max_distance, default=None)
        keeps = (
            f"and a window of {chosen_window} keeps the {chosen_window} newest "
            f"ones, 0 to {chosen_window - 1} steps back. The smallest window is "
            f"{inferred_window}"
        )
        if worst is None or worst.max_distance < chosen_window:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}, window={chosen_window}): a start "
                f"value of {buf!r} is stored {inferred_window - 1} steps before the "
                f"first step of the loop, {keeps}"
            )
        reader = next(s for s in reader_stmts if s.id == worst.stmt_id)
        # ``for k in reversed(...)``: the source says k + 2, the term p - 1 - k + 2.
        counts = f" ({axis} counts the steps from 0)" if stride == -1 else ""
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}, window={chosen_window}): "
            f"'{_stmt_text(reader)}' reads {_cell_text(buf, worst.indices)}{counts}, "
            f"which was stored {worst.max_distance} steps back, {keeps}"
        )

    no_clobber_ok, witness = _check_isl_no_clobber(
        min_distance=global_min_dist,
        max_distance=global_max_dist,
        window=chosen_window,
        any_same_iter_after_write=any_same_iter_after_write,
    )
    if not no_clobber_ok:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}, window={chosen_window}): "
            f"ISL clobber check failed — {witness}"
        )

    return RingBufferAnalysis(
        buffer=buf,
        axis=axis,
        buf_axis=buf_axis,
        stride=stride,
        min_distance=global_min_dist,
        max_distance=global_max_dist,
        inferred_window=inferred_window,
        chosen_window=chosen_window,
        contracted_outer_axes=tuple(contracted_outer_axes),
        contracted_outer_inames=tuple(contracted_outer_inames),
        around=tuple(common_outer_prefix),
        remaining_axes=remaining_axes,
        writer_ids=tuple(s.id for s in axis_writers),
        pre_writer_ids=tuple(s.id for s in pre_writers),
        reader_ids=tuple(s.id for s in reader_stmts),
        read_sites=tuple(read_sites),
        no_clobber_verified=True,
        clobber_witness=None,
        offset=write_c0_expr,
    )


def _fresh_name(base: str, taken: set[str]) -> str:
    cand = base
    k = 0
    while cand in taken:
        k += 1
        cand = f"{base}_{k}"
    taken.add(cand)
    return cand


def _typed_zero(dtype: Any) -> Any:
    import numpy as np

    if dtype is np.float32 or dtype == np.dtype(np.float32):
        return np.float32(0.0)
    if dtype is np.float64 or dtype == np.dtype(np.float64):
        return 0.0
    if dtype is np.complex64 or dtype == np.dtype(np.complex64):
        return np.complex64(0.0)
    if dtype is np.complex128 or dtype == np.dtype(np.complex128):
        return complex(0.0)
    if dtype is np.int32 or dtype == np.dtype(np.int32):
        return np.int32(0)
    if dtype is np.int64 or dtype == np.dtype(np.int64):
        return np.int64(0)
    return 0.0


def _rewrite_expr_subscripts(
    expr: Any,
    target: str,
    replace_fn: Any,
) -> Any:
    """Replace every ``target[indices]`` inside ``expr`` via ``replace_fn(indices)``."""
    from lanky.terms import init_args

    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    def _walk(node: Any) -> Any:
        if node is None or isinstance(node, bool | int | float | complex | str | bytes):
            return node
        if isinstance(node, tuple):
            items = tuple(_walk(item) for item in node)
            return (
                node if all(a is b for a, b in zip(items, node, strict=True)) else items
            )
        if isinstance(node, Reduction):
            new_body = _walk(node.body)
            new_clause = _walk(node.clause) if node.clause is not None else None
            if new_body is node.body and new_clause is node.clause:
                return node
            return dataclasses.replace(node, body=new_body, clause=new_clause)
        if isinstance(node, SUBSCRIPT_TYPES):
            new_idx = _walk(node.index)
            if (
                isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name == target
            ):
                idx_tuple = new_idx if isinstance(new_idx, tuple) else (new_idx,)
                return replace_fn(idx_tuple)
            new_agg = _walk(node.aggregate)
            if new_agg is node.aggregate and new_idx is node.index:
                return node
            return _lanky_Subscript(new_agg, new_idx)
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            new_args = tuple(_walk(a) for a in args)
            if all(a is b for a, b in zip(new_args, args, strict=True)):
                return node
            return type(node)(*new_args)
        return node

    return _walk(expr)


def _lower_modulo_term(
    term: Term,
    analysis: RingBufferAnalysis,
) -> tuple[Term, str]:
    """Rewrite ``term`` compacting ``analysis.buffer`` to a modulo ring buffer."""
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, ScopedTemp, Term
    from loopty.verify.isl_bridge import aff_from_expr, aff_to_expr

    buf = analysis.buffer
    w = analysis.chosen_window
    buf_axis = analysis.buf_axis
    dropped = set(analysis.contracted_outer_axes)

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )
    ring_name = _fresh_name(f"{buf}_ring", taken)

    old_type = dict(term.temporaries)[buf]
    new_axes: list[Any] = []
    for d, ext in enumerate(old_type.axes):
        if d in dropped:
            continue
        if d == buf_axis:
            new_axes.append(w)
        else:
            new_axes.append(ext)
    if not new_axes:
        new_axes = [1]
    new_arr_type = ArrType(
        axes=tuple(new_axes),
        dtype=old_type.dtype,
        ragged=(False,) * len(new_axes),
    )

    def _slot(stmt: Stmt, idx_expr: Any) -> Any:
        """The slot of a cell: the step of the loop that stores it, modulo ``w``.

        Counting steps, and not cells, gives a downward recurrence the slots of an
        upward one. The constant is made one of ``0, ..., w - 1``.
        """
        if w == 1:
            return 0
        space = _over_sizes(stmt.domain, term).get_space()
        step = aff_from_expr(space, idx_expr).sub(
            aff_from_expr(space, analysis.offset)
        )
        if analysis.stride == -1:
            step = step.neg()
        ahead = int(step.get_constant_val().to_python())
        step = step.set_constant_val(ahead % w)
        return ahead % w if step.is_cst() else _lanky_Remainder(aff_to_expr(step), w)

    def _compact_indices(stmt: Stmt, idx_tuple: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for d, idx_expr in enumerate(idx_tuple):
            if d in dropped:
                continue
            if d == buf_axis:
                out.append(_slot(stmt, idx_expr))
            else:
                out.append(idx_expr)
        return tuple(out) if out else (0,)

    new_stmts = []
    for stmt in term.stmts:

        def _replace_sub(idx_tuple: tuple[Any, ...], stmt: Stmt = stmt) -> Any:
            cidx = _compact_indices(stmt, idx_tuple)
            return _lanky_Subscript(Var(ring_name), cidx if len(cidx) > 1 else cidx[0])

        new_assignee = stmt.assignee
        if stmt.assignee.array == buf:
            new_assignee = Access(
                ring_name, _compact_indices(stmt, stmt.assignee.indices)
            )
        else:
            new_a_idx = tuple(
                _rewrite_expr_subscripts(ix, buf, _replace_sub)
                for ix in stmt.assignee.indices
            )
            new_assignee = Access(stmt.assignee.array, new_a_idx)
        new_expr = _rewrite_expr_subscripts(stmt.expr, buf, _replace_sub)
        new_guard = (
            _rewrite_expr_subscripts(stmt.guard, buf, _replace_sub)
            if stmt.guard is not None
            else None
        )
        new_lets = tuple(
            _rewrite_expr_subscripts(le, buf, _replace_sub) for le in stmt.lets
        )
        new_stmts.append(
            dataclasses.replace(
                stmt,
                assignee=new_assignee,
                expr=new_expr,
                guard=new_guard,
                lets=new_lets,
            )
        )

    new_temps = tuple(
        (ring_name, new_arr_type) if n == buf else (n, t) for n, t in term.temporaries
    )
    new_scoped = [st for st in term.scoped_temporaries if st.name != buf]
    if all(isinstance(ax, int) for ax in new_axes):
        new_scoped.append(
            ScopedTemp(
                name=ring_name,
                typ=new_arr_type,
                scope=analysis.contracted_outer_inames,
                memory="private",
            )
        )
    new_scratch = tuple(ring_name if n == buf else n for n in term.scratch)

    new_term = Term(
        name=f"{term.name}_ring_{buf}",
        params=term.params,
        sizes=term.sizes,
        stmts=tuple(new_stmts),
        post=None,
        reflected=term.reflected,
        temporaries=new_temps,
        scratch=new_scratch,
        scoped_temporaries=tuple(new_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )
    return new_term, ring_name


def _extract_outer_domain(
    writer_stmts: Sequence[Stmt],
    outer_inames: tuple[str, ...],
    axis: str,
) -> tuple[Any, Any]:
    """Return ``(outer_domain, loop_domain)`` for init and shift statements."""
    import islpy as isl

    from loopty.verify.isl_bridge import as_isl_set, find_dim_by_name

    # Build union of writer domains projected to (*outer_inames, axis).
    loop_dom: Any = None
    for w in writer_stmts:
        d = as_isl_set(w.domain)
        keep = (*outer_inames, axis)
        # Project out any dims not in keep
        for i in range(d.dim(isl.dim_type.set) - 1, -1, -1):
            nm = d.get_dim_name(isl.dim_type.set, i)
            if nm not in keep:
                d = d.project_out(isl.dim_type.set, i, 1)
        if loop_dom is None:
            loop_dom = d
        else:
            a_al, b_al = isl.align_two(loop_dom, d)
            loop_dom = a_al.union(b_al)
    assert loop_dom is not None
    loop_dom = loop_dom.coalesce()

    # Outer domain: project out `axis` from loop_dom.
    pos_a = find_dim_by_name(loop_dom, isl.dim_type.set, axis)
    outer_dom = (
        loop_dom.project_out(isl.dim_type.set, pos_a, 1).coalesce()
        if pos_a >= 0
        else loop_dom
    )
    return outer_dom, loop_dom


def _lower_registers_term(
    term: Term,
    analysis: RingBufferAnalysis,
) -> tuple[Term, tuple[str, ...]]:
    """Rewrite ``term`` lowering ``analysis.buffer`` into explicit shift registers."""
    from lanky.terms import Var

    from loopty.ir.flow import holds_over
    from loopty.ir.term import (
        Access,
        ArrType,
        ScopedTemp,
        Stmt,
        Term,
        numbered,
        own_places,
    )
    from loopty.schedule.helpers import IllegalCast
    from loopty.verify.isl_bridge import aff_from_expr

    buf = analysis.buffer
    axis = analysis.axis
    w = analysis.chosen_window
    if w > _MAX_REGISTER_WINDOW:
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}, window={w}, mode='registers'): "
            f"register shift mode supports window <= {_MAX_REGISTER_WINDOW}; "
            "use mode='modulo' for larger windows"
        )

    old_type = dict(term.temporaries)[buf]
    # Check remaining non-contracted axes besides buf_axis
    rem_axes = analysis.remaining_axes
    rem_extents: list[int] = []
    if rem_axes:
        total_elems = 1
        for d in rem_axes:
            ext = old_type.axes[d]
            if not isinstance(ext, int) or ext < 1:
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}, mode='registers'): "
                    f"remaining buffer axis {d} has symbolic extent {ext!r}; "
                    "use mode='modulo' for symbolic multi-D slices"
                )
            rem_extents.append(ext)
            total_elems *= ext
        if total_elems > _MAX_REGISTER_SLICE_ELEMS:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}, mode='registers'): "
                f"slice along {axis!r} has {total_elems} elements (> "
                f"{_MAX_REGISTER_SLICE_ELEMS}); use mode='modulo' and unroll loop "
                f"{axis!r} by {w}, which leaves no modulo"
            )

    # Every read site must have a single constant lookback distance (min == max)
    # so it maps statically to a single shift register r_d.
    site_dist: dict[tuple[str, tuple[str, ...]], int] = {}
    for rs in analysis.read_sites:
        if rs.min_distance != rs.max_distance:
            raise IllegalCast(
                f"ring_buffer({buf!r}, {axis!r}, mode='registers'): read of "
                f"{_cell_text(buf, rs.indices)} in {rs.stmt_id!r} has varying lookback "
                f"distance [{rs.min_distance}, {rs.max_distance}]; "
                "use mode='modulo'"
            )
        # The registers have not moved yet where a start value is read.
        site_dist[(rs.stmt_id, tuple(str(ix) for ix in rs.indices))] = (
            rs.min_distance - rs.before_loop
        )

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )
    reg_names = tuple(_fresh_name(f"{buf}_r{d}", taken) for d in range(w))
    reg_axes = tuple(rem_extents) if rem_extents else (1,)
    reg_arr_type = ArrType(
        axes=reg_axes,
        dtype=old_type.dtype,
        ragged=(False,) * len(reg_axes),
    )

    stmt_by_id = {s.id: s for s in term.stmts}
    axis_writers = [stmt_by_id[sid] for sid in analysis.writer_ids]
    # The registers move on in every iteration of the axis loop, so with every
    # loop around it, also those the buffer keeps no axis for. They start over in
    # the innermost loop the buffer had an axis for, inside the loops around it.
    around = analysis.around
    kept = [around.index(name) for name in analysis.contracted_outer_inames]
    outer_inames = around[: max(kept, default=-1) + 1]
    outer_dom, _ = _extract_outer_domain(axis_writers, outer_inames, axis)
    _, loop_dom = _extract_outer_domain(axis_writers, around, axis)

    # Compute order prefixes so:
    #   1. zero-init statements run BEFORE any pre-writers & BEFORE the axis loop,
    #   2. pre-loop base writes run BEFORE the axis loop,
    #   3. shift-at-START statements (r_{d} = r_{d-1} for d = w-1 .. 1) run at
    #      the VERY START of each axis iteration (strictly before all original
    #      axis-loop statements),
    #   4. original statements keep their relative order!
    stmt_idx_map = {s.id: i for i, s in enumerate(term.stmts)}
    axis_stmts = [s for s in term.stmts if axis in s.inames]
    first_axis_ord = min(_stmt_order_key(s, stmt_idx_map[s.id]) for s in axis_stmts)
    # Use a common prefix before the axis-loop block so Loopy places
    # init < pre_writers < axis_loop(shifts < body) < post_reads cleanly!
    # Normalize every original statement's order tuple by tagging its
    # statement-level position.
    base_prefix = first_axis_ord[:-1] if len(first_axis_ord) > 1 else ()
    first_axis_slot = first_axis_ord[-1] if first_axis_ord else 0

    zero_val = _typed_zero(old_type.dtype)
    taken_sids = {s.id for s in term.stmts}

    def _fresh_sid(stem: str) -> str:
        return _fresh_name(stem, taken_sids)

    # For small fixed slices (rem_extents non-empty), unroll the constant slice
    # coordinates directly so there are zero extra loop variables and zero
    # indexing overhead!
    import itertools

    slice_coords: list[tuple[int, ...]] = (
        list(itertools.product(*(range(e) for e in rem_extents)))
        if rem_extents
        else [(0,)]
    )

    shift_stmts: list[Stmt] = []
    for step_idx, d in enumerate(range(w - 1, 0, -1)):
        dst = reg_names[d]
        src = reg_names[d - 1]
        for c_idx, coord in enumerate(slice_coords):
            sub_idx = coord if len(coord) > 1 else coord[0]
            shift_stmts.append(
                Stmt(
                    id=_fresh_sid(f"{buf}_shift_{d}_{c_idx}"),
                    inames=(*around, axis),
                    domain=loop_dom,
                    assignee=Access(dst, coord),
                    expr=_lanky_Subscript(Var(src), sub_idx),
                    kind="assign",
                    guard=None,
                    where=term.where,
                    order=(*base_prefix, first_axis_slot - 1, step_idx, c_idx),
                )
            )

    # Determine write offset c0 and k_min for pre-loop writers if any.
    pre_writer_reg: dict[str, int] = {}
    if analysis.pre_writer_ids:
        import islpy as isl

        union_w_dom: Any = None
        for aw in axis_writers:
            wd = _over_sizes(aw.domain, term)
            union_w_dom = (
                wd
                if union_w_dom is None
                else isl.align_two(union_w_dom, wd)[0].union(
                    isl.align_two(union_w_dom, wd)[1]
                )
            )
        k_min_aff = _domain_dim_min_aff(union_w_dom, axis)
        w0 = axis_writers[0]
        w0_space = _over_sizes(w0.domain, term).get_space()
        w0_aff = aff_from_expr(w0_space, w0.assignee.indices[analysis.buf_axis])
        axis_aff = aff_from_expr(w0_space, _lanky_Var(axis))
        from loopty.verify.isl_bridge import aff_to_expr

        c0_expr = aff_to_expr(w0_aff.sub(axis_aff.scale_val(analysis.stride)))
        for pid in analysis.pre_writer_ids:
            pw = stmt_by_id[pid]
            pw_dom = _over_sizes(pw.domain, term)
            pw_space = pw_dom.get_space()
            wa = aff_from_expr(pw_space, pw.assignee.indices[analysis.buf_axis])
            c0a = aff_from_expr(pw_space, c0_expr)
            kwa = wa.sub(c0a)
            if analysis.stride == -1:
                kwa = kwa.neg()
            kmin_p = _embed_aff_into_space(k_min_aff, pw_space)
            # Before first shift at k_min, slot r_s shifts to r_{s+1}, so a value
            # at age = k_min - k_w (>= 1) must start in register r_{age - 1}!
            age_aff = kmin_p.sub(kwa)
            lo_a, hi_a = _isl_pw_aff_bounds(pw_dom, age_aff)
            if lo_a is None or hi_a is None or lo_a != hi_a or not (1 <= lo_a <= w - 1):
                raise IllegalCast(
                    f"ring_buffer({buf!r}, {axis!r}, mode='registers'): pre-loop "
                    f"write {pid!r} does not map to a single shift register "
                    f"(age=[{lo_a}, {hi_a}]); use mode='modulo'"
                )
            pre_writer_reg[pid] = lo_a - 1

    def _stores_everywhere(starts: Sequence[Stmt], coord: tuple[int, ...]) -> bool:
        """Whether the start values fill a register wherever the loop starts."""
        import islpy as isl

        left = outer_dom
        for pw in starts:
            at = _over_sizes(pw.domain, term)
            if pw.guard is not None and not holds_over(pw.guard, pw.inames, at):
                continue
            if rem_axes:
                for d, value in zip(rem_axes, coord, strict=True):
                    index = aff_from_expr(at.get_space(), pw.assignee.indices[d])
                    fixed = isl.Aff.zero_on_domain(index.get_domain_space())
                    at = at.intersect(index.eq_set(fixed.add_constant_val(value)))
            for name in pw.inames:
                if name not in outer_inames:
                    k = at.find_dim_by_name(isl.dim_type.set, name)
                    at = at.project_out(isl.dim_type.set, k, 1)
            left = left.subtract(at)
        return bool(left.is_empty())

    init_stmts: list[Stmt] = []
    for r_idx, rname in enumerate(reg_names):
        if 0 < r_idx == w - 1:
            continue  # the registers move before this one is read
        started = [stmt_by_id[p] for p, reg in pre_writer_reg.items() if reg == r_idx]
        for c_idx, coord in enumerate(slice_coords):
            if _stores_everywhere(started, coord):
                continue
            init_stmts.append(
                Stmt(
                    id=_fresh_sid(f"{rname}_init_{c_idx}"),
                    inames=outer_inames,
                    domain=outer_dom,
                    assignee=Access(rname, coord),
                    expr=zero_val,
                    kind="assign",
                    guard=None,
                    where=term.where,
                    order=(*base_prefix, first_axis_slot - 2, r_idx, c_idx),
                )
            )

    def _slice_indices(idx_tuple: tuple[Any, ...]) -> tuple[Any, ...]:
        if not rem_axes:
            return (0,)
        return tuple(idx_tuple[d] for d in rem_axes)

    rewritten_stmts: list[Stmt] = []
    for stmt in term.stmts:
        sid = stmt.id

        def _make_replacer(current_sid: str) -> Any:
            def _repl(idx_tuple: tuple[Any, ...]) -> Any:
                d = site_dist[(current_sid, tuple(str(ix) for ix in idx_tuple))]
                sidx = _slice_indices(idx_tuple)
                return _lanky_Subscript(
                    Var(reg_names[d]),
                    sidx if len(sidx) > 1 else sidx[0],
                )

            return _repl

        replacer = _make_replacer(sid)
        if stmt.assignee.array == buf:
            if sid in pre_writer_reg:
                target_reg = reg_names[pre_writer_reg[sid]]
            else:
                target_reg = reg_names[0]
            new_assignee = Access(target_reg, _slice_indices(stmt.assignee.indices))
        else:
            new_a_idx = tuple(
                _rewrite_expr_subscripts(ix, buf, replacer)
                for ix in stmt.assignee.indices
            )
            new_assignee = Access(stmt.assignee.array, new_a_idx)

        new_expr = _rewrite_expr_subscripts(stmt.expr, buf, replacer)
        new_guard = (
            _rewrite_expr_subscripts(stmt.guard, buf, replacer)
            if stmt.guard is not None
            else None
        )
        new_lets = tuple(
            _rewrite_expr_subscripts(le, buf, replacer) for le in stmt.lets
        )
        rewritten_stmts.append(
            dataclasses.replace(
                stmt,
                assignee=new_assignee,
                expr=new_expr,
                guard=new_guard,
                lets=new_lets,
            )
        )

    # Assemble final statement list in execution order:
    # init_stmts, then pre-axis stmts, then shift_stmts + axis stmts, then post stmts.
    pre_stmts = [
        s
        for s in rewritten_stmts
        if axis not in s.inames
        and _stmt_order_key(s, stmt_idx_map[s.id]) < first_axis_ord
    ]
    in_axis_stmts = [s for s in rewritten_stmts if axis in s.inames]
    post_stmts = [
        s
        for s in rewritten_stmts
        if axis not in s.inames
        and _stmt_order_key(s, stmt_idx_map[s.id]) >= first_axis_ord
    ]

    all_stmts = (*init_stmts, *pre_stmts, *shift_stmts, *in_axis_stmts, *post_stmts)
    if all(len(s.order) == len(s.inames) + 1 for s in term.stmts):
        # the registers start in front of all else in the outer loops' body, and
        # shift in front of all else in the axis loop's
        slots: list[tuple[float, ...]] = [
            (at,) for at in first_axis_ord[: len(around) + 1]
        ]
        first = -math.inf
        places = {
            **{s.id: own_places(s) for s in term.stmts},
            **{
                s.id: [*slots[: len(outer_inames)], (first, k)]
                for k, s in enumerate(init_stmts)
            },
            **{s.id: [*slots, (first, k)] for k, s in enumerate(shift_stmts)},
        }
        all_stmts = numbered(all_stmts, [places[s.id] for s in all_stmts])

    # Update temporaries & scoped_temporaries: replace `buf` with `reg_names`.
    new_temps_list: list[tuple[str, ArrType]] = []
    for n, t in term.temporaries:
        if n == buf:
            for rname in reg_names:
                new_temps_list.append((rname, reg_arr_type))
        else:
            new_temps_list.append((n, t))

    new_scoped = [st for st in term.scoped_temporaries if st.name != buf]
    for rname in reg_names:
        new_scoped.append(
            ScopedTemp(
                name=rname,
                typ=reg_arr_type,
                scope=outer_inames,
                memory="private",
            )
        )
    new_scratch_list: list[str] = []
    for n in term.scratch:
        if n == buf:
            new_scratch_list.extend(reg_names)
        else:
            new_scratch_list.append(n)

    new_term = Term(
        name=f"{term.name}_reg_{buf}",
        params=term.params,
        sizes=term.sizes,
        stmts=all_stmts,
        post=None,
        reflected=term.reflected,
        temporaries=tuple(new_temps_list),
        scratch=tuple(new_scratch_list),
        scoped_temporaries=tuple(new_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )
    return new_term, reg_names


def _without_settled_guards(term: Term) -> Term:
    """``term`` without the conditions that hold wherever their statement runs.

    ``if n >= m + 2`` is where the loop over ``n`` starts. Asked again at each step,
    it makes the C compiler plan for a step that stores nothing, and then it keeps
    the window in memory.
    """
    from loopty.ir.flow import holds_over

    return dataclasses.replace(
        term,
        stmts=tuple(
            dataclasses.replace(stmt, guard=None)
            if stmt.guard is not None
            and holds_over(stmt.guard, stmt.inames, _over_sizes(stmt.domain, term))
            else stmt
            for stmt in term.stmts
        ),
    )


def _with_window_copy(term: Term, buf: str, axis: str) -> tuple[Term, str]:
    """``term`` with each value that loop ``axis`` stores in ``buf`` stored twice.

    ``buf`` is an array of the caller's. The start values and the values of the loop
    go into a new array first, and from there into ``buf``. The loop reads the new
    array, which :func:`_lower_registers_term` or :func:`_lower_modulo_term` then
    makes small. isl decides that every value the loop reads from ``buf`` is one of
    those: one that the caller stored, or that is stored after the loop, is not.
    """
    from lanky.terms import Var

    from loopty.ir.flow import statement_accesses
    from loopty.ir.term import Access, ArrType, numbered, own_places
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast
    from loopty.schedule.nest import settled_nest_of

    step = f"ring_buffer({buf!r}, {axis!r})"
    at = {stmt.id: k for k, stmt in enumerate(term.stmts)}
    writers = [s for s in term.stmts if s.assignee.array == buf]
    inside = [s for s in writers if axis in s.inames]
    if not inside:
        raise IllegalCast(
            f"{step}: {buf!r} is an array of the caller's, and nothing in loop "
            f"{axis!r} stores into it, so no recurrence of {buf!r} runs there"
        )
    first = min(_stmt_order_key(s, at[s.id]) for s in inside)
    copied = [
        s for s in writers if axis in s.inames or _stmt_order_key(s, at[s.id]) < first
    ]
    for stmt in copied:
        if stmt.kind != "assign":
            raise IllegalCast(
                f"{step}: '{_stmt_text(stmt)}' adds to {buf!r}, an array of the "
                "caller's; a window needs the whole value stored at once"
            )
        if stmt.guard is not None and _collect_reads(stmt.guard, buf):
            raise IllegalCast(
                f"{step}: '{_stmt_text(stmt)}' runs under a condition on {buf!r}; "
                "keep the recurrence in an array of the kernel's own"
            )

    nest = settled_nest_of(term)
    moved = {
        s.id for s in term.stmts if axis in s.inames and _collect_stmt_reads(s, buf)
    }
    for stmt in term.stmts:
        if stmt.id not in moved:
            continue
        for access in statement_accesses(stmt, term):
            if access[0] != buf or access[2] == "write":
                continue
            found = nest.sources(stmt, access)
            points = _over_sizes(access[4], term)
            if found is None or not points.is_subset(found.domain()):
                raise IllegalCast(
                    f"{step}: '{_stmt_text(stmt)}' reads "
                    f"{_cell_text(buf, access[1])}, and isl does not show that the "
                    f"kernel stored it before. {buf!r} is an array of the caller's, "
                    "and the window would miss what the caller put there. Store the "
                    f"start values in front of loop {axis!r}"
                )
            others = found.intersect_domain(points).range()
            for writer in copied:
                others = others.subtract(nest.embed(writer.id).range())
            if not others.is_empty():
                raise IllegalCast(
                    f"{step}: '{_stmt_text(stmt)}' reads "
                    f"{_cell_text(buf, access[1])}, which a statement after loop "
                    f"{axis!r} may have changed, and the window would miss that"
                )

    taken = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )
    copy = _fresh_name(f"{buf}_window", taken)
    ids = set(at)

    def read(idx_tuple: tuple[Any, ...]) -> Any:

        return _lanky_Subscript(
            Var(copy), idx_tuple if len(idx_tuple) > 1 else idx_tuple[0]
        )

    def from_copy(expr: Any) -> Any:
        return _rewrite_expr_subscripts(expr, buf, read)

    stmts: list[Stmt] = []
    places: list[list[tuple[float, ...]]] = []
    again = {stmt.id for stmt in copied}
    for stmt in term.stmts:
        *outer, last = own_places(stmt)
        if stmt.id in moved:
            stmt = dataclasses.replace(
                stmt,
                assignee=Access(
                    stmt.assignee.array,
                    tuple(from_copy(index) for index in stmt.assignee.indices),
                ),
                expr=from_copy(stmt.expr),
                guard=None if stmt.guard is None else from_copy(stmt.guard),
                lets=tuple(from_copy(let) for let in stmt.lets),
            )
        if stmt.id in again:
            indices = stmt.assignee.indices
            stmts.append(
                dataclasses.replace(
                    stmt,
                    id=_fresh_name(f"{stmt.id}_window", ids),
                    assignee=Access(copy, indices),
                )
            )
            places.append([*outer, (*last, 0)])
            stmt = dataclasses.replace(stmt, expr=read(indices), lets=())
        stmts.append(stmt)
        places.append([*outer, (*last, 1)])

    typ = dict(term.params)[buf]
    new = dataclasses.replace(
        term,
        stmts=numbered(stmts, places),
        temporaries=(
            *term.temporaries,
            (copy, ArrType(axes=typ.axes, dtype=typ.dtype, ragged=typ.ragged)),
        ),
        scratch=(*term.scratch, copy),
    )
    record = rewrites.replaced(
        term, new, step, f"every value read from {buf} was stored in {copy} before it"
    )
    return rewrites.rewritten(term, new, record), copy


def ring_buffer_schedule(
    schedule: Schedule,
    buf: str | Any,
    axis: str | Any,
    *,
    window: int | None = None,
    mode: Literal["registers", "modulo"] = "registers",
) -> Schedule:
    """Apply ISL-verified ring-buffer compaction to ``buf`` along ``axis``."""
    from lanky.ledger import Fact, Status

    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, _called_at

    if mode not in ("registers", "modulo"):
        raise ValueError(
            f"ring_buffer(): mode must be 'registers' or 'modulo', got {mode!r}"
        )

    taken = schedule._steps[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        first_step = (
            schedule._history[-len(taken)] if schedule._history else taken[0][0]
        )
        raise IllegalCast(
            f"ring_buffer({buf!r}, {axis!r}) comes after {first_step}: "
            "ring-buffer compaction rewrites temporary storage and shift "
            f"statements, so apply .ring_buffer(...) before {first_step}"
        )

    buf_name = _resolve_buf_name(buf)
    axis_name = _resolve_axis_name(axis)

    term, kept_name = schedule._term, buf_name
    is_output = buf_name in {name for name, _ in term.params}
    if is_output:
        term, kept_name = _with_window_copy(term, buf_name, axis_name)

    analysis = analyze_ring_buffer(term, kept_name, axis_name, window=window)

    if mode == "registers":
        new_term, reg_names = _lower_registers_term(term, analysis)
        ring_name = ""
    else:
        new_term, ring_name = _lower_modulo_term(term, analysis)
        reg_names = ()

    new_term = _without_settled_guards(new_term)

    old_ids = {stmt.id for stmt in term.stmts}
    added = {
        stmt.id: (
            rewrites.Added("the registers move on by one iteration", copy=True)
            if stmt.id.startswith(f"{kept_name}_shift_")
            else rewrites.Added("a register nothing was stored into yet")
        )
        for stmt in new_term.stmts
        if stmt.id not in old_ids
    }
    record = rewrites.kept(
        term,
        new_term,
        f"ring_buffer({buf_name!r}, {axis_name!r})",
        added,
        contracted=((kept_name, reg_names or (ring_name,)),),
    )
    # A refusal names instances of the schedule's own term, if it is that one.
    shown = None if is_output else schedule
    rewrites.rewritten(term, new_term, record, schedule=shown)
    checked = rewrites.evidence_of(new_term).facts

    storage_desc = (
        f"shift registers {list(reg_names)}"
        if mode == "registers"
        else f"modulo ring buffer {ring_name}[... % {analysis.chosen_window}]"
    )
    fact = Fact(
        id=f"ring-buffer:{schedule._term.name}:{buf_name}:{axis_name}",
        kind="ring-buffer",
        statement=(
            f"ring-buffering {buf_name} along {axis_name} into {storage_desc} "
            f"(window={analysis.chosen_window}, lookback=[{analysis.min_distance}, "
            f"{analysis.max_distance}]) has 0 clobbers "
            f"({len(checked)} ISL obligations, 0 refuted)"
            + (f"; every value is still stored in {buf_name}" if is_output else "")
        ),
        term=None,
        status=Status.DECIDED,
        decided_by="isl",
        provenance={
            "oracle": "isl",
            "buffer": buf_name,
            "axis": axis_name,
            "buf_axis": analysis.buf_axis,
            "window": analysis.chosen_window,
            "inferred_window": analysis.inferred_window,
            "min_distance": analysis.min_distance,
            "max_distance": analysis.max_distance,
            "mode": mode,
            "register_names": reg_names,
            "ring_buffer_name": ring_name,
            "contracted_outer_axes": analysis.contracted_outer_axes,
            "no_clobber_verified": True,
            "verified_obligations": rewrites.evidence_of(new_term).proved,
        },
        where=_called_at() or schedule._term.where or "<ring_buffer>",
        owner=new_term.name,
    )

    meta = RingBufferMeta(
        buffer=buf_name,
        axis=axis_name,
        buf_axis=analysis.buf_axis,
        window=analysis.chosen_window,
        min_distance=analysis.min_distance,
        max_distance=analysis.max_distance,
        mode=mode,
        register_names=reg_names,
        ring_buffer_name=ring_name,
        contracted_outer_axes=analysis.contracted_outer_axes,
        fact=fact,
    )

    compacted_kernel = rewrites.made_kernel(
        new_term, schedule._source, f"ring_buffer({buf_name}, {axis_name})"
    )
    out = rewrites.scheduled(schedule, compacted_kernel)
    for binder in schedule._term.binders:
        if binder.name in out._order:
            out._loops.setdefault((binder, None, ()), (binder.name,))

    kwargs_rec: dict[str, Any] = {"mode": mode}
    if window is not None:
        kwargs_rec["window"] = window
    opts = ", ".join(f"{k}={v!r}" for k, v in kwargs_rec.items())
    text = f"ring_buffer({buf_name!r}, {axis_name!r}, {opts})"
    all_facts = (*schedule._facts, fact)
    prev_rb: Mapping[str, RingBufferMeta] = schedule.__dict__.get("_ring_buffers", {})
    all_rb = {**prev_rb, buf_name: meta}
    # Stamp facts/metadata onto compacted_kernel too so retarget() / precision()
    # starting from out._source never lose them or re-apply ring_buffer twice.
    compacted_kernel._baked_facts = all_facts
    compacted_kernel._baked_ring_buffers = all_rb
    if "_derivation_facts" in schedule.__dict__:
        compacted_kernel._derivation_facts = schedule.__dict__["_derivation_facts"]
    if "_derivation_report" in schedule.__dict__:
        compacted_kernel._derivation_report = schedule.__dict__["_derivation_report"]

    out._made_at = schedule._made_at
    out._history = (*schedule._history, text)
    out._steps = ()
    out._steps_at = ()
    out._term_steps = 0
    out._facts = all_facts
    out._ring_buffers = all_rb
    if "_derivation_facts" in schedule.__dict__:
        out._derivation_facts = schedule.__dict__["_derivation_facts"]
    if "_derivation_report" in schedule.__dict__:
        out._derivation_report = schedule.__dict__["_derivation_report"]
    if schedule._examples is not None:
        out._examples = dict(schedule._examples)
    return out
