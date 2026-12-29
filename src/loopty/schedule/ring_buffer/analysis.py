"""ISL dependence-distance and no-clobber analysis for ring-buffer compaction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from loopty.ir.term import Stmt, Term


def _lanky_Var(name: str) -> Any:
    from lanky.ir import Var

    return Var(name)


def _lanky_Subscript(aggregate: Any, index: Any) -> Any:
    from lanky.ir import Subscript

    return Subscript(aggregate, index)


def _lanky_Remainder(numerator: Any, denominator: Any) -> Any:
    from lanky.ir import Remainder

    return Remainder(numerator, denominator)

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
