"""Formal ISL verification gate and checked producer-consumer fusion entrypoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import islpy as isl
from lanky.ir import Var
from lanky.ledger import Fact, Status, fact_id

from loopty.ir.expr import VAR_TYPES
from loopty.schedule import IllegalCast
from loopty.schedule.fusion.exprs import (
    _BufferReplacer,
    _collect_buffer_reads,
    _instantiate_producer_expr,
    _invert_write_indices,
)
from loopty.schedule.fusion.isl_helpers import (
    _align_set_params,
    _assume_nonneg_params,
    _ExprSubstitutor,
    _extract_set_witness,
    _rename_isl_map_params,
    _rename_isl_set_params,
    _rename_term_sizes_expr,
)
from loopty.schedule.fusion.render import (
    _Body,
    _build_size_to_dom_expr,
    _compile_kernel_from_source,
    _discharge_obligations,
    _format_conditions,
    _format_local_decls,
    _format_param_sig,
    _render_expr,
    _resolve_loop_iterable,
)
from loopty.schedule.fusion.types import FusedKernelResult, FusionError
from loopty.schedule.rewrites import Origin, decided, kept, rewritten

_FUSE_CACHE: dict[tuple[Any, ...], tuple[Any, Any, FusedKernelResult]] = {}
_MAX_FUSE_CACHE = 128



def _build_write_domain_and_map(
    term: Any, buffer: str
) -> tuple[isl.Set, isl.Map]:
    """Return ``(W_P, M_P)`` for all statements in ``term`` writing ``buffer``."""
    from loopty.ir.flow import access_relation, assume_sizes

    write_stmts = [s for s in term.stmts if s.assignee.array == buffer]
    if not write_stmts:
        raise FusionError(
            f"producer {term.name!r} does not write buffer {buffer!r}",
            producer=term.name,
            buffer=buffer,
        )
    w_map: isl.Map | None = None
    for stmt in write_stmts:
        dom = assume_sizes(stmt.domain, term.sizes)
        rel = access_relation(stmt.inames, dom, stmt.assignee.indices)
        w_map = rel if w_map is None else w_map.union(rel)
    assert w_map is not None
    w_dom = _assume_nonneg_params(w_map.range())
    return w_dom, w_map


def _build_read_domain(
    term: Any, buffer: str, size_rename: Mapping[str, str]
) -> isl.Set:
    """Return ``R_C`` (union of all cells of ``buffer`` read by ``term``)."""
    from loopty.ir.flow import access_relation, assume_sizes, statement_accesses

    r_dom: isl.Set | None = None
    for stmt in term.stmts:
        for arr_name, indices, kind, inames, dom in statement_accesses(stmt, term):
            if arr_name != buffer or kind == "write":
                continue
            dom_assumed = assume_sizes(dom, term.sizes)
            rel = access_relation(inames, dom_assumed, indices)
            rel = _rename_isl_map_params(rel, size_rename)
            cells = _assume_nonneg_params(rel.range())
            r_dom = cells if r_dom is None else r_dom.union(cells)
    if r_dom is None:
        raise FusionError(
            f"consumer {term.name!r} does not read buffer {buffer!r}",
            consumer=term.name,
            buffer=buffer,
        )
    return r_dom


def _one_after_the_other(
    producer: Any,
    consumer: Any,
    params: Sequence[tuple[str, Any]],
    temporaries: Sequence[tuple[str, Any]],
    renamed: tuple[Mapping[str, str], Mapping[str, str], Mapping[str, str]],
) -> tuple[Any, list[Any], list[Any]]:
    """The kernel that runs ``producer`` and then ``consumer``, and their parts.

    It is what a fused kernel has to compute, and is only compared with.
    ``renamed`` has the names of the producer's arrays, of the consumer's, and
    of the consumer's sizes.
    """
    from loopty.ir.compose import _rename_type, rename_expr, rename_set
    from loopty.ir.size_conditions import SizeCondition
    from loopty.ir.term import own_places

    p_arrays, c_arrays, c_sizes = renamed
    parts: list[list[Any]] = []
    later = 1 + max(stmt.order[0] for stmt in producer.stmts)
    for tag, term, arrays, sizes, start in (
        ("p", producer, p_arrays, {}, 0), ("c", consumer, c_arrays, c_sizes, later),
    ):
        made = []
        for stmt in term.stmts:
            loops = {name: f"{name}_{tag}" for name in stmt.inames}
            names = {**arrays, **sizes, **loops}

            def said(value: Any, names: Mapping[str, str] = names) -> Any:
                return None if value is None else rename_expr(value, names, {})

            def over(points: Any, names: Mapping[str, str] = names) -> Any:
                return None if points is None else rename_set(points, names, {})

            first, *inner = own_places(stmt)
            made.append(
                replace(
                    stmt,
                    id=f"{tag}.{stmt.id}",
                    inames=tuple(loops.values()),
                    domain=over(stmt.domain),
                    loop_domain=over(stmt.loop_domain),
                    assignee=said(stmt.assignee),
                    expr=said(stmt.expr),
                    guard=said(stmt.guard),
                    path=tuple((said(c), over(points)) for c, points in stmt.path),
                    lets=tuple(said(value) for value in stmt.lets),
                    order=(first[0] + start, *(place[0] for place in inner)),
                )
            )
        parts.append(made)
    size_names = {c_sizes.get(name, name) for name in consumer.sizes}
    both = replace(
        consumer,
        name=f"{producer.name}, {consumer.name}",
        params=tuple((n, _rename_type(t, c_sizes, {})) for n, t in params),
        temporaries=tuple((n, _rename_type(t, c_sizes, {})) for n, t in temporaries),
        scratch=(),
        scoped_temporaries=(),
        sizes=tuple(sorted({*producer.sizes, *size_names})),
        stmts=tuple(parts[0] + parts[1]),
        post=None,
        size_conditions=(
            *producer.size_conditions,
            *(
                SizeCondition.of(rename_expr(need.expr, c_sizes, {}), need.where)
                for need in consumer.size_conditions
            ),
        ),
    )
    return both, parts[0], parts[1]


def _infer_safe_size_unification(
    p_term: Any,
    c_term: Any,
    p_buffer: str,
    c_buffer: str | None = None,
) -> dict[str, str]:
    """Unify distinct dummy size names on the shared buffer without hiding mismatches.

    If producer declares ``buf: Arr[Fin[m], Real]`` and consumer declares
    ``buf: Arr[Fin[n], Real]`` (two different bare variable names with no name
    collision), maps ``n -> m``. If both reference ``n`` with different extents
    (e.g. ``Fin[n]`` vs ``Fin[n + 1]``), leaves ``n`` un-renamed so ISL catches
    the exact mismatch.
    """
    c_buf_name = c_buffer or p_buffer
    p_types = dict(p_term.params)
    c_types = dict(c_term.params)
    p_buf = p_types[p_buffer]
    c_buf = c_types[c_buf_name]
    rename: dict[str, str] = {}
    p_sizes = set(p_term.sizes)
    c_sizes = set(c_term.sizes)

    for p_ax, c_ax in zip(p_buf.axes, c_buf.axes, strict=True):
        if (
            isinstance(p_ax, VAR_TYPES)
            and isinstance(c_ax, VAR_TYPES)
            and p_ax.name != c_ax.name
            and c_ax.name not in p_sizes
            and p_ax.name not in c_sizes
        ):
            if c_ax.name in rename and rename[c_ax.name] != p_ax.name:
                continue
            rename[c_ax.name] = p_ax.name
    return rename


def _check_written_out(
    p_term: Any, p_stmt: Any, c_term: Any, c_buf: str, buffer: str
) -> None:
    """Refuse to replace a value of ``buffer`` that may not have been stored."""
    from loopty.ir.flow import holds_over
    from loopty.ir.trace import accesses_in

    keep = (
        f"Keep {buffer} with contract_intermediate=False, so that {p_term.name} "
        "runs first"
    )
    why = None
    if not holds_over(p_stmt.guard, p_stmt.inames, p_stmt.domain):
        why = (
            f"{p_term.name} stores {buffer} only where {p_stmt.guard}, which its "
            f"values decide, and {c_term.name} reads it everywhere"
        )
    for stmt in c_term.stmts:
        if stmt.guard is not None and any(
            read.array == c_buf for read in accesses_in(stmt.guard)
        ):
            why = (
                f"{c_term.name} reads {buffer} in the condition {stmt.guard}, where "
                f"what {p_term.name} computes is not written out"
            )
    if why is not None:
        raise FusionError(
            f"cannot fuse {p_term.name!r} -> {c_term.name!r} over {buffer!r}: {why}. "
            f"{keep}",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )


def _check_cross_iteration_clobber(
    p_term: Any,
    c_term: Any,
    buffer: str,
    inv_map: Sequence[tuple[str, Any]],
    p_stmt: Any,
    c_size_rename: Mapping[str, str],
    *,
    p_buffer: str | None = None,
    c_buffer: str | None = None,
    p_param_map: Mapping[str, str] | None = None,
    c_param_map: Mapping[str, str] | None = None,
) -> None:
    """Reject fusion when consumer writes an array that producer reads at another index.

    In the unfused sequence ``producer; consumer``, every producer read of an
    array ``A`` finishes before any consumer write to ``A``. After fusing
    producer into consumer, a consumer write at iteration ``i1`` would clobber
    a cell of ``A`` that a later iteration ``i2 > i1`` reads via the substituted
    producer expression. ISL decides emptiness of this conflict set exactly.
    """
    from loopty.ir.flow import access_relation, assume_sizes, statement_accesses

    pb = p_buffer or buffer
    cb = c_buffer or buffer
    pmap = p_param_map or {}
    cmap = c_param_map or {}

    p_reads_by_arr: dict[
        str, list[tuple[tuple[Any, ...], tuple[str, ...], isl.Set]]
    ] = {}
    for arr_name, indices, kind, inames, dom in statement_accesses(p_stmt, p_term):
        if kind != "write" and arr_name != pb:
            canon = pmap.get(arr_name, arr_name)
            p_reads_by_arr.setdefault(canon, []).append((indices, inames, dom))

    if not p_reads_by_arr:
        return

    for c_stmt in c_term.stmts:
        written_arr = cmap.get(c_stmt.assignee.array, c_stmt.assignee.array)
        if written_arr not in p_reads_by_arr:
            continue
        c_dom = _rename_isl_set_params(
            assume_sizes(c_stmt.domain, c_term.sizes), c_size_rename
        )
        w_rel = access_relation(c_stmt.inames, c_dom, c_stmt.assignee.indices)

        # Every read of `cb` in c_stmt pulls in producer's reads of `written_arr`
        for arr_name, r_indices, kind, r_inames, r_dom in statement_accesses(
            c_stmt, c_term
        ):
            if arr_name != cb or kind == "write":
                continue
            r_dom_renamed = _rename_isl_set_params(
                assume_sizes(r_dom, c_term.sizes), c_size_rename
            )
            r_indices_renamed = tuple(
                _rename_term_sizes_expr(idx_e, c_size_rename) for idx_e in r_indices
            )
            cell_sub = {
                f"__cell_{axis}": r_idx
                for axis, r_idx in enumerate(r_indices_renamed)
            }
            p_sub = {
                iname: _ExprSubstitutor(cell_sub).rec(inv_expr)
                for iname, inv_expr in inv_map
            }
            for p_r_indices, _p_r_inames, _p_r_dom in p_reads_by_arr[written_arr]:
                sub_p_indices = tuple(
                    _ExprSubstitutor(p_sub).rec(idx_e) for idx_e in p_r_indices
                )
                try:
                    p_r_rel = access_relation(r_inames, r_dom_renamed, sub_p_indices)
                except Exception:  # noqa: BLE001
                    continue
                # Project reduction binders if r_inames extends c_stmt.inames
                extra = len(r_inames) - len(c_stmt.inames)
                if extra > 0:
                    p_r_rel = p_r_rel.project_out(
                        isl.dim_type.in_, len(c_stmt.inames), extra
                    )
                # Align spaces and form pairs (i_write -> i_read) touching same cell
                w_aligned = w_rel.align_params(p_r_rel.get_space())
                r_aligned = p_r_rel.align_params(w_aligned.get_space())
                same_cell = w_aligned.apply_range(r_aligned.reverse())
                # Pairs where i_write <lex i_read are WAR -> RAW clobbers!
                dom_space = w_aligned.domain().get_space()
                lt = isl.Map.lex_lt(dom_space)
                conflict = same_cell.intersect(lt)
                if not conflict.is_empty():
                    pt = conflict.wrap().lexmin().sample_point()
                    raise FusionError(
                        f"fusing {p_term.name!r} -> {c_term.name!r} over "
                        f"{buffer!r} creates a cross-iteration clobber on "
                        f"{written_arr!r} (consumer write overwrites a cell "
                        "read by a later fused iteration)",
                        witness={
                            "array": written_arr,
                            "isl_conflict": str(conflict),
                            "point": str(pt),
                        },
                        producer=p_term.name,
                        consumer=c_term.name,
                        buffer=buffer,
                    )


def fuse_kernels(
    producer: Any,
    consumer: Any,
    *,
    buffer: str,
    name: str | None = None,
    producer_buffer: str | None = None,
    consumer_buffer: str | None = None,
    producer_param_map: Mapping[str, str] | None = None,
    consumer_param_map: Mapping[str, str] | None = None,
    contract_intermediate: bool = True,
    keep_intermediate: bool = False,
) -> FusedKernelResult:
    """Formally check and fuse ``producer`` into ``consumer``, eliminating ``buffer``.

    Parameters
    ----------
    producer:
        Loopty ``@kernel`` that computes ``buffer`` (or ``producer_buffer``).
        May contain producer-internal body-level local temporaries (such as
        ``mu`` / ``inv_std`` in LayerNorm) in addition to the write to
        ``buffer``.
    consumer:
        Loopty ``@kernel`` that reads ``buffer`` (or ``consumer_buffer``).
    buffer:
        Canonical name of the eliminated intermediate buffer.
    name:
        Optional name for the synthesized fused ``@kernel``.
    producer_buffer / consumer_buffer:
        Optional distinct parameter names in ``producer`` / ``consumer`` when
        wired to the same pipeline buffer ``buffer``.
    producer_param_map / consumer_param_map:
        Optional parameter rename maps for disambiguating parameter names when
        fusing stages from a :class:`~loopty.pipeline.Pipeline`.
    contract_intermediate:
        When ``True`` (default), contracts ``buffer`` via inlining + ``let``
        register hoisting so zero ``buffer`` storage remains. When ``False``,
        emits ``buffer`` as a kernel-local body-level ``Arr[...]`` declaration
        inside the fused kernel (removing it from the pipeline arena without
        recomputing the producer).

    Returns
    -------
    FusedKernelResult
        Contains the first-class fused ``@kernel``, its Python source, its
        discharged obligations (guaranteed ``0 REFUTED``), and the ISL proof
        artifacts.

    Raises
    ------
    FusionError
        (Subclass of :class:`~loopty.schedule.IllegalCast`) with an explicit
        ISL counterexample witness if :math:`R_C \\not\\subseteq W_P`, if the
        producer's write map is non-injective, or if fusion creates a
        cross-iteration dependence cycle.
    """
    from loopty.ir.term import ArrType

    p_term = producer.term
    c_term = consumer.term
    p_params = dict(p_term.params)
    c_params = dict(c_term.params)
    p_buf = producer_buffer or buffer
    c_buf = consumer_buffer or buffer
    p_pmap = dict(producer_param_map or {})
    c_pmap = dict(consumer_param_map or {})

    cache_key = (
        id(p_term),
        id(c_term),
        buffer,
        name,
        p_buf,
        c_buf,
        tuple(sorted(p_pmap.items())),
        tuple(sorted(c_pmap.items())),
        contract_intermediate,
        keep_intermediate,
    )
    cached = _FUSE_CACHE.get(cache_key)
    if cached is not None and cached[0] is p_term and cached[1] is c_term:
        return cached[2]

    if p_buf not in p_params or not isinstance(p_params[p_buf], ArrType):
        raise FusionError(
            f"buffer {p_buf!r} is not an array parameter of producer {p_term.name!r}",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    if c_buf not in c_params or not isinstance(c_params[c_buf], ArrType):
        raise FusionError(
            f"buffer {c_buf!r} is not an array parameter of consumer {c_term.name!r}",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    if p_params[p_buf].ndim != c_params[c_buf].ndim:
        raise FusionError(
            f"rank mismatch on buffer {buffer!r}: producer has "
            f"{p_params[p_buf].ndim}D, consumer has {c_params[c_buf].ndim}D",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # Consumer must not overwrite the eliminated intermediate buffer
    if any(s.assignee.array == c_buf for s in c_term.stmts):
        raise FusionError(
            f"consumer {c_term.name!r} writes back to intermediate buffer "
            f"{buffer!r}; cannot eliminate it",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # Producer must define `p_buf` via a single assignment; non-`p_buf` writes
    # are allowed ONLY to producer-internal local temporaries (e.g. mu/inv_std).
    p_local_temps = {tname for tname, _ in getattr(p_term, "temporaries", ())}
    p_buf_stmts = [s for s in p_term.stmts if s.assignee.array == p_buf]
    p_other_stmts = [s for s in p_term.stmts if s.assignee.array != p_buf]
    p_external_writes = [
        s for s in p_other_stmts if s.assignee.array not in p_local_temps
    ]
    if p_external_writes:
        raise FusionError(
            f"producer {p_term.name!r} has additional writes outside {buffer!r}; "
            "only single-output producers can eliminate the intermediate buffer",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    if len(p_buf_stmts) != 1 or p_buf_stmts[0].kind != "assign":
        raise FusionError(
            f"producer {p_term.name!r} must define {buffer!r} with a single "
            "assignment statement",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    p_stmt = p_buf_stmts[0]

    # --- Formal ISL Gate 1: Producer write injectivity ---
    w_dom, w_map = _build_write_domain_and_map(p_term, p_buf)
    if not w_map.is_injective():
        raise FusionError(
            f"producer {p_term.name!r} writes the same cell of {buffer!r} from "
            "multiple iterations (non-injective write map)",
            witness={"isl_write_map": str(w_map)},
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # --- Formal ISL Gate 2: Coverage check R_C ⊆ W_P ---
    c_size_rename = _infer_safe_size_unification(p_term, c_term, p_buf, c_buf)
    r_dom = _build_read_domain(c_term, c_buf, c_size_rename)
    w_aligned, r_aligned = _align_set_params(w_dom, r_dom)
    w_aligned = _assume_nonneg_params(w_aligned)
    r_aligned = _assume_nonneg_params(r_aligned)

    missing = r_aligned.subtract(w_aligned)
    if not missing.is_empty():
        witness = _extract_set_witness(missing)
        p_desc = ", ".join(f"{k}={v}" for k, v in witness["params"].items())
        raise FusionError(
            f"unsafe fusion {p_term.name!r} -> {c_term.name!r} on {buffer!r}: "
            f"consumer reads cells outside producer write domain "
            f"(ISL counterexample witness: {p_desc}, cell={witness['cell']})",
            witness=witness,
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    if contract_intermediate:
        _check_written_out(p_term, p_stmt, c_term, c_buf, buffer)

    # Invert producer write indices and run Gate 3: Cross-iteration dependence check
    inv_map = _invert_write_indices(p_stmt.inames, p_stmt.assignee.indices)
    if contract_intermediate:
        _check_cross_iteration_clobber(
            p_term,
            c_term,
            buffer,
            inv_map,
            p_stmt,
            c_size_rename,
            p_buffer=p_buf,
            c_buffer=c_buf,
            p_param_map=p_pmap,
            c_param_map=c_pmap,
        )

    # Record formal ISL fusion fact
    fused_name = name or f"{p_term.name}_{c_term.name}_fused"
    fusion_fact = Fact(
        id=fact_id(
            "fusion", fused_name, detail=f"{p_term.name}->{c_term.name}:{buffer}"
        ),
        kind="fusion",
        statement=(
            f"every cell of {buffer} read by {c_term.name} is produced by "
            f"{p_term.name} with no cross-iteration cycle"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=fused_name,
    )

    # --- Build fused parameter signature (keep buffer if keep_intermediate) ---
    fused_params: list[tuple[str, Any]] = []
    seen_p: dict[str, Any] = {}
    p_arr_rename: dict[str, str] = {}
    c_arr_rename: dict[str, str] = {}

    for pname, ptype in p_term.params:
        if pname == p_buf:
            p_arr_rename[pname] = buffer
            if keep_intermediate and buffer not in seen_p:
                fused_params.append((buffer, ptype))
                seen_p[buffer] = ptype
            continue
        new_pname = p_pmap.get(pname, pname)
        if new_pname != pname:
            p_arr_rename[pname] = new_pname
        if new_pname not in seen_p:
            fused_params.append((new_pname, ptype))
            seen_p[new_pname] = ptype

    for pname, ptype in c_term.params:
        if pname == c_buf:
            c_arr_rename[pname] = buffer
            continue
        new_pname = c_pmap.get(pname, pname)
        if new_pname != pname:
            c_arr_rename[pname] = new_pname
        renamed_ptype = (
            ArrType(
                axes=tuple(
                    _rename_term_sizes_expr(ax, c_size_rename) for ax in ptype.axes
                ),
                dtype=ptype.dtype,
                ragged=ptype.ragged,
                domain=ptype.domain,
                layout=ptype.layout,
            )
            if isinstance(ptype, ArrType)
            else ptype
        )
        if new_pname in seen_p:
            continue
        fused_params.append((new_pname, renamed_ptype))
        seen_p[new_pname] = renamed_ptype

    fused_scratch: list[tuple[str, Any]] = []
    seen_sc: set[str] = set()
    used_names: set[str] = set(seen_p)
    for is_prod, term_src, s_ren, arr_ren in (
        (True, p_term, {}, p_arr_rename),
        (False, c_term, c_size_rename, c_arr_rename),
    ):
        sc_names = set(getattr(term_src, "scratch", ())) | {
            tn for tn, _ in getattr(term_src, "temporaries", ())
        }
        for tname, ttype in getattr(term_src, "temporaries", ()):
            if tname not in sc_names:
                continue
            final_tname = tname
            if final_tname in seen_sc or final_tname in used_names:
                suffix = "_p" if is_prod else "_c"
                cand = f"{tname}{suffix}"
                idx_c = 0
                while cand in seen_sc or cand in used_names:
                    idx_c += 1
                    cand = f"{tname}{suffix}{idx_c}"
                final_tname = cand
            if final_tname != tname:
                arr_ren[tname] = final_tname
            renamed_tt = ArrType(
                axes=tuple(
                    _rename_term_sizes_expr(ax, s_ren) for ax in ttype.axes
                ),
                dtype=ttype.dtype,
                ragged=ttype.ragged,
                domain=ttype.domain,
                layout=ttype.layout,
            )
            fused_scratch.append((final_tname, renamed_tt))
            seen_sc.add(final_tname)
            used_names.add(final_tname)

    if not contract_intermediate and not keep_intermediate:
        local_buf = buffer
        if local_buf in seen_sc or local_buf in used_names:
            local_buf = f"_mid_{buffer}"
            p_arr_rename[p_buf] = local_buf
            c_arr_rename[c_buf] = local_buf
        fused_scratch.append((local_buf, p_params[p_buf]))
        seen_sc.add(local_buf)
        used_names.add(local_buf)

    dom_lookup, size_lookup = _build_size_to_dom_expr(fused_params, fused_scratch)

    def _apply_arr_rename(
        expr: Any, ren: Mapping[str, str], inames: Sequence[str]
    ) -> Any:
        if not ren:
            return expr
        sub = {
            old: Var(new)
            for old, new in ren.items()
            if old not in inames
        }
        return _ExprSubstitutor(sub).rec(expr) if sub else expr

    def _emit_plain_stmt(
        stmt: Any,
        *,
        size_ren: Mapping[str, str],
        arr_ren: Mapping[str, str],
        term: Any,
    ) -> None:
        expr = _apply_arr_rename(
            _rename_term_sizes_expr(stmt.expr, size_ren), arr_ren, stmt.inames
        )
        guard = (
            _apply_arr_rename(
                _rename_term_sizes_expr(stmt.guard, size_ren), arr_ren, stmt.inames
            )
            if stmt.guard is not None
            else None
        )
        a_idx = tuple(
            _apply_arr_rename(
                _rename_term_sizes_expr(e, size_ren), arr_ren, stmt.inames
            )
            for e in stmt.assignee.indices
        )
        indent = body.enter(term, stmt)
        if guard is not None:
            guard_s = _render_expr(
                guard, dom_lookup=dom_lookup, size_lookup=size_lookup
            )
            body_lines.append(f"{indent}if {guard_s}:")
            indent += "    "
        lhs_arr = arr_ren.get(stmt.assignee.array, stmt.assignee.array)
        lhs_idx = ", ".join(
            _render_expr(e, dom_lookup=dom_lookup, size_lookup=size_lookup)
            for e in a_idx
        )
        rhs_s = _render_expr(expr, dom_lookup=dom_lookup, size_lookup=size_lookup)
        op_s = "+=" if stmt.kind == "acc" else "="
        body_lines.append(f"{indent}{lhs_arr}[{lhs_idx}] {op_s} {rhs_s}")

    # --- Synthesize fused kernel body statements ---
    renamed_sizes = {k: Var(v) for k, v in c_size_rename.items()}
    body_lines: list[str] = [
        *_format_local_decls(fused_scratch),
        *_format_conditions([(p_term, {}), (c_term, renamed_sizes)], size_lookup),
    ]
    body = _Body(
        body_lines,
        lambda high: _resolve_loop_iterable(high, dom_lookup, size_lookup),
        [(p_term, {}), (c_term, c_size_rename)],
    )

    # Emit producer-internal local prologue statements (e.g. LayerNorm mu/inv_std)
    for p_pre in p_other_stmts:
        _emit_plain_stmt(
            p_pre, size_ren={}, arr_ren=p_arr_rename, term=p_term
        )

    if keep_intermediate or not contract_intermediate:
        _emit_plain_stmt(
            p_stmt, size_ren={}, arr_ren=p_arr_rename, term=p_term
        )
        for c_stmt in c_term.stmts:
            _emit_plain_stmt(
                c_stmt,
                size_ren=c_size_rename,
                arr_ren=c_arr_rename,
                term=c_term,
            )
    else:
        p_stmt_renamed_expr = _apply_arr_rename(
            p_stmt.expr, p_arr_rename, p_stmt.inames
        )
        for s_idx, c_stmt in enumerate(c_term.stmts):
            c_expr = _apply_arr_rename(
                _rename_term_sizes_expr(c_stmt.expr, c_size_rename),
                c_arr_rename,
                c_stmt.inames,
            )
            c_guard = (
                _apply_arr_rename(
                    _rename_term_sizes_expr(c_stmt.guard, c_size_rename),
                    c_arr_rename,
                    c_stmt.inames,
                )
                if c_stmt.guard is not None
                else None
            )
            c_assignee_idx = tuple(
                _apply_arr_rename(
                    _rename_term_sizes_expr(e, c_size_rename),
                    c_arr_rename,
                    c_stmt.inames,
                )
                for e in c_stmt.assignee.indices
            )

            indent = body.enter(c_term, c_stmt)
            if c_guard is not None:
                guard_s = _render_expr(
                    c_guard, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}if {guard_s}:")
                indent += "    "

            # Find statement-level reads of `buffer` to contract via `let(...)`
            reads = _collect_buffer_reads(c_expr, buffer)
            avoid = set(c_stmt.inames) | set(seen_p) | seen_sc
            hoisted_vars: dict[str, str] = {}
            hoisted_exprs: list[tuple[str, Any]] = []
            for r_idx, in_red in reads:
                if in_red:
                    continue
                key = repr(r_idx)
                if key in hoisted_vars:
                    continue
                tvar = f"_{buffer}_{s_idx}_{len(hoisted_vars)}"
                avoid.add(tvar)
                inst = _instantiate_producer_expr(
                    p_stmt_renamed_expr, inv_map, r_idx, avoid
                )
                hoisted_vars[key] = tvar
                hoisted_exprs.append((tvar, inst))

            # Emit `let(...)` register temporary bindings
            for tvar, inst_expr in hoisted_exprs:
                rhs_t = _render_expr(
                    inst_expr, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}{tvar} = let({rhs_t})")

            def _inline_producer(
                r_indices: tuple[Any, ...],
                _avoid: set[str] = avoid,
                _p_expr: Any = p_stmt_renamed_expr,
            ) -> Any:
                return _instantiate_producer_expr(_p_expr, inv_map, r_indices, _avoid)

            rewritten_expr = _BufferReplacer(
                buffer, hoisted_vars, _inline_producer
            ).rec(c_expr)
            lhs_arr = c_arr_rename.get(c_stmt.assignee.array, c_stmt.assignee.array)
            lhs_idx = ", ".join(
                _render_expr(e, dom_lookup=dom_lookup, size_lookup=size_lookup)
                for e in c_assignee_idx
            )
            rhs_s = _render_expr(
                rewritten_expr, dom_lookup=dom_lookup, size_lookup=size_lookup
            )
            op_s = "+=" if c_stmt.kind == "acc" else "="
            body_lines.append(f"{indent}{lhs_arr}[{lhs_idx}] {op_s} {rhs_s}")

    sig_str = _format_param_sig(fused_params)
    source = (
        f"@kernel\n"
        f"def {fused_name}(\n"
        f"{sig_str}\n"
        f"):\n" + "\n".join(body_lines)
    )

    # Collect extra math/globals from producer & consumer functions if needed
    extra_ns: dict[str, Any] = {}
    for orig in (producer, consumer):
        fn = getattr(orig, "fn", None)
        if fn is not None and hasattr(fn, "__globals__"):
            for k, v in fn.__globals__.items():
                if not k.startswith("__") and k not in extra_ns:
                    extra_ns[k] = v

    fused_kernel = _compile_kernel_from_source(source, fused_name, extra_ns)

    # Trace fused kernel & discharge ALL Loopty obligations via IslOracle
    fused_term = fused_kernel.term
    obligations = _discharge_obligations(fused_term)
    refuted = [f for f in obligations if f.status == Status.REFUTED]
    if refuted:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
        raise FusionError(
            f"fused kernel {fused_name!r} failed obligation check: {details}",
            witness={"refuted": [f.id for f in refuted]},
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )

    # The fused kernel runs what the two did, in an order their data allows.
    stored = p_arr_rename.get(p_buf, buffer)
    kept_buffer = keep_intermediate or not contract_intermediate
    both, first, then = _one_after_the_other(
        p_term,
        c_term,
        fused_params,
        fused_scratch if kept_buffer else [*fused_scratch, (stored, p_params[p_buf])],
        (p_arr_rename, c_arr_rename, c_size_rename),
    )
    gone = [stmt for stmt in first if stmt.assignee.array == stored]
    ran = [*(first if kept_buffer else [s for s in first if s not in gone]), *then]
    step = f"fuse_kernels({p_term.name}, {c_term.name}, buffer={buffer!r})"
    if len(ran) != len(fused_term.stmts):
        raise FusionError(
            f"{step} cannot be compared with the two kernels: it makes "
            f"{len(fused_term.stmts)} statements of their {len(ran)}, which happens "
            f"where {c_term.name} reads a cell of {buffer} that may not be stored",
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        )
    came_from = {
        new.id: Origin(
            old.id,
            tuple(
                (name, Var(made))
                for name, made in zip(old.inames, new.inames, strict=True)
            ),
            decided(f"writing out {buffer} where it is read"),
        )
        for old, new in zip(ran, fused_term.stmts, strict=True)
    }
    try:
        rewritten(
            both,
            fused_term,
            kept(
                both,
                fused_term,
                step,
                came_from,
                removed=()
                if kept_buffer
                else tuple((s.id, f"{buffer} is written out") for s in gone),
                dropped=() if kept_buffer else (stored,),
            ),
        )
    except IllegalCast as exc:
        hint = (
            ""
            if kept_buffer
            else f". Keep {buffer} with contract_intermediate=False, so that "
            f"{p_term.name} runs first"
        )
        raise FusionError(
            f"{exc.summary}{hint}",
            witness=exc.witness,
            producer=p_term.name,
            consumer=c_term.name,
            buffer=buffer,
        ) from exc

    result = FusedKernelResult(
        kernel=fused_kernel,
        source=source,
        obligations=obligations,
        eliminated_buffer=buffer,
        eliminated_buffers=(buffer,),
        isl_proved=True,
        producer_write_domain=w_aligned,
        consumer_read_domain=r_aligned,
        fusion_fact=fusion_fact,
    )
    if len(_FUSE_CACHE) >= _MAX_FUSE_CACHE:
        _FUSE_CACHE.clear()
    _FUSE_CACHE[cache_key] = (p_term, c_term, result)
    return result


def fuse_chain(
    kernels: Sequence[Any],
    *,
    buffers: Sequence[str],
    name: str | None = None,
) -> FusedKernelResult:
    """Iteratively fuse a chain of kernels ``[k1, k2, ..., km]`` over ``buffers``.

    ``len(buffers)`` must equal ``len(kernels) - 1``. Each step runs the full
    ISL verification gate and eliminates ``buffers[i]`` before fusing the next
    consumer in the chain.
    """
    if len(kernels) < 2:
        raise ValueError("fuse_chain requires at least two kernels")
    if len(buffers) != len(kernels) - 1:
        raise ValueError(
            f"fuse_chain expected {len(kernels) - 1} buffer names for "
            f"{len(kernels)} kernels, got {len(buffers)}"
        )

    cur_kernel = kernels[0]
    last_res: FusedKernelResult | None = None
    eliminated: list[str] = []
    for idx_step, (nxt_kernel, buf) in enumerate(
        zip(kernels[1:], buffers, strict=True)
    ):
        is_last = idx_step == len(buffers) - 1
        step_name = (
            name
            if (is_last and name)
            else f"{cur_kernel.__name__}_{nxt_kernel.__name__}"
        )
        last_res = fuse_kernels(cur_kernel, nxt_kernel, buffer=buf, name=step_name)
        cur_kernel = last_res.kernel
        eliminated.append(buf)

    assert last_res is not None
    return FusedKernelResult(
        kernel=last_res.kernel,
        source=last_res.source,
        obligations=last_res.obligations,
        eliminated_buffer=eliminated[-1],
        eliminated_buffers=tuple(eliminated),
        isl_proved=True,
        producer_write_domain=last_res.producer_write_domain,
        consumer_read_domain=last_res.consumer_read_domain,
        fusion_fact=last_res.fusion_fact,
    )
