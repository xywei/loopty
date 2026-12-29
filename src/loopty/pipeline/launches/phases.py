"""Slice a multi-phase Schedule term along phase cuts into per-phase Terms."""

from __future__ import annotations

from typing import Any

from loopty.ir.handles import Array, Call, _call_statements
from loopty.ir.term import ArrType, Term
from loopty.schedule import Schedule

from .types import _stmt_inames, _stmt_names


def _phase_terms(
    schedule: Schedule,
    cuts: tuple[Any, ...],
) -> tuple[tuple[Term, ...], tuple[tuple[str, ArrType, bool], ...]]:
    """Slice ``schedule.term`` along ``cuts`` into independent per-phase Terms.

    Dense program temporaries (``Arr.zeros`` / ``Arr.zeros_like``) that cross a
    phase boundary or carry a ``.zeros`` statement are promoted to
    runner-managed device buffers (allocated and zeroed on device before the
    first phase that uses them) so every phase can be scheduled with its own
    parallel grid (``on_groups`` / ``on_items`` / ``split``) and independently
    verified by isl.
    """
    from loopty.ir.contract import counts_family
    from loopty.ir.flow import _fin_bound, _names_in

    term = schedule.term
    entry = schedule.kernel.default_entrypoint
    names_map = schedule.lowering.insn_ids
    active = [
        (stmt, names_map[stmt.id])
        for stmt in term.stmts
        if names_map.get(stmt.id) in entry.id_to_insn
    ]
    ends = [0]
    for cut in cuts:
        if isinstance(cut, Call) and type(cut).__name__ != "Kept":
            schedule._own(cut, "after")
            statements = _call_statements(term, cut._labels)
            matches = [i for i, (stmt, _) in enumerate(active) if stmt.id in statements]
        elif isinstance(cut, Array) or (
            hasattr(cut, "name") and type(cut).__name__ == "Kept"
        ):
            arr_name = schedule._array(cut, "after")
            matches = [
                i
                for i, (stmt, _) in enumerate(active)
                if stmt.assignee.array == arr_name
            ]
            split_red = schedule.__dict__.get("_split_reduce")
            is_sr_cut = (
                split_red is not None and arr_name in split_red.partial_names
            )
            if len(matches) > 1 and not is_sr_cut:
                raise ValueError("choose a boundary with a single writer")
            if is_sr_cut and matches:
                # Cut after ALL Stage-1 statements of split_reduce.
                s1_set = set(split_red.stage1_stmts)
                s1_matches = [
                    i for i, (stmt, _) in enumerate(active) if stmt.id in s1_set
                ]
                if s1_matches:
                    matches = s1_matches
        else:
            raise TypeError("after expects a call or a single-writer array handle")
        if not matches or matches[0] < ends[-1] or matches[-1] + 1 >= len(active):
            raise ValueError("cuts must leave nonempty phases in source order")
        ends.append(matches[-1] + 1)
    ends.append(len(active))

    raw_phases = [
        [stmt for stmt, _ in active[a:b]]
        for a, b in zip(ends[:-1], ends[1:], strict=True)
    ]

    # Identify dense program temporaries to promote to runner-managed buffers.
    all_temp_map = dict(term.temporaries)
    zero_stmt_ids = {f"{tname}.zeros": tname for tname in all_temp_map}
    phase_touches: dict[str, set[int]] = {}
    for p_idx, stmts in enumerate(raw_phases):
        for stmt in stmts:
            if stmt.id in zero_stmt_ids:
                continue
            for n in _stmt_names(stmt):
                if n in all_temp_map:
                    phase_touches.setdefault(n, set()).add(p_idx)

    promoted: list[tuple[str, ArrType, bool]] = []
    promoted_names: set[str] = set()
    scoped_names = {st.name for st in term.scoped_temporaries}
    all_stmt_ids = {s.id for s in term.stmts}
    for tname, ttype in term.temporaries:
        if tname in scoped_names:
            continue
        if (
            isinstance(ttype, ArrType)
            and ttype.domain is None
            and not any(ttype.ragged)
            and (
                len(phase_touches.get(tname, ())) > 1
                or f"{tname}.zeros" in all_stmt_ids
            )
        ):
            needs_zero = f"{tname}.zeros" in all_stmt_ids
            promoted.append((tname, ttype, needs_zero))
            promoted_names.add(tname)

    drop_zero_ids = {f"{tname}.zeros" for tname in promoted_names}
    all_params = dict(term.params)
    promoted_types = {tname: ttype for tname, ttype, _ in promoted}
    tables_map = dict(term.tables)
    reflected_map = dict(term.reflected)
    offsets_map = dict(term.offsets)
    size_set = set(term.sizes)

    phase_terms: list[Term] = []
    for p_idx, stmts in enumerate(raw_phases):
        p_stmts = [s for s in stmts if s.id not in drop_zero_ids]
        if not p_stmts:
            raise ValueError(
                f"phase {p_idx} has no computation statements after promoting "
                "intermediate zeroing; place cuts after kernel calls"
            )
        referenced: set[str] = set()
        inames_used: set[str] = set()
        for stmt in p_stmts:
            referenced |= _stmt_names(stmt)
            inames_used |= _stmt_inames(stmt)

        # Pull in companion counts/offsets arrays for any referenced ragged array
        # (and any ragged array whose counts family is referenced).
        changed = True
        while changed:
            changed = False
            for pname, ptype in all_params.items():
                if pname not in referenced or not isinstance(ptype, ArrType):
                    continue
                if any(ptype.ragged):
                    fam = counts_family(ptype)
                    if fam is not None:
                        if fam in all_params and fam not in referenced:
                            referenced.add(fam)
                            changed = True
                        off = term.offsets_of(fam)
                        if (
                            off is not None
                            and off in all_params
                            and off not in referenced
                        ):
                            referenced.add(off)
                            changed = True

        p_params: list[tuple[str, Any]] = []
        for pname, ptype in term.params:
            if pname in referenced:
                p_params.append((pname, ptype))
        for tname, ttype, _ in promoted:
            if tname in referenced:
                p_params.append((tname, ttype))

        p_temps = tuple(
            (tname, ttype)
            for tname, ttype in term.temporaries
            if tname not in promoted_names and tname in referenced
        )
        p_scoped = tuple(
            st for st in term.scoped_temporaries if st.name in referenced
        )

        # Collect sizes mentioned by phase params, temps, or statements
        p_size_names: set[str] = set()
        for _pname, ptype in (*p_params, *p_temps):
            if isinstance(ptype, ArrType):
                p_size_names |= _names_in(ptype.shape_terms)
                p_size_names |= _names_in(_fin_bound(ptype.dtype))
            else:
                p_size_names |= _names_in(_fin_bound(ptype))
        p_size_names |= referenced & size_set
        p_sizes = tuple(s for s in term.sizes if s in p_size_names)

        p_tables = tuple(
            (tname, tval) for tname, tval in term.tables if tname in referenced
        )
        p_reflected = tuple(
            (rname, rval) for rname, rval in term.reflected if rname in referenced
        )
        used_families = {
            counts_family(ptype)
            for _pname, ptype in p_params
            if isinstance(ptype, ArrType) and any(ptype.ragged)
        }
        p_offsets = tuple(
            (fam, off)
            for fam, off in offsets_map.items()
            if fam in used_families
        )
        p_binders = tuple(b for b in term.binders if b.name in inames_used)
        used_scopes = {b.scope for b in p_binders if b.scope}
        p_callsites = tuple(
            cs for cs in term.callsites if cs.labels in used_scopes
        )

        # Keep table/reflected names out of p_params
        _ = (tables_map, reflected_map, promoted_types)
        phase_terms.append(
            Term(
                name=f"{term.name}_phase_{p_idx}",
                params=tuple(p_params),
                temporaries=p_temps,
                scoped_temporaries=p_scoped,
                sizes=p_sizes,
                stmts=tuple(p_stmts),
                post=None,
                reflected=p_reflected,
                tables=p_tables,
                offsets=p_offsets,
                binders=p_binders,
                callsites=p_callsites,
                size_conditions=term.size_conditions,
            )
        )

    return tuple(phase_terms), tuple(promoted)

