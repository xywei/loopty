"""Static halo-width and carried-dependence verification for MPI distribution.

Checks that a Loopty ``Term`` / ``Schedule`` partitioned across MPI ranks along
one or more divided axes with declared ``(left, right)`` halo widths is sound:

1. **No loop-carried dependence along any divided axis**: uses
   :func:`loopty.ir.flow.dependences` in ISL to prove that no dependence pairs
   instances with distinct coordinates along a divided axis. If any exists,
   returns a concrete ISL witness pair and marks the check ``REFUTED``.
2. **Every affine read of a distributed input lies within the declared halo**:
   compares every read subscript along each divided axis against the owned
   coordinate (accounting for ``halo_offset_arg`` and ``periodic`` wrap-around)
   and, on multi-axis grids with ``include_corners=False``, refuses simultaneous
   off-axis diagonal/corner reads. Any out-of-halo read returns a concrete ISL
   witness index and marks the check ``REFUTED``.
3. **Non-affine / unanalyzable subscripts**: if any read or write subscript
   along a divided axis cannot be represented quasi-affinely (or references a
   reflected non-affine expression), marks the halo-sufficiency fact as
   :attr:`~lanky.ledger.Status.ASSUMED` /
   :attr:`~loopty.verify.decided.Outcome.UNDECIDED`
   with :attr:`~loopty.verify.decided.Cause.NOT_AFFINE` (never ``DECIDED`` or
   ``PROVED``), integrating with Loopty's S2 warning, strict-soundness refusal,
   and ``waive()`` mechanisms.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lanky.ir import Add as _lanky_Add
from lanky.ir import Var as _lanky_Var

from loopty.verify._mpi_shift import (
    ShiftInvarianceViolation,
    check_mpi_shift_invariance,
)

__all__ = [
    "CarriedDependenceViolation",
    "HaloViolation",
    "MPIHaloCheckResult",
    "NonAffineHaloRead",
    "ShiftInvarianceViolation",
    "check_mpi_halo_soundness",
    "enforce_mpi_halo_basis",
    "extract_term",
]


@dataclass(frozen=True)
class HaloViolation:
    """Concrete out-of-halo read (or unsupported corner read) witness."""

    axis: int
    array: str
    stmt_id: str
    read_index: str
    declared_halo: tuple[int, int]
    required_halo: tuple[int | None, int | None] | None
    witness: str


@dataclass(frozen=True)
class CarriedDependenceViolation:
    """Concrete cross-iteration dependence carried along a divided axis."""

    axis: int
    source_stmt: str
    sink_stmt: str
    witness: str


@dataclass(frozen=True)
class NonAffineHaloRead:
    """Subscript along a divided axis that cannot be statically analyzed."""

    axis: int
    array: str
    stmt_id: str
    read_index: str
    reason: str


@dataclass(frozen=True)
class MPIHaloCheckResult:
    """Result of static MPI halo-width and carried-dependence verification."""

    owner: str
    axes: tuple[int, ...]
    declared_halos: tuple[tuple[int, int], ...]
    required_halos: tuple[tuple[int | None, int | None], ...]
    halo_violations: tuple[HaloViolation, ...]
    carried_dependences: tuple[CarriedDependenceViolation, ...]
    non_affine_reads: tuple[NonAffineHaloRead, ...]
    primary_fact: Any
    facts: tuple[Any, ...]
    shift_violations: tuple[ShiftInvarianceViolation, ...] = ()

    @property
    def is_refuted(self) -> bool:
        return bool(
            self.halo_violations
            or self.carried_dependences
            or self.shift_violations
        )

    @property
    def is_undecided(self) -> bool:
        return not self.is_refuted and bool(self.non_affine_reads)

    @property
    def is_proved(self) -> bool:
        return not self.is_refuted and not self.is_undecided

    def refusal_message(self) -> str:
        """Format a clear refusal message citing concrete ISL witness(es)."""
        lines: list[str] = []
        if self.carried_dependences:
            lines.append(
                f"{self.owner}: loop-carried dependence along divided axis "
                "(no halo width makes MPI ranks independent):"
            )
            for dep in self.carried_dependences[:4]:
                lines.append(
                    f"  axis {dep.axis} ({dep.source_stmt} -> {dep.sink_stmt}): "
                    f"{dep.witness}"
                )
        if self.halo_violations:
            lines.append(
                f"{self.owner}: kernel reads outside declared MPI halo:"
            )
            for v in self.halo_violations[:4]:
                req_txt = ""
                if v.required_halo is not None:
                    r_lo, r_hi = v.required_halo
                    req_txt = (
                        f"; required halo "
                        f"({r_lo if r_lo is not None else 'unbounded'}, "
                        f"{r_hi if r_hi is not None else 'unbounded'})"
                    )
                lines.append(
                    f"  axis {v.axis}, {v.stmt_id} reading {v.read_index} "
                    f"with declared halo {v.declared_halo}{req_txt}: {v.witness}"
                )
        if self.shift_violations:
            lines.append(
                f"{self.owner}: kernel is not shift/size-invariant across MPI ranks:"
            )
            for sv in self.shift_violations[:4]:
                lines.append(
                    f"  axis {sv.axis}, {sv.stmt_id} ({sv.kind}): {sv.witness}"
                )
        return "\n".join(lines)


def extract_term(schedule: Any) -> Any | None:
    """Extract a Loopty ``Term`` from a ``Schedule``, ``Kernel``, or ``Term``."""
    if schedule is None:
        return None
    from loopty.ir.term import Term

    if isinstance(schedule, Term):
        return schedule
    term = getattr(schedule, "_term", None)
    if isinstance(term, Term):
        return term
    term = getattr(schedule, "term", None)
    if isinstance(term, Term):
        return term
    trace_fn = getattr(schedule, "trace", None)
    if callable(trace_fn):
        traced = trace_fn()
        if isinstance(traced, Term):
            return traced
    return None


def _render_access(array: str, indices: Sequence[Any]) -> str:
    from lanky.terms import render

    return f"{array}[{', '.join(render(idx) for idx in indices)}]"


def _render_expr(expr: Any) -> str:
    from lanky.terms import render

    return str(render(expr))


def _expr_free_vars(expr: Any) -> set[str]:
    from loopty.ir.description import variables_in

    return set(variables_in(expr))


def _try_expr_text(
    expr: Any,
    reflected_names: set[str],
    rename: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Render ``expr`` as quasi-affine ISL text, or return ``(None, reason)``."""
    from loopty.ir import flow

    used_reflected = _expr_free_vars(expr) & reflected_names
    if used_reflected:
        names = ", ".join(sorted(used_reflected))
        return None, f"depends on reflected non-affine term ({names})"
    try:
        return flow.expr_text(expr, rename, None), None
    except flow.NonAffine as exc:
        return None, str(exc)


def _point_coords(isl_obj: Any, pt: Any) -> tuple[dict[str, int], dict[str, int]]:
    """Extract ``(param_vals, set_vals)`` from an ``isl.Point``."""
    import islpy as isl

    params: dict[str, int] = {}
    for k in range(isl_obj.dim(isl.dim_type.param)):
        name = isl_obj.get_dim_name(isl.dim_type.param, k)
        if name:
            params[name] = int(pt.get_coordinate_val(isl.dim_type.param, k).to_python())
    coords: dict[str, int] = {}
    for k in range(isl_obj.dim(isl.dim_type.set)):
        name = isl_obj.get_dim_name(isl.dim_type.set, k)
        coords[name or f"d{k}"] = int(
            pt.get_coordinate_val(isl.dim_type.set, k).to_python()
        )
    return params, coords


def _eval_pw_aff_at_point(
    isl: Any,
    params: Sequence[str],
    inames: Sequence[str],
    expr_txt: str,
    pt: Any,
    dom_space: Any,
) -> int | None:
    """Evaluate an ISL expression text at a concrete ``isl.Point``."""
    p_hdr = f"[{', '.join(params)}] -> " if params else ""
    s_hdr = f"[{', '.join(inames)}]"
    try:
        pw = isl.PwAff(f"{p_hdr}{{ {s_hdr} -> [({expr_txt})] }}")
        # Align parameter spaces between pw and pt's space.
        probe = isl.Set.from_point(pt)
        probe, pw_dom = isl.align_two(probe, pw.domain())
        pw_aligned = pw.align_params(probe.get_space())
        pt_aligned = probe.sample_point()
        val = pw_aligned.eval(pt_aligned)
        if val.is_int():
            return int(val.to_python())
    except Exception:  # noqa: BLE001 - best-effort witness evaluation
        return None
    return None


def _max_pw_aff_on_domain(
    isl: Any,
    dom: Any,
    params: Sequence[str],
    inames: Sequence[str],
    expr_txt: str,
) -> int | None:
    """Return finite max of ``expr_txt`` over ``dom``, or ``None`` if unbounded."""
    if dom.is_empty():
        return 0
    p_hdr = f"[{', '.join(params)}] -> " if params else ""
    s_hdr = f"[{', '.join(inames)}]"
    pw = isl.PwAff(f"{p_hdr}{{ {s_hdr} -> [({expr_txt})] }}")
    dom_a, pw_dom_a = isl.align_two(dom, pw.domain())
    pw_a = pw.align_params(dom_a.get_space())
    val = pw_a.intersect_domain(dom_a).max_val()
    if val.is_int():
        return int(val.to_python())
    return None


def _all_isl_params(
    isl: Any,
    dom: Any,
    inames: Sequence[str],
    *expr_texts: str,
) -> list[str]:
    from loopty.ir import flow

    names: set[str] = set()
    for k in range(dom.dim(isl.dim_type.param)):
        nm = dom.get_dim_name(isl.dim_type.param, k)
        if nm:
            names.add(nm)
    iname_set = set(inames)
    for txt in expr_texts:
        if txt:
            names.update(flow.free_names(txt) - iname_set)
    return sorted(names)


def _is_reduced_output(
    arr_name: str,
    arr_type: Any,
    axes: tuple[int, ...],
    distributed_outputs: set[str] | None,
    reduce_op: str | None,
) -> bool:
    if distributed_outputs is not None:
        return arr_name not in distributed_outputs
    if reduce_op is not None:
        return True
    if arr_type is None or getattr(arr_type, "ndim", 0) <= max(axes):
        return True
    return False


def _classify_distributed_inputs(
    term: Any,
    axes: tuple[int, ...],
    *,
    distributed_inputs: Sequence[str] | None,
    halo_inputs: Sequence[str] | None,
    distributed_outputs: Sequence[str] | None,
    halo_offset_arg: str | None,
    reduce_op: str | None,
    declared_halos: tuple[tuple[int, int], ...],
) -> tuple[set[str], set[str], set[str]]:
    """Classify ``(dist_in, halo_in, written_arrays)`` for ``term``."""
    from loopty.ir.term import ArrType

    params_map = dict(term.params)
    written_arrays = {stmt.assignee.array for stmt in term.stmts}
    dist_out_override = (
        set(distributed_outputs) if distributed_outputs is not None else None
    )

    # Determine output axis extents along each divided axis when available.
    out_extents: dict[int, set[str]] = {ax: set() for ax in axes}
    for w_arr in written_arrays:
        w_typ = params_map.get(w_arr)
        if not isinstance(w_typ, ArrType):
            continue
        if _is_reduced_output(w_arr, w_typ, axes, dist_out_override, reduce_op):
            continue
        for ax in axes:
            if ax < w_typ.ndim:
                out_extents[ax].add(_render_expr(w_typ.axes[ax]))

    max_ax = max(axes)
    if distributed_inputs is not None:
        dist_in = {
            nm
            for nm in distributed_inputs
            if isinstance(params_map.get(nm), ArrType)
            and params_map[nm].ndim > max_ax
        }
    else:
        has_sym_reduce_in = False
        if reduce_op is not None and halo_offset_arg is None:
            for nm, typ in term.params:
                if not isinstance(typ, ArrType) or typ.ndim <= max_ax:
                    continue
                if nm in written_arrays and _is_reduced_output(
                    nm, typ, axes, dist_out_override, reduce_op
                ):
                    continue
                if all(not isinstance(typ.axes[ax], int) for ax in axes):
                    has_sym_reduce_in = True
                    break
        dist_in = set()
        for nm, typ in term.params:
            if not isinstance(typ, ArrType) or typ.ndim <= max_ax:
                continue
            # Exclude pure write-only outputs unless they are also read.
            if nm in written_arrays and _is_reduced_output(
                nm, typ, axes, dist_out_override, reduce_op
            ):
                continue
            if halo_offset_arg is not None:
                dist_in.add(nm)
                continue
            if reduce_op is not None:
                if has_sym_reduce_in and any(
                    isinstance(typ.axes[ax], int) for ax in axes
                ):
                    continue
                dist_in.add(nm)
                continue
            # Match output axis extents, or include any array with symbolic
            # extent along every divided axis (e.g. ragged CSR source arrays).
            matches_all = True
            for ax in axes:
                ext = typ.axes[ax]
                ext_s = _render_expr(ext)
                if out_extents[ax]:
                    if ext_s in out_extents[ax]:
                        continue
                    # Symbolic extent (not an integer constant) may still be
                    # partitioned along this axis at runtime.
                    if not isinstance(ext, int):
                        continue
                    matches_all = False
                    break
                elif isinstance(ext, int) and ext <= 1:
                    matches_all = False
                    break
            if matches_all:
                dist_in.add(nm)

    has_any_halo = any(lo > 0 or hi > 0 for lo, hi in declared_halos)
    if halo_inputs is not None:
        halo_in = set(halo_inputs)
    elif has_any_halo:
        halo_in = set(dist_in)
    else:
        halo_in = set()

    return dist_in, halo_in, written_arrays


def _apply_assumptions(dom: Any, schedule: Any) -> Any:
    """Intersect ``dom`` with any ``Schedule.assume(...)`` size assumptions."""
    assumed = getattr(schedule, "_assumptions", None) or ()
    if not assumed:
        return dom
    from loopty.ir import flow

    try:
        return flow.assume_sizes(dom, assumed)
    except Exception:  # noqa: BLE001 - conservative fallback if unrelated params
        return dom


def _check_carried_dependences(
    term: Any,
    schedule: Any,
    axes: tuple[int, ...],
    *,
    distributed_outputs: set[str] | None,
    reduce_op: str | None,
    reflected_names: set[str],
) -> tuple[list[CarriedDependenceViolation], list[NonAffineHaloRead]]:
    """Detect loop-carried dependences along any divided axis using ISL."""
    import islpy as isl

    from loopty.ir import flow
    from loopty.ir.term import ArrType

    violations: list[CarriedDependenceViolation] = []
    non_affine: list[NonAffineHaloRead] = []

    deps = flow.dependences(term)
    if deps.is_empty():
        return violations, non_affine

    deps = _apply_assumptions(deps, schedule)
    if deps.is_empty():
        return violations, non_affine

    params_map = dict(term.params)
    temp_map = dict(getattr(term, "temporaries", ()))
    all_arrays = {**params_map, **temp_map}
    stmts = term.stmts
    width = max((len(s.inames) for s in stmts), default=0)

    src_dims = ", ".join(["s", *(f"d{k}" for k in range(width))])
    dst_dims = ", ".join(["s'", *(f"d{k}'" for k in range(width))])
    base_params = [
        deps.get_dim_name(isl.dim_type.param, p)
        for p in range(deps.dim(isl.dim_type.param))
        if deps.get_dim_name(isl.dim_type.param, p)
    ]

    for ax in axes:
        # Compute each statement's coordinate expression along axis `ax` in
        # source (`d{k}`) and sink (`d{k}'`) variable spaces.
        stmt_coord_src: dict[int, str | None] = {}
        stmt_coord_dst: dict[int, str | None] = {}
        for s_idx, stmt in enumerate(stmts):
            w_arr = stmt.assignee.array
            w_typ = all_arrays.get(w_arr)
            rename_src = {nm: f"d{k}" for k, nm in enumerate(stmt.inames)}
            rename_dst = {nm: f"d{k}'" for k, nm in enumerate(stmt.inames)}
            if (
                isinstance(w_typ, ArrType)
                and ax < len(stmt.assignee.indices)
                and not (
                    w_arr in params_map
                    and _is_reduced_output(
                        w_arr, w_typ, axes, distributed_outputs, reduce_op
                    )
                )
            ):
                w_expr = stmt.assignee.indices[ax]
                c_src, reason = _try_expr_text(w_expr, reflected_names, rename_src)
                if c_src is None:
                    non_affine.append(
                        NonAffineHaloRead(
                            axis=ax,
                            array=w_arr,
                            stmt_id=stmt.id,
                            read_index=_render_access(w_arr, stmt.assignee.indices),
                            reason=(
                                f"non-affine write subscript along divided axis {ax}: "
                                f"{reason}"
                            ),
                        )
                    )
                    stmt_coord_src[s_idx] = None
                    stmt_coord_dst[s_idx] = None
                else:
                    c_dst, _ = _try_expr_text(w_expr, reflected_names, rename_dst)
                    stmt_coord_src[s_idx] = c_src
                    stmt_coord_dst[s_idx] = c_dst
            elif ax < len(stmt.inames):
                stmt_coord_src[s_idx] = f"d{ax}"
                stmt_coord_dst[s_idx] = f"d{ax}'"
            else:
                stmt_coord_src[s_idx] = None
                stmt_coord_dst[s_idx] = None

        for s_src in range(len(stmts)):
            c_src = stmt_coord_src.get(s_src)
            if c_src is None:
                continue
            for s_dst in range(len(stmts)):
                c_dst = stmt_coord_dst.get(s_dst)
                if c_dst is None:
                    continue
                extra_p = sorted(
                    set(base_params)
                    | (
                        flow.free_names(f"{c_src} {c_dst}")
                        - {"s", "s'"}
                        - {f"d{k}" for k in range(width)}
                        - {f"d{k}'" for k in range(width)}
                    )
                )
                p_hdr = f"[{', '.join(extra_p)}] -> " if extra_p else ""
                filt = isl.Map(
                    f"{p_hdr}{{ [{src_dims}] -> [{dst_dims}] : "
                    f"s = {s_src} and s' = {s_dst} and "
                    f"({c_src} < {c_dst} or {c_src} > {c_dst}) }}"
                )
                deps_a, filt_a = isl.align_two(deps, filt)
                carried = deps_a.intersect(filt_a)
                if carried.is_empty():
                    continue

                wrapped = carried.wrap()
                pt = wrapped.sample_point()
                p_vals = {
                    wrapped.get_dim_name(isl.dim_type.param, k): int(
                        pt.get_coordinate_val(isl.dim_type.param, k).to_python()
                    )
                    for k in range(wrapped.dim(isl.dim_type.param))
                    if wrapped.get_dim_name(isl.dim_type.param, k)
                }
                # In wrapped map, dims are [s, d0..d_{W-1}, s', d0'..d_{W-1}'].
                stride = 1 + width
                src_vals = {
                    stmts[s_src].inames[k]: int(
                        pt.get_coordinate_val(isl.dim_type.set, 1 + k).to_python()
                    )
                    for k in range(len(stmts[s_src].inames))
                }
                dst_vals = {
                    stmts[s_dst].inames[k]: int(
                        pt.get_coordinate_val(
                            isl.dim_type.set, stride + 1 + k
                        ).to_python()
                    )
                    for k in range(len(stmts[s_dst].inames))
                }
                p_str = ", ".join(f"{k}={v}" for k, v in sorted(p_vals.items()))
                src_str = ", ".join(f"{k}={v}" for k, v in src_vals.items())
                dst_str = ", ".join(f"{k}={v}" for k, v in dst_vals.items())
                at_p = f"at ({p_str}): " if p_str else ""
                witness = (
                    f"{at_p}{stmts[s_src].id}[{src_str}] -> "
                    f"{stmts[s_dst].id}[{dst_str}] carries dependence along axis {ax}"
                )
                violations.append(
                    CarriedDependenceViolation(
                        axis=ax,
                        source_stmt=stmts[s_src].id,
                        sink_stmt=stmts[s_dst].id,
                        witness=witness,
                    )
                )

    return violations, non_affine


def _resolve_owned_expr(
    stmt: Any,
    ax: int,
    axes: tuple[int, ...],
    *,
    acc_inames: Sequence[str],
    params_map: Mapping[str, Any],
    all_arrays: Mapping[str, Any],
    distributed_outputs: set[str] | None,
    reduce_op: str | None,
    arr_type: Any,
) -> Any | None:
    """Return the owned coordinate expression along ``ax`` for ``stmt``."""

    from loopty.ir.term import ArrType

    w_arr = stmt.assignee.array
    w_typ = all_arrays.get(w_arr)
    if (
        isinstance(w_typ, ArrType)
        and ax < len(stmt.assignee.indices)
        and not (
            w_arr in params_map
            and _is_reduced_output(w_arr, w_typ, axes, distributed_outputs, reduce_op)
        )
    ):
        return stmt.assignee.indices[ax]

    # Distributed reduction statement (e.g., dot product with reduce_op="sum"):
    # match the reduction iname corresponding to divided axis `ax`.
    if reduce_op is not None:
        red_inames = [nm for nm in acc_inames if nm not in stmt.inames]
        if red_inames:
            # Prefer matching by positional axis among reduction inames if
            # dimensions align, otherwise match single reduction iname.
            pos = axes.index(ax) if ax in axes else ax
            if pos < len(red_inames):
                return _lanky_Var(red_inames[pos])
            if len(red_inames) == 1:
                return _lanky_Var(red_inames[0])

    if ax < len(stmt.inames):
        return _lanky_Var(stmt.inames[ax])
    return None


def _apply_halo_offset_contract(
    isl: Any,
    dom: Any,
    *,
    inames: Sequence[str],
    halo_offset_arg: str,
    allow_lo: int,
    allow_hi: int,
    in_ext_txt: str | None,
    out_ext_txt: str | None,
) -> Any:
    """Intersect ``dom`` with the runtime contract of ``halo_offset_arg``."""
    conds = [f"0 <= {halo_offset_arg} <= {allow_lo}"]
    if in_ext_txt and out_ext_txt:
        conds.append(f"{out_ext_txt} >= 1")
        conds.append(f"{out_ext_txt} + {halo_offset_arg} <= {in_ext_txt}")
        conds.append(f"{in_ext_txt} <= {out_ext_txt} + {halo_offset_arg} + {allow_hi}")
    params = _all_isl_params(
        isl, dom, inames, halo_offset_arg, in_ext_txt or "", out_ext_txt or ""
    )
    p_hdr = f"[{', '.join(params)}] -> " if params else ""
    s_hdr = f"[{', '.join(inames)}]"
    contract = isl.Set(f"{p_hdr}{{ {s_hdr} : {' and '.join(conds)} }}")
    dom_a, con_a = isl.align_two(dom, contract)
    return dom_a.intersect(con_a)


def check_mpi_halo_soundness(
    schedule: Any,
    *,
    axes: Sequence[int],
    halos: Sequence[tuple[int, int]],
    periodics: Sequence[bool],
    owner: str = "mpi",
    distributed_inputs: Sequence[str] | None = None,
    halo_inputs: Sequence[str] | None = None,
    distributed_outputs: Sequence[str] | None = None,
    halo_offset_arg: str | None = None,
    reduce_op: str | None = None,
    include_corners: bool = True,
) -> MPIHaloCheckResult | None:
    """Statically verify MPI halo sufficiency and carried-dependence freedom.

    Returns ``None`` if ``schedule`` does not expose a Loopty ``Term`` (e.g.,
    a raw Python callable with ``backend="native"``). Otherwise returns an
    :class:`MPIHaloCheckResult` whose ``primary_fact`` is a
    :class:`~loopty.verify.decided.DecidedFact`.
    """
    term = extract_term(schedule)
    if term is None:
        return None

    import islpy as isl
    from lanky.ledger import Fact, Status, fact_id

    from loopty.ir import flow
    from loopty.ir.term import ArrType
    from loopty.verify.decided import CAUSE, Cause, as_decided

    axes_t = tuple(int(a) for a in axes)
    halos_t = tuple((int(lo), int(hi)) for lo, hi in halos)
    periodics_t = tuple(bool(p) for p in periodics)
    if not (len(axes_t) == len(halos_t) == len(periodics_t)):
        raise ValueError("axes, halos, and periodics must have equal length")

    detail = (
        f"axis={axes_t[0]}:halo={halos_t[0]}"
        if len(axes_t) == 1
        else f"axes={axes_t}:halos={halos_t}"
    )
    fid = fact_id("mpi-halo", owner, detail=detail)
    where = getattr(term, "where", "") or ""

    if not axes_t:
        proved = as_decided(
            Fact(
                id=fid,
                kind="mpi-halo",
                statement=f"{owner}: no axis is split across MPI ranks",
                term=None,
                status=Status.DECIDED,
                decided_by="isl",
                provenance={
                    "axes": axes_t,
                    "declared_halos": halos_t,
                    "required_halos": (),
                    "carried_dependence": False,
                    "halo_sufficiency": "proved",
                },
                where=where,
                owner=owner,
            )
        )
        return MPIHaloCheckResult(
            owner=owner,
            axes=axes_t,
            declared_halos=halos_t,
            required_halos=(),
            halo_violations=(),
            carried_dependences=(),
            non_affine_reads=(),
            primary_fact=proved,
            facts=(proved,),
        )

    params_map = dict(term.params)
    temp_map = dict(getattr(term, "temporaries", ()))
    all_arrays = {**params_map, **temp_map}
    reflected_names = {str(nm) for nm, _expr in getattr(term, "reflected", ())}
    dist_out_override = (
        set(distributed_outputs) if distributed_outputs is not None else None
    )

    dist_in, halo_in, _written_arrays = _classify_distributed_inputs(
        term,
        axes_t,
        distributed_inputs=distributed_inputs,
        halo_inputs=halo_inputs,
        distributed_outputs=distributed_outputs,
        halo_offset_arg=halo_offset_arg,
        reduce_op=reduce_op,
        declared_halos=halos_t,
    )

    # 1. Check loop-carried dependences along every divided axis.
    carried_deps, dep_non_affine = _check_carried_dependences(
        term,
        schedule,
        axes_t,
        distributed_outputs=dist_out_override,
        reduce_op=reduce_op,
        reflected_names=reflected_names,
    )

    halo_violations: list[HaloViolation] = []
    non_affine_reads: list[NonAffineHaloRead] = list(dep_non_affine)
    # Track required (left, right) per divided axis across all affine reads.
    # None means unbounded / parametric.
    req_lo_per_ax: list[int | None] = [0 for _ in axes_t]
    req_hi_per_ax: list[int | None] = [0 for _ in axes_t]

    # 2. Inspect every read access along every divided axis.
    for stmt in term.stmts:
        for arr, indices, kind, acc_inames, acc_domain in flow.statement_accesses(
            stmt, term
        ):
            if kind not in ("read", "acc"):
                continue
            if arr not in dist_in:
                continue
            arr_type = params_map.get(arr)
            if not isinstance(arr_type, ArrType):
                continue

            dom_base = _apply_assumptions(acc_domain, schedule)
            if dom_base.is_empty():
                continue

            read_text = _render_access(arr, indices)
            is_halo_arr = arr in halo_in

            # Keep affine (r_txt, c_txt, dom) per divided axis for corner check.
            axis_affine_info: dict[int, tuple[str, str, Any]] = {}

            for ax_pos, ax in enumerate(axes_t):
                if ax >= len(indices):
                    continue
                h_lo, h_hi = halos_t[ax_pos]
                allow_lo, allow_hi = (h_lo, h_hi) if is_halo_arr else (0, 0)
                is_periodic = periodics_t[ax_pos]

                owned_expr = _resolve_owned_expr(
                    stmt,
                    ax,
                    axes_t,
                    acc_inames=acc_inames,
                    params_map=params_map,
                    all_arrays=all_arrays,
                    distributed_outputs=dist_out_override,
                    reduce_op=reduce_op,
                    arr_type=arr_type,
                )
                if owned_expr is None:
                    non_affine_reads.append(
                        NonAffineHaloRead(
                            axis=ax,
                            array=arr,
                            stmt_id=stmt.id,
                            read_index=read_text,
                            reason=(
                                f"cannot determine owned coordinate along divided "
                                f"axis {ax} for {stmt.id}"
                            ),
                        )
                    )
                    continue

                # Account for explicit halo_offset_arg on halo-exchanged inputs.
                dom = dom_base
                center_expr = owned_expr
                if halo_offset_arg is not None and is_halo_arr and len(axes_t) == 1:
                    center_expr = _lanky_Add((owned_expr, _lanky_Var(halo_offset_arg)))
                    in_ext_txt, _ = (
                        _try_expr_text(arr_type.axes[ax], reflected_names)
                        if ax < arr_type.ndim
                        else (None, None)
                    )
                    w_typ = all_arrays.get(stmt.assignee.array)
                    out_ext_txt, _ = (
                        _try_expr_text(w_typ.axes[ax], reflected_names)
                        if isinstance(w_typ, ArrType) and ax < w_typ.ndim
                        else (None, None)
                    )
                    dom = _apply_halo_offset_contract(
                        isl,
                        dom,
                        inames=acc_inames,
                        halo_offset_arg=halo_offset_arg,
                        allow_lo=allow_lo,
                        allow_hi=allow_hi,
                        in_ext_txt=in_ext_txt,
                        out_ext_txt=out_ext_txt,
                    )
                    if dom.is_empty():
                        continue

                r_expr = indices[ax]
                r_txt, r_reason = _try_expr_text(r_expr, reflected_names)
                c_txt, c_reason = _try_expr_text(center_expr, reflected_names)
                if r_txt is None or c_txt is None:
                    why = r_reason or c_reason or "subscript is not quasi-affine"
                    non_affine_reads.append(
                        NonAffineHaloRead(
                            axis=ax,
                            array=arr,
                            stmt_id=stmt.id,
                            read_index=read_text,
                            reason=(
                                f"non-affine subscript {read_text} along divided "
                                f"axis {ax}: {why}"
                            ),
                        )
                    )
                    continue

                axis_affine_info[ax] = (r_txt, c_txt, dom)

                # Axis extent for periodic wrap-around.
                n_txt: str | None = None
                if is_periodic and ax < arr_type.ndim:
                    n_txt, _ = _try_expr_text(arr_type.axes[ax], reflected_names)

                all_p = _all_isl_params(isl, dom, acc_inames, r_txt, c_txt, n_txt or "")
                p_hdr = f"[{', '.join(all_p)}] -> " if all_p else ""
                s_hdr = f"[{', '.join(acc_inames)}]"

                # Compute exact required (left, right) for non-periodic reads.
                read_req_lo: int | None
                read_req_hi: int | None
                if not is_periodic or n_txt is None:
                    max_l = _max_pw_aff_on_domain(
                        isl, dom, all_p, acc_inames, f"({c_txt}) - ({r_txt})"
                    )
                    max_r = _max_pw_aff_on_domain(
                        isl, dom, all_p, acc_inames, f"({r_txt}) - ({c_txt})"
                    )
                    read_req_lo = max(0, max_l) if max_l is not None else None
                    read_req_hi = max(0, max_r) if max_r is not None else None
                else:
                    # Under periodic wrap-around, direct distance if within N/2,
                    # otherwise wrapped distance; compute tight bound per side
                    # using direct distance when bounded or wrapped distance.
                    max_l_dir = _max_pw_aff_on_domain(
                        isl, dom, all_p, acc_inames, f"({c_txt}) - ({r_txt})"
                    )
                    max_r_dir = _max_pw_aff_on_domain(
                        isl, dom, all_p, acc_inames, f"({r_txt}) - ({c_txt})"
                    )
                    max_l_wrap = _max_pw_aff_on_domain(
                        isl,
                        dom,
                        all_p,
                        acc_inames,
                        f"({c_txt}) + ({n_txt}) - ({r_txt})",
                    )
                    max_r_wrap = _max_pw_aff_on_domain(
                        isl,
                        dom,
                        all_p,
                        acc_inames,
                        f"({r_txt}) + ({n_txt}) - ({c_txt})",
                    )
                    # Best finite bound on each side for reporting.
                    if max_l_dir is not None:
                        read_req_lo = max(0, max_l_dir)
                    elif max_l_wrap is not None:
                        read_req_lo = max(0, max_l_wrap)
                    else:
                        read_req_lo = None
                    if max_r_dir is not None:
                        read_req_hi = max(0, max_r_dir)
                    elif max_r_wrap is not None:
                        read_req_hi = max(0, max_r_wrap)
                    else:
                        read_req_hi = None

                # Build exact ISL ok_set and bad_set = dom \ ok_set.
                direct_cond = (
                    f"(({c_txt}) - {allow_lo} <= ({r_txt}) "
                    f"and ({r_txt}) <= ({c_txt}) + {allow_hi})"
                )
                if is_periodic and n_txt is not None:
                    # Wrap right (near N-1 -> near 0) or wrap left (near 0 -> near N-1).
                    wrap_right = (
                        f"(({r_txt}) < ({c_txt}) "
                        f"and ({r_txt}) + ({n_txt}) - ({c_txt}) <= {allow_hi})"
                    )
                    wrap_left = (
                        f"(({r_txt}) > ({c_txt}) "
                        f"and ({c_txt}) + ({n_txt}) - ({r_txt}) <= {allow_lo})"
                    )
                    ok_cond = f"{direct_cond} or {wrap_right} or {wrap_left}"
                else:
                    ok_cond = direct_cond

                ok_set = isl.Set(f"{p_hdr}{{ {s_hdr} : {ok_cond} }}")
                dom_a, ok_a = isl.align_two(dom, ok_set)
                bad = dom_a.subtract(ok_a)

                # Update aggregate required halo for reporting (when periodic ok,
                # clamp reporting to declared halo if wrapped distances satisfied).
                if bad.is_empty():
                    if is_periodic and read_req_lo is None:
                        read_req_lo = allow_lo
                    if is_periodic and read_req_hi is None:
                        read_req_hi = allow_hi
                if req_lo_per_ax[ax_pos] is not None:
                    if read_req_lo is None:
                        req_lo_per_ax[ax_pos] = None
                    else:
                        req_lo_per_ax[ax_pos] = max(
                            req_lo_per_ax[ax_pos], read_req_lo  # type: ignore[arg-type]
                        )
                if req_hi_per_ax[ax_pos] is not None:
                    if read_req_hi is None:
                        req_hi_per_ax[ax_pos] = None
                    else:
                        req_hi_per_ax[ax_pos] = max(
                            req_hi_per_ax[ax_pos], read_req_hi  # type: ignore[arg-type]
                        )

                if not bad.is_empty():
                    pt = bad.sample_point()
                    p_vals, c_vals = _point_coords(bad, pt)
                    r_val = _eval_pw_aff_at_point(
                        isl, all_p, acc_inames, r_txt, pt, bad.get_space()
                    )
                    c_val = _eval_pw_aff_at_point(
                        isl, all_p, acc_inames, c_txt, pt, bad.get_space()
                    )
                    p_str = ", ".join(f"{k}={v}" for k, v in sorted(p_vals.items()))
                    i_str = ", ".join(f"{k}={v}" for k, v in c_vals.items())
                    where_pt = f"at {i_str}" + (f" ({p_str})" if p_str else "")
                    if r_val is not None and c_val is not None:
                        delta = r_val - c_val
                        witness = (
                            f"{where_pt}: owned index {c_val} reads {arr} at "
                            f"axis-{ax} index {r_val} (offset {delta:+d} outside "
                            f"declared halo [-{allow_lo}, +{allow_hi}])"
                        )
                    else:
                        witness = (
                            f"{where_pt}: read index {r_txt} outside "
                            f"[{c_txt} - {allow_lo}, {c_txt} + {allow_hi}]"
                        )
                    halo_violations.append(
                        HaloViolation(
                            axis=ax,
                            array=arr,
                            stmt_id=stmt.id,
                            read_index=read_text,
                            declared_halo=(allow_lo, allow_hi),
                            required_halo=(read_req_lo, read_req_hi),
                            witness=witness,
                        )
                    )

            # 3. On multi-axis grids with include_corners=False, refuse
            # simultaneous off-axis diagonal/corner reads across >= 2 divided axes.
            if not include_corners and is_halo_arr and len(axis_affine_info) >= 2:
                checked_axes = sorted(axis_affine_info)
                for idx_a in range(len(checked_axes)):
                    ax_a = checked_axes[idx_a]
                    ra_txt, ca_txt, dom_a = axis_affine_info[ax_a]
                    for idx_b in range(idx_a + 1, len(checked_axes)):
                        ax_b = checked_axes[idx_b]
                        rb_txt, cb_txt, _dom_b = axis_affine_info[ax_b]
                        all_p = _all_isl_params(
                            isl, dom_a, acc_inames, ra_txt, ca_txt, rb_txt, cb_txt
                        )
                        p_hdr = f"[{', '.join(all_p)}] -> " if all_p else ""
                        s_hdr = f"[{', '.join(acc_inames)}]"
                        diag_set = isl.Set(
                            f"{p_hdr}{{ {s_hdr} : "
                            f"(({ra_txt}) < ({ca_txt}) or ({ra_txt}) > ({ca_txt})) and "
                            f"(({rb_txt}) < ({cb_txt}) or ({rb_txt}) > ({cb_txt})) }}"
                        )
                        dom_al, diag_al = isl.align_two(dom_a, diag_set)
                        bad_corner = dom_al.intersect(diag_al)
                        if not bad_corner.is_empty():
                            pt = bad_corner.sample_point()
                            p_vals, c_vals = _point_coords(bad_corner, pt)
                            p_str = ", ".join(
                                f"{k}={v}" for k, v in sorted(p_vals.items())
                            )
                            i_str = ", ".join(f"{k}={v}" for k, v in c_vals.items())
                            where_pt = f"at {i_str}" + (f" ({p_str})" if p_str else "")
                            halo_violations.append(
                                HaloViolation(
                                    axis=ax_a,
                                    array=arr,
                                    stmt_id=stmt.id,
                                    read_index=read_text,
                                    declared_halo=halos_t[axes_t.index(ax_a)],
                                    required_halo=None,
                                    witness=(
                                        f"{where_pt}: diagonal/corner ghost read "
                                        f"across divided axes ({ax_a}, {ax_b}) "
                                        "requires include_corners=True"
                                    ),
                                )
                            )

    required_halos_t = tuple(
        (lo, hi) for lo, hi in zip(req_lo_per_ax, req_hi_per_ax, strict=True)
    )

    # 3b. Check shift/size invariance along every divided axis (#1051):
    # refuses divided loop indices / sizes used as numerical values and
    # guards / reduction domains that are not window-shift invariant.
    shift_violations = check_mpi_shift_invariance(
        term,
        schedule,
        axes_t,
        halos_t,
        periodics_t,
        dist_in=dist_in,
        written_arrays=_written_arrays,
        distributed_outputs=dist_out_override,
        halo_offset_arg=halo_offset_arg,
        reduce_op=reduce_op,
        reflected_names=reflected_names,
    )

    # 4. Construct DecidedFact(s).
    if halo_violations or carried_deps or shift_violations:
        reasons: list[str] = []
        if carried_deps:
            reasons.append(carried_deps[0].witness)
        if halo_violations:
            reasons.append(halo_violations[0].witness)
        if shift_violations:
            reasons.append(shift_violations[0].witness)
        primary_fact = as_decided(
            Fact(
                id=fid,
                kind="mpi-halo",
                statement=(
                    f"{owner}: declared halo {halos_t} along axis {axes_t} is "
                    "refuted by kernel accesses, carried dependences, or "
                    "non-shift-invariant index/size/guard use"
                ),
                term=None,
                status=Status.REFUTED,
                decided_by="isl",
                provenance={
                    "axes": axes_t,
                    "declared_halos": halos_t,
                    "required_halos": required_halos_t,
                    "carried_dependence": bool(carried_deps),
                    "shift_invariant": not bool(shift_violations),
                    "halo_sufficiency": "refuted",
                    "reason": "; ".join(reasons),
                    "witnesses": tuple(
                        [d.witness for d in carried_deps]
                        + [v.witness for v in halo_violations]
                        + [sv.witness for sv in shift_violations]
                    ),
                },
                where=where,
                owner=owner,
            )
        )
    elif non_affine_reads:
        first = non_affine_reads[0]
        summary_reason = "; ".join(
            dict.fromkeys(r.reason for r in non_affine_reads[:3])
        )
        primary_fact = as_decided(
            Fact(
                id=fid,
                kind="mpi-halo",
                statement=(
                    f"{owner}: declared halo {halos_t} along axis {axes_t} is "
                    f"assumed sufficient (non-affine subscript {first.read_index})"
                ),
                term=None,
                status=Status.ASSUMED,
                decided_by="",
                provenance={
                    CAUSE: Cause.NOT_AFFINE.value,
                    "reason": summary_reason,
                    "axes": axes_t,
                    "declared_halos": halos_t,
                    "required_halos": required_halos_t,
                    "carried_dependence": False,
                    "halo_sufficiency": "assumed",
                    "non_affine_reads": tuple(r.read_index for r in non_affine_reads),
                },
                where=where,
                owner=owner,
            )
        )
    else:
        primary_fact = as_decided(
            Fact(
                id=fid,
                kind="mpi-halo",
                statement=(
                    f"{owner}: declared halo {halos_t} along axis {axes_t} covers "
                    f"all kernel reads (required {required_halos_t}) with zero "
                    "carried dependences"
                ),
                term=None,
                status=Status.DECIDED,
                decided_by="isl",
                provenance={
                    "axes": axes_t,
                    "declared_halos": halos_t,
                    "required_halos": required_halos_t,
                    "carried_dependence": False,
                    "halo_sufficiency": "proved",
                },
                where=where,
                owner=owner,
            )
        )

    return MPIHaloCheckResult(
        owner=owner,
        axes=axes_t,
        declared_halos=halos_t,
        required_halos=required_halos_t,
        halo_violations=tuple(halo_violations),
        carried_dependences=tuple(carried_deps),
        non_affine_reads=tuple(non_affine_reads),
        primary_fact=primary_fact,
        facts=(primary_fact,),
        shift_violations=tuple(shift_violations),
    )


def enforce_mpi_halo_basis(
    result: MPIHaloCheckResult | None,
    *,
    schedule: Any = None,
    extra_waivers: Mapping[str, str] | None = None,
    strict_soundness: bool | None = None,
    error_cls: type[Exception] = ValueError,
) -> Any | None:
    """Enforce ``result``: raise on refuted; run S2 warning/strict/waive on open."""
    if result is None:
        return None
    if result.is_refuted:
        raise error_cls(result.refusal_message())
    if not result.is_undecided:
        return None

    from loopty.verify.decided import _basis, _say, held_waivers, strict

    merged_waivers: dict[str, str] = {}
    sched_waivers = getattr(schedule, "_waivers", None)
    if sched_waivers:
        merged_waivers.update(sched_waivers)
    if extra_waivers:
        merged_waivers.update(extra_waivers)

    # Also allow waiving by a matching mpi-domain-partition / mpi-nd-domain-partition
    # fact id returned by verify() for the same owner, in addition to halo_fact.id.
    all_active = {**held_waivers(), **merged_waivers}
    pf = result.primary_fact
    if pf.id not in all_active:
        for wid, wreason in all_active.items():
            if wid.startswith(
                (
                    f"mpi-domain-partition:{result.owner}:",
                    f"mpi-nd-domain-partition:{result.owner}:",
                )
            ):
                merged_waivers[pf.id] = wreason
                break

    basis = _basis(result.owner, result.facts, extra_waivers=merged_waivers)
    eff_strict = (
        strict_soundness
        if strict_soundness is not None
        else getattr(schedule, "_strict_soundness", None)
    )
    ctx = (
        strict(eff_strict) if eff_strict is not None else contextlib.nullcontext()
    )
    with ctx:
        return _say(basis)
