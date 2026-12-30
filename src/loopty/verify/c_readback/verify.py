# SPDX-License-Identifier: MIT
"""Top-level C99 readback verification entrypoints and Term correspondence."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from loopty.ir.lir import (
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    emit_c,
    lower_term_to_lir,
    optimize_lir,
)
from loopty.ir.term import Term

from .analysis import _analyze_parsed_kernel
from .checker import _LIRReadbackChecker
from .parser import parse_c99_kernel
from .types import (
    _ALL_CHECKED_PROPERTIES,
    CAlloc,
    CAtomic,
    CBinary,
    CCall,
    CCast,
    CExpr,
    CIf,
    CKernel,
    CLet,
    CLoad,
    CLoop,
    CReadbackMismatch,
    CReadbackParseError,
    CReadbackReport,
    CSelect,
    CStmt,
    CStore,
    CUnary,
)

# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def _resolve_lir_spec(spec: Any) -> tuple[str, LIRKernel]:
    """Resolve a ``LIRKernel``, ``Term``, or ``@kernel`` into ``(name, LIRKernel)``."""
    if isinstance(spec, LIRKernel):
        return spec.name, spec
    if isinstance(spec, Term):
        return spec.name, lower_term_to_lir(spec)
    term = getattr(spec, "term", None)
    if isinstance(term, Term):
        return term.name, lower_term_to_lir(term)
    raise TypeError(
        "verify_c_readback expects a LIRKernel, Term, or @kernel, "
        f"got {type(spec).__name__}"
    )


def _lir_uses_complex(kernel: LIRKernel) -> bool:
    """Return True if ``kernel`` uses ``complex64`` or ``complex128`` dtypes."""
    if kernel.return_type is not None and kernel.return_type.is_complex:
        return True
    if any(p.dtype.is_complex for p in kernel.params):
        return True

    def _expr_has_complex(expr: LIRExpr) -> bool:
        if expr.dtype.is_complex:
            return True
        if isinstance(expr, LIRUnary):
            return _expr_has_complex(expr.operand)
        if isinstance(expr, LIRBinary):
            return _expr_has_complex(expr.left) or _expr_has_complex(expr.right)
        if isinstance(expr, LIRSelect):
            return (
                _expr_has_complex(expr.cond)
                or _expr_has_complex(expr.then_val)
                or _expr_has_complex(expr.else_val)
            )
        if isinstance(expr, LIRCall):
            return any(_expr_has_complex(a) for a in expr.args)
        if isinstance(expr, LIRCast):
            return _expr_has_complex(expr.expr)
        return False

    def _stmts_have_complex(stmts: Sequence[LIRStmt]) -> bool:
        for st in stmts:
            if isinstance(st, LIRAlloc):
                if st.dtype.is_complex or (
                    st.init is not None and _expr_has_complex(st.init)
                ):
                    return True
            elif isinstance(st, LIRLet):
                if st.resolved_dtype.is_complex or _expr_has_complex(st.value):
                    return True
            elif isinstance(st, LIRStore):
                if _expr_has_complex(st.value):
                    return True
            elif isinstance(st, LIRFor):
                if _stmts_have_complex(st.body):
                    return True
            elif isinstance(st, LIRIf):
                if (
                    _expr_has_complex(st.cond)
                    or _stmts_have_complex(st.then_body)
                    or _stmts_have_complex(st.else_body)
                ):
                    return True
            else:
                nested_body = getattr(st, "body", None)
                if nested_body is not None and _stmts_have_complex(nested_body):
                    return True
        return False

    return _stmts_have_complex(kernel.body)


def _is_schedule_like(obj: Any) -> bool:
    return (
        hasattr(obj, "_term")
        and hasattr(obj, "_layout")
        and hasattr(obj, "_order")
        and hasattr(obj, "_domains")
    )


def _schedule_has_transforms(schedule: Any) -> bool:
    return bool(
        getattr(schedule, "_steps", ())
        or getattr(schedule, "_gone", ())
        or getattr(schedule, "_windows", ())
        or getattr(schedule, "_substituted", ())
    )


def _term_stmt_read_arrays(stmt: Any) -> set[str]:
    """Iteratively collect all array names read anywhere in ``stmt`` (DAG-safe)."""
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES

    found: set[str] = set()
    stack: list[Any] = [*stmt.assignee.indices, stmt.expr, stmt.guard]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, (str, bytes, int, float, bool)):
            continue
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        if isinstance(node, SUBSCRIPT_TYPES):
            agg = node.aggregate
            if isinstance(agg, VAR_TYPES):
                found.add(agg.name)
            idx_t = getattr(node, "index_tuple", None)
            if idx_t is not None:
                stack.extend(idx_t)
            else:
                stack.append(getattr(node, "index", None))
            continue
        if type(node).__name__ == "Reduction":
            stack.append(getattr(node, "body", None))
            stack.append(getattr(node, "clause", None))
            continue
        for attr in ("children", "arguments", "parameters"):
            kids = getattr(node, attr, None)
            if callable(kids):
                try:
                    kids = kids()
                except TypeError:
                    kids = None
            if isinstance(kids, (tuple, list)):
                stack.extend(kids)
        for attr in (
            "operand",
            "argument",
            "child",
            "numerator",
            "denominator",
            "base",
            "exponent",
            "left",
            "right",
            "condition",
            "then",
            "else_",
            "shiftee",
            "shift",
        ):
            sub = getattr(node, attr, None)
            if sub is not None:
                stack.append(sub)
    return found


def _check_parsed_against_original_term(
    term: Term,
    parsed: CKernel,
    *,
    c_names: Mapping[str, str] | None = None,
) -> list[str]:
    """Verify parsed C99 preserves the original ``Term``'s I/O & producer invariants.

    Catches ``Schedule -> LIR`` lowering bugs (such as dropped producers leaving
    uninitialized local buffers, or missing reads of input parameters) that a
    pure ``C == LIR`` check would otherwise rubber-stamp.
    """
    from loopty.ir.term import ArrType

    mismatches: list[str] = []

    # 1. Detect uninitialized local array buffers read without ever being written.
    uninit_locals: set[str] = set()
    read_bufs: set[str] = set()
    written_bufs: set[str] = set()

    def _walk_expr(expr: CExpr) -> None:
        if isinstance(expr, CLoad):
            read_bufs.add(expr.buffer)
            _walk_expr(expr.index)
        elif isinstance(expr, CUnary):
            _walk_expr(expr.operand)
        elif isinstance(expr, CBinary):
            _walk_expr(expr.left)
            _walk_expr(expr.right)
        elif isinstance(expr, CSelect):
            _walk_expr(expr.cond)
            _walk_expr(expr.then_expr)
            _walk_expr(expr.else_expr)
        elif isinstance(expr, CCast):
            _walk_expr(expr.expr)
        elif isinstance(expr, CCall):
            for a in expr.args:
                _walk_expr(a)

    def _walk_stmts(stmts: Sequence[CStmt]) -> None:
        for st in stmts:
            if isinstance(st, CAlloc):
                if st.size is not None and st.init is None:
                    uninit_locals.add(st.name)
                if st.size is not None:
                    _walk_expr(st.size)
                if st.init is not None:
                    _walk_expr(st.init)
            elif isinstance(st, CLet):
                _walk_expr(st.value)
            elif isinstance(st, CStore):
                if st.index is not None:
                    written_bufs.add(st.buffer)
                    _walk_expr(st.index)
                    if st.op is not None:
                        read_bufs.add(st.buffer)
                _walk_expr(st.value)
            elif isinstance(st, CAtomic):
                written_bufs.add(st.buffer)
                read_bufs.add(st.buffer)
                _walk_expr(st.index)
                _walk_expr(st.value)
            elif isinstance(st, CLoop):
                _walk_expr(st.start)
                _walk_expr(st.stop)
                _walk_expr(st.step)
                _walk_stmts(st.body)
            elif isinstance(st, CIf):
                _walk_expr(st.cond)
                _walk_stmts(st.then_body)
                _walk_stmts(st.else_body)

    _walk_stmts(parsed.body)

    for loc_name in sorted((uninit_locals & read_bufs) - written_bufs):
        mismatches.append(
            f"[term_invariant] local buffer {loc_name!r} is read without ever "
            "being written (dropped producer / uninitialized memory)"
        )

    # 2. Verify input/output parameter read/write sets against original Term.
    param_arrays = {
        name for name, typ in term.params if isinstance(typ, ArrType)
    }
    term_written = {stmt.assignee.array for stmt in term.stmts}
    term_written_params = term_written & param_arrays
    term_ro_params = param_arrays - term_written_params

    cmap = c_names or {}
    for out_arr in sorted(term_written_params):
        if cmap.get(out_arr, out_arr) not in written_bufs:
            mismatches.append(
                f"[term_invariant] output parameter {out_arr!r} written by original "
                f"Term {term.name!r} is never written in emitted C"
            )
    for ro_arr in sorted(term_ro_params):
        if cmap.get(ro_arr, ro_arr) in written_bufs:
            mismatches.append(
                f"[term_invariant] read-only parameter {ro_arr!r} of original Term "
                f"{term.name!r} is written in emitted C"
            )

    # Transitive backward slice from output parameters to input parameters.
    writers_of: dict[str, list[Any]] = {}
    for stmt in term.stmts:
        writers_of.setdefault(stmt.assignee.array, []).append(stmt)
    needed_arrays: set[str] = set(term_written_params)
    worklist = list(term_written_params)
    required_input_params: set[str] = set()
    while worklist:
        arr = worklist.pop()
        for stmt in writers_of.get(arr, ()):
            for r_arr in _term_stmt_read_arrays(stmt):
                if r_arr in param_arrays and r_arr not in term_written_params:
                    required_input_params.add(r_arr)
                if r_arr not in needed_arrays:
                    needed_arrays.add(r_arr)
                    worklist.append(r_arr)

    for inp_arr in sorted(required_input_params):
        if cmap.get(inp_arr, inp_arr) not in read_bufs:
            mismatches.append(
                f"[term_invariant] input parameter {inp_arr!r} required by original "
                f"Term {term.name!r} is never read in emitted C (dropped computation)"
            )
    return mismatches


def _untagged_schedule_for_readback(schedule: Any) -> Any | None:
    """Return a copy of ``schedule`` without parallel/SIMD/unroll tags, if any."""
    untag = getattr(schedule, "_untagged_for_readback", None)
    return untag() if callable(untag) else None


def _rename_c_entrypoint_for_readback(
    c_source: str, actual_name: str, expected_name: str
) -> str:
    """Align an AOT-renamed C entrypoint header back to the original Term name."""
    if actual_name == expected_name:
        return c_source
    pattern = re.compile(rf"(\bvoid\s+){re.escape(actual_name)}(\s*\()")
    return pattern.sub(rf"\g<1>{expected_name}\g<2>", c_source, count=1)


def _verify_c_against_origin(
    c_source: str,
    parsed: CKernel,
    *,
    lir_kernel: LIRKernel,
    eff_schedule: Any | None,
    eff_term: Term | None,
    c_names: Mapping[str, str] | None = None,
) -> tuple[str, list[str], str]:
    """Cross-check emitted C against the original ``Schedule`` / ``Term``.

    Returns ``(status, mismatches, not_read_reason)`` where ``status`` is one of
    ``"accepted"``, ``"refused"``, or ``"not read back"``.
    """
    rb_not_read_reason = ""
    if eff_schedule is not None:
        try:
            from loopty.verify.read_back import read_back as _term_read_back

            # Pragma-free LIR C emits loops directly (not statically unrolled
            # or OpenMP-tagged), so compare against the untagged schedule when
            # execution tags (parallel/simd/unroll) are present.
            rb_sched = _untagged_schedule_for_readback(eff_schedule) or eff_schedule
            rb = _term_read_back(
                rb_sched,
                code=c_source,
                strict_param_order=False,
                allow_lir_syntax=True,
                expected_name=lir_kernel.name,
                c_names={} if c_names is None else c_names,
            )
            if rb.verdict == "accepted":
                return "accepted", [], ""
            if rb.verdict == "refused":
                return "refused", [f"[schedule_readback] {rb.reason}"], ""
            rb_not_read_reason = str(rb.reason)
        except ImportError:
            rb_not_read_reason = "loopy unavailable for Schedule read_back"
        except Exception as exc:
            rb_not_read_reason = str(exc)

    # Zero-loopy independent Term -> LIR reference check for untransformed Terms
    # (bypasses compose.lower_loopy_to_lir completely).
    if eff_term is not None and (
        eff_schedule is None or not _schedule_has_transforms(eff_schedule)
    ):
        try:
            ref_lir = optimize_lir(lower_term_to_lir(eff_term))
            if ref_lir.name != lir_kernel.name:
                ref_lir = replace(ref_lir, name=lir_kernel.name)
            ref_checker = _LIRReadbackChecker(ref_lir, parsed)
            ref_checker.run()
            if ref_checker.mismatches:
                return (
                    "refused",
                    [f"[term_readback] {m}" for m in ref_checker.mismatches],
                    "",
                )
            return "accepted", [], ""
        except Exception as exc:
            if not rb_not_read_reason:
                rb_not_read_reason = f"cannot independently verify against Term: {exc}"

    return (
        "not read back",
        [],
        rb_not_read_reason
        or "cannot verify emitted C99 against original Schedule/Term",
    )


def verify_c_readback(
    spec: LIRKernel | Term | Any,
    code: str | None = None,
    *,
    original_term: Term | None = None,
    schedule: Any | None = None,
) -> CReadbackReport:
    """Read generated C99 back and verify it against ``spec``.

    When ``spec`` is a :class:`~loopty.Schedule` (or ``schedule`` /
    ``original_term`` is supplied), verifies the emitted C against the
    **original** ``@kernel`` ``Term`` / ``Schedule`` specification (using
    Loopty's Term/Schedule-level :func:`~loopty.verify.read_back.read_back`
    and Term I/O invariants), never merely rubber-stamping a buggy
    ``Schedule -> LIR`` lowering.

    Args:
        spec: Reference :class:`~loopty.ir.lir.LIRKernel`,
            :class:`~loopty.ir.term.Term`, ``Schedule``, or ``@kernel`` object.
        code: Optional C99 source text to verify instead of emitting fresh C99
            via :func:`~loopty.ir.lir.emit_c`.
        original_term: Optional original ``@kernel`` :class:`Term` specification
            to cross-check alongside ``spec`` (e.g. when ``spec`` is a lowered
            :class:`LIRKernel`).
        schedule: Optional originating :class:`~loopty.Schedule` specification.

    Returns:
        :class:`CReadbackReport` with ``verdict`` in ``{"accepted", "refused",
        "not read back"}`` and explicit ``evidence_label`` in
        ``{"readback-checked", "refused", "not read back"}``.
    """
    fallback_name = str(
        getattr(spec, "name", None)
        or getattr(getattr(spec, "_term", None), "name", None)
        or getattr(spec, "__name__", "kernel")
    )

    eff_schedule = schedule if schedule is not None else (
        spec if _is_schedule_like(spec) else None
    )
    eff_term = original_term
    if eff_term is None and eff_schedule is not None:
        maybe_term = getattr(eff_schedule, "_term", None)
        if isinstance(maybe_term, Term):
            eff_term = maybe_term

    # When verifying a Schedule directly, prefer Term/Schedule-level read_back
    # against the original @kernel specification so any lowering bug is caught.
    if _is_schedule_like(spec):
        if code is not None or _schedule_has_transforms(spec):
            try:
                from loopty.verify.read_back import read_back as _term_read_back

                rb = _term_read_back(spec, code=code)
                rep = report_from_legacy_read_back(rb)
                if rep.verdict in ("accepted", "refused"):
                    return rep
                if _schedule_has_transforms(spec):
                    # Try parsing as LIR C99 to at least catch Term I/O bugs.
                    if code is not None and eff_term is not None:
                        try:
                            parsed_c = parse_c99_kernel(code)
                        except CReadbackMismatch as exc:
                            return CReadbackReport(
                                name=fallback_name,
                                verdict="refused",
                                evidence_label="refused",
                                backend="lir-c99",
                                reason=str(exc),
                                mismatches=(str(exc),),
                            )
                        except CReadbackParseError:
                            return rep
                        term_errs = _check_parsed_against_original_term(
                            eff_term, parsed_c
                        )
                        if term_errs:
                            return CReadbackReport(
                                name=eff_term.name,
                                verdict="refused",
                                evidence_label="refused",
                                backend="lir-c99",
                                reason=term_errs[0],
                                mismatches=tuple(term_errs),
                                parsed=parsed_c,
                            )
                    return rep
            except Exception:
                if _schedule_has_transforms(spec):
                    return CReadbackReport(
                        name=fallback_name,
                        verdict="not read back",
                        evidence_label="not read back",
                        backend="loopy-c99",
                        reason=(
                            "transformed Schedule requires Term/Schedule-level "
                            "read_back verification"
                        ),
                        not_read_construct="transformed_schedule",
                    )
        # Untransformed Schedule: verify directly against its original Term.
        if eff_term is not None:
            spec = eff_term

    try:
        name, lir_kernel = _resolve_lir_spec(spec)
    except Exception as exc:
        return CReadbackReport(
            name=fallback_name,
            verdict="not read back",
            evidence_label="not read back",
            backend="lir-c99",
            reason=f"cannot lower to plain LIR C99: {exc}",
            not_read_construct=type(exc).__name__,
        )

    if _lir_uses_complex(lir_kernel):
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend="lir-c99",
            reason=(
                "split-register complex64/complex128 lowering is outside "
                "the plain scalar C99 readback subset"
            ),
            not_read_construct="complex_split_register",
        )

    c_source = emit_c(lir_kernel) if code is None else code
    try:
        parsed = parse_c99_kernel(c_source)
    except CReadbackParseError as exc:
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend="lir-c99",
            reason=str(exc),
            not_read_construct=exc.construct,
        )
    except CReadbackMismatch as exc:
        return CReadbackReport(
            name=name,
            verdict="refused",
            evidence_label="refused",
            backend="lir-c99",
            reason=str(exc),
            mismatches=(str(exc),),
        )

    from loopty.ir.lir._c_ident import build_lir_c_ident_map

    c_names = build_lir_c_ident_map(lir_kernel)
    checker = _LIRReadbackChecker(lir_kernel, parsed)
    checker.run()
    mismatches = list(checker.mismatches)
    if eff_term is not None:
        mismatches.extend(
            _check_parsed_against_original_term(eff_term, parsed, c_names=c_names)
        )
    reads, writes, loop_vars, red_ops, stmt_count = _analyze_parsed_kernel(parsed)

    # When verifying a Schedule-lowered LIRKernel (e.g. backend="lir" or AOT),
    # cross-check emitted C against the original Schedule/Term specification so
    # any Schedule -> LIR lowering bug (empty loop, wrong bound/constant/index)
    # cannot slip past C == buggy_LIR.
    origin_not_read_reason = ""
    if not mismatches and (
        eff_schedule is not None
        or (eff_term is not None and isinstance(spec, LIRKernel))
    ):
        origin_status, origin_mismatches, origin_not_read_reason = (
            _verify_c_against_origin(
                c_source,
                parsed,
                lir_kernel=lir_kernel,
                eff_schedule=eff_schedule,
                eff_term=eff_term,
                c_names=c_names,
            )
        )
        if origin_status == "refused":
            mismatches.extend(origin_mismatches)
        elif origin_status == "not read back":
            return CReadbackReport(
                name=name,
                verdict="not read back",
                evidence_label="not read back",
                backend="lir-c99",
                reason=origin_not_read_reason,
                not_read_construct="origin_schedule_readback",
                read_buffers=reads,
                written_buffers=writes,
                loop_vars=loop_vars,
                reduction_ops=red_ops,
                statement_count=stmt_count,
                parsed=parsed,
            )

    if mismatches:
        return CReadbackReport(
            name=name,
            verdict="refused",
            evidence_label="refused",
            backend="lir-c99",
            reason=mismatches[0],
            mismatches=tuple(mismatches),
            read_buffers=reads,
            written_buffers=writes,
            loop_vars=loop_vars,
            reduction_ops=red_ops,
            statement_count=stmt_count,
            checked_properties=_ALL_CHECKED_PROPERTIES,
            parsed=parsed,
        )

    return CReadbackReport(
        name=name,
        verdict="accepted",
        evidence_label="readback-checked",
        backend="lir-c99",
        read_buffers=reads,
        written_buffers=writes,
        loop_vars=loop_vars,
        reduction_ops=red_ops,
        statement_count=stmt_count,
        checked_properties=_ALL_CHECKED_PROPERTIES,
        parsed=parsed,
    )


def report_from_legacy_read_back(rb: Any) -> CReadbackReport:
    """Wrap a ``loopty.verify.read_back.ReadBack`` into ``CReadbackReport``."""
    verdict = str(rb.verdict)
    evidence_label = (
        "readback-checked"
        if verdict == "accepted"
        else ("refused" if verdict == "refused" else "not read back")
    )
    mismatches = (str(rb.reason),) if verdict == "refused" and rb.reason else ()
    not_read_construct = str(rb.reason) if verdict == "not read back" else ""
    checked = _ALL_CHECKED_PROPERTIES if verdict in ("accepted", "refused") else ()
    return CReadbackReport(
        name=str(rb.name),
        verdict=verdict,
        evidence_label=evidence_label,
        backend="loopy-c99",
        reason=str(rb.reason),
        mismatches=mismatches,
        not_read_construct=not_read_construct,
        statement_count=int(getattr(rb, "statements", 0)),
        checked_properties=checked,
        needs=tuple(getattr(rb, "needs", ())),
    )
