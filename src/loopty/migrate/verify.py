"""Zero-trust verification oracle for :mod:`loopty.migrate`.

Verifies a migrated Loopty ``@kernel`` / ``Schedule`` (or :class:`MigrationDraft`)
against a legacy Loopy ``TranslationUnit``, raw OpenCL C string, raw CUDA C
string, or Python reference callable through four independent gates:

1. **Formal Obligation Check**: runs Loopty/Lanky's ISL oracle over the kernel
   and schedule obligations and requires zero ``REFUTED`` facts.
2. **Symbolic Equivalence Check** (for Loopy legacy inputs): lowers the
   candidate kernel to Loopy, aligns ISL iteration domains and output write
   expressions symbolically over arbitrary sizes, and proves exact equivalence
   (or flags definite mismatches).
3. **Exhaustive Differential Verification**: runs legacy vs Loopty side-by-side
   across empty, singleton, odd/non-multiple, and aligned shapes, reporting
   ``max_abs_err``, ``max_rel_err``, ``max_ulp_err``, and an exact
   ``failure_witness`` on mismatch.
4. **Static Performance Gate**: runs :func:`loopty.cost_model.analyze_schedule`
   for GPU schedules and records LOC delta and optional runtime speedup.

All ``loopy``, ``islpy``, ``pymbolic``, and ``pyopencl`` imports are kept lazy
inside functions.
"""

from __future__ import annotations

import inspect
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from loopty.migrate.c_lifter import (
    _extract_bounds_from_cond,
    _extract_grid_var,
    _split_top_level_statements,
    _unwrap_if_guard,
    parse_c_kernel,
)
from loopty.migrate.types import (
    EquivalenceStatus,
    MigrationCertificate,
    MigrationDraft,
)

__all__ = ["verify_migration"]


# {{{ LOC counting and ULP distance helpers


def _count_loc(text: str, *, comment_prefix: str = "#") -> int:
    count = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(comment_prefix):
            continue
        count += 1
    return count


def _ulp_distance_real(a: np.ndarray, b: np.ndarray) -> int:
    """Exact IEEE-754 ULP distance between two real float32/float64 arrays."""
    if a.size == 0:
        return 0
    dt = np.result_type(a.dtype, b.dtype)
    if dt == np.dtype(np.float64):
        ia = a.astype(np.float64, copy=False).view(np.int64)
        ib = b.astype(np.float64, copy=False).view(np.int64)
        sign_mask = np.int64(-1) << np.int64(63)
        oa = np.where(ia < 0, sign_mask - ia, ia)
        ob = np.where(ib < 0, sign_mask - ib, ib)
        # Use uint64 unsigned difference to avoid signed overflow
        diff = np.abs(oa.astype(np.int64) - ob.astype(np.int64))
        return int(np.max(diff))
    if dt == np.dtype(np.float32):
        ia = a.astype(np.float32, copy=False).view(np.int32).astype(np.int64)
        ib = b.astype(np.float32, copy=False).view(np.int32).astype(np.int64)
        sign_val = 1 << 31
        oa = np.where(ia < 0, sign_val - ia, ia)
        ob = np.where(ib < 0, sign_val - ib, ib)
        return int(np.max(np.abs(oa - ob)))
    if dt == np.dtype(np.float16):
        ia = a.astype(np.float16, copy=False).view(np.int16).astype(np.int64)
        ib = b.astype(np.float16, copy=False).view(np.int16).astype(np.int64)
        sign_val = 1 << 15
        oa = np.where(ia < 0, sign_val - ia, ia)
        ob = np.where(ib < 0, sign_val - ib, ib)
        return int(np.max(np.abs(oa - ob)))
    return 0


def _ulp_distance(got: np.ndarray, want: np.ndarray) -> int:
    if got.size == 0:
        return 0
    dt = np.result_type(got.dtype, want.dtype)
    if dt.kind == "f":
        if not (np.all(np.isfinite(got)) and np.all(np.isfinite(want))):
            return (1 << 53) if dt == np.dtype(np.float64) else (1 << 24)
        return _ulp_distance_real(got, want)
    if dt.kind == "c":
        if not (np.all(np.isfinite(got)) and np.all(np.isfinite(want))):
            return 1 << 53
        return max(
            _ulp_distance_real(got.real, want.real),
            _ulp_distance_real(got.imag, want.imag),
        )
    if dt.kind in ("i", "u", "b"):
        diff = np.abs(got.astype(np.int64) - want.astype(np.int64))
        return int(np.max(diff))
    return 0


def _default_tolerances(dtype: np.dtype) -> tuple[float, float]:
    if dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        return 1e-11, 1e-12
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return 1e-5, 1e-5
    if dtype == np.dtype(np.float16):
        return 1e-2, 1e-2
    return 0.0, 0.0


# }}}


# {{{ Gate 1: Formal Obligation Check


def _check_formal_obligations(kern: Any, sched: Any) -> dict[str, int]:
    """Run Loopty/Lanky obligations on ``kern`` and ``sched`` and summarize counts."""
    from lanky.ledger import Status

    from loopty.oracle import settle
    from loopty.typing import facts_for

    summary = {
        "decided": 0,
        "tested": 0,
        "assumed": 0,
        "refuted": 0,
        "open": 0,
    }

    all_facts: list[Any] = []
    for fact in facts_for(kern.term):
        all_facts.append(settle(fact))

    if sched is not None:
        for fact in sched.facts():
            all_facts.append(settle(fact))
        if getattr(sched, "buildable", True) is False:
            # Ensure an unbuildable schedule always shows a refuted obligation
            has_refuted = any(f.status is Status.REFUTED for f in all_facts)
            if not has_refuted:
                summary["refuted"] += 1

    for fact in all_facts:
        st = getattr(fact, "status", None)
        if st is Status.DECIDED:
            summary["decided"] += 1
        elif st is Status.TESTED:
            summary["tested"] += 1
        elif st is Status.ASSUMED:
            summary["assumed"] += 1
        elif st is Status.REFUTED:
            summary["refuted"] += 1
        else:
            val = getattr(st, "value", str(st)).lower()
            if val in summary:
                summary[val] += 1
            else:
                summary["open"] += 1
    return summary


# }}}


# {{{ Gate 2: Symbolic Equivalence Checker (Loopy vs lowered Loopty)


def _rename_vars(expr: Any, mapping: Mapping[str, str]) -> Any:
    """Rename ``Variable`` and ``lp.Reduction`` inames according to ``mapping``."""
    if not mapping:
        return expr

    import loopy as lp
    import pymbolic.primitives as prim
    from pymbolic.mapper import IdentityMapper

    class _Renamer(IdentityMapper):
        def map_variable(self, node: prim.Variable) -> Any:
            if node.name in mapping:
                return prim.Variable(mapping[node.name])
            return node

        def map_reduction(self, node: lp.Reduction) -> Any:
            new_inames = tuple(mapping.get(n, n) for n in node.inames)
            return lp.Reduction(
                node.operation,
                new_inames,
                self.rec(node.expr),
                allow_simultaneous=node.allow_simultaneous,
            )

    return _Renamer()(expr)


def _inline_scalar_temps(
    insns: Sequence[Any], scalar_temp_names: set[str]
) -> list[Any]:
    """Inline single-assignment scalar temporaries into subsequent instructions."""
    import loopy as lp
    import pymbolic.primitives as prim
    from pymbolic.mapper import IdentityMapper

    # Count writes per scalar temp; only inline temps written exactly once
    write_counts: dict[str, int] = {}
    for ins in insns:
        if isinstance(ins, lp.Assignment) and isinstance(ins.assignee, prim.Variable):
            name = ins.assignee.name
            if name in scalar_temp_names:
                write_counts[name] = write_counts.get(name, 0) + 1

    inlineable = {n for n, c in write_counts.items() if c == 1}
    subs: dict[str, Any] = {}

    class _Subst(IdentityMapper):
        def map_variable(self, node: prim.Variable) -> Any:
            if node.name in subs:
                return subs[node.name]
            return node

        def map_reduction(self, node: lp.Reduction) -> Any:
            return lp.Reduction(
                node.operation,
                node.inames,
                self.rec(node.expr),
                allow_simultaneous=node.allow_simultaneous,
            )

    out: list[Any] = []
    for ins in insns:
        if not isinstance(ins, lp.Assignment):
            continue
        new_expr = _Subst()(ins.expression) if subs else ins.expression
        if isinstance(ins.assignee, prim.Variable) and ins.assignee.name in inlineable:
            subs[ins.assignee.name] = new_expr
            continue
        out.append(ins.copy(expression=new_expr))
    return out


def _canonicalize_expr(expr: Any) -> Any:
    """Algebraically canonicalize a pymbolic/Loopy expression for equality."""
    import loopy as lp
    import pymbolic.primitives as prim

    if isinstance(expr, bool):
        return expr
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, float | np.floating):
        val = float(expr)
        if val.is_integer() and abs(val) < (1 << 53):
            return int(val)
        return val
    if isinstance(expr, prim.Variable):
        return ("var", expr.name)
    if isinstance(expr, prim.Subscript):
        agg = _canonicalize_expr(expr.aggregate)
        idx = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return ("sub", agg, tuple(_canonicalize_expr(i) for i in idx))
    if isinstance(expr, prim.Sum):
        flat: list[Any] = []
        const_acc = 0.0
        has_float = False
        for ch in expr.children:
            c = _canonicalize_expr(ch)
            if isinstance(c, int):
                const_acc += c
            elif isinstance(c, float):
                const_acc += c
                has_float = True
            elif isinstance(c, tuple) and c and c[0] == "sum":
                flat.extend(c[1])
            else:
                flat.append(c)
        if const_acc != 0.0:
            if not has_float and const_acc.is_integer():
                flat.append(int(const_acc))
            else:
                flat.append(const_acc)
        if not flat:
            return 0
        if len(flat) == 1:
            return flat[0]
        flat.sort(key=repr)
        return ("sum", tuple(flat))
    if isinstance(expr, prim.Product):
        flat = []
        const_acc = 1.0
        has_float = False
        for ch in expr.children:
            c = _canonicalize_expr(ch)
            if isinstance(c, int):
                const_acc *= c
            elif isinstance(c, float):
                const_acc *= c
                has_float = True
            elif isinstance(c, tuple) and c and c[0] == "prod":
                flat.extend(c[1])
            else:
                flat.append(c)
        if const_acc == 0.0:
            return 0
        if const_acc != 1.0:
            if not has_float and const_acc.is_integer():
                flat.append(int(const_acc))
            else:
                flat.append(const_acc)
        if not flat:
            return 1
        if len(flat) == 1:
            return flat[0]
        flat.sort(key=repr)
        return ("prod", tuple(flat))
    if isinstance(expr, prim.Quotient):
        return (
            "div",
            _canonicalize_expr(expr.numerator),
            _canonicalize_expr(expr.denominator),
        )
    if isinstance(expr, prim.FloorDiv):
        return (
            "fdiv",
            _canonicalize_expr(expr.numerator),
            _canonicalize_expr(expr.denominator),
        )
    if isinstance(expr, prim.Remainder):
        return (
            "mod",
            _canonicalize_expr(expr.numerator),
            _canonicalize_expr(expr.denominator),
        )
    if isinstance(expr, prim.Power):
        return ("pow", _canonicalize_expr(expr.base), _canonicalize_expr(expr.exponent))
    if isinstance(expr, prim.Comparison):
        return (
            "cmp",
            expr.operator,
            _canonicalize_expr(expr.left),
            _canonicalize_expr(expr.right),
        )
    if isinstance(expr, prim.If):
        return (
            "if",
            _canonicalize_expr(expr.condition),
            _canonicalize_expr(expr.then),
            _canonicalize_expr(expr.else_),
        )
    if isinstance(expr, prim.Call):
        fn_obj = expr.function
        while hasattr(fn_obj, "function"):
            fn_obj = fn_obj.function
        fn = fn_obj.name if hasattr(fn_obj, "name") else str(fn_obj)
        return ("call", fn, tuple(_canonicalize_expr(p) for p in expr.parameters))
    if isinstance(expr, lp.Reduction):
        # Canonicalize reduction operation (including Loopty subclasses like _FiniteMax)
        import loopy.library.reduction as lp_red

        op = expr.operation
        if isinstance(op, lp_red.SumReductionOperation):
            op_tag = "sum"
        elif isinstance(op, lp_red.MaxReductionOperation):
            op_tag = "max"
        elif isinstance(op, lp_red.MinReductionOperation):
            op_tag = "min"
        elif isinstance(op, lp_red.ProductReductionOperation):
            op_tag = "prod"
        else:
            op_tag = type(op).__name__
        ren = {name: f"_r{i}" for i, name in enumerate(expr.inames)}
        body = _rename_vars(expr.expr, ren)
        return (
            "red",
            op_tag,
            len(expr.inames),
            _canonicalize_expr(body),
        )
    return ("raw", repr(expr))


def _isl_domain_for_inames(
    domains: Sequence[Any],
    ordered_inames: Sequence[str],
    all_params: Sequence[str],
    rename_map: Mapping[str, str] | None = None,
) -> Any:
    """Build a canonical ISL set over ``ordered_inames`` (with ``all_params`` >= 0)."""
    import islpy as isl

    ren = rename_map or {}
    # Project each domain onto the subset of inames it owns, then intersect
    target_names = [ren.get(n, n) for n in ordered_inames]
    param_list = sorted(set(all_params))
    p_prefix = f"[{', '.join(param_list)}] -> " if param_list else ""
    t_dims = ", ".join(target_names)
    nonneg = " and ".join(f"{p} >= 0" for p in param_list)
    cond_part = f" : {nonneg}" if nonneg else ""
    acc = isl.Set.read_from_str(
        isl.DEFAULT_CONTEXT, f"{p_prefix}{{ [{t_dims}]{cond_part} }}"
    )

    for dom in domains:
        dset = dom
        if isinstance(dset, isl.BasicSet):
            dset = isl.Set.from_basic_set(dset)
        # Rename dims according to ren
        n_set = dset.dim(isl.dim_type.set)
        keep_indices: list[int] = []
        for idx in range(n_set):
            dname = dset.get_dim_name(isl.dim_type.set, idx)
            mapped = ren.get(dname, dname)
            if mapped in target_names:
                dset = dset.set_dim_name(isl.dim_type.set, idx, mapped)
                keep_indices.append(idx)
        if not keep_indices:
            continue
        # Project out unneeded set dims
        for idx in range(n_set - 1, -1, -1):
            if idx not in keep_indices:
                dset = dset.project_out(isl.dim_type.set, idx, 1)
        # Align parameters and reorder set dims to match target_names
        # Build via text parsing with aligned space for clean dimension ordering
        aligned = isl.Set.read_from_str(isl.DEFAULT_CONTEXT, str(dset))
        cur_set_names = [
            aligned.get_dim_name(isl.dim_type.set, i)
            for i in range(aligned.dim(isl.dim_type.set))
        ]
        # Add missing target dims as unconstrained
        for tname in target_names:
            if tname not in cur_set_names:
                pos = aligned.dim(isl.dim_type.set)
                aligned = aligned.add_dims(isl.dim_type.set, 1)
                aligned = aligned.set_dim_name(isl.dim_type.set, pos, tname)
                cur_set_names.append(tname)
        # Reorder set dims to match target_names via a mapping
        if cur_set_names != target_names:
            src_s = ", ".join(cur_set_names)
            dst_s = ", ".join(target_names)
            p_cur = [
                aligned.get_dim_name(isl.dim_type.param, i)
                for i in range(aligned.dim(isl.dim_type.param))
            ]
            p_prefix = f"[{', '.join(p_cur)}] -> " if p_cur else ""
            perm = isl.Map.read_from_str(
                isl.DEFAULT_CONTEXT, f"{p_prefix}{{ [{src_s}] -> [{dst_s}] }}"
            )
            aligned = aligned.apply(perm)
            for idx, tname in enumerate(target_names):
                aligned = aligned.set_dim_name(isl.dim_type.set, idx, tname)
        # Align params with acc
        acc_aligned, piece_aligned = isl.align_two(acc, aligned)
        acc = acc_aligned.intersect(piece_aligned)
    return acc.coalesce()


def _check_symbolic_equivalence_loopy(
    legacy_tunit: Any,
    kern: Any,
    *,
    kernel_name: str | None = None,
) -> tuple[EquivalenceStatus, str]:
    """Prove or refute symbolic equivalence between Loopy and candidate Loopty."""
    import islpy as isl
    import loopy as lp
    import pymbolic.primitives as prim

    from loopty.lower import lower
    from loopty.migrate.loopy_lifter import (
        _detect_splits,
        _extract_iname_bounds_from_isl,
        _toposort_instructions,
        _unsplit_expr,
    )
    from loopty.named import domains_of

    if isinstance(legacy_tunit, lp.TranslationUnit):
        leg_knl = (
            legacy_tunit[kernel_name]
            if kernel_name
            else legacy_tunit.default_entrypoint
        )
    else:
        leg_knl = legacy_tunit

    cand_tu = lower(kern.term, target="c")
    cand_knl = cand_tu.default_entrypoint

    # 1. Compare array argument names, ranks, and dtypes
    leg_arrays = {a.name: a for a in leg_knl.args if isinstance(a, lp.ArrayArg)}
    cand_arrays = {a.name: a for a in cand_knl.args if isinstance(a, lp.ArrayArg)}
    if set(leg_arrays) != set(cand_arrays):
        return (
            "failed",
            f"Array argument mismatch: legacy={sorted(leg_arrays)} vs "
            f"candidate={sorted(cand_arrays)}",
        )
    for name in sorted(leg_arrays):
        la, ca = leg_arrays[name], cand_arrays[name]
        l_shape = getattr(la, "shape", None)
        c_shape = getattr(ca, "shape", None)
        if (
            isinstance(l_shape, tuple)
            and isinstance(c_shape, tuple)
            and len(l_shape) != len(c_shape)
        ):
            return (
                "failed",
                f"Rank mismatch on array {name!r}: legacy={len(l_shape)}D vs "
                f"candidate={len(c_shape)}D",
            )
        l_dt = getattr(la.dtype, "numpy_dtype", None)
        c_dt = getattr(ca.dtype, "numpy_dtype", None)
        if l_dt is not None and c_dt is not None and np.dtype(l_dt) != np.dtype(c_dt):
            return (
                "failed",
                f"Dtype mismatch on array {name!r}: legacy={l_dt} vs candidate={c_dt}",
            )

    # 2. Un-split legacy domains & expressions if legacy was scheduled/split
    leg_raw_doms = list(domains_of(leg_knl))
    leg_raw_bounds = _extract_iname_bounds_from_isl(leg_raw_doms, list(leg_knl.inames))
    leg_splits, leg_doms = _detect_splits(leg_knl, leg_raw_doms, leg_raw_bounds)
    cand_doms = list(domains_of(cand_knl))

    split_outer = {sp.outer: sp.base for sp in leg_splits}
    split_inner = {sp.inner: sp.base for sp in leg_splits}

    def _map_leg_inames(inames: Any) -> frozenset[str]:
        out: set[str] = set()
        for n in inames:
            out.add(split_outer.get(n, split_inner.get(n, n)))
        return frozenset(out)

    # 3. Inline scalar temporaries and collect output array writes
    leg_scalar_temps = {
        n
        for n, tv in leg_knl.temporary_variables.items()
        if not getattr(tv, "shape", None)
    }
    cand_scalar_temps = {
        n
        for n, tv in cand_knl.temporary_variables.items()
        if not getattr(tv, "shape", None)
    }

    leg_insns_raw = [
        ins.copy(
            assignee=_unsplit_expr(ins.assignee, leg_splits),
            expression=_unsplit_expr(ins.expression, leg_splits),
            within_inames=_map_leg_inames(ins.within_inames),
        )
        for ins in _toposort_instructions(leg_knl.instructions)
        if isinstance(ins, lp.Assignment)
    ]
    leg_insns = _inline_scalar_temps(leg_insns_raw, leg_scalar_temps)
    cand_insns = _inline_scalar_temps(
        [
            ins
            for ins in _toposort_instructions(cand_knl.instructions)
            if isinstance(ins, lp.Assignment)
        ],
        cand_scalar_temps,
    )

    def _array_writes(insns: list[Any], arr_names: set[str]) -> dict[str, list[Any]]:
        writes: dict[str, list[Any]] = {}
        for ins in insns:
            if isinstance(ins.assignee, prim.Subscript) and isinstance(
                ins.assignee.aggregate, prim.Variable
            ):
                aname = ins.assignee.aggregate.name
                if aname in arr_names:
                    writes.setdefault(aname, []).append(ins)
        return writes

    leg_writes = _array_writes(leg_insns, set(leg_arrays))
    cand_writes = _array_writes(cand_insns, set(cand_arrays))

    if set(leg_writes) != set(cand_writes):
        return (
            "failed",
            f"Written output arrays differ: legacy={sorted(leg_writes)} vs "
            f"candidate={sorted(cand_writes)}",
        )

    # Collect all domain parameter names
    all_params: set[str] = set()
    for d in (*leg_doms, *cand_doms):
        dset = isl.Set.from_basic_set(d) if isinstance(d, isl.BasicSet) else d
        for p_idx in range(dset.dim(isl.dim_type.param)):
            pname = dset.get_dim_name(isl.dim_type.param, p_idx)
            if pname:
                all_params.add(pname)

    # 4. Verify ISL domain equality + canonical expression equality per written array
    proved_outputs: list[str] = []
    for arr_name in sorted(leg_writes):
        lw_list = leg_writes[arr_name]
        cw_list = cand_writes[arr_name]
        if len(lw_list) != 1 or len(cw_list) != 1:
            return (
                "differential_only",
                f"Multi-statement writes to {arr_name!r} "
                f"(legacy={len(lw_list)}, candidate={len(cw_list)}); "
                "deferring to differential verification.",
            )
        lw, cw = lw_list[0], cw_list[0]

        # Build iname rename map from candidate assignee indices to legacy indices
        l_idx = (
            lw.assignee.index
            if isinstance(lw.assignee.index, tuple)
            else (lw.assignee.index,)
        )
        c_idx = (
            cw.assignee.index
            if isinstance(cw.assignee.index, tuple)
            else (cw.assignee.index,)
        )
        if len(l_idx) != len(c_idx):
            return (
                "failed",
                f"Assignee subscript arity mismatch on {arr_name!r}.",
            )
        cand_to_leg: dict[str, str] = {}
        for li, ci in zip(l_idx, c_idx, strict=True):
            if isinstance(li, prim.Variable) and isinstance(ci, prim.Variable):
                cand_to_leg[ci.name] = li.name

        # Check assignee indices match after renaming
        if _canonicalize_expr(lw.assignee) != _canonicalize_expr(
            _rename_vars(cw.assignee, cand_to_leg)
        ):
            return (
                "failed",
                f"Write target mismatch on {arr_name!r}: legacy={lw.assignee} vs "
                f"candidate={cw.assignee}",
            )

        # Collect reductions first to handle coupled legacy BasicSet projections
        def _collect_reductions(e: Any) -> list[Any]:
            found: list[Any] = []
            if isinstance(e, lp.Reduction):
                found.append(e)
                found.extend(_collect_reductions(e.expr))
            elif hasattr(e, "children"):
                for ch in e.children:
                    found.extend(_collect_reductions(ch))
            elif isinstance(e, prim.Call):
                for p in e.parameters:
                    found.extend(_collect_reductions(p))
            elif isinstance(e, prim.If):
                found.extend(_collect_reductions(e.condition))
                found.extend(_collect_reductions(e.then))
                found.extend(_collect_reductions(e.else_))
            elif isinstance(e, prim.Quotient | prim.FloorDiv | prim.Remainder):
                found.extend(_collect_reductions(e.numerator))
                found.extend(_collect_reductions(e.denominator))
            elif isinstance(e, prim.Power):
                found.extend(_collect_reductions(e.base))
                found.extend(_collect_reductions(e.exponent))
            return found

        l_reds = _collect_reductions(lw.expression)
        c_reds = _collect_reductions(cw.expression)
        if len(l_reds) != len(c_reds):
            return (
                "differential_only",
                f"Reduction structure differs on {arr_name!r}; "
                "deferring to differential verification.",
            )

        # Compare iteration domains via ISL
        ordered_inames = sorted(lw.within_inames)
        cand_mapped_inames = sorted(cand_to_leg.get(n, n) for n in cw.within_inames)
        if ordered_inames != cand_mapped_inames:
            return (
                "differential_only",
                f"Loop nest variables differ for {arr_name!r} "
                f"({ordered_inames} vs {cand_mapped_inames}); "
                "deferring to differential.",
            )

        # Verify joint reduction domains first when reductions are present
        reduction_param_support = None
        for lr, cr in zip(l_reds, c_reds, strict=True):
            if len(lr.inames) != len(cr.inames):
                return (
                    "failed",
                    f"Reduction arity mismatch on {arr_name!r}.",
                )
            red_map = dict(cand_to_leg)
            for ln, cn in zip(lr.inames, cr.inames, strict=True):
                red_map[cn] = ln
            l_rdom = _isl_domain_for_inames(
                leg_doms, [*ordered_inames, *lr.inames], sorted(all_params)
            )
            c_rdom = _isl_domain_for_inames(
                cand_doms,
                [*sorted(cw.within_inames), *cr.inames],
                sorted(all_params),
                rename_map=red_map,
            )
            la_r, ca_r = isl.align_two(l_rdom, c_rdom)
            if not la_r.is_equal(ca_r):
                return (
                    "failed",
                    f"Reduction domain mismatch on {arr_name!r}.",
                )
            p_supp = la_r.params()
            reduction_param_support = (
                p_supp
                if reduction_param_support is None
                else reduction_param_support.intersect(p_supp)
            )

        leg_isl = _isl_domain_for_inames(leg_doms, ordered_inames, sorted(all_params))
        cand_isl = _isl_domain_for_inames(
            cand_doms,
            sorted(cw.within_inames),
            sorted(all_params),
            rename_map=cand_to_leg,
        )
        # Re-align spaces before is_equal
        leg_a, cand_a = isl.align_two(leg_isl, cand_isl)
        dom_equal = leg_a.is_equal(cand_a)
        if not dom_equal and reduction_param_support is not None:
            # In Loopy, a joint BasicSet `{ [i, k] : 0 <= i < m and 0 <= k < n }`
            # projects onto `i` with `n >= 1`, whereas Loopty keeps `i` and `k`
            # in separate domains (`n >= 0`). Verify exact equality on the
            # non-empty reduction parameter space once joint `[i, k]` matched.
            leg_r, supp_l = isl.align_two(leg_a, reduction_param_support)
            cand_r, supp_c = isl.align_two(cand_a, reduction_param_support)
            dom_equal = leg_r.intersect_params(supp_l).is_equal(
                cand_r.intersect_params(supp_c)
            )
        if not dom_equal:
            diff1 = leg_a.subtract(cand_a)
            diff2 = cand_a.subtract(leg_a)
            witness = ""
            if not diff1.is_empty():
                witness = f" (e.g. legacy-only point: {diff1.sample_point()})"
            elif not diff2.is_empty():
                witness = f" (e.g. candidate-only point: {diff2.sample_point()})"
            return (
                "failed",
                f"Iteration domain mismatch for {arr_name!r}{witness}.",
            )

        # Compare predicates if any (ignoring predicates already implied by the
        # joint reduction domain, such as `n > 0` added for reduce_max/reduce_min)
        def _non_implied_preds(
            preds: Any,
            ren: Mapping[str, str],
            domain_set: Any,
        ) -> frozenset[Any]:
            kept = []
            for p in preds:
                rp = _rename_vars(p, ren)
                if (
                    isinstance(rp, prim.Comparison)
                    and rp.operator in (">", ">=")
                    and isinstance(rp.left, prim.Variable)
                    and isinstance(rp.right, int)
                    and domain_set is not None
                ):
                    pnames = [
                        domain_set.get_dim_name(isl.dim_type.param, k)
                        for k in range(domain_set.dim(isl.dim_type.param))
                    ]
                    if rp.left.name in pnames:
                        p_prefix = f"[{', '.join(pnames)}] -> "
                        bound = rp.right + 1 if rp.operator == ">" else rp.right
                        req = isl.Set.read_from_str(
                            isl.DEFAULT_CONTEXT,
                            f"{p_prefix}{{ : {rp.left.name} >= {bound} }}",
                        )
                        ds_a, req_a = isl.align_two(domain_set.params(), req)
                        if ds_a.is_subset(req_a):
                            continue
                kept.append(_canonicalize_expr(rp))
            return frozenset(kept)

        l_preds = _non_implied_preds(
            getattr(lw, "predicates", ()), {}, reduction_param_support
        )
        c_preds = _non_implied_preds(
            getattr(cw, "predicates", ()), cand_to_leg, reduction_param_support
        )
        if l_preds != c_preds:
            return (
                "differential_only",
                f"Guard predicates differ structurally on {arr_name!r}; "
                "deferring to differential verification.",
            )

        # Canonicalize and compare RHS expressions
        l_canon = _canonicalize_expr(lw.expression)
        c_canon = _canonicalize_expr(_rename_vars(cw.expression, cand_to_leg))
        if l_canon != c_canon:
            return (
                "failed",
                f"Symbolic RHS mismatch on {arr_name!r}: "
                f"legacy={lw.expression} vs candidate={cw.expression}",
            )
        proved_outputs.append(arr_name)

    return (
        "proved",
        f"ISL domains, signatures, and write expressions proved identical for "
        f"all symbolic sizes on outputs: {', '.join(proved_outputs)}.",
    )


# }}}


# {{{ Gate 3: Differential Verification


def _default_size_cases(
    size_names: Sequence[str],
    *,
    allow_zero: bool = True,
) -> list[dict[str, int]]:
    """Generate boundary, odd/non-multiple, and aligned test size valuations."""
    n_sizes = len(size_names)
    if n_sizes == 0:
        return [{}]
    if n_sizes == 1:
        vals = (
            [0, 1, 7, 15, 17, 31, 32, 33, 64]
            if allow_zero
            else [1, 7, 15, 17, 31, 32, 33, 64]
        )
        return [{size_names[0]: v} for v in vals]
    if n_sizes == 2:
        pairs = [
            (0, 0),
            (1, 1),
            (1, 7),
            (7, 1),
            (7, 15),
            (15, 17),
            (17, 31),
            (32, 33),
            (32, 64),
        ]
        if not allow_zero:
            pairs = [p for p in pairs if all(v > 0 for v in p)]
        return [{size_names[0]: a, size_names[1]: b} for a, b in pairs]
    # 3+ size parameters (e.g., GEMM m, k, n)
    base_triples = [
        (0, 0, 0),
        (1, 1, 1),
        (1, 7, 1),
        (7, 5, 15),
        (15, 9, 17),
        (17, 13, 31),
        (32, 16, 33),
        (32, 32, 64),
    ]
    if not allow_zero:
        base_triples = [t for t in base_triples if all(v > 0 for v in t)]
    cases: list[dict[str, int]] = []
    for triple in base_triples:
        case = {}
        for idx, name in enumerate(size_names):
            case[name] = triple[idx % len(triple)]
        cases.append(case)
    return cases


def _eval_axis_size(axis: Any, sizes: Mapping[str, int]) -> int:
    import pymbolic.primitives as prim

    if isinstance(axis, int | np.integer):
        return int(axis)
    if isinstance(axis, prim.Variable):
        return int(sizes[axis.name])
    # General pymbolic affine expr
    from loopty.cost_model import _eval_int_expr

    val = _eval_int_expr(axis, sizes)
    if val is None:
        raise ValueError(
            f"Could not evaluate symbolic axis {axis!r} under sizes {sizes}"
        )
    return int(val)


def _needs_positive_inputs(term: Any) -> bool:
    text = repr(term).lower()
    return any(
        tok in text for tok in ("sqrt", "log", "log2", "log10", "log1p", "rsqrt")
    )


def _has_extreme_reduction(term: Any) -> bool:
    text = repr(term)
    if "Extreme(" in text or "reduce_max" in text or "reduce_min" in text:
        return True
    # Also skip empty size 0 when any statement guards on a size > 0 (e.g. mean/softmax)
    for stmt in getattr(term, "stmts", ()):
        if getattr(stmt, "guard", None) is not None and "> 0" in str(stmt.guard):
            return True
    return False


def _make_inputs(
    term: Any,
    sizes: Mapping[str, int],
    rng: np.random.Generator,
    *,
    positive: bool,
) -> dict[str, Any]:
    from loopty.contract import compiled_storage
    from loopty.term import ArrType

    inputs: dict[str, Any] = {}
    for name, typ in term.params:
        if isinstance(typ, ArrType):
            shape = tuple(_eval_axis_size(ax, sizes) for ax in typ.axes)
            dt = compiled_storage(typ.dtype) or np.dtype(np.float64)
            if dt.kind == "f":
                if positive:
                    arr = rng.uniform(0.5, 2.5, size=shape).astype(dt)
                else:
                    arr = rng.standard_normal(shape).astype(dt)
            elif dt.kind == "c":
                re_p = rng.standard_normal(shape)
                im_p = rng.standard_normal(shape)
                arr = (re_p + 1j * im_p).astype(dt)
            elif dt.kind in ("i", "u"):
                arr = rng.integers(1, 10, size=shape, dtype=dt)
            elif dt.kind == "b":
                arr = rng.integers(0, 2, size=shape).astype(np.bool_)
            else:
                arr = np.zeros(shape, dtype=dt)
            inputs[name] = np.ascontiguousarray(arr)
        else:
            dt = compiled_storage(typ) or np.dtype(np.float64)
            if dt.kind == "f":
                inputs[name] = dt.type(rng.uniform(0.5, 2.0))
            elif dt.kind == "c":
                inputs[name] = dt.type(
                    rng.uniform(0.5, 2.0) + 1j * rng.uniform(-1.0, 1.0)
                )
            elif dt.kind in ("i", "u"):
                inputs[name] = dt.type(int(rng.integers(1, 5)))
            elif dt.kind == "b":
                inputs[name] = dt.type(True)
            else:
                inputs[name] = 1.5
    return inputs


def _written_array_names(term: Any) -> list[str]:
    param_names = {n for n, _ in term.params}
    written: list[str] = []
    for stmt in term.stmts:
        arr = getattr(stmt.assignee, "array", None)
        if isinstance(arr, str) and arr in param_names and arr not in written:
            written.append(arr)
    return written


def _try_get_opencl_queue(queue: Any = None) -> Any | None:
    if queue is not None:
        return queue
    try:
        import pyopencl as cl

        ctx = cl.create_some_context(interactive=False)
        return cl.CommandQueue(ctx)
    except Exception:  # noqa: BLE001
        return None


def _run_candidate_case(
    kern: Any,
    sched: Any,
    inputs: Mapping[str, Any],
    written: Sequence[str],
    *,
    compiled_runner: Any,
    queue: Any | None,
) -> tuple[dict[str, np.ndarray], float]:
    """Run candidate compiled Loopty kernel and return outputs + elapsed seconds."""
    args_copy = {
        k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inputs.items()
    }
    if sched is not None and sched.target == "opencl" and queue is not None:
        import pyopencl.array as cla

        dev_args: dict[str, Any] = {}
        for k, v in args_copy.items():
            if isinstance(v, np.ndarray):
                dev_args[k] = cla.to_device(queue, np.ascontiguousarray(v))
            else:
                dev_args[k] = v
        queue.finish()
        t0 = time.perf_counter()
        evt = compiled_runner(**dev_args)
        if evt is not None and hasattr(evt, "wait"):
            evt.wait()
        queue.finish()
        elapsed = time.perf_counter() - t0
        outs = {name: dev_args[name].get(queue=queue) for name in written}
        return outs, elapsed

    t0 = time.perf_counter()
    compiled_runner(**args_copy)
    elapsed = time.perf_counter() - t0
    outs = {name: np.asarray(args_copy[name]) for name in written}
    return outs, elapsed


def _mangle_c_extremes(kernel: Any, name: str) -> Any:
    """Module-level Loopy symbol mangler for ``HUGE_VAL``/``HUGE_VALF`` on C target."""
    if name == "HUGE_VAL":
        import loopy as lp

        return lp.types.NumpyType(np.float64), "HUGE_VAL"
    if name == "HUGE_VALF":
        import loopy as lp

        return lp.types.NumpyType(np.float32), "HUGE_VALF"
    return None


def _prepare_loopy_runner(
    legacy_tunit: Any,
    *,
    kernel_name: str | None,
    queue: Any | None,
) -> tuple[Callable[..., tuple[dict[str, np.ndarray], float]], list[str]]:
    """Build a cached executable runner for a legacy Loopy ``TranslationUnit``."""
    import loopy as lp

    if isinstance(legacy_tunit, lp.TranslationUnit):
        tunit = legacy_tunit
        knl = tunit[kernel_name] if kernel_name else tunit.default_entrypoint
    else:
        knl = legacy_tunit
        tunit = lp.TranslationUnit(
            callables_table={knl.name: lp.CallableKernel(knl)},
            target=knl.target,
            entrypoints=frozenset({knl.name}),
        )
    arg_names = [a.name for a in knl.args]
    arg_dtypes = {a.name: getattr(a.dtype, "numpy_dtype", None) for a in knl.args}
    has_gpu_tags = any(
        isinstance(t, lp.kernel.data.GroupInameTag | lp.kernel.data.LocalInameTag)
        for iname in knl.inames.values()
        for t in iname.tags
    )

    use_opencl = queue is not None and has_gpu_tags

    if use_opencl:
        tu_exec = lp.set_options(
            tunit.copy(target=lp.PyOpenCLTarget()), return_dict=True
        )
        executor = tu_exec.executor(queue)

        def _run_cl(
            inputs: Mapping[str, Any],
            sizes: Mapping[str, int],
            written: Sequence[str],
        ) -> tuple[dict[str, np.ndarray], float]:
            kwargs: dict[str, Any] = {}
            for name in arg_names:
                if name in inputs:
                    v = inputs[name]
                    kwargs[name] = v.copy() if isinstance(v, np.ndarray) else v
                elif name in sizes:
                    dt = arg_dtypes.get(name) or np.dtype(np.int32)
                    kwargs[name] = np.dtype(dt).type(sizes[name])
            # Handle 0-sized outputs gracefully without failing OpenCL 0-size NDRange
            if any(
                isinstance(v, np.ndarray) and v.size == 0
                for k, v in kwargs.items()
                if k in written
            ):
                return {w: kwargs[w].copy() for w in written}, 0.0
            queue.finish()
            t0 = time.perf_counter()
            evt, out_dict = executor(queue, **kwargs)
            if evt is not None and hasattr(evt, "wait"):
                evt.wait()
            queue.finish()
            elapsed = time.perf_counter() - t0
            return {w: np.asarray(out_dict[w]) for w in written}, elapsed

        return _run_cl, arg_names

    # CPU ExecutableCTarget path (strip GPU tags if present on a CPU-only machine)
    tu_cpu = tunit
    if has_gpu_tags:
        from loopy.kernel.data import ForceSequentialTag

        k_clean = knl
        new_inames = {}
        for iname, obj in k_clean.inames.items():
            filtered = frozenset(
                t
                for t in obj.tags
                if not isinstance(
                    t, lp.kernel.data.GroupInameTag | lp.kernel.data.LocalInameTag
                )
            )
            if not filtered:
                filtered = frozenset({ForceSequentialTag()})
            new_inames[iname] = obj.copy(tags=filtered)
        k_clean = k_clean.copy(inames=new_inames)
        tu_cpu = tu_cpu.with_kernel(k_clean)

    needs_extreme_mangler = any(
        "maxreductionoperation" in repr(getattr(ins, "expression", "")).lower()
        or "minreductionoperation" in repr(getattr(ins, "expression", "")).lower()
        for ins in knl.instructions
    )
    if needs_extreme_mangler:
        tu_cpu = lp.register_symbol_manglers(tu_cpu, [_mangle_c_extremes])
    tu_exec = lp.set_options(
        tu_cpu.copy(target=lp.ExecutableCTarget()), return_dict=True
    )
    executor = tu_exec.executor()

    def _run_c(
        inputs: Mapping[str, Any],
        sizes: Mapping[str, int],
        written: Sequence[str],
    ) -> tuple[dict[str, np.ndarray], float]:
        kwargs: dict[str, Any] = {}
        for name in arg_names:
            if name in inputs:
                v = inputs[name]
                kwargs[name] = v.copy() if isinstance(v, np.ndarray) else v
            elif name in sizes:
                dt = arg_dtypes.get(name) or np.dtype(np.int32)
                kwargs[name] = np.dtype(dt).type(sizes[name])
        if all(
            isinstance(kwargs.get(w), np.ndarray) and kwargs[w].size == 0
            for w in written
        ):
            return {w: kwargs[w].copy() for w in written}, 0.0
        # Work around loopy 2025.2 ExecutableCTarget ctypes bug on 0-size arrays
        for k, v in list(kwargs.items()):
            if isinstance(v, np.ndarray) and v.size == 0 and k not in written:
                kwargs[k] = np.zeros((1,) * max(v.ndim, 1), dtype=v.dtype)
        t0 = time.perf_counter()
        _evt, out_dict = executor(**kwargs)
        elapsed = time.perf_counter() - t0
        return {w: np.asarray(out_dict[w]) for w in written}, elapsed

    return _run_c, arg_names


def _c_scalar_numpy_dtype(c_type: str) -> np.dtype:
    table = {
        "double": np.float64,
        "float": np.float32,
        "half": np.float16,
        "int": np.int32,
        "int32_t": np.int32,
        "signed int": np.int32,
        "unsigned int": np.uint32,
        "uint": np.uint32,
        "uint32_t": np.uint32,
        "long": np.int64,
        "long int": np.int64,
        "long long": np.int64,
        "int64_t": np.int64,
        "size_t": np.uint64,
        "ssize_t": np.int64,
        "unsigned long": np.uint64,
        "uint64_t": np.uint64,
        "short": np.int16,
        "char": np.int8,
        "unsigned char": np.uint8,
    }
    return np.dtype(table.get(c_type, np.int32))


def _extract_opencl_grid_axes(parsed: Any) -> dict[int, str]:
    """Return ``{axis: bound_name_or_int}`` for an OpenCL C kernel."""
    grid_vars = []
    grid_bounds: dict[str, str] = {}

    def _walk(stmts: list[str]) -> None:
        grid_names = {gv.name for gv in grid_vars}
        for st in stmts:
            gv = _extract_grid_var(st, "opencl")
            if gv is not None:
                grid_vars.append(gv)
                grid_names.add(gv.name)
                continue
            unwrapped = _unwrap_if_guard(st)
            if unwrapped is not None:
                cond, then_s, else_s = unwrapped
                if (
                    else_s is None
                    and len(then_s) == 1
                    and then_s[0].strip() == "return"
                ):
                    fb, _ = _extract_bounds_from_cond(cond, grid_names, negated=True)
                    grid_bounds.update(fb)
                    continue
                if else_s is None:
                    fb, _ = _extract_bounds_from_cond(cond, grid_names, negated=False)
                    if fb:
                        grid_bounds.update(fb)
                        _walk(then_s)

    _walk(_split_top_level_statements(parsed.body))
    axis_bounds: dict[int, str] = {}
    for gv in grid_vars:
        if gv.name in grid_bounds:
            axis_bounds[gv.axis] = grid_bounds[gv.name]
    return axis_bounds


def _prepare_opencl_c_runner(
    source: str,
    *,
    kernel_name: str | None,
    queue: Any,
) -> Callable[..., tuple[dict[str, np.ndarray], float]]:
    """Compile a raw OpenCL C string via PyOpenCL and return a runner."""
    import pyopencl as cl
    import pyopencl.array as cla

    parsed = parse_c_kernel(source, "opencl", kernel_name=kernel_name)
    axis_bounds = _extract_opencl_grid_axes(parsed)
    prg = cl.Program(queue.context, source).build()
    cl_kernel = getattr(prg, parsed.name)

    def _run_raw_cl(
        inputs: Mapping[str, Any],
        sizes: Mapping[str, int],
        written: Sequence[str],
    ) -> tuple[dict[str, np.ndarray], float]:
        # Compute global work size along axes 0..max_axis
        if axis_bounds:
            max_ax = max(axis_bounds)
            gsize_list: list[int] = []
            for ax in range(max_ax + 1):
                b = axis_bounds.get(ax)
                if b is None:
                    gsize_list.append(1)
                elif b.isdigit():
                    gsize_list.append(int(b))
                else:
                    gsize_list.append(int(sizes[b]))
            global_size = tuple(gsize_list)
        else:
            # Fallback to first output shape
            first_out = inputs[written[0]]
            global_size = (
                tuple(reversed(first_out.shape)) if first_out.ndim > 0 else (1,)
            )

        if any(g <= 0 for g in global_size):
            return {w: inputs[w].copy() for w in written}, 0.0

        dev_bufs: dict[str, Any] = {}
        cl_args: list[Any] = []
        for p in parsed.params:
            if p.is_pointer:
                arr = np.ascontiguousarray(inputs[p.name].copy())
                buf = cla.to_device(queue, arr)
                dev_bufs[p.name] = buf
                cl_args.append(buf.data)
            else:
                dt = _c_scalar_numpy_dtype(p.c_type)
                if p.name in inputs:
                    cl_args.append(dt.type(inputs[p.name]))
                elif p.name in sizes:
                    cl_args.append(dt.type(sizes[p.name]))
                else:
                    raise KeyError(
                        f"Missing scalar argument {p.name!r} for OpenCL kernel "
                        f"{parsed.name!r}"
                    )

        queue.finish()
        t0 = time.perf_counter()
        evt = cl_kernel(queue, global_size, None, *cl_args)
        evt.wait()
        queue.finish()
        elapsed = time.perf_counter() - t0
        return {w: dev_bufs[w].get(queue=queue) for w in written}, elapsed

    return _run_raw_cl


_OPENCL_WG_RE = re.compile(
    r"\b(?:barrier|work_group_barrier|get_local_id|get_local_size|"
    r"get_group_id|get_num_groups|__local|atomic_\w+)\b"
)


def _ctypes_for_numpy_dtype(dt: np.dtype) -> Any:
    import ctypes

    mapping = {
        np.dtype(np.float64): ctypes.c_double,
        np.dtype(np.float32): ctypes.c_float,
        np.dtype(np.int32): ctypes.c_int32,
        np.dtype(np.uint32): ctypes.c_uint32,
        np.dtype(np.int64): ctypes.c_int64,
        np.dtype(np.uint64): ctypes.c_uint64,
        np.dtype(np.int16): ctypes.c_int16,
        np.dtype(np.uint16): ctypes.c_uint16,
        np.dtype(np.int8): ctypes.c_int8,
        np.dtype(np.uint8): ctypes.c_uint8,
    }
    if dt not in mapping:
        raise TypeError(f"unsupported scalar dtype {dt} for CPU OpenCL fallback")
    return mapping[dt]


def _try_prepare_opencl_c_cpu_runner(
    source: str,
    *,
    kernel_name: str | None,
) -> Callable[..., tuple[dict[str, np.ndarray], float]] | None:
    """Compile a barrier-free OpenCL C kernel with the host C compiler via ctypes.

    Used when PyOpenCL / an OpenCL runtime is unavailable so data-parallel
    ``.cl`` kernels still undergo live differential verification on CPU hosts.
    Returns ``None`` if the kernel uses work-group/local/atomic primitives or
    no host C compiler succeeds.
    """
    import ctypes
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    if _OPENCL_WG_RE.search(source):
        return None
    cc = next(
        (shutil.which(name) for name in ("cc", "gcc", "clang") if shutil.which(name)),
        None,
    )
    if cc is None:
        return None

    try:
        parsed = parse_c_kernel(source, "opencl", kernel_name=kernel_name)
    except Exception:  # noqa: BLE001
        return None
    if any(p.is_local for p in parsed.params):
        return None

    axis_bounds = _extract_opencl_grid_axes(parsed)
    wrapper_params: list[str] = []
    call_args: list[str] = []
    argtypes: list[Any] = []
    for p in parsed.params:
        if p.is_pointer:
            qual = "const " if p.is_const else ""
            wrapper_params.append(f"void *_{p.name}")
            call_args.append(f"({qual}{p.c_type} *)_{p.name}")
            argtypes.append(ctypes.c_void_p)
        else:
            dt = _c_scalar_numpy_dtype(p.c_type)
            try:
                ctype = _ctypes_for_numpy_dtype(dt)
            except TypeError:
                return None
            wrapper_params.append(f"{p.c_type} {p.name}")
            call_args.append(p.name)
            argtypes.append(ctype)

    wrapper_params.extend(["size_t _g0", "size_t _g1", "size_t _g2"])
    argtypes.extend([ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t])

    c_code = (
        "#include <math.h>\n"
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#define __kernel\n"
        "#define kernel\n"
        "#define __global\n"
        "#define global\n"
        "#define __constant const\n"
        "#define constant const\n"
        "#define __private\n"
        "#define __read_only\n"
        "#define __write_only\n"
        "#define restrict __restrict__\n"
        "typedef unsigned int uint;\n"
        "typedef unsigned char uchar;\n"
        "typedef unsigned short ushort;\n"
        "typedef unsigned long ulong;\n"
        "static size_t _loopty_gid[3] = {0, 0, 0};\n"
        "static size_t _loopty_gsize[3] = {1, 1, 1};\n"
        "static inline size_t get_global_id(unsigned int d) {\n"
        "  return d < 3 ? _loopty_gid[d] : 0;\n"
        "}\n"
        "static inline size_t get_global_size(unsigned int d) {\n"
        "  return d < 3 ? _loopty_gsize[d] : 1;\n"
        "}\n\n"
        f"{source}\n\n"
        f"void _loopty_cl_launch({', '.join(wrapper_params)}) {{\n"
        "  _loopty_gsize[0] = _g0;\n"
        "  _loopty_gsize[1] = _g1;\n"
        "  _loopty_gsize[2] = _g2;\n"
        "  for (size_t z = 0; z < _g2; ++z) {\n"
        "    _loopty_gid[2] = z;\n"
        "    for (size_t y = 0; y < _g1; ++y) {\n"
        "      _loopty_gid[1] = y;\n"
        "      for (size_t x = 0; x < _g0; ++x) {\n"
        "        _loopty_gid[0] = x;\n"
        f"        {parsed.name}({', '.join(call_args)});\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
    )

    tmp_dir = tempfile.TemporaryDirectory(prefix="loopty_ocl_cpu_")
    src_path = Path(tmp_dir.name) / "kernel.c"
    so_path = Path(tmp_dir.name) / "kernel.so"
    src_path.write_text(c_code, encoding="utf-8")
    proc = subprocess.run(
        [cc, "-shared", "-fPIC", "-O2", str(src_path), "-o", str(so_path), "-lm"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        tmp_dir.cleanup()
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        launch_fn = lib._loopty_cl_launch
        launch_fn.argtypes = argtypes
        launch_fn.restype = None
    except Exception:  # noqa: BLE001
        tmp_dir.cleanup()
        return None

    def _run_cpu_cl(
        inputs: Mapping[str, Any],
        sizes: Mapping[str, int],
        written: Sequence[str],
    ) -> tuple[dict[str, np.ndarray], float]:
        _keep_alive = tmp_dir
        _ = _keep_alive
        if axis_bounds:
            max_ax = max(axis_bounds)
            gsize_list: list[int] = []
            for ax in range(max_ax + 1):
                b = axis_bounds.get(ax)
                if b is None:
                    gsize_list.append(1)
                elif b.isdigit():
                    gsize_list.append(int(b))
                else:
                    gsize_list.append(int(sizes[b]))
            global_size = tuple(gsize_list)
        else:
            first_out = inputs[written[0]]
            global_size = (
                tuple(reversed(first_out.shape)) if first_out.ndim > 0 else (1,)
            )

        if any(g <= 0 for g in global_size):
            return {w: inputs[w].copy() for w in written}, 0.0

        host_bufs: dict[str, np.ndarray] = {}
        c_args: list[Any] = []
        for p in parsed.params:
            if p.is_pointer:
                arr = np.ascontiguousarray(inputs[p.name].copy())
                host_bufs[p.name] = arr
                c_args.append(ctypes.c_void_p(arr.ctypes.data))
            else:
                dt = _c_scalar_numpy_dtype(p.c_type)
                ctype = _ctypes_for_numpy_dtype(dt)
                if p.name in inputs:
                    c_args.append(ctype(dt.type(inputs[p.name]).item()))
                elif p.name in sizes:
                    c_args.append(ctype(dt.type(sizes[p.name]).item()))
                else:
                    raise KeyError(
                        f"Missing scalar argument {p.name!r} for OpenCL kernel "
                        f"{parsed.name!r}"
                    )

        g0 = global_size[0] if len(global_size) > 0 else 1
        g1 = global_size[1] if len(global_size) > 1 else 1
        g2 = global_size[2] if len(global_size) > 2 else 1
        t0 = time.perf_counter()
        launch_fn(*c_args, g0, g1, g2)
        elapsed = time.perf_counter() - t0
        return {w: host_bufs[w] for w in written}, elapsed

    return _run_cpu_cl


def _prepare_callable_runner(
    fn: Callable[..., Any],
) -> Callable[..., tuple[dict[str, np.ndarray], float]]:
    """Wrap a Python reference callable (in-place or returning dict/array)."""
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    param_names = set(sig.parameters)

    def _run_py(
        inputs: Mapping[str, Any],
        sizes: Mapping[str, int],
        written: Sequence[str],
    ) -> tuple[dict[str, np.ndarray], float]:
        args_copy = {
            k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inputs.items()
        }
        call_kw: dict[str, Any] = {}
        for k, v in args_copy.items():
            if accepts_var_kw or k in param_names:
                call_kw[k] = v
        for k, v in sizes.items():
            if k not in call_kw and (accepts_var_kw or k in param_names):
                call_kw[k] = v

        t0 = time.perf_counter()
        ret = fn(**call_kw)
        elapsed = time.perf_counter() - t0

        if isinstance(ret, Mapping):
            return {w: np.asarray(ret[w]) for w in written}, elapsed
        if ret is not None and len(written) == 1:
            arr = np.asarray(ret)
            expected_shape = inputs[written[0]].shape
            if arr.ndim == 0 and expected_shape == (1,):
                arr = arr.reshape((1,))
            return {written[0]: arr}, elapsed
        return {w: np.asarray(args_copy[w]) for w in written}, elapsed

    return _run_py


def _compare_outputs(
    got_map: Mapping[str, np.ndarray],
    want_map: Mapping[str, np.ndarray],
    sizes: Mapping[str, int],
    *,
    rtol: float | None,
    atol: float | None,
) -> tuple[bool, float, float, int, str | None]:
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0

    for name in sorted(want_map):
        got = np.asarray(got_map[name])
        want = np.asarray(want_map[name])
        if got.shape != want.shape:
            return (
                False,
                float("inf"),
                float("inf"),
                1 << 53,
                f"sizes={dict(sizes)} output={name!r}: shape mismatch "
                f"got={got.shape} vs want={want.shape}",
            )
        if want.size == 0:
            continue

        common = np.result_type(got.dtype, want.dtype)
        g = got.astype(common, copy=False)
        w = want.astype(common, copy=False)

        if common.kind in ("f", "c"):
            g_nan = np.isnan(g)
            w_nan = np.isnan(w)
            if not np.array_equal(g_nan, w_nan):
                idx = tuple(int(i) for i in np.argwhere(g_nan != w_nan)[0])
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    1 << 53,
                    f"sizes={dict(sizes)} output={name}{list(idx)}: NaN mismatch "
                    f"(got={g[idx]!r}, want={w[idx]!r})",
                )
            diff = np.abs(g - w)
            # Zero out matched NaNs
            diff = np.where(g_nan & w_nan, 0.0, diff)
            rel = diff / np.maximum(np.abs(w), 1e-30)
            rel = np.where(g_nan & w_nan, 0.0, rel)
            worst_flat = int(np.argmax(diff))
            worst_idx = tuple(int(i) for i in np.unravel_index(worst_flat, diff.shape))
            cur_abs = float(diff.reshape(-1)[worst_flat])
            cur_rel = float(np.max(rel))
            cur_ulp = _ulp_distance(g, w)
        else:
            diff = np.abs(g.astype(np.int64) - w.astype(np.int64))
            worst_flat = int(np.argmax(diff))
            worst_idx = tuple(int(i) for i in np.unravel_index(worst_flat, diff.shape))
            cur_abs = float(diff.reshape(-1)[worst_flat])
            cur_rel = cur_abs / max(abs(float(w.reshape(-1)[worst_flat])), 1.0)
            cur_ulp = int(cur_abs)

        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)
        max_ulp = max(max_ulp, cur_ulp)

        def_rtol, def_atol = _default_tolerances(common)
        eff_rtol = def_rtol if rtol is None else rtol
        eff_atol = def_atol if atol is None else atol

        if common.kind in ("f", "c"):
            ok = bool(np.allclose(g, w, rtol=eff_rtol, atol=eff_atol, equal_nan=True))
        else:
            ok = bool(np.array_equal(g, w))

        if not ok:
            witness = (
                f"sizes={dict(sizes)} output={name}{list(worst_idx)}: "
                f"got={g[worst_idx]!r}, want={w[worst_idx]!r}, "
                f"abs_err={cur_abs:.3e}, rel_err={cur_rel:.3e}, ulp_err={cur_ulp} "
                f"(tol: rtol={eff_rtol:.1e}, atol={eff_atol:.1e})"
            )
            return False, max_abs, max_rel, max_ulp, witness

    return True, max_abs, max_rel, max_ulp, None


# }}}


# {{{ Gate 4: Static Performance Gate


def _run_cost_gate(sched: Any, *, device: str) -> dict[str, Any] | None:
    if sched is None or getattr(sched, "target", None) != "opencl":
        return None
    from loopty.cost_model import analyze_schedule

    rep = analyze_schedule(sched, device=device)
    return {
        "device": rep.device.name,
        "wg": rep.wg_size,
        "occupancy_pct": rep.estimated_occupancy_pct,
        "local_bytes": rep.local_mem_bytes,
        "private_bytes": rep.private_mem_bytes,
        "est_regs": rep.estimated_registers_per_item,
        "barriers": rep.barrier_count,
        "score": rep.score,
        "high_warnings": [str(w) for w in rep.high_warnings],
    }


# }}}


# {{{ Public Entry Point: `verify_migration`


def _resolve_candidate(candidate: Any) -> tuple[Any, Any, int, tuple[str, ...]]:
    """Unpack ``candidate`` into ``(kernel, schedule, loopty_loc, warnings)``."""
    from loopty.schedule import Schedule

    if isinstance(candidate, MigrationDraft):
        kern, sched = candidate.load()
        return kern, sched, _count_loc(candidate.full_source), candidate.warnings

    if isinstance(candidate, tuple) and len(candidate) == 2:
        kern, sched = candidate
        try:
            src = inspect.getsource(kern.fn)
            loc = _count_loc(src)
        except Exception:  # noqa: BLE001
            loc = 0
        return kern, sched, loc, ()

    if isinstance(candidate, Schedule):
        kern = candidate.source
        try:
            src = inspect.getsource(kern.fn)
            loc = _count_loc(src)
        except Exception:  # noqa: BLE001
            loc = 0
        return kern, candidate, loc, ()

    # Plain @kernel
    try:
        src = inspect.getsource(candidate.fn)
        loc = _count_loc(src)
    except Exception:  # noqa: BLE001
        loc = 0
    return candidate, None, loc, ()


def _try_compile_python_source(
    source: str,
    kernel_name: str | None,
) -> Callable[..., Any] | None:
    """Best-effort exec of a Python/NumPy/SciPy source string to get a callable."""
    ns: dict[str, Any] = {"np": np, "numpy": np}
    try:
        import scipy
        import scipy.linalg
        import scipy.special

        ns["scipy"] = scipy
        ns["special"] = scipy.special
        ns["linalg"] = scipy.linalg
    except Exception:  # noqa: BLE001
        pass
    try:
        exec(compile(source, "<legacy_python>", "exec"), ns)
    except Exception:  # noqa: BLE001
        return None
    if kernel_name and callable(ns.get(kernel_name)):
        return ns[kernel_name]
    for name, val in ns.items():
        if name.startswith("_") or name in (
            "np",
            "numpy",
            "scipy",
            "special",
            "linalg",
        ):
            continue
        if callable(val) and getattr(val, "__module__", None) is None:
            return val
    return None


def _try_prepare_julia_runner(
    source: str,
    kernel_name: str | None,
) -> Callable[..., tuple[dict[str, np.ndarray], float]] | None:
    """If ``julia`` is installed on PATH, build a live Julia subprocess runner."""
    import json
    import shutil
    import subprocess
    import tempfile

    julia_bin = shutil.which("julia")
    if julia_bin is None:
        return None

    from loopty.migrate.julia_lifter import _extract_julia_function

    try:
        raw_name, params, _, _ = _extract_julia_function(source, kernel_name, [])
    except Exception:  # noqa: BLE001
        return None

    def _run_julia(
        inputs: Mapping[str, Any],
        sizes: Mapping[str, int],
        written: Sequence[str],
    ) -> tuple[dict[str, np.ndarray], float]:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write inputs as JSON (small differential test arrays)
            payload = {
                "arrays": {
                    k: {"shape": list(v.shape), "data": v.ravel(order="C").tolist()}
                    for k, v in inputs.items()
                    if isinstance(v, np.ndarray)
                },
                "scalars": {
                    k: float(v) if isinstance(v, float | np.floating) else int(v)
                    for k, v in inputs.items()
                    if not isinstance(v, np.ndarray)
                },
                "sizes": dict(sizes),
                "written": list(written),
            }
            in_path = f"{tmpdir}/in.json"
            out_path = f"{tmpdir}/out.json"
            with open(in_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

            arg_exprs = []
            for p in params:
                if p.name in inputs and isinstance(inputs[p.name], np.ndarray):
                    arg_exprs.append(f"arrs[{p.name!r}]")
                elif p.name in inputs:
                    arg_exprs.append(f"scalars[{p.name!r}]")
                elif p.name in sizes:
                    arg_exprs.append(f"Int(sizes[{p.name!r}])")

            driver = f"""
{source}
using JSON
data = JSON.parsefile({in_path!r})
arrs = Dict{{String, Any}}()
for (k, v) in data["arrays"]
    sh = Tuple(Int(x) for x in v["shape"])
    flat = Float64.(v["data"])
    if length(sh) <= 1
        arrs[k] = flat
    else
        arrs[k] = permutedims(reshape(flat, reverse(sh)...), reverse(1:length(sh)))
    end
end
scalars = data["scalars"]
sizes = data["sizes"]
t0 = time_ns()
ret = {raw_name}({", ".join(arg_exprs)})
elapsed = (time_ns() - t0) * 1e-9
out = Dict{{String, Any}}("elapsed" => elapsed, "written" => Dict{{String, Any}}())
for w in data["written"]
    a = haskey(arrs, w) ? arrs[w] : ret
    flat = (
        ndims(a) <= 1
        ? collect(vec(a))
        : collect(vec(permutedims(a, reverse(1:ndims(a)))))
    )
    out["written"][w] = flat
end
open({out_path!r}, "w") do io
    JSON.print(io, out)
end
"""
            jl_path = f"{tmpdir}/driver.jl"
            with open(jl_path, "w", encoding="utf-8") as fh:
                fh.write(driver)
            proc = subprocess.run(
                [julia_bin, jl_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Julia execution failed: {proc.stderr}")
            with open(out_path, encoding="utf-8") as fh:
                res = json.load(fh)
            outs = {
                w: np.asarray(res["written"][w], dtype=inputs[w].dtype).reshape(
                    inputs[w].shape
                )
                for w in written
            }
            return outs, float(res["elapsed"])

    return _run_julia


def _detect_legacy_kind(legacy: Any, source_kind: str | None) -> tuple[str, int]:
    if isinstance(legacy, str):
        kind = source_kind
        if kind is None:
            if "__global__" in legacy:
                kind = "cuda"
            elif "__kernel" in legacy or "kernel void" in legacy:
                kind = "opencl"
            elif "cdef " in legacy or "cpdef " in legacy or "cimport " in legacy:
                kind = "cython"
            elif re.search(r"^\s*function\s+\w+!?\s*\(", legacy, re.M):
                kind = "julia"
            elif "numba" in legacy or "@njit" in legacy or "@cuda.jit" in legacy:
                kind = "numba"
            elif "jax" in legacy or "jnp." in legacy:
                kind = "jax"
            elif "scipy" in legacy:
                kind = "scipy"
            elif "def " in legacy:
                kind = "numpy"
            else:
                kind = "opencl"
        comment = "//" if kind in ("opencl", "cuda") else "#"
        return kind, _count_loc(legacy, comment_prefix=comment)

    if callable(legacy) and not hasattr(legacy, "default_entrypoint"):
        kind = source_kind or "python"
        try:
            loc = _count_loc(inspect.getsource(legacy))
        except Exception:  # noqa: BLE001
            loc = 0
        return kind, loc

    # Loopy TranslationUnit or LoopKernel
    kind = source_kind or "loopy"
    knl = getattr(legacy, "default_entrypoint", legacy)
    return kind, _count_loc(str(knl))


def verify_migration(
    legacy: Any,
    candidate: Any,
    *,
    source_kind: str | None = None,
    kernel_name: str | None = None,
    reference: Callable[..., Any] | None = None,
    test_sizes: Sequence[Mapping[str, int]] | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    queue: Any = None,
    device: str = "generic_gpu",
    benchmark: bool = False,
    seed: int = 0,
) -> MigrationCertificate:
    """Verify a migrated Loopty kernel/schedule against a legacy implementation.

    Parameters
    ----------
    legacy:
        A ``loopy.TranslationUnit`` / ``LoopKernel``, raw OpenCL C string,
        raw CUDA C string, or Python reference callable.
    candidate:
        A :class:`MigrationDraft`, a ``@kernel``, a :class:`Schedule`, or a
        ``(kernel, schedule)`` pair.
    source_kind:
        Optional explicit legacy kind (``"loopy"``, ``"opencl"``, ``"cuda"``,
        or ``"python"``). Auto-detected when ``None``.
    kernel_name:
        Optional kernel entrypoint name for multi-kernel legacy sources.
    reference:
        Optional Python reference callable for differential verification when
        the legacy source (e.g. raw CUDA C without a CUDA device) cannot be
        executed directly.
    test_sizes:
        Optional explicit sequence of ``{size_name: int}`` test valuations.
    rtol, atol:
        Optional relative/absolute tolerances overriding dtype defaults.
    queue:
        Optional ``pyopencl.CommandQueue`` for OpenCL differential execution.
    device:
        Device profile preset for :func:`loopty.cost_model.analyze_schedule`.
    benchmark:
        When ``True``, measure legacy vs candidate execution time on the
        largest tested case and attach ``speedup``.
    seed:
        Deterministic PRNG seed for differential test data generation.
    """
    from loopty.schedule import Schedule

    kern, sched, loopty_loc, draft_warnings = _resolve_candidate(candidate)
    kind, legacy_loc = _detect_legacy_kind(legacy, source_kind)
    resolved_name = kernel_name or getattr(kern, "__name__", kern.term.name)
    warnings = list(draft_warnings)

    # Gate 1: Formal Obligations
    obligations_summary = _check_formal_obligations(kern, sched)

    # Gate 2: Symbolic Equivalence
    is_loopy_legacy = not isinstance(legacy, str) and (
        hasattr(legacy, "default_entrypoint") or hasattr(legacy, "instructions")
    )
    if is_loopy_legacy:
        try:
            sym_status, sym_detail = _check_symbolic_equivalence_loopy(
                legacy, kern, kernel_name=kernel_name
            )
        except Exception as exc:  # noqa: BLE001
            sym_status = "differential_only"
            sym_detail = (
                f"Symbolic equivalence check fell back to differential: "
                f"{type(exc).__name__}: {exc}"
            )
    else:
        sym_status = "differential_only"
        sym_detail = (
            f"Symbolic proof applies to Loopy IR; {kind} legacy source verified "
            "via formal obligations + differential testing."
        )

    # Gate 3: Differential Verification
    written = _written_array_names(kern.term)
    differential_passed: bool | None = None
    cases_tested = 0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    max_ulp_err: int | None = None
    failure_witness: str | None = None
    speedup: float | None = None

    # Resolve OpenCL queue if needed
    need_cl = (isinstance(legacy, str) and kind == "opencl" and reference is None) or (
        sched is not None and sched.target == "opencl"
    )
    eff_queue = _try_get_opencl_queue(queue) if need_cl else queue

    # Build legacy runner
    legacy_runner: Callable[..., tuple[dict[str, np.ndarray], float]] | None = None
    if reference is not None:
        legacy_runner = _prepare_callable_runner(reference)
    elif is_loopy_legacy:
        legacy_runner, _ = _prepare_loopy_runner(
            legacy, kernel_name=kernel_name, queue=eff_queue
        )
    elif isinstance(legacy, str) and kind == "opencl":
        if eff_queue is not None:
            legacy_runner = _prepare_opencl_c_runner(
                legacy, kernel_name=kernel_name, queue=eff_queue
            )
        else:
            legacy_runner = _try_prepare_opencl_c_cpu_runner(
                legacy, kernel_name=kernel_name
            )
            if legacy_runner is None:
                warnings.append(
                    "PyOpenCL/OpenCL device unavailable; skipped live OpenCL C "
                    "differential execution."
                )
    elif isinstance(legacy, str) and kind == "cuda":
        warnings.append(
            "Direct CUDA C execution unavailable on this host; "
            "pass reference=<callable> "
            "or legacy=<numpy_fn> for differential verification."
        )
    elif isinstance(legacy, str) and kind == "julia":
        jl_runner = _try_prepare_julia_runner(legacy, kernel_name=resolved_name)
        if jl_runner is not None:
            legacy_runner = jl_runner
        else:
            warnings.append(
                "Julia runtime not found on PATH; pass reference=<callable> for "
                "differential verification."
            )
    elif isinstance(legacy, str) and kind in (
        "numpy",
        "scipy",
        "jax",
        "numba",
        "cython",
        "python",
    ):
        fn_ref = _try_compile_python_source(legacy, resolved_name)
        if fn_ref is not None:
            legacy_runner = _prepare_callable_runner(fn_ref)
        else:
            warnings.append(
                f"Could not execute legacy {kind} source directly in this environment; "
                "pass reference=<callable> for differential verification."
            )
    elif callable(legacy):
        legacy_runner = _prepare_callable_runner(legacy)

    if legacy_runner is not None and written:
        # Prepare candidate compiled runner (OpenCL when sched is opencl & queue exists,
        # otherwise C target so differential check always runs!)
        if sched is not None and sched.target == "opencl" and eff_queue is not None:
            exec_sched = sched
            cand_compiled = exec_sched.compiled(eff_queue)
            cand_queue = eff_queue
        else:
            exec_sched = (
                sched
                if (sched is not None and sched.target == "c")
                else Schedule(kern, target="c")
            )
            cand_compiled = exec_sched.compiled()
            cand_queue = None

        allow_zero = not _has_extreme_reduction(kern.term)
        cases = (
            [dict(c) for c in test_sizes]
            if test_sizes is not None
            else _default_size_cases(kern.term.sizes, allow_zero=allow_zero)
        )
        rng = np.random.default_rng(seed)
        positive = _needs_positive_inputs(kern.term)

        overall_abs = 0.0
        overall_rel = 0.0
        overall_ulp = 0
        all_ok = True
        last_inputs: dict[str, Any] | None = None
        last_sizes: dict[str, int] | None = None

        for sizes in cases:
            inputs = _make_inputs(kern.term, sizes, rng, positive=positive)
            want_outs, _leg_t = legacy_runner(inputs, sizes, written)
            got_outs, _cand_t = _run_candidate_case(
                kern,
                exec_sched,
                inputs,
                written,
                compiled_runner=cand_compiled,
                queue=cand_queue,
            )
            cases_tested += 1
            ok, c_abs, c_rel, c_ulp, witness = _compare_outputs(
                got_outs, want_outs, sizes, rtol=rtol, atol=atol
            )
            if math.isfinite(c_abs):
                overall_abs = max(overall_abs, c_abs)
            else:
                overall_abs = c_abs
            if math.isfinite(c_rel):
                overall_rel = max(overall_rel, c_rel)
            else:
                overall_rel = c_rel
            overall_ulp = max(overall_ulp, c_ulp)

            if not ok:
                all_ok = False
                failure_witness = witness
                break
            if all(v > 0 for v in sizes.values()):
                last_inputs = inputs
                last_sizes = sizes

        differential_passed = all_ok
        max_abs_err = overall_abs
        max_rel_err = overall_rel
        max_ulp_err = overall_ulp

        if benchmark and all_ok and last_inputs is not None and last_sizes is not None:
            # Warmup + 5 timed runs
            reps = 5
            leg_times: list[float] = []
            cand_times: list[float] = []
            for _ in range(reps):
                _, lt = legacy_runner(last_inputs, last_sizes, written)
                _, ct = _run_candidate_case(
                    kern,
                    exec_sched,
                    last_inputs,
                    written,
                    compiled_runner=cand_compiled,
                    queue=cand_queue,
                )
                leg_times.append(lt)
                cand_times.append(ct)
            med_leg = float(np.median(leg_times))
            med_cand = float(np.median(cand_times))
            if med_cand > 0:
                speedup = med_leg / med_cand

    # Gate 4: Static Performance Gate
    cost_report = _run_cost_gate(sched, device=device)

    # Overall verdict
    passed = (
        obligations_summary["refuted"] == 0
        and sym_status != "failed"
        and (sym_status == "proved" or differential_passed is True)
        and (differential_passed is not False)
    )

    return MigrationCertificate(
        kernel_name=resolved_name,
        source_kind=kind,
        passed=passed,
        obligations_summary=obligations_summary,
        symbolic_equivalence=sym_status,
        symbolic_detail=sym_detail,
        differential_passed=differential_passed,
        cases_tested=cases_tested,
        max_abs_err=max_abs_err,
        max_rel_err=max_rel_err,
        max_ulp_err=max_ulp_err,
        failure_witness=failure_witness,
        cost_report=cost_report,
        legacy_loc=legacy_loc,
        loopty_loc=loopty_loc,
        speedup=speedup,
        warnings=tuple(warnings),
    )


# }}}
