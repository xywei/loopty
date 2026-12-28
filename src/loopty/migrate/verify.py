"""Zero-trust verification oracle for :mod:`loopty.migrate`.

Verifies a migrated Loopty ``@kernel`` / ``Schedule`` (or :class:`MigrationDraft`)
against a legacy Loopy ``TranslationUnit``, raw OpenCL C string, raw CUDA C
string, Julia source, or Python reference callable through four gates:
formal obligations, symbolic equivalence, differential parity, and static cost.

All ``loopy``, ``islpy``, ``pymbolic``, ``pyopencl``, and ``scipy`` imports are
kept strictly lazy inside functions.
"""

from __future__ import annotations

import inspect
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from loopty.migrate._common import C_TYPE_TO_CANONICAL
from loopty.migrate.c_lifter import extract_grid_and_bounds, parse_c_kernel
from loopty.migrate.types import (
    EquivalenceStatus,
    MigrationCertificate,
    MigrationDraft,
)

__all__ = ["verify_migration"]

_RunnerFn = Callable[
    [Mapping[str, Any], Mapping[str, int], Sequence[str]],
    tuple[dict[str, np.ndarray], float],
]


# {{{ LOC counting and ULP distance helpers


def _count_loc(text: str, *, comment_prefix: str = "#") -> int:
    return sum(
        1
        for line in text.splitlines()
        if (s := line.strip()) and not s.startswith(comment_prefix)
    )


def _source_loc(obj: Any) -> int:
    try:
        return _count_loc(inspect.getsource(obj))
    except Exception:  # noqa: BLE001
        return 0


def _ulp_distance_real(a: np.ndarray, b: np.ndarray) -> int:
    """Exact IEEE-754 ULP distance between two real float16/float32/float64 arrays."""
    if a.size == 0:
        return 0
    dt = np.result_type(a.dtype, b.dtype)
    if dt == np.dtype(np.float64):
        ia = a.astype(np.float64, copy=False).view(np.int64)
        ib = b.astype(np.float64, copy=False).view(np.int64)
        sign_mask = np.int64(-1) << np.int64(63)
        oa = np.where(ia < 0, sign_mask - ia, ia)
        ob = np.where(ib < 0, sign_mask - ib, ib)
        return int(np.max(np.abs(oa.astype(np.int64) - ob.astype(np.int64))))
    for ftype, itype, shift in ((np.float32, np.int32, 31), (np.float16, np.int16, 15)):
        if dt == np.dtype(ftype):
            ia = a.astype(ftype, copy=False).view(itype).astype(np.int64)
            ib = b.astype(ftype, copy=False).view(itype).astype(np.int64)
            sign_val = 1 << shift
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
        return int(np.max(np.abs(got.astype(np.int64) - want.astype(np.int64))))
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
    from lanky.ledger import Status

    from loopty.verify.oracle import settle
    from loopty.verify.typing import decided_facts

    summary = {"decided": 0, "tested": 0, "assumed": 0, "refuted": 0, "open": 0}
    all_facts = decided_facts(kern.term)
    if sched is not None:
        all_facts.extend(settle(f) for f in sched.facts())
        if getattr(sched, "buildable", True) is False and not any(
            f.status is Status.REFUTED for f in all_facts
        ):
            summary["refuted"] += 1

    status_keys = {
        Status.DECIDED: "decided",
        Status.TESTED: "tested",
        Status.ASSUMED: "assumed",
        Status.REFUTED: "refuted",
    }
    for fact in all_facts:
        st = getattr(fact, "status", None)
        key = status_keys.get(st)
        if key is None:
            val = getattr(st, "value", str(st)).lower()
            key = val if val in summary else "open"
        summary[key] += 1
    return summary


# }}}


# {{{ Gate 2: Symbolic Equivalence Checker (Loopy vs lowered Loopty)


def _subst_vars(
    expr: Any,
    var_map: Mapping[str, Any],
    *,
    iname_map: Mapping[str, str] | None = None,
) -> Any:
    """Substitute ``Variable`` nodes and optionally rename ``lp.Reduction`` inames."""
    if not var_map and not iname_map:
        return expr
    import loopy as lp
    import pymbolic.primitives as prim
    from pymbolic.mapper import IdentityMapper

    imap = iname_map or {}

    class _Mapper(IdentityMapper):
        def map_variable(self, node: prim.Variable) -> Any:
            return var_map.get(node.name, node)

        def map_reduction(self, node: lp.Reduction) -> Any:
            inames = (
                tuple(imap.get(n, n) for n in node.inames) if imap else node.inames
            )
            return lp.Reduction(
                node.operation,
                inames,
                self.rec(node.expr),
                allow_simultaneous=node.allow_simultaneous,
            )

    return _Mapper()(expr)


def _rename_vars(expr: Any, mapping: Mapping[str, str]) -> Any:
    if not mapping:
        return expr
    import pymbolic.primitives as prim

    return _subst_vars(
        expr, {k: prim.Variable(v) for k, v in mapping.items()}, iname_map=mapping
    )


def _inline_scalar_temps(
    insns: Sequence[Any], scalar_temp_names: set[str]
) -> list[Any]:
    import loopy as lp

    from loopty.ir.expr import VAR_TYPES

    write_counts: dict[str, int] = {}
    for ins in insns:
        if (
            isinstance(ins, lp.Assignment)
            and isinstance(ins.assignee, VAR_TYPES)
            and ins.assignee.name in scalar_temp_names
        ):
            write_counts[ins.assignee.name] = write_counts.get(ins.assignee.name, 0) + 1

    inlineable = {n for n, c in write_counts.items() if c == 1}
    subs: dict[str, Any] = {}
    out: list[Any] = []
    for ins in insns:
        if not isinstance(ins, lp.Assignment):
            continue
        new_expr = _subst_vars(ins.expression, subs) if subs else ins.expression
        if isinstance(ins.assignee, VAR_TYPES) and ins.assignee.name in inlineable:
            subs[ins.assignee.name] = new_expr
            continue
        out.append(ins.copy(expression=new_expr))
    return out


def _canonicalize_expr(expr: Any) -> Any:
    import loopy as lp
    import loopy.library.reduction as lp_red
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        IF_TYPES,
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, bool):
        return expr
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, float | np.floating):
        val = float(expr)
        return int(val) if (val.is_integer() and abs(val) < (1 << 53)) else val
    if isinstance(expr, VAR_TYPES):
        return ("var", expr.name)
    if isinstance(expr, SUBSCRIPT_TYPES):
        idx = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        c_idx = tuple(_canonicalize_expr(i) for i in idx)
        return ("sub", _canonicalize_expr(expr.aggregate), c_idx)

    if isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
        is_mul = isinstance(expr, PRODUCT_TYPES)
        tag = "prod" if is_mul else "sum"
        flat: list[Any] = []
        const_acc = 1.0 if is_mul else 0.0
        has_float = False
        for ch in expr.children:
            c = _canonicalize_expr(ch)
            if isinstance(c, int | float) and not isinstance(c, bool):
                const_acc = const_acc * c if is_mul else const_acc + c
                has_float |= isinstance(c, float)
            elif isinstance(c, tuple) and c and c[0] == tag:
                flat.extend(c[1])
            else:
                flat.append(c)
        if is_mul and const_acc == 0.0:
            return 0
        ident = 1.0 if is_mul else 0.0
        if const_acc != ident:
            is_int_c = not has_float and const_acc.is_integer()
            flat.append(int(const_acc) if is_int_c else const_acc)
        if not flat:
            return int(ident)
        if len(flat) == 1:
            return flat[0]
        flat.sort(key=repr)
        return (tag, tuple(flat))

    for cls, tag in (
        (prim.Quotient, "div"),
        (prim.FloorDiv, "fdiv"),
        (prim.Remainder, "mod"),
        (prim.Power, "pow"),
    ):
        if isinstance(expr, cls):
            lhs = expr.base if cls is prim.Power else expr.numerator
            rhs = expr.exponent if cls is prim.Power else expr.denominator
            return (tag, _canonicalize_expr(lhs), _canonicalize_expr(rhs))

    if isinstance(expr, COMPARISON_TYPES):
        return (
            "cmp",
            expr.operator,
            _canonicalize_expr(expr.left),
            _canonicalize_expr(expr.right),
        )
    if isinstance(expr, IF_TYPES):
        return (
            "if",
            _canonicalize_expr(expr.condition),
            _canonicalize_expr(expr.then),
            _canonicalize_expr(expr.else_),
        )
    if isinstance(expr, CALL_TYPES):
        fn_obj = expr.function
        while hasattr(fn_obj, "function"):
            fn_obj = fn_obj.function
        fn = fn_obj.name if hasattr(fn_obj, "name") else str(fn_obj)
        return ("call", fn, tuple(_canonicalize_expr(p) for p in expr.parameters))
    if isinstance(expr, lp.Reduction):
        op = expr.operation
        op_tag = next(
            (
                t
                for cls, t in (
                    (lp_red.SumReductionOperation, "sum"),
                    (lp_red.MaxReductionOperation, "max"),
                    (lp_red.MinReductionOperation, "min"),
                    (lp_red.ProductReductionOperation, "prod"),
                )
                if isinstance(op, cls)
            ),
            type(op).__name__,
        )
        ren = {name: f"_r{i}" for i, name in enumerate(expr.inames)}
        body = _canonicalize_expr(_rename_vars(expr.expr, ren))
        return ("red", op_tag, len(expr.inames), body)
    return ("raw", repr(expr))


def _isl_domain_for_inames(
    domains: Sequence[Any],
    ordered_inames: Sequence[str],
    all_params: Sequence[str],
    rename_map: Mapping[str, str] | None = None,
) -> Any:
    import islpy as isl

    from loopty.migrate.loopy_lifter import _as_isl_set, _isl_dim_names

    ren = rename_map or {}
    target_names = [ren.get(n, n) for n in ordered_inames]
    param_list = sorted(set(all_params))
    p_prefix = f"[{', '.join(param_list)}] -> " if param_list else ""
    nonneg = " and ".join(f"{p} >= 0" for p in param_list)
    cond_part = f" : {nonneg}" if nonneg else ""
    acc = isl.Set.read_from_str(
        isl.DEFAULT_CONTEXT, f"{p_prefix}{{ [{', '.join(target_names)}]{cond_part} }}"
    )

    for dom in domains:
        dset = _as_isl_set(dom)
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
        for idx in range(n_set - 1, -1, -1):
            if idx not in keep_indices:
                dset = dset.project_out(isl.dim_type.set, idx, 1)
        aligned = isl.Set.read_from_str(isl.DEFAULT_CONTEXT, str(dset))
        cur_names = _isl_dim_names(aligned, isl.dim_type.set)
        for tname in target_names:
            if tname not in cur_names:
                pos = aligned.dim(isl.dim_type.set)
                aligned = aligned.add_dims(isl.dim_type.set, 1).set_dim_name(
                    isl.dim_type.set, pos, tname
                )
                cur_names.append(tname)
        if cur_names != target_names:
            p_cur = _isl_dim_names(aligned, isl.dim_type.param)
            p_pref = f"[{', '.join(p_cur)}] -> " if p_cur else ""
            src_s, dst_s = ", ".join(cur_names), ", ".join(target_names)
            perm = isl.Map.read_from_str(
                isl.DEFAULT_CONTEXT, f"{p_pref}{{ [{src_s}] -> [{dst_s}] }}"
            )
            aligned = aligned.apply(perm)
            for idx, tname in enumerate(target_names):
                aligned = aligned.set_dim_name(isl.dim_type.set, idx, tname)
        acc_aligned, piece_aligned = isl.align_two(acc, aligned)
        acc = acc_aligned.intersect(piece_aligned)
    return acc.coalesce()


def _check_symbolic_equivalence_loopy(
    legacy_tunit: Any, kern: Any, *, kernel_name: str | None = None
) -> tuple[EquivalenceStatus, str]:
    import islpy as isl
    import loopy as lp

    from loopty.backends.lower import lower
    from loopty.ir.expr import (
        COMPARISON_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.migrate.loopy_lifter import (
        _as_isl_set,
        _collect_reductions,
        _detect_splits,
        _extract_iname_bounds_from_isl,
        _isl_dim_names,
        _toposort_instructions,
        _unsplit_expr,
    )
    from loopty.verify.named import domains_of

    leg_knl = (
        (legacy_tunit[kernel_name] if kernel_name else legacy_tunit.default_entrypoint)
        if isinstance(legacy_tunit, lp.TranslationUnit)
        else legacy_tunit
    )
    cand_knl = lower(kern.term, target="c").default_entrypoint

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
        l_sh, c_sh = getattr(la, "shape", None), getattr(ca, "shape", None)
        if (
            isinstance(l_sh, tuple)
            and isinstance(c_sh, tuple)
            and len(l_sh) != len(c_sh)
        ):
            return (
                "failed",
                f"Rank mismatch on array {name!r}: "
                f"legacy={len(l_sh)}D vs candidate={len(c_sh)}D",
            )
        l_dt = getattr(la.dtype, "numpy_dtype", None)
        c_dt = getattr(ca.dtype, "numpy_dtype", None)
        if l_dt is not None and c_dt is not None and np.dtype(l_dt) != np.dtype(c_dt):
            return (
                "failed",
                f"Dtype mismatch on array {name!r}: legacy={l_dt} vs candidate={c_dt}",
            )

    leg_raw_doms = list(domains_of(leg_knl))
    leg_splits, leg_doms = _detect_splits(
        leg_knl,
        leg_raw_doms,
        _extract_iname_bounds_from_isl(leg_raw_doms, list(leg_knl.inames)),
    )
    cand_doms = list(domains_of(cand_knl))
    smap = {sp.outer: sp.base for sp in leg_splits} | {
        sp.inner: sp.base for sp in leg_splits
    }

    def _scalar_temps(knl: Any) -> set[str]:
        return {
            n
            for n, tv in knl.temporary_variables.items()
            if not getattr(tv, "shape", None)
        }

    leg_insns = _inline_scalar_temps(
        [
            ins.copy(
                assignee=_unsplit_expr(ins.assignee, leg_splits),
                expression=_unsplit_expr(ins.expression, leg_splits),
                within_inames=frozenset(smap.get(n, n) for n in ins.within_inames),
            )
            for ins in _toposort_instructions(leg_knl.instructions)
            if isinstance(ins, lp.Assignment)
        ],
        _scalar_temps(leg_knl),
    )
    cand_insns = _inline_scalar_temps(
        [
            ins
            for ins in _toposort_instructions(cand_knl.instructions)
            if isinstance(ins, lp.Assignment)
        ],
        _scalar_temps(cand_knl),
    )

    def _array_writes(insns: list[Any], arr_names: set[str]) -> dict[str, list[Any]]:
        writes: dict[str, list[Any]] = {}
        for ins in insns:
            if (
                isinstance(ins.assignee, SUBSCRIPT_TYPES)
                and isinstance(ins.assignee.aggregate, VAR_TYPES)
                and ins.assignee.aggregate.name in arr_names
            ):
                writes.setdefault(ins.assignee.aggregate.name, []).append(ins)
        return writes

    leg_writes = _array_writes(leg_insns, set(leg_arrays))
    cand_writes = _array_writes(cand_insns, set(cand_arrays))
    if set(leg_writes) != set(cand_writes):
        return (
            "failed",
            f"Written output arrays differ: legacy={sorted(leg_writes)} vs "
            f"candidate={sorted(cand_writes)}",
        )

    all_params = sorted(
        {
            p
            for d in (*leg_doms, *cand_doms)
            for p in _isl_dim_names(_as_isl_set(d), isl.dim_type.param)
            if p
        }
    )

    def _non_implied_preds(
        preds: Any, ren: Mapping[str, str], domain_set: Any
    ) -> frozenset[Any]:
        kept = []
        for p in preds:
            rp = _rename_vars(p, ren)
            if (
                isinstance(rp, COMPARISON_TYPES)
                and rp.operator in (">", ">=")
                and isinstance(rp.left, VAR_TYPES)
                and isinstance(rp.right, int)
                and domain_set is not None
            ):
                pnames = _isl_dim_names(domain_set, isl.dim_type.param)
                if rp.left.name in pnames:
                    bound = rp.right + 1 if rp.operator == ">" else rp.right
                    req = isl.Set.read_from_str(
                        isl.DEFAULT_CONTEXT,
                        f"[{', '.join(pnames)}] -> {{ : {rp.left.name} >= {bound} }}",
                    )
                    ds_a, req_a = isl.align_two(domain_set.params(), req)
                    if ds_a.is_subset(req_a):
                        continue
            kept.append(_canonicalize_expr(rp))
        return frozenset(kept)

    proved_outputs: list[str] = []
    for arr_name in sorted(leg_writes):
        lw_list, cw_list = leg_writes[arr_name], cand_writes[arr_name]
        if len(lw_list) != 1 or len(cw_list) != 1:
            return (
                "differential_only",
                f"Multi-statement writes to {arr_name!r} "
                f"(legacy={len(lw_list)}, candidate={len(cw_list)}); "
                "deferring to differential verification.",
            )
        lw, cw = lw_list[0], cw_list[0]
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
            return ("failed", f"Assignee subscript arity mismatch on {arr_name!r}.")
        cand_to_leg = {
            ci.name: li.name
            for li, ci in zip(l_idx, c_idx, strict=True)
            if isinstance(li, VAR_TYPES) and isinstance(ci, VAR_TYPES)
        }
        if _canonicalize_expr(lw.assignee) != _canonicalize_expr(
            _rename_vars(cw.assignee, cand_to_leg)
        ):
            return (
                "failed",
                f"Write target mismatch on {arr_name!r}: "
                f"legacy={lw.assignee} vs candidate={cw.assignee}",
            )

        l_reds, c_reds = _collect_reductions(lw.expression), _collect_reductions(
            cw.expression
        )
        if len(l_reds) != len(c_reds):
            return (
                "differential_only",
                f"Reduction structure differs on {arr_name!r}; "
                "deferring to differential verification.",
            )

        ordered_inames = sorted(lw.within_inames)
        cand_mapped = sorted(cand_to_leg.get(n, n) for n in cw.within_inames)
        if ordered_inames != cand_mapped:
            return (
                "differential_only",
                f"Loop nest variables differ for {arr_name!r} "
                f"({ordered_inames} vs {cand_mapped}); deferring to differential.",
            )

        red_support = None
        for lr, cr in zip(l_reds, c_reds, strict=True):
            if len(lr.inames) != len(cr.inames):
                return ("failed", f"Reduction arity mismatch on {arr_name!r}.")
            rmap = {**cand_to_leg, **dict(zip(cr.inames, lr.inames, strict=True))}
            l_rdom = _isl_domain_for_inames(
                leg_doms, [*ordered_inames, *lr.inames], all_params
            )
            c_rdom = _isl_domain_for_inames(
                cand_doms,
                [*sorted(cw.within_inames), *cr.inames],
                all_params,
                rename_map=rmap,
            )
            la_r, ca_r = isl.align_two(l_rdom, c_rdom)
            if not la_r.is_equal(ca_r):
                return ("failed", f"Reduction domain mismatch on {arr_name!r}.")
            p_supp = la_r.params()
            red_support = (
                p_supp if red_support is None else red_support.intersect(p_supp)
            )

        leg_isl = _isl_domain_for_inames(leg_doms, ordered_inames, all_params)
        cand_isl = _isl_domain_for_inames(
            cand_doms, sorted(cw.within_inames), all_params, rename_map=cand_to_leg
        )
        leg_a, cand_a = isl.align_two(leg_isl, cand_isl)
        dom_equal = leg_a.is_equal(cand_a)
        if not dom_equal and red_support is not None:
            leg_r, supp_l = isl.align_two(leg_a, red_support)
            cand_r, supp_c = isl.align_two(cand_a, red_support)
            dom_equal = leg_r.intersect_params(supp_l).is_equal(
                cand_r.intersect_params(supp_c)
            )
        if not dom_equal:
            d1, d2 = leg_a.subtract(cand_a), cand_a.subtract(leg_a)
            witness = (
                f" (e.g. legacy-only point: {d1.sample_point()})"
                if not d1.is_empty()
                else (
                    f" (e.g. candidate-only point: {d2.sample_point()})"
                    if not d2.is_empty()
                    else ""
                )
            )
            return ("failed", f"Iteration domain mismatch for {arr_name!r}{witness}.")

        l_preds = _non_implied_preds(getattr(lw, "predicates", ()), {}, red_support)
        c_preds = _non_implied_preds(
            getattr(cw, "predicates", ()), cand_to_leg, red_support
        )
        if l_preds != c_preds:
            return (
                "differential_only",
                f"Guard predicates differ structurally on {arr_name!r}; "
                "deferring to differential verification.",
            )

        if _canonicalize_expr(lw.expression) != _canonicalize_expr(
            _rename_vars(cw.expression, cand_to_leg)
        ):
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


# {{{ Gate 3: Differential Verification and Legacy Runners


def _default_size_cases(
    size_names: Sequence[str], *, allow_zero: bool = True
) -> list[dict[str, int]]:
    n = len(size_names)
    if n == 0:
        return [{}]
    if n == 1:
        tuples: list[tuple[int, ...]] = [
            (v,) for v in (0, 1, 7, 15, 17, 31, 32, 33, 64)
        ]
    elif n == 2:
        tuples = [
            (0, 0), (1, 1), (1, 7), (7, 1), (7, 15),
            (15, 17), (17, 31), (32, 33), (32, 64),
        ]
    else:
        tuples = [
            (0, 0, 0), (1, 1, 1), (1, 7, 1), (7, 5, 15),
            (15, 9, 17), (17, 13, 31), (32, 16, 33), (32, 32, 64),
        ]
    if not allow_zero:
        tuples = [t for t in tuples if all(v > 0 for v in t)]
    return [{name: t[i % len(t)] for i, name in enumerate(size_names)} for t in tuples]


def _eval_axis_size(axis: Any, sizes: Mapping[str, int]) -> int:
    from loopty.ir.expr import VAR_TYPES

    if isinstance(axis, int | np.integer):
        return int(axis)
    if isinstance(axis, VAR_TYPES):
        return int(sizes[axis.name])
    from loopty.perf.cost_model import _eval_int_expr

    val = _eval_int_expr(axis, sizes)
    if val is None:
        raise ValueError(
            f"Could not evaluate symbolic axis {axis!r} under sizes {sizes}"
        )
    return int(val)


def _needs_positive_inputs(term: Any) -> bool:
    text = repr(term).lower()
    return any(t in text for t in ("sqrt", "log", "log2", "log10", "log1p", "rsqrt"))


def _has_extreme_reduction(term: Any) -> bool:
    text = repr(term)
    if any(t in text for t in ("Extreme(", "reduce_max", "reduce_min")):
        return True
    return any(
        getattr(st, "guard", None) is not None and "> 0" in str(st.guard)
        for st in getattr(term, "stmts", ())
    )


def _make_inputs(
    term: Any, sizes: Mapping[str, int], rng: np.random.Generator, *, positive: bool
) -> dict[str, Any]:
    from loopty.ir.contract import compiled_storage
    from loopty.ir.term import ArrType

    inputs: dict[str, Any] = {}
    for name, typ in term.params:
        if isinstance(typ, ArrType):
            shape = tuple(_eval_axis_size(ax, sizes) for ax in typ.axes)
            dt = compiled_storage(typ.dtype) or np.dtype(np.float64)
            if dt.kind == "f":
                raw = (
                    rng.uniform(0.5, 2.5, size=shape)
                    if positive
                    else rng.standard_normal(shape)
                )
                arr = raw.astype(dt)
            elif dt.kind == "c":
                re_p, im_p = rng.standard_normal(shape), rng.standard_normal(shape)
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
                val = rng.uniform(0.5, 2.0) + 1j * rng.uniform(-1.0, 1.0)
                inputs[name] = dt.type(val)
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

        return cl.CommandQueue(cl.create_some_context(interactive=False))
    except Exception:  # noqa: BLE001
        return None


def _run_candidate_case(
    sched: Any,
    inputs: Mapping[str, Any],
    written: Sequence[str],
    *,
    compiled_runner: Any,
    queue: Any | None,
) -> tuple[dict[str, np.ndarray], float]:
    args_copy = {
        k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inputs.items()
    }
    if sched is not None and sched.target == "opencl" and queue is not None:
        import pyopencl.array as cla

        dev_args = {
            k: (
                cla.to_device(queue, np.ascontiguousarray(v))
                if isinstance(v, np.ndarray)
                else v
            )
            for k, v in args_copy.items()
        }
        queue.finish()
        t0 = time.perf_counter()
        evt = compiled_runner(**dev_args)
        if evt is not None and hasattr(evt, "wait"):
            evt.wait()
        queue.finish()
        elapsed = time.perf_counter() - t0
        return {w: dev_args[w].get(queue=queue) for w in written}, elapsed

    t0 = time.perf_counter()
    compiled_runner(**args_copy)
    return {w: np.asarray(args_copy[w]) for w in written}, time.perf_counter() - t0


def _mangle_c_extremes(kernel: Any, name: str) -> Any:
    if name in ("HUGE_VAL", "HUGE_VALF"):
        import loopy as lp

        dt = np.float64 if name == "HUGE_VAL" else np.float32
        return lp.types.NumpyType(dt), name
    return None


def _prepare_loopy_runner(
    legacy_tunit: Any, *, kernel_name: str | None, queue: Any | None
) -> _RunnerFn:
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
    gpu_tag_types = lp.kernel.data.GroupInameTag | lp.kernel.data.LocalInameTag
    has_gpu_tags = any(
        isinstance(t, gpu_tag_types)
        for iname in knl.inames.values()
        for t in iname.tags
    )
    use_opencl = queue is not None and has_gpu_tags

    if use_opencl:
        tu_cl = lp.set_options(
            tunit.copy(target=lp.PyOpenCLTarget()), return_dict=True
        )
        executor = tu_cl.executor(queue)
    else:
        tu_cpu = tunit
        if has_gpu_tags:
            from loopy.kernel.data import ForceSequentialTag

            new_inames = {
                iname: obj.copy(
                    tags=frozenset(
                        t for t in obj.tags if not isinstance(t, gpu_tag_types)
                    )
                    or frozenset({ForceSequentialTag()})
                )
                for iname, obj in knl.inames.items()
            }
            tu_cpu = tu_cpu.with_kernel(knl.copy(inames=new_inames))
        if any(
            any(
                tok in repr(getattr(ins, "expression", "")).lower()
                for tok in ("maxreductionoperation", "minreductionoperation")
            )
            for ins in knl.instructions
        ):
            tu_cpu = lp.register_symbol_manglers(tu_cpu, [_mangle_c_extremes])
        tu_exec = lp.set_options(
            tu_cpu.copy(target=lp.ExecutableCTarget()), return_dict=True
        )
        executor = tu_exec.executor()

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        kwargs: dict[str, Any] = {}
        for name in arg_names:
            if name in inputs:
                v = inputs[name]
                kwargs[name] = v.copy() if isinstance(v, np.ndarray) else v
            elif name in sizes:
                dt = np.dtype(arg_dtypes.get(name) or np.int32)
                kwargs[name] = dt.type(sizes[name])
        zero_check = any if use_opencl else all
        if zero_check(
            isinstance(kwargs.get(w), np.ndarray) and kwargs[w].size == 0
            for w in written
        ):
            return {w: kwargs[w].copy() for w in written}, 0.0
        if use_opencl:
            queue.finish()
            t0 = time.perf_counter()
            evt, out_dict = executor(queue, **kwargs)
            if evt is not None and hasattr(evt, "wait"):
                evt.wait()
            queue.finish()
            dt_s = time.perf_counter() - t0
            return {w: np.asarray(out_dict[w]) for w in written}, dt_s
        for k, v in list(kwargs.items()):
            if isinstance(v, np.ndarray) and v.size == 0 and k not in written:
                kwargs[k] = np.zeros((1,) * max(v.ndim, 1), dtype=v.dtype)
        t0 = time.perf_counter()
        _evt, out_dict = executor(**kwargs)
        return {w: np.asarray(out_dict[w]) for w in written}, time.perf_counter() - t0

    return _run


def _c_scalar_numpy_dtype(c_type: str) -> np.dtype:
    if c_type == "size_t":
        return np.dtype(np.uint64)
    return np.dtype(C_TYPE_TO_CANONICAL.get(c_type, "int32"))


def _extract_opencl_grid_axes(parsed: Any) -> dict[int, str]:
    grid_vars, grid_bounds, _, _ = extract_grid_and_bounds(parsed.body, "opencl")
    return {gv.axis: grid_bounds[gv.name] for gv in grid_vars if gv.name in grid_bounds}


def _compute_opencl_global_size(
    axis_bounds: Mapping[int, str],
    inputs: Mapping[str, Any],
    sizes: Mapping[str, int],
    written: Sequence[str],
) -> tuple[int, ...]:
    if not axis_bounds:
        first_out = inputs[written[0]]
        return tuple(reversed(first_out.shape)) if first_out.ndim > 0 else (1,)
    gsize: list[int] = []
    for ax in range(max(axis_bounds) + 1):
        b = axis_bounds.get(ax)
        gsize.append(1 if b is None else (int(b) if b.isdigit() else int(sizes[b])))
    return tuple(gsize)


def _extract_c_scalar_val(
    p: Any, inputs: Mapping[str, Any], sizes: Mapping[str, int], kname: str
) -> tuple[np.dtype, Any]:
    dt = _c_scalar_numpy_dtype(p.c_type)
    if p.name in inputs:
        return dt, dt.type(inputs[p.name])
    if p.name in sizes:
        return dt, dt.type(sizes[p.name])
    raise KeyError(f"Missing scalar argument {p.name!r} for OpenCL kernel {kname!r}")


def _marshal_c_args(
    parsed: Any,
    inputs: Mapping[str, Any],
    sizes: Mapping[str, int],
    *,
    make_ptr: Callable[[np.ndarray], tuple[Any, Any]],
    make_scalar: Callable[[np.dtype, Any], Any],
) -> tuple[dict[str, Any], list[Any]]:
    from loopty.ir.contract import stored_array

    bufs: dict[str, Any] = {}
    args: list[Any] = []
    for p in parsed.params:
        if p.is_pointer:
            given = inputs[p.name].copy()
            # The C may name another type than the kernel's, and reads the bytes as it.
            if p.c_type in C_TYPE_TO_CANONICAL:
                given = stored_array(p.name, given, _c_scalar_numpy_dtype(p.c_type))
            buf, arg = make_ptr(np.ascontiguousarray(given))
            bufs[p.name] = buf
            args.append(arg)
        else:
            dt, val = _extract_c_scalar_val(p, inputs, sizes, parsed.name)
            args.append(make_scalar(dt, val))
    return bufs, args


def _prepare_opencl_c_runner(
    source: str, *, kernel_name: str | None, queue: Any
) -> _RunnerFn:
    import pyopencl as cl
    import pyopencl.array as cla

    parsed = parse_c_kernel(source, "opencl", kernel_name=kernel_name)
    axis_bounds = _extract_opencl_grid_axes(parsed)
    cl_kernel = getattr(cl.Program(queue.context, source).build(), parsed.name)

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        global_size = _compute_opencl_global_size(axis_bounds, inputs, sizes, written)
        if any(g <= 0 for g in global_size):
            return {w: inputs[w].copy() for w in written}, 0.0
        dev_bufs, cl_args = _marshal_c_args(
            parsed,
            inputs,
            sizes,
            make_ptr=lambda arr: ((b := cla.to_device(queue, arr)), b.data),
            make_scalar=lambda _dt, val: val,
        )
        queue.finish()
        t0 = time.perf_counter()
        cl_kernel(queue, global_size, None, *cl_args).wait()
        queue.finish()
        elapsed = time.perf_counter() - t0
        return {w: dev_bufs[w].get(queue=queue) for w in written}, elapsed

    return _run


_OPENCL_WG_RE = re.compile(
    r"\b(?:barrier|work_group_barrier|get_local_id|get_local_size|"
    r"get_group_id|get_num_groups|__local|atomic_\w+)\b"
)

_OPENCL_CPU_PREAMBLE = """\
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define __kernel
#define kernel
#define __global
#define global
#define __constant const
#define constant const
#define __private
#define __read_only
#define __write_only
#define restrict __restrict__
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned long ulong;
static size_t _loopty_gid[3] = {0, 0, 0};
static size_t _loopty_gsize[3] = {1, 1, 1};
static inline size_t get_global_id(unsigned int d) {
  return d < 3 ? _loopty_gid[d] : 0;
}
static inline size_t get_global_size(unsigned int d) {
  return d < 3 ? _loopty_gsize[d] : 1;
}
"""


def _ctypes_for_numpy_dtype(dt: np.dtype) -> Any:
    import ctypes

    if dt == np.dtype(np.float64):
        return ctypes.c_double
    if dt == np.dtype(np.float32):
        return ctypes.c_float
    ctype = getattr(ctypes, f"c_{dt.name}", None)
    if ctype is not None and dt.kind in ("i", "u"):
        return ctype
    raise TypeError(f"unsupported scalar dtype {dt} for CPU OpenCL fallback")


def _try_prepare_opencl_c_cpu_runner(
    source: str, *, kernel_name: str | None
) -> _RunnerFn | None:
    import ctypes
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from loopty.backends.toolchain import build_flags

    if _OPENCL_WG_RE.search(source):
        return None
    cc = next((p for n in ("cc", "gcc", "clang") if (p := shutil.which(n))), None)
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
            try:
                ctype = _ctypes_for_numpy_dtype(_c_scalar_numpy_dtype(p.c_type))
            except TypeError:
                return None
            wrapper_params.append(f"{p.c_type} {p.name}")
            call_args.append(p.name)
            argtypes.append(ctype)

    wrapper_params.extend(["size_t _g0", "size_t _g1", "size_t _g2"])
    argtypes.extend([ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t])

    c_code = (
        f"{_OPENCL_CPU_PREAMBLE}\n{source}\n\n"
        f"void _loopty_cl_launch({', '.join(wrapper_params)}) {{\n"
        "  _loopty_gsize[0] = _g0; _loopty_gsize[1] = _g1; _loopty_gsize[2] = _g2;\n"
        "  for (size_t z = 0; z < _g2; ++z) {\n    _loopty_gid[2] = z;\n"
        "    for (size_t y = 0; y < _g1; ++y) {\n      _loopty_gid[1] = y;\n"
        "      for (size_t x = 0; x < _g0; ++x) {\n        _loopty_gid[0] = x;\n"
        f"        {parsed.name}({', '.join(call_args)});\n"
        "      }\n    }\n  }\n}\n"
    )

    tmp_dir = tempfile.TemporaryDirectory(prefix="loopty_ocl_cpu_")
    src_path = Path(tmp_dir.name) / "kernel.c"
    so_path = Path(tmp_dir.name) / "kernel.so"
    src_path.write_text(c_code, encoding="utf-8")
    flags = ["-shared", "-fPIC", "-O2", *build_flags(cc)]
    proc = subprocess.run(
        [cc, *flags, str(src_path), "-o", str(so_path), "-lm"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        tmp_dir.cleanup()
        return None
    try:
        launch_fn = ctypes.CDLL(str(so_path))._loopty_cl_launch
        launch_fn.argtypes = argtypes
        launch_fn.restype = None
    except Exception:  # noqa: BLE001
        tmp_dir.cleanup()
        return None

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        _ = tmp_dir
        global_size = _compute_opencl_global_size(axis_bounds, inputs, sizes, written)
        if any(g <= 0 for g in global_size):
            return {w: inputs[w].copy() for w in written}, 0.0
        host_bufs, c_args = _marshal_c_args(
            parsed,
            inputs,
            sizes,
            make_ptr=lambda arr: (arr, ctypes.c_void_p(arr.ctypes.data)),
            make_scalar=lambda dt, val: _ctypes_for_numpy_dtype(dt)(val.item()),
        )
        g0, g1, g2 = (global_size[i] if i < len(global_size) else 1 for i in range(3))
        t0 = time.perf_counter()
        launch_fn(*c_args, g0, g1, g2)
        return {w: host_bufs[w] for w in written}, time.perf_counter() - t0

    return _run


def _prepare_callable_runner(fn: Callable[..., Any]) -> _RunnerFn:
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    param_names = set(sig.parameters)

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        args_copy = {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in inputs.items()
        }
        call_kw = {
            k: v for k, v in args_copy.items() if accepts_var_kw or k in param_names
        }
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
            if arr.ndim == 0 and inputs[written[0]].shape == (1,):
                arr = arr.reshape((1,))
            return {written[0]: arr}, elapsed
        return {w: np.asarray(args_copy[w]) for w in written}, elapsed

    return _run


def _try_compile_python_source(
    source: str, kernel_name: str | None
) -> Callable[..., Any] | None:
    ns: dict[str, Any] = {"np": np, "numpy": np}
    try:
        import scipy
        import scipy.linalg
        import scipy.special

        ns.update({"scipy": scipy, "special": scipy.special, "linalg": scipy.linalg})
    except Exception:  # noqa: BLE001
        pass
    try:
        exec(compile(source, "<legacy_python>", "exec"), ns)
    except Exception:  # noqa: BLE001
        return None
    if kernel_name and callable(ns.get(kernel_name)):
        return ns[kernel_name]
    skip = {"np", "numpy", "scipy", "special", "linalg"}
    for name, val in ns.items():
        if (
            not name.startswith("_")
            and name not in skip
            and callable(val)
            and getattr(val, "__module__", None) is None
        ):
            return val
    return None


def _try_prepare_julia_runner(source: str, kernel_name: str | None) -> _RunnerFn | None:
    import json
    import shutil
    import subprocess
    import tempfile

    if (julia_bin := shutil.which("julia")) is None:
        return None
    from loopty.migrate.julia_lifter import _extract_julia_function

    try:
        raw_name, params, _, _ = _extract_julia_function(source, kernel_name, [])
    except Exception:  # noqa: BLE001
        return None

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        with tempfile.TemporaryDirectory() as tmpdir:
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
            jl_path = f"{tmpdir}/driver.jl"
            with open(in_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

            arg_exprs = [
                f"arrs[{p.name!r}]"
                if (p.name in inputs and isinstance(inputs[p.name], np.ndarray))
                else (
                    f"scalars[{p.name!r}]"
                    if p.name in inputs
                    else f"Int(sizes[{p.name!r}])"
                )
                for p in params
                if p.name in inputs or p.name in sizes
            ]
            driver = "\n".join(
                [
                    source,
                    "using JSON",
                    f"data = JSON.parsefile({in_path!r})",
                    "arrs = Dict{String, Any}()",
                    'for (k, v) in data["arrays"]',
                    '    sh = Tuple(Int(x) for x in v["shape"])',
                    '    flat = Float64.(v["data"])',
                    "    arrs[k] = length(sh) <= 1 ? flat : "
                    "permutedims(reshape(flat, reverse(sh)...), reverse(1:length(sh)))",
                    "end",
                    'scalars = data["scalars"]',
                    'sizes = data["sizes"]',
                    "t0 = time_ns()",
                    f"ret = {raw_name}({', '.join(arg_exprs)})",
                    "elapsed = (time_ns() - t0) * 1e-9",
                    'out = Dict{String, Any}("elapsed" => elapsed, '
                    '"written" => Dict{String, Any}())',
                    'for w in data["written"]',
                    "    a = haskey(arrs, w) ? arrs[w] : ret",
                    '    out["written"][w] = ndims(a) <= 1 ? collect(vec(a)) : '
                    "collect(vec(permutedims(a, reverse(1:ndims(a)))))",
                    "end",
                    f'open({out_path!r}, "w") do io; JSON.print(io, out); end',
                    "",
                ]
            )
            with open(jl_path, "w", encoding="utf-8") as fh:
                fh.write(driver)
            proc = subprocess.run(
                [julia_bin, jl_path], capture_output=True, text=True, check=False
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

    return _run


def _compare_outputs(
    got_map: Mapping[str, np.ndarray],
    want_map: Mapping[str, np.ndarray],
    sizes: Mapping[str, int],
    *,
    rtol: float | None,
    atol: float | None,
) -> tuple[bool, float, float, int, str | None]:
    max_abs = max_rel = 0.0
    max_ulp = 0

    for name in sorted(want_map):
        got, want = np.asarray(got_map[name]), np.asarray(want_map[name])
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
        g, w = got.astype(common, copy=False), want.astype(common, copy=False)
        if common.kind in ("f", "c"):
            g_nan, w_nan = np.isnan(g), np.isnan(w)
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
            diff = np.where(g_nan & w_nan, 0.0, np.abs(g - w))
            rel = np.where(g_nan & w_nan, 0.0, diff / np.maximum(np.abs(w), 1e-30))
            worst_flat = int(np.argmax(diff))
            cur_abs = float(diff.reshape(-1)[worst_flat])
            cur_rel = float(np.max(rel))
            cur_ulp = _ulp_distance(g, w)
        else:
            diff = np.abs(g.astype(np.int64) - w.astype(np.int64))
            worst_flat = int(np.argmax(diff))
            cur_abs = float(diff.reshape(-1)[worst_flat])
            cur_rel = cur_abs / max(abs(float(w.reshape(-1)[worst_flat])), 1.0)
            cur_ulp = int(cur_abs)
        worst_idx = tuple(int(i) for i in np.unravel_index(worst_flat, diff.shape))

        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)
        max_ulp = max(max_ulp, cur_ulp)
        def_rtol, def_atol = _default_tolerances(common)
        eff_rtol = def_rtol if rtol is None else rtol
        eff_atol = def_atol if atol is None else atol
        ok = (
            bool(np.allclose(g, w, rtol=eff_rtol, atol=eff_atol, equal_nan=True))
            if common.kind in ("f", "c")
            else bool(np.array_equal(g, w))
        )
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


# {{{ Gate 4, candidate/legacy resolution, and public `verify_migration`


def _run_cost_gate(sched: Any, *, device: str) -> dict[str, Any] | None:
    if sched is None or getattr(sched, "target", None) != "opencl":
        return None
    from loopty.perf.cost_model import analyze_schedule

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


def _resolve_candidate(candidate: Any) -> tuple[Any, Any, int, tuple[str, ...]]:
    from loopty.schedule import Schedule

    if isinstance(candidate, MigrationDraft):
        kern, sched = candidate.load()
        return kern, sched, _count_loc(candidate.full_source), candidate.warnings
    if isinstance(candidate, tuple) and len(candidate) == 2:
        kern, sched = candidate
        return kern, sched, _source_loc(kern.fn), ()
    if isinstance(candidate, Schedule):
        return candidate.source, candidate, _source_loc(candidate.source.fn), ()
    return candidate, None, _source_loc(candidate.fn), ()


def _detect_legacy_kind(legacy: Any, source_kind: str | None) -> tuple[str, int]:
    if isinstance(legacy, str):
        kind = source_kind
        if kind is None:
            if "__global__" in legacy:
                kind = "cuda"
            elif "__kernel" in legacy or "kernel void" in legacy:
                kind = "opencl"
            elif any(tok in legacy for tok in ("cdef ", "cpdef ", "cimport ")):
                kind = "cython"
            elif re.search(r"^\s*function\s+\w+!?\s*\(", legacy, re.M):
                kind = "julia"
            elif any(tok in legacy for tok in ("numba", "@njit", "@cuda.jit")):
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
        return source_kind or "python", _source_loc(legacy)
    knl = getattr(legacy, "default_entrypoint", legacy)
    return source_kind or "loopy", _count_loc(str(knl))


def _resolve_legacy_runner(
    legacy: Any,
    *,
    kind: str,
    is_loopy_legacy: bool,
    kernel_name: str | None,
    resolved_name: str,
    reference: Callable[..., Any] | None,
    eff_queue: Any | None,
    warnings: list[str],
) -> _RunnerFn | None:
    if reference is not None:
        return _prepare_callable_runner(reference)
    if is_loopy_legacy:
        return _prepare_loopy_runner(legacy, kernel_name=kernel_name, queue=eff_queue)
    if isinstance(legacy, str) and kind == "opencl":
        if eff_queue is not None:
            return _prepare_opencl_c_runner(
                legacy, kernel_name=kernel_name, queue=eff_queue
            )
        runner = _try_prepare_opencl_c_cpu_runner(legacy, kernel_name=kernel_name)
        if runner is None:
            warnings.append(
                "PyOpenCL/OpenCL device unavailable; skipped live OpenCL C "
                "differential execution."
            )
        return runner
    if isinstance(legacy, str) and kind == "cuda":
        warnings.append(
            "Direct CUDA C execution unavailable on this host; pass "
            "reference=<callable> or legacy=<numpy_fn> for differential verification."
        )
        return None
    if isinstance(legacy, str) and kind == "julia":
        runner = _try_prepare_julia_runner(legacy, kernel_name=resolved_name)
        if runner is not None:
            return runner
        warnings.append(
            "Julia runtime not found on PATH; pass reference=<callable> for "
            "differential verification."
        )
        return None
    py_kinds = ("numpy", "scipy", "jax", "numba", "cython", "python")
    if isinstance(legacy, str) and kind in py_kinds:
        if (fn_ref := _try_compile_python_source(legacy, resolved_name)) is not None:
            return _prepare_callable_runner(fn_ref)
        warnings.append(
            f"Could not execute legacy {kind} source directly in this environment; "
            "pass reference=<callable> for differential verification."
        )
        return None
    return _prepare_callable_runner(legacy) if callable(legacy) else None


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
    """Verify a migrated Loopty kernel/schedule against a legacy implementation."""
    from loopty.schedule import Schedule

    kern, sched, loopty_loc, draft_warnings = _resolve_candidate(candidate)
    kind, legacy_loc = _detect_legacy_kind(legacy, source_kind)
    resolved_name = kernel_name or getattr(kern, "__name__", kern.term.name)
    warnings = list(draft_warnings)

    obligations_summary = _check_formal_obligations(kern, sched)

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

    written = _written_array_names(kern.term)
    differential_passed: bool | None = None
    cases_tested = 0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    max_ulp_err: int | None = None
    failure_witness: str | None = None
    speedup: float | None = None

    need_cl = (isinstance(legacy, str) and kind == "opencl" and reference is None) or (
        sched is not None and sched.target == "opencl"
    )
    eff_queue = _try_get_opencl_queue(queue) if need_cl else queue
    legacy_runner = _resolve_legacy_runner(
        legacy,
        kind=kind,
        is_loopy_legacy=is_loopy_legacy,
        kernel_name=kernel_name,
        resolved_name=resolved_name,
        reference=reference,
        eff_queue=eff_queue,
        warnings=warnings,
    )

    if legacy_runner is not None and written:
        if sched is not None and sched.target == "opencl" and eff_queue is not None:
            exec_sched = sched
            cand_compiled = sched.compiled(eff_queue)
            cand_queue = eff_queue
        else:
            exec_sched = (
                sched
                if (sched is not None and sched.target == "c")
                else Schedule(kern, target="c")
            )
            cand_compiled, cand_queue = exec_sched.compiled(), None

        cases = (
            [dict(c) for c in test_sizes]
            if test_sizes is not None
            else _default_size_cases(
                kern.term.sizes, allow_zero=not _has_extreme_reduction(kern.term)
            )
        )
        rng = np.random.default_rng(seed)
        positive = _needs_positive_inputs(kern.term)

        overall_abs = overall_rel = 0.0
        overall_ulp = 0
        all_ok = True
        last_inputs: dict[str, Any] | None = None
        last_sizes: dict[str, int] | None = None

        def _run_cand(inp: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], float]:
            return _run_candidate_case(
                exec_sched,
                inp,
                written,
                compiled_runner=cand_compiled,
                queue=cand_queue,
            )

        for sizes in cases:
            inputs = _make_inputs(kern.term, sizes, rng, positive=positive)
            want_outs, _ = legacy_runner(inputs, sizes, written)
            got_outs, _ = _run_cand(inputs)
            cases_tested += 1
            ok, c_abs, c_rel, c_ulp, witness = _compare_outputs(
                got_outs, want_outs, sizes, rtol=rtol, atol=atol
            )
            overall_abs = max(overall_abs, c_abs) if math.isfinite(c_abs) else c_abs
            overall_rel = max(overall_rel, c_rel) if math.isfinite(c_rel) else c_rel
            overall_ulp = max(overall_ulp, c_ulp)
            if not ok:
                all_ok, failure_witness = False, witness
                break
            if all(v > 0 for v in sizes.values()):
                last_inputs, last_sizes = inputs, sizes

        differential_passed = all_ok
        max_abs_err, max_rel_err, max_ulp_err = overall_abs, overall_rel, overall_ulp

        if benchmark and all_ok and last_inputs is not None and last_sizes is not None:
            leg_times, cand_times = [], []
            for _ in range(5):
                _, lt = legacy_runner(last_inputs, last_sizes, written)
                _, ct = _run_cand(last_inputs)
                leg_times.append(lt)
                cand_times.append(ct)
            med_cand = float(np.median(cand_times))
            if med_cand > 0:
                speedup = float(np.median(leg_times)) / med_cand

    cost_report = _run_cost_gate(sched, device=device)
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
