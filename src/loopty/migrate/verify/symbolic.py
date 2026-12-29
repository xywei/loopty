"""Symbolic expression canonicalization and ISL domain equivalence checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from loopty.migrate.types import (
    EquivalenceStatus,
)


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


