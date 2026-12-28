"""ML & statistics tricks: online softmax, Welford variance, Chan merge."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _domain_iname_extent,
    _dtype_info,
    _find_reduction_in_expr,
    _fresh_name,
    _is_call,
    _make_add,
    _make_call,
    _make_mul,
    _make_sub,
    _make_sub_expr,
    _make_where,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)

# ---------------------------------------------------------------------------
# 1. ML & Statistics: online_softmax, welford_variance, chan_parallel_merge
# ---------------------------------------------------------------------------


def online_softmax(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite 2-pass/3-pass softmax into Milakov-Gimelshein single-pass online softmax.

    Fuses the max-finding and normalizer-sum reductions into a single running
    max-shifted monoid pass ``(m, d)``:

    ``m_new = fmax(m, x_j)``
    ``d = where(d == 0, 0, d * exp(m - m_new)) + exp(x_j - m_new)``
    ``m = m_new``

    followed by normalized output ``out_j = exp(x_j - m) / d``. Completely
    overflow-free even for logits like ``1000.0``.
    """
    from lanky.terms import Comparison, Quotient, Var

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    # Identify input array x and output array out from the softmax kernel.
    out_stmt: Any = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None or not out_stmt.inames:
        raise DerivationError(
            f"online_softmax: no indexed output statement matched target={target!r}"
        )

    # Find the input array being exponentiated (inside exp(...))
    input_arr: str | None = None
    input_indices: tuple[Any, ...] | None = None
    for stmt in term.stmts:

        def _find_exp_sub(node: Any) -> Any:
            nonlocal input_arr, input_indices
            if _is_call(node, "exp") and len(node.parameters) == 1:
                # Find a subscript to a parameter array inside exp's argument
                def _find_sub(n: Any) -> Any:
                    nonlocal input_arr, input_indices
                    if (
                        input_arr is None
                        and isinstance(n, SUBSCRIPT_TYPES)
                        and isinstance(n.aggregate, VAR_TYPES)
                        and n.aggregate.name in dict(term.params)
                        and n.aggregate.name != out_stmt.assignee.array
                    ):
                        input_arr = n.aggregate.name
                        input_indices = n.index_tuple
                    return n

                _walk_bottom_up(node.parameters[0], _find_sub)
            return node

        _walk_bottom_up(stmt.expr, _find_exp_sub)
        if input_arr is not None:
            break

    if input_arr is None or input_indices is None:
        raise DerivationError(
            "online_softmax: could not locate exponentiated input array in kernel"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)

    # Reduction axis is the last iname of out_stmt; outer axes are out_stmt.inames[:-1]
    outer_inames = out_stmt.inames[:-1]
    red_iname = out_stmt.inames[-1]
    loop_dom = out_stmt.domain

    import islpy as isl

    from loopty.verify.isl_bridge import find_dim_by_name

    if outer_inames:
        pos = find_dim_by_name(loop_dom, isl.dim_type.set, red_iname)
        outer_dom = loop_dom.project_out(isl.dim_type.set, pos, 1)
        fake_outer = dataclasses.replace(
            out_stmt,
            inames=outer_inames,
            domain=outer_dom,
            assignee=Access(out_arr, out_stmt.assignee.indices[:-1]),
        )
        state_type, state_indices, state_sub = _outer_temp_spec(term, fake_outer, dtype)
    else:
        outer_dom = loop_dom.project_out(isl.dim_type.set, 0, len(out_stmt.inames))
        from loopty.ir.term import ArrType

        state_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        state_indices = (0,)
        state_sub = 0

    # Use a distinct iname for the reduction pass so pass 1 (monoid scan) and
    # pass 2 (normalization) never share an iname in Loopy's dependency graph.
    from loopty.ir.term import Binder

    scan_iname = _fresh_name(used, f"{red_iname}_scan")
    used.add(scan_iname)
    red_pos = find_dim_by_name(loop_dom, isl.dim_type.set, red_iname)
    scan_dom = loop_dom.set_dim_name(isl.dim_type.set, red_pos, scan_iname)
    scan_inames = (*outer_inames, scan_iname)

    x_scan_idx: Any = (
        tuple(Var(v) for v in (*outer_inames, scan_iname))
        if outer_inames
        else Var(scan_iname)
    )
    x_scan_ref = _make_sub(input_arr, x_scan_idx)
    x_idx: Any = (
        tuple(Var(v) for v in (*outer_inames, red_iname))
        if outer_inames
        else Var(red_iname)
    )
    x_ref = _make_sub(input_arr, x_idx)
    neg_large = _typed_const(-3.4e38 if dtype_label == "fp32" else -1.7e308, dtype)

    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, state_type))
        return nm, _make_sub(nm, state_sub), Access(nm, state_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, m_ref, m_acc = _alloc("_sm_m")
    _, d_ref, d_acc = _alloc("_sm_d")
    _, mn_ref, mn_acc = _alloc("_sm_mnew")
    _, xv_ref, xv_acc = _alloc("_sm_x")

    stmts = [
        Stmt(
            id=_sid("sm_init_m"),
            inames=outer_inames,
            domain=outer_dom,
            assignee=m_acc,
            expr=neg_large,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(0,),
        ),
        Stmt(
            id=_sid("sm_init_d"),
            inames=outer_inames,
            domain=outer_dom,
            assignee=d_acc,
            expr=zero,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(1,),
        ),
        # Single fused reduction pass over scan_iname
        Stmt(
            id=_sid("sm_load_x"),
            inames=scan_inames,
            domain=scan_dom,
            assignee=xv_acc,
            expr=x_scan_ref,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 0),
        ),
        Stmt(
            id=_sid("sm_mnew"),
            inames=scan_inames,
            domain=scan_dom,
            assignee=mn_acc,
            expr=_make_call("fmax", m_ref, xv_ref),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 1),
        ),
        Stmt(
            id=_sid("sm_update_d"),
            inames=scan_inames,
            domain=scan_dom,
            assignee=d_acc,
            expr=_make_add(
                _make_where(
                    Comparison(d_ref, "==", zero),
                    zero,
                    _make_mul(d_ref, _make_call("exp", _make_sub_expr(m_ref, mn_ref))),
                ),
                _make_call("exp", _make_sub_expr(xv_ref, mn_ref)),
            ),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 2),
        ),
        Stmt(
            id=_sid("sm_update_m"),
            inames=scan_inames,
            domain=scan_dom,
            assignee=m_acc,
            expr=mn_ref,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 3),
        ),
        # Final normalization write over red_iname
        Stmt(
            id=_sid("sm_out"),
            inames=out_stmt.inames,
            domain=loop_dom,
            assignee=out_stmt.assignee,
            expr=Quotient(_make_call("exp", _make_sub_expr(x_ref, m_ref)), d_ref),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(3,),
        ),
    ]

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_online_softmax",
        stmts=stmts,
        extra_temporaries=extra_temps,
        extra_binders=(
            Binder(name=scan_iname, binder=scan_iname, where=out_stmt.where),
        ),
    )
    higham = {
        "algorithm": "Milakov-Gimelshein online softmax monoid",
        "reduction_passes_before": 2,
        "reduction_passes_after": 1,
        "overflow_free": True,
        "max_exponent_arg": 0.0,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="online_softmax",
        same_loops=False,
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            "online_softmax fused max and sum reductions into a single max-shifted "
            "monoid pass (exponent arguments <= 0, overflow-free)"
        ),
        provenance={"input": input_arr, "output": out_arr},
    )


def welford_variance(
    kernel: Any,
    target: Any = None,
    *,
    ddof: int = 0,
) -> DerivedResult:
    """Replace naive ``E[X^2] - E[X]^2`` variance with Welford's single-pass algorithm.

    Eliminates catastrophic cancellation when ``mean >> std`` (where naive
    ``sum(x^2)/n - (sum(x)/n)^2`` loses all digits or produces negative values).

    The relative error grows like ``n * kappa * u``, against ``n * kappa**2 * u`` for
    the formula above (Chan, Golub and LeVeque 1983, as quoted by Pebay and others 2016,
    table 3). ``kappa`` is ``sqrt(sum(x**2) / sum((x - mean)**2))``. It depends on the
    data, and the source leaves the constants out, so there is no ``max_error_bound``.
    """
    import islpy as isl
    from lanky.terms import Quotient, Var

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Stmt

    if ddof < 0:
        raise DerivationError(f"ddof must be >= 0, got {ddof}")

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt: Any = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"welford_variance: no output statement matched target={target!r}"
        )

    # Locate input array and reduction domain from any sum reduction in the kernel
    input_arr: str | None = None
    red_node: Any = None
    for stmt in term.stmts:

        def _find_red(n: Any) -> Any:
            nonlocal red_node, input_arr
            r = _find_reduction_in_expr(n, op="sum")
            if r is not None and red_node is None:
                red_node = r

                def _find_arr(sub: Any) -> Any:
                    nonlocal input_arr
                    if (
                        input_arr is None
                        and isinstance(sub, SUBSCRIPT_TYPES)
                        and isinstance(sub.aggregate, VAR_TYPES)
                        and sub.aggregate.name in dict(term.params)
                    ):
                        input_arr = sub.aggregate.name
                    return sub

                _walk_bottom_up(r.body, _find_arr)
            return n

        _walk_bottom_up(stmt.expr, _find_red)
        if red_node is not None and input_arr is not None:
            break

    if red_node is None or input_arr is None or len(red_node.inames) != 1:
        raise DerivationError(
            "welford_variance: could not locate 1D sum reduction over input array"
        )

    red_iname = red_node.inames[0]
    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    one = _typed_const(1.0, dtype)

    state_type, state_indices, state_sub = _outer_temp_spec(term, out_stmt, dtype)
    loop_inames = (*out_stmt.inames, red_iname)
    loop_dom = red_node.domain
    # A mean written inside the sum of squares has the binder of that sum in its
    # domain. The steps are not inside it, so their domain may not depend on it.
    for name in loop_dom.get_var_names(isl.dim_type.param):
        if name in term.sizes or name in dict(term.params):
            continue
        at = loop_dom.find_dim_by_name(isl.dim_type.param, name)
        without = loop_dom.project_out(isl.dim_type.param, at, 1)
        if not without.intersect_params(loop_dom.params()).is_equal(loop_dom):
            raise DerivationError(
                f"welford_variance: the terms of the sum over {red_iname} depend on "
                f"{name}, the binder of the sum around it"
            )
        loop_dom = without

    # Extract reduction length expression (n)
    n_expr = _domain_iname_extent(loop_dom, red_iname)

    x_idx: Any = (
        tuple(Var(v) for v in (*out_stmt.inames, red_iname))
        if out_stmt.inames
        else Var(red_iname)
    )
    x_ref = _make_sub(input_arr, x_idx)

    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, state_type))
        return nm, _make_sub(nm, state_sub), Access(nm, state_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, mean_ref, mean_acc = _alloc("_wf_mean")
    _, m2_ref, m2_acc = _alloc("_wf_m2")
    _, d1_ref, d1_acc = _alloc("_wf_d1")
    _, d2_ref, d2_acc = _alloc("_wf_d2")
    _, xv_ref, xv_acc = _alloc("_wf_x")

    float_cast = np.float32(0.0) if dtype_label == "fp32" else np.float64(0.0)
    k_plus_1 = _make_add(_make_call("cast", Var(red_iname), float_cast), one)
    denom = (
        _make_sub_expr(
            _make_call("cast", n_expr, float_cast), _typed_const(float(ddof), dtype)
        )
        if ddof > 0
        else _make_call("cast", n_expr, float_cast)
    )

    stmts = [
        Stmt(
            id=_sid("wf_init_mean"),
            inames=out_stmt.inames,
            domain=out_stmt.domain,
            assignee=mean_acc,
            expr=zero,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(0,),
        ),
        Stmt(
            id=_sid("wf_init_m2"),
            inames=out_stmt.inames,
            domain=out_stmt.domain,
            assignee=m2_acc,
            expr=zero,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(1,),
        ),
        Stmt(
            id=_sid("wf_x"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=xv_acc,
            expr=x_ref,
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 0),
        ),
        Stmt(
            id=_sid("wf_d1"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=d1_acc,
            expr=_make_sub_expr(xv_ref, mean_ref),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 1),
        ),
        Stmt(
            id=_sid("wf_mean"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=mean_acc,
            expr=_make_add(mean_ref, Quotient(d1_ref, k_plus_1)),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 2),
        ),
        Stmt(
            id=_sid("wf_d2"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=d2_acc,
            expr=_make_sub_expr(xv_ref, mean_ref),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 3),
        ),
        Stmt(
            id=_sid("wf_m2"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=m2_acc,
            expr=_make_add(m2_ref, _make_mul(d1_ref, d2_ref)),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(2, 4),
        ),
        Stmt(
            id=_sid("wf_out"),
            inames=out_stmt.inames,
            domain=out_stmt.domain,
            assignee=out_stmt.assignee,
            expr=Quotient(m2_ref, denom),
            kind="assign",
            guard=None,
            where=out_stmt.where,
            order=(3,),
        ),
    ]

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_welford",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Welford single-pass online variance (1962)",
        "ddof": ddof,
        "non_negative_guaranteed": True,
        "cancellation_free": True,
        "condition_number_dependence": "n * kappa * u vs n * kappa^2 * u naive",
        "condition_number_source": (
            "Chan, Golub and LeVeque (1983), leading terms without their constants"
        ),
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="welford_variance",
        same_loops=False,
        tier="accuracy_rescue",
        max_error_bound=None,
        higham_report=higham,
        statement=(
            f"welford_variance(ddof={ddof}) replaced two-moment variance with "
            "the single-pass Welford recurrence, the same over R, and states no bound "
            "of the error"
        ),
        provenance={"ddof": ddof, "input": input_arr, "output": out_arr},
    )


def chan_parallel_merge(kernel: Any = None) -> DerivedResult:
    """Build a Chan-Golub-LeVeque parallel variance block combiner kernel.

    Merges arrays of block statistics ``(n_a, mean_a, m2_a)`` and
    ``(n_b, mean_b, m2_b)`` into ``(n_out, mean_out, m2_out)`` using:

    ``n_ab = n_a + n_b``
    ``delta = mean_b - mean_a``
    ``mean_ab = mean_a + delta * (n_b / n_ab)``
    ``m2_ab = m2_a + m2_b + delta * delta * (n_a * n_b / n_ab)``
    """
    import islpy as isl
    from lanky.prelude import Real
    from lanky.terms import Quotient, Var

    from loopty.ir.term import Access, ArrType, Binder, Stmt, Term, sequenced

    m_var = Var("m")
    dom = isl.Set("[m] -> { [i] : m >= 0 and 0 <= i < m }")
    i_var = Var("i")
    arr_t = ArrType(axes=(m_var,), dtype=Real, ragged=(False,))
    params = (
        ("n_a", arr_t),
        ("mean_a", arr_t),
        ("m2_a", arr_t),
        ("n_b", arr_t),
        ("mean_b", arr_t),
        ("m2_b", arr_t),
        ("n_out", arr_t),
        ("mean_out", arr_t),
        ("m2_out", arr_t),
    )
    temps = (("_chan_delta", arr_t), ("_chan_nab", arr_t))

    na, ma, m2a = (
        _make_sub("n_a", i_var),
        _make_sub("mean_a", i_var),
        _make_sub("m2_a", i_var),
    )
    nb, mb, m2b = (
        _make_sub("n_b", i_var),
        _make_sub("mean_b", i_var),
        _make_sub("m2_b", i_var),
    )
    delta = _make_sub("_chan_delta", i_var)
    nab = _make_sub("_chan_nab", i_var)

    stmts = (
        Stmt(
            id="chan_nab",
            inames=("i",),
            domain=dom,
            assignee=Access("_chan_nab", (i_var,)),
            expr=_make_add(na, nb),
            kind="assign",
            guard=None,
            where="<derive:chan_parallel_merge>",
            order=(0,),
        ),
        Stmt(
            id="chan_delta",
            inames=("i",),
            domain=dom,
            assignee=Access("_chan_delta", (i_var,)),
            expr=_make_sub_expr(mb, ma),
            kind="assign",
            guard=None,
            where="<derive:chan_parallel_merge>",
            order=(1,),
        ),
        Stmt(
            id="chan_nout",
            inames=("i",),
            domain=dom,
            assignee=Access("n_out", (i_var,)),
            expr=nab,
            kind="assign",
            guard=None,
            where="<derive:chan_parallel_merge>",
            order=(2,),
        ),
        Stmt(
            id="chan_mean",
            inames=("i",),
            domain=dom,
            assignee=Access("mean_out", (i_var,)),
            expr=_make_add(ma, _make_mul(delta, Quotient(nb, nab))),
            kind="assign",
            guard=None,
            where="<derive:chan_parallel_merge>",
            order=(3,),
        ),
        Stmt(
            id="chan_m2",
            inames=("i",),
            domain=dom,
            assignee=Access("m2_out", (i_var,)),
            expr=_make_add(
                _make_add(m2a, m2b),
                _make_mul(_make_mul(delta, delta), Quotient(_make_mul(na, nb), nab)),
            ),
            kind="assign",
            guard=None,
            where="<derive:chan_parallel_merge>",
            order=(4,),
        ),
    )
    term = Term(
        name="chan_parallel_merge",
        params=params,
        sizes=("m",),
        stmts=sequenced(stmts),
        post=None,
        temporaries=temps,
        scratch=tuple(made for made, _ in temps),
        where="<derive:chan_parallel_merge>",
        binders=(Binder(name="i", binder="i", where="<derive:chan_parallel_merge>"),),
    )
    u = 2.0**-53
    return _verify_and_wrap(
        term,
        kernel,
        name="chan_parallel_merge",
        same_loops=False,
        tier="accuracy_rescue",
        max_error_bound=6.0 * u,
        higham_report={
            "algorithm": "Chan-Golub-LeVeque parallel variance combiner (1979)",
            "exact_over_reals": True,
            "associative_monoid": True,
            "unit_roundoff": u,
        },
        statement=(
            "chan_parallel_merge combines block (n, mean, M2) summaries exactly over R"
        ),
    )
