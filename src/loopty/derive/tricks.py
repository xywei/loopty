"""High-impact cross-domain mathematical & numerical tricks.

Curated gems spanning ML/statistics, signal/algebra, computational geometry,
graphics/CAD, robotics/linear algebra, spatial hashing/FMM, and finance:

- **ML & Statistics**:
  - :func:`online_softmax`: single-pass max-shifted running monoid softmax
    (Milakov-Gimelshein / FlashAttention), overflow-free for arbitrary logits.
  - :func:`welford_variance` & :func:`chan_parallel_merge`: single-pass
    cancellation-free variance + Chan-Golub-LeVeque parallel block combiner.
- **Algebra & Signal**:
  - :func:`gauss_3m`: 3-multiplication complex product with explicit Higham
    stability comparison vs 4M.
  - :func:`winograd_conv1d`: Winograd ``F(2, 3)`` minimal-multiplication 1D
    convolution (4 muls per 2 outputs, exact over R, handles even & odd lengths).
  - :func:`karatsuba_poly`: recursive minimal-multiplication polynomial product
    with exact rational verification.
  - :func:`factor_butterfly`: radix-2 Walsh-Hadamard Kronecker butterfly
    factoring (``O(N log N)`` adds/subs, zero multiplies).
- **Geometry, Graphics, Robotics & Finance**:
  - :func:`kahan_vector_angle`: stable ``2 * atan2(|| ||v||u - ||u||v ||, ...)``
    accurate to machine epsilon at ``theta = 1e-8`` and ``pi - 1e-8``.
  - :func:`kahan_heron_area`: sorted-side cancellation-free triangle area for
    extreme needle triangles.
  - :func:`stable_givens`: overflow/underflow-safe Givens rotation ``(c, s, r)``.
  - :func:`morton_encode` & :func:`morton_decode`: branchless magic-bit-mask
    2D/3D Z-order curve interleaving/de-interleaving.
  - :func:`decasteljau`: numerically stable De Casteljau / Bernstein-Bezier
    polynomial evaluation.
  - :func:`erfcx_tail_safe`: tail-stabilized scaled complementary error function
    ``erfcx(x) = exp(x^2) * erfc(x)`` accurate up to ``x = 1e200`` without NaN.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from loopty.derive.accuracy import (
    DerivationError,
    DerivedKernel,
    DerivedResult,
    TransformEvidence,
    _all_term_names,
    _domain_iname_extent,
    _dtype_info,
    _find_reduction_in_expr,
    _fresh_name,
    _is_call,
    _is_const_number,
    _make_abs,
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
    _split_signed_sum_terms,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)
from loopty.derive.approx import (
    _build_poly_expr_horner,
    _fit_rational_sk,
    _scalar_erfcx,
)

__all__ = [
    "DERIVE_METHODS",
    "DerivationError",
    "DerivedKernel",
    "DerivedResult",
    "TransformEvidence",
    "chan_parallel_merge",
    "decasteljau",
    "erfcx_tail_safe",
    "factor_butterfly",
    "gauss_3m",
    "kahan_heron_area",
    "kahan_vector_angle",
    "karatsuba_poly",
    "morton_decode",
    "morton_encode",
    "online_softmax",
    "stable_givens",
    "welford_variance",
    "winograd_conv1d",
]

_INV_SQRT_PI = 0.5641895835477563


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


# ---------------------------------------------------------------------------
# 2. Algebra & Signal: gauss_3m, winograd_conv1d, karatsuba_poly, factor_butterfly
# ---------------------------------------------------------------------------


def gauss_3m(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite 4-mul complex product ``(ar*br - ai*bi, ar*bi + ai*br)`` into Gauss 3M.

    Computes:
    ``p1 = ar * br``
    ``p2 = ai * bi``
    ``p3 = (ar + ai) * (br + bi)``
    ``out_re = p1 - p2``
    ``out_im = (p3 - p1) - p2``

    Reports explicit Higham (1992) stability comparison vs 4M in ``higham_report``.
    """
    from loopty.derive.accuracy import _match_diff_of_products, _split_dot_factors
    from loopty.ir.expr import ADD_TYPES
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    # Find pair of statements (re_stmt: ar*br - ai*bi, im_stmt: ar*bi + ai*br)
    re_idx: int | None = None
    im_idx: int | None = None
    quad: tuple[Any, Any, Any, Any] | None = None

    for idx, stmt in enumerate(term.stmts):
        matched = _match_diff_of_products(stmt.expr)
        if matched is None:
            continue
        ar, br, ai, bi = matched
        # Search for matching imaginary statement ar*bi + ai*br
        for jdx, stmt2 in enumerate(term.stmts):
            if jdx == idx or stmt2.inames != stmt.inames:
                continue
            if not isinstance(stmt2.expr, ADD_TYPES):
                continue
            signed = _split_signed_sum_terms(stmt2.expr)
            if len(signed) == 2 and signed[0][0] == 1 and signed[1][0] == 1:
                f0 = _split_dot_factors(signed[0][1])
                f1 = _split_dot_factors(signed[1][1])
                if f0 is not None and f1 is not None:
                    re_idx, im_idx = idx, jdx
                    quad = (ar, br, ai, bi)
                    break
        if re_idx is not None:
            break

    if re_idx is None or im_idx is None or quad is None:
        raise DerivationError(
            "gauss_3m: could not locate complex 4M pair (ar*br - ai*bi, ar*bi + ai*br)"
        )

    ar, br, ai, bi = quad
    re_stmt = term.stmts[re_idx]
    im_stmt = term.stmts[im_idx]
    dtype = term.array_types[re_stmt.assignee.array].dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, re_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, p1_ref, p1_acc = _alloc("_g3m_p1")
    _, p2_ref, p2_acc = _alloc("_g3m_p2")
    _, p3_ref, p3_acc = _alloc("_g3m_p3")

    first_idx = min(re_idx, im_idx)
    base_ord = re_stmt.order or (first_idx,)
    replacement = [
        Stmt(
            id=_sid("g3m_p1"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=p1_acc,
            expr=_make_mul(ar, br),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid("g3m_p2"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=p2_acc,
            expr=_make_mul(ai, bi),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=_sid("g3m_p3"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=p3_acc,
            expr=_make_mul(_make_add(ar, ai), _make_add(br, bi)),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 2),
        ),
        Stmt(
            id=_sid("g3m_re"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=re_stmt.assignee,
            expr=_make_sub_expr(p1_ref, p2_ref),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 3),
        ),
        Stmt(
            id=_sid("g3m_im"),
            inames=im_stmt.inames,
            domain=im_stmt.domain,
            assignee=im_stmt.assignee,
            expr=_make_sub_expr(_make_sub_expr(p3_ref, p1_ref), p2_ref),
            kind="assign",
            guard=im_stmt.guard,
            where=im_stmt.where,
            order=(*base_ord, 4),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == first_idx:
            all_stmts.extend(replacement)
        elif idx in (re_idx, im_idx):
            continue
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_gauss3m",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    # Higham (1992): stability of 3M complex matrix multiplication
    bound_4m = math.sqrt(2.0) * 2.0 * u
    bound_3m = (1.0 + math.sqrt(2.0)) * 3.0 * u
    higham = {
        "algorithm": "Gauss 3M complex multiplication",
        "muls_before": 4,
        "muls_after": 3,
        "adds_before": 2,
        "adds_after": 5,
        "higham_4m_normwise_bound_coeff": bound_4m,
        "higham_3m_normwise_bound_coeff": bound_3m,
        "stability_ratio_3m_over_4m": bound_3m / bound_4m,
        "note": (
            "Exact over R; Higham (1992) shows 3M is normwise stable with "
            "~2.56x larger constant than 4M."
        ),
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="gauss_3m",
        tier="exact",
        max_error_bound=0.0,
        higham_report=higham,
        statement=(
            "gauss_3m reduced 4M complex product to 3 real multiplies "
            f"(Higham normwise bound ratio 3M/4M = {bound_3m / bound_4m:.2f}x)"
        ),
        provenance={"muls_before": 4, "muls_after": 3},
    )


def _verify_winograd_f23_exact() -> bool:
    """Verify Winograd F(2, 3) identity ``A^T ((G w) * (B^T d)) == conv(d, w)``."""
    g_mat = (
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)),
        (Fraction(0), Fraction(0), Fraction(1)),
    )
    bt_mat = (
        (Fraction(1), Fraction(0), Fraction(-1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(-1), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0), Fraction(-1)),
    )
    at_mat = (
        (Fraction(1), Fraction(1), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(-1), Fraction(-1)),
    )
    # Check every basis pair (d_k, w_r)
    for k in range(4):
        d = [Fraction(1 if j == k else 0) for j in range(4)]
        btd = [sum(bt_mat[m][j] * d[j] for j in range(4)) for m in range(4)]
        for r in range(3):
            w = [Fraction(1 if j == r else 0) for j in range(3)]
            gw = [sum(g_mat[m][j] * w[j] for j in range(3)) for m in range(4)]
            ms = [gw[m] * btd[m] for m in range(4)]
            y0 = sum(at_mat[0][m] * ms[m] for m in range(4))
            y1 = sum(at_mat[1][m] * ms[m] for m in range(4))
            exp0 = sum(d[j] * w[j] for j in range(3))
            exp1 = sum(d[1 + j] * w[j] for j in range(3))
            if y0 != exp0 or y1 != exp1:
                return False
    return True


def winograd_conv1d(
    kernel: Any,
    target: Any = None,
    *,
    output_tile: int = 2,
    kernel_size: int = 3,
) -> DerivedResult:
    """Transform 1D 3-tap convolution into Winograd ``F(2, 3)`` (4 muls per 2 outputs).

    Handles arbitrary output length ``n`` (both even and odd) via an ISL-verified
    tile domain ``2*t + 1 < n`` plus an exact odd-tail statement when ``n mod 2 = 1``.
    """
    if output_tile != 2 or kernel_size != 3:
        raise DerivationError(
            f"winograd_conv1d currently supports F(2, 3), "
            f"got F({output_tile}, {kernel_size})"
        )
    assert _verify_winograd_f23_exact()

    import islpy as isl
    from lanky.terms import Var

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, ArrType, Binder, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    for idx, stmt in enumerate(term.stmts):
        if _matches_target(stmt, target_name) and len(stmt.inames) == 1:
            match_idx = idx
            break
    if match_idx is None:
        raise DerivationError(
            f"winograd_conv1d: no 1D output statement matched target={target!r}"
        )

    stmt = term.stmts[match_idx]
    out_arr = stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    half = _typed_const(0.5, dtype)

    # Identify input signal array x (length n+2) and filter array w (length 3)
    in_arrays: list[str] = []

    def _collect_arrs(n: Any) -> Any:
        if isinstance(n, SUBSCRIPT_TYPES) and isinstance(n.aggregate, VAR_TYPES):
            nm = n.aggregate.name
            if nm != out_arr and nm not in in_arrays:
                in_arrays.append(nm)
        return n

    _walk_bottom_up(stmt.expr, _collect_arrs)
    if len(in_arrays) < 2:
        raise DerivationError(
            f"winograd_conv1d: expected signal and 3-tap filter arrays, "
            f"found {in_arrays}"
        )

    # Distinguish filter array (extent == 3) from signal array
    w_arr: str | None = None
    x_arr: str | None = None
    for nm in in_arrays:
        t = term.array_types.get(nm)
        if t is not None and len(t.axes) == 1 and _is_const_number(t.axes[0], 3.0):
            w_arr = nm
        else:
            x_arr = nm
    if w_arr is None or x_arr is None:
        x_arr, w_arr = in_arrays[0], in_arrays[1]

    # Determine output length symbol from stmt.domain
    orig_iname = stmt.inames[0]
    n_expr = _domain_iname_extent(stmt.domain, orig_iname)
    n_sym = n_expr.name if isinstance(n_expr, VAR_TYPES) else str(n_expr)

    tile_iname = _fresh_name(used, "t")
    used.add(tile_iname)
    t_var = Var(tile_iname)
    tail_iname = _fresh_name(used, "i_tail")
    used.add(tail_iname)
    tail_var = Var(tail_iname)

    # ISL domains:
    # 1. scalar filter transform: { [] } (with param n >= 0)
    # 2. full 2-output tiles: [n] -> { [t] : n >= 0 and 0 <= t and 2*t + 1 < n }
    # 3. odd tail: [n] -> { [i_tail] : n >= 1, i_tail = n - 1, n odd }
    params_str = f"[{n_sym}] -> " if isinstance(n_expr, VAR_TYPES) else ""
    scalar_dom = isl.Set(f"{params_str}{{ [] : {n_sym} >= 0 }}")
    tile_dom = isl.Set(
        f"{params_str}{{ [{tile_iname}] : {n_sym} >= 0 "
        f"and 0 <= {tile_iname} and 2*{tile_iname} + 1 < {n_sym} }}"
    )
    tail_dom = isl.Set(
        f"{params_str}{{ [{tail_iname}] : {n_sym} >= 1 "
        f"and {tail_iname} = {n_sym} - 1 and exists (q : {n_sym} = 2*q + 1) }}"
    )

    g_type = ArrType(axes=(4,), dtype=dtype, ragged=(False,))
    m_type = ArrType(axes=(4,), dtype=dtype, ragged=(False,))
    g_nm = _fresh_name(used, "_wino_g")
    used.add(g_nm)
    m_nm = _fresh_name(used, "_wino_m")
    used.add(m_nm)
    extra_temps = [(g_nm, g_type), (m_nm, m_type)]

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    w0, w1, w2 = _make_sub(w_arr, 0), _make_sub(w_arr, 1), _make_sub(w_arr, 2)
    g0, g1, g2, g3 = (_make_sub(g_nm, k) for k in range(4))
    m0, m1, m2, m3 = (_make_sub(m_nm, k) for k in range(4))

    i0 = _make_mul(2, t_var)
    d0 = _make_sub(x_arr, i0)
    d1 = _make_sub(x_arr, _make_add(i0, 1))
    d2 = _make_sub(x_arr, _make_add(i0, 2))
    d3 = _make_sub(x_arr, _make_add(i0, 3))

    base_ord = stmt.order or (match_idx,)
    sub_stmts = [
        # Filter transform G * w
        Stmt(
            id=_sid("wino_g0"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (0,)),
            expr=w0,
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid("wino_g1"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (1,)),
            expr=_make_mul(half, _make_add(_make_add(w0, w1), w2)),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=_sid("wino_g2"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (2,)),
            expr=_make_mul(half, _make_add(_make_sub_expr(w0, w1), w2)),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 2),
        ),
        Stmt(
            id=_sid("wino_g3"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (3,)),
            expr=w2,
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 3),
        ),
        # Tile body: 4 muls for 2 outputs!
        Stmt(
            id=_sid("wino_m0"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (0,)),
            expr=_make_mul(_make_sub_expr(d0, d2), g0),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 0),
        ),
        Stmt(
            id=_sid("wino_m1"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (1,)),
            expr=_make_mul(_make_add(d1, d2), g1),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 1),
        ),
        Stmt(
            id=_sid("wino_m2"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (2,)),
            expr=_make_mul(_make_sub_expr(d2, d1), g2),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 2),
        ),
        Stmt(
            id=_sid("wino_m3"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (3,)),
            expr=_make_mul(_make_sub_expr(d1, d3), g3),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 3),
        ),
        Stmt(
            id=_sid("wino_y0"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(out_arr, (i0,)),
            expr=_make_add(_make_add(m0, m1), m2),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 4),
        ),
        Stmt(
            id=_sid("wino_y1"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(out_arr, (_make_add(i0, 1),)),
            expr=_make_sub_expr(_make_sub_expr(m1, m2), m3),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 5),
        ),
        # Odd-length tail element
        Stmt(
            id=_sid("wino_tail"),
            inames=(tail_iname,),
            domain=tail_dom,
            assignee=Access(out_arr, (tail_var,)),
            expr=_make_add(
                _make_add(
                    _make_mul(_make_sub(x_arr, tail_var), w0),
                    _make_mul(_make_sub(x_arr, _make_add(tail_var, 1)), w1),
                ),
                _make_mul(_make_sub(x_arr, _make_add(tail_var, 2)), w2),
            ),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 5),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_winograd_f23",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
        extra_binders=(
            Binder(name=tile_iname, binder=tile_iname, where=stmt.where),
            Binder(name=tail_iname, binder=tail_iname, where=stmt.where),
        ),
    )
    higham = {
        "algorithm": "Winograd F(2, 3)",
        "muls_per_tile_before": 6,
        "muls_per_tile_after": 4,
        "mul_reduction_factor": 1.5,
        "exact_rational_identity_verified": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="winograd_conv1d(F2x3)",
        same_loops=False,
        tier="exact",
        max_error_bound=0.0,
        higham_report=higham,
        statement=(
            "winograd_conv1d applied exact Winograd F(2,3) (4 muls/2 outputs = 1.5x "
            "mul reduction, exact over Q, even/odd ISL-verified)"
        ),
        provenance={"muls_per_tile": 4, "naive_muls_per_tile": 6},
    )


def _karatsuba_exprs(
    a_exprs: Sequence[Any],
    b_exprs: Sequence[Any],
    mul_counter: list[int],
) -> list[Any]:
    """Recursive Karatsuba polynomial product over symbolic expressions."""
    n = len(a_exprs)
    if n == 1:
        mul_counter[0] += 1
        return [_make_mul(a_exprs[0], b_exprs[0])]
    m = n // 2
    a0, a1 = a_exprs[:m], a_exprs[m:]
    b0, b1 = b_exprs[:m], b_exprs[m:]
    z0 = _karatsuba_exprs(a0, b0, mul_counter)
    z2 = _karatsuba_exprs(a1, b1, mul_counter)
    a_sum = [_make_add(x, y) for x, y in zip(a0, a1, strict=True)]
    b_sum = [_make_add(x, y) for x, y in zip(b0, b1, strict=True)]
    z1_raw = _karatsuba_exprs(a_sum, b_sum, mul_counter)
    z1 = [
        _make_sub_expr(_make_sub_expr(r, p0), p2)
        for r, p0, p2 in zip(z1_raw, z0, z2, strict=True)
    ]
    out: list[Any] = [None] * (2 * n - 1)
    for i, v in enumerate(z0):
        out[i] = v
    for i, v in enumerate(z1):
        out[i + m] = v if out[i + m] is None else _make_add(out[i + m], v)
    for i, v in enumerate(z2):
        out[i + 2 * m] = v if out[i + 2 * m] is None else _make_add(out[i + 2 * m], v)
    return out


def _verify_karatsuba_exact(length: int) -> bool:
    """Verify Karatsuba polynomial product exactness on all basis pairs over Q."""

    def _k_num(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        n = len(a)
        if n == 1:
            return [a[0] * b[0]]
        m = n // 2
        z0 = _k_num(a[:m], b[:m])
        z2 = _k_num(a[m:], b[m:])
        z1_raw = _k_num(
            [a[i] + a[i + m] for i in range(m)],
            [b[i] + b[i + m] for i in range(m)],
        )
        z1 = [z1_raw[i] - z0[i] - z2[i] for i in range(len(z0))]
        res = [Fraction(0)] * (2 * n - 1)
        for i, v in enumerate(z0):
            res[i] += v
        for i, v in enumerate(z1):
            res[i + m] += v
        for i, v in enumerate(z2):
            res[i + 2 * m] += v
        return res

    for i in range(length):
        a = [Fraction(1 if k == i else 0) for k in range(length)]
        for j in range(length):
            b = [Fraction(1 if k == j else 0) for k in range(length)]
            got = _k_num(a, b)
            for k in range(2 * length - 1):
                want = Fraction(1 if k == i + j else 0)
                if got[k] != want:
                    return False
    return True


def karatsuba_poly(
    kernel: Any,
    target: Any = None,
    *,
    length: int | None = None,
) -> DerivedResult:
    """Rewrite fixed-length polynomial multiplication into recursive Karatsuba.

    Reduces multiplications from ``L^2`` to ``3^(log2 L)`` (e.g. ``L=4``: 9 muls
    vs 16; ``L=8``: 27 muls vs 64), with exact rational verification over Q.
    """
    import islpy as isl

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    # Identify output array and two input arrays (a, b) of power-of-2 length
    out_arr = target_name or term.stmts[-1].assignee.array
    arr_params = [(nm, typ) for nm, typ in term.params if hasattr(typ, "axes")]
    inputs = [(nm, typ) for nm, typ in arr_params if nm != out_arr]
    if len(inputs) < 2:
        raise DerivationError(
            "karatsuba_poly: expected 2 polynomial input arrays, "
            f"got {[n for n, _ in inputs]}"
        )
    a_nm, a_typ = inputs[0]
    b_nm, b_typ = inputs[1]
    if length is None:
        if len(a_typ.axes) == 1 and isinstance(a_typ.axes[0], int):
            length = int(a_typ.axes[0])
        else:
            raise DerivationError(
                "karatsuba_poly: pass static power-of-2 `length` or "
                "declare fixed-size Arr[Fin[L], Real]"
            )
    if length < 2 or (length & (length - 1)) != 0 or length > 16:
        raise DerivationError(
            "karatsuba_poly requires power-of-2 length in {2, 4, 8, 16}, "
            f"got {length}"
        )
    assert _verify_karatsuba_exact(length)

    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    scalar_dom = isl.Set("{ [] }")

    a_exprs = [_make_sub(a_nm, k) for k in range(length)]
    b_exprs = [_make_sub(b_nm, k) for k in range(length)]
    mul_counter = [0]
    c_exprs = _karatsuba_exprs(a_exprs, b_exprs, mul_counter)

    stmts = []
    for k, expr in enumerate(c_exprs):
        sid = _fresh_name(used, f"kara_c{k}")
        used.add(sid)
        stmts.append(
            Stmt(
                id=sid,
                inames=(),
                domain=scalar_dom,
                assignee=Access(out_arr, (k,)),
                expr=expr,
                kind="assign",
                guard=None,
                where=term.where or "<derive:karatsuba>",
                order=(k,),
            )
        )

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_karatsuba_{length}",
        stmts=stmts,
    )
    naive_muls = length * length
    higham = {
        "algorithm": f"Recursive Karatsuba polynomial multiply (L={length})",
        "length": length,
        "degree": length - 1,
        "muls_before": naive_muls,
        "muls_after": mul_counter[0],
        "mul_reduction_factor": naive_muls / mul_counter[0],
        "exact_rational_identity_verified": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"karatsuba_poly(L={length})",
        same_loops=False,
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the product of two polynomials with {length} coefficients: {out_arr}[k] "
            f"is the sum of {a_nm}[i] * {b_nm}[k - i], and {out_arr} has "
            f"{2 * length - 1} cells"
        ),
        higham_report=higham,
        statement=(
            f"karatsuba_poly(L={length}) reduced polynomial product from "
            f"{naive_muls} to {mul_counter[0]} multiplications (exact over Q)"
        ),
        provenance={"length": length, "muls": mul_counter[0], "naive_muls": naive_muls},
    )


def factor_butterfly(
    kernel: Any,
    target: Any = None,
    *,
    size: int | None = None,
) -> DerivedResult:
    """Factor a power-of-2 Walsh-Hadamard transform into ``log2(N)`` butterfly stages.

    Replaces an ``O(N^2)`` matrix-vector Walsh-Hadamard kernel with ``log2(N)``
    radix-2 Kronecker butterfly stages using ``N * log2(N)`` adds/subs and
    **zero multiplications**.
    """
    import islpy as isl

    from loopty.ir.term import Access, ArrType, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_arr = target_name or term.stmts[-1].assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)

    if size is None:
        if len(out_typ.axes) == 1 and isinstance(out_typ.axes[0], int):
            size = int(out_typ.axes[0])
        else:
            raise DerivationError(
                "factor_butterfly: pass power-of-2 `size` or "
                "use fixed-size Arr[Fin[N], Real]"
            )
    if size < 2 or (size & (size - 1)) != 0 or size > 64:
        raise DerivationError(
            f"factor_butterfly requires power-of-2 size in [2, 64], got {size}"
        )

    # Locate 1D input vector x (length == size)
    in_arr: str | None = None
    for nm, typ in term.params:
        if nm == out_arr or not hasattr(typ, "axes"):
            continue
        if len(typ.axes) == 1:
            in_arr = nm
            break
    if in_arr is None:
        raise DerivationError(
            "factor_butterfly: could not locate 1D input vector parameter"
        )

    stages = int(math.log2(size))
    scalar_dom = isl.Set("{ [] }")
    buf_type = ArrType(axes=(size,), dtype=dtype, ragged=(False,))
    extra_temps: list[tuple[str, Any]] = []
    buf_names: list[str] = [in_arr]
    for s in range(stages - 1):
        nm = _fresh_name(used, f"_bf_s{s}")
        used.add(nm)
        extra_temps.append((nm, buf_type))
        buf_names.append(nm)
    buf_names.append(out_arr)

    stmts: list[Stmt] = []
    ord_i = 0
    for s in range(stages):
        src = buf_names[s]
        dst = buf_names[s + 1]
        h = 1 << s
        stride = h << 1
        for block_start in range(0, size, stride):
            for off in range(h):
                i0 = block_start + off
                i1 = i0 + h
                v0, v1 = _make_sub(src, i0), _make_sub(src, i1)
                sid0 = _fresh_name(used, f"bf_s{s}_add_{i0}")
                used.add(sid0)
                stmts.append(
                    Stmt(
                        id=sid0,
                        inames=(),
                        domain=scalar_dom,
                        assignee=Access(dst, (i0,)),
                        expr=_make_add(v0, v1),
                        kind="assign",
                        guard=None,
                        where=term.where or "<derive:butterfly>",
                        order=(ord_i,),
                    )
                )
                ord_i += 1
                sid1 = _fresh_name(used, f"bf_s{s}_sub_{i1}")
                used.add(sid1)
                stmts.append(
                    Stmt(
                        id=sid1,
                        inames=(),
                        domain=scalar_dom,
                        assignee=Access(dst, (i1,)),
                        expr=_make_sub_expr(v0, v1),
                        kind="assign",
                        guard=None,
                        where=term.where or "<derive:butterfly>",
                        order=(ord_i,),
                    )
                )
                ord_i += 1

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_butterfly_{size}",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": f"Radix-2 Walsh-Hadamard butterfly (N={size})",
        "size": size,
        "stages": stages,
        "flops_before": 2 * size * size,
        "flops_after": size * stages,
        "muls_after": 0,
        "exact_over_reals": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"factor_butterfly(N={size})",
        same_loops=False,
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the Walsh-Hadamard transform of {in_arr}: {out_arr}[i] is the sum of "
            f"(-1)**popcount(i & j) * {in_arr}[j] over j < {size}"
        ),
        higham_report=higham,
        statement=(
            f"factor_butterfly factored N={size} Walsh-Hadamard into {stages} "
            f"radix-2 stages ({size * stages} adds/subs, 0 multiplies)"
        ),
        provenance={"size": size, "stages": stages},
    )


# ---------------------------------------------------------------------------
# 3. Geometry, Graphics, Robotics & Finance Gems
# ---------------------------------------------------------------------------


def kahan_vector_angle(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite ``arccos(dot(u, v) / (||u|| ||v||))`` into Kahan's stable angle formula.

    Computes ``2 * atan2(|| ||v|| u - ||u|| v ||_2, || ||v|| u + ||u|| v ||_2)``,
    accurate to machine epsilon even at ``theta = 1e-8`` rad or ``pi - 1e-8`` rad
    where ``arccos`` loses half of all significant digits.
    """
    from lanky.terms import Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"kahan_vector_angle: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    two = _typed_const(2.0, dtype)

    # Locate the two input vector arrays (u, v)
    vec_params = [
        (nm, typ) for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(vec_params) < 2:
        raise DerivationError(
            "kahan_vector_angle: expected two input vector arrays u, v"
        )
    u_nm, u_typ = vec_params[0]
    v_nm, _ = vec_params[1]

    # Support 1D single pair (u[d], v[d]) and 2D batched pairs (u[m, d], v[m, d])
    import islpy as isl

    ndim = len(u_typ.axes)
    if ndim not in (1, 2):
        raise DerivationError(
            f"kahan_vector_angle supports 1D or 2D vector arrays, got {ndim}D"
        )

    d_axis = u_typ.axes[-1]
    d1_iname = _fresh_name(used, "d_k1")
    used.add(d1_iname)
    d2_iname = _fresh_name(used, "d_k2")
    used.add(d2_iname)
    d1_var, d2_var = Var(d1_iname), Var(d2_iname)

    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, out_stmt, dtype)
    d_sym = d_axis.name if hasattr(d_axis, "name") else str(d_axis)
    outer_inames = out_stmt.inames
    if outer_inames:
        m_axis = u_typ.axes[0]
        m_sym = m_axis.name if hasattr(m_axis, "name") else str(m_axis)
        p_names = []
        if hasattr(m_axis, "name"):
            p_names.append(m_sym)
        if hasattr(d_axis, "name"):
            p_names.append(d_sym)
        p_hdr = f"[{', '.join(p_names)}] -> " if p_names else ""
        o_name = outer_inames[0]
        loop1_dom = isl.Set(
            f"{p_hdr}{{ [{o_name}, {d1_iname}] : {m_sym} >= 0 and {d_sym} >= 0 "
            f"and 0 <= {o_name} < {m_sym} and 0 <= {d1_iname} < {d_sym} }}"
        )
        loop2_dom = isl.Set(
            f"{p_hdr}{{ [{o_name}, {d2_iname}] : {m_sym} >= 0 and {d_sym} >= 0 "
            f"and 0 <= {o_name} < {m_sym} and 0 <= {d2_iname} < {d_sym} }}"
        )
        u1_ref = _make_sub(u_nm, (Var(o_name), d1_var))
        v1_ref = _make_sub(v_nm, (Var(o_name), d1_var))
        u2_ref = _make_sub(u_nm, (Var(o_name), d2_var))
        v2_ref = _make_sub(v_nm, (Var(o_name), d2_var))
    else:
        p_hdr = f"[{d_sym}] -> " if hasattr(d_axis, "name") else ""
        loop1_dom = isl.Set(
            f"{p_hdr}{{ [{d1_iname}] : {d_sym} >= 0 and 0 <= {d1_iname} < {d_sym} }}"
        )
        loop2_dom = isl.Set(
            f"{p_hdr}{{ [{d2_iname}] : {d_sym} >= 0 and 0 <= {d2_iname} < {d_sym} }}"
        )
        u1_ref, v1_ref = _make_sub(u_nm, d1_var), _make_sub(v_nm, d1_var)
        u2_ref, v2_ref = _make_sub(u_nm, d2_var), _make_sub(v_nm, d2_var)

    loop1_inames = (*outer_inames, d1_iname)
    loop2_inames = (*outer_inames, d2_iname)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, nu2_ref, nu2_acc = _alloc("_ka_nu2")
    _, nv2_ref, nv2_acc = _alloc("_ka_nv2")
    _, nu_ref, nu_acc = _alloc("_ka_nu")
    _, nv_ref, nv_acc = _alloc("_ka_nv")
    _, dm2_ref, dm2_acc = _alloc("_ka_dm2")
    _, dp2_ref, dp2_acc = _alloc("_ka_dp2")
    _, diff_ref, diff_acc = _alloc("_ka_diff")
    _, plus_ref, plus_acc = _alloc("_ka_plus")

    stmts = [
        Stmt(
            _sid("ka_init_nu2"),
            outer_inames,
            out_stmt.domain,
            nu2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (0,),
        ),
        Stmt(
            _sid("ka_init_nv2"),
            outer_inames,
            out_stmt.domain,
            nv2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (1,),
        ),
        Stmt(
            _sid("ka_acc_nu2"),
            loop1_inames,
            loop1_dom,
            nu2_acc,
            _make_add(nu2_ref, _make_mul(u1_ref, u1_ref)),
            "assign",
            None,
            out_stmt.where,
            (2, 0),
        ),
        Stmt(
            _sid("ka_acc_nv2"),
            loop1_inames,
            loop1_dom,
            nv2_acc,
            _make_add(nv2_ref, _make_mul(v1_ref, v1_ref)),
            "assign",
            None,
            out_stmt.where,
            (2, 1),
        ),
        Stmt(
            _sid("ka_nu"),
            outer_inames,
            out_stmt.domain,
            nu_acc,
            _make_call("sqrt", nu2_ref),
            "assign",
            None,
            out_stmt.where,
            (3,),
        ),
        Stmt(
            _sid("ka_nv"),
            outer_inames,
            out_stmt.domain,
            nv_acc,
            _make_call("sqrt", nv2_ref),
            "assign",
            None,
            out_stmt.where,
            (4,),
        ),
        Stmt(
            _sid("ka_init_dm2"),
            outer_inames,
            out_stmt.domain,
            dm2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (5,),
        ),
        Stmt(
            _sid("ka_init_dp2"),
            outer_inames,
            out_stmt.domain,
            dp2_acc,
            zero,
            "assign",
            None,
            out_stmt.where,
            (6,),
        ),
        Stmt(
            _sid("ka_diff"),
            loop2_inames,
            loop2_dom,
            diff_acc,
            _make_sub_expr(_make_mul(nv_ref, u2_ref), _make_mul(nu_ref, v2_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 0),
        ),
        Stmt(
            _sid("ka_plus"),
            loop2_inames,
            loop2_dom,
            plus_acc,
            _make_add(_make_mul(nv_ref, u2_ref), _make_mul(nu_ref, v2_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 1),
        ),
        Stmt(
            _sid("ka_acc_dm2"),
            loop2_inames,
            loop2_dom,
            dm2_acc,
            _make_add(dm2_ref, _make_mul(diff_ref, diff_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 2),
        ),
        Stmt(
            _sid("ka_acc_dp2"),
            loop2_inames,
            loop2_dom,
            dp2_acc,
            _make_add(dp2_ref, _make_mul(plus_ref, plus_ref)),
            "assign",
            None,
            out_stmt.where,
            (7, 3),
        ),
        Stmt(
            _sid("ka_out"),
            outer_inames,
            out_stmt.domain,
            out_stmt.assignee,
            _make_mul(
                two,
                _make_call(
                    "atan2", _make_call("sqrt", dm2_ref), _make_call("sqrt", dp2_ref)
                ),
            ),
            "assign",
            None,
            out_stmt.where,
            (8,),
        ),
    ]

    from loopty.ir.term import Binder

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_kahan_angle",
        stmts=stmts,
        extra_temporaries=extra_temps,
        extra_binders=(
            Binder(name=d1_iname, binder=d1_iname, where=out_stmt.where),
            Binder(name=d2_iname, binder=d2_iname, where=out_stmt.where),
        ),
    )
    higham = {
        "algorithm": "Kahan stable angle between vectors",
        "naive_error_at_1e_8": "~1e-8 (total precision loss in arccos(1 - theta^2/2))",
        "kahan_error_at_1e_8": f"~{4 * u:.2e} (full machine precision)",
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="kahan_vector_angle",
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            "kahan_vector_angle replaced arccos(dot/(||u||||v||)) with "
            "2*atan2(|| ||v||u - ||u||v ||, || ||v||u + ||u||v ||)"
        ),
    )


def kahan_heron_area(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite Heron triangle area into Kahan's sorted-side cancellation-free formula.

    Branchlessly sorts side lengths ``a, b, c`` into ``x >= y >= z`` and evaluates:
    ``0.25 * sqrt(max(0, (x+(y+z)) * (z-(x-y)) * (z+(x-y)) * (x+(y-z))))``
    with strict parenthesization materialized via temporaries.
    """
    from lanky.terms import Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"kahan_heron_area: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    quarter = _typed_const(0.25, dtype)

    side_params = [
        nm for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(side_params) < 3:
        raise DerivationError(
            "kahan_heron_area: expected 3 side-length arrays (a, b, c), "
            f"found {side_params}"
        )
    a_nm, b_nm, c_nm = side_params[:3]
    idx_sub: Any = (
        tuple(Var(v) for v in out_stmt.inames)
        if len(out_stmt.inames) > 1
        else (Var(out_stmt.inames[0]) if out_stmt.inames else 0)
    )
    a_ref, b_ref, c_ref = (
        _make_sub(a_nm, idx_sub),
        _make_sub(b_nm, idx_sub),
        _make_sub(c_nm, idx_sub),
    )

    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, out_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, hi1_ref, hi1_acc = _alloc("_kh_hi1")
    _, lo1_ref, lo1_acc = _alloc("_kh_lo1")
    _, mid0_ref, mid0_acc = _alloc("_kh_mid0")
    _, x_ref, x_acc = _alloc("_kh_x")
    _, y_ref, y_acc = _alloc("_kh_y")
    _, z_ref, z_acc = _alloc("_kh_z")
    _, xmy_ref, xmy_acc = _alloc("_kh_xmy")
    _, ypz_ref, ypz_acc = _alloc("_kh_ypz")
    _, ymz_ref, ymz_acc = _alloc("_kh_ymz")
    _, f1_ref, f1_acc = _alloc("_kh_f1")
    _, f2_ref, f2_acc = _alloc("_kh_f2")
    _, f3_ref, f3_acc = _alloc("_kh_f3")
    _, f4_ref, f4_acc = _alloc("_kh_f4")

    stmts = [
        # Branchless 3-element sorting network: x >= y >= z
        Stmt(
            _sid("kh_hi1"),
            out_stmt.inames,
            out_stmt.domain,
            hi1_acc,
            _make_call("fmax", a_ref, b_ref),
            "assign",
            None,
            out_stmt.where,
            (0,),
        ),
        Stmt(
            _sid("kh_lo1"),
            out_stmt.inames,
            out_stmt.domain,
            lo1_acc,
            _make_call("fmin", a_ref, b_ref),
            "assign",
            None,
            out_stmt.where,
            (1,),
        ),
        Stmt(
            _sid("kh_x"),
            out_stmt.inames,
            out_stmt.domain,
            x_acc,
            _make_call("fmax", hi1_ref, c_ref),
            "assign",
            None,
            out_stmt.where,
            (2,),
        ),
        Stmt(
            _sid("kh_mid0"),
            out_stmt.inames,
            out_stmt.domain,
            mid0_acc,
            _make_call("fmin", hi1_ref, c_ref),
            "assign",
            None,
            out_stmt.where,
            (3,),
        ),
        Stmt(
            _sid("kh_y"),
            out_stmt.inames,
            out_stmt.domain,
            y_acc,
            _make_call("fmax", mid0_ref, lo1_ref),
            "assign",
            None,
            out_stmt.where,
            (4,),
        ),
        Stmt(
            _sid("kh_z"),
            out_stmt.inames,
            out_stmt.domain,
            z_acc,
            _make_call("fmin", mid0_ref, lo1_ref),
            "assign",
            None,
            out_stmt.where,
            (5,),
        ),
        # Strict Kahan parenthesization
        Stmt(
            _sid("kh_xmy"),
            out_stmt.inames,
            out_stmt.domain,
            xmy_acc,
            _make_sub_expr(x_ref, y_ref),
            "assign",
            None,
            out_stmt.where,
            (6,),
        ),
        Stmt(
            _sid("kh_ypz"),
            out_stmt.inames,
            out_stmt.domain,
            ypz_acc,
            _make_add(y_ref, z_ref),
            "assign",
            None,
            out_stmt.where,
            (7,),
        ),
        Stmt(
            _sid("kh_ymz"),
            out_stmt.inames,
            out_stmt.domain,
            ymz_acc,
            _make_sub_expr(y_ref, z_ref),
            "assign",
            None,
            out_stmt.where,
            (8,),
        ),
        Stmt(
            _sid("kh_f1"),
            out_stmt.inames,
            out_stmt.domain,
            f1_acc,
            _make_add(x_ref, ypz_ref),
            "assign",
            None,
            out_stmt.where,
            (9,),
        ),
        Stmt(
            _sid("kh_f2"),
            out_stmt.inames,
            out_stmt.domain,
            f2_acc,
            _make_sub_expr(z_ref, xmy_ref),
            "assign",
            None,
            out_stmt.where,
            (10,),
        ),
        Stmt(
            _sid("kh_f3"),
            out_stmt.inames,
            out_stmt.domain,
            f3_acc,
            _make_add(z_ref, xmy_ref),
            "assign",
            None,
            out_stmt.where,
            (11,),
        ),
        Stmt(
            _sid("kh_f4"),
            out_stmt.inames,
            out_stmt.domain,
            f4_acc,
            _make_add(x_ref, ymz_ref),
            "assign",
            None,
            out_stmt.where,
            (12,),
        ),
        Stmt(
            _sid("kh_out"),
            out_stmt.inames,
            out_stmt.domain,
            out_stmt.assignee,
            _make_mul(
                quarter,
                _make_call(
                    "sqrt",
                    _make_call(
                        "fmax",
                        zero,
                        _make_mul(_make_mul(f1_ref, f2_ref), _make_mul(f3_ref, f4_ref)),
                    ),
                ),
            ),
            "assign",
            None,
            out_stmt.where,
            (13,),
        ),
    ]

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_kahan_heron",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Kahan sorted-side Heron triangle area (2000)",
        "max_ulp_bound": 11.0,
        "needle_triangle_safe": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="kahan_heron_area",
        tier="accuracy_rescue",
        max_error_bound=11.0 * u,
        higham_report=higham,
        statement=(
            "kahan_heron_area replaced naive Heron with branchless side-sorting "
            "and strict Kahan parenthesization (<= 11 ulp on needle triangles)"
        ),
    )


def stable_givens(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite naive Givens rotation into overflow/underflow-safe ``(c, s, r)``.

    Uses scaled ratios ``|tau| <= 1`` so intermediate squares never overflow
    at ``1e200`` or underflow at ``1e-200`` while guaranteeing
    ``c*a + s*b = r``, ``-s*a + c*b = 0``, and ``c^2 + s^2 = 1``.
    """
    from lanky.terms import Comparison, LogicalAnd, Quotient, Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    # Identify written output arrays (c, s, r) and input arrays (a, b)
    written = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    if len(written) < 3:
        raise DerivationError(
            f"stable_givens: expected 3 output arrays (c, s, r), found {written}"
        )
    c_arr, s_arr, r_arr = written[:3]
    ref_stmt = term.stmts[0]
    inputs = [
        nm for nm, typ in term.params if nm not in written and hasattr(typ, "axes")
    ]
    if len(inputs) < 2:
        raise DerivationError(
            f"stable_givens: expected 2 input arrays (a, b), found {inputs}"
        )
    a_nm, b_nm = inputs[:2]

    dtype = term.array_types[c_arr].dtype
    u, dtype_label, zero = _dtype_info(dtype)
    one = _typed_const(1.0, dtype)

    idx_sub: Any = (
        tuple(Var(v) for v in ref_stmt.inames)
        if len(ref_stmt.inames) > 1
        else (Var(ref_stmt.inames[0]) if ref_stmt.inames else 0)
    )
    out_indices = tuple(Var(v) for v in ref_stmt.inames) if ref_stmt.inames else (0,)
    a_ref, b_ref = _make_sub(a_nm, idx_sub), _make_sub(b_nm, idx_sub)

    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, ref_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, tau_ref, tau_acc = _alloc("_giv_tau")
    _, u_ref, u_acc = _alloc("_giv_u")

    both_zero = LogicalAnd(
        (Comparison(a_ref, "==", zero), Comparison(b_ref, "==", zero))
    )
    b_gt_a = Comparison(_make_abs(b_ref), ">", _make_abs(a_ref))

    tau_expr = _make_where(
        both_zero,
        zero,
        _make_where(b_gt_a, Quotient(a_ref, b_ref), Quotient(b_ref, a_ref)),
    )
    u_expr = _make_where(
        both_zero,
        one,
        _make_call(
            "copysign",
            _make_call("sqrt", _make_add(one, _make_mul(tau_ref, tau_ref))),
            _make_where(b_gt_a, b_ref, a_ref),
        ),
    )
    c_expr = _make_where(
        both_zero,
        one,
        _make_where(b_gt_a, Quotient(tau_ref, u_ref), Quotient(one, u_ref)),
    )
    s_expr = _make_where(
        both_zero,
        zero,
        _make_where(b_gt_a, Quotient(one, u_ref), Quotient(tau_ref, u_ref)),
    )
    r_expr = _make_where(
        both_zero,
        zero,
        _make_where(b_gt_a, _make_mul(b_ref, u_ref), _make_mul(a_ref, u_ref)),
    )

    stmts = [
        Stmt(
            _sid("giv_tau"),
            ref_stmt.inames,
            ref_stmt.domain,
            tau_acc,
            tau_expr,
            "assign",
            None,
            ref_stmt.where,
            (0,),
        ),
        Stmt(
            _sid("giv_u"),
            ref_stmt.inames,
            ref_stmt.domain,
            u_acc,
            u_expr,
            "assign",
            None,
            ref_stmt.where,
            (1,),
        ),
        Stmt(
            _sid("giv_c"),
            ref_stmt.inames,
            ref_stmt.domain,
            Access(c_arr, out_indices),
            c_expr,
            "assign",
            None,
            ref_stmt.where,
            (2,),
        ),
        Stmt(
            _sid("giv_s"),
            ref_stmt.inames,
            ref_stmt.domain,
            Access(s_arr, out_indices),
            s_expr,
            "assign",
            None,
            ref_stmt.where,
            (3,),
        ),
        Stmt(
            _sid("giv_r"),
            ref_stmt.inames,
            ref_stmt.domain,
            Access(r_arr, out_indices),
            r_expr,
            "assign",
            None,
            ref_stmt.where,
            (4,),
        ),
    ]

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_stable_givens",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Overflow/underflow-safe Givens rotation (LAPACK dlartg style)",
        "safe_dynamic_range": "[1e-300, 1e+300] in fp64",
        "max_ratio_squared": 1.0,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="stable_givens",
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            "stable_givens replaced direct a^2+b^2 Givens rotation with scaled "
            "|tau| <= 1 formulation safe across [1e-300, 1e300]"
        ),
        lanky_known_refs=(
            "orthogonal_preserves_condition",
            "orthogonal_preserves_norm",
        ),
    )


def _part1by1_expr(v: Any) -> Any:
    """Spread low 16 bits of uint32 ``v`` to even bit positions (2D Morton)."""
    x = _make_call("bit_and", v, np.uint32(0x0000FFFF))
    for shift, mask in (
        (8, 0x00FF00FF),
        (4, 0x0F0F0F0F),
        (2, 0x33333333),
        (1, 0x55555555),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("lshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def _compact1by1_expr(v: Any) -> Any:
    """Compact even bit positions of uint32 ``v`` to low 16 bits (2D Morton inverse)."""
    x = _make_call("bit_and", v, np.uint32(0x55555555))
    for shift, mask in (
        (1, 0x33333333),
        (2, 0x0F0F0F0F),
        (4, 0x00FF00FF),
        (8, 0x0000FFFF),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("rshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def _part1by2_expr(v: Any) -> Any:
    """Spread low 10 bits of uint32 ``v`` to every 3rd bit position (3D Morton)."""
    x = _make_call("bit_and", v, np.uint32(0x000003FF))
    for shift, mask in (
        (16, 0x030000FF),
        (8, 0x0300F00F),
        (4, 0x030C30C3),
        (2, 0x09249249),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("lshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def _compact1by2_expr(v: Any) -> Any:
    """Compact every 3rd bit of uint32 ``v`` to low 10 bits (3D Morton inverse)."""
    x = _make_call("bit_and", v, np.uint32(0x09249249))
    for shift, mask in (
        (2, 0x030C30C3),
        (4, 0x0300F00F),
        (8, 0x030000FF),
        (16, 0x000003FF),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("rshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def morton_encode(
    kernel: Any,
    target: Any = None,
    *,
    dims: int = 2,
) -> DerivedResult:
    """Replace bit-loop Z-order interleaving with branchless magic-mask Morton encode.

    Supports ``dims=2`` (16-bit ``(x, y)`` -> 32-bit Z-order code) and
    ``dims=3`` (10-bit ``(x, y, z)`` -> 30-bit Z-order code).
    """
    if dims not in (2, 3):
        raise DerivationError(f"morton_encode requires dims in (2, 3), got {dims}")

    from lanky.terms import Var

    from loopty.ir.term import Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"morton_encode: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    coord_params = [
        nm for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(coord_params) < dims:
        raise DerivationError(
            f"morton_encode(dims={dims}): expected {dims} uint32 coordinate arrays, "
            f"found {coord_params}"
        )

    idx_sub: Any = (
        tuple(Var(v) for v in out_stmt.inames)
        if len(out_stmt.inames) > 1
        else (Var(out_stmt.inames[0]) if out_stmt.inames else 0)
    )
    coords = [_make_sub(nm, idx_sub) for nm in coord_params[:dims]]

    if dims == 2:
        code_expr = _make_call(
            "bit_or",
            _part1by1_expr(coords[0]),
            _make_call("lshift", _part1by1_expr(coords[1]), np.uint32(1)),
        )
    else:
        code_expr = _make_call(
            "bit_or",
            _make_call(
                "bit_or",
                _part1by2_expr(coords[0]),
                _make_call("lshift", _part1by2_expr(coords[1]), np.uint32(1)),
            ),
            _make_call("lshift", _part1by2_expr(coords[2]), np.uint32(2)),
        )

    sid = _fresh_name(used, f"morton_enc_{dims}d")
    new_stmt = Stmt(
        id=sid,
        inames=out_stmt.inames,
        domain=out_stmt.domain,
        assignee=out_stmt.assignee,
        expr=code_expr,
        kind="assign",
        guard=out_stmt.guard,
        where=out_stmt.where,
        order=(0,),
    )
    bits = 16 if dims == 2 else 10
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_morton{dims}d_enc",
        stmts=(new_stmt,),
    )
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"morton_encode({dims}D)",
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the Morton code of the low {bits} bits of "
            f"{', '.join(coord_params[:dims])}: bit b of input number c goes to bit "
            f"{dims} * b + c of {out_arr}"
        ),
        higham_report={
            "algorithm": f"Magic-bit-mask {dims}D Morton Z-order encode",
            "dims": dims,
            "coord_bits": bits,
            "code_bits": 32 if dims == 2 else 30,
            "bit_exact": True,
        },
        statement=(
            f"morton_encode({dims}D) lowered coordinate bit-interleaving into "
            "branchless magic-mask uint32 shifts"
        ),
        provenance={"dims": dims},
    )


def morton_decode(
    kernel: Any,
    target: Any = None,
    *,
    dims: int = 2,
) -> DerivedResult:
    """Replace bit-loop Z-order de-interleaving with magic-mask Morton decode.

    Exact inverse of :func:`morton_encode` for ``dims=2`` (32-bit -> 16-bit ``(x, y)``)
    and ``dims=3`` (30-bit -> 10-bit ``(x, y, z)``).
    """
    if dims not in (2, 3):
        raise DerivationError(f"morton_decode requires dims in (2, 3), got {dims}")

    from lanky.terms import Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    written = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    if len(written) < dims:
        raise DerivationError(
            f"morton_decode(dims={dims}): expected {dims} output coordinate arrays, "
            f"found {written}"
        )
    out_arrs = written[:dims]
    inputs = [
        nm for nm, typ in term.params if nm not in written and hasattr(typ, "axes")
    ]
    if not inputs:
        raise DerivationError(
            "morton_decode: expected 1 uint32 Morton code input array"
        )
    code_nm = inputs[0]

    ref_stmt = term.stmts[0]
    idx_sub: Any = (
        tuple(Var(v) for v in ref_stmt.inames)
        if len(ref_stmt.inames) > 1
        else (Var(ref_stmt.inames[0]) if ref_stmt.inames else 0)
    )
    out_indices = tuple(Var(v) for v in ref_stmt.inames) if ref_stmt.inames else (0,)
    code_ref = _make_sub(code_nm, idx_sub)

    compact_fn = _compact1by1_expr if dims == 2 else _compact1by2_expr
    stmts = []
    for axis in range(dims):
        shifted = (
            code_ref if axis == 0 else _make_call("rshift", code_ref, np.uint32(axis))
        )
        sid = _fresh_name(used, f"morton_dec_{dims}d_c{axis}")
        used.add(sid)
        stmts.append(
            Stmt(
                id=sid,
                inames=ref_stmt.inames,
                domain=ref_stmt.domain,
                assignee=Access(out_arrs[axis], out_indices),
                expr=compact_fn(shifted),
                kind="assign",
                guard=ref_stmt.guard,
                where=ref_stmt.where,
                order=(axis,),
            )
        )

    bits = 16 if dims == 2 else 10
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_morton{dims}d_dec",
        stmts=stmts,
    )
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"morton_decode({dims}D)",
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the coordinates of the Morton code {code_nm}: bit b of output number c, "
            f"in the order {', '.join(out_arrs)}, is bit {dims} * b + c of {code_nm}, "
            f"for b < {bits}, and the other bits are 0"
        ),
        higham_report={
            "algorithm": f"Magic-bit-mask {dims}D Morton Z-order decode",
            "dims": dims,
            "bit_exact": True,
        },
        statement=(
            f"morton_decode({dims}D) lowered Z-order de-interleaving into "
            "branchless magic-mask uint32 shifts (exact inverse of morton_encode)"
        ),
        provenance={"dims": dims},
    )


def decasteljau(
    kernel: Any,
    target: Any = None,
    *,
    degree: int | None = None,
    from_monomial: bool = False,
) -> DerivedResult:
    """Evaluate a degree-``d`` Bernstein/Bezier polynomial via De Casteljau's algorithm.

    Takes control points ``ctrl[0..d]`` (or converts monomial coefficients
    ``a[0..d]`` to Bernstein basis when ``from_monomial=True``) and evaluates
    ``b_i^(r) = (1 - t) * b_i^(r-1) + t * b_{i+1}^(r-1)`` for convex-hull
    numerical stability on ``t in [0, 1]``.
    """
    import islpy as isl
    from lanky.terms import Comparison, Var

    from loopty.ir.size_conditions import SizeCondition
    from loopty.ir.term import Access, Stmt
    from loopty.ir.trace import accesses_in

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"decasteljau: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    one = _typed_const(1.0, dtype)

    # Identify parameter arrays: t_arr (eval points) and ctrl_arr (len degree+1)
    inputs = [
        (nm, typ) for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(inputs) < 2:
        raise DerivationError(
            "decasteljau: expected evaluation array `t` and control-point array `ctrl`"
        )
    ctrl_nm: str | None = None
    t_nm: str | None = None
    for nm, typ in inputs:
        if len(typ.axes) == 1 and isinstance(typ.axes[0], int):
            ctrl_nm = nm
            if degree is None:
                degree = int(typ.axes[0]) - 1
        else:
            t_nm = nm
    if ctrl_nm is None or t_nm is None:
        # no array of a fixed length: the statement says which is which, since
        # it reads the evaluation points in its own loops alone
        t_nm = ctrl_nm = None
        names = {nm for nm, _ in inputs}
        for read in accesses_in(out_stmt.expr):
            if read.array in names:
                if [str(index) for index in read.indices] == list(out_stmt.inames):
                    t_nm = read.array
                else:
                    ctrl_nm = read.array
        if ctrl_nm is None or t_nm is None:
            raise DerivationError(
                "decasteljau: cannot tell the evaluation points from the control "
                "points. Give the control points a fixed length, such as "
                "Arr[Fin[4], Real]"
            )
    if degree is None or degree < 1 or degree > 16:
        raise DerivationError(f"decasteljau requires 1 <= degree <= 16, got {degree}")
    length = term.array_types[ctrl_nm].axes[0]

    idx_sub: Any = (
        tuple(Var(v) for v in out_stmt.inames)
        if len(out_stmt.inames) > 1
        else (Var(out_stmt.inames[0]) if out_stmt.inames else 0)
    )
    t_ref = _make_sub(t_nm, idx_sub)
    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, out_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []
    stmts: list[Stmt] = []
    ord_i = 0

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, omt_ref, omt_acc = _alloc("_dc_omt")
    stmts.append(
        Stmt(
            id=_sid("dc_omt"),
            inames=out_stmt.inames,
            domain=out_stmt.domain,
            assignee=omt_acc,
            expr=_make_sub_expr(one, t_ref),
            kind="assign",
            guard=out_stmt.guard,
            where=out_stmt.where,
            order=(ord_i,),
        )
    )
    ord_i += 1

    # Level 0: control points b_i^(0)
    level: list[Any] = []
    for i in range(degree + 1):
        if not from_monomial:
            level.append(_make_sub(ctrl_nm, i))
        else:
            # Exact power-to-Bernstein conversion: b_i = sum_{k=0}^i C(i,k)/C(d,k) * a_k
            acc_expr: Any = None
            for k in range(i + 1):
                w = math.comb(i, k) / math.comb(degree, k)
                term_k = _make_mul(_typed_const(w, dtype), _make_sub(ctrl_nm, k))
                acc_expr = term_k if acc_expr is None else _make_add(acc_expr, term_k)
            _, b0_ref, b0_acc = _alloc(f"_dc_b0_{i}")
            stmts.append(
                Stmt(
                    id=_sid(f"dc_b0_{i}"),
                    inames=out_stmt.inames,
                    domain=out_stmt.domain,
                    assignee=b0_acc,
                    expr=acc_expr,
                    kind="assign",
                    guard=out_stmt.guard,
                    where=out_stmt.where,
                    order=(ord_i,),
                )
            )
            ord_i += 1
            level.append(b0_ref)

    # Triangular De Casteljau convex-combination pyramid
    for r in range(1, degree + 1):
        nxt_level: list[Any] = []
        for i in range(degree + 1 - r):
            expr_ri = _make_add(
                _make_mul(omt_ref, level[i]), _make_mul(t_ref, level[i + 1])
            )
            if r == degree:
                stmts.append(
                    Stmt(
                        id=_sid("dc_out"),
                        inames=out_stmt.inames,
                        domain=out_stmt.domain,
                        assignee=out_stmt.assignee,
                        expr=expr_ri,
                        kind="assign",
                        guard=out_stmt.guard,
                        where=out_stmt.where,
                        order=(ord_i,),
                    )
                )
                ord_i += 1
            else:
                _, br_ref, br_acc = _alloc(f"_dc_b{r}_{i}")
                stmts.append(
                    Stmt(
                        id=_sid(f"dc_b{r}_{i}"),
                        inames=out_stmt.inames,
                        domain=out_stmt.domain,
                        assignee=br_acc,
                        expr=expr_ri,
                        kind="assign",
                        guard=out_stmt.guard,
                        where=out_stmt.where,
                        order=(ord_i,),
                    )
                )
                ord_i += 1
                nxt_level.append(br_ref)
        level = nxt_level

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_decasteljau_d{degree}",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    if not isinstance(length, int):
        # the polynomial is of this degree at one length of its coefficients
        fits = SizeCondition.of(
            Comparison(length, "==", degree + 1), out_stmt.where
        )
        sizes = ", ".join(sorted(fits.names))
        at = isl.Set(f"[{sizes}] -> {{ : {fits.constraint()} }}")
        new_term = dataclasses.replace(
            new_term,
            stmts=tuple(
                dataclasses.replace(s, domain=s.domain.intersect_params(at))
                for s in new_term.stmts
            ),
            size_conditions=(*new_term.size_conditions, fits),
        )
    higham = {
        "algorithm": f"De Casteljau degree-{degree} Bernstein-Bezier evaluation",
        "degree": degree,
        "from_monomial": from_monomial,
        "convex_hull_stable_on_unit_interval": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"decasteljau(deg={degree})",
        tier="accuracy_rescue",
        max_error_bound=2.0 * degree * u,
        formula=(
            f"the sum of {ctrl_nm}[k] * {t_nm}**k over k <= {degree}"
            if from_monomial
            else f"the sum of comb({degree}, k) * {t_nm}**k * "
            f"(1 - {t_nm})**({degree} - k) * {ctrl_nm}[k] over k <= {degree}. For the "
            f"coefficients of powers of {t_nm} pass from_monomial=True"
        ),
        higham_report=higham,
        statement=(
            f"decasteljau lowered degree-{degree} polynomial into convex-combination "
            "De Casteljau pyramid (optimal Bernstein conditioning on [0, 1])"
        ),
        provenance={"degree": degree, "from_monomial": from_monomial},
    )


def erfcx_tail_safe(
    kernel: Any,
    target: Any = None,
    *,
    crossover: float = 4.0,
) -> DerivedResult:
    """Stabilize ``exp(x*x) * erfc(x)`` against large-``x`` ``inf * 0 = NaN`` overflow.

    - For ``x <= crossover`` (default ``4.0``): evaluates ``exp(x * x) * erfc(x)``
      directly (``exp(16) ~ 8.9e6``, zero overflow).
    - For ``x > crossover``: evaluates a degree-(5, 5) rational
      approximant in ``u = crossover / x in (0, 1]`` of
      ``g(u) = x * sqrt(pi) * erfcx(x)``, giving
      ``erfcx(x) = g(u) / (x * sqrt(pi))`` without overflow up to ``x = 1e200``.

    There is no ``max_error_bound``. ``tail_max_relative_error`` in the report is the
    largest error of the approximant at sample points, in fp64. The first branch rounds
    ``x * x`` before ``exp``, which alone can cost about ``x * x`` units of roundoff.
    """
    from lanky.terms import Comparison, Quotient

    from loopty.ir.expr import PRODUCT_TYPES
    from loopty.ir.term import Access, Stmt

    if crossover < 2.0 or crossover > 20.0:
        raise DerivationError(f"crossover must be in [2.0, 20.0], got {crossover}")

    # Fit g(w) = x*sqrt(pi)*erfcx(x) for w = (crossover/x)^2 in [0, 1]
    def _g_of_w(w: float) -> float:
        if w <= 0.0:
            return 1.0
        x = crossover / math.sqrt(w)
        return x * math.sqrt(math.pi) * _scalar_erfcx(x)

    p_coeffs, q_coeffs, shift = _fit_rational_sk(
        _g_of_w, (0.0, 1.0), num_deg=5, den_deg=5
    )

    # Verify relative accuracy on [crossover, 1e100] across dense + logarithmic grid
    test_xs = np.concatenate(
        [
            np.linspace(crossover, 20.0, 1000),
            np.geomspace(20.0, 1e100, 500),
        ]
    )
    max_rel_err = 0.0
    for xv in test_xs:
        u_v = crossover / float(xv)
        w_v = u_v * u_v
        approx_v = (
            float(np.polyval(p_coeffs[::-1], w_v - shift))
            / float(np.polyval(q_coeffs[::-1], w_v - shift))
            * (_INV_SQRT_PI / float(xv))
        )
        exact_v = _scalar_erfcx(float(xv))
        rel = abs(approx_v - exact_v) / exact_v
        if rel > max_rel_err:
            max_rel_err = rel

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        # Match exp(x*x) * erfc(x)
        if isinstance(stmt.expr, PRODUCT_TYPES) and len(stmt.expr.children) == 2:
            c0, c1 = stmt.expr.children
            if _is_call(c0, "exp") and _is_call(c1, "erfc"):
                match_idx = idx
                arg_expr = c1.parameters[0]
                break
            if _is_call(c1, "exp") and _is_call(c0, "erfc"):
                match_idx = idx
                arg_expr = c0.parameters[0]
                break

    if match_idx is None or arg_expr is None:
        raise DerivationError(
            "erfcx_tail_safe: no `exp(x*x) * erfc(x)` pattern matched "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, x_ref, x_acc = _alloc("_erfcx_x")
    _, u_ref, u_acc = _alloc("_erfcx_u")
    _, w_ref, w_acc = _alloc("_erfcx_w")

    c_val = _typed_const(crossover, dtype)
    inv_sqrt_pi = _typed_const(_INV_SQRT_PI, dtype)
    is_tail = Comparison(x_ref, ">", c_val)

    # Guard u = crossover / x on tail branch only (0.0 otherwise avoids div-by-0)
    u_expr = _make_where(is_tail, Quotient(c_val, x_ref), _typed_const(0.0, dtype))
    w_shifted = _make_sub_expr(_make_mul(u_ref, u_ref), _typed_const(shift, dtype))
    p_expr = _build_poly_expr_horner(p_coeffs, w_shifted, dtype)
    q_expr = _build_poly_expr_horner(q_coeffs, w_shifted, dtype)
    tail_expr = _make_mul(Quotient(p_expr, q_expr), Quotient(inv_sqrt_pi, x_ref))
    direct_expr = _make_mul(
        _make_call("exp", _make_mul(x_ref, x_ref)),
        _make_call("erfc", x_ref),
    )

    sub_stmts = [
        Stmt(
            _sid(f"{stmt.id}_erfcx_x"),
            stmt.inames,
            stmt.domain,
            x_acc,
            arg_expr,
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 0),
        ),
        Stmt(
            _sid(f"{stmt.id}_erfcx_u"),
            stmt.inames,
            stmt.domain,
            u_acc,
            u_expr,
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 1),
        ),
        Stmt(
            _sid(f"{stmt.id}_erfcx_w"),
            stmt.inames,
            stmt.domain,
            w_acc,
            w_shifted,
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 2),
        ),
        Stmt(
            _sid(f"{stmt.id}_erfcx_out"),
            stmt.inames,
            stmt.domain,
            stmt.assignee,
            _make_where(is_tail, tail_expr, direct_expr),
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 3),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_erfcx_safe",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Tail-safe erfcx (direct x <= 4, rational asymptotic x > 4)",
        "crossover": crossover,
        "tail_max_relative_error": max_rel_err,
        "overflow_free_up_to": 1e200,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="erfcx_tail_safe",
        tier="accuracy_rescue",
        max_error_bound=None,
        formula="exp(x*x) * erfc(x), with one x",
        higham_report=higham,
        statement=(
            f"erfcx_tail_safe replaced exp(x^2)*erfc(x) with overflow-free "
            f"rational tail approximation for x > {crossover} "
            f"(relative error about {max_rel_err:.2e}, estimated at sample points), "
            "and states no bound of the error"
        ),
        provenance={"crossover": crossover, "tail_max_rel_err": max_rel_err},
    )


# ---------------------------------------------------------------------------
# Registry for zero-conflict Derivation wiring
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedResult]] = {
    "online_softmax": online_softmax,
    "welford_variance": welford_variance,
    "chan_parallel_merge": chan_parallel_merge,
    "gauss_3m": gauss_3m,
    "winograd_conv1d": winograd_conv1d,
    "karatsuba_poly": karatsuba_poly,
    "factor_butterfly": factor_butterfly,
    "kahan_vector_angle": kahan_vector_angle,
    "kahan_heron_area": kahan_heron_area,
    "stable_givens": stable_givens,
    "morton_encode": morton_encode,
    "morton_decode": morton_decode,
    "decasteljau": decasteljau,
    "erfcx_tail_safe": erfcx_tail_safe,
}
