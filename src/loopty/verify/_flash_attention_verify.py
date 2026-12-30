"""Strict structural and algebraic body verifier for FlashAttention templates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["verify_flash_attention_body"]


@dataclass(frozen=True)
class _ScoreMatch:
    q_name: str
    k_name: str
    kv_prefix: tuple[Any, ...]
    scale_desc: str
    score_array: str | None


@dataclass(frozen=True)
class _WeightMatch:
    score: _ScoreMatch
    shifted_by_max: bool


def _is_float_dtype(dtype: Any) -> bool:
    """Return True if ``dtype`` represents a real floating-point scalar type."""
    import numpy as np

    if dtype is None:
        return False
    name = getattr(dtype, "__name__", None) or str(dtype)
    low = name.lower()
    if any(
        tok in low
        for tok in ("bfloat16", "bf16", "float16", "float32", "float64", "real")
    ):
        return True
    try:
        dt = np.dtype(dtype)
        return dt.kind == "f"
    except Exception:  # noqa: BLE001
        return False


def _numeric_literal(node: Any) -> float | None:
    """Return Python float if ``node`` is an exact real numeric literal, else None."""
    if isinstance(node, bool):
        return None
    if isinstance(node, int | float):
        fv = float(node)
        return fv if math.isfinite(fv) else None
    if hasattr(node, "item") and type(node).__module__ == "numpy":
        val = node.item()
        if isinstance(val, int | float) and not isinstance(val, bool):
            fv = float(val)
            return fv if math.isfinite(fv) else None
    return None


def _var_name(node: Any) -> str | None:
    """Return variable name if ``node`` is a bare variable, else None."""
    from loopty.ir.expr import VAR_TYPES

    if isinstance(node, VAR_TYPES):
        return str(node.name)
    return None


def _sym_or_int_key(node: Any) -> tuple[str, Any] | None:
    """Canonical key for a symbolic dimension (Var/Dim) or positive int extent."""
    if isinstance(node, int) and not isinstance(node, bool):
        return ("int", int(node))
    nm = _var_name(node)
    if nm is not None:
        return ("sym", nm)
    if type(node).__name__ == "Dim" and isinstance(getattr(node, "name", None), str):
        return ("sym", str(node.name))
    return None


def _axes_equal(a: Any, b: Any) -> bool:
    """Check whether two array axis extents match structurally."""
    ka, kb = _sym_or_int_key(a), _sym_or_int_key(b)
    if ka is not None and kb is not None:
        return ka == kb
    from loopty.ir.expr import structural_value_key

    return structural_value_key(a) == structural_value_key(b)


def _as_subscript(node: Any) -> tuple[str, tuple[Any, ...]] | None:
    """Return ``(array_name, indices_tuple)`` for Access/Subscript nodes, else None."""
    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.ir.term import Access

    if isinstance(node, Access):
        return str(node.array), tuple(node.indices)
    if isinstance(node, SUBSCRIPT_TYPES):
        arr = _var_name(node.aggregate)
        if arr is None:
            return None
        idx = node.index
        return arr, (idx if isinstance(idx, tuple) else (idx,))
    return None


def _flatten_mul_div(expr: Any) -> tuple[float, list[Any], list[Any]] | None:
    """Flatten nested products/quotients/reciprocals into ``(coeff, nums, dens)``.

    Returns ``None`` on division by zero literal.
    """
    from loopty.ir.expr import POWER_TYPES, PRODUCT_TYPES, QUOTIENT_TYPES

    lit = _numeric_literal(expr)
    if lit is not None:
        return (lit, [], [])

    if isinstance(expr, PRODUCT_TYPES):
        coeff = 1.0
        nums: list[Any] = []
        dens: list[Any] = []
        for ch in expr.children:
            sub = _flatten_mul_div(ch)
            if sub is None:
                return None
            c, n, d = sub
            coeff *= c
            nums.extend(n)
            dens.extend(d)
        return (coeff, nums, dens)

    if isinstance(expr, QUOTIENT_TYPES):
        num = _flatten_mul_div(expr.numerator)
        den = _flatten_mul_div(expr.denominator)
        if num is None or den is None or den[0] == 0.0:
            return None
        c1, n1, d1 = num
        c2, n2, d2 = den
        return (c1 / c2, [*n1, *d2], [*d1, *n2])

    if isinstance(expr, POWER_TYPES):
        exp_lit = _numeric_literal(expr.exponent)
        if exp_lit == -1.0:
            base = _flatten_mul_div(expr.base)
            if base is None or base[0] == 0.0:
                return None
            c, n, d = base
            return (1.0 / c, d, n)

    return (1.0, [expr], [])


def _map_var(node: Any, subst: Mapping[str, str]) -> str | None:
    """Map a bare variable through ``subst``, returning None if not a bare variable."""
    nm = _var_name(node)
    if nm is None:
        return None
    return subst.get(nm, nm)


def _match_kv_prefix(
    idx_prefix: tuple[Any, ...],
    q_prefix: tuple[str, ...],
    subst: Mapping[str, str],
    forbidden_vars: frozenset[str],
) -> tuple[Any, ...] | None:
    """Verify ``idx_prefix`` matches ``q_prefix`` (MHA or GQA head FloorDiv)."""
    from loopty.ir.expr import FLOORDIV_TYPES

    if len(idx_prefix) != len(q_prefix):
        return None
    canonical: list[Any] = []
    # All leading batch axes (all except the head axis at -1) must match identically.
    for expr, expected in zip(idx_prefix[:-1], q_prefix[:-1], strict=True):
        if _map_var(expr, subst) != expected:
            return None
        canonical.append(("var", expected))

    head_expr = idx_prefix[-1]
    expected_h = q_prefix[-1]
    mapped_h = _map_var(head_expr, subst)
    if mapped_h == expected_h:
        canonical.append(("var", expected_h))
        return tuple(canonical)

    # GQA: head index is FloorDiv(h, group_size) with loop-independent group_size.
    if isinstance(head_expr, FLOORDIV_TYPES):
        if _map_var(head_expr.numerator, subst) != expected_h:
            return None
        den = head_expr.denominator
        den_lit = _numeric_literal(den)
        if den_lit is not None:
            if den_lit >= 1.0 and den_lit == int(den_lit):
                canonical.append(("gqa_div", expected_h, ("int", int(den_lit))))
                return tuple(canonical)
            return None
        # Allow symbolic group size (e.g. nh // nh_kv or g) not involving loop vars.
        from loopty.ir.expr import structural_value_key

        if _expr_mentions_any_var(den, subst, forbidden_vars | set(q_prefix)):
            return None
        canonical.append(("gqa_div", expected_h, structural_value_key(den)))
        return tuple(canonical)

    return None


def _expr_mentions_any_var(
    expr: Any,
    subst: Mapping[str, str],
    names: frozenset[str] | set[str],
) -> bool:
    """Return True if ``expr`` references any name in ``names`` after ``subst``."""
    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        IF_TYPES,
        POWER_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
    )
    from loopty.ir.term import Reduction

    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | bytes):
            continue
        vn = _var_name(cur)
        if vn is not None:
            if subst.get(vn, vn) in names:
                return True
            continue
        if isinstance(cur, Reduction):
            stack.append(cur.body)
            continue
        if isinstance(cur, IF_TYPES):
            stack.extend((cur.condition, cur.then, cur.else_))
            continue
        kids = getattr(cur, "children", None)
        if isinstance(kids, tuple):
            stack.extend(kids)
        elif callable(kids):
            stack.extend(kids())
        elif hasattr(cur, "parameters"):
            stack.extend(cur.parameters)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif isinstance(cur, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            stack.extend((cur.numerator, cur.denominator))
        elif isinstance(cur, POWER_TYPES):
            stack.extend((cur.base, cur.exponent))
        elif isinstance(cur, SUBSCRIPT_TYPES):
            stack.append(cur.aggregate)
            idx = cur.index
            stack.extend(idx if isinstance(idx, tuple) else (idx,))
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
    return False


def _is_sqrt_of_dim(node: Any, d_axis: Any) -> bool:
    """Return True if ``node`` is ``sqrt(d_axis)`` or ``d_axis ** 0.5``."""
    from loopty.ir.expr import CALL_TYPES, POWER_TYPES

    if isinstance(node, CALL_TYPES):
        if _var_name(node.function) == "sqrt" and len(node.parameters) == 1:
            return _axes_equal(node.parameters[0], d_axis)
        return False
    if isinstance(node, POWER_TYPES):
        exp_lit = _numeric_literal(node.exponent)
        if exp_lit == 0.5:
            return _axes_equal(node.base, d_axis)
    return False


def _is_rsqrt_of_dim(node: Any, d_axis: Any) -> bool:
    """Return True if ``node`` is ``rsqrt(d_axis)`` or ``d_axis ** -0.5``."""
    from loopty.ir.expr import CALL_TYPES, POWER_TYPES

    if isinstance(node, CALL_TYPES):
        if _var_name(node.function) == "rsqrt" and len(node.parameters) == 1:
            return _axes_equal(node.parameters[0], d_axis)
        return False
    if isinstance(node, POWER_TYPES):
        exp_lit = _numeric_literal(node.exponent)
        if exp_lit == -0.5:
            return _axes_equal(node.base, d_axis)
    return False


def _match_scale(
    coeff: float,
    num_factors: list[Any],
    den_factors: list[Any],
    *,
    param_map: Mapping[str, Any],
    d_axis: Any,
) -> str | None:
    """Verify exact attention score scaling (positive scalar param or ``1/sqrt(d)``)."""
    from loopty.ir.term import ArrType

    # 1. Exact `+1.0 * scale_param`
    if coeff == 1.0 and len(num_factors) == 1 and not den_factors:
        sname = _var_name(num_factors[0])
        if sname is not None and sname in param_map:
            styp = param_map[sname]
            if not isinstance(styp, ArrType) and _is_float_dtype(styp):
                return f"param:{sname}"
        if _is_rsqrt_of_dim(num_factors[0], d_axis):
            return "rsqrt(d)"
        return None

    # 2. Exact `1.0 / sqrt(d)`
    if coeff == 1.0 and not num_factors and len(den_factors) == 1:
        if _is_sqrt_of_dim(den_factors[0], d_axis):
            return "1/sqrt(d)"
        return None

    # 3. Exact numeric `1 / sqrt(D)` when D is a concrete positive integer extent.
    if (
        not num_factors
        and not den_factors
        and isinstance(d_axis, int)
        and not isinstance(d_axis, bool)
        and d_axis > 0
        and math.isclose(coeff, 1.0 / math.sqrt(d_axis), rel_tol=1e-6, abs_tol=1e-7)
    ):
        return f"const:1/sqrt({d_axis})"

    return None


def _canonical_key_domain(
    red_domain: Any,
    *,
    stmt_subst: Mapping[str, str],
    key_var: str,
    canonical_axes: tuple[str, ...],
) -> Any | None:
    """Project and rename a reduction's ISL domain to canonical ``(*prefix, i, j)``."""
    import islpy as isl

    from loopty.verify.named import as_isl_set

    dset = as_isl_set(red_domain).coalesce()
    k = dset.dim(isl.dim_type.set)
    cur_names = [dset.get_dim_name(isl.dim_type.set, idx) for idx in range(k)]

    # Map raw set dims -> canonical names, projecting out extras (e.g. e).
    target_order = (*canonical_axes, "__fa_key__")
    target_pos = {nm: idx for idx, nm in enumerate(target_order)}

    dim_to_target: dict[int, int] = {}
    for pos, raw_nm in enumerate(cur_names):
        if raw_nm == key_var:
            mapped = "__fa_key__"
        else:
            mapped = stmt_subst.get(raw_nm, raw_nm)
        if mapped in target_pos:
            t_idx = target_pos[mapped]
            if t_idx in dim_to_target.values():
                return None
            dim_to_target[pos] = t_idx

    if len(dim_to_target) != len(target_order):
        return None

    # Build ISL map projecting set space -> canonical target space.
    in_space = dset.get_space()
    out_space = (
        dset.params()
        .get_space()
        .set_from_params()
        .add_dims(isl.dim_type.set, len(target_order))
    )
    for idx, nm in enumerate(target_order):
        out_space = out_space.set_dim_name(isl.dim_type.set, idx, nm)
    map_space = isl.Space.map_from_domain_and_range(in_space, out_space)
    lspace = isl.LocalSpace.from_space(map_space)
    proj = isl.BasicMap.universe(map_space)
    ctx = dset.get_ctx()
    one = isl.Val.int_from_si(ctx, 1)
    neg_one = isl.Val.int_from_si(ctx, -1)
    for in_idx, out_idx in dim_to_target.items():
        c = isl.Constraint.equality_alloc(lspace)
        c = c.set_coefficient_val(isl.dim_type.in_, in_idx, one)
        c = c.set_coefficient_val(isl.dim_type.out, out_idx, neg_one)
        proj = proj.add_constraint(c)
    return dset.apply(proj).coalesce()


def _key_domains_equal(d1: Any, d2: Any) -> bool:
    """Check exact ISL equality of two canonical key domains modulo outer params."""
    import islpy as isl

    a, b = isl.align_two(d1, d2)
    common_params = a.params().intersect(b.params())
    if common_params.is_empty():
        return False
    a = a.intersect_params(common_params).coalesce()
    b = b.intersect_params(common_params).coalesce()
    return bool(a.is_equal(b))


def _verify_head_dim_domain(red_domain: Any, red_var: str, d_axis: Any) -> bool:
    """Verify the Q*K dot-product reduction axis spans ``0 <= e < d_axis``."""
    import islpy as isl

    from loopty.verify.named import as_isl_set

    dset = as_isl_set(red_domain).coalesce()
    pos = dset.find_dim_by_name(isl.dim_type.set, red_var)
    if pos < 0:
        return False

    # Build expected range [0, d_axis - 1] on dim `pos` and intersect check.
    space = dset.get_space()
    lspace = isl.LocalSpace.from_space(space)
    var_e = isl.PwAff.var_on_domain(lspace, isl.dim_type.set, pos)
    zero = isl.PwAff.from_aff(isl.Aff.zero_on_domain(lspace))

    d_key = _sym_or_int_key(d_axis)
    if d_key is None:
        return False
    ctx = dset.get_ctx()
    if d_key[0] == "int":
        hi_aff = isl.Aff.zero_on_domain(lspace).add_constant_val(
            isl.Val.int_from_si(ctx, int(d_key[1]) - 1)
        )
    else:
        p_pos = dset.find_dim_by_name(isl.dim_type.param, str(d_key[1]))
        if p_pos < 0:
            return False
        hi_aff = (
            isl.Aff.zero_on_domain(lspace)
            .set_coefficient_val(isl.dim_type.param, p_pos, isl.Val.int_from_si(ctx, 1))
            .add_constant_val(isl.Val.int_from_si(ctx, -1))
        )
    hi_pw = isl.PwAff.from_aff(hi_aff)
    # Project out `pos` to get outer domain, then re-constrain `pos` to [0, d_axis - 1].
    outer = dset.eliminate(isl.dim_type.set, pos, 1)
    expected = outer.intersect(var_e.ge_set(zero)).intersect(var_e.le_set(hi_pw))
    return bool(dset.is_equal(expected.coalesce()))


def verify_flash_attention_body(
    term: Any,
    *,
    gone: frozenset[str],
    template_name: str,
    allowed_masks: frozenset[str],
    refuse_fn: Any,
) -> dict[str, Any]:
    """Strictly verify ``term`` matches exact scaled dot-product FlashAttention.

    Verifies every active statement, assignment kind, operator, sign, scale,
    reduction op/domain, natural ``exp(...)`` (with optional ``reduce_max``
    shift), exact softmax quotient normalization, Q/K/V/O shapes, floating-point
    dtypes, parameter order, and array subscript indices. Refuses any deviation
    with ``UnsupportedTemplateLowering`` via ``refuse_fn``.
    """
    from loopty.ir.expr import ADD_TYPES, CALL_TYPES
    from loopty.ir.term import ArrType, Reduction

    active_stmts = [s for s in getattr(term, "stmts", ()) if s.id not in gone]
    term_label = f"term {getattr(term, 'name', '<term>')!r}"

    def _fail(reason: str, constraint: str = "body_mismatch") -> Any:
        return refuse_fn(
            template_name=template_name,
            stmt_id=term_label,
            constraint=constraint,
            reason=(
                "kernel body does not match 'flash_attention' template formula: "
                f"{reason}"
            ),
            supported_masks=allowed_masks,
        )

    if not active_stmts:
        raise _fail("kernel has no active statements", "empty statement list")

    param_list = list(getattr(term, "params", ()))
    param_map: dict[str, Any] = dict(param_list)
    param_pos: dict[str, int] = {nm: idx for idx, (nm, _) in enumerate(param_list)}

    # 1. Validate statement kinds, assignee index bijections, and SSA array writes.
    written_by: dict[str, Any] = {}
    param_writes: list[Any] = []
    temp_writes: dict[str, Any] = {}
    for stmt in active_stmts:
        if getattr(stmt, "kind", "assign") != "assign":
            raise _fail(
                f"statement {stmt.id} uses kind={stmt.kind!r} "
                "(only '=' assign is allowed)",
                f"{stmt.id}: kind={stmt.kind!r}",
            )
        arr_name = str(stmt.assignee.array)
        if arr_name in written_by:
            raise _fail(
                f"array {arr_name!r} is written by multiple statements "
                f"({written_by[arr_name].id}, {stmt.id})",
                f"multiple writes to {arr_name!r}",
            )
        written_by[arr_name] = stmt
        idx_vars = [_var_name(ix) for ix in stmt.assignee.indices]
        if any(v is None for v in idx_vars) or len(set(idx_vars)) != len(idx_vars):
            raise _fail(
                f"statement {stmt.id} assignee {stmt.assignee} must use distinct "
                "loop variables",
                f"{stmt.id}: assignee={stmt.assignee}",
            )
        if set(idx_vars) != set(stmt.inames):
            raise _fail(
                f"statement {stmt.id} assignee indices {tuple(idx_vars)} do not match "
                f"loop variables {stmt.inames}",
                f"{stmt.id}: inames={stmt.inames}",
            )
        if arr_name in param_map:
            param_writes.append(stmt)
        else:
            temp_writes[arr_name] = stmt

    if len(param_writes) != 1:
        names = [str(s.assignee.array) for s in param_writes]
        raise _fail(
            f"expected exactly 1 output parameter array write, "
            f"found {len(param_writes)} ({names})",
            f"output_writes={names}",
        )

    out_stmt = param_writes[0]
    o_name = str(out_stmt.assignee.array)
    o_type = param_map.get(o_name)
    if (
        not isinstance(o_type, ArrType)
        or o_type.ndim not in (3, 4)
        or any(o_type.ragged)
    ):
        raise _fail(
            f"output parameter {o_name!r} must be a dense 3D or 4D Arr, got {o_type!r}",
            f"output={o_name}",
        )
    if not _is_float_dtype(o_type.dtype):
        raise _fail(
            f"output parameter {o_name!r} must have floating-point dtype, "
            f"got {o_type.dtype!r}",
            f"output_dtype={o_type.dtype!r}",
        )

    o_idx_vars = tuple(_var_name(ix) for ix in out_stmt.assignee.indices)
    assert all(v is not None for v in o_idx_vars)
    o_prefix: tuple[str, ...] = tuple(str(v) for v in o_idx_vars[:-2])
    o_query_var = str(o_idx_vars[-2])
    o_head_var = str(o_idx_vars[-1])
    canonical_qi_axes = (*o_prefix, o_query_var)
    d_axis = o_type.axes[-1]

    used_temps: set[str] = set()

    def _resolve_temp_subscript(
        expr: Any,
        subst: Mapping[str, str],
        visiting: frozenset[str],
    ) -> tuple[Any, dict[str, str], str] | None:
        sub = _as_subscript(expr)
        if sub is None:
            return None
        tname, indices = sub
        if tname not in temp_writes or tname in visiting:
            return None
        t_stmt = temp_writes[tname]
        if len(indices) != len(t_stmt.assignee.indices):
            return None
        actual_vars: list[str] = []
        for ix in indices:
            mv = _map_var(ix, subst)
            if mv is None:
                return None
            actual_vars.append(mv)
        if len(set(actual_vars)) != len(actual_vars):
            return None
        formal_vars = [str(_var_name(ix)) for ix in t_stmt.assignee.indices]
        new_subst = dict(zip(formal_vars, actual_vars, strict=True))
        used_temps.add(tname)
        return t_stmt, new_subst, tname

    def _match_score(
        expr: Any,
        subst: Mapping[str, str],
        key_var: str,
        visiting: frozenset[str],
        *,
        from_temp: str | None = None,
    ) -> _ScoreMatch | None:
        resolved = _resolve_temp_subscript(expr, subst, visiting)
        if resolved is not None:
            t_stmt, t_subst, tname = resolved
            return _match_score(
                t_stmt.expr,
                t_subst,
                key_var,
                visiting | {tname},
                from_temp=tname,
            )

        flat = _flatten_mul_div(expr)
        if flat is None:
            return None
        coeff, nums, dens = flat

        # Locate the single Q*K sum reduction in numerator factors.
        reds = [
            (idx, f)
            for idx, f in enumerate(nums)
            if isinstance(f, Reduction) and f.op == "sum" and len(f.inames) == 1
        ]
        if len(reds) != 1:
            return None
        red_idx, qk_red = reds[0]
        outer_nums = [f for idx, f in enumerate(nums) if idx != red_idx]
        outer_dens = list(dens)

        e_red_raw = str(qk_red.inames[0])
        if not _verify_head_dim_domain(qk_red.domain, e_red_raw, d_axis):
            return None

        # Map reduction var to a unique sentinel so it cannot alias outer vars.
        e_sentinel = "__fa_head_e__"
        inner_subst = dict(subst)
        inner_subst[e_red_raw] = e_sentinel

        body_flat = _flatten_mul_div(qk_red.body)
        if body_flat is None:
            return None
        b_coeff, b_nums, b_dens = body_flat
        total_coeff = coeff * b_coeff

        # Identify the exact Q and K subscripts inside the reduction body.
        sub_nodes: list[tuple[int, str, tuple[Any, ...]]] = []
        other_body_nums: list[Any] = []
        for idx, f in enumerate(b_nums):
            s = _as_subscript(f)
            if s is not None:
                sub_nodes.append((idx, s[0], s[1]))
            else:
                other_body_nums.append(f)

        if len(sub_nodes) != 2:
            return None

        # Remaining factors across outer & inner must be the exact attention scale.
        all_scale_nums = [*outer_nums, *other_body_nums]
        all_scale_dens = [*outer_dens, *b_dens]
        scale_desc = _match_scale(
            total_coeff,
            all_scale_nums,
            all_scale_dens,
            param_map=param_map,
            d_axis=d_axis,
        )
        if scale_desc is None:
            return None

        # Match the two subscripts to Q[prefix..., i, e] and K[kv_prefix..., j, e].
        (_, a_name, a_idx), (_, b_name, b_idx) = sub_nodes
        if a_name == b_name:
            return None
        if a_name not in param_map or b_name not in param_map:
            return None
        if a_name == o_name or b_name == o_name:
            return None

        forbidden = frozenset({o_query_var, key_var, e_sentinel})
        expected_q_idx = (*o_prefix, o_query_var, e_sentinel)

        for cand_q, cand_k in (
            ((a_name, a_idx), (b_name, b_idx)),
            ((b_name, b_idx), (a_name, a_idx)),
        ):
            qn, qi = cand_q
            kn, ki = cand_k
            if len(qi) != o_type.ndim or len(ki) != o_type.ndim:
                continue
            qi_mapped = tuple(_map_var(x, inner_subst) for x in qi)
            if qi_mapped != expected_q_idx:
                continue
            if _map_var(ki[-2], inner_subst) != key_var:
                continue
            if _map_var(ki[-1], inner_subst) != e_sentinel:
                continue
            kv_prefix = _match_kv_prefix(ki[:-2], o_prefix, inner_subst, forbidden)
            if kv_prefix is None:
                continue
            return _ScoreMatch(
                q_name=qn,
                k_name=kn,
                kv_prefix=kv_prefix,
                scale_desc=scale_desc,
                score_array=from_temp,
            )

        return None

    def _match_max_shift(
        expr: Any,
        subst: Mapping[str, str],
        expected_key_dom: Any,
        expected_score: _ScoreMatch,
        visiting: frozenset[str],
    ) -> bool:
        """Verify ``expr`` is ``reduce_max(score)`` on ``expected_key_dom``."""
        resolved = _resolve_temp_subscript(expr, subst, visiting)
        if resolved is not None:
            t_stmt, t_subst, tname = resolved
            return _match_max_shift(
                t_stmt.expr,
                t_subst,
                expected_key_dom,
                expected_score,
                visiting | {tname},
            )

        if not (
            isinstance(expr, Reduction) and expr.op == "max" and len(expr.inames) == 1
        ):
            return False
        m_key_raw = str(expr.inames[0])
        m_dom = _canonical_key_domain(
            expr.domain,
            stmt_subst=subst,
            key_var=m_key_raw,
            canonical_axes=canonical_qi_axes,
        )
        if m_dom is None or not _key_domains_equal(m_dom, expected_key_dom):
            return False
        m_key_sentinel = "__fa_max_key__"
        m_subst = dict(subst)
        m_subst[m_key_raw] = m_key_sentinel
        m_score = _match_score(expr.body, m_subst, m_key_sentinel, visiting)
        if m_score is None:
            return False
        return (
            m_score.q_name == expected_score.q_name
            and m_score.k_name == expected_score.k_name
            and m_score.kv_prefix == expected_score.kv_prefix
            and m_score.scale_desc == expected_score.scale_desc
        )

    def _match_exp_weight(
        expr: Any,
        subst: Mapping[str, str],
        key_var: str,
        key_dom: Any,
        visiting: frozenset[str],
    ) -> _WeightMatch | None:
        """Verify ``expr`` is ``exp(score)`` or ``exp(score - reduce_max(score))``."""
        resolved = _resolve_temp_subscript(expr, subst, visiting)
        if resolved is not None:
            t_stmt, t_subst, tname = resolved
            return _match_exp_weight(
                t_stmt.expr,
                t_subst,
                key_var,
                key_dom,
                visiting | {tname},
            )

        if not isinstance(expr, CALL_TYPES):
            return None
        if _var_name(expr.function) != "exp" or len(expr.parameters) != 1:
            return None
        arg = expr.parameters[0]

        # Case A: unshifted exp(score)
        direct = _match_score(arg, subst, key_var, visiting)
        if direct is not None:
            return _WeightMatch(score=direct, shifted_by_max=False)

        # Case B: max-shifted exp(score - reduce_max(score))
        if isinstance(arg, ADD_TYPES) and len(arg.children) == 2:
            c0, c1 = arg.children
            for pos_cand, neg_cand in ((c0, c1), (c1, c0)):
                sc = _match_score(pos_cand, subst, key_var, visiting)
                if sc is None:
                    continue
                neg_flat = _flatten_mul_div(neg_cand)
                if (
                    neg_flat is not None
                    and neg_flat[0] == -1.0
                    and len(neg_flat[1]) == 1
                    and not neg_flat[2]
                    and _match_max_shift(neg_flat[1][0], subst, key_dom, sc, visiting)
                ):
                    return _WeightMatch(score=sc, shifted_by_max=True)

        return None

    def _match_v_subscript(
        expr: Any,
        subst: Mapping[str, str],
        key_var: str,
        score: _ScoreMatch,
    ) -> str | None:
        sub = _as_subscript(expr)
        if sub is None:
            return None
        v_name, v_idx = sub
        if v_name not in param_map or v_name in (score.q_name, score.k_name, o_name):
            return None
        if len(v_idx) != o_type.ndim:
            return None
        if _map_var(v_idx[-2], subst) != key_var:
            return None
        if _map_var(v_idx[-1], subst) != o_head_var:
            return None
        forbidden = frozenset({o_query_var, key_var, o_head_var})
        v_kv_prefix = _match_kv_prefix(v_idx[:-2], o_prefix, subst, forbidden)
        if v_kv_prefix != score.kv_prefix:
            return None
        return v_name

    def _match_denom(
        expr: Any,
        subst: Mapping[str, str],
        expected_key_dom: Any,
        expected_weight: _WeightMatch,
        visiting: frozenset[str],
    ) -> bool:
        """Verify ``expr`` is ``reduce_sum(exp_weight)`` on ``expected_key_dom``."""
        resolved = _resolve_temp_subscript(expr, subst, visiting)
        if resolved is not None:
            t_stmt, t_subst, tname = resolved
            return _match_denom(
                t_stmt.expr,
                t_subst,
                expected_key_dom,
                expected_weight,
                visiting | {tname},
            )

        if not (
            isinstance(expr, Reduction) and expr.op == "sum" and len(expr.inames) == 1
        ):
            return False
        den_key_raw = str(expr.inames[0])
        den_dom = _canonical_key_domain(
            expr.domain,
            stmt_subst=subst,
            key_var=den_key_raw,
            canonical_axes=canonical_qi_axes,
        )
        if den_dom is None or not _key_domains_equal(den_dom, expected_key_dom):
            return False
        den_key_sentinel = "__fa_den_key__"
        den_subst = dict(subst)
        den_subst[den_key_raw] = den_key_sentinel
        den_w = _match_exp_weight(
            expr.body, den_subst, den_key_sentinel, den_dom, visiting
        )
        if den_w is None:
            return False
        return (
            den_w.shifted_by_max == expected_weight.shifted_by_max
            and den_w.score.q_name == expected_weight.score.q_name
            and den_w.score.k_name == expected_weight.score.k_name
            and den_w.score.kv_prefix == expected_weight.score.kv_prefix
            and den_w.score.scale_desc == expected_weight.score.scale_desc
        )

    # 2. Match top-level output statement O[prefix..., i, e].
    out_subst = {nm: nm for nm in out_stmt.inames}
    out_flat = _flatten_mul_div(out_stmt.expr)
    if out_flat is None or out_flat[0] != 1.0:
        raise _fail(
            f"output statement {out_stmt.id} has non-unit scale or invalid "
            "outer factor",
            f"{out_stmt.id}: expr={out_stmt.expr}",
        )
    _out_coeff, out_nums, out_dens = out_flat

    matched_score: _ScoreMatch | None = None
    matched_v: str | None = None
    matched_shifted: bool = False

    # Form A: O = reduce_sum(exp(s) * V) / reduce_sum(exp(s))
    if len(out_nums) == 1 and len(out_dens) == 1:
        num_expr, den_expr = out_nums[0], out_dens[0]
        if (
            isinstance(num_expr, Reduction)
            and num_expr.op == "sum"
            and len(num_expr.inames) == 1
        ):
            num_key_raw = str(num_expr.inames[0])
            num_dom = _canonical_key_domain(
                num_expr.domain,
                stmt_subst=out_subst,
                key_var=num_key_raw,
                canonical_axes=canonical_qi_axes,
            )
            if num_dom is not None:
                num_key_sentinel = "__fa_num_key__"
                num_subst = dict(out_subst)
                num_subst[num_key_raw] = num_key_sentinel
                n_flat = _flatten_mul_div(num_expr.body)
                if (
                    n_flat is not None
                    and n_flat[0] == 1.0
                    and len(n_flat[1]) == 2
                    and not n_flat[2]
                ):
                    f0, f1 = n_flat[1]
                    for w_cand, v_cand in ((f0, f1), (f1, f0)):
                        w_match = _match_exp_weight(
                            w_cand, num_subst, num_key_sentinel, num_dom, frozenset()
                        )
                        if w_match is None:
                            continue
                        v_nm = _match_v_subscript(
                            v_cand, num_subst, num_key_sentinel, w_match.score
                        )
                        if v_nm is None:
                            continue
                        if _match_denom(
                            den_expr, out_subst, num_dom, w_match, frozenset()
                        ):
                            matched_score = w_match.score
                            matched_v = v_nm
                            matched_shifted = w_match.shifted_by_max
                            break

    # Form B: O = reduce_sum(P[prefix..., i, j] * V[kv_prefix..., j, e])
    #         where P = exp(s) / reduce_sum(exp(s))
    if matched_score is None and len(out_nums) == 1 and not out_dens:
        o_red = out_nums[0]
        if (
            isinstance(o_red, Reduction)
            and o_red.op == "sum"
            and len(o_red.inames) == 1
        ):
            o_key_raw = str(o_red.inames[0])
            o_dom = _canonical_key_domain(
                o_red.domain,
                stmt_subst=out_subst,
                key_var=o_key_raw,
                canonical_axes=canonical_qi_axes,
            )
            if o_dom is not None:
                o_key_sentinel = "__fa_p_key__"
                o_red_subst = dict(out_subst)
                o_red_subst[o_key_raw] = o_key_sentinel
                b_flat = _flatten_mul_div(o_red.body)
                if (
                    b_flat is not None
                    and b_flat[0] == 1.0
                    and len(b_flat[1]) == 2
                    and not b_flat[2]
                ):
                    f0, f1 = b_flat[1]
                    for p_cand, v_cand in ((f0, f1), (f1, f0)):
                        resolved = _resolve_temp_subscript(
                            p_cand, o_red_subst, frozenset()
                        )
                        if resolved is None:
                            continue
                        p_stmt, p_subst, p_name = resolved
                        p_flat = _flatten_mul_div(p_stmt.expr)
                        if (
                            p_flat is None
                            or p_flat[0] != 1.0
                            or len(p_flat[1]) != 1
                            or len(p_flat[2]) != 1
                        ):
                            continue
                        w_match = _match_exp_weight(
                            p_flat[1][0],
                            p_subst,
                            o_key_sentinel,
                            o_dom,
                            frozenset({p_name}),
                        )
                        if w_match is None:
                            continue
                        v_nm = _match_v_subscript(
                            v_cand, o_red_subst, o_key_sentinel, w_match.score
                        )
                        if v_nm is None:
                            continue
                        if _match_denom(
                            p_flat[2][0],
                            p_subst,
                            o_dom,
                            w_match,
                            frozenset({p_name}),
                        ):
                            matched_score = w_match.score
                            matched_v = v_nm
                            matched_shifted = w_match.shifted_by_max
                            break
                elif (
                    b_flat is not None
                    and b_flat[0] == 1.0
                    and len(b_flat[1]) == 2
                    and len(b_flat[2]) == 1
                ):
                    # Form C: O = reduce_sum(exp(s) / reduce_sum(exp(s)) * V)
                    f0, f1 = b_flat[1]
                    den_expr = b_flat[2][0]
                    for w_cand, v_cand in ((f0, f1), (f1, f0)):
                        w_match = _match_exp_weight(
                            w_cand,
                            o_red_subst,
                            o_key_sentinel,
                            o_dom,
                            frozenset(),
                        )
                        if w_match is None:
                            continue
                        v_nm = _match_v_subscript(
                            v_cand, o_red_subst, o_key_sentinel, w_match.score
                        )
                        if v_nm is None:
                            continue
                        if _match_denom(
                            den_expr,
                            out_subst,
                            o_dom,
                            w_match,
                            frozenset(),
                        ):
                            matched_score = w_match.score
                            matched_v = v_nm
                            matched_shifted = w_match.shifted_by_max
                            break

    if matched_score is None or matched_v is None:
        raise _fail(
            "statement body does not match canonical "
            "softmax(scale * Q @ K^T) @ V attention formula",
            f"{out_stmt.id}: {out_stmt.expr}",
        )

    # 3. Ensure every active temporary statement was consumed and verified.
    unused_temps = sorted(set(temp_writes) - used_temps)
    if unused_temps:
        raise _fail(
            f"unexpected unverified statement(s) writing temporary arrays "
            f"{unused_temps}",
            f"unused_temps={unused_temps}",
        )

    # 4. Verify Q, K, V, O array parameter types, shapes, dtypes, and (Q, K, V) order.
    q_name, k_name, v_name = matched_score.q_name, matched_score.k_name, matched_v
    q_typ, k_typ, v_typ = param_map[q_name], param_map[k_name], param_map[v_name]
    for role, nm, typ in (
        ("Q", q_name, q_typ),
        ("K", k_name, k_typ),
        ("V", v_name, v_typ),
    ):
        if not isinstance(typ, ArrType) or typ.ndim != o_type.ndim or any(typ.ragged):
            raise _fail(
                f"{role} parameter {nm!r} must be a dense {o_type.ndim}D Arr, "
                f"got {typ!r}",
                f"{role}={nm}",
            )
        if not _is_float_dtype(typ.dtype):
            raise _fail(
                f"{role} parameter {nm!r} must have floating-point dtype, "
                f"got {typ.dtype!r}",
                f"{role}_dtype={typ.dtype!r}",
            )

    if not (
        _axes_equal(q_typ.axes[-1], k_typ.axes[-1])
        and _axes_equal(v_typ.axes[-1], o_type.axes[-1])
        and _axes_equal(q_typ.axes[-1], o_type.axes[-1])
    ):
        raise _fail(
            "head dimension mismatch across Q/K/V/O: "
            f"Q={q_typ.axes[-1]}, K={k_typ.axes[-1]}, "
            f"V={v_typ.axes[-1]}, O={o_type.axes[-1]}",
            "head_dim_mismatch",
        )
    if not _axes_equal(q_typ.axes[-2], o_type.axes[-2]):
        raise _fail(
            f"query sequence length mismatch: Q={q_typ.axes[-2]}, O={o_type.axes[-2]}",
            "query_len_mismatch",
        )
    if not _axes_equal(k_typ.axes[-2], v_typ.axes[-2]):
        raise _fail(
            f"key/value sequence length mismatch: "
            f"K={k_typ.axes[-2]}, V={v_typ.axes[-2]}",
            "kv_len_mismatch",
        )
    if not _axes_equal(q_typ.axes[-3], o_type.axes[-3]) or not _axes_equal(
        k_typ.axes[-3], v_typ.axes[-3]
    ):
        raise _fail(
            "head count mismatch across Q/K/V/O: "
            f"Q={q_typ.axes[-3]}, K={k_typ.axes[-3]}, "
            f"V={v_typ.axes[-3]}, O={o_type.axes[-3]}",
            "head_count_mismatch",
        )
    if o_type.ndim == 4 and not (
        _axes_equal(q_typ.axes[0], k_typ.axes[0])
        and _axes_equal(q_typ.axes[0], v_typ.axes[0])
        and _axes_equal(q_typ.axes[0], o_type.axes[0])
    ):
        raise _fail(
            "batch dimension mismatch across Q/K/V/O: "
            f"Q={q_typ.axes[0]}, K={k_typ.axes[0]}, "
            f"V={v_typ.axes[0]}, O={o_type.axes[0]}",
            "batch_dim_mismatch",
        )

    if not (param_pos[q_name] < param_pos[k_name] < param_pos[v_name]):
        raise _fail(
            f"input array parameters must appear in (Q, K, V) order, "
            f"got Q={q_name!r}@{param_pos[q_name]}, "
            f"K={k_name!r}@{param_pos[k_name]}, V={v_name!r}@{param_pos[v_name]}",
            "qkv_param_order",
        )

    score_arrays = (matched_score.score_array,) if matched_score.score_array else ()
    return {
        "template_kind": "flash_attention",
        "q_array": q_name,
        "k_array": k_name,
        "v_array": v_name,
        "o_array": o_name,
        "scale": matched_score.scale_desc,
        "max_shifted": matched_shifted,
        "score_arrays": score_arrays,
        "input_arrays": tuple(sorted((q_name, k_name, v_name))),
    }
