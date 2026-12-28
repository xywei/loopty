"""Permanent TCB default-deny domain-contract gate for backend ISA templates."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "KNOWN_MASKS",
    "DomainContractCertificate",
    "UnsupportedTemplateLowering",
    "verify_template_domain_contract",
]

#: Canonical mask kinds recognized by the TCB domain-contract gate.
KNOWN_MASKS: frozenset[str] = frozenset({"dense", "causal", "sliding_window"})


class UnsupportedTemplateLowering(ValueError):
    """Raised when a backend ISA template refuses an unsupported domain/guard."""

    def __init__(
        self,
        message: str,
        *,
        template_name: str = "",
        stmt_id: str = "",
        constraint: str = "",
    ) -> None:
        super().__init__(message)
        self.template_name = template_name
        self.stmt_id = stmt_id
        self.constraint = constraint


@dataclass(frozen=True)
class DomainContractCertificate:
    """Certificate issued by :func:`verify_template_domain_contract`.

    By default ``verify_template_domain_contract`` checks **iteration domains,
    guards, and mask geometry only** (``body_verified=False``). When called with
    ``template_kind`` (for example ``template_kind="flash_attention"``), it also
    verifies that the statement bodies match the expected template arithmetic
    structure (``body_verified=True``).
    """

    template_name: str
    matched_mask: str
    checked_stmts: tuple[str, ...]
    verified: bool = True
    details: dict[str, Any] = field(default_factory=dict)
    body_verified: bool = False

    @property
    def mask_params(self) -> dict[str, Any]:
        """Matched mask parameters (e.g. ``{"window": 16}`` for sliding_window)."""
        meta = self.details.get("mask_meta")
        return dict(meta) if isinstance(meta, dict) else {}


def _normalize_supported_masks(supported_masks: Iterable[str]) -> frozenset[str]:
    if isinstance(supported_masks, str):
        masks = frozenset({supported_masks})
    else:
        masks = frozenset(supported_masks)
    if not masks:
        raise ValueError("supported_masks must be non-empty")
    unknown = masks - KNOWN_MASKS
    if unknown:
        raise ValueError(
            f"unknown supported_masks {sorted(unknown)!r}; "
            f"expected a subset of {sorted(KNOWN_MASKS)!r}"
        )
    return masks


def _normalize_reduction_axes(
    reduction_axes: Sequence[str] | Iterable[str] | None,
) -> frozenset[str] | None:
    if reduction_axes is None:
        return None
    if isinstance(reduction_axes, str):
        return frozenset({reduction_axes})
    axes = frozenset(str(ax) for ax in reduction_axes)
    return axes if axes else None


def _collect_reductions_and_ifs(
    expr: Any,
) -> tuple[list[Any], list[Any]]:
    """Collect every ``Reduction`` and ``prim.If`` node inside ``expr``."""
    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        IF_TYPES,
        POWER_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
    )
    from loopty.ir.term import Reduction

    reductions: list[Any] = []
    if_nodes: list[Any] = []
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | bytes):
            continue
        if isinstance(cur, Reduction):
            reductions.append(cur)
            stack.append(cur.body)
            continue
        if isinstance(cur, IF_TYPES):
            if_nodes.append(cur)
            stack.append(cur.condition)
            stack.append(cur.then)
            stack.append(cur.else_)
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
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, POWER_TYPES):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, SUBSCRIPT_TYPES):
            stack.append(cur.aggregate)
            idx = cur.index
            if isinstance(idx, tuple):
                stack.extend(idx)
            else:
                stack.append(idx)
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
    return reductions, if_nodes


def _collect_reflected_and_ragged_params(term: Any) -> dict[str, str]:
    """Map every non-affine reflected or ragged count parameter to its origin."""
    from loopty.ir.term import count_param_names

    bad_params: dict[str, str] = {}
    for pname, expr in getattr(term, "reflected", ()):
        bad_params[str(pname)] = f"reflected non-affine bound {pname} = {expr}"

    array_types = getattr(term, "array_types", None)
    if callable(array_types):
        array_types = array_types()
    if array_types is None:
        array_types = {}

    # Collect every iname seen across statements and reductions to recognize
    # hand-written ragged count parameters (e.g. ``cnt_i`` / ``nl_cnt_i``).
    all_inames: set[str] = set()
    for stmt in getattr(term, "stmts", ()):
        all_inames.update(getattr(stmt, "inames", ()))
        reds, _ifs = _collect_reductions_and_ifs(getattr(stmt, "expr", None))
        for red in reds:
            all_inames.update(getattr(red, "inames", ()))

    for arr_name, arr_type in dict(array_types).items():
        ragged = getattr(arr_type, "ragged", ())
        axes = getattr(arr_type, "axes", ())
        for axis_expr, is_ragged in zip(axes, ragged, strict=False):
            if not is_ragged:
                continue
            counts_name = getattr(axis_expr, "name", str(axis_expr))
            for iname in all_inames:
                for cand in count_param_names(counts_name, iname):
                    bad_params.setdefault(
                        cand,
                        f"ragged axis parameter {cand} (array {arr_name!r}, "
                        f"counts {counts_name!r}[{iname}])",
                    )
    return bad_params


def _domain_uses_param(dset: Any, param_name: str) -> bool:
    """Return True if ``param_name`` is a parameter of ``dset`` that constrains it."""
    import islpy as isl

    pos = dset.find_dim_by_name(isl.dim_type.param, param_name)
    if pos < 0:
        return False
    # Check whether the parameter actually participates in any dimension/constraint.
    return bool(dset.involves_dims(isl.dim_type.param, pos, 1))


def _build_canonical_box(dset: Any) -> Any | None:
    """Build exact canonical box ``{ [x_0, ..., x_{k-1}] : 0 <= x_d <= hi_d }``."""
    import islpy as isl

    dset = dset.coalesce()
    if dset.is_empty():
        return None
    space = dset.get_space()
    k = dset.dim(isl.dim_type.set)
    params = dset.params()
    if params.is_empty():
        return None
    box = isl.Set.universe(space).intersect_params(params)
    lspace = isl.LocalSpace.from_space(space)
    zero = isl.PwAff.from_aff(isl.Aff.zero_on_domain(lspace))
    p_space = params.get_space()
    to_params = isl.MultiAff.zero(space.map_from_domain_and_range(p_space))

    for d in range(k):
        lo = dset.dim_min(d)
        hi = dset.dim_max(d)
        lo_ok = True
        lo_pieces = 0

        def _chk_lo(_s: Any, aff: Any) -> None:
            nonlocal lo_ok, lo_pieces
            lo_pieces += 1
            if not aff.is_cst() or int(aff.get_constant_val().to_python()) != 0:
                lo_ok = False

        lo.foreach_piece(_chk_lo)
        if not lo_ok or lo_pieces == 0:
            return None
        if hi.n_piece() != 1:
            return None
        var_d = isl.PwAff.var_on_domain(lspace, isl.dim_type.set, d)
        hi_lifted = hi.pullback_multi_aff(to_params)
        box = box.intersect(var_d.ge_set(zero)).intersect(var_d.le_set(hi_lifted))
    return box.coalesce()


def _poly_declared_box(poly: Any, dom_set: Any) -> Any | None:
    """Build the declared bounding-box ISL set for a Loopty ``Polyhedron``."""
    import islpy as isl

    from loopty.ir.flow import NonAffine, expr_text

    box_terms = poly.box()
    k = dom_set.dim(isl.dim_type.set)
    if len(box_terms) != k:
        return None
    names = [dom_set.get_dim_name(isl.dim_type.set, d) for d in range(k)]
    param_names = [
        dom_set.get_dim_name(isl.dim_type.param, p)
        for p in range(dom_set.dim(isl.dim_type.param))
    ]
    constraints: list[str] = []
    for ax_name, ext in zip(names, box_terms, strict=True):
        try:
            ext_txt = expr_text(ext, {}, None)
        except NonAffine:
            return None
        constraints.append(f"0 <= {ax_name} < {ext_txt}")
    p_hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    s_hdr = f"[{', '.join(names)}]"
    c_txt = " and ".join(constraints) if constraints else "0 = 0"
    box = isl.Set(f"{p_hdr}{{ {s_hdr} : {c_txt} }}")
    box, pset = isl.align_two(box, dom_set.params())
    return box.intersect_params(pset).coalesce()


def _classify_isl_domain(
    dset: Any,
    *,
    ref_box: Any | None = None,
    reduction_axes: frozenset[str] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Classify an ISL set via strict exact ISL set equality."""
    import islpy as isl

    dset = dset.coalesce()
    if dset.is_empty():
        return None, {"reason": "empty/unsatisfiable domain"}

    k = dset.dim(isl.dim_type.set)
    if k == 0:
        return "dense", {}

    if ref_box is not None:
        box = _build_canonical_box(ref_box)
        if box is None:
            return None, {"reason": "non-canonical enclosing reference box"}
        dset, box = isl.align_two(dset, box)
        # Ensure parameter constraints are aligned to dset's parameter domain.
        box = box.intersect_params(dset.params()).coalesce()
    else:
        box = _build_canonical_box(dset)
        if box is None:
            return None, {"reason": "non-box bounds (non-zero min or piecewise max)"}

    # 1. Exact dense box: 0 <= ax < N for every axis
    if dset.is_equal(box):
        return "dense", {}

    space = dset.get_space()
    lspace = isl.LocalSpace.from_space(space)
    names = [dset.get_dim_name(isl.dim_type.set, d) for d in range(k)]

    # If reduction_axes is specified and intersects this domain's axes, only
    # axes in reduction_axes may be the masked/key axis j.
    enforce_red_axis = reduction_axes is not None and bool(
        reduction_axes.intersection(names)
    )

    # 2. Exact causal: exists i_dim < j_dim such that dset == box ∩ { j <= i }
    for i_dim in range(k):
        var_i = isl.PwAff.var_on_domain(lspace, isl.dim_type.set, i_dim)
        for j_dim in range(i_dim + 1, k):
            if enforce_red_axis and names[j_dim] not in reduction_axes:  # type: ignore[operator]
                continue
            var_j = isl.PwAff.var_on_domain(lspace, isl.dim_type.set, j_dim)
            causal_set = box.intersect(var_j.le_set(var_i)).coalesce()
            if dset.is_equal(causal_set):
                return "causal", {
                    "query_axis": names[i_dim],
                    "key_axis": names[j_dim],
                }

    # 3. Exact sliding window: max(0, i - W + 1) <= j <= i (single convex set)
    bsets = dset.get_basic_sets()
    if len(bsets) == 1:
        ctx = dset.get_ctx()
        bset = bsets[0].remove_redundancies()
        for c in bset.get_constraints():
            if c.is_equality():
                continue
            n_div = c.dim(isl.dim_type.div)
            if any(
                int(c.get_coefficient_val(isl.dim_type.div, dv).to_python()) != 0
                for dv in range(n_div)
            ):
                continue
            nz = [
                (d, int(c.get_coefficient_val(isl.dim_type.set, d).to_python()))
                for d in range(k)
            ]
            nz = [(d, v) for d, v in nz if v != 0]
            if len(nz) != 2:
                continue
            (d0, v0), (d1, v1) = nz
            # Must be j - i + (W - 1) >= 0 with i_dim = d0 < d1 = j_dim.
            if not (d0 < d1 and v0 < 0 and v1 == -v0):
                continue
            if enforce_red_axis and names[d1] not in reduction_axes:  # type: ignore[operator]
                continue
            scale = v1
            cst = int(c.get_constant_val().to_python())
            if cst % scale != 0:
                continue
            aff = isl.Aff.zero_on_domain(lspace).add_constant_val(
                isl.Val.int_from_si(ctx, cst // scale)
            )
            n_param = c.dim(isl.dim_type.param)
            divisible = True
            has_param = False
            param_terms: list[tuple[str, int]] = []
            for p in range(n_param):
                pv = int(c.get_coefficient_val(isl.dim_type.param, p).to_python())
                if pv % scale != 0:
                    divisible = False
                    break
                if pv != 0:
                    has_param = True
                    coeff = pv // scale
                    aff = aff.set_coefficient_val(
                        isl.dim_type.param, p, isl.Val.int_from_si(ctx, coeff)
                    )
                    pname = dset.get_dim_name(isl.dim_type.param, p)
                    param_terms.append((pname, coeff))
            if not divisible:
                continue
            # Reject degenerate constant W <= 1 (e.g. diagonal i == j).
            if not has_param and (cst // scale) < 1:
                continue

            var_i = isl.PwAff.var_on_domain(lspace, isl.dim_type.set, d0)
            var_j = isl.PwAff.var_on_domain(lspace, isl.dim_type.set, d1)
            wm1 = isl.PwAff.from_aff(aff)
            # Verify window width W = (W - 1) + 1 >= 1 everywhere on params.
            w_aff = aff.add_constant_val(isl.Val.int_from_si(ctx, 1))
            w_pw = isl.PwAff.from_aff(w_aff)
            one_pw = isl.PwAff.from_aff(
                isl.Aff.zero_on_domain(lspace).add_constant_val(
                    isl.Val.int_from_si(ctx, 1)
                )
            )
            params_lifted = isl.Set.universe(space).intersect_params(dset.params())
            if not params_lifted.intersect(w_pw.lt_set(one_pw)).is_empty():
                continue

            sw_set = (
                box.intersect(var_j.le_set(var_i))
                .intersect(var_i.sub(var_j).le_set(wm1))
                .coalesce()
            )
            if dset.is_equal(sw_set):
                w_cst = (cst // scale) + 1
                if not has_param:
                    w_val: int | str = w_cst
                else:
                    parts: list[str] = []
                    for pname, coeff in sorted(param_terms):
                        if coeff == 1:
                            parts.append(pname)
                        elif coeff == -1:
                            parts.append(f"-{pname}")
                        else:
                            parts.append(f"{coeff}*{pname}")
                    if w_cst != 0:
                        parts.append(str(w_cst))
                    w_val = " + ".join(parts).replace("+ -", "- ")
                return "sliding_window", {
                    "query_axis": names[d0],
                    "key_axis": names[d1],
                    "window": w_val,
                }

    return None, {"reason": "unrecognized ISL constraint(s)"}


def _refuse(
    *,
    template_name: str,
    stmt_id: str,
    constraint: str,
    reason: str,
    supported_masks: frozenset[str],
) -> UnsupportedTemplateLowering:
    allowed = ", ".join(sorted(supported_masks))
    msg = (
        f"TCB domain-contract gate refused template {template_name!r} on "
        f"{stmt_id}: {reason}; offending constraint: {constraint} "
        f"(supported_masks=({allowed}))"
    )
    return UnsupportedTemplateLowering(
        msg,
        template_name=template_name,
        stmt_id=stmt_id,
        constraint=constraint,
    )


#: Supported body-verification template kinds for
#: :func:`verify_template_domain_contract`.
KNOWN_TEMPLATE_KINDS: frozenset[str] = frozenset({"flash_attention"})


def _walk_expr_nodes(expr: Any) -> list[Any]:
    """Return every AST node reachable inside ``expr``."""
    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        IF_TYPES,
        POWER_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
    )
    from loopty.ir.term import Reduction

    nodes: list[Any] = []
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | bytes):
            continue
        nodes.append(cur)
        if isinstance(cur, Reduction):
            stack.append(cur.body)
            continue
        if isinstance(cur, IF_TYPES):
            stack.append(cur.condition)
            stack.append(cur.then)
            stack.append(cur.else_)
            continue
        kids = getattr(cur, "children", None)
        if isinstance(kids, tuple):
            stack.extend(kids)
        elif callable(kids):
            stack.extend(kids())
        elif hasattr(cur, "parameters"):
            stack.extend(cur.parameters)
        elif hasattr(cur, "arguments"):
            stack.extend(cur.arguments)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif isinstance(cur, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, POWER_TYPES):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, SUBSCRIPT_TYPES):
            stack.append(cur.aggregate)
            idx = cur.index
            if isinstance(idx, tuple):
                stack.extend(idx)
            else:
                stack.append(idx)
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
    return nodes


def _subscript_arrays(expr: Any) -> set[str]:
    """Return all array names read via ``Subscript``/``Access`` in ``expr``."""
    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.ir.term import Access

    arrays: set[str] = set()
    for node in _walk_expr_nodes(expr):
        if isinstance(node, Access):
            arrays.add(str(node.array))
        elif isinstance(node, SUBSCRIPT_TYPES):
            agg = node.aggregate
            name = getattr(agg, "name", None)
            if isinstance(name, str):
                arrays.add(name)
    return arrays


def _is_exp_call(node: Any) -> bool:
    """Return True if ``node`` is an ``exp(...)`` or ``exp2(...)`` call."""
    from loopty.ir.expr import CALL_TYPES

    if not isinstance(node, CALL_TYPES):
        return False
    fn_name = getattr(node.function, "name", None)
    return fn_name in ("exp", "exp2")


def _has_exp_on(expr: Any, score_arrays: set[str]) -> bool:
    """Return True if ``expr`` calls ``exp``/``exp2`` on a score array or dot sum."""
    for node in _walk_expr_nodes(expr):
        if not _is_exp_call(node):
            continue
        params = getattr(node, "parameters", ())
        for arg in params:
            arg_arrays = _subscript_arrays(arg)
            if not score_arrays or arg_arrays.intersection(score_arrays):
                return True
    return False


def _has_product_of_distinct_arrays(expr: Any, allowed: set[str]) -> bool:
    """Return True if ``expr`` multiplies two distinct ``allowed`` array subscripts."""
    from loopty.ir.expr import PRODUCT_TYPES

    for node in _walk_expr_nodes(expr):
        if isinstance(node, PRODUCT_TYPES):
            factor_arrays = [
                _subscript_arrays(child).intersection(allowed)
                for child in node.children
            ]
            non_empty = [fa for fa in factor_arrays if fa]
            if len(non_empty) >= 2 and len(set().union(*non_empty)) >= 2:
                return True
    return False


def _has_product_between(expr: Any, left: set[str], right: set[str]) -> bool:
    """Return True if ``expr`` multiplies a ``left`` array with a ``right`` array."""
    from loopty.ir.expr import PRODUCT_TYPES

    for node in _walk_expr_nodes(expr):
        if isinstance(node, PRODUCT_TYPES):
            left_idx = [
                k
                for k, child in enumerate(node.children)
                if _subscript_arrays(child).intersection(left)
            ]
            right_idx = [
                k
                for k, child in enumerate(node.children)
                if _subscript_arrays(child).intersection(right)
            ]
            if any(li != ri for li in left_idx for ri in right_idx):
                return True
    return False


def _verify_flash_attention_body(
    term: Any,
    *,
    gone: frozenset[str],
    template_name: str,
    allowed_masks: frozenset[str],
) -> dict[str, Any]:
    """Verify that ``term``'s body structure matches scaled dot-product attention."""
    from loopty.ir.expr import (
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
    )
    from loopty.ir.term import Reduction

    active_stmts = [s for s in getattr(term, "stmts", ()) if s.id not in gone]
    term_label = f"term {getattr(term, 'name', '<term>')!r}"
    if not active_stmts:
        raise _refuse(
            template_name=template_name,
            stmt_id=term_label,
            constraint="empty statement list",
            reason="kernel has no active statements matching flash_attention",
            supported_masks=allowed_masks,
        )

    written: set[str] = {str(s.assignee.array) for s in active_stmts}
    all_reads: set[str] = set()
    for stmt in active_stmts:
        all_reads.update(_subscript_arrays(stmt.expr))
    inputs = all_reads - written

    score_arrays: set[str] = set()
    normalizer_arrays: set[str] = set()
    weight_arrays: set[str] = set()
    has_qk_dot = False
    has_exp_weights = False
    has_softmax_norm = False
    has_value_agg = False

    # Pass 1: identify Q*K score dot-product statements and intermediate reductions.
    for stmt in active_stmts:
        assignee = str(stmt.assignee.array)
        reds, _ifs = _collect_reductions_and_ifs(stmt.expr)
        for red in reds:
            if red.op != "sum":
                continue
            if _has_exp_on(red.body, set()):
                continue
            if _has_product_of_distinct_arrays(red.body, inputs):
                has_qk_dot = True
                score_arrays.add(assignee)

    # Pass 2: identify exp(score), partition sum normalizers, softmax weights, V agg.
    for stmt in active_stmts:
        assignee = str(stmt.assignee.array)
        expr = stmt.expr
        reds, _ifs = _collect_reductions_and_ifs(expr)
        for red in reds:
            if red.op != "sum":
                continue
            if _has_exp_on(red.body, score_arrays):
                has_exp_weights = True
                # Does this reduction also multiply exp(score) by V?
                has_v_factor = False
                for node in _walk_expr_nodes(red.body):
                    if isinstance(node, PRODUCT_TYPES):
                        exp_children = [
                            k
                            for k, ch in enumerate(node.children)
                            if _has_exp_on(ch, score_arrays)
                        ]
                        v_children = [
                            k
                            for k, ch in enumerate(node.children)
                            if _subscript_arrays(ch).intersection(inputs)
                        ]
                        if any(ei != vi for ei in exp_children for vi in v_children):
                            has_v_factor = True
                            break
                if has_v_factor:
                    has_value_agg = True
                else:
                    normalizer_arrays.add(assignee)

        # Check softmax normalization via Quotient(numerator, denominator) or Power(-1).
        for node in _walk_expr_nodes(expr):
            if isinstance(node, QUOTIENT_TYPES):
                num_has_exp = _has_exp_on(node.numerator, score_arrays) or bool(
                    _subscript_arrays(node.numerator).intersection(weight_arrays)
                )
                den_reds, _ = _collect_reductions_and_ifs(node.denominator)
                den_is_exp_sum = any(
                    r.op == "sum" and _has_exp_on(r.body, score_arrays)
                    for r in den_reds
                ) or bool(
                    _subscript_arrays(node.denominator).intersection(normalizer_arrays)
                )
                if num_has_exp and den_is_exp_sum:
                    has_softmax_norm = True
                    if not any(
                        isinstance(n, Reduction)
                        and n.op == "sum"
                        and _subscript_arrays(n.body).intersection(inputs)
                        for n in _walk_expr_nodes(node.numerator)
                    ):
                        weight_arrays.add(assignee)

    # Pass 3: check separate value aggregation using materialized softmax weight arrays.
    if weight_arrays and not has_value_agg:
        for stmt in active_stmts:
            reds, _ifs = _collect_reductions_and_ifs(stmt.expr)
            for red in reds:
                if red.op == "sum" and _has_product_between(
                    red.body, weight_arrays, inputs
                ):
                    has_value_agg = True
                    break

    missing: list[str] = []
    if len(inputs) < 3:
        missing.append(
            f"at least 3 input arrays (Q, K, V), found {len(inputs)} ({sorted(inputs)})"
        )
    if not has_qk_dot:
        missing.append("Q*K dot-product sum reduction")
    if not has_exp_weights:
        missing.append("exp/exp2 over attention scores")
    if not has_softmax_norm:
        missing.append("softmax normalization by sum(exp(...))")
    if not has_value_agg:
        missing.append("attention-weighted V sum reduction")

    if missing:
        raise _refuse(
            template_name=template_name,
            stmt_id=term_label,
            constraint="; ".join(missing),
            reason=(
                "kernel body does not match 'flash_attention' template arithmetic "
                "(missing: " + ", ".join(missing) + ")"
            ),
            supported_masks=allowed_masks,
        )

    return {
        "template_kind": "flash_attention",
        "score_arrays": tuple(sorted(score_arrays)),
        "input_arrays": tuple(sorted(inputs)),
    }


def verify_template_domain_contract(
    term_or_sched: Any,
    *,
    template_name: str,
    supported_masks: Sequence[str] = ("dense",),
    reduction_axes: Sequence[str] | None = None,
    allow_guards: bool = False,
    template_kind: str | None = None,
) -> DomainContractCertificate:
    """Strictly verify that ``term_or_sched`` obeys a template's domain contract.

    When ``template_kind`` is ``None`` (the default), this gate verifies
    **iteration domains, guards, and mask geometry only** — it does **not**
    verify statement arithmetic (the returned certificate has
    ``body_verified=False`` and ``details["checked_scope"] == "domain_only"``).

    When ``template_kind`` is given (e.g. ``template_kind="flash_attention"``),
    this gate also verifies that the active statement bodies match the expected
    template arithmetic structure and refuses non-matching kernels with
    :class:`UnsupportedTemplateLowering` (``body_verified=True`` and
    ``details["checked_scope"] == "domain_and_body"``).
    """
    from loopty.verify.named import as_isl_set

    if template_kind is not None and template_kind not in KNOWN_TEMPLATE_KINDS:
        raise ValueError(
            f"unknown template_kind {template_kind!r}; "
            f"expected one of {sorted(KNOWN_TEMPLATE_KINDS)!r} or None"
        )

    allowed_masks = _normalize_supported_masks(supported_masks)
    red_axes = _normalize_reduction_axes(reduction_axes)

    term = getattr(term_or_sched, "term", term_or_sched)
    if not hasattr(term, "stmts"):
        raise TypeError(
            "verify_template_domain_contract expects a Term, Kernel, or "
            f"Schedule, got {type(term_or_sched).__name__}"
        )

    gone: frozenset[str] = frozenset(getattr(term_or_sched, "_gone", ()))
    bad_params = _collect_reflected_and_ragged_params(term)

    checked_stmts: list[str] = []
    non_dense_masks: dict[str, dict[str, Any]] = {}
    per_stmt_details: dict[str, Any] = {}
    checked_reductions = 0

    def _record_mask(
        mask: str | None,
        meta: dict[str, Any],
        *,
        stmt_label: str,
        isl_text: str,
    ) -> None:
        if mask is None:
            raise _refuse(
                template_name=template_name,
                stmt_id=stmt_label,
                constraint=isl_text,
                reason=meta.get("reason", "unrecognized domain constraint"),
                supported_masks=allowed_masks,
            )
        if mask != "dense":
            if mask not in allowed_masks:
                raise _refuse(
                    template_name=template_name,
                    stmt_id=stmt_label,
                    constraint=isl_text,
                    reason=(
                        f"domain matched {mask!r} mask which is not supported "
                        f"by template {template_name!r}"
                    ),
                    supported_masks=allowed_masks,
                )
            if non_dense_masks and mask not in non_dense_masks:
                existing = ", ".join(sorted(non_dense_masks))
                raise _refuse(
                    template_name=template_name,
                    stmt_id=stmt_label,
                    constraint=isl_text,
                    reason=(
                        f"inconsistent masks across statements: saw {mask!r} "
                        f"after {existing!r}"
                    ),
                    supported_masks=allowed_masks,
                )
            if mask == "sliding_window" and mask in non_dense_masks:
                prev_w = non_dense_masks[mask].get("window")
                cur_w = meta.get("window")
                if prev_w is not None and cur_w is not None and prev_w != cur_w:
                    raise _refuse(
                        template_name=template_name,
                        stmt_id=stmt_label,
                        constraint=isl_text,
                        reason=(
                            f"inconsistent sliding_window widths: "
                            f"{prev_w!r} vs {cur_w!r}"
                        ),
                        supported_masks=allowed_masks,
                    )
            non_dense_masks[mask] = dict(meta)

    def _check_bad_params(dset: Any, *, stmt_label: str) -> None:
        for pname, desc in bad_params.items():
            if _domain_uses_param(dset, pname):
                raise _refuse(
                    template_name=template_name,
                    stmt_id=stmt_label,
                    constraint=f"{desc}; domain={dset}",
                    reason="ragged/non-affine iteration bound is not supported",
                    supported_masks=allowed_masks,
                )

    # 1. Inspect every active statement, its guards, its domain, and its reductions.
    for stmt in term.stmts:
        if stmt.id in gone:
            continue
        checked_stmts.append(stmt.id)
        stmt_label = f"statement {stmt.id}"

        # Unnarrowed guards are NEVER represented in ISL (e.g. i != j, data-dep).
        unnarrowed = getattr(stmt, "unnarrowed", ())
        if unnarrowed:
            offending = "; ".join(f"{cond} ({why})" for cond, why in unnarrowed)
            raise _refuse(
                template_name=template_name,
                stmt_id=stmt_label,
                constraint=offending,
                reason="unnarrowed statement guard is not represented in ISL",
                supported_masks=allowed_masks,
            )

        guard = getattr(stmt, "guard", None)
        path = getattr(stmt, "path", ())
        if not allow_guards and (guard is not None or path):
            g_text = str(guard) if guard is not None else str(path)
            raise _refuse(
                template_name=template_name,
                stmt_id=stmt_label,
                constraint=f"if {g_text}",
                reason="statement guard is not permitted by template",
                supported_masks=allowed_masks,
            )

        stmt_dom = as_isl_set(stmt.domain)
        _check_bad_params(stmt_dom, stmt_label=stmt_label)
        stmt_loop_dom = (
            as_isl_set(stmt.loop_domain)
            if getattr(stmt, "loop_domain", None) is not None
            else None
        )
        stmt_mask, stmt_meta = _classify_isl_domain(
            stmt_dom,
            ref_box=stmt_loop_dom,
            reduction_axes=red_axes,
        )
        _record_mask(
            stmt_mask,
            stmt_meta,
            stmt_label=stmt_label,
            isl_text=str(stmt_dom),
        )

        # Inspect all Reduction and prim.If nodes inside stmt.expr.
        reds, if_nodes = _collect_reductions_and_ifs(stmt.expr)
        for if_node in if_nodes:
            is_masked = type(if_node).__name__ == "Masked"
            if is_masked or not allow_guards:
                raise _refuse(
                    template_name=template_name,
                    stmt_id=stmt_label,
                    constraint=f"if {if_node.condition}",
                    reason="conditional/masked expression is not permitted by template",
                    supported_masks=allowed_masks,
                )

        red_masks: list[str] = []
        for idx, red in enumerate(reds):
            checked_reductions += 1
            red_label = (
                f"statement {stmt.id} reduction[{idx}] over "
                f"{', '.join(red.inames)}"
            )
            red_unnarrowed = getattr(red, "unnarrowed", ())
            if red_unnarrowed:
                offending = "; ".join(
                    f"{cond} ({why})" for cond, why in red_unnarrowed
                )
                raise _refuse(
                    template_name=template_name,
                    stmt_id=red_label,
                    constraint=offending,
                    reason="unnarrowed reduction guard is not represented in ISL",
                    supported_masks=allowed_masks,
                )
            red_clause = getattr(red, "clause", None)
            if not allow_guards and red_clause is not None:
                raise _refuse(
                    template_name=template_name,
                    stmt_id=red_label,
                    constraint=f"if {red_clause}",
                    reason="reduction if-clause is not permitted by template",
                    supported_masks=allowed_masks,
                )
            red_dom = as_isl_set(red.domain)
            _check_bad_params(red_dom, stmt_label=red_label)
            red_loop_dom = (
                as_isl_set(red.loop_domain)
                if getattr(red, "loop_domain", None) is not None
                else None
            )
            r_mask, r_meta = _classify_isl_domain(
                red_dom,
                ref_box=red_loop_dom,
                reduction_axes=red_axes,
            )
            _record_mask(
                r_mask,
                r_meta,
                stmt_label=red_label,
                isl_text=str(red_dom),
            )
            assert r_mask is not None
            red_masks.append(r_mask)

        per_stmt_details[stmt.id] = {
            "domain_mask": stmt_mask,
            "reduction_masks": tuple(red_masks),
        }

    # 2. Inspect declared polyhedral/union/ragged array domains on the term.
    set_aside = frozenset(getattr(term, "set_aside", ()))
    array_types_attr = getattr(term, "array_types", None)
    array_types = (
        dict(array_types_attr())
        if callable(array_types_attr)
        else dict(array_types_attr or {})
    )
    for arr_name, arr_type in array_types.items():
        if arr_name in set_aside:
            continue
        arr_label = f"array {arr_name!r}"
        if any(getattr(arr_type, "ragged", ())):
            raise _refuse(
                template_name=template_name,
                stmt_id=arr_label,
                constraint=f"ragged array axes={getattr(arr_type, 'axes', ())}",
                reason="ragged array domain is not supported by template",
                supported_masks=allowed_masks,
            )
        poly = getattr(arr_type, "domain", None)
        if poly is None:
            continue
        if hasattr(poly, "pieces"):
            raise _refuse(
                template_name=template_name,
                stmt_id=arr_label,
                constraint=str(poly),
                reason="piecewise Union array domain is not supported by template",
                supported_masks=allowed_masks,
            )
        dom_set = as_isl_set(poly.isl_set())
        decl_box = _poly_declared_box(poly, dom_set)
        if decl_box is None:
            raise _refuse(
                template_name=template_name,
                stmt_id=arr_label,
                constraint=str(dom_set),
                reason="non-affine polyhedral array bounding box",
                supported_masks=allowed_masks,
            )
        a_mask, a_meta = _classify_isl_domain(
            dom_set,
            ref_box=decl_box,
            reduction_axes=None,
        )
        _record_mask(
            a_mask,
            a_meta,
            stmt_label=arr_label,
            isl_text=str(dom_set),
        )

    # 3. Determine the overall matched mask and ensure it is in supported_masks.
    if non_dense_masks:
        matched_mask = next(iter(non_dense_masks))
        mask_meta = non_dense_masks[matched_mask]
    else:
        matched_mask = "dense"
        mask_meta = {}
        if "dense" not in allowed_masks:
            raise _refuse(
                template_name=template_name,
                stmt_id=f"term {getattr(term, 'name', '<term>')!r}",
                constraint="dense box domain",
                reason=(
                    f"kernel has only 'dense' domains, which is not in "
                    f"supported_masks={tuple(sorted(allowed_masks))!r}"
                ),
                supported_masks=allowed_masks,
            )

    # 4. Optional body-structure verification for named specialized templates.
    body_details: dict[str, Any] | None = None
    if template_kind == "flash_attention":
        body_details = _verify_flash_attention_body(
            term,
            gone=gone,
            template_name=template_name,
            allowed_masks=allowed_masks,
        )

    body_verified = body_details is not None
    details: dict[str, Any] = {
        "mask_meta": mask_meta,
        "checked_reductions": checked_reductions,
        "statements": per_stmt_details,
        "supported_masks": tuple(sorted(allowed_masks)),
        "checked_scope": "domain_and_body" if body_verified else "domain_only",
    }
    if body_details is not None:
        details["body"] = body_details

    return DomainContractCertificate(
        template_name=template_name,
        matched_mask=matched_mask,
        checked_stmts=tuple(checked_stmts),
        verified=True,
        details=details,
        body_verified=body_verified,
    )
