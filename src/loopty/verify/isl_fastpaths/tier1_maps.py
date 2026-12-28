"""Tier 1 & 2 affine/Euclidean-split map bijectivity solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cache import FastDecision, _is_basic_isl_map, _is_basic_isl_set
from .parser import (
    _get_map_pieces_cached,
    _LinConstraint,
    _parse_map_pieces,
    _parse_set_pieces,
    _ParsedMapPiece,
    _ParsedSet,
)
from .tier1_box import _box_is_empty, _box_is_subset, _extract_box, _rename_box_dims


@dataclass(frozen=True)
class _SplitDef:
    """Euclidean split: ``y_outer = floord(E, B)``, ``y_inner = E - B * y_outer``."""

    outer_var: str
    inner_var: str
    base_const: int
    base_coeffs: tuple[tuple[str, int], ...]  # over in_dims + params
    divisor: int  # B >= 1


@dataclass(frozen=True)
class _MapFuncForm:
    """Functional form of one basic map piece: every output is affine or a split."""

    piece: _ParsedMapPiece
    # out_var -> (const, coeffs over in_dims + params) for direct affine outputs
    affine_outs: dict[str, tuple[int, dict[str, int]]]
    # list of Euclidean split pairs covering (outer_var, inner_var)
    splits: tuple[_SplitDef, ...]
    # pure input/param constraints (no output vars)
    input_constraints: tuple[_LinConstraint, ...]
    # whether NO extra constraints beyond defining equations mention output vars
    exact_total_on_inputs: bool
    # fixed constant value of in_dims[0] / out_dims[0] if any
    fixed_in0: int | None
    fixed_out0: int | None


def _extract_map_func_form(piece: _ParsedMapPiece) -> _MapFuncForm | None:
    """Analyze whether ``piece`` defines outputs functionally (affine / split)."""
    in_set = set(piece.in_dims)
    out_set = set(piece.out_dims)
    param_set = set(piece.params)
    in_or_param = in_set | param_set

    input_cs: list[_LinConstraint] = []
    out_eqs: list[_LinConstraint] = []
    out_ineqs: list[_LinConstraint] = []

    for c in piece.constraints:
        has_out = any(k in out_set for k, _ in c.coeffs)
        if not has_out:
            input_cs.append(c)
        elif c.is_eq:
            out_eqs.append(c)
        else:
            out_ineqs.append(c)

    # First pass: direct affine equalities y_j = const + sum(a * x) + sum(b * P)
    affine_outs: dict[str, tuple[int, dict[str, int]]] = {}
    remaining_eqs: list[_LinConstraint] = []
    for c in out_eqs:
        out_terms = [(k, v) for k, v in c.coeffs if k in out_set]
        if len(out_terms) == 1 and abs(out_terms[0][1]) == 1:
            y_name, y_coeff = out_terms[0]
            # y_coeff * y + const + other = 0  ==>  y = (-y_coeff)*(const + other)
            sign = -y_coeff
            rhs_const = sign * c.const
            rhs_coeffs = {k: sign * v for k, v in c.coeffs if k != y_name}
            if y_name in affine_outs:
                # Duplicate definition: bail to be safe
                return None
            affine_outs[y_name] = (rhs_const, rhs_coeffs)
        else:
            remaining_eqs.append(c)

    # Second pass: detect Euclidean split pairs (y_outer, y_inner):
    #   y_inner = E(x, P) - B * y_outer   (from remaining_eqs)
    #   E(x, P) - (B - 1) <= B * y_outer <= E(x, P)  (from out_ineqs)
    splits: list[_SplitDef] = []
    used_ineq_indices: set[int] = set()
    used_eq_indices: set[int] = set()
    split_vars: set[str] = set()

    for eq_idx, eq in enumerate(remaining_eqs):
        out_terms = [(k, v) for k, v in eq.coeffs if k in out_set]
        if len(out_terms) != 2:
            continue
        # Look for one coeff +-1 (inner) and one coeff +-B (outer, B >= 2)
        (k1, v1), (k2, v2) = out_terms
        if abs(v1) == 1 and abs(v2) >= 2:
            inner_v, inner_c, outer_v, outer_c = k1, v1, k2, v2
        elif abs(v2) == 1 and abs(v1) >= 2:
            inner_v, inner_c, outer_v, outer_c = k2, v2, k1, v1
        else:
            continue
        if inner_v in affine_outs or outer_v in affine_outs:
            continue
        if inner_v in split_vars or outer_v in split_vars:
            continue
        # Normalize so inner_c == 1: y_inner + (outer_c * inner_c) * y_outer + ... = 0
        # We want y_inner = E - B * y_outer  <==>  y_inner + B * y_outer - E = 0
        # So B = outer_c * inner_c must be > 0 (if negative, outer is negated; skip).
        B = outer_c * inner_c
        if B < 2:
            continue
        # E(x, P) = -(inner_c) * (eq.const + sum_{k in in_or_param} v_k * k)
        base_const = -inner_c * eq.const
        base_coeffs_d = {
            k: -inner_c * v for k, v in eq.coeffs if k in in_or_param and v != 0
        }
        # Now search out_ineqs for BOTH:
        #   (a) B * y_outer - E + (B - 1) >= 0   (i.e. E - (B - 1) <= B * y_outer)
        #   (b) -B * y_outer + E >= 0            (i.e. B * y_outer <= E)
        found_lo: int | None = None
        found_hi: int | None = None
        for iq_idx, iq in enumerate(out_ineqs):
            if iq_idx in used_ineq_indices:
                continue
            iq_outs = [(k, v) for k, v in iq.coeffs if k in out_set]
            if len(iq_outs) != 1 or iq_outs[0][0] != outer_v:
                continue
            oc = iq_outs[0][1]
            iq_in = {k: v for k, v in iq.coeffs if k in in_or_param}
            if oc == B and found_lo is None:
                expected_in = {k: -v for k, v in base_coeffs_d.items()}
                if iq_in == expected_in and iq.const == (B - 1) - base_const:
                    found_lo = iq_idx
            elif oc == -B and found_hi is None:
                if iq_in == base_coeffs_d and iq.const == base_const:
                    found_hi = iq_idx
        if found_lo is not None and found_hi is not None:
            used_eq_indices.add(eq_idx)
            used_ineq_indices.add(found_lo)
            used_ineq_indices.add(found_hi)
            split_vars.add(inner_v)
            split_vars.add(outer_v)
            splits.append(
                _SplitDef(
                    outer_var=outer_v,
                    inner_var=inner_v,
                    base_const=base_const,
                    base_coeffs=tuple(sorted(base_coeffs_d.items())),
                    divisor=B,
                )
            )

    # Check if every output variable is covered!
    covered_outs = set(affine_outs) | split_vars
    if covered_outs != out_set:
        return None
    if len(used_eq_indices) != len(remaining_eqs):
        return None

    exact_total = len(used_ineq_indices) == len(out_ineqs)

    # Detect fixed constant input[0] and output[0] (for statement-tagged maps).
    fixed_in0: int | None = None
    if piece.in_dims:
        d0 = piece.in_dims[0]
        for c in input_cs:
            if c.is_eq and len(c.coeffs) == 1 and c.coeffs[0][0] == d0:
                vc = c.coeffs[0][1]
                if c.const % vc == 0:
                    fixed_in0 = -c.const // vc
                    break
    fixed_out0: int | None = None
    if piece.out_dims:
        o0 = piece.out_dims[0]
        if o0 in affine_outs:
            c0, d0_map = affine_outs[o0]
            if not d0_map:
                fixed_out0 = c0
            elif (
                fixed_in0 is not None
                and len(d0_map) == 1
                and piece.in_dims[0] in d0_map
            ):
                fixed_out0 = c0 + d0_map[piece.in_dims[0]] * fixed_in0

    return _MapFuncForm(
        piece=piece,
        affine_outs=affine_outs,
        splits=tuple(splits),
        input_constraints=tuple(input_cs),
        exact_total_on_inputs=exact_total,
        fixed_in0=fixed_in0,
        fixed_out0=fixed_out0,
    )


def _func_form_is_bijective(form: _MapFuncForm) -> bool:
    """Check if a single functional map piece is provably bijective."""
    in_dims = form.piece.in_dims
    in_set = set(in_dims)

    # Identify inputs already fixed to a constant (or affine function of params)
    determined: set[str] = set()
    for c in form.input_constraints:
        if c.is_eq:
            ivars = [(k, v) for k, v in c.coeffs if k in in_set]
            if len(ivars) == 1:
                determined.add(ivars[0][0])

    # Collect linear equations relating inputs to known outputs:
    # - Each affine output y = c + sum a_i x_i + sum b_p P_p yields sum a_i x_i known.
    # - Each Euclidean split (y_o, y_i) recovers E(x, P) = B*y_o + y_i uniquely!
    eq_var_sets: list[dict[str, int]] = []
    for _y, (_c, coeffs) in form.affine_outs.items():
        in_part = {k: v for k, v in coeffs.items() if k in in_set and v != 0}
        if in_part:
            eq_var_sets.append(in_part)
    for sp in form.splits:
        in_part = {k: v for k, v in sp.base_coeffs if k in in_set and v != 0}
        if in_part:
            eq_var_sets.append(in_part)

    # Iteratively resolve any equation with a single undetermined input variable
    # (note: any nonzero integer coefficient a*x = rhs uniquely determines x in Z!),
    # or any 2x2 pair of equations in two remaining unknowns with nonzero determinant.
    changed = True
    while changed:
        changed = False
        two_var_eqs: list[tuple[tuple[str, str], int, int]] = []
        for eq_vars in eq_var_sets:
            unknown = [k for k in eq_vars if k not in determined]
            if len(unknown) == 1:
                determined.add(unknown[0])
                changed = True
            elif len(unknown) == 2:
                u, v = (
                    (unknown[0], unknown[1])
                    if unknown[0] < unknown[1]
                    else (unknown[1], unknown[0])
                )
                two_var_eqs.append(((u, v), eq_vars[u], eq_vars[v]))
        if not changed and len(two_var_eqs) >= 2:
            by_pair: dict[tuple[str, str], list[tuple[int, int]]] = {}
            for pair, a, b in two_var_eqs:
                by_pair.setdefault(pair, []).append((a, b))
            for (u, v), rows in by_pair.items():
                if len(rows) < 2:
                    continue
                a0, b0 = rows[0]
                if any(a0 * b1 - b0 * a1 != 0 for a1, b1 in rows[1:]):
                    determined.add(u)
                    determined.add(v)
                    changed = True

    return determined == in_set


def _tier1_is_bijective(a_map: Any) -> FastDecision | None:
    pieces = _parse_map_pieces(a_map, max_pieces=16)
    return None if pieces is None else _tier1_is_bijective_pieces(pieces)


def _tier1_detect_non_bijective(piece: _ParsedMapPiece) -> bool | None:
    """Detect provable non-injectivity or non-single-valuedness on a single box map."""
    if piece.params:
        return None  # Keep non-bijective fast-path conservative on parametric maps
    all_dims = piece.in_dims + piece.out_dims
    as_set = _ParsedSet("", (), all_dims, piece.constraints, piece.is_false)
    box = _extract_box(as_set)
    if box is None:
        # Map has constraints coupling in & out: check if any in_dim or out_dim is
        # completely uncoupled from all other dims and has width >= 2 while the
        # rest is non-empty. Conservative: only decide when pure box.
        return None
    if _box_is_empty(box) is not False:
        return None
    # A non-empty pure box map M = I_0 x ... x I_{n-1} x O_0 x ... x O_{m-1}:
    # - If any input dim has >= 2 integer points: two distinct inputs map to the
    #   same output -> NOT injective!
    # - If any output dim has >= 2 integer points: one input maps to two distinct
    #   outputs -> NOT single-valued!
    for d in range(len(all_dims)):
        ls, us = box.lowers[d], box.uppers[d]
        lo = max(e[0] for e in ls) if ls else None
        hi = min(e[0] for e in us) if us else None
        if lo is None or hi is None or hi - lo >= 1:
            return False
    return True


def _expand_tag_range_pieces(
    pieces: list[_ParsedMapPiece],
) -> list[_ParsedMapPiece] | None:
    """Expand pieces whose dim 0 is a small constant tag interval ``a <= s <= b``."""
    expanded: list[_ParsedMapPiece] = []
    for piece in pieces:
        if not piece.in_dims:
            return None
        s_var = piece.in_dims[0]
        # Check if s_var is fixed or bounded to a small constant interval [lo, hi]
        s_lo: int | None = None
        s_hi: int | None = None
        other_cs: list[_LinConstraint] = []
        coupled_s = False
        for c in piece.constraints:
            c_vars = [k for k, _ in c.coeffs]
            if s_var not in c_vars:
                other_cs.append(c)
                continue
            if len(c.coeffs) == 1:
                vc = c.coeffs[0][1]
                if c.is_eq:
                    if c.const % vc != 0:
                        return None
                    v = -c.const // vc
                    s_lo = v if s_lo is None else max(s_lo, v)
                    s_hi = v if s_hi is None else min(s_hi, v)
                elif vc == 1:
                    v = -c.const
                    s_lo = v if s_lo is None else max(s_lo, v)
                elif vc == -1:
                    v = c.const
                    s_hi = v if s_hi is None else min(s_hi, v)
                else:
                    coupled_s = True
            else:
                # e.g. s_ = s is fine (out_dim equality); anything else kept as-is
                other_cs.append(c)
        if coupled_s or s_lo is None or s_hi is None or s_hi < s_lo or s_hi - s_lo > 8:
            return None
        for tag in range(s_lo, s_hi + 1):
            tag_eq = _LinConstraint(-tag, ((s_var, 1),), True)
            expanded.append(
                _ParsedMapPiece(
                    piece.in_tuple_name,
                    piece.out_tuple_name,
                    piece.params,
                    piece.in_dims,
                    piece.out_dims,
                    (tag_eq, *other_cs),
                    False,
                )
            )
    return expanded


def _tier1_is_bijection_on(a_map: Any, domain: Any) -> FastDecision | None:
    """Prove ``a_map`` is total and bijective on ``domain`` without ISL subtract."""
    if not (_is_basic_isl_map(a_map) and _is_basic_isl_set(domain)):
        return None
    if a_map.get_ctx() != domain.get_ctx():
        return None
    map_pieces = _get_map_pieces_cached(a_map, max_pieces=16)
    if map_pieces is None or not map_pieces:
        return None
    dom_pieces = _parse_set_pieces(domain, max_pieces=16)
    if dom_pieces is None:
        return None
    if all(dp.is_false for dp in dom_pieces):
        return FastDecision(True, "tier1")

    # Fast single-piece path: a_map is a single bijective total piece on input_cs
    if len(map_pieces) == 1:
        form = _extract_map_func_form(map_pieces[0])
        if (
            form is None
            or not form.exact_total_on_inputs
            or not _func_form_is_bijective(form)
        ):
            return None
        if map_pieces[0].in_tuple_name != dom_pieces[0].tuple_name:
            return None
        if len(map_pieces[0].in_dims) != len(dom_pieces[0].dims):
            return None
        if not form.input_constraints:
            # Map is total on the ENTIRE ambient Z^d space!
            return FastDecision(True, "tier1")
        # Check every domain piece is a subset of the map's input box
        if map_pieces[0].params != dom_pieces[0].params:
            return None
        map_dom_set = _ParsedSet(
            map_pieces[0].in_tuple_name,
            map_pieces[0].params,
            map_pieces[0].in_dims,
            form.input_constraints,
            False,
        )
        b_map_dom = _extract_box(map_dom_set)
        if b_map_dom is None:
            return None
        for dp in dom_pieces:
            if dp.is_false:
                continue
            b_dp = _extract_box(dp)
            if b_dp is None:
                return None
            b_target = (
                b_map_dom
                if dp.dims == map_pieces[0].in_dims
                else _rename_box_dims(b_map_dom, dp.dims)
            )
            sub = _box_is_subset(b_dp, b_target)
            if sub is None or sub[0] is not True:
                return None
        return FastDecision(True, "tier1")

    # Multi-piece statement-tagged path (very common in Loopty Schedule!):
    # Expand small tag ranges like `0 <= s <= 1` into per-tag pieces, verify
    # disjoint in-tags & out-tags & individual bijectivity & exact totality on
    # each tag's input constraints, and verify every domain piece's tags are
    # covered by the map!
    expanded = _expand_tag_range_pieces(map_pieces)
    if expanded is None:
        return None
    tag_forms: dict[int, _MapFuncForm] = {}
    out_tags: set[int] = set()
    for ep in expanded:
        form = _extract_map_func_form(ep)
        if (
            form is None
            or not form.exact_total_on_inputs
            or form.fixed_in0 is None
            or form.fixed_out0 is None
            or not _func_form_is_bijective(form)
        ):
            return None
        if form.fixed_in0 in tag_forms or form.fixed_out0 in out_tags:
            return None
        # Ensure no extra input constraints beyond `s = tag` (i.e. total on all
        # iteration indices for that statement tag — the universal Loopty pattern!)
        s_var = ep.in_dims[0]
        extra_in_cs = [
            c
            for c in form.input_constraints
            if not (len(c.coeffs) == 1 and c.coeffs[0][0] == s_var)
        ]
        if extra_in_cs:
            return None
        tag_forms[form.fixed_in0] = form
        out_tags.add(form.fixed_out0)

    # Now check that every domain piece only takes s values inside `tag_forms`!
    for dp in dom_pieces:
        if dp.is_false:
            continue
        if dp.tuple_name != map_pieces[0].in_tuple_name or not dp.dims:
            return None
        if len(dp.dims) != len(map_pieces[0].in_dims):
            return None
        s_var = dp.dims[0]
        s_lo: int | None = None
        s_hi: int | None = None
        for c in dp.constraints:
            if len(c.coeffs) == 1 and c.coeffs[0][0] == s_var:
                vc = c.coeffs[0][1]
                if c.is_eq:
                    if c.const % vc != 0:
                        return None
                    v = -c.const // vc
                    s_lo = v if s_lo is None else max(s_lo, v)
                    s_hi = v if s_hi is None else min(s_hi, v)
                elif vc == 1:
                    v = -c.const
                    s_lo = v if s_lo is None else max(s_lo, v)
                elif vc == -1:
                    v = c.const
                    s_hi = v if s_hi is None else min(s_hi, v)
        if s_lo is None or s_hi is None or s_hi < s_lo or s_hi - s_lo > 32:
            return None
        for tag in range(s_lo, s_hi + 1):
            if tag not in tag_forms:
                return None
    return FastDecision(True, "tier1")


def _tier1_is_bijective_pieces(pieces: list[_ParsedMapPiece]) -> FastDecision | None:
    if not pieces:
        return FastDecision(True, "tier1")
    forms: list[_MapFuncForm] = []
    for piece in pieces:
        form = _extract_map_func_form(piece)
        if form is None:
            if len(pieces) == 1:
                neg = _tier1_detect_non_bijective(piece)
                if neg is False:
                    return FastDecision(False, "tier1")
            return None
        forms.append(form)

    if len(forms) == 1:
        if _func_form_is_bijective(forms[0]):
            return FastDecision(True, "tier1")
        neg = _tier1_detect_non_bijective(pieces[0])
        if neg is False:
            return FastDecision(False, "tier1")
        return None

    in_tags: set[int] = set()
    out_tags: set[int] = set()
    for form in forms:
        if form.fixed_in0 is None or form.fixed_out0 is None:
            return None
        if form.fixed_in0 in in_tags or form.fixed_out0 in out_tags:
            return None
        in_tags.add(form.fixed_in0)
        out_tags.add(form.fixed_out0)
        if not _func_form_is_bijective(form):
            return None
    return FastDecision(True, "tier1")
