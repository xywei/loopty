"""Tier 3 separable product-domain decomposition solvers."""

from __future__ import annotations

from typing import Any

from .cache import FastDecision, _get_dim_type
from .parser import (
    _LinConstraint,
    _parse_map_pieces,
    _parse_single_set,
    _ParsedMapPiece,
    _ParsedSet,
    _sorted_items,
)
from .tier1_box import _box_is_empty, _box_is_subset, _extract_box, _parse_subset_pair
from .tier1_maps import _extract_map_func_form, _func_form_is_bijective
from .tier2_dbm import (
    _dbm_is_empty,
    _dbm_is_subset,
    _dbm_sample_solution,
    _extract_dbm,
    _rename_parsed_set_dims,
)


def _union_find_components(
    items: tuple[str, ...], constraint_groups: list[list[str]]
) -> list[tuple[str, ...]]:
    """Partition ``items`` into connected components under ``constraint_groups``."""
    parent = {x: x for x in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for grp in constraint_groups:
        if len(grp) >= 2:
            head = grp[0]
            for other in grp[1:]:
                union(head, other)

    buckets: dict[str, list[str]] = {}
    for x in items:
        r = find(x)
        buckets.setdefault(r, []).append(x)
    return [tuple(v) for v in buckets.values()]


def _format_lin_constraint(c: _LinConstraint) -> str:
    terms: list[str] = []
    if c.const != 0 or not c.coeffs:
        terms.append(str(c.const))
    for k, v in c.coeffs:
        if v == 1:
            terms.append(f"+ {k}" if terms else k)
        elif v == -1:
            terms.append(f"- {k}")
        elif v > 0:
            terms.append(f"+ {v}*{k}" if terms else f"{v}*{k}")
        else:
            terms.append(f"- {-v}*{k}")
    lhs = " ".join(terms)
    return f"{lhs} = 0" if c.is_eq else f"{lhs} >= 0"


def _isl_body(is_false: bool, constraints: tuple[_LinConstraint, ...]) -> str:
    if is_false:
        return "false"
    if constraints:
        return " and ".join(_format_lin_constraint(c) for c in constraints)
    return "true"


def _parsed_set_to_isl(parsed: _ParsedSet, ctx: Any) -> Any:
    import islpy as isl

    p_prefix = f"[{', '.join(parsed.params)}] -> " if parsed.params else ""
    body = _isl_body(parsed.is_false, parsed.constraints)
    return isl.Set.read_from_str(
        ctx, f"{p_prefix}{{ [{', '.join(parsed.dims)}] : {body} }}"
    )


def _parsed_map_to_isl(piece: _ParsedMapPiece, ctx: Any) -> Any:
    import islpy as isl

    p_prefix = f"[{', '.join(piece.params)}] -> " if piece.params else ""
    body = _isl_body(piece.is_false, piece.constraints)
    in_list = ", ".join(piece.in_dims)
    out_list = ", ".join(piece.out_dims)
    return isl.Map.read_from_str(
        ctx, f"{p_prefix}{{ [{in_list}] -> [{out_list}] : {body} }}"
    )


def _direct_linear_subsumption(b_small: _ParsedSet, b_large: _ParsedSet) -> bool:
    """Return ``True`` only when every constraint of ``b_large`` is provably implied
    by a direct or rank-2 Farkas sum of constraints of ``b_small`` (zero ISL calls)."""
    if b_large.is_false:
        return False
    # Map coeffs -> sharpest const for `const + sum >= 0` (smaller is stronger)
    best_ineq: dict[tuple[tuple[str, int], ...], int] = {}
    eq_consts: dict[tuple[tuple[str, int], ...], int] = {}
    ineq_list: list[tuple[int, tuple[tuple[str, int], ...]]] = []

    def add_ineq(const: int, coeffs: tuple[tuple[str, int], ...]) -> None:
        prev = best_ineq.get(coeffs)
        if prev is None or const < prev:
            best_ineq[coeffs] = const

    for c in b_small.constraints:
        add_ineq(c.const, c.coeffs)
        ineq_list.append((c.const, c.coeffs))
        if c.is_eq:
            eq_consts[c.coeffs] = c.const
            neg = tuple((k, -v) for k, v in c.coeffs)
            add_ineq(-c.const, neg)
            ineq_list.append((-c.const, neg))
            eq_consts[neg] = -c.const

    # Fast check before building rank-2 sums
    missing: list[_LinConstraint] = []
    for c in b_large.constraints:
        if c.is_eq:
            if eq_consts.get(c.coeffs) != c.const:
                return False
        else:
            known = best_ineq.get(c.coeffs)
            if known is None or c.const < known:
                missing.append(c)
    if not missing:
        return True

    # Rank-2 Farkas certificates: c1 + c2 >= 0 is implied whenever c1 >= 0 and c2 >= 0!
    if len(ineq_list) <= 12:
        n_iq = len(ineq_list)
        for i in range(n_iq):
            c1, d1 = ineq_list[i]
            dict1 = dict(d1)
            for j in range(i + 1, n_iq):
                c2, d2 = ineq_list[j]
                sum_d = dict(dict1)
                for k, v in d2:
                    sum_d[k] = sum_d.get(k, 0) + v
                add_ineq(c1 + c2, _sorted_items(sum_d))
        for c in missing:
            known = best_ineq.get(c.coeffs)
            if known is None or c.const < known:
                return False
        return True
    return False


def _try_concrete_nonempty_witness(block: _ParsedSet) -> bool:
    """Return ``True`` only if an explicit integer witness satisfies all bounds."""
    if block.is_false:
        return False
    # Try simple canonical integer assignments (all 0s for dims, positive for params)
    for p_val in (64, 8, 1, 0):
        env: dict[str, int] = dict.fromkeys(block.params, p_val)
        for d in block.dims:
            env[d] = 0
        ok = True
        for c in block.constraints:
            val = c.const + sum(v * env[k] for k, v in c.coeffs)
            if (c.is_eq and val != 0) or (not c.is_eq and val < 0):
                ok = False
                break
        if ok:
            return True
    return False


def _solve_block_empty(block: _ParsedSet, ctx: Any) -> bool:
    """Solve emptiness of one factored block via Tier 1 -> Tier 2 -> witness -> ISL."""
    box = _extract_box(block)
    if box is not None:
        res = _box_is_empty(box)
        if res is not None:
            return res
    dbm = _extract_dbm(block)
    if dbm is not None:
        return _dbm_is_empty(dbm)
    if _try_concrete_nonempty_witness(block):
        return False
    from loopty.verify.isl_quota import isl_quota

    sub_set = _parsed_set_to_isl(block, ctx)
    with isl_quota(ctx, label="oracle.tier3.is_empty", objects=(sub_set,)):
        return bool(sub_set.is_empty())


def _try_nonparam_subset_counterexample(
    b_small: _ParsedSet, b_large: _ParsedSet
) -> tuple[int, ...] | None:
    """Fast O(d) probe for a concrete counterexample in ``b_small \\ b_large``."""
    if b_small.params or b_small.is_false:
        return None
    lo: dict[str, int] = {}
    hi: dict[str, int] = {}
    for c in b_small.constraints:
        if len(c.coeffs) == 1:
            k, vc = c.coeffs[0]
            if c.is_eq:
                if c.const % vc != 0:
                    return None
                v = -c.const // vc
                lo[k] = max(lo.get(k, v), v)
                hi[k] = min(hi.get(k, v), v)
            elif vc > 0:
                v = -(c.const // vc)
                lo[k] = max(lo.get(k, v), v)
            else:
                v = c.const // (-vc)
                hi[k] = min(hi.get(k, v), v)
    # Also derive simple upper-bound hints from 2-var constraints `c - x - y >= 0`
    for c in b_small.constraints:
        if not c.is_eq and len(c.coeffs) == 2:
            (k1, v1), (k2, v2) = c.coeffs
            if v1 == -1 and v2 == -1:
                if k2 in lo:
                    ub1 = c.const - lo[k2]
                    hi[k1] = max(hi.get(k1, ub1), ub1)
                if k1 in lo:
                    ub2 = c.const - lo[k1]
                    hi[k2] = max(hi.get(k2, ub2), ub2)
    dims = b_small.dims
    lo_vec = [lo.get(d, 0) for d in dims]
    hi_vec = [hi.get(d, lo_vec[i]) for i, d in enumerate(dims)]

    candidates: list[list[int]] = [lo_vec, hi_vec]
    for i in range(len(dims)):
        v1 = list(lo_vec)
        v1[i] = hi_vec[i]
        candidates.append(v1)
        v2 = list(hi_vec)
        v2[i] = lo_vec[i]
        candidates.append(v2)

    for cand in candidates:
        env = dict(zip(dims, cand, strict=True))
        in_small = True
        for c in b_small.constraints:
            val = c.const + sum(v * env[k] for k, v in c.coeffs)
            if (c.is_eq and val != 0) or (not c.is_eq and val < 0):
                in_small = False
                break
        if not in_small:
            continue
        if b_large.is_false:
            return tuple(cand)
        for c in b_large.constraints:
            val = c.const + sum(v * env[k] for k, v in c.coeffs)
            if (c.is_eq and val != 0) or (not c.is_eq and val < 0):
                return tuple(cand)
    return None


def _solve_block_subset(
    b_small: _ParsedSet, b_large: _ParsedSet, ctx: Any
) -> tuple[bool, tuple[int, ...] | None]:
    """Solve ``b_small <= b_large`` on one factored coordinate block."""
    box_s = _extract_box(b_small)
    box_l = _extract_box(b_large)
    if box_s is not None and box_l is not None:
        res = _box_is_subset(box_s, box_l)
        if res is not None:
            return res
    dbm_s = _extract_dbm(b_small)
    dbm_l = _extract_dbm(b_large)
    if dbm_s is not None and dbm_l is not None:
        return _dbm_is_subset(dbm_s, dbm_l)
    if _direct_linear_subsumption(b_small, b_large):
        return True, None
    ce = _try_nonparam_subset_counterexample(b_small, b_large)
    if ce is not None:
        return False, ce
    from loopty.verify.isl_quota import isl_quota

    s_isl = _parsed_set_to_isl(b_small, ctx)
    l_isl = _parsed_set_to_isl(b_large, ctx)
    with isl_quota(ctx, label="oracle.tier3.is_subset", objects=(s_isl, l_isl)):
        diff = s_isl.subtract(l_isl)
        if diff.is_empty():
            return True, None
        if not b_small.params:
            dt = _get_dim_type()
            pt = diff.sample_point()
            coords = tuple(
                pt.get_coordinate_val(dt.set, k).to_python()
                for k in range(len(b_small.dims))
            )
            return False, coords
        return False, None


def _sample_block_point(block: _ParsedSet, ctx: Any) -> tuple[int, ...] | None:
    """Sample one concrete point from a non-parametric non-empty block."""
    if block.params:
        return None
    box = _extract_box(block)
    if box is not None and _box_is_empty(box) is False:
        pt: list[int] = []
        for ls, us in zip(box.lowers, box.uppers, strict=True):
            if ls:
                pt.append(max(e[0] for e in ls))
            elif us:
                pt.append(min(e[0] for e in us))
            else:
                pt.append(0)
        return tuple(pt)
    dbm = _extract_dbm(block)
    if dbm is not None:
        sol = _dbm_sample_solution(len(dbm.nodes), list(dbm.edges))
        if sol is not None:
            return tuple(sol[1:])
    import islpy as isl

    from loopty.verify.isl_quota import isl_quota

    s_isl = _parsed_set_to_isl(block, ctx)
    with isl_quota(ctx, label="oracle.tier3.sample", objects=(s_isl,)):
        if s_isl.is_empty():
            return None
        pt_obj = s_isl.sample_point()
        return tuple(
            pt_obj.get_coordinate_val(isl.dim_type.set, k).to_python()
            for k in range(len(block.dims))
        )


def _partition_constraints_by_blocks(
    constraints: tuple[_LinConstraint, ...],
    blocks: list[tuple[str, ...]],
) -> tuple[list[list[_LinConstraint]], list[set[str]], bool]:
    """Split linear constraints across coordinate blocks; report param disjointness."""
    dim_to_block = {d: bi for bi, b_dims in enumerate(blocks) for d in b_dims}
    block_cs: list[list[_LinConstraint]] = [[] for _ in blocks]
    block_params: list[set[str]] = [set() for _ in blocks]
    pure_param_cs: list[_LinConstraint] = []
    for c in constraints:
        touched_b = {dim_to_block[k] for k, _ in c.coeffs if k in dim_to_block}
        touched_p = {k for k, _ in c.coeffs if k not in dim_to_block}
        if not touched_b:
            pure_param_cs.append(c)
        elif len(touched_b) == 1:
            bi = next(iter(touched_b))
            block_cs[bi].append(c)
            block_params[bi].update(touched_p)
        else:  # pragma: no cover - union-find guarantees <= 1 block per constraint
            raise AssertionError("constraint crosses blocks")

    def _are_disjoint() -> bool:
        seen: set[str] = set()
        for bp in block_params:
            if seen & bp:
                return False
            seen.update(bp)
        return True

    disjoint = _are_disjoint()
    for pc in pure_param_cs:
        pc_p = {k for k, _ in pc.coeffs}
        owners = [bi for bi, bp in enumerate(block_params) if bp & pc_p]
        if len(owners) == 1:
            block_cs[owners[0]].append(pc)
            block_params[owners[0]].update(pc_p)
        else:
            disjoint = False
            for bi in range(len(blocks)):
                block_cs[bi].append(pc)
                block_params[bi].update(pc_p)
    if disjoint:
        disjoint = _are_disjoint()
    return block_cs, block_params, disjoint


def _partition_set_constraints(
    parsed: _ParsedSet,
    blocks: list[tuple[str, ...]],
) -> tuple[list[_ParsedSet], bool]:
    """Split ``parsed`` into per-block sets and report ``disjoint_params``."""
    block_cs, block_params, disjoint_params = _partition_constraints_by_blocks(
        parsed.constraints, blocks
    )

    sub_sets: list[_ParsedSet] = []
    for bi, b_dims in enumerate(blocks):
        ordered_params = tuple(p for p in parsed.params if p in block_params[bi])
        sub_sets.append(
            _ParsedSet("", ordered_params, b_dims, tuple(block_cs[bi]), parsed.is_false)
        )
    return sub_sets, disjoint_params


def _tier3_is_empty_parsed(parsed: _ParsedSet, ctx: Any) -> FastDecision | None:
    if len(parsed.dims) < 2:
        return None
    dim_set = set(parsed.dims)
    groups = [[k for k, _ in c.coeffs if k in dim_set] for c in parsed.constraints]
    blocks = _union_find_components(parsed.dims, groups)
    if len(blocks) < 2:
        return None
    # O(|C|) sound witness check: an explicit integer assignment satisfying all
    # constraints proves non-emptiness without partitioning or solving blocks!
    if _try_concrete_nonempty_witness(parsed):
        return FastDecision(False, "tier3")
    sub_sets, disjoint_params = _partition_set_constraints(parsed, blocks)
    for sub in sub_sets:
        if _solve_block_empty(sub, ctx):
            return FastDecision(True, "tier3")
    if disjoint_params:
        return FastDecision(False, "tier3")
    return None


def _tier3_is_empty(a_set: Any) -> FastDecision | None:
    """Factor a multi-dimensional set into independent coordinate blocks."""
    parsed = _parse_single_set(a_set)
    if parsed is None:
        return None
    return _tier3_is_empty_parsed(parsed, a_set.get_ctx())


def _tier3_is_subset_parsed(
    p_small: _ParsedSet, p_large: _ParsedSet, ctx: Any
) -> FastDecision | None:
    if p_small.is_false:
        return FastDecision(True, "tier3")
    if len(p_small.dims) < 2:
        return None
    if p_large.is_false:
        p_large = _ParsedSet(p_small.tuple_name, p_small.params, p_small.dims, (), True)
    elif p_large.dims != p_small.dims:
        p_large = _rename_parsed_set_dims(p_large, p_small.dims)

    dim_set = set(p_small.dims)
    groups = [
        [k for k, _ in c.coeffs if k in dim_set]
        for c in (*p_small.constraints, *p_large.constraints)
    ]
    blocks = _union_find_components(p_small.dims, groups)
    if len(blocks) < 2:
        return None

    # O(|C|) direct constraint subsumption on separable product sets avoids
    # partitioning and solving every block independently when every bound of
    # p_large is already implied directly by p_small!
    if not p_large.is_false and _direct_linear_subsumption(p_small, p_large):
        return FastDecision(True, "tier3")

    subs_s, disj_s = _partition_set_constraints(p_small, blocks)
    subs_l, disj_l = _partition_set_constraints(p_large, blocks)
    disjoint_params = disj_s and disj_l
    if disjoint_params:
        for bi in range(len(blocks)):
            ps_i = set(subs_s[bi].params) | set(subs_l[bi].params)
            for bj in range(bi + 1, len(blocks)):
                ps_j = set(subs_s[bj].params) | set(subs_l[bj].params)
                if ps_i & ps_j:
                    disjoint_params = False
                    break
            if not disjoint_params:
                break

    aligned_pairs: list[tuple[_ParsedSet, _ParsedSet]] = []
    for bi in range(len(blocks)):
        s_b, l_b = subs_s[bi], subs_l[bi]
        merged_p = tuple(
            p for p in p_small.params if p in s_b.params or p in l_b.params
        )
        aligned_pairs.append(
            (
                _ParsedSet("", merged_p, s_b.dims, s_b.constraints, s_b.is_false),
                _ParsedSet("", merged_p, l_b.dims, l_b.constraints, l_b.is_false),
            )
        )

    for s_b, _l_b in aligned_pairs:
        if _solve_block_empty(s_b, ctx):
            return FastDecision(True, "tier3")

    failing_block: tuple[int, tuple[int, ...] | None] | None = None
    for bi, (s_b, l_b) in enumerate(aligned_pairs):
        ok, b_witness = _solve_block_subset(s_b, l_b, ctx)
        if not ok:
            if failing_block is None:
                failing_block = (bi, b_witness)
            if not disjoint_params:
                return None

    if failing_block is None:
        return FastDecision(True, "tier3")

    fail_idx, fail_witness = failing_block
    if not p_small.params and fail_witness is not None:
        coord_map: dict[str, int] = {}
        for bi, (s_b, _l_b) in enumerate(aligned_pairs):
            if bi == fail_idx:
                pts = fail_witness
            else:
                pts = _sample_block_point(s_b, ctx)
                if pts is None:
                    return FastDecision(False, "tier3", witness=None)
            for d_name, val in zip(s_b.dims, pts, strict=True):
                coord_map[d_name] = val
        full_witness = tuple(coord_map[d] for d in p_small.dims)
        return FastDecision(False, "tier3", witness=full_witness)
    return FastDecision(False, "tier3", witness=None)


def _tier3_is_subset(small: Any, large: Any) -> FastDecision | None:
    """Factor ``small <= large`` across independent coordinate blocks."""
    pair = _parse_subset_pair(small, large)
    if pair is None:
        return None
    p_small, p_large = pair
    if p_large is None:
        return FastDecision(True, "tier3")
    return _tier3_is_subset_parsed(p_small, p_large, small.get_ctx())


def _tier3_is_bijective_piece(piece: _ParsedMapPiece, ctx: Any) -> FastDecision | None:
    """Factor one parsed single-basic-map into independent coordinate blocks."""
    all_dims = piece.in_dims + piece.out_dims
    if len(all_dims) < 2:
        return None
    dim_set = set(all_dims)
    groups = [[k for k, _ in c.coeffs if k in dim_set] for c in piece.constraints]
    blocks = _union_find_components(all_dims, groups)
    if len(blocks) < 2:
        return None

    in_set = set(piece.in_dims)
    out_set = set(piece.out_dims)
    block_cs, block_params, disjoint_params = _partition_constraints_by_blocks(
        piece.constraints, blocks
    )

    from loopty.verify.isl_quota import isl_quota

    all_bij = True
    any_empty = False
    sub_pieces: list[_ParsedMapPiece] = []
    for bi, b_dims in enumerate(blocks):
        b_in = tuple(d for d in b_dims if d in in_set)
        b_out = tuple(d for d in b_dims if d in out_set)
        b_params = tuple(p for p in piece.params if p in block_params[bi])
        sub_piece = _ParsedMapPiece(
            "", "", b_params, b_in, b_out, tuple(block_cs[bi]), False
        )
        sub_pieces.append(sub_piece)
        form = _extract_map_func_form(sub_piece)
        if form is not None and _func_form_is_bijective(form):
            continue
        sub_map = _parsed_map_to_isl(sub_piece, ctx)
        with isl_quota(ctx, label="oracle.tier3.is_bijective", objects=(sub_map,)):
            if sub_map.is_empty():
                any_empty = True
                break
            if not sub_map.is_bijective():
                all_bij = False
                if not disjoint_params:
                    return None

    if any_empty or all_bij:
        return FastDecision(True, "tier3")
    if disjoint_params:
        for sp in sub_pieces:
            wrapped = _ParsedSet(
                "", sp.params, sp.in_dims + sp.out_dims, sp.constraints, sp.is_false
            )
            if _solve_block_empty(wrapped, ctx):
                return FastDecision(True, "tier3")
        return FastDecision(False, "tier3")
    return None


def _tier3_is_bijective(a_map: Any) -> FastDecision | None:
    """Factor a multi-dimensional single-basic-map into independent blocks."""
    pieces = _parse_map_pieces(a_map, max_pieces=1)
    if pieces is None or len(pieces) != 1:
        return None
    return _tier3_is_bijective_piece(pieces[0], a_map.get_ctx())
