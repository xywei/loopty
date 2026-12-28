"""Tier 2 Difference-Bound Matrix (DBM) and monotonicity solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cache import FastDecision, _is_basic_isl_map
from .parser import (
    _get_map_pieces_cached,
    _LinConstraint,
    _parse_single_set,
    _ParsedMapPiece,
    _ParsedSet,
)
from .tier1_box import _parse_subset_pair
from .tier1_maps import _extract_map_func_form, _MapFuncForm


@dataclass(frozen=True)
class _DBM:
    """Integer Difference-Bound system over vertices ``V = [0] + params + dims``."""

    nodes: tuple[str, ...]  # ("__zero__", *params, *dims)
    n_params: int
    n_dims: int
    # Raw edges before closure: list of (a, b, w)
    edges: tuple[tuple[int, int, int], ...]
    trivially_empty: bool = False
    raw_min: dict[tuple[int, int], int] | None = None


def _dbm_direct_subset(small: _DBM, large: _DBM) -> bool:
    """Fast O(|E_large|) sound check: every edge of ``large`` is in ``small``."""
    if large.trivially_empty:
        return False
    raw = small.raw_min
    if raw is None:
        raw = {}
        for a, b, w in small.edges:
            prev = raw.get((a, b))
            if prev is None or w < prev:
                raw[(a, b)] = w
    for a, b, w_b in large.edges:
        if a == b:
            if w_b < 0:
                return False
            continue
        w_s = raw.get((a, b))
        if w_s is None or w_s > w_b:
            return False
    return True


def _extract_dbm(parsed: _ParsedSet) -> _DBM | None:
    """Extract an integer DBM from ``parsed``, or ``None`` if non-DBM."""
    if parsed.is_false:
        return _DBM(
            ("__zero__", *parsed.params, *parsed.dims),
            len(parsed.params),
            len(parsed.dims),
            (),
            trivially_empty=True,
        )
    nodes = ("__zero__", *parsed.params, *parsed.dims)
    idx = {name: i for i, name in enumerate(nodes)}
    edges: list[tuple[int, int, int]] = []

    for c in parsed.constraints:
        n_vars = len(c.coeffs)
        if n_vars == 0:
            if (c.is_eq and c.const != 0) or (not c.is_eq and c.const < 0):
                return _DBM(
                    nodes,
                    len(parsed.params),
                    len(parsed.dims),
                    (),
                    trivially_empty=True,
                )
            continue
        if n_vars == 1:
            v_name, vc = c.coeffs[0]
            vi = idx[v_name]
            if c.is_eq:
                if c.const % vc != 0:
                    return _DBM(
                        nodes,
                        len(parsed.params),
                        len(parsed.dims),
                        (),
                        trivially_empty=True,
                    )
                val = -c.const // vc
                edges.append((0, vi, val))  # v - 0 <= val
                edges.append((vi, 0, -val))  # 0 - v <= -val
            elif vc > 0:
                # vc * v + const >= 0 ==> v >= -(const // vc) ==> 0 - v <= const // vc
                edges.append((vi, 0, c.const // vc))
            else:
                # -b * v + const >= 0  ==>  v <= const // b  ==>  v - 0 <= const // b
                edges.append((0, vi, c.const // (-vc)))
        elif n_vars == 2:
            (v1, c1), (v2, c2) = c.coeffs
            if c1 == 1 and c2 == -1:
                # v1 - v2 + const >= 0  ==>  v2 - v1 <= const
                i1, i2 = idx[v1], idx[v2]
                edges.append((i1, i2, c.const))
                if c.is_eq:
                    edges.append((i2, i1, -c.const))
            elif c1 == -1 and c2 == 1:
                # v2 - v1 + const >= 0  ==>  v1 - v2 <= const
                i1, i2 = idx[v1], idx[v2]
                edges.append((i2, i1, c.const))
                if c.is_eq:
                    edges.append((i1, i2, -c.const))
            else:
                return None
        else:
            return None

    raw_min: dict[tuple[int, int], int] = {}
    for a, b, w in edges:
        prev = raw_min.get((a, b))
        if prev is None or w < prev:
            raw_min[(a, b)] = w
    return _DBM(
        nodes, len(parsed.params), len(parsed.dims), tuple(edges), False, raw_min
    )


def _dbm_close(
    n_nodes: int, edges: tuple[tuple[int, int, int], ...]
) -> tuple[list[list[int | None]], bool]:
    """Compute exact Floyd-Warshall DBM closure ``dist[a][b]`` + negative-cycle flag."""
    dist: list[list[int | None]] = [[None] * n_nodes for _ in range(n_nodes)]
    for i in range(n_nodes):
        dist[i][i] = 0
    for a, b, w in edges:
        cur = dist[a][b]
        if cur is None or w < cur:
            dist[a][b] = w
        if a == b and w < 0:
            return dist, True

    # Sparse-aware Floyd-Warshall: skip unused vertices and None entries.
    for k in range(n_nodes):
        row_k = dist[k]
        # Collect vertices j reachable from k (with j != k)
        out_k = [(j, w) for j, w in enumerate(row_k) if w is not None and j != k]
        if not out_k:
            continue
        for i in range(n_nodes):
            d_ik = dist[i][k]
            if d_ik is None or i == k:
                continue
            row_i = dist[i]
            for j, d_kj in out_k:
                cand = d_ik + d_kj
                cur = row_i[j]
                if cur is None or cand < cur:
                    row_i[j] = cand
                    if i == j and cand < 0:
                        return dist, True
    return dist, False


def _dbm_sample_solution(
    n_nodes: int, edges: list[tuple[int, int, int]]
) -> list[int] | None:
    """Find an exact integer solution ``v[0..n-1]`` with ``v[0] = 0``."""
    # Start all potentials at 0 (equivalent to super-source with 0-weight edges).
    v = [0] * n_nodes
    for _ in range(n_nodes):
        changed = False
        for a, b, w in edges:
            # Constraint: v[b] - v[a] <= w  ==>  v[b] <= v[a] + w
            if v[b] > v[a] + w:
                v[b] = v[a] + w
                changed = True
        if not changed:
            break
    else:
        return None  # Negative cycle
    shift = v[0]
    return [x - shift for x in v]


def _dbm_is_empty(dbm: _DBM) -> bool:
    if dbm.trivially_empty:
        return True
    _dist, neg_cycle = _dbm_close(len(dbm.nodes), dbm.edges)
    return neg_cycle


def _dbm_subset_closed(
    small: _DBM, dist_s: list[list[int | None]], large: _DBM
) -> tuple[bool, tuple[int, ...] | None]:
    """Exact DBM subset decision given pre-closed ``dist_s`` for ``small``."""
    n_nodes = len(small.nodes)
    if large.trivially_empty:
        if small.n_params == 0:
            sol = _dbm_sample_solution(n_nodes, list(small.edges))
            if sol is not None:
                return False, tuple(sol[1 + small.n_params :])
        return False, None
    for a, b, w_b in large.edges:
        w_s = dist_s[a][b]
        if w_s is None or w_s > w_b:
            if small.n_params == 0:
                sol = _dbm_sample_solution(
                    n_nodes, [*small.edges, (b, a, -(w_b + 1))]
                )
                if sol is not None:
                    return False, tuple(sol[1 + small.n_params :])
            return False, None
    return True, None


def _dbm_is_subset(small: _DBM, large: _DBM) -> tuple[bool, tuple[int, ...] | None]:
    """Exact DBM subset decision: ``small <= large``."""
    if small.trivially_empty:
        return True, None
    if _dbm_direct_subset(small, large):
        return True, None
    dist_s, neg_cycle = _dbm_close(len(small.nodes), small.edges)
    if neg_cycle:
        return True, None
    return _dbm_subset_closed(small, dist_s, large)


def _tier2_is_empty(a_set: Any) -> FastDecision | None:
    parsed = _parse_single_set(a_set)
    dbm = _extract_dbm(parsed) if parsed is not None else None
    return None if dbm is None else FastDecision(_dbm_is_empty(dbm), "tier2")


def _tier2_is_subset(small: Any, large: Any) -> FastDecision | None:
    pair = _parse_subset_pair(small, large)
    if pair is None:
        return None
    p_small, p_large = pair
    if p_large is None:
        return FastDecision(True, "tier2")
    dbm_s = _extract_dbm(p_small)
    if dbm_s is None:
        return None
    if not p_large.is_false and p_large.dims != p_small.dims:
        p_large = _rename_parsed_set_dims(p_large, p_small.dims)
    dbm_l = _extract_dbm(p_large)
    if dbm_l is None:
        return None
    ok, witness = _dbm_is_subset(dbm_s, dbm_l)
    return FastDecision(ok, "tier2", witness=witness)


def _rename_parsed_set_dims(
    parsed: _ParsedSet, target_dims: tuple[str, ...]
) -> _ParsedSet:
    mapping = dict(zip(parsed.dims, target_dims, strict=True))
    new_cs = tuple(
        _LinConstraint(
            c.const,
            tuple(sorted((mapping.get(k, k), v) for k, v in c.coeffs)),
            c.is_eq,
        )
        for c in parsed.constraints
    )
    return _ParsedSet(
        parsed.tuple_name, parsed.params, target_dims, new_cs, parsed.is_false
    )


def _build_schedule_time_fns(
    schedule: Any,
) -> tuple[bool, dict[int | None, _MapFuncForm]] | None:
    """Parse ``schedule`` into single-piece (key ``None``) or tag-keyed forms."""
    pieces = _get_map_pieces_cached(schedule, max_pieces=16)
    if pieces is None or not pieces:
        return None
    if len(pieces) == 1:
        form = _extract_map_func_form(pieces[0])
        if form is None:
            return None
        if form.fixed_in0 is not None:
            return True, {form.fixed_in0: form}
        return False, {None: form}
    table: dict[int | None, _MapFuncForm] = {}
    for piece in pieces:
        form = _extract_map_func_form(piece)
        if form is None or form.fixed_in0 is None or form.fixed_in0 in table:
            return None
        table[form.fixed_in0] = form
    return True, table


def _eval_lin_in_dep(
    expr_const: int,
    expr_coeffs: dict[str, int],
    dim_map: dict[str, str],
) -> tuple[int, dict[str, int]]:
    """Substitute schedule input dims using ``dim_map`` (sched_in -> dep_var)."""
    out: dict[str, int] = {}
    for k, v in expr_coeffs.items():
        nk = dim_map.get(k, k)
        out[nk] = out.get(nk, 0) + v
    return expr_const, {k: v for k, v in out.items() if v != 0}


def _extract_dep_subst(
    dep: _ParsedMapPiece,
) -> dict[str, tuple[int, dict[str, int]]] | None:
    """Extract exact affine sink-in-terms-of-source substitutions when total."""
    in_or_param = set(dep.in_dims) | set(dep.params)
    out_set = set(dep.out_dims)
    subst: dict[str, tuple[int, dict[str, int]]] = {}
    for c in dep.constraints:
        if not c.is_eq:
            continue
        out_terms = [(k, v) for k, v in c.coeffs if k in out_set]
        if len(out_terms) == 1 and abs(out_terms[0][1]) == 1:
            ov, oc = out_terms[0]
            rest = {k: -oc * v for k, v in c.coeffs if k != ov}
            if all(k in in_or_param for k in rest):
                subst[ov] = (-oc * c.const, rest)
    return subst if len(subst) == len(dep.out_dims) else None


def _diff_sign_from_subst(
    diff_const: int,
    diff_coeffs: dict[str, int],
    dep_in_eqs: dict[str, int],
) -> tuple[int | None, int | None]:
    """Evaluate ``diff`` after substituting any fixed input constants."""
    c = diff_const
    rem: dict[str, int] = {}
    for k, v in diff_coeffs.items():
        if k in dep_in_eqs:
            c += v * dep_in_eqs[k]
        else:
            rem[k] = v
    if not rem:
        return c, c
    return None, None


def _diff_sign_from_dbm(
    diff_const: int,
    diff_coeffs: dict[str, int],
    dbm: _DBM,
    dist: list[list[int | None]],
) -> tuple[int | None, int | None]:
    """Compute exact ``(min_val, max_val)`` of a 0/1/2-var difference under ``dist``."""
    if not diff_coeffs:
        return diff_const, diff_const
    node_idx = {name: i for i, name in enumerate(dbm.nodes)}
    items = list(diff_coeffs.items())
    if len(items) == 1:
        v, coeff = items[0]
        vi = node_idx.get(v)
        if vi is None:
            return None, None
        # v <= dist[0][vi],  -v <= dist[vi][0]  ==>  v >= -dist[vi][0]
        lo_v = -dist[vi][0] if dist[vi][0] is not None else None
        hi_v = dist[0][vi]
        if coeff > 0:
            mn = (diff_const + coeff * lo_v) if lo_v is not None else None
            mx = (diff_const + coeff * hi_v) if hi_v is not None else None
            return mn, mx
        mn = (diff_const + coeff * hi_v) if hi_v is not None else None
        mx = (diff_const + coeff * lo_v) if lo_v is not None else None
        return mn, mx
    if len(items) == 2:
        (v1, c1), (v2, c2) = items
        i1, i2 = node_idx.get(v1), node_idx.get(v2)
        if i1 is None or i2 is None:
            return None, None
        if c1 == 1 and c2 == -1:
            # v1 - v2: min = -dist[i1][i2], max = dist[i2][i1]
            mn = (diff_const - dist[i1][i2]) if dist[i1][i2] is not None else None
            mx = (diff_const + dist[i2][i1]) if dist[i2][i1] is not None else None
            return mn, mx
        if c1 == -1 and c2 == 1:
            # v2 - v1: min = -dist[i2][i1], max = dist[i1][i2]
            mn = (diff_const - dist[i2][i1]) if dist[i2][i1] is not None else None
            mx = (diff_const + dist[i1][i2]) if dist[i1][i2] is not None else None
            return mn, mx
    return None, None


def _check_piece_monotone(
    src_form: _MapFuncForm,
    dst_form: _MapFuncForm,
    dep: _ParsedMapPiece,
) -> tuple[bool | None, str]:
    """Check if ``T_src(x) <_{lex} T_dst(x')`` holds on dependence piece ``dep``."""
    src_out_dims = src_form.piece.out_dims
    dst_out_dims = dst_form.piece.out_dims
    if len(src_out_dims) != len(dst_out_dims):
        return None, ""
    if len(src_form.piece.in_dims) != len(dep.in_dims):
        return None, ""
    if len(dst_form.piece.in_dims) != len(dep.out_dims):
        return None, ""
    if src_form.piece.in_tuple_name != dep.in_tuple_name:
        return None, ""
    if dst_form.piece.in_tuple_name != dep.out_tuple_name:
        return None, ""
    # Guard against parameter/variable name collision between schedule and dep.
    dep_vars = set(dep.in_dims) | set(dep.out_dims)
    if (set(src_form.piece.params) | set(dst_form.piece.params)) & dep_vars:
        return None, ""

    src_map = dict(zip(src_form.piece.in_dims, dep.in_dims, strict=True))
    dst_map = dict(zip(dst_form.piece.in_dims, dep.out_dims, strict=True))

    subst = _extract_dep_subst(dep)
    dbm: _DBM | None = None
    dbm_dist: list[list[int | None]] | None = None
    dbm_checked = False

    def ensure_dbm() -> bool:
        nonlocal dbm, dbm_dist, dbm_checked
        if not dbm_checked:
            dbm_checked = True
            all_dims = dep.in_dims + dep.out_dims
            as_set = _ParsedSet("", dep.params, all_dims, dep.constraints, dep.is_false)
            dbm = _extract_dbm(as_set)
            if dbm is not None and not dbm.trivially_empty:
                dbm_dist, neg_cycle = _dbm_close(len(dbm.nodes), dbm.edges)
                if neg_cycle:
                    dbm_dist = None
                    return True  # empty dep piece -> vacuously monotone
            elif dbm is not None and dbm.trivially_empty:
                return True
        return False

    # Fixed input constants in dep (e.g. s = 1)
    dep_in_eqs: dict[str, int] = {}
    for c in dep.constraints:
        if c.is_eq and len(c.coeffs) == 1:
            k, vc = c.coeffs[0]
            if c.const % vc == 0:
                dep_in_eqs[k] = -c.const // vc

    # Index Euclidean splits by outer/inner var name for both src & dst
    src_split_by_outer = {sp.outer_var: sp for sp in src_form.splits}
    src_split_by_inner = {sp.inner_var: sp for sp in src_form.splits}
    dst_split_by_outer = {sp.outer_var: sp for sp in dst_form.splits}
    dst_split_by_inner = {sp.inner_var: sp for sp in dst_form.splits}

    used_tier = "tier1"
    # Map (src_inner_var, dst_inner_var) -> (diff_const, diff_coeffs) when outer tied
    tied_split_diffs: dict[tuple[str, str], tuple[int, dict[str, int]]] = {}

    def compute_diff(
        s_const: int,
        s_coeffs: dict[str, int],
        d_const: int,
        d_coeffs: dict[str, int],
    ) -> tuple[int, dict[str, int]]:
        sc, sd = _eval_lin_in_dep(s_const, s_coeffs, src_map)
        dc, dd = _eval_lin_in_dep(d_const, d_coeffs, dst_map)
        # If full_subst is available, substitute dep.out_dims -> dep.in_dims!
        if subst is not None:
            sub_dc = dc
            sub_dd: dict[str, int] = {}
            for k, v in dd.items():
                if k in subst:
                    kc, kd = subst[k]
                    sub_dc += v * kc
                    for ik, iv in kd.items():
                        sub_dd[ik] = sub_dd.get(ik, 0) + v * iv
                else:
                    sub_dd[k] = sub_dd.get(k, 0) + v
            dc, dd = sub_dc, {k: v for k, v in sub_dd.items() if v != 0}
        diff_c = dc - sc
        diff_d: dict[str, int] = dict(dd)
        for k, v in sd.items():
            diff_d[k] = diff_d.get(k, 0) - v
        return diff_c, {k: v for k, v in diff_d.items() if v != 0}

    def bound_diff(dc: int, dd: dict[str, int]) -> tuple[int | None, int | None]:
        nonlocal used_tier
        mn, mx = _diff_sign_from_subst(dc, dd, dep_in_eqs)
        if mn is not None and mx is not None:
            return mn, mx
        if ensure_dbm():
            used_tier = "tier2"
            return 1, 1  # Empty dependence piece -> strictly vacuously satisfied
        if dbm is not None and dbm_dist is not None:
            mn2, mx2 = _diff_sign_from_dbm(dc, dd, dbm, dbm_dist)
            if mn2 is not None or mx2 is not None:
                used_tier = "tier2"
                return mn2, mx2
        return None, None

    for k in range(len(src_out_dims)):
        s_var = src_out_dims[k]
        d_var = dst_out_dims[k]

        # Case A: both are direct affine outputs
        if s_var in src_form.affine_outs and d_var in dst_form.affine_outs:
            sc, sd = src_form.affine_outs[s_var]
            dc, dd = dst_form.affine_outs[d_var]
            diff_c, diff_d = compute_diff(sc, sd, dc, dd)
            mn, mx = bound_diff(diff_c, diff_d)
            if mn is not None and mn > 0:
                return True, used_tier
            if mn == 0 and mx == 0:
                continue
            return None, ""

        # Case B: both are matching Euclidean split outer dims with same divisor B
        if s_var in src_split_by_outer and d_var in dst_split_by_outer:
            sp_s = src_split_by_outer[s_var]
            sp_d = dst_split_by_outer[d_var]
            if sp_s.divisor != sp_d.divisor:
                return None, ""
            diff_c, diff_d = compute_diff(
                sp_s.base_const,
                dict(sp_s.base_coeffs),
                sp_d.base_const,
                dict(sp_d.base_coeffs),
            )
            mn, _mx = bound_diff(diff_c, diff_d)
            if mn is None or mn < 0:
                return None, ""
            if mn >= sp_s.divisor:
                return True, used_tier
            # Otherwise floor(E'/B) >= floor(E/B); on tie, inner diff == E' - E!
            tied_split_diffs[(sp_s.inner_var, sp_d.inner_var)] = (diff_c, diff_d)
            continue

        # Case C: both are matching Euclidean split inner dims whose outers tied
        if (
            s_var in src_split_by_inner
            and d_var in dst_split_by_inner
            and (s_var, d_var) in tied_split_diffs
        ):
            diff_c, diff_d = tied_split_diffs[(s_var, d_var)]
            mn, mx = bound_diff(diff_c, diff_d)
            if mn is not None and mn > 0:
                return True, used_tier
            if mn == 0 and mx == 0:
                continue
            return None, ""

        return None, ""

    # All schedule dimensions tied (T_src == T_dst): cannot be strictly forward
    # unless dep \ id is empty — bail cleanly to Tier 4 exact ISL!
    return None, ""


def _tier12_is_monotone(schedule: Any, deps: Any) -> FastDecision | None:
    """Tier 1/2 monotonicity verification for affine/tiled schedules & dependences."""
    if not (_is_basic_isl_map(schedule) and _is_basic_isl_map(deps)):
        return None
    if schedule.get_ctx() != deps.get_ctx():
        return None
    built = _build_schedule_time_fns(schedule)
    if built is None:
        return None
    is_tagged, sched_table = built

    # Strictly single basic map for untagged schedules (preserves quota tests on
    # multi-disjunct untagged dependences), and up to 16 tagged pieces for
    # statement-tagged multi-statement schedules.
    max_dep_pieces = 16 if is_tagged else 1
    dep_pieces = _get_map_pieces_cached(deps, max_pieces=max_dep_pieces)
    if dep_pieces is None:
        return None
    if not dep_pieces:
        return FastDecision(True, "tier1")

    highest_tier = "tier1"
    for dep in dep_pieces:
        if is_tagged:
            if not dep.in_dims or not dep.out_dims:
                return None
            # Extract fixed tags s_src = dep.in_dims[0], s_dst = dep.out_dims[0]
            s_src = _fixed_dim_const(dep.constraints, dep.in_dims[0])
            s_dst = _fixed_dim_const(dep.constraints, dep.out_dims[0])
            if s_src is None or s_dst is None:
                return None
            src_form = sched_table.get(s_src)
            dst_form = sched_table.get(s_dst)
            if src_form is None or dst_form is None:
                # Tagged schedule doesn't include s_src or s_dst -> empty after apply!
                continue
        else:
            src_form = sched_table.get(None)
            dst_form = src_form
            if src_form is None or dst_form is None:
                return None

        ok, piece_tier = _check_piece_monotone(src_form, dst_form, dep)
        if ok is not True:
            return None
        if piece_tier == "tier2":
            highest_tier = "tier2"

    return FastDecision(True, highest_tier)


def _fixed_dim_const(constraints: tuple[_LinConstraint, ...], var: str) -> int | None:
    for c in constraints:
        if c.is_eq and len(c.coeffs) == 1 and c.coeffs[0][0] == var:
            vc = c.coeffs[0][1]
            if c.const % vc == 0:
                return -c.const // vc
    return None
