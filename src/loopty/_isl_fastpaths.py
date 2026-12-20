"""Timsort-style guarded fast-path tiers for :mod:`loopty.oracle`.

Loopty's own :class:`~loopty.oracle.IslOracle` decides Presburger arithmetic
questions (emptiness, subset, bijectivity, monotonicity) that arise during
type checking and schedule verification. General Presburger elimination in
``isl`` handles arbitrary polyhedra, unions, and quasi-affine divs, but most
real verification queries have far simpler structure: identical operands,
axis-aligned boxes, 2-variable difference/triangular/sliding-window bounds, or
separable multi-dimensional products.

This module implements five strictly-ordered tiers mirroring Timsort's
guarded specialization philosophy:

* **Tier 0 (Canonical Structural / Trivial Cache)**: O(1) identity, ``isl``
  ``plain_*`` sound under-approximations (``plain_is_empty``,
  ``plain_is_universe``, ``plain_is_equal``, ``plain_is_injective``,
  ``plain_is_single_valued``), and a bounded thread-safe structural LRU cache.
* **Tier 1 (Axis-Aligned Hyper-Rectangle / Box Interval Solver)**: O(d)
  interval arithmetic for single-basic-set constant and symbolic-parameter
  boxes, plus affine/Euclidean-split bijectivity and monotone schedule checks
  (including statement-tagged multi-statement schedules).
* **Tier 2 (Difference-Bound / Triangular & Banded-Window Solver)**: Exact
  integer Difference-Bound Matrix (DBM) closure over ``{0} U params U dims``
  for 2-variable difference constraints (``0 <= j <= i``, ``i - W < j <= i``,
  diagonal shifts, inequality dependences) leveraging total unimodularity.
* **Tier 3 (Separable Product-Domain Decomposition)**: Union-find detection of
  independent coordinate blocks in multi-dimensional sets and maps, factoring
  5D–6D joint polyhedra into tiny independent 1D–2D sub-queries.
* **Tier 4 (Exact ISL Fallback)**: Handled by :mod:`loopty.oracle` under
  :func:`~loopty._isl_quota.isl_quota` whenever Tiers 0–3 return ``None`` or
  ``LOOPTY_ISL_FASTPATHS=0``.

**Soundness invariant**: Every fast path returns a decision ONLY when provably
equivalent to the exact ``isl`` decision, and returns ``None`` whenever any
structure falls outside its exact precondition.

**Lazy-import invariant**: This module has zero top-level imports of ``islpy``,
``loopy``, ``lanky``, or ``numpy``.
"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ENV_ISL_FASTPATHS",
    "FastDecision",
    "clear_oracle_fastpath_cache",
    "fast_is_bijection_on",
    "fast_is_bijective",
    "fast_is_empty",
    "fast_is_monotone",
    "fast_is_subset",
    "fastpaths_enabled",
    "oracle_fastpath_stats",
    "record_tier_hit",
    "reset_oracle_fastpath_stats",
]

#: Environment variable controlling Timsort fast-path tiers (``0`` disables).
ENV_ISL_FASTPATHS = "LOOPTY_ISL_FASTPATHS"

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})

_CACHE_CAPACITY = 1024

_ISL_DIM_TYPE: Any = None


def _get_dim_type() -> Any:
    """Lazily fetch and cache ``islpy.dim_type`` on first runtime use."""
    global _ISL_DIM_TYPE
    if _ISL_DIM_TYPE is None:
        import islpy as isl

        _ISL_DIM_TYPE = isl.dim_type
    return _ISL_DIM_TYPE


_LOCK = threading.Lock()
_STATS: dict[str, int] = {
    "tier0": 0,
    "tier1": 0,
    "tier2": 0,
    "tier3": 0,
    "tier4_isl": 0,
}
_STRUCT_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_SET_IR_CACHE: OrderedDict[Any, Any] = OrderedDict()
_MAP_IR_CACHE: OrderedDict[Any, Any] = OrderedDict()
_IR_CACHE_CAPACITY = 512


@dataclass(frozen=True)
class FastDecision:
    """Result of a guarded fast-path check.

    ``value`` is the provably exact boolean answer.
    ``tier`` names the tier that decided it (``"tier0"`` .. ``"tier3"``).
    ``witness`` optionally carries an exact concrete counterexample tuple for
    non-parametric refutations so callers can skip ``isl`` sampling as well.
    """

    value: bool
    tier: str
    witness: Any = None


def fastpaths_enabled() -> bool:
    """Return ``True`` unless ``LOOPTY_ISL_FASTPATHS`` explicitly disables tiers."""
    raw = os.environ.get(ENV_ISL_FASTPATHS)
    if raw is None or not raw.strip():
        return True
    token = raw.strip().lower()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(
        f"{ENV_ISL_FASTPATHS} must be a boolean toggle (0/1/false/true), got {raw!r}"
    )


def record_tier_hit(tier: str) -> None:
    """Increment the telemetry counter for ``tier``."""
    with _LOCK:
        _STATS[tier] = _STATS.get(tier, 0) + 1


def oracle_fastpath_stats() -> dict[str, Any]:
    """Return per-tier hit counts, total queries, fast-path hits, and hit rate."""
    with _LOCK:
        t0 = _STATS["tier0"]
        t1 = _STATS["tier1"]
        t2 = _STATS["tier2"]
        t3 = _STATS["tier3"]
        t4 = _STATS["tier4_isl"]
    fast_hits = t0 + t1 + t2 + t3
    total = fast_hits + t4
    return {
        "tier0": t0,
        "tier1": t1,
        "tier2": t2,
        "tier3": t3,
        "tier4_isl": t4,
        "fastpath_hits": fast_hits,
        "total": total,
        "hit_rate": (fast_hits / total) if total else 0.0,
    }


def clear_oracle_fastpath_cache() -> None:
    """Evict all entries from the Tier 0 structural and parsed-IR caches."""
    with _LOCK:
        _STRUCT_CACHE.clear()
        _SET_IR_CACHE.clear()
        _MAP_IR_CACHE.clear()


def reset_oracle_fastpath_stats(*, clear_cache: bool = False) -> None:
    """Reset per-tier telemetry counters to zero (optionally clearing cache)."""
    with _LOCK:
        for key in _STATS:
            _STATS[key] = 0
        if clear_cache:
            _STRUCT_CACHE.clear()
            _SET_IR_CACHE.clear()
            _MAP_IR_CACHE.clear()


# {{{ Tier 0: structural key & bounded LRU cache


class _StructKey:
    """Hashable structural key backed by ``isl`` hash and ``plain_is_equal``."""

    __slots__ = ("_hash", "value")

    def __init__(self, value: Any) -> None:
        self.value = value.copy()
        self._hash = hash(self.value)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _StructKey):
            return NotImplemented
        a, b = self.value, other.value
        return type(a) is type(b) and a.get_ctx() == b.get_ctx() and a.plain_is_equal(b)


def _is_basic_isl_set(obj: Any) -> bool:
    return type(obj).__name__ == "Set"


def _is_basic_isl_map(obj: Any) -> bool:
    return type(obj).__name__ == "Map"


def _cache_get(key: tuple[Any, ...]) -> Any:
    with _LOCK:
        if key in _STRUCT_CACHE:
            _STRUCT_CACHE.move_to_end(key)
            return _STRUCT_CACHE[key]
    return None


def _cache_put(key: tuple[Any, ...], value: Any) -> None:
    with _LOCK:
        if key in _STRUCT_CACHE:
            _STRUCT_CACHE.move_to_end(key)
            _STRUCT_CACHE[key] = value
            return
        if len(_STRUCT_CACHE) >= _CACHE_CAPACITY:
            _STRUCT_CACHE.popitem(last=False)
        _STRUCT_CACHE[key] = value


def _make_cache_key(op: str, *objs: Any) -> tuple[Any, ...] | None:
    for obj in objs:
        if type(obj).__name__ not in ("Set", "Map"):
            return None
    return (op, *(_StructKey(o) for o in objs))


def _tier0_is_empty(obj: Any) -> FastDecision | None:
    plain_empty = getattr(obj, "plain_is_empty", None)
    if callable(plain_empty) and plain_empty():
        return FastDecision(True, "tier0")
    if _is_basic_isl_set(obj) or _is_basic_isl_map(obj):
        plain_univ = getattr(obj, "plain_is_universe", None)
        if callable(plain_univ) and plain_univ():
            return FastDecision(False, "tier0")
    if _STRUCT_CACHE:
        key = _make_cache_key("empty", obj)
        if key is not None:
            cached = _cache_get(key)
            if cached is not None:
                return FastDecision(bool(cached), "tier0")
    return None


def _tier0_is_subset(small: Any, large: Any) -> FastDecision | None:
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    if small is large:
        return FastDecision(True, "tier0")
    if small.plain_is_empty():
        return FastDecision(True, "tier0")
    if large.plain_is_universe():
        return FastDecision(True, "tier0")
    if small.plain_is_equal(large):
        return FastDecision(True, "tier0")
    if _STRUCT_CACHE:
        key = _make_cache_key("subset", small, large)
        if key is not None:
            cached = _cache_get(key)
            if cached is True:
                return FastDecision(True, "tier0")
    return None


def _tier0_is_bijective(a_map: Any) -> FastDecision | None:
    if not _is_basic_isl_map(a_map):
        return None
    if a_map.plain_is_empty():
        return FastDecision(True, "tier0")
    if a_map.plain_is_injective() and a_map.plain_is_single_valued():
        return FastDecision(True, "tier0")
    if _STRUCT_CACHE:
        key = _make_cache_key("bijective", a_map)
        if key is not None:
            cached = _cache_get(key)
            if cached is True:
                return FastDecision(True, "tier0")
    return None


def _tier0_is_bijection_on(a_map: Any, domain: Any) -> FastDecision | None:
    if not (_is_basic_isl_map(a_map) and _is_basic_isl_set(domain)):
        return None
    if a_map.get_ctx() != domain.get_ctx():
        return None
    if domain.plain_is_empty():
        return FastDecision(True, "tier0")
    if _STRUCT_CACHE:
        key = _make_cache_key("bijection_on", a_map, domain)
        if key is not None:
            cached = _cache_get(key)
            if cached is True:
                return FastDecision(True, "tier0")
    return None


def _tier0_is_monotone(schedule: Any, deps: Any) -> FastDecision | None:
    if not (_is_basic_isl_map(schedule) and _is_basic_isl_map(deps)):
        return None
    if schedule.get_ctx() != deps.get_ctx():
        return None
    if deps.plain_is_empty():
        return FastDecision(True, "tier0")
    if _STRUCT_CACHE:
        key = _make_cache_key("monotone", schedule, deps)
        if key is not None:
            cached = _cache_get(key)
            if cached is True:
                return FastDecision(True, "tier0")
    return None


# }}}


# {{{ Strict canonical ISL affine string parser

_FORBIDDEN_SUBSTRINGS = (
    "exists",
    "floor",
    "ceil",
    "mod",
    "/",
    "(",
    ")",
    " or ",
    "not ",
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
_TERM_RE = re.compile(
    r"([+-]?)\s*(?:(\d+)\s*\*?\s*([A-Za-z_][A-Za-z0-9_']*)|([A-Za-z_][A-Za-z0-9_']*)|(\d+))"
)
_CMP_SPLIT_RE = re.compile(r"\s*(<=|>=|<|>|=)\s*")
_AND_SPLIT_RE = re.compile(r"\s+and\s+")


@dataclass(frozen=True)
class _LinConstraint:
    """Linear constraint: ``const + sum(c * v) == 0`` (if ``is_eq``) else ``>= 0``."""

    const: int
    coeffs: tuple[tuple[str, int], ...]
    is_eq: bool

    def coeff_dict(self) -> dict[str, int]:
        return dict(self.coeffs)


@dataclass(frozen=True)
class _ParsedSet:
    tuple_name: str
    params: tuple[str, ...]
    dims: tuple[str, ...]
    constraints: tuple[_LinConstraint, ...]
    is_false: bool = False


@dataclass(frozen=True)
class _ParsedMapPiece:
    in_tuple_name: str
    out_tuple_name: str
    params: tuple[str, ...]
    in_dims: tuple[str, ...]
    out_dims: tuple[str, ...]
    constraints: tuple[_LinConstraint, ...]
    is_false: bool = False


def _parse_lin_expr(
    text: str, allowed_vars: frozenset[str]
) -> tuple[int, dict[str, int]] | None:
    """Parse an integer affine expression like ``-3 + 2x0 - y1`` strictly."""
    s = text.strip()
    if not s:
        return None
    # Ultra-fast paths for the 85%+ of ISL constraint atoms that are single tokens.
    if s in allowed_vars:
        return 0, {s: 1}
    c0 = s[0]
    if "0" <= c0 <= "9" and s.isdigit():
        return int(s), {}
    if c0 == "-" and len(s) >= 2:
        rest = s[1:]
        if rest in allowed_vars:
            return 0, {rest: -1}
        if rest.isdigit():
            return -int(rest), {}

    const = 0
    coeffs: dict[str, int] = {}
    pos = 0
    n = len(s)
    first = True
    while pos < n:
        while pos < n and s[pos] == " ":
            pos += 1
        if pos >= n:
            break
        m = _TERM_RE.match(s, pos)
        if m is None:
            return None
        sign_str, num_var_c, num_var_name, bare_var, bare_num = m.groups()
        if not first and not sign_str:
            return None
        sign = -1 if sign_str == "-" else 1
        if num_var_name is not None:
            if num_var_name not in allowed_vars:
                return None
            coeffs[num_var_name] = coeffs.get(num_var_name, 0) + sign * int(num_var_c)
        elif bare_var is not None:
            if bare_var not in allowed_vars:
                return None
            coeffs[bare_var] = coeffs.get(bare_var, 0) + sign
        elif bare_num is not None:
            const += sign * int(bare_num)
        else:
            return None
        pos = m.end()
        first = False
    if not coeffs:
        return const, coeffs
    cleaned = {k: v for k, v in coeffs.items() if v != 0}
    return const, cleaned


def _sorted_items(d: dict[str, int]) -> tuple[tuple[str, int], ...]:
    """Fast canonical sorted tuple of nonzero ``(var, coeff)`` pairs."""
    n = len(d)
    if n == 0:
        return ()
    if n == 1:
        k, v = next(iter(d.items()))
        return ((k, v),) if v != 0 else ()
    if n == 2:
        it = iter(d.items())
        a = next(it)
        b = next(it)
        if a[1] == 0:
            return (b,) if b[1] != 0 else ()
        if b[1] == 0:
            return (a,)
        return (a, b) if a[0] < b[0] else (b, a)
    return tuple(sorted((k, v) for k, v in d.items() if v != 0))


def _make_constraint(
    lhs_const: int,
    lhs_coeffs: dict[str, int],
    op: str,
    rhs_const: int,
    rhs_coeffs: dict[str, int],
) -> _LinConstraint:
    """Convert ``lhs <op> rhs`` over Z into ``const + sum >= 0`` or ``== 0``."""
    is_eq = op == "="
    if is_eq or op == ">=" or op == ">":
        c = lhs_const - rhs_const - (1 if op == ">" else 0)
        if not rhs_coeffs:
            return _LinConstraint(c, _sorted_items(lhs_coeffs), is_eq)
        if not lhs_coeffs:
            d = {k: -v for k, v in rhs_coeffs.items()}
            return _LinConstraint(c, _sorted_items(d), is_eq)
        d = dict(lhs_coeffs)
        for k, v in rhs_coeffs.items():
            d[k] = d.get(k, 0) - v
        return _LinConstraint(c, _sorted_items(d), is_eq)
    if op == "<=" or op == "<":
        c = rhs_const - lhs_const - (1 if op == "<" else 0)
        if not lhs_coeffs:
            return _LinConstraint(c, _sorted_items(rhs_coeffs), False)
        if not rhs_coeffs:
            d = {k: -v for k, v in lhs_coeffs.items()}
            return _LinConstraint(c, _sorted_items(d), False)
        d = dict(rhs_coeffs)
        for k, v in lhs_coeffs.items():
            d[k] = d.get(k, 0) - v
        return _LinConstraint(c, _sorted_items(d), False)
    raise ValueError(f"unexpected comparison operator: {op!r}")  # pragma: no cover


def _parse_conjunction(
    body: str, allowed_vars: frozenset[str]
) -> tuple[list[_LinConstraint], bool] | None:
    """Parse ``c1 and c2 and ...`` into linear constraints + ``is_false`` flag."""
    body = body.strip()
    if not body or body == "true":
        return [], False
    if body == "false":
        return [], True
    out: list[_LinConstraint] = []
    atoms = body.split(" and ") if " and " in body else [body]
    for atom in atoms:
        atom = atom.strip()
        if not atom or atom == "true":
            continue
        if atom == "false":
            return [], True
        parts = _CMP_SPLIT_RE.split(atom)
        # parts = [expr0, op0, expr1, op1, expr2, ...]
        n_parts = len(parts)
        if n_parts < 3 or (n_parts & 1) == 0:
            return None
        prev = _parse_lin_expr(parts[0], allowed_vars)
        if prev is None:
            return None
        for idx in range(1, n_parts, 2):
            nxt = _parse_lin_expr(parts[idx + 1], allowed_vars)
            if nxt is None:
                return None
            out.append(_make_constraint(prev[0], prev[1], parts[idx], nxt[0], nxt[1]))
            prev = nxt
    return out, False


def _split_params_and_braces(text: str) -> tuple[tuple[str, ...], str] | None:
    """Split ``[p0, p1] -> { inner }`` or ``{ inner }``."""
    s = text.strip()
    brace_l = s.find("{")
    brace_r = s.rfind("}")
    if brace_l < 0 or brace_r != len(s) - 1:
        return None
    prefix = s[:brace_l].strip()
    inner = s[brace_l + 1 : brace_r].strip()
    if not prefix:
        return (), inner
    if not (prefix.startswith("[") and prefix.endswith("->")):
        return None
    p_part = prefix[:-2].strip()
    if not (p_part.startswith("[") and p_part.endswith("]")):
        return None
    raw_params = p_part[1:-1].strip()
    if not raw_params:
        return (), inner
    params = tuple(p.strip() for p in raw_params.split(","))
    if any(not _IDENT_RE.match(p) for p in params):
        return None
    if len(set(params)) != len(params):
        return None
    return params, inner


def _parse_tuple_header(
    tuple_text: str,
    known_vars: set[str],
    synth_prefix: str,
) -> tuple[str, list[str], list[tuple[str, str]]] | None:
    """Parse ``TupleName[slot0, slot1, ...]``.

    Returns ``(tuple_name, dim_names, deferred_equalities)`` where each deferred
    equality is ``(dim_name, rhs_expr_text)``.
    """
    s = tuple_text.strip()
    lb = s.find("[")
    rb = s.rfind("]")
    if lb < 0 or rb != len(s) - 1:
        return None
    tuple_name = s[:lb].strip()
    if tuple_name and not _IDENT_RE.match(tuple_name):
        return None
    inside = s[lb + 1 : rb].strip()
    if not inside:
        return tuple_name, [], []
    dims: list[str] = []
    deferred_eqs: list[tuple[str, str]] = []
    for idx, raw_slot in enumerate(inside.split(",")):
        slot = raw_slot.strip()
        if not slot:
            return None
        if "=" in slot:
            lhs, rhs = slot.split("=", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            if not _IDENT_RE.match(lhs) or lhs in known_vars:
                return None
            known_vars.add(lhs)
            dims.append(lhs)
            deferred_eqs.append((lhs, rhs))
        elif _IDENT_RE.match(slot) and slot not in known_vars:
            known_vars.add(slot)
            dims.append(slot)
        else:
            synth = f"{synth_prefix}{idx}"
            if synth in known_vars:
                return None
            known_vars.add(synth)
            dims.append(synth)
            deferred_eqs.append((synth, slot))
    return tuple_name, dims, deferred_eqs


@dataclass
class _SetIR:
    """Cached parsed + lazily extracted Tier 1/2 IR of a single-basic-set."""

    parsed: _ParsedSet | None
    box_computed: bool = False
    box: _Box | None = None
    dbm_computed: bool = False
    dbm: _DBM | None = None
    dbm_closed: tuple[list[list[int | None]], bool] | None = None

    def get_box(self) -> _Box | None:
        if not self.box_computed:
            self.box_computed = True
            if self.parsed is not None:
                self.box = _extract_box(self.parsed)
        return self.box

    def get_dbm(self) -> _DBM | None:
        if not self.dbm_computed:
            self.dbm_computed = True
            if self.parsed is not None:
                self.dbm = _extract_dbm(self.parsed)
        return self.dbm

    def get_dbm_closed(self) -> tuple[list[list[int | None]], bool] | None:
        dbm = self.get_dbm()
        if dbm is None:
            return None
        if self.dbm_closed is None:
            self.dbm_closed = _dbm_close(len(dbm.nodes), dbm.edges)
        return self.dbm_closed


def _get_set_ir(a_set: Any) -> _SetIR:
    key = _StructKey(a_set)
    with _LOCK:
        hit = _SET_IR_CACHE.get(key)
        if hit is not None:
            _SET_IR_CACHE.move_to_end(key)
            return hit
    ir = _SetIR(_parse_single_set(a_set))
    with _LOCK:
        if len(_SET_IR_CACHE) >= _IR_CACHE_CAPACITY:
            _SET_IR_CACHE.popitem(last=False)
        _SET_IR_CACHE[key] = ir
    return ir


def _get_map_pieces_cached(
    a_map: Any, *, max_pieces: int = 16
) -> list[_ParsedMapPiece] | None:
    key = (_StructKey(a_map), max_pieces)
    with _LOCK:
        if key in _MAP_IR_CACHE:
            _MAP_IR_CACHE.move_to_end(key)
            return _MAP_IR_CACHE[key]
    pieces = _parse_map_pieces(a_map, max_pieces=max_pieces)
    with _LOCK:
        if len(_MAP_IR_CACHE) >= _IR_CACHE_CAPACITY:
            _MAP_IR_CACHE.popitem(last=False)
        _MAP_IR_CACHE[key] = pieces
    return pieces


def _parse_single_set(a_set: Any) -> _ParsedSet | None:
    """Strictly parse a single-basic-set ``isl.Set`` with no local divs."""
    if not _is_basic_isl_set(a_set):
        return None
    if a_set.involves_locals():
        return None
    n_bs = a_set.n_basic_set()
    if n_bs == 0:
        return _ParsedSet("", (), (), (), is_false=True)
    if n_bs != 1:
        return None
    text = a_set.to_str()
    if ";" in text or any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return None
    split = _split_params_and_braces(text)
    if split is None:
        return None
    params, inner = split
    if ":" in inner:
        header, body = inner.split(":", 1)
    else:
        header, body = inner, ""
    known = set(params)
    parsed_hdr = _parse_tuple_header(header, known, "__d_")
    if parsed_hdr is None:
        return None
    tuple_name, dims, deferred_eqs = parsed_hdr
    allowed = frozenset(known)
    constraints: list[_LinConstraint] = []
    for dim_name, rhs_text in deferred_eqs:
        rhs = _parse_lin_expr(rhs_text, allowed)
        if rhs is None:
            return None
        constraints.append(_make_constraint(0, {dim_name: 1}, "=", rhs[0], rhs[1]))
    parsed_body = _parse_conjunction(body, allowed)
    if parsed_body is None:
        return None
    body_cs, is_false = parsed_body
    if is_false:
        return _ParsedSet(tuple_name, params, tuple(dims), (), is_false=True)
    constraints.extend(body_cs)
    # Cross-check exact dimension counts against ISL metadata.
    dt = _get_dim_type()
    if len(params) != a_set.dim(dt.param):
        return None
    if len(dims) != a_set.dim(dt.set):
        return None
    return _ParsedSet(tuple_name, params, tuple(dims), tuple(constraints), False)


def _parse_set_pieces(a_set: Any, *, max_pieces: int = 8) -> list[_ParsedSet] | None:
    """Strictly parse an ``isl.Set`` with ``<= max_pieces`` disjuncts (no locals)."""
    if not _is_basic_isl_set(a_set):
        return None
    if a_set.involves_locals():
        return None
    n_bs = a_set.n_basic_set()
    if n_bs == 0:
        return [_ParsedSet("", (), (), (), is_false=True)]
    if n_bs > max_pieces:
        return None
    text = a_set.to_str()
    if any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return None
    split = _split_params_and_braces(text)
    if split is None:
        return None
    params, inner = split
    dt = _get_dim_type()
    if len(params) != a_set.dim(dt.param):
        return None
    expected_dims = a_set.dim(dt.set)
    pieces: list[_ParsedSet] = []
    for raw_piece in inner.split(";"):
        piece = raw_piece.strip()
        if not piece:
            return None
        if ":" in piece:
            header, body = piece.split(":", 1)
        else:
            header, body = piece, ""
        known = set(params)
        parsed_hdr = _parse_tuple_header(header, known, "__d_")
        if parsed_hdr is None:
            return None
        tuple_name, dims, deferred_eqs = parsed_hdr
        if len(dims) != expected_dims:
            return None
        allowed = frozenset(known)
        constraints: list[_LinConstraint] = []
        for dim_name, rhs_text in deferred_eqs:
            rhs = _parse_lin_expr(rhs_text, allowed)
            if rhs is None:
                return None
            constraints.append(_make_constraint(0, {dim_name: 1}, "=", rhs[0], rhs[1]))
        parsed_body = _parse_conjunction(body, allowed)
        if parsed_body is None:
            return None
        body_cs, is_false = parsed_body
        if is_false:
            pieces.append(_ParsedSet(tuple_name, params, tuple(dims), (), True))
        else:
            constraints.extend(body_cs)
            pieces.append(
                _ParsedSet(tuple_name, params, tuple(dims), tuple(constraints), False)
            )
    return pieces


def _parse_map_pieces(
    a_map: Any, *, max_pieces: int = 16
) -> list[_ParsedMapPiece] | None:
    """Strictly parse an ``isl.Map`` into ``<= max_pieces`` affine basic-map pieces."""
    if not _is_basic_isl_map(a_map):
        return None
    n_bm = a_map.n_basic_map()
    if n_bm == 0:
        return []
    if n_bm > max_pieces:
        return None
    text = a_map.to_str()
    if any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return None
    split = _split_params_and_braces(text)
    if split is None:
        return None
    params, inner = split
    dt = _get_dim_type()
    if len(params) != a_map.dim(dt.param):
        return None
    expected_in = a_map.dim(dt.in_)
    expected_out = a_map.dim(dt.out)
    pieces: list[_ParsedMapPiece] = []
    for raw_piece in inner.split(";"):
        piece = raw_piece.strip()
        if not piece:
            return None
        if ":" in piece:
            header, body = piece.split(":", 1)
        else:
            header, body = piece, ""
        if "->" not in header:
            return None
        in_hdr, out_hdr = header.split("->", 1)
        known = set(params)
        parsed_in = _parse_tuple_header(in_hdr, known, "__in_")
        if parsed_in is None:
            return None
        in_tname, in_dims, in_eqs = parsed_in
        parsed_out = _parse_tuple_header(out_hdr, known, "__out_")
        if parsed_out is None:
            return None
        out_tname, out_dims, out_eqs = parsed_out
        if len(in_dims) != expected_in or len(out_dims) != expected_out:
            return None
        allowed = frozenset(known)
        constraints: list[_LinConstraint] = []
        for dim_name, rhs_text in (*in_eqs, *out_eqs):
            rhs = _parse_lin_expr(rhs_text, allowed)
            if rhs is None:
                return None
            constraints.append(_make_constraint(0, {dim_name: 1}, "=", rhs[0], rhs[1]))
        parsed_body = _parse_conjunction(body, allowed)
        if parsed_body is None:
            return None
        body_cs, is_false = parsed_body
        if is_false:
            continue
        constraints.extend(body_cs)
        pieces.append(
            _ParsedMapPiece(
                in_tname,
                out_tname,
                params,
                tuple(in_dims),
                tuple(out_dims),
                tuple(constraints),
                False,
            )
        )
    return pieces


# }}}


# {{{ Tier 1: Axis-aligned hyper-rectangle / box interval solver

# An affine expression in parameters only: (const, sorted ((param, coeff), ...))
_ParamExpr = tuple[int, tuple[tuple[str, int], ...]]


def _pexpr_sub(a: _ParamExpr, b: _ParamExpr) -> _ParamExpr:
    """Return ``a - b`` as a canonical ``_ParamExpr``."""
    da = dict(a[1])
    for k, v in b[1]:
        da[k] = da.get(k, 0) - v
    items = tuple(sorted((k, v) for k, v in da.items() if v != 0))
    return a[0] - b[0], items


def _pexpr_eval(expr: _ParamExpr, valuation: dict[str, int]) -> int:
    val = expr[0]
    for k, c in expr[1]:
        val += c * valuation[k]
    return val


@dataclass(frozen=True)
class _Box:
    params: tuple[str, ...]
    dims: tuple[str, ...]
    # Pure param constraints: (const, coeffs, is_eq) with coeffs over params only
    param_constraints: tuple[_LinConstraint, ...]
    # Per-dim lists of lower bounds (x_d >= expr) and upper bounds (x_d <= expr)
    lowers: tuple[tuple[_ParamExpr, ...], ...]
    uppers: tuple[tuple[_ParamExpr, ...], ...]
    trivially_empty: bool = False


def _extract_box(parsed: _ParsedSet) -> _Box | None:
    """Extract an axis-aligned box from ``parsed``, or ``None`` if not a pure box."""
    if parsed.is_false:
        return _Box(
            parsed.params,
            parsed.dims,
            (),
            tuple(() for _ in parsed.dims),
            tuple(() for _ in parsed.dims),
            trivially_empty=True,
        )
    dim_index = {name: i for i, name in enumerate(parsed.dims)}
    lowers: list[list[_ParamExpr]] = [[] for _ in parsed.dims]
    uppers: list[list[_ParamExpr]] = [[] for _ in parsed.dims]
    param_cs: list[_LinConstraint] = []

    for c in parsed.constraints:
        set_vars = [(k, v) for k, v in c.coeffs if k in dim_index]
        param_vars = tuple((k, v) for k, v in c.coeffs if k not in dim_index)
        if not set_vars:
            if not param_vars:
                if (c.is_eq and c.const != 0) or (not c.is_eq and c.const < 0):
                    return _Box(
                        parsed.params,
                        parsed.dims,
                        (),
                        tuple(() for _ in parsed.dims),
                        tuple(() for _ in parsed.dims),
                        trivially_empty=True,
                    )
                continue
            param_cs.append(c)
            continue
        if len(set_vars) > 1:
            return None
        var_name, coeff = set_vars[0]
        d_idx = dim_index[var_name]
        if abs(coeff) == 1:
            # coeff * x + const + sum(p*P) >= 0 (or == 0)
            if coeff == 1:
                # x >= -const - sum(p*P)
                lb: _ParamExpr = (
                    -c.const,
                    tuple((k, -v) for k, v in param_vars),
                )
                lowers[d_idx].append(lb)
                if c.is_eq:
                    uppers[d_idx].append(lb)
            else:
                # -x + const + sum(p*P) >= 0  ==>  x <= const + sum(p*P)
                ub: _ParamExpr = (c.const, param_vars)
                uppers[d_idx].append(ub)
                if c.is_eq:
                    lowers[d_idx].append(ub)
        else:
            # Non-unit coefficient: exact integer reduction only if no params
            if param_vars:
                return None
            if c.is_eq:
                if c.const % coeff != 0:
                    return _Box(
                        parsed.params,
                        parsed.dims,
                        (),
                        tuple(() for _ in parsed.dims),
                        tuple(() for _ in parsed.dims),
                        trivially_empty=True,
                    )
                val = -c.const // coeff
                lowers[d_idx].append((val, ()))
                uppers[d_idx].append((val, ()))
            elif coeff > 0:
                # coeff * x + const >= 0  ==>  x >= -(const // coeff)
                val = -(c.const // coeff)
                lowers[d_idx].append((val, ()))
            else:
                # -b * x + const >= 0  (b = -coeff > 0)  ==>  x <= const // b
                val = c.const // (-coeff)
                uppers[d_idx].append((val, ()))

    return _Box(
        parsed.params,
        parsed.dims,
        tuple(param_cs),
        tuple(tuple(ls) for ls in lowers),
        tuple(tuple(us) for us in uppers),
        trivially_empty=False,
    )


def _derive_param_bounds(
    box: _Box,
) -> tuple[
    dict[str, int], dict[str, int], dict[tuple[tuple[str, int], ...], int], bool
]:
    """Derive constant param bounds ``p_lo``, ``p_hi``, and linear lower constants.

    Returns ``(p_lo, p_hi, lin_min_const, contradiction)`` where
    ``lin_min_const[coeffs]`` records the sharpest known ``const`` such that
    ``const + sum(c*P) >= 0`` holds (smaller ``const`` is stronger).
    """
    p_lo: dict[str, int] = {}
    p_hi: dict[str, int] = {}
    lin_best: dict[tuple[tuple[str, int], ...], int] = {}

    def record_ineq(const: int, coeffs: tuple[tuple[str, int], ...]) -> bool:
        if not coeffs:
            return const < 0
        prev = lin_best.get(coeffs)
        if prev is None or const < prev:
            lin_best[coeffs] = const
        if len(coeffs) == 1:
            pname, pc = coeffs[0]
            if pc > 0:
                lb = -(const // pc)
                if pname not in p_lo or lb > p_lo[pname]:
                    p_lo[pname] = lb
            else:
                ub = const // (-pc)
                if pname not in p_hi or ub < p_hi[pname]:
                    p_hi[pname] = ub
        return False

    for c in box.param_constraints:
        if record_ineq(c.const, c.coeffs):
            return p_lo, p_hi, lin_best, True
        if c.is_eq:
            neg = tuple((k, -v) for k, v in c.coeffs)
            if record_ineq(-c.const, neg):
                return p_lo, p_hi, lin_best, True

    # Each dim's (L, U) pair implies U - L >= 0!
    for ls, us in zip(box.lowers, box.uppers, strict=True):
        for lb in ls:
            for ub in us:
                diff = _pexpr_sub(ub, lb)
                if record_ineq(diff[0], diff[1]):
                    return p_lo, p_hi, lin_best, True

    for pname, lb in p_lo.items():
        if pname in p_hi and lb > p_hi[pname]:
            return p_lo, p_hi, lin_best, True

    return p_lo, p_hi, lin_best, False


def _expr_nonneg_under_params(
    expr: _ParamExpr,
    p_lo: dict[str, int],
    p_hi: dict[str, int],
    lin_best: dict[tuple[tuple[str, int], ...], int],
) -> bool:
    """Return ``True`` only when ``expr >= 0`` is provably implied by param bounds."""
    const, coeffs = expr
    if not coeffs:
        return const >= 0
    # Direct match against a derived linear inequality: known_const + sum >= 0
    # implies const + sum >= 0 whenever const >= known_const.
    known_const = lin_best.get(coeffs)
    if known_const is not None and const >= known_const:
        return True
    # Interval bound over per-parameter box bounds.
    min_val = const
    for pname, pc in coeffs:
        if pc > 0:
            if pname not in p_lo:
                return False
            min_val += pc * p_lo[pname]
        else:
            if pname not in p_hi:
                return False
            min_val += pc * p_hi[pname]
    return min_val >= 0


def _box_is_empty(box: _Box) -> bool | None:
    """Decide emptiness of a :class:`_Box` with 100% soundness."""
    if box.trivially_empty:
        return True
    p_lo, p_hi, _lin_best, contradiction = _derive_param_bounds(box)
    if contradiction:
        return True
    if not box.params:
        # Exact constant box: non-empty iff every dim has max(lo) <= min(hi).
        for ls, us in zip(box.lowers, box.uppers, strict=True):
            if ls and us:
                if max(e[0] for e in ls) > min(e[0] for e in us):
                    return True
        return False

    # Parametric box: check if any (L, U) has provable max(U - L) < 0.
    for ls, us in zip(box.lowers, box.uppers, strict=True):
        for lb in ls:
            for ub in us:
                diff = _pexpr_sub(ub, lb)
                # Check if max of diff over [p_lo, p_hi] is < 0
                max_val: int | None = diff[0]
                for pname, pc in diff[1]:
                    if pc > 0:
                        if pname not in p_hi:
                            max_val = None
                            break
                        max_val += pc * p_hi[pname]
                    else:
                        if pname not in p_lo:
                            max_val = None
                            break
                        max_val += pc * p_lo[pname]
                if max_val is not None and max_val < 0:
                    return True

    # Try to construct and explicitly verify a concrete witness (P*, x*) in box.
    candidates: list[dict[str, int]] = []
    # Candidate 1: large positive values respecting [p_lo, p_hi]
    c1: dict[str, int] = {}
    c2: dict[str, int] = {}
    for pname in box.params:
        lo = p_lo.get(pname)
        hi = p_hi.get(pname)
        if lo is not None and hi is not None:
            c1[pname] = lo
            c2[pname] = (lo + hi) // 2
        elif lo is not None:
            c1[pname] = max(lo, 64)
            c2[pname] = lo
        elif hi is not None:
            c1[pname] = min(hi, -64)
            c2[pname] = hi
        else:
            c1[pname] = 64
            c2[pname] = 0
    candidates.append(c1)
    if c2 != c1:
        candidates.append(c2)

    for p_val in candidates:
        ok = True
        for pc in box.param_constraints:
            val = pc.const + sum(v * p_val[k] for k, v in pc.coeffs)
            if (pc.is_eq and val != 0) or (not pc.is_eq and val < 0):
                ok = False
                break
        if not ok:
            continue
        for ls, us in zip(box.lowers, box.uppers, strict=True):
            if ls and us:
                lo_v = max(_pexpr_eval(e, p_val) for e in ls)
                hi_v = min(_pexpr_eval(e, p_val) for e in us)
                if lo_v > hi_v:
                    ok = False
                    break
        if ok:
            return False  # Explicit witness verified!
    return None


def _box_is_subset(
    small: _Box, large: _Box
) -> tuple[bool, tuple[int, ...] | None] | None:
    """Decide ``small <= large`` on two boxes over the same space."""
    small_empty = _box_is_empty(small)
    if small_empty is True:
        return True, None
    p_lo, p_hi, lin_best, contradiction = _derive_param_bounds(small)
    if contradiction:
        return True, None
    if large.trivially_empty:
        if small_empty is False:
            if not small.params:
                base: list[int] = []
                for ls, us in zip(small.lowers, small.uppers, strict=True):
                    if ls:
                        base.append(max(e[0] for e in ls))
                    elif us:
                        base.append(min(e[0] for e in us))
                    else:
                        base.append(0)
                return False, tuple(base)
            return False, None
        return None

    # Check if every constraint of `large` is implied by `small`.
    all_implied = True
    for pc in large.param_constraints:
        if not _expr_nonneg_under_params((pc.const, pc.coeffs), p_lo, p_hi, lin_best):
            all_implied = False
            break
        if pc.is_eq:
            neg = tuple((k, -v) for k, v in pc.coeffs)
            if not _expr_nonneg_under_params((-pc.const, neg), p_lo, p_hi, lin_best):
                all_implied = False
                break

    if all_implied:
        for d in range(len(small.dims)):
            s_ls, s_us = small.lowers[d], small.uppers[d]
            l_ls, l_us = large.lowers[d], large.uppers[d]
            for lb_b in l_ls:
                if not any(
                    _expr_nonneg_under_params(
                        _pexpr_sub(lb_a, lb_b), p_lo, p_hi, lin_best
                    )
                    for lb_a in s_ls
                ):
                    all_implied = False
                    break
            if not all_implied:
                break
            for ub_b in l_us:
                if not any(
                    _expr_nonneg_under_params(
                        _pexpr_sub(ub_b, ub_a), p_lo, p_hi, lin_best
                    )
                    for ub_a in s_us
                ):
                    all_implied = False
                    break
            if not all_implied:
                break

    if all_implied:
        return True, None

    # For non-parametric boxes (p == 0), if small is non-empty and a bound fails,
    # we can directly construct and verify an exact counterexample corner point!
    if not small.params and small_empty is False:
        n_dims = len(small.dims)
        s_lo = [max(e[0] for e in ls) if ls else None for ls in small.lowers]
        s_hi = [min(e[0] for e in us) if us else None for us in small.uppers]
        l_lo = [max(e[0] for e in ls) if ls else None for ls in large.lowers]
        l_hi = [min(e[0] for e in us) if us else None for us in large.uppers]

        # Pick a valid baseline point inside small.
        base: list[int] = []
        for d in range(n_dims):
            if s_lo[d] is not None:
                base.append(s_lo[d])
            elif s_hi[d] is not None:
                base.append(s_hi[d])
            else:
                base.append(0)

        if large.trivially_empty:
            return False, tuple(base)

        for d in range(n_dims):
            if l_lo[d] is not None:
                if s_lo[d] is None:
                    base[d] = (
                        min(l_lo[d] - 1, s_hi[d])
                        if s_hi[d] is not None
                        else l_lo[d] - 1
                    )
                    return False, tuple(base)
                if s_lo[d] < l_lo[d]:
                    base[d] = s_lo[d]
                    return False, tuple(base)
            if l_hi[d] is not None:
                if s_hi[d] is None:
                    base[d] = (
                        max(l_hi[d] + 1, s_lo[d])
                        if s_lo[d] is not None
                        else l_hi[d] + 1
                    )
                    return False, tuple(base)
                if s_hi[d] > l_hi[d]:
                    base[d] = s_hi[d]
                    return False, tuple(base)
    return None


def _tier1_is_empty(a_set: Any) -> FastDecision | None:
    parsed = _parse_single_set(a_set)
    if parsed is None:
        return None
    box = _extract_box(parsed)
    if box is None:
        return None
    res = _box_is_empty(box)
    if res is None:
        return None
    return FastDecision(res, "tier1")


def _tier1_is_subset(small: Any, large: Any) -> FastDecision | None:
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    p_small = _parse_single_set(small)
    if p_small is None:
        return None
    if p_small.is_false:
        return FastDecision(True, "tier1")
    b_small = _extract_box(p_small)
    if b_small is None:
        return None
    p_large = _parse_single_set(large)
    if p_large is None:
        return None
    b_large = _extract_box(p_large)
    if b_large is None:
        return None
    if not p_large.is_false and p_small.dims != p_large.dims:
        # Canonicalize dimension names by position before box comparison.
        b_large = _rename_box_dims(b_large, p_small.dims)
    res = _box_is_subset(b_small, b_large)
    if res is None:
        return None
    ok, witness = res
    return FastDecision(ok, "tier1", witness=witness)


def _rename_box_dims(box: _Box, target_dims: tuple[str, ...]) -> _Box:
    return _Box(
        box.params,
        target_dims,
        box.param_constraints,
        box.lowers,
        box.uppers,
        box.trivially_empty,
    )


# }}}


# {{{ Tier 1 & 2 helpers for Maps: affine/Euclidean-split bijectivity & monotonicity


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
    """Check if a single functional map piece is provably bijective.

    Because every output is functionally determined by inputs (direct affine
    formula or exact Euclidean split), the piece is automatically single-valued!
    To prove injectivity, we verify that every input variable ``x_i`` (not
    already fixed to a constant by input constraints) can be uniquely recovered
    from the output expressions via triangular substitution.
    """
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
    if pieces is None:
        return None
    if not pieces:
        return FastDecision(True, "tier1")

    forms: list[_MapFuncForm] = []
    for piece in pieces:
        form = _extract_map_func_form(piece)
        if form is None:
            # Check obvious non-injectivity / non-single-valuedness on single piece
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

    # Multi-piece map: sound disjoint-tag theorem!
    # Every piece must fix in_dims[0] to a distinct constant AND out_dims[0] to a
    # distinct constant (or handle expanded small tag ranges like 0 <= s <= 1).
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


# }}}


# {{{ Tier 2: Difference-Bound Matrix (DBM) / triangular & banded-window solver


@dataclass(frozen=True)
class _DBM:
    """Integer Difference-Bound system over vertices ``V = [0] + params + dims``.

    Edge ``dist[a][b] = w`` represents ``v[b] - v[a] <= w``.
    """

    nodes: tuple[str, ...]  # ("__zero__", *params, *dims)
    n_params: int
    n_dims: int
    # Raw edges before closure: list of (a, b, w)
    edges: tuple[tuple[int, int, int], ...]
    trivially_empty: bool = False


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

    return _DBM(nodes, len(parsed.params), len(parsed.dims), tuple(edges), False)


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


def _dbm_is_subset(small: _DBM, large: _DBM) -> tuple[bool, tuple[int, ...] | None]:
    """Exact DBM subset decision: ``small <= large``."""
    if small.trivially_empty:
        return True, None
    n_nodes = len(small.nodes)
    dist_s, neg_cycle = _dbm_close(n_nodes, small.edges)
    if neg_cycle:
        return True, None
    if large.trivially_empty:
        if small.n_params == 0:
            sol = _dbm_sample_solution(n_nodes, list(small.edges))
            if sol is not None:
                return False, tuple(sol[1 + small.n_params :])
        return False, None

    for a, b, w_b in large.edges:
        w_s = dist_s[a][b]
        if w_s is None or w_s > w_b:
            # Provably NOT a subset! If non-parametric, build exact witness point.
            if small.n_params == 0:
                aug = [*small.edges, (b, a, -(w_b + 1))]
                sol = _dbm_sample_solution(n_nodes, aug)
                if sol is not None:
                    return False, tuple(sol[1 + small.n_params :])
            return False, None
    return True, None


def _tier2_is_empty(a_set: Any) -> FastDecision | None:
    parsed = _parse_single_set(a_set)
    if parsed is None:
        return None
    dbm = _extract_dbm(parsed)
    if dbm is None:
        return None
    return FastDecision(_dbm_is_empty(dbm), "tier2")


def _tier2_is_subset(small: Any, large: Any) -> FastDecision | None:
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    p_small = _parse_single_set(small)
    if p_small is None:
        return None
    if p_small.is_false:
        return FastDecision(True, "tier2")
    dbm_s = _extract_dbm(p_small)
    if dbm_s is None:
        return None
    p_large = _parse_single_set(large)
    if p_large is None:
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


# }}}


# {{{ Tier 1 & 2 Monotonicity: affine + tiled + DBM dependence verification


def _build_schedule_time_fns(
    schedule: Any,
) -> tuple[bool, dict[int | None, _MapFuncForm]] | None:
    """Parse ``schedule`` into single-piece (key ``None``) or tag-keyed forms.

    Returns ``(is_tagged, table)`` or ``None``.
    """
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
    """Evaluate ``diff`` after substituting any fixed input constants.

    Returns ``(min_bound, max_bound)`` where ``None`` means unbounded/unknown.
    """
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
    """Check if ``T_src(x) <_{lex} T_dst(x')`` holds on dependence piece ``dep``.

    Returns ``(True, tier)`` when provably monotone, ``(None, "")`` otherwise.
    """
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


# }}}


# {{{ Tier 3: Separable product-domain decomposition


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


def _parsed_set_to_isl(parsed: _ParsedSet, ctx: Any) -> Any:
    import islpy as isl

    p_prefix = f"[{', '.join(parsed.params)}] -> " if parsed.params else ""
    d_list = ", ".join(parsed.dims)
    if parsed.is_false:
        body = "false"
    elif parsed.constraints:
        body = " and ".join(_format_lin_constraint(c) for c in parsed.constraints)
    else:
        body = "true"
    return isl.Set.read_from_str(ctx, f"{p_prefix}{{ [{d_list}] : {body} }}")


def _parsed_map_to_isl(piece: _ParsedMapPiece, ctx: Any) -> Any:
    import islpy as isl

    p_prefix = f"[{', '.join(piece.params)}] -> " if piece.params else ""
    in_list = ", ".join(piece.in_dims)
    out_list = ", ".join(piece.out_dims)
    if piece.is_false:
        body = "false"
    elif piece.constraints:
        body = " and ".join(_format_lin_constraint(c) for c in piece.constraints)
    else:
        body = "true"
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
    from loopty._isl_quota import isl_quota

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
    from loopty._isl_quota import isl_quota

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

    from loopty._isl_quota import isl_quota

    s_isl = _parsed_set_to_isl(block, ctx)
    with isl_quota(ctx, label="oracle.tier3.sample", objects=(s_isl,)):
        if s_isl.is_empty():
            return None
        pt_obj = s_isl.sample_point()
        return tuple(
            pt_obj.get_coordinate_val(isl.dim_type.set, k).to_python()
            for k in range(len(block.dims))
        )


def _partition_set_constraints(
    parsed: _ParsedSet,
    blocks: list[tuple[str, ...]],
) -> tuple[list[_ParsedSet], bool]:
    """Split ``parsed`` into per-block sets and report ``disjoint_params``."""
    dim_to_block: dict[str, int] = {}
    for bi, b_dims in enumerate(blocks):
        for d in b_dims:
            dim_to_block[d] = bi

    block_cs: list[list[_LinConstraint]] = [[] for _ in blocks]
    block_params: list[set[str]] = [set() for _ in blocks]
    pure_param_cs: list[_LinConstraint] = []

    for c in parsed.constraints:
        touched_blocks = {dim_to_block[k] for k, _ in c.coeffs if k in dim_to_block}
        touched_params = {k for k, _ in c.coeffs if k not in dim_to_block}
        if not touched_blocks:
            pure_param_cs.append(c)
        elif len(touched_blocks) == 1:
            bi = next(iter(touched_blocks))
            block_cs[bi].append(c)
            block_params[bi].update(touched_params)
        else:  # pragma: no cover - union-find guarantees <= 1 block per constraint
            raise AssertionError("constraint crosses blocks")

    # Determine whether parameters are strictly disjoint across blocks.
    seen_params: set[str] = set()
    disjoint_params = True
    for bp in block_params:
        if seen_params & bp:
            disjoint_params = False
            break
        seen_params.update(bp)

    # Pure param constraints touching params of multiple blocks also break disjointness.
    for pc in pure_param_cs:
        pc_params = {k for k, _ in pc.coeffs}
        owner_blocks = [bi for bi, bp in enumerate(block_params) if bp & pc_params]
        if len(owner_blocks) == 1:
            block_cs[owner_blocks[0]].append(pc)
            block_params[owner_blocks[0]].update(pc_params)
        else:
            disjoint_params = False
            for bi in range(len(blocks)):
                block_cs[bi].append(pc)
                block_params[bi].update(pc_params)

    # Re-check disjointness after assigning pure param constraints.
    if disjoint_params:
        seen2: set[str] = set()
        for bp in block_params:
            if seen2 & bp:
                disjoint_params = False
                break
            seen2.update(bp)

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
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    p_small = _parse_single_set(small)
    if p_small is None:
        return None
    p_large = _parse_single_set(large)
    if p_large is None:
        return None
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
    dim_to_block: dict[str, int] = {}
    for bi, b_dims in enumerate(blocks):
        for d in b_dims:
            dim_to_block[d] = bi

    block_cs: list[list[_LinConstraint]] = [[] for _ in blocks]
    block_params: list[set[str]] = [set() for _ in blocks]
    pure_param_cs: list[_LinConstraint] = []
    for c in piece.constraints:
        touched_b = {dim_to_block[k] for k, _ in c.coeffs if k in dim_to_block}
        touched_p = {k for k, _ in c.coeffs if k not in dim_to_block}
        if not touched_b:
            pure_param_cs.append(c)
        else:
            bi = next(iter(touched_b))
            block_cs[bi].append(c)
            block_params[bi].update(touched_p)

    disjoint_params = True
    seen: set[str] = set()
    for bp in block_params:
        if seen & bp:
            disjoint_params = False
            break
        seen.update(bp)
    for pc in pure_param_cs:
        pc_p = {k for k, _ in pc.coeffs}
        owners = [bi for bi, bp in enumerate(block_params) if bp & pc_p]
        if len(owners) == 1:
            block_cs[owners[0]].append(pc)
            block_params[owners[0]].update(pc_p)
        else:
            disjoint_params = False
            for bi in range(len(blocks)):
                block_cs[bi].append(pc)
                block_params[bi].update(pc_p)

    from loopty._isl_quota import isl_quota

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


# }}}


# {{{ Public tiered dispatch entry points called by loopty.oracle


def fast_is_empty(a_set: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 -> 2 -> 3 for :func:`loopty.oracle.is_empty` (cached IR)."""
    if not fastpaths_enabled():
        return None
    dec = _tier0_is_empty(a_set)
    if dec is not None:
        return dec
    if not _is_basic_isl_set(a_set):
        return None
    ir = _get_set_ir(a_set)
    parsed = ir.parsed
    if parsed is None:
        return None
    box = ir.get_box()
    if box is not None:
        res = _box_is_empty(box)
        if res is not None:
            dec = FastDecision(res, "tier1")
    if dec is None:
        dbm = ir.get_dbm()
        if dbm is not None:
            if dbm.trivially_empty:
                dec = FastDecision(True, "tier2")
            else:
                closed = ir.get_dbm_closed()
                if closed is not None:
                    dec = FastDecision(closed[1], "tier2")
    if dec is None:
        dec = _tier3_is_empty_parsed(parsed, a_set.get_ctx())
    if dec is not None:
        key = _make_cache_key("empty", a_set)
        if key is not None:
            _cache_put(key, dec.value)
    return dec


def fast_is_subset(small: Any, large: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 -> 2 -> 3 for :func:`loopty.oracle.is_subset` (cached IR)."""
    if not fastpaths_enabled():
        return None
    dec = _tier0_is_subset(small, large)
    if dec is not None:
        return dec
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    ir_s = _get_set_ir(small)
    p_small = ir_s.parsed
    if p_small is None:
        return None
    if p_small.is_false:
        dec = FastDecision(True, "tier1")
    else:
        ir_l = _get_set_ir(large)
        p_large = ir_l.parsed
        if p_large is None:
            return None
        same_dims = p_large.is_false or p_large.dims == p_small.dims
        # Tier 1: Box
        b_small = ir_s.get_box()
        if b_small is not None:
            b_large = ir_l.get_box()
            if b_large is not None:
                if not same_dims:
                    b_large = _rename_box_dims(b_large, p_small.dims)
                res = _box_is_subset(b_small, b_large)
                if res is not None:
                    dec = FastDecision(res[0], "tier1", witness=res[1])
        # Tier 2: DBM (reuse cached closed DBM of `small`!)
        if dec is None:
            dbm_s = ir_s.get_dbm()
            if dbm_s is not None:
                if same_dims:
                    dbm_l = ir_l.get_dbm()
                else:
                    dbm_l = _extract_dbm(_rename_parsed_set_dims(p_large, p_small.dims))
                if dbm_l is not None:
                    if dbm_s.trivially_empty:
                        dec = FastDecision(True, "tier2")
                    else:
                        closed = ir_s.get_dbm_closed()
                        assert closed is not None
                        dist_s, neg_cycle = closed
                        if neg_cycle:
                            dec = FastDecision(True, "tier2")
                        elif dbm_l.trivially_empty:
                            w = None
                            if dbm_s.n_params == 0:
                                sol = _dbm_sample_solution(
                                    len(dbm_s.nodes), list(dbm_s.edges)
                                )
                                if sol is not None:
                                    w = tuple(sol[1 + dbm_s.n_params :])
                            dec = FastDecision(False, "tier2", witness=w)
                        else:
                            violated = None
                            for a, b, w_b in dbm_l.edges:
                                w_s = dist_s[a][b]
                                if w_s is None or w_s > w_b:
                                    violated = (a, b, w_b)
                                    break
                            if violated is None:
                                dec = FastDecision(True, "tier2")
                            else:
                                w = None
                                if dbm_s.n_params == 0:
                                    a, b, w_b = violated
                                    aug = [*dbm_s.edges, (b, a, -(w_b + 1))]
                                    sol = _dbm_sample_solution(len(dbm_s.nodes), aug)
                                    if sol is not None:
                                        w = tuple(sol[1 + dbm_s.n_params :])
                                dec = FastDecision(False, "tier2", witness=w)
        # Tier 3: Separable product decomposition
        if dec is None:
            p_large_canon = (
                p_large if same_dims else _rename_parsed_set_dims(p_large, p_small.dims)
            )
            dec = _tier3_is_subset_parsed(p_small, p_large_canon, small.get_ctx())
    if dec is not None and dec.value is True:
        key = _make_cache_key("subset", small, large)
        if key is not None:
            _cache_put(key, True)
    return dec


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


def fast_is_bijective(a_map: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 -> 3 for :func:`loopty.oracle.is_bijective` (cached IR)."""
    if not fastpaths_enabled():
        return None
    dec = _tier0_is_bijective(a_map)
    if dec is not None:
        return dec
    pieces = _get_map_pieces_cached(a_map, max_pieces=16)
    if pieces is not None:
        dec = _tier1_is_bijective_pieces(pieces)
        if dec is None and len(pieces) == 1:
            dec = _tier3_is_bijective_piece(pieces[0], a_map.get_ctx())
    if dec is not None and dec.value is True:
        key = _make_cache_key("bijective", a_map)
        if key is not None:
            _cache_put(key, True)
    return dec


def fast_is_bijection_on(a_map: Any, domain: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 for :func:`loopty.oracle.is_bijection_on`."""
    if not fastpaths_enabled():
        return None
    dec = _tier0_is_bijection_on(a_map, domain)
    if dec is not None:
        return dec
    dec = _tier1_is_bijection_on(a_map, domain)
    if dec is not None and dec.value is True:
        key = _make_cache_key("bijection_on", a_map, domain)
        if key is not None:
            _cache_put(key, True)
    return dec


def fast_is_monotone(schedule: Any, deps: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 -> 2 for :func:`loopty.oracle.is_monotone`."""
    if not fastpaths_enabled():
        return None
    dec = _tier0_is_monotone(schedule, deps)
    if dec is not None:
        return dec
    dec = _tier12_is_monotone(schedule, deps)
    if dec is not None and dec.value is True:
        key = _make_cache_key("monotone", schedule, deps)
        if key is not None:
            _cache_put(key, True)
    return dec


def cache_tier4_result(op: str, value: bool, *objs: Any) -> None:
    """Optionally populate the Tier 0 cache after an exact Tier 4 ISL query."""
    if not fastpaths_enabled():
        return
    if op == "empty" or value is True:
        key = _make_cache_key(op, *objs)
        if key is not None:
            _cache_put(key, value)


# }}}
