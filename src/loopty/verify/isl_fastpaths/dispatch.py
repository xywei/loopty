"""Public tiered fast-path entry points called by loopty.verify.oracle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cache import (
    _IR_CACHE_CAPACITY,
    _LOCK,
    _SET_IR_CACHE,
    FastDecision,
    _cache_put,
    _is_basic_isl_set,
    _make_cache_key,
    _StructKey,
    _tier0_is_bijection_on,
    _tier0_is_bijective,
    _tier0_is_empty,
    _tier0_is_monotone,
    _tier0_is_subset,
    fastpaths_enabled,
)
from .parser import _get_map_pieces_cached, _parse_single_set, _ParsedSet
from .tier1_box import (
    _Box,
    _box_is_empty,
    _box_is_subset,
    _extract_box,
    _rename_box_dims,
)
from .tier1_maps import _tier1_is_bijection_on, _tier1_is_bijective_pieces
from .tier2_dbm import (
    _DBM,
    _dbm_close,
    _dbm_direct_subset,
    _dbm_subset_closed,
    _extract_dbm,
    _rename_parsed_set_dims,
    _tier12_is_monotone,
)
from .tier3_sep import (
    _tier3_is_bijective_piece,
    _tier3_is_empty_parsed,
    _tier3_is_subset_parsed,
)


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
    if _SET_IR_CACHE:
        lookup_key = _StructKey(a_set, copy=False)
        with _LOCK:
            hit = _SET_IR_CACHE.get(lookup_key)
            if hit is not None:
                _SET_IR_CACHE.move_to_end(lookup_key)
                return hit
    ir = _SetIR(_parse_single_set(a_set))
    store_key = _StructKey(a_set, copy=True)
    with _LOCK:
        if len(_SET_IR_CACHE) >= _IR_CACHE_CAPACITY:
            _SET_IR_CACHE.popitem(last=False)
        _SET_IR_CACHE[store_key] = ir
    return ir


def fast_is_empty(a_set: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 -> 2 -> 3 for :func:`loopty.verify.oracle.is_empty` (cached IR).
    """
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
    """Run Tiers 0 -> 1 -> 2 -> 3 for :func:`loopty.verify.oracle.is_subset` (cached
    IR)."""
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
        if dec is None:
            dbm_s = ir_s.get_dbm()
            if dbm_s is not None:
                dbm_l = (
                    ir_l.get_dbm()
                    if same_dims
                    else _extract_dbm(_rename_parsed_set_dims(p_large, p_small.dims))
                )
                if dbm_l is not None:
                    if dbm_s.trivially_empty or _dbm_direct_subset(dbm_s, dbm_l):
                        dec = FastDecision(True, "tier2")
                    else:
                        closed = ir_s.get_dbm_closed()
                        assert closed is not None
                        dist_s, neg_cycle = closed
                        if neg_cycle:
                            dec = FastDecision(True, "tier2")
                        else:
                            ok, w = _dbm_subset_closed(dbm_s, dist_s, dbm_l)
                            dec = FastDecision(ok, "tier2", witness=w)
        # Tier 3: Separable product decomposition
        if dec is None:
            p_large_canon = (
                p_large if same_dims else _rename_parsed_set_dims(p_large, p_small.dims)
            )
            dec = _tier3_is_subset_parsed(p_small, p_large_canon, small.get_ctx())
    if dec is not None and (dec.value is True or dec.witness is not None):
        key = _make_cache_key("subset", small, large)
        if key is not None:
            _cache_put(key, True if dec.value else (False, dec.witness))
    return dec


def fast_is_bijective(a_map: Any) -> FastDecision | None:
    """Run Tiers 0 -> 1 -> 3 for :func:`loopty.verify.oracle.is_bijective` (cached IR).
    """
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
    """Run Tiers 0 -> 1 for :func:`loopty.verify.oracle.is_bijection_on`."""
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
    """Run Tiers 0 -> 1 -> 2 for :func:`loopty.verify.oracle.is_monotone`."""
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
